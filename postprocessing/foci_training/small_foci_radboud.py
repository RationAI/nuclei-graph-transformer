"""Training interventions against context dilution on small carcinoma foci (PANDA Radboud).

In the smallest foci the k-NN model has a lower recall than the self-only model. Prepares the
training inputs of the interventions and evaluates their runs. Foci are the components of the
Gleason 3-5 mask after a 50 µm closing (`postprocessing.foci.focus_geometry_radboud`).

Stages:
    geometry    focus and boundary distance of every nucleus of the train-table slides (disk)
    foci_table  carcinoma nuclei with their focus and its size, keyed by a hash of the slide id
    predict     predictions of the runs, each with its own commit and config (disk)
    evaluate    validation metrics, paired bootstrap against the control, selection table and the
                protocol of the test evaluation (models, thresholds, bins)
    fusion      late fusion of the k-NN and self-only models
    test        bootstrap on the test set under `test_protocol`

    python -m postprocessing.foci_training.small_foci_radboud stages=[geometry,foci_table]
"""

import json
import multiprocessing as mp
import re
from collections import defaultdict
from itertools import pairwise
from pathlib import Path
from tempfile import TemporaryDirectory

import hydra
import numpy as np
import pandas as pd
import yaml
from mlflow.artifacts import download_artifacts
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient
from numpy.typing import NDArray
from omegaconf import DictConfig, OmegaConf
from rationai.mlkit import autolog, with_cli_args
from rationai.mlkit.lightning.loggers import MLFlowLogger
from sklearn.metrics import average_precision_score, roc_auc_score
from tqdm import tqdm

from nuclei_graph.data.datamodules.base import split_train_val
from nuclei_graph.data.foci import FOCI_COLUMNS, slide_key
from nuclei_graph.mlflow_utils import tag_parent_run
from postprocessing.common import code_commit
from postprocessing.comparisons.bootstrap_sources import (
    bin_logits,
    bootstrap_p,
    hist_metrics,
    holm,
    label_predictions,
    load_labels,
    load_run,
    stratified_resamples,
)
from postprocessing.concepts.context_probes_extract import run_job
from postprocessing.error_analysis.patient_error_analysis_mmci import (
    calibrated_ap,
    calibration,
)
from postprocessing.error_analysis.patient_score_quantiles_mmci import youden_threshold
from postprocessing.foci.foci_radboud import (
    preflight,
    to_logit,
    weighted_median,
)
from postprocessing.foci.focus_geometry_radboud import slide_geometry


CKPT_EPOCH = re.compile(r"epoch=(\d+)")
CODE = (
    "postprocessing/foci_training/small_foci_radboud.py",
    "postprocessing/foci/foci_radboud.py",
    "postprocessing/workers/nucleus_inference_at_commit.py",
    "configs/postprocessing/foci_training/small_foci_radboud.yaml",
)


# --------------------------------------------------------------------------
# Slides
# --------------------------------------------------------------------------


def remap(value, config: DictConfig):
    """Paths of the public cluster's project folder, as mounted here (recursively)."""
    remote, local = str(config.remote_project_path), str(config.local_project_path)
    if isinstance(value, str):
        return local + value[len(remote) :] if value.startswith(remote) else value
    if isinstance(value, dict):
        return {k: remap(v, config) for k, v in value.items()}
    if isinstance(value, list):
        return [remap(v, config) for v in value]
    return value


def read_slides(config: DictConfig, uri: str) -> pd.DataFrame:
    meta = pd.read_parquet(download_artifacts(uri)).sort_values(
        "slide_id", ignore_index=True
    )
    meta["slide_nuclei_path"] = [remap(p, config) for p in meta["slide_nuclei_path"]]
    return meta


def train_table(config: DictConfig) -> pd.DataFrame:
    return read_slides(config, config.train_metadata_uri)


def validation_slides(config: DictConfig) -> pd.DataFrame:
    s = config.validation_split
    _, val = split_train_val(
        read_slides(config, config.train_metadata_uri),
        float(s.size),
        s.stratify_col,
        s.group_col,
    )
    return val.sort_values("slide_id", ignore_index=True)


def test_slides(config: DictConfig) -> pd.DataFrame:
    return read_slides(config, config.test_metadata_uri)


# --------------------------------------------------------------------------
# Geometry and the training focus table
# --------------------------------------------------------------------------


def stage_geometry(config: DictConfig) -> pd.DataFrame:
    meta = train_table(config)
    g = config.geometry
    out_dir = Path(config.geometry_dirs.train)
    jobs = [
        {
            "slide": s,
            "slide_id": row.slide_id,
            "out_dir": str(out_dir),
            "nuclei_path": row.slide_nuclei_path,
            "mask_path": str(
                Path(config.label_masks_dir) / f"{row.slide_id}_mask.tiff"
            ),
            "slide_path": row.slide_path,
            "label_path": str(Path(config.supervision_dir) / f"{row.slide_id}.parquet")
            if row.is_carcinoma
            else None,
            "label_column": config.label_column,
            "overlap_threshold": float(config.overlap_threshold),
            "stride": int(g.stride),
            "mpp": float(row.mpp_x),
            "closings_um": [int(g.closing_um)],
        }
        for s, row in enumerate(meta.itertuples())
    ]
    missing = [j["slide"] for j in jobs if not Path(j["mask_path"]).exists()]
    assert not missing, f"{len(missing)} train-table slides without a label mask"
    with mp.get_context("spawn").Pool(int(g.workers), maxtasksperchild=20) as pool:
        checks = list(
            tqdm(
                pool.imap_unordered(slide_geometry, jobs),
                total=len(jobs),
                desc="geometry",
            )
        )
    checks = pd.DataFrame(checks).sort_values("slide", ignore_index=True)
    bad = checks["label_mismatch"].fillna(0).astype(int)
    assert (bad == 0).all(), (
        f"vertex rule != {config.label_column} on {int((bad > 0).sum())} slides"
    )
    print(
        f"geometry: {len(checks)} slides, {int(checks['nuclei'].sum()):,} nuclei, "
        f"{int(checks['rule_carcinoma'].sum()):,} carcinoma nuclei"
    )
    return checks


def build_foci_table(config: DictConfig) -> tuple[pd.DataFrame, dict]:
    """Carcinoma nuclei of the train-table slides: slide_key, index, key, focus, focus_nuclei."""
    meta = train_table(config)
    d = int(config.geometry.closing_um)
    gdir = Path(config.geometry_dirs.train)
    parts, stats = [], {"slides": 0, "carcinoma_slides_without_foci": 0}
    for row in tqdm(meta.itertuples(), total=len(meta), desc="foci table"):
        stats["slides"] += 1
        n = pd.read_parquet(
            gdir / "nuclei" / f"{row.slide_id}.parquet",
            columns=["key", "y_rule", f"focus_{d}"],
        )
        # geometry rows are in id order (nuclei sorted by id), as the training dataset's nuclei
        assert len(n) == row.nuclei_count, f"slide {row.Index}: nuclei count differs"
        car = np.flatnonzero(n["y_rule"].to_numpy() == 1)
        if not row.is_carcinoma:
            continue  # labels are 0 on negative slides, whatever the mask says
        if len(car) == 0:
            stats["carcinoma_slides_without_foci"] += 1
            continue
        focus = n[f"focus_{d}"].to_numpy()[car]
        assert (focus >= 1).all(), f"slide {row.Index}: carcinoma nucleus without focus"
        _, inverse, counts = np.unique(focus, return_inverse=True, return_counts=True)
        parts.append(
            pd.DataFrame(
                {
                    "slide_key": np.full(len(car), slide_key(row.slide_id), np.uint64),
                    "slide_nuclei": np.full(len(car), len(n), np.int32),
                    "index": car.astype(np.int32),
                    "key": n["key"].to_numpy()[car],
                    "focus": focus.astype(np.int32),
                    "focus_nuclei": counts[inverse].astype(np.int32),
                }
            )
        )
    table = pd.concat(parts, ignore_index=True)[list(FOCI_COLUMNS)]
    assert table["slide_key"].nunique() == len(parts), "slide_key collision"
    foci = table.drop_duplicates(["slide_key", "focus"])
    stats |= {
        "carcinoma_slides": len(parts),
        "carcinoma_nuclei": len(table),
        "foci": len(foci),
        "focus_nuclei_median": float(foci["focus_nuclei"].median()),
        "foci_per_slide_median": float(foci.groupby("slide_key").size().median()),
        "closing_um": d,
    }
    return table, stats


def stage_foci_table(config: DictConfig, out: Path) -> None:
    table, stats = build_foci_table(config)
    table.to_parquet(out / "radboud_train_foci.parquet", index=False)
    (out / "stats.json").write_text(json.dumps(stats, indent=1))


# --------------------------------------------------------------------------
# Split data: nuclei (geometry order = slide, then id), labels, foci
# --------------------------------------------------------------------------


def split_slides(config: DictConfig, split: str) -> pd.DataFrame:
    assert split in ("validation", "test"), split
    return validation_slides(config) if split == "validation" else test_slides(config)


def load_split(config: DictConfig, split: str) -> dict:
    """Nuclei of the split's slides (sorted by slide row, then key) with labels and geometry."""
    slides = split_slides(config, split)
    gdir = Path(
        config.geometry_dirs.train
        if split == "validation"
        else config.geometry_dirs.test
    )
    d = int(config.geometry.closing_um)
    nuc, foci = [], []
    for s, sid in enumerate(tqdm(slides["slide_id"], desc=f"{split} geometry")):
        n = pd.read_parquet(
            gdir / "nuclei" / f"{sid}.parquet",
            columns=["key", "cls", "y_rule", f"focus_{d}", f"sd_{d}"],
        )
        n.insert(0, "slide", np.int16(s))
        nuc.append(n)
        f = pd.read_parquet(gdir / "foci" / f"{sid}.parquet")
        f = f[f["closing_um"] == d]
        foci.append(
            pd.DataFrame({"slide": s, "focus": f["focus"], "area_mm2": f["area_mm2"]})
        )
    nuclei = pd.concat(nuc, ignore_index=True).sort_values(
        ["slide", "key"], ignore_index=True
    )
    labels = load_labels(slides, Path(config.supervision_dir), config.label_column)
    carcinoma = slides["is_carcinoma"].to_numpy(bool)
    y, unmatched = label_predictions(nuclei[["slide", "key"]], labels, carcinoma)
    slide = nuclei["slide"].to_numpy()
    mismatch = int(((nuclei["y_rule"].to_numpy() != y) & carcinoma[slide]).sum())
    assert mismatch == 0, (
        f"{split}: vertex rule != {config.label_column} on {mismatch} nuclei"
    )
    return {
        "split": split,
        "slides": slides,
        "slide": slide,
        "key": nuclei["key"].to_numpy(),
        "y": y.astype(np.int8),
        "focus": nuclei[f"focus_{d}"].to_numpy(),
        "sd": nuclei[f"sd_{d}"].to_numpy(),
        "cls": nuclei["cls"].to_numpy(),
        "foci": pd.concat(foci, ignore_index=True),
        "unmatched": unmatched,
        "thresholds": {"youden": {}, "matched_fpr": {}},  # set on validation
    }


def eval_index(config: DictConfig, data: dict) -> dict:
    """Per nucleus: focus-size bin (carcinoma nuclei), distance band (benign nuclei); low-prevalence slides."""
    ev = config.evaluation
    y, slide, focus, sd = data["y"], data["slide"], data["focus"], data["sd"]
    n_slides = len(data["slides"])
    car = np.flatnonzero(y == 1)
    gid = slide[car].astype(np.int64) * 10_000_000 + focus[car]
    assert (focus[car] >= 1).all(), "carcinoma nucleus without a focus"
    uniq, inv, cnt = np.unique(gid, return_inverse=True, return_counts=True)
    f = data["foci"]
    area = pd.Series(
        f["area_mm2"].to_numpy(),
        index=f["slide"].to_numpy().astype(np.int64) * 10_000_000
        + f["focus"].to_numpy(),
    )
    focus_area = area.reindex(uniq).to_numpy()
    assert np.isfinite(focus_area).all(), "focus without an area"
    edges = np.asarray(ev.area_bins_mm2, float)
    fbin = (
        np.searchsorted(edges, focus_area, side="right") - 1
    )  # [lo, hi), as pd.cut(right=False)
    fbin[cnt < int(ev.min_focus_nuclei)] = -1
    nbin = np.full(len(y), -1, np.int16)
    nbin[car] = fbin[inv]
    n_per_slide = np.bincount(slide, minlength=n_slides)
    car_per_slide = np.bincount(slide, weights=(y == 1), minlength=n_slides)
    positive = car_per_slide > 0
    band = np.full(len(y), -1, np.int8)
    outside = (y == 0) & positive[slide] & (sd < 0)
    for j, (lo, hi) in enumerate(ev.distance_bands_um):
        band[outside & (-sd >= lo) & (-sd < hi)] = j
    prevalence = car_per_slide / np.maximum(n_per_slide, 1)
    low = np.flatnonzero(
        positive
        & (prevalence < float(ev.low_prevalence))
        & (car_per_slide >= int(ev.min_carcinoma_nuclei))
    )
    starts = np.r_[0, np.cumsum(n_per_slide)]
    # extra analyses: near-benign nuclei (1a), large bin (1b), negative-slide compartments (1c)
    near_um = float(ev.near_benign_um)
    with np.errstate(invalid="ignore"):  # sd is NaN on slides without foci
        near = (y == 0) & positive[slide] & (sd >= -near_um)
        near_out = near & (sd < 0)
    labels = [f"{lo:g}-{hi:g}" for lo, hi in pairwise(edges)]
    negative_label = ~data["slides"]["is_carcinoma"].to_numpy(bool)
    assert not (y[negative_label[slide]] == 1).any(), (
        "carcinoma nucleus on a negative slide"
    )
    neg_nuc = negative_label[slide]
    compartment = np.zeros(len(y), np.int8)  # 0 = other
    comp_names = ["other"]
    for j, (name, value) in enumerate(ev.compartments.items(), start=1):
        compartment[data["cls"] == int(value)] = j
        comp_names.append(str(name))
    return {
        "near": near,
        "near_out": near_out,
        "large_bin": labels.index(str(ev.large_bin)),
        "negative_slide_nuclei": neg_nuc,
        "negative_slides_label": int(negative_label.sum()),
        "compartment": compartment,
        "compartment_names": comp_names,
        "bin": nbin,
        "band": band,
        "bin_labels": [f"{lo:g}-{hi:g}" for lo, hi in pairwise(edges)],
        "band_labels": [f"{lo:g}-{hi:g}" for lo, hi in ev.distance_bands_um],
        "small_bins": list(range(int(ev.small_bins))),
        "positive_slides": positive,
        "low_slides": low,
        "low_c": {
            int(s): calibration(float(prevalence[s]), float(ev.pi0)) for s in low
        },
        "starts": starts,
        "focus_nuclei_binned": {
            b: int(cnt[fbin == b].sum()) for b in range(len(edges) - 1)
        },
        "foci_binned": {b: int((fbin == b).sum()) for b in range(len(edges) - 1)},
    }


# --------------------------------------------------------------------------
# Scores: logits per model and seed, aligned to the split's nuclei
# --------------------------------------------------------------------------


def aligned(data: dict, df: pd.DataFrame, what: str) -> pd.DataFrame:
    df = df.sort_values(["slide", "key"], ignore_index=True)
    assert len(df) == len(data["key"]), (
        f"{what}: {len(df)} nuclei, the split has {len(data['key'])}"
    )
    assert np.array_equal(df["slide"].to_numpy(), data["slide"]), (
        f"{what}: slides differ"
    )
    assert np.array_equal(df["key"].to_numpy(), data["key"]), f"{what}: nuclei differ"
    return df


def existing_scores(
    config: DictConfig, name: str, data: dict
) -> list[NDArray[np.float32]]:
    m = config.existing_models[name]
    clip = float(config.fusion.logit_clip)
    out = []
    for train, eval_run, commit in zip(
        m.training_runs, m.eval_runs, m.eval_commits, strict=True
    ):
        if data["split"] == "validation":
            path = (
                Path(config.existing_inference_cache)
                / commit[:8]
                / f"{train}_validation.parquet"
            )
            df = pd.read_parquet(path)
        else:
            slide_ids = data["slides"]["slide_id"].tolist()
            dirs = [Path(d) for d in config.test_cache_dirs]
            cache = next(
                (
                    d
                    for d in dirs
                    if (d / f"{eval_run}.parquet").exists()
                    and (d / f"{eval_run}.json").exists()
                ),
                dirs[-1],
            )
            df = load_run(eval_run, slide_ids, cache, config.predictions_artifact)[0]
        df = aligned(data, df, f"{name} {train[:8]}")
        out.append(to_logit(df["p"].to_numpy(), clip))
    return out


def study_scores(
    config: DictConfig, name: str, data: dict, component: str | None = None
) -> list[NDArray[np.float32]]:
    col = "logit" if component is None else f"logit_{component}"
    out = []
    for run in config.study_models[name].training_runs:
        path = Path(config.predictions_dir) / f"{run}_{data['split']}.parquet"
        if not path.exists():
            print(
                f"  {name}: no {data['split']} predictions of {run[:8]} (stage predict)"
            )
            continue
        df = aligned(
            data,
            pd.read_parquet(path, columns=["slide", "key", col]),
            f"{name} {run[:8]}",
        )
        out.append(df[col].to_numpy(np.float32))
    return out


def all_scores(
    config: DictConfig, data: dict
) -> dict[str, tuple[str, list[NDArray[np.float32]]]]:
    """{model: (label, logits per seed)}: the existing models, then the study's runs (and B1's components)."""
    scores = {}
    for name, m in config.existing_models.items():
        scores[name] = (m.label, existing_scores(config, name, data))
    for name, m in config.study_models.items():
        z = study_scores(config, name, data)
        if not z:
            continue
        scores[name] = (m.label, z)
        if m.get("components"):
            for c in ("context", "self"):
                scores[f"{name}:{c}"] = (
                    f"{m.label}: {c} logit",
                    study_scores(config, name, data, c),
                )
    return scores


# --------------------------------------------------------------------------
# Shared evaluation
# --------------------------------------------------------------------------


def benign_sets(ix: dict, y: NDArray) -> dict[str, NDArray[np.bool_]]:
    """AUROC negatives: all benign nuclei, near-benign nuclei, near-benign nuclei outside the focus.

    near: benign nuclei of positive slides within ``near_benign_um`` of a focus (inside included);
    near_out: of those, outside the focus only.
    """
    return {"all": y == 0, "near": ix["near"], "near_out": ix["near_out"]}


def auroc_groups(ix: dict) -> dict[str, tuple[NDArray[np.bool_], str]]:
    """{metric: (carcinoma nuclei, benign set)} of the AUROC groups.

    Each focus-area bin and the small bins together, against all benign nuclei (AUROC_*) and the
    near-benign nuclei (AUROC_near_*); the small bins also against the near-benign nuclei outside
    the focus (AUROC_nearout_small).
    """
    small = np.isin(ix["bin"], ix["small_bins"])
    groups = {}
    for prefix, neg in (("AUROC", "all"), ("AUROC_near", "near")):
        for b, lab in enumerate(ix["bin_labels"]):
            groups[f"{prefix}_bin_{lab}"] = (ix["bin"] == b, neg)
        groups[f"{prefix}_small"] = (small, neg)
    groups["AUROC_nearout_small"] = (small, "near_out")
    return groups


def bootstrap_groups(ix: dict) -> list[str]:
    """The AUROC groups with bootstrap replicates: the small bins, small, and the large bin."""
    labs = [ix["bin_labels"][b] for b in ix["small_bins"]] + [
        ix["bin_labels"][ix["large_bin"]]
    ]
    keys = [f"{p}_bin_{lab}" for p in ("AUROC", "AUROC_near") for lab in labs]
    return [*keys, "AUROC_small", "AUROC_near_small", "AUROC_nearout_small"]


def bin_aurocs(ix: dict, z: NDArray, y: NDArray) -> dict[str, float]:
    """AUROC of each bin's carcinoma nuclei against a benign set (`auroc_groups`; ties count half).

    Threshold-free check of the recall gains.
    """
    negs = {k: np.sort(z[sel]) for k, sel in benign_sets(ix, y).items()}
    out = {}
    for k, (sel, which) in auroc_groups(ix).items():
        p, neg = z[sel], negs[which]
        if not len(p) or not len(neg):
            out[k] = np.nan
            continue
        below = np.searchsorted(neg, p, side="left")
        tied = np.searchsorted(neg, p, side="right") - below
        out[k] = float((below + 0.5 * tied).mean() / len(neg))
    return out


def extra_ratios(
    ix: dict, y: NDArray, hit: NDArray, hit_m: NDArray | None
) -> dict[str, tuple[NDArray[np.bool_], NDArray[np.bool_]]]:
    """{metric: (numerator nuclei, denominator nuclei)} of the extra threshold metrics.

    1b (`hit_m` = z >= the matched-FPR threshold): recall of the small bins, of each small bin and of
    the large bin, and the FPR over all benign nuclei (the matched value, a check). 1c (`hit` = z >=
    the Youden threshold): FPR on the slides labelled without carcinoma, overall and per compartment,
    and each compartment's share of those false positives.
    """
    out = {}
    small = np.isin(ix["bin"], ix["small_bins"])
    large = ix["bin"] == ix["large_bin"]
    if hit_m is not None:
        out["recall_small_mFPR"] = (small & hit_m, small)
        for b in ix["small_bins"]:
            sel = ix["bin"] == b
            out[f"recall_bin_{ix['bin_labels'][b]}_mFPR"] = (sel & hit_m, sel)
        out["recall_large_mFPR"] = (large & hit_m, large)
        out["FPR_mFPR"] = ((y == 0) & hit_m, y == 0)
    neg = ix["negative_slide_nuclei"]
    fp = neg & hit
    out["FPR_neg"] = (fp, neg)
    for j, name in enumerate(ix["compartment_names"]):
        sel = neg & (ix["compartment"] == j)
        out[f"FPR_neg_{name}"] = (fp & sel, sel)
        out[f"FPshare_neg_{name}"] = (fp & sel, fp)
    return out


def seed_metrics(
    data: dict, ix: dict, z: NDArray, t: float, t_m: float | None = None
) -> tuple[dict, NDArray]:
    """Metrics of one seed's logits `z` at threshold `t` (and the matched-FPR threshold `t_m`).

    Also returns the per-slide calibrated AUPRC of the low slides.
    """
    y = data["y"]
    hit = z >= t
    pos, neg = y == 1, y == 0
    m = {
        "AUPRC": float(average_precision_score(y, z)),
        "AUROC": float(roc_auc_score(y, z)),
        "threshold_logit": float(t),
        "recall": float(hit[pos].mean()),
        "FPR": float(hit[neg].mean()),
        "FPR_negative_slides": float(
            hit[neg & ~ix["positive_slides"][data["slide"]]].mean()
        ),
    }
    for b, lab in enumerate(ix["bin_labels"]):
        sel = ix["bin"] == b
        m[f"recall_bin_{lab}"] = float(hit[sel].mean()) if sel.any() else np.nan
    small = np.isin(ix["bin"], ix["small_bins"])
    m["recall_small"] = float(hit[small].mean())
    m.update(bin_aurocs(ix, z, y))
    for j, lab in enumerate(ix["band_labels"]):
        sel = ix["band"] == j
        m[f"FPR_out_{lab}um"] = float(hit[sel].mean()) if sel.any() else np.nan
    if t_m is not None:
        m["threshold_logit_mFPR"] = float(t_m)
    for k, (num, den) in extra_ratios(
        ix, y, hit, None if t_m is None else z >= t_m
    ).items():
        d = int(den.sum())
        m[k] = float(num.sum() / d) if d else np.nan
    cal = np.array(
        [
            calibrated_ap(
                y[ix["starts"][s] : ix["starts"][s + 1]],
                z[ix["starts"][s] : ix["starts"][s + 1]],
                ix["low_c"][int(s)],
            )
            for s in ix["low_slides"]
        ]
    )
    return m, cal


def youden_thresholds(data: dict, name: str, zs: list[NDArray]) -> list[float]:
    """Youden thresholds per seed: computed on validation, those of `data["thresholds"]` on test."""
    stored = data["thresholds"]["youden"]
    if data["split"] == "validation":
        stored[name] = [youden_threshold(data["y"], z)[0] for z in zs]
    assert name in stored and len(stored[name]) >= len(zs), (
        f"{name}: no validation thresholds"
    )
    return stored[name][: len(zs)]


def threshold_at_fpr(neg: NDArray, fpr: float) -> float:
    """The threshold t with mean(neg >= t) = fpr (to one nucleus): the round(fpr n)-th largest."""
    k = round(fpr * len(neg))
    assert 1 <= k <= len(neg), (fpr, len(neg))
    return float(np.partition(neg, len(neg) - k)[len(neg) - k])


def matched_thresholds(
    config: DictConfig, data: dict, scores: dict
) -> dict[str, list[float | None]]:
    """Per model and seed, the threshold with the reference's FPR over all benign nuclei.

    The target is the FPR of the reference (seed 0) at its Youden threshold. Computed on validation,
    reused on test; None if the reference is not among the models.
    """
    ref = str(config.evaluation.matched_fpr_reference)
    if ref not in scores:
        return {name: [None] * len(zs) for name, (_, zs) in scores.items()}
    if data["split"] == "validation":
        y = data["y"]
        z_ref = scores[ref][1][0]
        t_ref = youden_thresholds(data, ref, scores[ref][1])[0]
        target = float((z_ref[y == 0] >= t_ref).mean())
        thresholds = {
            name: [threshold_at_fpr(z[y == 0], target) for z in zs]
            for name, (_, zs) in scores.items()
        }
        thresholds[ref][0] = float(t_ref)  # the reference keeps its own threshold
        data["thresholds"]["matched_fpr"] = {
            "reference": ref,
            "target_fpr": target,
            "thresholds": thresholds,
        }
    stored = data["thresholds"]["matched_fpr"]["thresholds"]
    return {name: stored[name][: len(zs)] for name, (_, zs) in scores.items()}


def evaluate_models(
    config: DictConfig, data: dict, ix: dict, scores: dict
) -> dict[str, pd.DataFrame]:
    rows, cal_rows = [], []
    matched = matched_thresholds(config, data, scores)
    for name, (label, zs) in scores.items():
        ts = youden_thresholds(data, name, zs)
        cals = []
        for seed, (z, t, t_m) in enumerate(zip(zs, ts, matched[name], strict=True)):
            m, cal = seed_metrics(data, ix, z, t, t_m)
            rows.append({"model": name, "label": label, "seed": seed, **m})
            cals.append(cal)
        cal_mean = np.mean(cals, axis=0)  # per slide: mean over seeds (Appendix F)
        cal_rows.append(
            {
                "model": name,
                "seeds": len(zs),
                "low_prevalence_slides": len(cal_mean),
                "calibrated_AUPRC_median": float(np.median(cal_mean))
                if len(cal_mean)
                else np.nan,
                "calibrated_AUPRC_q1": float(np.quantile(cal_mean, 0.25))
                if len(cal_mean)
                else np.nan,
                "calibrated_AUPRC_q3": float(np.quantile(cal_mean, 0.75))
                if len(cal_mean)
                else np.nan,
                "calibrated_AUPRC_mean": float(np.mean(cal_mean))
                if len(cal_mean)
                else np.nan,
            }
        )
    per_seed = pd.DataFrame(rows)
    metrics = [c for c in per_seed.columns if c not in ("model", "label", "seed")]
    summary = (
        per_seed.groupby(["model", "label"], sort=False)[metrics].mean().reset_index()
    )
    summary.insert(2, "seeds", per_seed.groupby("model", sort=False).size().to_numpy())
    summary = summary.merge(pd.DataFrame(cal_rows).drop(columns="seeds"), on="model")
    return {"per_seed": per_seed, "summary": summary}


def split_counts(data: dict, ix: dict) -> dict:
    return {
        "split": data["split"],
        "slides": len(data["slides"]),
        "positive_slides": int(ix["positive_slides"].sum()),
        "nuclei": len(data["y"]),
        "carcinoma_nuclei": int((data["y"] == 1).sum()),
        "carcinoma_slide_nuclei_without_label_row": int(data["unmatched"]),
        "foci_per_bin": dict(
            zip(ix["bin_labels"], ix["foci_binned"].values(), strict=True)
        ),
        "carcinoma_nuclei_per_bin": dict(
            zip(ix["bin_labels"], ix["focus_nuclei_binned"].values(), strict=True)
        ),
        "benign_nuclei_per_band": {
            lab: int((ix["band"] == j).sum()) for j, lab in enumerate(ix["band_labels"])
        },
        "low_prevalence_slides": len(ix["low_slides"]),
    }


def write_tables(out: Path, tables: dict[str, pd.DataFrame], counts: dict) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for k, t in tables.items():
        t.to_csv(out / f"{k}.csv", index=False)
    (out / "counts.json").write_text(json.dumps(counts, indent=1))


def write_thresholds(out: Path, data: dict) -> None:
    (out / "thresholds.json").write_text(json.dumps(data["thresholds"], indent=1))


def test_protocol(config: DictConfig, data: dict, models: list[str]) -> dict:
    """What the test evaluation takes from validation: models, thresholds, bins, resamples."""
    youden, matched = (data["thresholds"][k] for k in ("youden", "matched_fpr"))
    return {
        "models": models,
        "reference": "control",
        "youden_thresholds_logit": {m: youden[m] for m in models},
        "matched_fpr": {
            "target_fpr_validation": matched["target_fpr"],
            "reference": matched["reference"],
            "thresholds_logit": {m: matched["thresholds"][m] for m in models},
        },
        "evaluation": OmegaConf.to_container(config.evaluation, resolve=True),
        "bootstrap": {
            "resamples": str(config.bootstrap.resamples),
            "resamples_seed": int(config.bootstrap.resamples_seed),
            "ci_level": float(config.bootstrap.ci_level),
        },
    }


def read_protocol(config: DictConfig, uri: str, models: list[str]) -> dict:
    """The logged protocol, checked against the models and evaluation settings of the config."""
    protocol = json.loads(Path(download_artifacts(uri)).read_text())
    assert protocol["models"] == models, "models differ from the protocol"
    evaluation = OmegaConf.to_container(config.evaluation, resolve=True)
    assert protocol["evaluation"] == evaluation, (
        "evaluation settings differ from the protocol"
    )
    return protocol


def protocol_thresholds(protocol: dict) -> dict:
    matched = protocol["matched_fpr"]
    return {
        "youden": protocol["youden_thresholds_logit"],
        "matched_fpr": {
            "reference": matched["reference"],
            "target_fpr": matched["target_fpr_validation"],
            "thresholds": matched["thresholds_logit"],
        },
    }


def compared_models(config: DictConfig) -> list[str]:
    return ["main", *map(str, config.report_models)]


def stage_evaluate(config: DictConfig, out: Path) -> None:
    """Validation metrics, the paired slide bootstrap against the control and the selection."""
    data = load_split(config, "validation")
    ix = eval_index(config, data)
    ix["near_um"] = float(config.evaluation.near_benign_um)
    scores = all_scores(config, data)
    models = list(map(str, config.report_models))
    missing = [m for m in models if m not in scores]
    assert not missing, f"no validation predictions of {missing}"
    tables = evaluate_models(config, data, ix, scores)
    write_tables(out, tables, {**split_counts(data, ix), **extra_counts(data, ix)})
    spread = seed_spread(tables["per_seed"])
    spread.to_csv(out / "seed_spread.csv", index=False)
    weights = validation_resamples(config, data, ix)
    reps = bootstrap_models(config, data, ix, scores, models, weights)
    ci = float(config.bootstrap.ci_level)
    comp = paired_differences(
        reps, tables["summary"], [(m, "control") for m in models if m != "control"], ci
    )
    comp.to_csv(out / "bootstrap_vs_control.csv", index=False)
    model_cis(reps, ci).to_csv(out / "bootstrap_cis.csv", index=False)
    selection(config, tables["summary"], ix["bin_labels"], comp, spread).to_csv(
        out / "selection.csv", index=False
    )
    run_table(config, MlflowClient()).to_csv(out / "training_runs.csv", index=False)
    write_thresholds(out, data)
    protocol = test_protocol(config, data, compared_models(config))
    (out / "test_protocol.json").write_text(json.dumps(protocol, indent=1))


# --------------------------------------------------------------------------
# Step 0: late fusion of the main and the self-only model
# --------------------------------------------------------------------------


def stage_fusion(config: DictConfig, out: Path) -> None:
    f = config.fusion
    weights = [float(w) for w in f.weights]
    splits = {}
    for split in ("validation", "test"):
        data = load_split(config, split)
        ix = eval_index(config, data)
        main = existing_scores(config, "main", data)
        self_ = existing_scores(config, "self", data)
        splits[split] = (data, ix, main, self_)
    splits["test"][0]["thresholds"] = splits["validation"][0]["thresholds"]

    # weight curve on validation (w = weight of the main model)
    data, ix, main, self_ = splits["validation"]
    curve = []
    for w in tqdm(weights, desc="fusion weights"):
        for seed, (zm, zs) in enumerate(zip(main, self_, strict=True)):
            z = w * zm + (1 - w) * zs
            t = youden_threshold(data["y"], z)[0]
            m, _ = seed_metrics(data, ix, z, t)
            curve.append({"w_main": w, "seed": seed, **m})
    curve = pd.DataFrame(curve)
    mean_curve = curve.groupby("w_main").mean(numeric_only=True).reset_index()
    best = float(mean_curve.loc[mean_curve[str(f.selection_metric)].idxmax(), "w_main"])

    for split, (data, ix, main, self_) in splits.items():
        scores = {
            "main": (config.existing_models.main.label, main),
            "self": (config.existing_models.self.label, self_),
            "fusion_mean": (
                "Fusion: mean logit (w = 0.5)",
                [0.5 * a + 0.5 * b for a, b in zip(main, self_, strict=True)],
            ),
            "fusion_w": (
                f"Fusion: w = {best:g} (validation {f.selection_metric})",
                [best * a + (1 - best) * b for a, b in zip(main, self_, strict=True)],
            ),
        }
        tables = evaluate_models(config, data, ix, scores)
        write_tables(out / split, tables, split_counts(data, ix))
        print(f"== fusion, {split}")
        print(tables["summary"].drop(columns="label").to_string(index=False))
    curve.to_csv(out / "weight_curve_validation.csv", index=False)
    (out / "selected_weight.json").write_text(
        json.dumps({"w_main": best, "metric": str(f.selection_metric)})
    )


# --------------------------------------------------------------------------
# Predictions of the study's training runs (own commit and config)
# --------------------------------------------------------------------------


def training_info(client: MlflowClient, run_id: str, tmp: Path) -> dict:
    run = client.get_run(run_id)
    commit = run.data.tags.get("mlflow.source.git.commit")
    assert commit, f"{run_id}: no commit tag"
    (tmp / run_id).mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load(
        Path(
            client.download_artifacts(
                run_id, "configs/config-resolved.yaml", str(tmp / run_id)
            )
        ).read_text()
    )
    files = [f.path for f in client.list_artifacts(run_id, "checkpoints")]
    assert len(files) == 1, f"{run_id}: {len(files)} checkpoints"
    return {
        "training_run": run_id,
        "commit": commit,
        "checkpoint": files[0],
        "checkpoint_epoch": int(CKPT_EPOCH.search(files[0]).group(1)),
        "train_cfg": cfg,
        "status": run.info.status,
        "hours": (run.info.end_time - run.info.start_time) / 3.6e6
        if run.info.end_time
        else None,
    }


def download_checkpoint(
    client: MlflowClient, run_id: str, path: str, dst: Path, attempts: int = 5
) -> Path:
    """The run's .ckpt under ``path``: kept if already complete (size as in MLflow), else downloaded.

    The public server's artifact proxy sometimes drops a ~100 MB transfer mid-stream ("Response
    ended prematurely") and serves no byte ranges, so a failed download is retried from the start.
    """
    (ckpt,) = [
        f for f in client.list_artifacts(run_id, path) if f.path.endswith(".ckpt")
    ]
    local = dst / ckpt.path
    for attempt in range(1, attempts + 1):
        if local.is_file() and local.stat().st_size == ckpt.file_size:
            return local
        try:
            client.download_artifacts(run_id, ckpt.path, str(dst))
        except MlflowException as e:
            if attempt == attempts:
                raise
            print(
                f"  {run_id[:8]}: checkpoint download failed ({attempt}/{attempts}): {e}"
            )
    assert local.is_file() and local.stat().st_size == ckpt.file_size, (
        f"{run_id}: incomplete checkpoint {local}"
    )
    return local


def stage_predict(config: DictConfig) -> None:
    client = MlflowClient()
    tmp = Path(config.tmp_dir)
    tmp.mkdir(parents=True, exist_ok=True)
    split = config.split
    slides = split_slides(config, split)
    s = config.validation_split
    pending = defaultdict(list)
    for m in config.study_models.values():
        for run in m.training_runs:
            output = Path(config.predictions_dir) / f"{run}_{split}.parquet"
            if output.exists():
                continue
            info = training_info(client, run, tmp)
            d = info["train_cfg"]["data"]
            assert (d["split_size"], d["split_stratify_col"], d["split_group_col"]) == (
                float(s.size),
                s.stratify_col,
                s.group_col,
            ), f"{run}: another validation split"
            assert info["status"] == "FINISHED", f"{run}: {info['status']}"
            pending[info["commit"]].append((info, output))
    for commit, items in pending.items():
        runs = []
        for info, _ in items:
            t = info["training_run"]
            local = download_checkpoint(client, t, info["checkpoint"], tmp / t)
            cfg_path = tmp / t / "config-remapped.yaml"
            cfg_path.write_text(yaml.safe_dump(remap(info["train_cfg"], config)))
            runs.append({"checkpoint": str(local), "config": str(cfg_path)})
        # one inference job per model configuration (the collator's k must be shared)
        groups = defaultdict(list)
        for (info, output), r in zip(items, runs, strict=True):
            groups[int(info["train_cfg"]["data"]["k"])].append((r, output))
        for k, group in groups.items():
            predict_at_commit(
                config,
                commit,
                slides,
                [r for r, _ in group],
                [o for _, o in group],
                f"{split}_k{k}",
            )


def predict_at_commit(
    config: DictConfig,
    commit: str,
    slides: pd.DataFrame,
    runs: list[dict],
    outputs: list[Path],
    tag: str,
) -> None:
    work_dir, name = Path(config.tmp_dir), f"{commit[:8]}_{tag}"
    work_dir.mkdir(parents=True, exist_ok=True)
    slides_path = work_dir / f"{name}_slides.parquet"
    slides.to_parquet(slides_path, index=False)
    job = {
        "slides": str(slides_path),
        "runs": runs,
        "outputs": [str(o) for o in outputs],
        "device": str(config.inference.device),
        "logits": True,
    }
    run_job(work_dir, commit, job, name)


# --------------------------------------------------------------------------
# Step 3: test, paired bootstrap over the canonical slide resamples
# --------------------------------------------------------------------------


def replicates(
    config: DictConfig,
    data: dict,
    ix: dict,
    zs: list[NDArray],
    ts: list[float],
    weights: NDArray,
    ts_m: list[float] | None = None,
) -> dict[str, NDArray]:
    """Seed-averaged bootstrap replicates of the shared metrics (resamples,) each.

    With `ts_m` (the matched-FPR thresholds) also the 1b recalls. Thresholds stay fixed within
    the resamples.
    """
    b = config.bootstrap
    y, slide = data["y"], data["slide"]
    n_slides = len(data["slides"])
    lo, hi = -float(config.fusion.logit_clip) - 1, float(config.fusion.logit_clip) + 1
    lo = min(lo, min(float(z.min()) for z in zs))
    hi = max(hi, max(float(z.max()) for z in zs))
    out: dict[str, list[NDArray]] = defaultdict(list)
    cal_per_slide = []
    for i, (z, t) in enumerate(zip(zs, ts, strict=True)):
        exact = {"AUPRC": average_precision_score(y, z), "AUROC": roc_auc_score(y, z)}
        n_bins = int(b.histogram.n_bins)
        while True:
            bins = bin_logits(z, lo, hi, n_bins)
            flat = slide.astype(np.int64) * n_bins + bins
            pos = (
                np.bincount(flat[y == 1], minlength=n_slides * n_bins)
                .reshape(n_slides, n_bins)
                .astype(np.float32)
            )
            neg = (
                np.bincount(flat[y == 0], minlength=n_slides * n_bins)
                .reshape(n_slides, n_bins)
                .astype(np.float32)
            )
            full = hist_metrics(
                pos.sum(0, dtype=np.float64), neg.sum(0, dtype=np.float64)
            )
            err = max(abs(float(full[k]) - exact[k]) for k in exact)
            if err <= float(b.histogram.tolerance) or n_bins >= int(
                b.histogram.max_bins
            ):
                break
            n_bins *= 2
        assert err <= float(b.histogram.tolerance), (
            f"histogram grid too coarse ({err:.1e})"
        )

        # positives and benign sets of the bootstrapped AUROC groups (a (slides, bins) array each), same grid
        def hist(sel: NDArray, flat: NDArray = flat, n_bins: int = n_bins) -> NDArray:
            return (
                np.bincount(flat[sel], minlength=n_slides * n_bins)
                .reshape(n_slides, n_bins)
                .astype(np.float32)
            )

        groups = auroc_groups(ix)
        group_pos = {
            k: (hist(groups[k][0]), groups[k][1])
            for k in bootstrap_groups(ix)
            if groups[k][0].any()
        }
        neg_sets = {k: hist(sel) for k, sel in benign_sets(ix, y).items() if k != "all"}
        for start in range(0, len(weights), 100):
            w = weights[start : start + 100].astype(np.float32)
            wneg = {"all": (w @ neg).astype(np.float64)}
            wneg.update({k: (w @ h).astype(np.float64) for k, h in neg_sets.items()})
            for k, v in hist_metrics((w @ pos).astype(np.float64), wneg["all"]).items():
                out[f"{k}#{start}"].append(v)
            for k, (gp, which) in group_pos.items():
                v = hist_metrics((w @ gp).astype(np.float64), wneg[which])["AUROC"]
                out[f"{k}#{start}"].append(v)
        del pos, neg, group_pos, neg_sets
        hit = z >= t
        counts = {}
        for b_, lab in enumerate(ix["bin_labels"]):
            counts[f"recall_bin_{lab}"] = ix["bin"] == b_
        counts["recall_small"] = np.isin(ix["bin"], ix["small_bins"])
        for j, lab in enumerate(ix["band_labels"]):
            counts[f"FPR_out_{lab}um"] = ix["band"] == j
        counts["recall"], counts["FPR"] = y == 1, y == 0
        ratios = {k: (sel & hit, sel) for k, sel in counts.items()}
        ratios.update(extra_ratios(ix, y, hit, None if ts_m is None else z >= ts_m[i]))
        for k, (num_sel, den_sel) in ratios.items():
            num = np.bincount(slide[num_sel], minlength=n_slides).astype(np.float64)
            den = np.bincount(slide[den_sel], minlength=n_slides).astype(np.float64)
            with np.errstate(invalid="ignore", divide="ignore"):
                out[k].append((weights @ num) / (weights @ den))
        _, cal = seed_metrics_low(data, ix, z)
        cal_per_slide.append(cal)
    res = {}
    for k in sorted({key.split("#")[0] for key in out if "#" in key}):
        parts = sorted(
            (key for key in out if key.startswith(f"{k}#")),
            key=lambda s: int(s.split("#")[1]),
        )
        res[k] = np.mean(
            [np.concatenate([out[p][i] for p in parts]) for i in range(len(zs))], axis=0
        )
    for k, v in out.items():
        if "#" not in k:
            res[k] = np.mean(v, axis=0)
    low = ix["low_slides"]
    res["calibrated_AUPRC_median"] = weighted_median(
        np.mean(cal_per_slide, axis=0), weights[:, low]
    )
    return res


def seed_metrics_low(data: dict, ix: dict, z: NDArray) -> tuple[None, NDArray]:
    y, st = data["y"], ix["starts"]
    return None, np.array(
        [
            calibrated_ap(
                y[st[s] : st[s + 1]], z[st[s] : st[s + 1]], ix["low_c"][int(s)]
            )
            for s in ix["low_slides"]
        ]
    )


def paired_differences(
    reps: dict[str, dict[str, NDArray]],
    summary: pd.DataFrame,
    pairs: list[tuple[str, str]],
    ci_level: float,
) -> pd.DataFrame:
    """Model - reference per metric: point = the seed-mean difference, CI and p from the replicates."""
    q = (1 - ci_level) / 2 * 100
    summary = summary.set_index("model")
    rows = []
    for a, ref in pairs:
        for k in reps[a]:
            diff = reps[a][k] - reps[ref][k]
            point = (
                float(summary.loc[a, k] - summary.loc[ref, k])
                if k in summary.columns
                else float(np.nan)
            )
            rows.append(
                {
                    "model": a,
                    "reference": ref,
                    "metric": k,
                    "difference": point,
                    "ci_lo": float(np.nanpercentile(diff, q)),
                    "ci_hi": float(np.nanpercentile(diff, 100 - q)),
                    "p": bootstrap_p(diff[np.isfinite(diff)]),
                }
            )
    return pd.DataFrame(rows)


def validation_resamples(config: DictConfig, data: dict, ix: dict) -> NDArray:
    """Stratified slide resamples of the validation slides."""
    b = config.selection.bootstrap
    m = stratified_resamples(ix["positive_slides"], int(b.n_resamples), int(b.seed))
    return m.astype(np.float64)


def seed_spread(per_seed: pd.DataFrame) -> pd.DataFrame:
    """SD over seeds of every metric, for the models with more than one seed (run-to-run spread)."""
    metrics = [c for c in per_seed.columns if c not in ("model", "label", "seed")]
    multi = per_seed.groupby("model").filter(lambda g: len(g) > 1)
    sd = multi.groupby("model")[metrics].std(ddof=1)
    sd.insert(0, "seeds", multi.groupby("model").size())
    return sd.reset_index()


def extra_counts(data: dict, ix: dict) -> dict:
    """Sizes of the extra analyses' nucleus sets (no slide ids)."""
    y = data["y"]
    neg = ix["negative_slide_nuclei"]
    return {
        "near_benign_um": float(ix.get("near_um", np.nan)),
        "benign_nuclei": int((y == 0).sum()),
        "near_benign_nuclei": int(ix["near"].sum()),
        "near_benign_nuclei_outside_focus": int(ix["near_out"].sum()),
        "large_bin": ix["bin_labels"][ix["large_bin"]],
        "carcinoma_nuclei_large_bin": int((ix["bin"] == ix["large_bin"]).sum()),
        "negative_slides_label": ix["negative_slides_label"],
        "slides_without_carcinoma_nuclei": int((~ix["positive_slides"]).sum()),
        "negative_slide_nuclei": int(neg.sum()),
        "negative_slide_nuclei_per_compartment": {
            name: int((neg & (ix["compartment"] == j)).sum())
            for j, name in enumerate(ix["compartment_names"])
        },
    }


def bootstrap_models(
    config: DictConfig,
    data: dict,
    ix: dict,
    scores: dict,
    names: list[str],
    weights: NDArray,
) -> dict[str, dict[str, NDArray]]:
    matched = matched_thresholds(config, data, scores)
    reps = {}
    for name in names:
        zs = scores[name][1]
        ts = youden_thresholds(data, name, zs)
        print(f"  bootstrap {name}")
        reps[name] = replicates(config, data, ix, zs, ts, weights, matched[name])
    return reps


def model_cis(reps: dict[str, dict[str, NDArray]], ci_level: float) -> pd.DataFrame:
    q = (1 - ci_level) / 2 * 100
    return pd.DataFrame(
        [
            {
                "model": name,
                "metric": k,
                "ci_lo": float(np.nanpercentile(v, q)),
                "ci_hi": float(np.nanpercentile(v, 100 - q)),
            }
            for name, rep in reps.items()
            for k, v in rep.items()
        ]
    )


def study_run_ids(config: DictConfig) -> set[str]:
    ids = {r for m in config.study_models.values() for r in m.training_runs}
    for m in config.existing_models.values():
        ids |= set(m.training_runs) | set(m.eval_runs)
    return ids


def test_resamples(config: DictConfig, data: dict, ix: dict) -> NDArray:
    """The canonical slide resamples, checked against the test slides."""
    b = config.bootstrap
    r = np.load(download_artifacts(b.resamples))
    assert int(r["seed"]) == int(b.resamples_seed)
    assert list(r["slide_ids"]) == data["slides"]["slide_id"].tolist(), (
        "resamples are for other slides"
    )
    assert np.array_equal(r["positive"], ix["positive_slides"]), (
        "resample strata differ"
    )
    return r["multiplicities"].astype(np.float64)


def stage_test(config: DictConfig, out: Path) -> None:
    """The test set, with the models and validation thresholds of the protocol."""
    models = compared_models(config)
    protocol = read_protocol(config, config.test_protocol, models)
    data = load_split(config, "test")
    data["thresholds"] = protocol_thresholds(protocol)
    ix = eval_index(config, data)
    ix["near_um"] = float(config.evaluation.near_benign_um)
    scores = all_scores(config, data)
    missing = [m for m in models if m not in scores]
    assert not missing, f"no test predictions of {missing}"
    scores = {m: scores[m] for m in models}
    tables = evaluate_models(config, data, ix, scores)
    write_tables(out, tables, {**split_counts(data, ix), **extra_counts(data, ix)})
    seed_spread(tables["per_seed"]).to_csv(out / "seed_spread.csv", index=False)

    weights = test_resamples(config, data, ix)
    reps = bootstrap_models(config, data, ix, scores, models, weights)
    ci = float(config.bootstrap.ci_level)
    pairs = [(m, "control") for m in models if m not in ("main", "control")]
    pairs += [(m, "main") for m in models if m != "main"]
    comp = paired_differences(reps, tables["summary"], pairs, ci)
    is_auprc = (comp["metric"] == "AUPRC") & (comp["reference"] == "control")
    comp["p_holm"] = np.nan
    comp.loc[is_auprc, "p_holm"] = holm(comp.loc[is_auprc, "p"].to_numpy())
    comp.to_csv(out / "bootstrap_comparisons.csv", index=False)
    comp[comp["reference"] == "control"].to_csv(
        out / "bootstrap_vs_control.csv", index=False
    )
    model_cis(reps, ci).to_csv(out / "bootstrap_cis.csv", index=False)
    (out / "test_protocol.json").write_text(json.dumps(protocol, indent=1))


# --------------------------------------------------------------------------
# Selection, training runs
# --------------------------------------------------------------------------


def selection(
    config: DictConfig,
    summary: pd.DataFrame,
    bins: list[str],
    boot: pd.DataFrame | None = None,
    spread: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Selection rule on validation: recall up in both smallest bins, AUPRC down by at most max_auprc_drop.

    `eligible` / `selected` are the preset rule alone. Next to it, descriptive only: the threshold-free
    small-focus AUROC, the calibrated AUPRC of low-prevalence slides and the near-focus FPR; the paired
    slide-bootstrap CI of recall_small and AUROC_small against control (`boot`); each difference in
    units of the run-to-run spread, delta / (sqrt 2 x seed SD of `selection.seed_spread_model`), the
    SD of a difference of two single-seed runs (`spread`); and a verdict separating a small-focus gain
    that costs pooled AUPRC (dominated by the large foci) from no gain or a gain from the threshold only.
    """
    s = summary.set_index("model")
    ref = s.loc["control"]
    small = [f"recall_bin_{b}" for b in bins[: int(config.evaluation.small_bins)]]
    near = [c for c in s.columns if c.startswith("FPR_out_")][:1]
    extra = ["AUROC_small", "calibrated_AUPRC_median", *near, "threshold_logit"]
    extra = [c for c in extra if c in s.columns]
    sd = None
    if spread is not None and len(spread):
        sm = str(config.selection.seed_spread_model)
        sd = spread.set_index("model").loc[sm] if sm in set(spread["model"]) else None
    rows = []
    for name in config.study_models:
        if name == "control" or name not in s.index:
            continue
        r = s.loc[name]
        d = {c: float(r[c] - ref[c]) for c in [*small, "recall_small", "AUPRC", *extra]}
        gain = all(d[c] > 0 for c in small)
        auprc_ok = d["AUPRC"] >= -float(config.selection.max_auprc_drop)
        ok = gain and auprc_ok
        if not gain:
            verdict = "none"
        elif d.get("AUROC_small", np.inf) <= 0:
            verdict = "threshold"
        else:
            verdict = "eligible" if auprc_ok else "trade-off"
        row = {
            "model": name,
            "seeds": int(r["seeds"]),
            **{f"delta_{k}": v for k, v in d.items()},
        }
        if boot is not None and len(boot):
            b = boot[boot["model"] == name].set_index("metric")
            for k in ("recall_small", "AUROC_small"):
                if k in b.index:
                    row[f"{k}_ci_lo"] = float(b.loc[k, "ci_lo"])
                    row[f"{k}_ci_hi"] = float(b.loc[k, "ci_hi"])
        if sd is not None:
            for k in ("recall_small", "AUROC_small", "AUPRC"):
                if k in sd.index and k in d and sd[k] > 0:
                    row[f"{k}_seed_units"] = d[k] / (np.sqrt(2) * float(sd[k]))
        rows.append({**row, "eligible": ok, "verdict": verdict})
    t = pd.DataFrame(rows)
    if t.empty:
        return t
    t = t.sort_values(
        ["eligible", "delta_recall_small"], ascending=[False, False], ignore_index=True
    )
    t["selected"] = t["eligible"] & (t.index < int(config.selection.max_selected))
    return t


def run_table(config: DictConfig, client: MlflowClient) -> pd.DataFrame:
    rows = []
    for name, m in config.study_models.items():
        for seed, run_id in enumerate(m.training_runs):
            run = client.get_run(run_id)
            i, met = run.info, run.data.metrics
            rows.append(
                {
                    "model": name,
                    "seed": seed,
                    "training_run": run_id,
                    "status": i.status,
                    "commit": run.data.tags.get("mlflow.source.git.commit", "")[:8],
                    "hours": (i.end_time - i.start_time) / 3.6e6
                    if i.end_time
                    else np.nan,
                    "best_epoch": met.get("best/epoch", np.nan),
                    "best_validation_loss": met.get("best/validation/loss", np.nan),
                }
            )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------


DISK_STAGES = {"geometry": stage_geometry, "predict": stage_predict}
RESULT_STAGES = {
    "foci_table": stage_foci_table,
    "evaluate": stage_evaluate,
    "fusion": stage_fusion,
    "test": stage_test,
}


@with_cli_args(["+postprocessing=foci_training/small_foci_radboud"])
@hydra.main(
    config_path="../../configs", config_name="postprocessing", version_base=None
)
@autolog
def main(config: DictConfig, logger: MLFlowLogger) -> None:
    if "test" in config.stages:
        tag_parent_run(logger.run_id, config.validation_run)
    logger.experiment.set_tag(logger.run_id, "code_commit", code_commit(*CODE))
    with TemporaryDirectory() as tmp:
        for name in config.stages:
            if name in DISK_STAGES:
                DISK_STAGES[name](config)
                continue
            out = Path(tmp, name)
            out.mkdir()
            RESULT_STAGES[name](config, out)
        preflight(Path(tmp), study_run_ids(config))
        logger.log_artifacts(tmp)


if __name__ == "__main__":
    main()
