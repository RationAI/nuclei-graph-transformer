"""Study small_foci, Wave 2 (PANDA Radboud): data preparation and validation evaluation.

Wave 1's code (`postprocessing.small_foci_radboud`) is kept unchanged (its hashes are checked against
Wave 1's test protocol); Wave 2 adds its stages here and reuses Wave 1's functions. Validation only:
the test split is not used in Wave 2.

Stages (``stages``):

``benign_table``
    Training input of A5 (benign-epithelium negatives at a higher loss weight): the benign-epithelium
    nuclei of the train-table slides (train + validation; the validation datasets never load it) with
    their position in the id-sorted nuclei, from the Wave 2 train geometry (vertex rule of the
    Radboud label masks, class 2): on carcinoma slides class 2 without a carcinoma label
    (``y_rule == 0``), on negative slides every class 2 nucleus. Columns ``slide_key`` (a hash of the
    slide id), ``slide_nuclei``, ``index`` and ``key`` (64-bit prefix of the nucleus id) only, as the
    focus table: no slide, patient or case identifier. Logged to MLflow (experiment 37) with the
    commit of this code.
``predict``
    Validation predictions of the Wave 2 arms, each at its own training commit with its resolved
    config and checkpoint (Wave 1's ``stage_predict``), after checking each run against the committed
    arm config (seed 0, data, sampler, epochs, augmentations, checkpoint rule, loss).
``evaluate``
    The Wave 1 validation protocol (``stage_extra`` of Wave 1: Youden thresholds per model, matched
    FPR to the control's Youden FPR, near-benign (<= 100 um) AUROC, recall at matched FPR,
    negative-slide FPR by compartment; stratified slide bootstrap, seed 20261205, 2,000 resamples,
    thresholds fixed; seed units from the main model's three validation seeds) for the Wave 2 arms,
    the control and the Wave 1 arms A2 and A3. Added: negative-slide FPR by compartment also at the
    matched-FPR threshold; recall at matched FPR and AUROC of the carcinoma nuclei binned by the
    carcinoma share among their 24 nearest labelled neighbours; the preset selection rule
    (configs/postprocessing/small_foci_w2_selection.yaml), applied as committed; the checkpoint-
    selection table (MLflow metric histories) and the Step 0 weight ratios.
"""

import json
import math
import os
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from itertools import pairwise
from pathlib import Path

import hydra
import mlflow
import numpy as np
import pandas as pd
import yaml
from mlflow.tracking import MlflowClient
from numpy.typing import NDArray
from omegaconf import DictConfig, OmegaConf, open_dict
from rationai.mlkit import with_cli_args
from scipy.spatial import cKDTree
from tqdm import tqdm

import postprocessing.small_foci_radboud as w1
from nuclei_graph.data.benign_epithelium import BENIGN_COLUMNS
from nuclei_graph.data.foci import nucleus_keys, slide_key
from postprocessing.small_foci_radboud import train_table
from postprocessing.tile.bootstrap_pixel_vs_nuclei import git_info


REPO = Path(__file__).parents[1]
BENIGN_CLASS = (
    2  # vertex-rule class of the label masks: 0 bg, 1 stroma, 2 benign, 3-5 Gleason
)


def code_commit() -> tuple[str, bool]:
    """HEAD of the repository and whether tracked files differ from it."""
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    dirty = subprocess.run(
        ["git", "diff", "--quiet", "HEAD", "--"], cwd=REPO, check=False
    ).returncode
    return head, dirty != 0


def benign_flags(cls: np.ndarray, y_rule: np.ndarray, is_carcinoma: bool) -> np.ndarray:
    """Benign-epithelium negatives of one slide (geometry rows)."""
    benign = cls == BENIGN_CLASS
    return benign & (y_rule == 0) if is_carcinoma else benign


def build_benign_table(config: DictConfig) -> tuple[pd.DataFrame, dict]:
    meta = train_table(config)
    gdir = Path(config.geometry_dirs.train)
    parts = []
    stats = {
        "slides": 0,
        "carcinoma_slides": 0,
        "negative_slides": 0,
        "slides_without_benign_epithelium": 0,
        "nuclei": 0,
        "benign_epithelium_carcinoma_slides": 0,
        "benign_epithelium_negative_slides": 0,
    }
    for row in tqdm(meta.itertuples(), total=len(meta), desc="benign table"):
        check = json.loads((gdir / "checks" / f"{row.slide_id}.json").read_text())
        # vertex rule == annot_label on carcinoma slides; negative slides have no label file
        # (labels 0 by the rule, as the geometry stage)
        expected = 0 if row.is_carcinoma else None
        assert check["label_mismatch"] == expected, f"slide {row.Index}: label check"
        n = pd.read_parquet(
            gdir / "nuclei" / f"{row.slide_id}.parquet",
            columns=["key", "cls", "y_rule"],
        )
        # geometry rows are in id order (nuclei sorted by id), as the training dataset's nuclei
        assert len(n) == row.nuclei_count, f"slide {row.Index}: nuclei count differs"
        assert len(n) == check["nuclei"], f"slide {row.Index}: geometry check differs"
        y_rule = n["y_rule"].to_numpy()
        if not row.is_carcinoma:
            y_rule = np.zeros_like(y_rule)  # labels are 0 on negative slides
        idx = np.flatnonzero(
            benign_flags(n["cls"].to_numpy(), y_rule, bool(row.is_carcinoma))
        )
        stats["slides"] += 1
        stats["nuclei"] += len(n)
        kind = "carcinoma" if row.is_carcinoma else "negative"
        stats[f"{kind}_slides"] += 1
        stats[f"benign_epithelium_{kind}_slides"] += len(idx)
        if len(idx) == 0:
            stats["slides_without_benign_epithelium"] += 1
            continue
        parts.append(
            pd.DataFrame(
                {
                    "slide_key": np.full(len(idx), slide_key(row.slide_id), np.uint64),
                    "slide_nuclei": np.full(len(idx), len(n), np.int32),
                    "index": idx.astype(np.int32),
                    "key": n["key"].to_numpy()[idx],
                }
            )
        )
    table = pd.concat(parts, ignore_index=True)[list(BENIGN_COLUMNS)]
    assert table["slide_key"].nunique() == len(parts), "slide_key collision"
    assert list(table.columns) == list(BENIGN_COLUMNS)
    stats |= {
        "slides_with_benign_epithelium": len(parts),
        "benign_epithelium_nuclei": len(table),
        "benign_class": BENIGN_CLASS,
    }
    return table, stats


def stage_benign_table(config: DictConfig) -> None:
    commit, dirty = code_commit()
    assert not dirty or config.benign_table.allow_dirty, (
        "commit the code before building the table"
    )
    table, stats = build_benign_table(config)
    path = Path(config.benign_table.path)
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(path, index=False)
    stats_path = path.parent / "stats.json"
    stats_path.write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))
    if not config.benign_table.log_mlflow:
        return
    mlflow.set_tracking_uri(config.mlflow_tracking_uri)
    with mlflow.start_run(
        experiment_id=str(config.metadata.experiment_id),
        run_name=str(config.benign_table.run_name),
        tags={"study": "small_foci", "role": "data", "wave": "2"},
    ) as run:
        mlflow.log_params(
            {
                "code_commit": commit,
                "code_dirty": dirty,
                "benign_class": BENIGN_CLASS,
                "geometry_closing_um": int(config.geometry.closing_um),
                "geometry_stride": int(config.geometry.stride),
                "overlap_threshold": float(config.overlap_threshold),
            }
        )
        mlflow.log_metrics(
            {k: v for k, v in stats.items() if isinstance(v, int | float)}
        )
        mlflow.log_artifact(str(path), "benign_table")
        mlflow.log_artifact(str(stats_path), "benign_table")
        mlflow.log_artifact(str(Path(__file__)), "code")
        print(
            f"benign-epithelium table: mlflow-artifacts:/{config.metadata.experiment_id}/"
            f"{run.info.run_id}/artifacts/benign_table/{path.name}"
        )


# --------------------------------------------------------------------------
# Wave 2 validation: runs, predictions
# --------------------------------------------------------------------------

CODE_W2 = (
    "postprocessing/small_foci_w2_radboud.py",
    "postprocessing/small_foci_radboud.py",
    "postprocessing/nucleus_inference_at_commit.py",
    "configs/postprocessing/small_foci_w2_radboud.yaml",
    "configs/postprocessing/small_foci_radboud.yaml",
    "configs/postprocessing/small_foci_w2_selection.yaml",
)
# resolved training-config keys that must equal the committed arm config (paths differ by machine)
CHECKED_KEYS = (
    "seed",
    "monitor",
    "checkpoint_mode",
    "trainer.max_epochs",
    "trainer.gradient_clip_val",
    "trainer.accumulate_grad_batches",
    "model.",
    "data.batch_size",
    "data.num_workers",
    "data.k",
    "data.context",
    "data.block_size",
    "data.split_",
    "data.sampler.",
    "data.dataset.crop_size_min",
    "data.dataset.crop_size_max",
    "data.dataset.alpha",
    "data.dataset.efd_order",
    "data.dataset.embedding_mode",
    "data.dataset.augmentations.",
    "data.dataset.foci",
    "data.dataset.pos_seed_mode",
    "data.dataset.benign_epithelium",
)


def flat(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out |= flat(v, f"{prefix}{k}.")
        else:
            out[f"{prefix}{k}"] = v
    return out


COMPOSE = """
import json, sys
import nuclei_graph.__main__  # code_commit / code_dirty resolvers
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
with initialize_config_dir(sys.argv[1], version_base=None, job_name="ml"):
    c = compose("ml", overrides=[sys.argv[2], "seed=0"])
print(json.dumps(OmegaConf.to_container(c, resolve=True)))
"""


def committed_arm_config(arm: str) -> dict:
    """The arm's training config as committed here (resolved, flattened; a separate process)."""
    out = subprocess.run(
        [
            sys.executable,
            "-c",
            COMPOSE,
            str(REPO / "configs"),
            f"experiment/modeling/training=nuclei_level/small_foci/{arm}",
        ],
        cwd=REPO,
        env={**os.environ, "PYTHONPATH": str(REPO)},
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return flat(json.loads(out.strip().splitlines()[-1]))


def check_arm_run(client: MlflowClient, arm: str, run_id: str, tmp: Path) -> dict:
    """The run is the committed arm: tags, status, resolved config keys, code state."""
    run = client.get_run(run_id)
    tags, params = run.data.tags, run.data.params
    assert tags.get("intervention") == arm, (
        f"{arm}: run tagged {tags.get('intervention')}"
    )
    assert tags.get("wave") == "2", f"{arm}: not a Wave 2 run"
    assert run.info.status == "FINISHED", f"{arm}: {run.info.status}"
    d = tmp / run_id
    d.mkdir(parents=True, exist_ok=True)
    trained = flat(
        yaml.safe_load(
            Path(
                client.download_artifacts(
                    run_id, "configs/config-resolved.yaml", str(d)
                )
            ).read_text()
        )
    )
    expected = committed_arm_config(arm)
    keys = {k for k in set(trained) | set(expected) if k.startswith(CHECKED_KEYS)}
    differ = sorted(
        k for k in keys if trained.get(k, "<absent>") != expected.get(k, "<absent>")
    )
    assert not differ, f"{arm}: trained config differs from the committed one: {differ}"
    commit = tags.get("mlflow.source.git.commit", "")
    if (
        "code_commit" in params
    ):  # A4 / A5 log the commit and the code state as parameters
        assert params["code_commit"] == commit, f"{arm}: commit parameter != tag"
        assert params["code_dirty"] == "False", f"{arm}: trained from a dirty checkout"
    return {
        "arm": arm,
        "run": run_id,
        "commit": commit[:8],
        "code_dirty": params.get("code_dirty", "not logged"),
        "seed": trained["seed"],
        "config_keys_checked": len(keys),
        "hours": round((run.info.end_time - run.info.start_time) / 3.6e6, 1),
    }


def arm_runs(config: DictConfig) -> dict[str, str]:
    runs = {}
    for arm, m in config.w2.arms.items():
        assert len(m.training_runs) == 1, f"{arm}: one training run (seed 0) expected"
        runs[str(arm)] = str(m.training_runs[0])
    return runs


def stage_predict_w2(config: DictConfig) -> None:
    assert config.split == "validation", "Wave 2 is validation only"
    client = MlflowClient()
    tmp = Path(config.tmp_dir)
    checks = [
        check_arm_run(client, arm, run, tmp) for arm, run in arm_runs(config).items()
    ]
    print(pd.DataFrame(checks).to_string(index=False))
    sub = config.copy()
    with open_dict(sub):
        sub.study_models = config.w2.arms
        sub.predictions_dir = config.w2.predictions_dir
    Path(sub.predictions_dir).mkdir(parents=True, exist_ok=True)
    w1.stage_predict(sub)


# --------------------------------------------------------------------------
# Wave 2 validation: added metrics (as extensions of Wave 1's metric sets)
# --------------------------------------------------------------------------

W1_EXTRA_RATIOS = w1.extra_ratios
W1_AUROC_GROUPS = w1.auroc_groups
W1_BOOTSTRAP_GROUPS = w1.bootstrap_groups


def w2_extra_ratios(
    ix: dict, y: NDArray, hit: NDArray, hit_m: NDArray | None
) -> dict[str, tuple[NDArray[np.bool_], NDArray[np.bool_]]]:
    """Wave 1's threshold metrics plus Wave 2's at the matched-FPR threshold.

    Added: the negative-slide FPR (total and per compartment, with the compartments' shares of the
    false positives) and the recall of the carcinoma nuclei of each neighbour-share bin.
    """
    out = W1_EXTRA_RATIOS(ix, y, hit, hit_m)
    if hit_m is None:
        return out
    neg = ix["negative_slide_nuclei"]
    fp = neg & hit_m
    out["FPR_neg_mFPR"] = (fp, neg)
    for j, name in enumerate(ix["compartment_names"]):
        sel = neg & (ix["compartment"] == j)
        out[f"FPR_neg_{name}_mFPR"] = (fp & sel, sel)
        out[f"FPshare_neg_{name}_mFPR"] = (fp & sel, fp)
    for b, lab in enumerate(ix["share_labels"]):
        sel = ix["share_bin"] == b
        out[f"recall_share_{lab}_mFPR"] = (sel & hit_m, sel)
    return out


def w2_auroc_groups(ix: dict) -> dict[str, tuple[NDArray[np.bool_], str]]:
    """Wave 1's AUROC groups plus each neighbour-share bin against all benign nuclei."""
    groups = W1_AUROC_GROUPS(ix)
    for b, lab in enumerate(ix["share_labels"]):
        groups[f"AUROC_share_{lab}"] = (ix["share_bin"] == b, "all")
    return groups


def w2_bootstrap_groups(ix: dict) -> list[str]:
    return [
        *W1_BOOTSTRAP_GROUPS(ix),
        *(f"AUROC_share_{lab}" for lab in ix["share_labels"]),
    ]


@contextmanager
def wave2_metrics() -> Iterator[None]:
    """Wave 1's seed_metrics / replicates with the Wave 2 metric sets (Wave 1's file unchanged)."""
    w1.extra_ratios = w2_extra_ratios
    w1.auroc_groups = w2_auroc_groups
    w1.bootstrap_groups = w2_bootstrap_groups
    try:
        yield
    finally:
        w1.extra_ratios = W1_EXTRA_RATIOS
        w1.auroc_groups = W1_AUROC_GROUPS
        w1.bootstrap_groups = W1_BOOTSTRAP_GROUPS


def neighbour_share(config: DictConfig, data: dict) -> tuple[NDArray, dict]:
    """Per carcinoma nucleus: carcinoma share among its k nearest labelled neighbours.

    Neighbours within the slide, itself excluded; NaN for the other nuclei. Centroids in um (mpp
    of the slide table).
    """
    k = int(config.w2.neighbour_k)
    y, slide = data["y"], data["slide"]
    starts = np.r_[0, np.cumsum(np.bincount(slide, minlength=len(data["slides"])))]
    share = np.full(len(y), np.nan, np.float32)
    self_found = rows = 0
    for s, row in enumerate(
        tqdm(data["slides"].itertuples(), total=len(data["slides"]), desc="neighbours")
    ):
        lo, hi = int(starts[s]), int(starts[s + 1])
        car = np.flatnonzero(y[lo:hi] == 1)
        if not len(car):
            continue
        nuc = pd.read_parquet(row.slide_nuclei_path, columns=["id", "centroid"])
        keys = nucleus_keys(nuc["id"].to_numpy())
        order = np.argsort(keys, kind="stable")
        assert np.array_equal(keys[order], data["key"][lo:hi]), (
            f"slide {s}: nuclei differ"
        )
        assert hi - lo > k, f"slide {s}: fewer than {k + 1} nuclei"
        xy = np.stack(nuc["centroid"].to_numpy()[order]).astype(np.float64)
        xy *= np.array([float(row.mpp_x), float(row.mpp_y)])
        _, nb = cKDTree(xy).query(xy[car], k=k + 1)
        drop = nb == car[:, None]
        has_self = drop.any(1)
        drop[~has_self, -1] = (
            True  # duplicate centroid: self not returned, drop the farthest
        )
        assert (drop.sum(1) == 1).all()
        self_found += int(has_self.sum())
        rows += len(car)
        share[lo + car] = (y[lo:hi][nb[~drop].reshape(len(car), k)] == 1).mean(1)
    return share, {"carcinoma_nuclei": rows, "self_among_neighbours": self_found}


def share_bins(config: DictConfig, share: NDArray) -> tuple[NDArray, list[str]]:
    edges = np.asarray(config.w2.neighbour_share_bins, float)
    assert edges[0] == 0.0 and edges[-1] == 1.0
    b = np.full(len(share), -1, np.int8)
    ok = np.isfinite(share)
    b[ok] = np.clip(
        np.searchsorted(edges, share[ok], side="right") - 1, 0, len(edges) - 2
    )
    labels = [f"{lo:g}-{hi:g}" for lo, hi in pairwise(edges)]
    return b, labels


# --------------------------------------------------------------------------
# Wave 2 validation: evaluation
# --------------------------------------------------------------------------


def read_logits(path: Path, data: dict, what: str) -> NDArray[np.float32]:
    assert path.exists(), f"{what}: no validation predictions ({path.name})"
    df = w1.aligned(
        data, pd.read_parquet(path, columns=["slide", "key", "logit"]), what
    )
    return df["logit"].to_numpy(np.float32)


def w2_scores(config: DictConfig, data: dict) -> dict:
    """{model: (label, logits per seed)} of the compared models.

    main (3 seeds, re-predicted at 96860cec: seed units), the Wave 1 control, A2 and A3 (Wave 1's
    predictions) and the Wave 2 arms (seed 0).
    """
    m = config.existing_models.main
    scores = {"main": (str(m.label), w1.existing_scores(config, "main", data))}
    assert len(scores["main"][1]) == 3
    wave1_dir = Path(config.w2.wave1_predictions_dir)
    for name in config.w2.wave1_models:
        sm = config.study_models[name]
        (run,) = sm.training_runs
        scores[str(name)] = (
            str(sm.label),
            [read_logits(wave1_dir / f"{run}_validation.parquet", data, str(name))],
        )
    for arm, run in arm_runs(config).items():
        path = Path(config.w2.predictions_dir) / f"{run}_validation.parquet"
        scores[arm] = (str(config.w2.arms[arm].label), [read_logits(path, data, arm)])
    return scores


def selection_rule() -> dict:
    return yaml.safe_load(
        (REPO / "configs/postprocessing/small_foci_w2_selection.yaml").read_text()
    )


def with_seed_units(comp: pd.DataFrame, sd: pd.Series) -> pd.DataFrame:
    """Seed units: difference / (sqrt(2) x SD over the main model's three validation seeds)."""
    s = comp["metric"].map(sd).astype(float)
    comp = comp.copy()
    comp["main_seed_sd"] = s
    with np.errstate(divide="ignore", invalid="ignore"):
        comp["seed_units"] = comp["difference"] / (math.sqrt(2) * s)
    return comp


def apply_selection(rule: dict, comp: pd.DataFrame, arms: list[str]) -> pd.DataFrame:
    """The committed rule, against the committed reference, criterion by criterion."""
    ref = rule["reference"]
    rows = []
    for arm in arms:
        c = comp[(comp["model"] == arm) & (comp["reference"] == ref)].set_index(
            "metric"
        )
        for name, crit in rule["criteria"].items():
            r = c.loc[crit["metric"]]
            d, u, lo = float(r["difference"]), float(r["seed_units"]), float(r["ci_lo"])
            if name == "small_focus_recall":
                ok = d >= crit["min_difference"] and u > crit["min_seed_units"]
                need = f"diff >= {crit['min_difference']} and units > {crit['min_seed_units']}"
            elif name == "large_focus_recall":
                ok = u >= crit["min_seed_units"]
                need = f"units >= {crit['min_seed_units']}"
            elif name == "negative_slide_fpr":
                ok = lo <= 0.0
                need = "95% CI lower bound <= 0"
            elif name == "auprc":
                ok = d >= crit["min_difference"]
                need = f"diff >= {crit['min_difference']}"
            else:
                raise ValueError(f"unknown criterion {name}")
            rows.append(
                {
                    "arm": arm,
                    "criterion": name,
                    "metric": crit["metric"],
                    "difference": d,
                    "ci_lo": lo,
                    "ci_hi": float(r["ci_hi"]),
                    "seed_units": u,
                    "requirement": need,
                    "pass": bool(ok),
                }
            )
    out = pd.DataFrame(rows)
    verdict = out.groupby("arm", sort=False)["pass"].all().rename("qualifies")
    return out.merge(verdict.reset_index(), on="arm")


def checkpoint_table(client: MlflowClient, runs: dict[str, str]) -> pd.DataFrame:
    """Checkpoint selection per run, from the MLflow metric histories.

    The selected checkpoint (validation/loss, min) and the validation AUPRC there, at its best and
    at the last epoch.
    """
    rows = []
    for name, run in runs.items():
        hist = {
            k: sorted(client.get_metric_history(run, k), key=lambda m: m.step)
            for k in ("validation/AUPRC", "validation/loss", "epoch")
        }
        ep_steps = np.array([m.step for m in hist["epoch"]])
        ep_vals = np.array([m.value for m in hist["epoch"]])

        def epoch_at(
            step: int, ep_steps: NDArray = ep_steps, ep_vals: NDArray = ep_vals
        ) -> int:
            return int(ep_vals[np.searchsorted(ep_steps, step, side="right") - 1])

        auprc = {epoch_at(m.step): m.value for m in hist["validation/AUPRC"]}
        loss = {epoch_at(m.step): m.value for m in hist["validation/loss"]}
        assert len(auprc) == len(hist["validation/AUPRC"]), f"{name}: epochs repeat"
        files = [f.path for f in client.list_artifacts(run, "checkpoints")]
        assert len(files) == 1, f"{name}: {len(files)} checkpoints"
        selected = int(w1.CKPT_EPOCH.search(files[0]).group(1))
        argmin = min(loss, key=lambda e: (loss[e], e))
        best = max(auprc, key=lambda e: (auprc[e], -e))
        last = max(auprc)
        rows.append(
            {
                "model": name,
                "run": run[:8],
                "validation_epochs": len(auprc),
                "selected_epoch": selected,
                "argmin_loss_epoch": argmin,
                "validation_loss_selected": loss[selected],
                "AUPRC_selected": auprc[selected],
                "best_AUPRC": auprc[best],
                "best_AUPRC_epoch": best,
                "final_epoch": last,
                "AUPRC_final": auprc[last],
                "best_minus_selected": auprc[best] - auprc[selected],
            }
        )
    return pd.DataFrame(rows)


def weight_ratios(config: DictConfig) -> pd.DataFrame:
    """Positive / negative loss-weight ratio per training batch (Step 0, 200 batches of seed 0)."""
    s = pd.read_csv(Path(config.w2.step0_dir) / "batch_ratio_summary.csv")
    s = s.rename(columns={"arm": "model", "50%": "median", "10%": "p10", "90%": "p90"})
    names = {
        "control": "control",
        "A2": "a2_focus_weight",
        "A4": "a4_floored_focus_weight",
        "A5": "a5_floored_focus_weight_benign_epithelium",
    }
    s["model"] = s["model"].map(names)
    note = "no fixed weights (per-nucleus modulation by the prediction)"
    extra = pd.DataFrame(
        [
            {"model": "a7_focal", "note": note},
            {
                "model": "a3_crop_balanced",
                "note": "per-crop class balance (not in Step 0)",
            },
        ]
    )
    return pd.concat(
        [s[["model", "pooled", "median", "p10", "p90"]], extra], ignore_index=True
    )


REPORT_METRICS = (  # (section, metric)
    ("main", "AUPRC"),
    ("main", "AUROC"),
    ("main", "calibrated_AUPRC_median"),
    ("main", "recall"),
    ("main", "FPR"),
    ("main", "recall_small"),
    ("main", "FPR_negative_slides"),
    ("1a near-benign AUROC", "AUROC_small"),
    ("1a near-benign AUROC", "AUROC_near_small"),
    ("1a near-benign AUROC", "AUROC_nearout_small"),
    ("1a near-benign AUROC", "AUROC_near_bin_0-0.001"),
    ("1a near-benign AUROC", "AUROC_near_bin_0.001-0.003"),
    ("1a near-benign AUROC", "AUROC_near_bin_1-3"),
    ("1b matched FPR", "recall_small_mFPR"),
    ("1b matched FPR", "recall_bin_0-0.001_mFPR"),
    ("1b matched FPR", "recall_bin_0.001-0.003_mFPR"),
    ("1b matched FPR", "recall_large_mFPR"),
    ("1b matched FPR", "FPR_mFPR"),
    ("1c negative slides, Youden", "FPR_neg"),
    ("1c negative slides, Youden", "FPR_neg_benign_epithelium"),
    ("1c negative slides, Youden", "FPR_neg_stroma"),
    ("1c negative slides, Youden", "FPR_neg_other"),
    ("1c negative slides, Youden", "FPshare_neg_benign_epithelium"),
    ("1c negative slides, matched FPR", "FPR_neg_mFPR"),
    ("1c negative slides, matched FPR", "FPR_neg_benign_epithelium_mFPR"),
    ("1c negative slides, matched FPR", "FPR_neg_stroma_mFPR"),
    ("1c negative slides, matched FPR", "FPR_neg_other_mFPR"),
    ("1c negative slides, matched FPR", "FPshare_neg_benign_epithelium_mFPR"),
)


def share_metrics(labels: list[str]) -> list[tuple[str, str]]:
    sec = "24-NN carcinoma share"
    return [(sec, f"recall_share_{lab}_mFPR") for lab in labels] + [
        (sec, f"AUROC_share_{lab}") for lab in labels
    ]


def fmt(v: float, digits: int = 4) -> str:
    return "-" if v is None or not np.isfinite(v) else f"{v:.{digits}f}"


def arm_table(
    arm: str,
    summary: pd.DataFrame,
    comp: pd.DataFrame,
    metrics: list[tuple[str, str]],
    refs: tuple[str, ...] = ("control", "a2_focus_weight"),
) -> pd.DataFrame:
    """One arm against its references.

    Its value, and per reference the reference's value, the difference with its 95 % bootstrap
    interval and the difference in seed units.
    """
    summ = summary.set_index("model")
    rows = []
    for section, k in metrics:
        if k not in summ.columns:
            continue
        row = {"section": section, "metric": k, arm: fmt(summ.loc[arm, k])}
        for ref in refs:
            c = comp[
                (comp["model"] == arm)
                & (comp["reference"] == ref)
                & (comp["metric"] == k)
            ]
            row[ref] = fmt(summ.loc[ref, k])
            if len(c):
                r = c.iloc[0]
                row[f"diff vs {ref} [95% CI]"] = (
                    f"{r['difference']:+.4f} [{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}]"
                )
                row[f"units vs {ref}"] = fmt(r["seed_units"], 1)
            else:
                row[f"diff vs {ref} [95% CI]"] = "-"
                row[f"units vs {ref}"] = "-"
        rows.append(row)
    return pd.DataFrame(rows)


def stage_evaluate_w2(config: DictConfig) -> None:
    assert config.split == "validation", "Wave 2 is validation only"
    rule = selection_rule()
    b = config.selection.bootstrap
    assert int(b.seed) == 20261205 and int(b.n_resamples) == 2000, (
        "Wave 1 validation bootstrap"
    )
    assert (
        rule["reference"] == str(config.evaluation.matched_fpr_reference) == "control"
    )
    arms = list(arm_runs(config))
    assert sorted(arms) == sorted(rule["arms"]), "arms differ from the committed rule"
    client = MlflowClient()
    out = Path(config.w2.results_dir)
    out.mkdir(parents=True, exist_ok=True)
    checks = pd.DataFrame(
        [
            check_arm_run(client, a, r, Path(config.tmp_dir))
            for a, r in arm_runs(config).items()
        ]
    )
    checks.assign(run=checks["run"].str[:8]).to_csv(out / "arm_runs.csv", index=False)

    data = w1.load_split(config, "validation")
    ix = w1.eval_index(config, data)
    ix["near_um"] = float(config.evaluation.near_benign_um)
    share, share_counts = neighbour_share(config, data)
    ix["share_bin"], ix["share_labels"] = share_bins(config, share)
    scores = w2_scores(config, data)
    with wave2_metrics():
        tables = w1.evaluate_models(config, data, ix, scores)
        counts = {
            **w1.split_counts(data, ix),
            **w1.extra_counts(data, ix),
            "neighbour_k": int(config.w2.neighbour_k),
            "carcinoma_nuclei_per_share_bin": {
                lab: int((ix["share_bin"] == j).sum())
                for j, lab in enumerate(ix["share_labels"])
            },
            **{f"neighbours_{k}": v for k, v in share_counts.items()},
        }
        w1.write_tables(out, tables, counts)
        spread = w1.seed_spread(tables["per_seed"])
        spread.to_csv(out / "seed_spread.csv", index=False)
        sd = spread.set_index("model").loc["main"]
        weights = w1.validation_resamples(config, data, ix)
        compared = ["control", *config.w2.wave1_models[1:], *arms]
        reps = w1.bootstrap_models(
            config, data, ix, scores, list(dict.fromkeys(compared)), weights
        )
    pairs = [(a, ref) for a in arms for ref in ("control", *config.w2.wave1_models[1:])]
    pairs += [(m, "control") for m in config.w2.wave1_models[1:]]
    pairs += [
        ("a5_floored_focus_weight_benign_epithelium", "a4_floored_focus_weight"),
        ("a7_focal", "a4_floored_focus_weight"),
        ("a7_focal", "a5_floored_focus_weight_benign_epithelium"),
    ]
    ci = float(config.bootstrap.ci_level)
    comp = with_seed_units(
        w1.paired_differences(reps, tables["summary"], pairs, ci), sd
    )
    comp.to_csv(out / "bootstrap_differences.csv", index=False)
    w1.model_cis(reps, ci).to_csv(out / "bootstrap_cis.csv", index=False)
    for f in ("thresholds.json", "thresholds_matched_fpr.json"):
        (out / f).write_text((Path(config.write_path) / f).read_text())

    sel = apply_selection(rule, comp, arms)
    sel.to_csv(out / "selection.csv", index=False)
    runs = {
        name: str(config.study_models[name].training_runs[0])
        for name in config.w2.wave1_models
    } | arm_runs(config)
    ckpt = checkpoint_table(client, runs)
    ckpt.to_csv(out / "checkpoint_selection.csv", index=False)
    ratios = weight_ratios(config)
    ratios.to_csv(out / "weight_ratios.csv", index=False)

    metrics = [*REPORT_METRICS, *share_metrics(ix["share_labels"])]
    lines = [
        "# small_foci Wave 2: validation evaluation (seed 0)",
        "",
        (
            "Matched FPR target (control, Youden): "
            f"{json.loads((out / 'thresholds_matched_fpr.json').read_text())['target_fpr']:.5f}. "
            "Bootstrap: stratified slide resamples, seed 20261205, 2,000; thresholds fixed. "
            "Seed units: difference / (sqrt 2 x SD of the main model's three validation seeds)."
        ),
        "",
        "## Runs",
        "",
        w1.md(checks.assign(run=checks["run"].str[:8])),
        "",
    ]
    for arm in arms:
        t = arm_table(arm, tables["summary"], comp, metrics)
        t.to_csv(out / f"arm_{arm}.csv", index=False)
        lines += [f"## {arm}", "", w1.md(t), ""]
    lines += ["## Selection rule (committed)", "", w1.md(sel), ""]
    lines += ["## Checkpoint selection", "", w1.md(ckpt), ""]
    lines += [
        "## Positive / negative loss-weight ratio (Step 0)",
        "",
        w1.md(ratios),
        "",
    ]
    (out / "report.md").write_text("\n".join(lines))
    print("\n".join(lines))
    if config.w2.log_mlflow:
        allowed = set(runs.values()) | w1.study_run_ids(config)
        w1.preflight(out, allowed)
        with mlflow.start_run(
            experiment_id=str(config.metadata.experiment_id),
            run_name=str(config.w2.run_name),
            tags={
                "study": "small_foci",
                "role": "evaluation",
                "wave": "2",
                "mlflow.note.content": str(config.w2.run_description),
                **git_info(*CODE_W2),
            },
        ) as run:
            mlflow.log_params(
                {
                    "bootstrap_seed": int(b.seed),
                    "bootstrap_resamples": int(b.n_resamples),
                    "neighbour_k": int(config.w2.neighbour_k),
                    **{f"run_{k}": v for k, v in runs.items()},
                }
            )
            for f in CODE_W2:
                mlflow.log_artifact(str(REPO / f), "code")
            mlflow.log_artifacts(str(out), "results")
            print(f"MLflow run {run.info.run_id}")


STAGES = {
    "benign_table": stage_benign_table,
    "predict": stage_predict_w2,
    "evaluate": stage_evaluate_w2,
}


@with_cli_args(["+postprocessing=small_foci_w2_radboud"])
@hydra.main(config_path="../configs", config_name="postprocessing", version_base=None)
def main(config: DictConfig) -> None:
    OmegaConf.resolve(config)
    mlflow.set_tracking_uri(config.mlflow_tracking_uri)
    for stage in config.stages:
        print(f"== {stage}")
        STAGES[stage](config)


if __name__ == "__main__":
    main()
