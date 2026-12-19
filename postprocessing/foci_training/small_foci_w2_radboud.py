"""Second wave of the small-foci interventions (PANDA Radboud).

Uses the functions and the evaluation protocol of `postprocessing.foci_training.small_foci_radboud`.

Stages:
    benign_table         benign-epithelium nuclei of the train-table slides, the training input of
                         the arm with a higher weight on them, keyed by a hash of the slide id
    existing_validation  validation predictions of the existing seeds, for the seed spread (disk)
    predict, evaluate    validation of the arms at their own commits; adds recall and AUROC by the
                         local carcinoma share, applies the selection rule of
                         `small_foci_w2_selection.yaml` and writes the test protocol
    test_geometry, predict_test, test
                         the test evaluation under `w2.test_protocol`

    python -m postprocessing.foci_training.small_foci_w2_radboud stages=[benign_table]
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
from tempfile import TemporaryDirectory

import hydra
import numpy as np
import pandas as pd
import yaml
from mlflow.artifacts import download_artifacts
from mlflow.tracking import MlflowClient
from numpy.typing import NDArray
from omegaconf import DictConfig, open_dict
from rationai.mlkit import autolog, with_cli_args
from rationai.mlkit.lightning.loggers import MLFlowLogger
from scipy.spatial import cKDTree
from tqdm import tqdm

import postprocessing.foci_training.small_foci_radboud as w1
from nuclei_graph.data.benign_epithelium import BENIGN_COLUMNS
from nuclei_graph.data.foci import nucleus_keys, slide_key
from nuclei_graph.mlflow_utils import tag_parent_run
from postprocessing.common import REPO, code_commit
from postprocessing.foci.foci_radboud import preflight
from postprocessing.foci_training.small_foci_radboud import train_table


BENIGN_CLASS = (
    2  # vertex-rule class of the label masks: 0 bg, 1 stroma, 2 benign, 3-5 Gleason
)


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


def stage_benign_table(config: DictConfig, out: Path) -> None:
    table, stats = build_benign_table(config)
    table.to_parquet(out / "radboud_train_benign_epithelium.parquet", index=False)
    (out / "stats.json").write_text(json.dumps(stats, indent=1))


# --------------------------------------------------------------------------
# Wave 2 validation: runs, predictions
# --------------------------------------------------------------------------

CODE_W2 = (
    "postprocessing/foci_training/small_foci_w2_radboud.py",
    "postprocessing/foci_training/small_foci_radboud.py",
    "postprocessing/foci/foci_radboud.py",
    "postprocessing/workers/nucleus_inference_at_commit.py",
    "configs/postprocessing/foci_training/small_foci_w2_radboud.yaml",
    "configs/postprocessing/foci_training/small_foci_radboud.yaml",
    "configs/postprocessing/foci_training/small_foci_w2_selection.yaml",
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


def check_arm_run(client: MlflowClient, arm: str, run_id: str) -> dict:
    """The run is the committed arm: tags, status, resolved config keys, code state."""
    run = client.get_run(run_id)
    tags, params = run.data.tags, run.data.params
    assert tags.get("intervention") == arm, (
        f"{arm}: run tagged {tags.get('intervention')}"
    )
    assert tags.get("wave") == "2", f"{arm}: not a Wave 2 run"
    assert run.info.status == "FINISHED", f"{arm}: {run.info.status}"
    trained = download_artifacts(
        run_id=run_id, artifact_path="configs/config-resolved.yaml"
    )
    trained = flat(yaml.safe_load(Path(trained).read_text()))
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


def stage_existing_validation(config: DictConfig) -> None:
    """Validation predictions of the main model, with the code of its evaluation runs."""
    m = config.existing_models.main
    (commit,) = set(m.eval_commits)
    out_dir = Path(config.existing_inference_cache) / commit
    out_dir.mkdir(parents=True, exist_ok=True)
    runs, outputs = [], []
    for train, eval_run in zip(m.training_runs, m.eval_runs, strict=True):
        model_dir = Path(config.existing_models_dir) / eval_run
        cfg = yaml.safe_load((model_dir / "config.yaml").read_text())
        assert f"/{train}/" in cfg["checkpoint"], f"{eval_run[:8]}: other training run"
        files = {"checkpoint": "checkpoint.ckpt", "config": "config.yaml"}
        runs.append({k: str(model_dir / name) for k, name in files.items()})
        outputs.append(out_dir / f"{train}_validation.parquet")
    slides = w1.validation_slides(config)
    w1.predict_at_commit(config, commit, slides, runs, outputs, "main_validation")


def stage_predict_w2(config: DictConfig) -> None:
    assert config.split == "validation", "Wave 2 is validation only"
    client = MlflowClient()
    checks = [check_arm_run(client, arm, run) for arm, run in arm_runs(config).items()]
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
    small3 = np.isin(ix["bin"], ix["small3_bins"])
    out["recall_small3"] = (small3 & hit, small3)
    if hit_m is None:
        return out
    out["recall_small3_mFPR"] = (small3 & hit_m, small3)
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
    small3 = np.isin(ix["bin"], ix["small3_bins"])
    groups["AUROC_small3"] = (small3, "all")
    groups["AUROC_near_small3"] = (small3, "near")
    for b, lab in enumerate(ix["share_labels"]):
        groups[f"AUROC_share_{lab}"] = (ix["share_bin"] == b, "all")
    return groups


def w2_bootstrap_groups(ix: dict) -> list[str]:
    return [
        *W1_BOOTSTRAP_GROUPS(ix),
        "AUROC_small3",
        "AUROC_near_small3",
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


def prepare_index(config: DictConfig, data: dict) -> tuple[dict, dict]:
    """Wave 1's evaluation index plus the Wave 2 sets (neighbour-share bins, small foci < 0.01)."""
    ix = w1.eval_index(config, data)
    ix["near_um"] = float(config.evaluation.near_benign_um)
    share, share_counts = neighbour_share(config, data)
    ix["share_bin"], ix["share_labels"] = share_bins(config, share)
    edges = np.asarray(config.evaluation.area_bins_mm2, float)
    ix["small3_bins"] = [
        b
        for b in range(len(edges) - 1)
        if edges[b + 1] <= float(config.w2.small3_max_mm2)
    ]
    assert ix["small3_bins"] == [0, 1, 2], ix["small3_bins"]
    return ix, share_counts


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
        (
            REPO / "configs/postprocessing/foci_training/small_foci_w2_selection.yaml"
        ).read_text()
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
    s = pd.read_csv(download_artifacts(config.w2.batch_ratios))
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


def stage_evaluate_w2(config: DictConfig, out: Path) -> None:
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
    checks = [check_arm_run(client, a, r) for a, r in arm_runs(config).items()]
    pd.DataFrame(checks).to_csv(out / "arm_runs.csv", index=False)

    data = w1.load_split(config, "validation")
    ix, share_counts = prepare_index(config, data)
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
    w1.write_thresholds(out, data)
    protocol = {
        **w1.test_protocol(config, data, list(TEST_MODELS)),
        "training_runs": test_runs(config),
        "w2": test_settings(config),
    }
    (out / "test_protocol_w2.json").write_text(json.dumps(protocol, indent=1))

    apply_selection(rule, comp, arms).to_csv(out / "selection.csv", index=False)
    runs = {
        name: str(config.study_models[name].training_runs[0])
        for name in config.w2.wave1_models
    } | arm_runs(config)
    checkpoint_table(client, runs).to_csv(out / "checkpoint_selection.csv", index=False)
    weight_ratios(config).to_csv(out / "weight_ratios.csv", index=False)


# --------------------------------------------------------------------------
# Wave 2 test: geometry, predictions, evaluation under the protocol
# --------------------------------------------------------------------------

TEST_MODELS = (
    "control",
    "a7_focal",
    "a4_floored_focus_weight",
    "a5_floored_focus_weight_benign_epithelium",
)


def test_runs(config: DictConfig) -> dict[str, str]:
    return {"control": str(config.study_models.control.training_runs[0])} | arm_runs(
        config
    )


def test_settings(config: DictConfig) -> dict:
    return {
        "small3_max_mm2": float(config.w2.small3_max_mm2),
        "neighbour_k": int(config.w2.neighbour_k),
        "neighbour_share_bins": list(config.w2.neighbour_share_bins),
    }


def test_protocol_w2(config: DictConfig) -> dict:
    protocol = w1.read_protocol(config, config.w2.test_protocol, list(TEST_MODELS))
    assert protocol["training_runs"] == test_runs(config)
    assert protocol["w2"] == test_settings(config)
    return protocol


def stage_test_geometry(config: DictConfig) -> None:
    """Per-nucleus focus and signed distance of the test slides (closing 50 um), as 7287d498."""
    meta = w1.test_slides(config)
    g = config.geometry
    out_dir = Path(config.geometry_dirs.test)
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
    with w1.mp.get_context("spawn").Pool(
        int(config.w2.geometry_workers), maxtasksperchild=20
    ) as pool:
        checks = list(
            tqdm(
                pool.imap_unordered(w1.slide_geometry, jobs),
                total=len(jobs),
                desc="test geometry",
            )
        )
    checks = pd.DataFrame(checks).sort_values("slide", ignore_index=True)
    bad = checks["label_mismatch"].fillna(0).astype(int)
    assert (bad == 0).all(), f"vertex rule != label on {int((bad > 0).sum())} slides"
    print(
        f"test geometry: {len(checks)} slides, {int(checks['nuclei'].sum()):,} nuclei, "
        f"{int(checks['rule_carcinoma'].sum()):,} carcinoma nuclei"
    )


def stage_predict_test(config: DictConfig) -> None:
    """Test predictions of the control and the arms, each at its own training commit."""
    test_protocol_w2(config)  # fixed on validation before test is predicted
    sub = config.copy()
    with open_dict(sub):
        sub.split = "test"
        sub.study_models = {"control": config.study_models.control} | dict(
            config.w2.arms
        )
        sub.predictions_dir = config.w2.predictions_dir
    w1.stage_predict(sub)


def stage_test_w2(config: DictConfig, out: Path) -> None:
    """The test set, with the models and validation thresholds of the protocol."""
    protocol = test_protocol_w2(config)
    data = w1.load_split(config, "test")
    data["thresholds"] = w1.protocol_thresholds(protocol)
    ix, share_counts = prepare_index(config, data)
    scores = {}
    for name, run in protocol["training_runs"].items():
        path = Path(config.w2.predictions_dir) / f"{run}_test.parquet"
        label = (
            str(config.study_models.control.label)
            if name == "control"
            else str(config.w2.arms[name].label)
        )
        scores[name] = (label, [read_logits(path, data, name)])
    weights = w1.test_resamples(config, data, ix)
    with wave2_metrics():
        tables = w1.evaluate_models(config, data, ix, scores)
        counts = {
            **w1.split_counts(data, ix),
            **w1.extra_counts(data, ix),
            "carcinoma_nuclei_small3": int(np.isin(ix["bin"], ix["small3_bins"]).sum()),
            **{f"neighbours_{k}": v for k, v in share_counts.items()},
        }
        w1.write_tables(out, tables, counts)
        reps = w1.bootstrap_models(config, data, ix, scores, list(TEST_MODELS), weights)
    ci = float(config.bootstrap.ci_level)
    pairs = [(m, "control") for m in TEST_MODELS if m != "control"]
    comp = w1.paired_differences(reps, tables["summary"], pairs, ci)
    comp.to_csv(out / "bootstrap_vs_control.csv", index=False)
    w1.model_cis(reps, ci).to_csv(out / "bootstrap_cis.csv", index=False)
    (out / "test_protocol_w2.json").write_text(json.dumps(protocol, indent=1))


DISK_STAGES = {
    "existing_validation": stage_existing_validation,
    "predict": stage_predict_w2,
    "test_geometry": stage_test_geometry,
    "predict_test": stage_predict_test,
}
RESULT_STAGES = {
    "benign_table": stage_benign_table,
    "evaluate": stage_evaluate_w2,
    "test": stage_test_w2,
}


@with_cli_args(["+postprocessing=foci_training/small_foci_w2_radboud"])
@hydra.main(
    config_path="../../configs", config_name="postprocessing", version_base=None
)
@autolog
def main(config: DictConfig, logger: MLFlowLogger) -> None:
    if "test" in config.stages:
        tag_parent_run(logger.run_id, config.validation_run)
    logger.experiment.set_tag(logger.run_id, "code_commit", code_commit(*CODE_W2))
    with TemporaryDirectory() as tmp:
        for name in config.stages:
            if name in DISK_STAGES:
                DISK_STAGES[name](config)
                continue
            out = Path(tmp, name)
            out.mkdir()
            RESULT_STAGES[name](config, out)
        preflight(Path(tmp), w1.study_run_ids(config) | set(arm_runs(config).values()))
        logger.log_artifacts(tmp)


if __name__ == "__main__":
    main()
