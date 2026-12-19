"""Per-slide error analysis of the nucleus-level shape model on the PANDA Radboud test set.

Tests whether the scores of carcinoma nuclei shift down on slides with little carcinoma, as seen
per patient on MMCI, also within grade groups. Thresholds are chosen on the validation nuclei,
predicted with the code of the evaluation runs if not stored. Per slide: AUPRC, calibrated AUPRC,
AUROC, recall and false positive rate; then summaries by prevalence and their correlation.

Slide ids are public PANDA image ids.
"""

import json
import os
import re
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import hydra
import numpy as np
import pandas as pd
import yaml
from mlflow.artifacts import download_artifacts
from mlflow.tracking import MlflowClient
from numpy.typing import NDArray
from omegaconf import DictConfig, OmegaConf
from rationai.mlkit import autolog, with_cli_args
from rationai.mlkit.lightning.loggers import MLFlowLogger
from scipy.stats import rankdata
from tqdm import tqdm

from nuclei_graph.data.datamodules.base import split_train_val
from postprocessing.common import REPO, code_commit
from postprocessing.comparisons.bootstrap_sources import (
    label_predictions,
    load_labels,
    load_run,
)
from postprocessing.error_analysis.patient_error_analysis_mmci import (
    calibrated_ap,
    calibration,
    operating_point,
    recall_threshold,
)
from postprocessing.error_analysis.patient_score_quantiles_mmci import youden_threshold
from postprocessing.foci.foci_radboud import HEX32, preflight
from postprocessing.main_results.nucleus_results import run_config
from postprocessing.main_results.nucleus_results_mmci import exact_metrics


CODE = (
    "postprocessing/error_analysis/slide_error_analysis_radboud.py",
    "postprocessing/workers/nucleus_inference_at_commit.py",
    "configs/postprocessing/error_analysis/slide_error_analysis_radboud.yaml",
)
INFERENCE = "postprocessing/workers/nucleus_inference_at_commit.py"
CKPT_EPOCH = re.compile(r"epoch=(\d+)")
COMMIT_TAGS = ("mlflow.source.git.commit", "code_commit", "git.commit", "git_commit")
GROUPS = ("all", "ISUP 1", "ISUP >= 2")


# --------------------------------------------------------------------------
# Runs and data
# --------------------------------------------------------------------------


def remap(path: str, config: DictConfig) -> str:
    """A path of the public cluster's project folder, as mounted here."""
    remote, local = str(config.remote_project_path), str(config.local_project_path)
    return local + path[len(remote) :] if path.startswith(remote) else path


def reference(config: DictConfig, client: MlflowClient, tmp: Path) -> dict:
    """The results run's runs, per-seed AUPRC and counts; the evaluation commit."""
    runs = pd.read_csv(
        client.download_artifacts(config.results_run, "runs.csv", str(tmp))
    )
    checks = json.loads(
        Path(
            client.download_artifacts(config.results_run, "checks.json", str(tmp))
        ).read_text()
    )
    assert list(runs["training_run"]) == list(config.training_runs), (
        "training runs differ"
    )
    assert list(runs["eval_run"]) == list(config.eval_runs), "evaluation runs differ"
    commits = []
    for e, t in zip(config.eval_runs, config.training_runs, strict=True):
        tags = client.get_run(e).data.tags
        assert tags["mlflow.parentRunId"] == t
        commit = next((tags[k] for k in COMMIT_TAGS if k in tags), None)
        assert commit, f"{e}: no commit tag among {sorted(tags)}"
        commits.append(commit.split()[0])
    assert len(set(commits)) == 1, f"evaluation runs at different commits: {commits}"
    return {
        "runs": runs,
        "counts": checks["counts"],
        "commit": commits[0],
        "checkpoint_epochs": [int(v) for v in runs["checkpoint_epoch"]],
    }


def labelled_frames(
    slides: pd.DataFrame, frames: list[pd.DataFrame], config: DictConfig
) -> tuple[NDArray, NDArray, NDArray, int]:
    """(y, slide, probs[seed]) of every nucleus (dense labels) and the unmatched count."""
    ref = frames[0][["slide", "key"]]
    for f in frames[1:]:
        assert np.array_equal(f["slide"].to_numpy(), ref["slide"].to_numpy())
        assert np.array_equal(f["key"].to_numpy(), ref["key"].to_numpy()), (
            "seeds differ"
        )
    carcinoma = slides["is_carcinoma"].to_numpy(bool)
    labels = load_labels(slides, Path(config.supervision_dir), config.label_column)
    y, unmatched = label_predictions(ref, labels, carcinoma)
    probs = np.stack([f["p"].to_numpy() for f in frames])
    return y, ref["slide"].to_numpy(), probs, unmatched


def validation_slides(config: DictConfig, cfgs: list[dict]) -> pd.DataFrame:
    keys = ("metadata", "split_size", "split_stratify_col", "split_group_col")
    assert all(
        {k: c["data"][k] for k in keys} == {k: cfgs[0]["data"][k] for k in keys}
        for c in cfgs
    )
    d0 = cfgs[0]["data"]
    train_meta = pd.read_parquet(download_artifacts(d0["metadata"]["train"]))
    _, val = split_train_val(
        train_meta, d0["split_size"], d0["split_stratify_col"], d0["split_group_col"]
    )
    val = val.sort_values("slide_id", ignore_index=True)
    val["slide_nuclei_path"] = [remap(p, config) for p in val["slide_nuclei_path"]]
    return val


def stored_validation(
    client: MlflowClient, config: DictConfig, slide_ids: list[str], tmp: Path
) -> list[pd.DataFrame] | None:
    """Validation predictions stored by a child run of every training run, if any (else None)."""
    found = []
    for t in config.training_runs:
        children = client.search_runs(
            [config.mlflow_public_experiment_id],
            filter_string=f"tags.mlflow.parentRunId = '{t}'",
            max_results=200,
        )
        hit = None
        for child in children:
            for art in ("predictions", "nuclei_predictions"):
                names = {
                    Path(f.path).stem
                    for f in client.list_artifacts(child.info.run_id, art)
                }
                if names and set(slide_ids) <= names:
                    hit = (child.info.run_id, art)
                    break
            if hit:
                break
        if hit is None:
            return None
        found.append(hit)
    print(f"stored validation predictions: {found}")
    return [
        load_run(r, slide_ids, tmp / "stored_validation", art)[0] for r, art in found
    ]


def predict_at_commit(
    client: MlflowClient,
    config: DictConfig,
    commit: str,
    cfgs: list[dict],
    epochs: list[int],
    slides: pd.DataFrame,
    outputs: list[Path],
    tmp: Path,
) -> list[pd.DataFrame]:
    """Predicts `slides` with each training run's checkpoint and the model code of `commit`."""
    if all(p.exists() for p in outputs):
        return [pd.read_parquet(p) for p in outputs]
    ckpts = []
    for t, epoch in zip(config.training_runs, epochs, strict=True):
        files = [f.path for f in client.list_artifacts(t, "checkpoints")]
        assert len(files) == 1, f"{t}: {len(files)} checkpoints"
        assert int(CKPT_EPOCH.search(files[0]).group(1)) == epoch, (
            "checkpoint != results run's"
        )
        local = Path(client.download_artifacts(t, files[0], str(tmp / t)))
        if local.is_dir():
            (local,) = list(local.rglob("*.ckpt"))
        ckpts.append(local)
    cfg_paths = []
    for t, c in zip(config.training_runs, cfgs, strict=True):
        p = tmp / t / "config-resolved.yaml"
        p.write_text(yaml.safe_dump(c))
        cfg_paths.append(p)
    slides_path = tmp / f"{outputs[0].stem.split('_')[-1]}_slides.parquet"
    slides.to_parquet(slides_path, index=False)
    job = tmp / f"{slides_path.stem}_job.json"
    job.write_text(
        json.dumps(
            {
                "slides": str(slides_path),
                "runs": [
                    {"checkpoint": str(c), "config": str(p)}
                    for c, p in zip(ckpts, cfg_paths, strict=True)
                ],
                "outputs": [str(o) for o in outputs],
                "device": str(config.inference.device),
            }
        )
    )
    worktree = tmp / f"code_{commit[:8]}"
    if not worktree.exists():
        subprocess.run(
            ["git", "worktree", "add", "--detach", str(worktree), commit],
            cwd=REPO,
            check=True,
            capture_output=True,
        )
    try:
        env = {**os.environ, "PYTHONPATH": str(worktree)}
        subprocess.run(
            [
                sys.executable,
                str(REPO / INFERENCE),
                "--job",
                str(job),
                "--code-root",
                str(worktree),
            ],
            cwd=worktree,
            env=env,
            check=True,
        )
    finally:
        subprocess.run(
            ["git", "worktree", "remove", "--force", str(worktree)],
            cwd=REPO,
            check=False,
        )
    return [pd.read_parquet(p) for p in outputs]


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------


def calibrated_ap_safe(y: NDArray, p: NDArray, c: float) -> float:
    """``calibrated_ap``; a slide without benign nuclei has precision 1 (c = ∞)."""
    if not (y == 0).any():
        return 1.0
    return calibrated_ap(y, p, c)


def slide_bounds(slide: NDArray, n: int) -> NDArray:
    assert np.all(np.diff(slide) >= 0), "nuclei not sorted by slide"
    return np.searchsorted(slide, np.arange(n + 1))


def per_slide(
    config: DictConfig,
    slides: pd.DataFrame,
    y: NDArray,
    slide: NDArray,
    probs: NDArray,
    thresholds: dict[str, float],
) -> tuple[pd.DataFrame, float]:
    pi0s = [float(v) for v in config.pi0]
    mean = probs.astype(np.float64).mean(0)
    bounds = slide_bounds(slide, len(slides))
    rows, max_check = [], 0.0
    for s, row in enumerate(
        tqdm(slides.itertuples(), total=len(slides), desc="slides")
    ):
        sel = slice(bounds[s], bounds[s + 1])
        ys, ms = y[sel], mean[sel]
        n, n_pos = len(ys), int(ys.sum())
        out = {
            "slide_id": row.slide_id,
            "slide_type": "positive" if n_pos > 0 else "negative",
            "n_nuclei": n,
            "n_carcinoma": n_pos,
            "prevalence": n_pos / n,
            "isup_grade": row.isup_grade,
            "gleason_score": row.gleason_score,
        }
        if n_pos > 0:
            pi = n_pos / n
            seed = []
            for p in probs[:, sel]:
                m = (
                    exact_metrics(ys, p)
                    if n_pos < n
                    else {"AUPRC": 1.0, "AUROC": np.nan}
                )
                check = calibrated_ap_safe(ys, p, 1.0)
                max_check = max(max_check, abs(check - m["AUPRC"]))
                seed.append(
                    {
                        "AUPRC": m["AUPRC"],
                        **{
                            f"calibrated_AUPRC_pi0_{q}": calibrated_ap_safe(
                                ys, p, calibration(pi, q)
                            )
                            if n_pos < n
                            else 1.0
                            for q in pi0s
                        },
                        "AUROC": m["AUROC"] if n_pos < n else np.nan,
                    }
                )
            out |= pd.DataFrame(seed).mean().to_dict()
            out["AUPRC_unreliable"] = n_pos < int(config.min_carcinoma_nuclei)
        for name, t in thresholds.items():
            o = operating_point_safe(ys, ms, t)
            out[f"recall_{name}"] = o["recall"] if n_pos > 0 else np.nan
            out[f"FPR_{name}"] = o["FPR"]
        rows.append(out)
    return pd.DataFrame(rows), max_check


def operating_point_safe(y: NDArray, s: NDArray, t: float) -> dict:
    pred = s >= t
    tp, fp = int((pred & (y == 1)).sum()), int((pred & (y == 0)).sum())
    pos, neg = int((y == 1).sum()), int((y == 0).sum())
    return {
        "recall": tp / pos if pos else np.nan,
        "FPR": fp / neg if neg else np.nan,
    }


def positive_slides(table: pd.DataFrame) -> pd.DataFrame:
    pos = table[table["slide_type"] == "positive"].copy()
    pos["AUPRC_unreliable"] = pos["AUPRC_unreliable"].astype(bool)
    return pos


def isup_group(isup: pd.Series) -> pd.Series:
    return pd.Series(
        np.select([isup == 1, isup >= 2], ["ISUP 1", "ISUP >= 2"], "other"),
        index=isup.index,
    )


def in_group(df: pd.DataFrame, group: str) -> pd.Series:
    return (
        pd.Series(True, index=df.index) if group == "all" else df["isup_group"] == group
    )


def median_iqr(v: pd.Series) -> dict[str, float]:
    v = v.dropna()
    if v.empty:
        return {"n": 0, "median": np.nan, "q1": np.nan, "q3": np.nan}
    q1, med, q3 = np.quantile(v, [0.25, 0.5, 0.75])
    return {"n": len(v), "median": float(med), "q1": float(q1), "q3": float(q3)}


def bin_summary(config: DictConfig, pos: pd.DataFrame) -> pd.DataFrame:
    pi0s = [float(v) for v in config.pi0]
    rows = []
    for g in GROUPS:
        for b in [*config.prevalence_bin_labels, "all bins"]:
            sel = in_group(pos, g) & (
                (pos["prevalence_bin"] == b) if b != "all bins" else True
            )
            d = pos[sel]
            rel = d[~d["AUPRC_unreliable"]]
            row = {
                "group": g,
                "prevalence_bin": b,
                "n_slides": len(d),
                "n_slides_reliable_AUPRC": len(rel),
            }
            for col, src in (
                *[(f"calibrated_AUPRC_pi0_{q}", rel) for q in pi0s],
                ("recall_youden", d),
                ("FPR_youden", d),
            ):
                m = median_iqr(src[col])
                row |= {
                    f"{col}_median": m["median"],
                    f"{col}_q1": m["q1"],
                    f"{col}_q3": m["q3"],
                }
            rows.append(row)
    return pd.DataFrame(rows)


def spearman(x: NDArray, y: NDArray) -> float:
    return float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])


def correlations(config: DictConfig, pos: pd.DataFrame) -> pd.DataFrame:
    pi0s = [float(v) for v in config.pi0]
    b = config.bootstrap
    alpha = (1 - float(b.ci_level)) / 2 * 100
    targets = [
        ("recall_youden", False),
        ("recall_recall90", False),
        *[(f"calibrated_AUPRC_pi0_{q}", True) for q in pi0s],
        ("FPR_youden", False),
    ]
    rows = []
    for g in GROUPS:
        for col, reliable_only in targets:
            d = pos[in_group(pos, g)]
            if reliable_only:
                d = d[~d["AUPRC_unreliable"]]
            d = d[["prevalence", col]].dropna()
            x, v = d["prevalence"].to_numpy(), d[col].to_numpy()
            rng = np.random.default_rng(int(b.seed))
            reps = np.empty(int(b.n_resamples))
            for i in range(len(reps)):
                idx = rng.integers(0, len(x), len(x))
                reps[i] = spearman(x[idx], v[idx])
            reps = reps[np.isfinite(reps)]
            rows.append(
                {
                    "group": g,
                    "variable": col,
                    "slides": "reliable AUPRC only"
                    if reliable_only
                    else "all positive",
                    "n_slides": len(x),
                    "spearman_rho": spearman(x, v),
                    "ci_lo": float(np.percentile(reps, alpha)),
                    "ci_hi": float(np.percentile(reps, 100 - alpha)),
                    "n_resamples": len(reps),
                }
            )
    return pd.DataFrame(rows)


def score_quantiles(
    config: DictConfig,
    table: pd.DataFrame,
    y: NDArray,
    slide: NDArray,
    mean: NDArray,
) -> pd.DataFrame:
    qs = [float(q) for q in config.quantiles]
    bin_of_slide = table["prevalence_bin"].to_numpy(dtype=object)
    group_of_slide = table["isup_group"].to_numpy(dtype=object)
    positive = (table["slide_type"] == "positive").to_numpy()
    nb, ng, npos = bin_of_slide[slide], group_of_slide[slide], positive[slide]
    rows = []

    def add(group: str, b: str, cls: str, sel: NDArray, n_slides: int) -> None:
        s = mean[sel]
        rows.append(
            {
                "group": group,
                "prevalence_bin": b,
                "class": cls,
                "n_slides": n_slides,
                "n": len(s),
                **{
                    f"p{round(q * 100)}": float(v)
                    for q, v in zip(qs, np.quantile(s, qs), strict=True)
                },
            }
        )

    for g in GROUPS:
        gsel = np.ones(len(y), bool) if g == "all" else ng == g
        for b in config.prevalence_bin_labels:
            sel = gsel & npos & (nb == b)
            n_slides = int(
                (
                    positive
                    & (bin_of_slide == b)
                    & (True if g == "all" else group_of_slide == g)
                ).sum()
            )
            if n_slides == 0:
                continue
            add(g, b, "carcinoma", sel & (y == 1), n_slides)
            add(g, b, "benign", sel & (y == 0), n_slides)
    add("negative slides", "-", "benign", ~npos, int((~positive).sum()))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Analysis
# --------------------------------------------------------------------------


def compute(
    config: DictConfig, client: MlflowClient, out: Path, tmp: Path
) -> tuple[dict, set[str]]:
    ref = reference(config, client, tmp)
    cfgs = [run_config(client, t, tmp) for t in config.training_runs]

    # test: stored predictions of the evaluation runs, labels as 6aa01c04
    meta = pd.read_parquet(download_artifacts(config.metadata_uri)).sort_values(
        "slide_id", ignore_index=True
    )
    meta["slide_nuclei_path"] = [remap(p, config) for p in meta["slide_nuclei_path"]]
    stored = [
        load_run(
            e,
            meta["slide_id"].tolist(),
            Path(config.test_cache_dir),
            config.predictions_artifact,
        )[0]
        for e in config.eval_runs
    ]
    y, slide, probs, unmatched = labelled_frames(meta, stored, config)
    exact = [exact_metrics(y, p) for p in probs]
    seeds_ref = [float(v) for v in ref["runs"]["AUPRC_exact"]]
    assert (
        max(abs(e["AUPRC"] - r) for e, r in zip(exact, seeds_ref, strict=True)) < 1e-6
    ), "pooled per-seed AUPRC differs from the results run"
    c = ref["counts"]
    assert (len(y), int(y.sum()), unmatched) == (
        c["labeled_nuclei"],
        c["positive_nuclei"],
        c["carcinoma_slide_nuclei_without_supervision_row"],
    )

    # validation: stored predictions if any, else predicted at the evaluation commit
    val = validation_slides(config, cfgs)
    assert not set(val["slide_id"]) & set(meta["slide_id"]), "validation slide in test"
    cache = Path(config.inference_cache_dir) / ref["commit"][:8]
    val_pred = stored_validation(client, config, val["slide_id"].tolist(), tmp)
    validation_source = "stored"
    if val_pred is None:
        validation_source = (
            f"predicted at commit {ref['commit'][:8]} ({config.inference.device})"
        )
        val_pred = predict_at_commit(
            client,
            config,
            ref["commit"],
            cfgs,
            ref["checkpoint_epochs"],
            val,
            [cache / f"{t}_validation.parquet" for t in config.training_runs],
            tmp,
        )
    vy, _, vprobs, val_unmatched = labelled_frames(val, val_pred, config)

    rerun = None
    if config.inference.rerun_test:
        test_rerun = predict_at_commit(
            client,
            config,
            ref["commit"],
            cfgs,
            ref["checkpoint_epochs"],
            meta,
            [cache / f"{t}_test.parquet" for t in config.training_runs],
            tmp,
        )
        _, _, rprobs, _ = labelled_frames(meta, test_rerun, config)
        diff = np.abs(rprobs - probs)
        rerun = {
            "per_seed_abs_diff": [
                {
                    "mean": float(d.mean()),
                    "q99": float(np.quantile(d, 0.99)),
                    "max": float(d.max()),
                }
                for d in diff
            ],
            "pooled_AUPRC_rerun": [exact_metrics(y, p)["AUPRC"] for p in rprobs],
            "pooled_AUPRC_stored": [e["AUPRC"] for e in exact],
        }
        del rprobs, diff

    # thresholds on the seed-mean validation probability
    vmean = vprobs.astype(np.float64).mean(0)
    t90 = recall_threshold(vy, vmean, float(config.target_recall))
    t_youden, j = youden_threshold(vy, vmean)
    thresholds = {"youden": t_youden, "recall90": t90}
    threshold_info = {
        "youden": {
            "threshold": t_youden,
            "J": j,
            "rule": "argmax over distinct validation scores t of TPR - FPR (s >= t); highest t on ties",
            "validation": operating_point(vy, vmean, t_youden),
        },
        "recall90": {
            "threshold": t90,
            "rule": f"highest score with validation recall >= {config.target_recall}",
            "validation": operating_point(vy, vmean, t90),
        },
    }

    # per slide
    panda = pd.read_csv(config.panda_labels_csv)
    panda = panda[panda["data_provider"] == "radboud"].set_index("image_id")
    assert set(meta["slide_id"]) <= set(panda.index), (
        "test slide not in PANDA train.csv"
    )
    gleason = meta["slide_id"].map(panda["gleason_score"])
    if "gleason_score" in meta.columns:  # the metadata's copy of train.csv
        assert (meta["gleason_score"].astype(str) == gleason.astype(str)).all()
    meta["isup_grade"] = meta["slide_id"].map(panda["isup_grade"]).astype(int)
    meta["gleason_score"] = gleason
    table, max_check = per_slide(config, meta, y, slide, probs, thresholds)
    assert max_check <= float(config.calibration_check_tolerance), (
        f"calibrated AP with c = 1 != torchmetrics AUPRC ({max_check:.2e})"
    )
    table["isup_group"] = isup_group(table["isup_grade"])
    table["prevalence_bin"] = pd.cut(
        table["prevalence"],
        bins=[float(v) for v in config.prevalence_bins],
        labels=list(config.prevalence_bin_labels),
        right=False,
        include_lowest=True,
    ).astype(object)
    table.loc[table["prevalence"] >= 1.0, "prevalence_bin"] = (
        config.prevalence_bin_labels[-1]
    )
    table.loc[table["slide_type"] == "negative", "prevalence_bin"] = "-"
    pos = positive_slides(table)
    assert (len(pos), len(table) - len(pos)) == (
        c["positive_slides"],
        c["negative_slides"],
    )

    bins = bin_summary(config, pos)
    corr = correlations(config, pos)
    mean = probs.astype(np.float64).mean(0)
    quant = score_quantiles(config, table, y, slide, mean)

    cols = [
        "slide_id",
        "slide_type",
        "n_nuclei",
        "n_carcinoma",
        "prevalence",
        "prevalence_bin",
        "isup_grade",
        "isup_group",
        "gleason_score",
        "AUPRC",
        *[f"calibrated_AUPRC_pi0_{q}" for q in config.pi0],
        "AUROC",
        "AUPRC_unreliable",
        "recall_youden",
        "FPR_youden",
        "recall_recall90",
        "FPR_recall90",
    ]
    table[cols].to_csv(out / "per_slide_radboud.csv", index=False)
    bins.to_csv(out / "prevalence_bins_radboud.csv", index=False)
    corr.to_csv(out / "spearman_radboud.csv", index=False)
    quant.to_csv(out / "score_quantiles_radboud.csv", index=False)

    neg = table[table["slide_type"] == "negative"]
    checks = {
        "results_run": config.results_run,
        "eval_runs": list(config.eval_runs),
        "training_runs": list(config.training_runs),
        "evaluation_commit": ref["commit"],
        "checkpoint_epochs": ref["checkpoint_epochs"],
        "score": "seed-mean probability (3 seeds) for thresholds, recall, FPR and quantiles; AUPRC / calibrated AUPRC / AUROC per seed, then the mean",
        "thresholds": threshold_info,
        "test": {
            "slides": len(meta),
            "positive_slides": len(pos),
            "negative_slides": len(neg),
            "labelled_nuclei": len(y),
            "carcinoma_nuclei": int(y.sum()),
            "prevalence": float(y.mean()),
            "pooled_AUPRC_per_seed": [e["AUPRC"] for e in exact],
            "pooled_AUROC_per_seed": [e["AUROC"] for e in exact],
            "positive_slides_unreliable_AUPRC": int(pos["AUPRC_unreliable"].sum()),
            "positive_slides_without_benign_nuclei": int(
                (pos["n_carcinoma"] == pos["n_nuclei"]).sum()
            ),
            "positive_slides_by_isup_group": pos["isup_group"].value_counts().to_dict(),
            "positive_slides_isup_0": int((pos["isup_grade"] == 0).sum()),
        },
        "validation": {
            "source": validation_source,
            "slides": len(val),
            "carcinoma_slides": int(val["is_carcinoma"].sum()),
            "labelled_nuclei": len(vy),
            "carcinoma_nuclei": int(vy.sum()),
            "prevalence": float(vy.mean()),
            "carcinoma_slide_nuclei_without_supervision_row": val_unmatched,
            "split": "split_train_val(random_state=42) of the training slides",
            **{
                k: cfgs[0]["data"][k]
                for k in ("split_size", "split_stratify_col", "split_group_col")
            },
        },
        "rerun_check": rerun,
        "calibration_check": {"c": 1.0, "max_abs_diff_vs_torchmetrics": max_check},
        "rules": {
            "min_carcinoma_nuclei": int(config.min_carcinoma_nuclei),
            "prevalence_bins": list(config.prevalence_bins),
            "bootstrap": OmegaConf.to_container(config.bootstrap),
        },
    }
    (out / "thresholds.json").write_text(json.dumps(checks, indent=1, default=str))
    # public PANDA image ids, and the run ids of this analysis and of the repo's configs
    allowed = (
        set(panda.index)
        | set(config.eval_runs)
        | set(config.training_runs)
        | {config.results_run}
        | set(HEX32.findall(OmegaConf.to_yaml(config, resolve=True)))
    )
    return checks, allowed


# --------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------


@with_cli_args(["+postprocessing=error_analysis/slide_error_analysis_radboud"])
@hydra.main(
    config_path="../../configs", config_name="postprocessing", version_base=None
)
@autolog
def main(config: DictConfig, logger: MLFlowLogger) -> None:
    logger.experiment.set_tag(logger.run_id, "code_commit", code_commit(*CODE))
    with TemporaryDirectory() as tmp, TemporaryDirectory() as downloads:
        out = Path(tmp)
        checks, allowed = compute(config, logger.experiment, out, Path(downloads))
        preflight(out, allowed)
        logger.log_artifacts(tmp)
    key = "positive_slides_unreliable_AUPRC"
    metrics = {f"test/{key}": checks["test"][key]}
    for name in ("youden", "recall90"):
        t = checks["thresholds"][name]
        metrics |= {
            f"threshold/{name}": t["threshold"],
            f"validation/recall_{name}": t["validation"]["recall"],
            f"validation/FPR_{name}": t["validation"]["FPR"],
        }
    logger.log_metrics(metrics)


if __name__ == "__main__":
    main()
