# ruff: noqa: RUF002  (Greek letters / minus signs in report text are intended)
"""Per-patient score quantiles and operating points on the MMCI test set.

Uses the stored test predictions and the validation predictions cached by the per-patient error
analysis (`parent_run`), averaged over the seeds. Logs to a child run of
`parent_run`: score quantiles per patient and class, the recall-0.90 and Youden thresholds of the
validation nuclei, and recall and false positive rate per patient at both.
"""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import hydra
import numpy as np
import pandas as pd
from mlflow.artifacts import download_artifacts
from mlflow.tracking import MlflowClient
from numpy.typing import NDArray
from omegaconf import DictConfig
from rationai.mlkit import autolog, with_cli_args
from rationai.mlkit.lightning.loggers import MLFlowLogger

from nuclei_graph.data.datamodules.base import split_train_val
from nuclei_graph.mlflow_utils import tag_parent_run
from postprocessing.common import code_commit, preflight
from postprocessing.comparisons.bootstrap_sources import load_run
from postprocessing.error_analysis.patient_error_analysis_mmci import (
    labelled,
    operating_point,
    recall_threshold,
    reference,
)
from postprocessing.main_results.nucleus_results_mmci import run_config


CODE = (
    "postprocessing/error_analysis/patient_score_quantiles_mmci.py",
    "configs/postprocessing/error_analysis/patient_score_quantiles_mmci.yaml",
)


def youden_threshold(y: NDArray, s: NDArray) -> tuple[float, float]:
    """(t, J): the score t maximising J = TPR − FPR of s ≥ t over the distinct scores (highest t on ties)."""
    order = np.argsort(-s, kind="stable")
    ss, ys = s[order], y[order].astype(np.int64)
    last = np.r_[np.flatnonzero(ss[1:] != ss[:-1]), len(ss) - 1]
    tp, fp = np.cumsum(ys)[last], np.cumsum(1 - ys)[last]
    j = tp / tp[-1] - fp / fp[-1]
    i = int(np.argmax(j))
    return float(ss[last[i]]), float(j[i])


def compute(
    config: DictConfig, client: MlflowClient, out: Path, tmp: Path
) -> tuple[dict, list[str]]:

    parent = client.get_run(config.parent_run)
    assert parent.data.params["results_run"] == config.results_run
    ref = reference(config, client, tmp)
    for i, (e, t) in enumerate(
        zip(ref["eval_runs"], ref["training_runs"], strict=True), start=1
    ):
        assert parent.data.params[f"eval_run_{i}"] == e
        assert parent.data.params[f"training_run_{i}"] == t
    assert parent.data.params["inference"].endswith(f", {config.inference_device}")

    # test: stored predictions of the results run's evaluation runs
    meta = pd.read_parquet(download_artifacts(config.metadata_uri)).sort_values(
        "slide_id", ignore_index=True
    )
    meta["patient_id"] = meta["patient_id"].astype(str)
    stored = [
        load_run(
            e,
            meta["slide_id"].tolist(),
            Path(config.test_cache_dir),
            config.predictions_artifact,
        )[0]
        for e in ref["eval_runs"]
    ]
    y, slide, probs, test_counts = labelled(config, meta, stored)

    # validation: the parent run's cached predictions of the training runs' fixed split
    train_cfgs = [run_config(client, t, tmp) for t in ref["training_runs"]]
    d0 = train_cfgs[0]["data"]
    train_meta = pd.read_parquet(download_artifacts(d0["metadata"]["train"]))
    _, val = split_train_val(
        train_meta, d0["split_size"], d0["split_stratify_col"], d0["split_group_col"]
    )
    val = val.sort_values("slide_id", ignore_index=True)
    val["patient_id"] = val["patient_id"].astype(str)
    cache = Path(config.inference_cache_dir) / str(config.inference_device)
    paths = [cache / f"{t}_validation.parquet" for t in ref["training_runs"]]
    missing = [p.name for p in paths if not p.exists()]
    assert not missing, f"cached validation predictions missing: {missing}"
    val_pred = [pd.read_parquet(p) for p in paths]
    assert all(int(f["slide"].max()) == len(val) - 1 for f in val_pred)
    vy, _, vprobs, val_counts = labelled(config, val, val_pred)

    # thresholds on the seed-mean validation score (as the parent run)
    vmean = vprobs.astype(np.float64).mean(0)
    t90 = recall_threshold(vy, vmean, float(config.target_recall))
    assert t90 == float(parent.data.params["threshold"]), (
        f"recall threshold {t90} != parent run's {parent.data.params['threshold']}"
    )
    t_youden, j = youden_threshold(vy, vmean)
    thresholds = {
        "recall_0.90": {
            "threshold": t90,
            "rule": f"highest score with validation recall >= {config.target_recall}",
            "validation": operating_point(vy, vmean, t90),
        },
        "youden": {
            "threshold": t_youden,
            "rule": "argmax over distinct validation scores t of TPR - FPR (s >= t); highest t on ties",
            "J": j,
            "validation": operating_point(vy, vmean, t_youden),
        },
    }

    # per patient
    mapping = pd.read_csv(config.patient_label_mapping, dtype=str)
    plabel = dict(zip(mapping["patient_id"], mapping["patient"], strict=True))
    assert set(plabel) == set(meta["patient_id"])
    patient = meta["patient_id"].map(plabel).to_numpy()[slide]
    order = sorted(plabel.values(), key=lambda p: int(p[1:]))
    tmean = probs.astype(np.float64).mean(0)
    qs = [float(q) for q in config.quantiles]

    rows = []
    for p in order:
        sel = patient == p
        prevalence = float(y[sel].mean())
        for cls, label in (("carcinoma", 1), ("benign", 0)):
            s = tmean[sel & (y == label)]
            rows.append(
                {
                    "patient": p,
                    "class": cls,
                    "n": len(s),
                    "prevalence": prevalence,
                    **{
                        f"p{round(q * 100)}": float(v)
                        for q, v in zip(qs, np.quantile(s, qs), strict=True)
                    },
                }
            )
    quantiles = pd.DataFrame(rows)
    assert quantiles["n"].sum() == len(y)

    # the parent's per-patient recall at the recall-0.90 threshold (same scores)
    parent_table = pd.read_csv(
        client.download_artifacts(
            config.parent_run, "patient_error_analysis_mmci.csv", str(tmp)
        )
    ).set_index("patient")

    ops = []
    groups = [(p, patient == p) for p in order] + [("pooled", np.ones(len(y), bool))]
    for name, sel in groups:
        row: dict[str, object] = {"patient": name}
        for key, t in (("recall90", t90), ("youden", t_youden)):
            o = operating_point(y[sel], tmean[sel], t)
            row |= {f"{k}_{key}": v for k, v in o.items()}
        assert abs(row["recall_recall90"] - parent_table.loc[name, "recall"]) < 1e-12
        assert abs(row["FPR_recall90"] - parent_table.loc[name, "FPR"]) < 1e-12
        ops.append(row)
    ops = pd.DataFrame(ops)

    quantiles.to_csv(out / "patient_score_quantiles_mmci.csv", index=False)
    ops.to_csv(out / "patient_operating_points_mmci.csv", index=False)
    checks = {
        "parent_run": config.parent_run,
        "results_run": config.results_run,
        "eval_runs": ref["eval_runs"],
        "training_runs": ref["training_runs"],
        "score": "seed-mean probability (3 seeds), Another pathology nuclei ignored",
        "test_scores": "stored predictions of the evaluation runs (GPU, pre-fix block mask)",
        "validation_scores": f"predictions cached by the parent run ({config.inference_device}, pre-fix block mask, TF32)",
        "quantiles": "np.quantile, linear interpolation",
        "thresholds": thresholds,
        "test": test_counts,
        "validation": val_counts,
        "checks": {
            "recall_0.90_threshold_equals_parent": True,
            "per_patient_recall_FPR_at_recall_0.90_equal_parent": True,
        },
    }
    (out / "thresholds.json").write_text(json.dumps(checks, indent=1, default=str))
    private = [
        *mapping["patient_id"],
        *mapping["case_id"],
        *meta["slide_id"],
        *train_meta["slide_id"],
        *train_meta["patient_id"].astype(str),
    ]
    return checks, private


@with_cli_args(["+postprocessing=error_analysis/patient_score_quantiles_mmci"])
@hydra.main(
    config_path="../../configs", config_name="postprocessing", version_base=None
)
@autolog
def main(config: DictConfig, logger: MLFlowLogger) -> None:
    tag_parent_run(logger.run_id, config.parent_run)
    logger.experiment.set_tag(logger.run_id, "code_commit", code_commit(*CODE))
    with TemporaryDirectory() as tmp, TemporaryDirectory() as downloads:
        out = Path(tmp)
        checks, private = compute(config, logger.experiment, out, Path(downloads))
        preflight(out, private)
        logger.log_artifacts(tmp)
        ops = pd.read_csv(out / "patient_operating_points_mmci.csv").set_index(
            "patient"
        )
    thresholds = checks["thresholds"]
    # read by patient_analysis_mmci
    logger.log_hyperparams(
        {"parent_run": config.parent_run}
        | {f"threshold_{k}": t["threshold"] for k, t in thresholds.items()}
    )
    metrics = {"validation/youden_J": thresholds["youden"]["J"]}
    for key, name in (("recall_0.90", "recall90"), ("youden", "youden")):
        t = thresholds[key]
        metrics[f"threshold/{name}"] = t["threshold"]
        for m in ("recall", "FPR"):
            metrics[f"validation/{m}_{name}"] = t["validation"][m]
            metrics[f"pooled/{m}_{name}"] = float(ops.loc["pooled", f"{m}_{name}"])
    logger.log_metrics(metrics)


if __name__ == "__main__":
    main()
