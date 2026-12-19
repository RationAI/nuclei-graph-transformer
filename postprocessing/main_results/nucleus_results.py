"""Nucleus-level test results on PANDA Radboud (tab:res-nucleus).

Computes the AUPRC and AUROC of the model from the stored test predictions of its three seeds:
exact metrics per seed, their mean and SD, and percentile intervals over the shared slide
resamples. The script stops unless every evaluation run loaded the selected checkpoint of a
training run with the expected configuration.

Logs `nucleus_results.csv`, `runs.csv`, `checks.json` and `replicates.npz` to one MLflow run.
"""

import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import hydra
import numpy as np
import pandas as pd
from mlflow.artifacts import download_artifacts
from mlflow.tracking import MlflowClient
from omegaconf import DictConfig
from rationai.mlkit import autolog, with_cli_args
from rationai.mlkit.lightning.loggers import MLFlowLogger

from postprocessing.common import code_commit, sha256
from postprocessing.predictions import (
    label_predictions,
    load_labels,
    load_resamples,
    load_run,
    model_config,
    run_config,
)
from postprocessing.privacy import check_private
from postprocessing.stats import (
    METRICS,
    bin_logits,
    hist_metrics,
    replicate_metrics,
    slide_histograms,
    to_logits,
    torch_metrics,
)


CKPT_EPOCH = re.compile(r"/checkpoints/epoch=(\d+)-step=\d+/")
# --------------------------------------------------------------------------
# 0. Runs
# --------------------------------------------------------------------------


def check_runs(config: DictConfig, client: MlflowClient, tmp: Path) -> pd.DataFrame:
    fix = pd.Timestamp(config.block_mask_fix_date, tz="UTC")
    rows = []
    for seed, eval_id in enumerate(config.eval_runs, start=1):
        ev = client.get_run(eval_id)
        train_id = ev.data.tags["mlflow.parentRunId"]
        tr = client.get_run(train_id)
        ev_cfg, tr_cfg = (
            run_config(client, eval_id, tmp),
            run_config(client, train_id, tmp),
        )

        ckpt = ev_cfg["checkpoint"]
        epoch = int(CKPT_EPOCH.search(ckpt).group(1))
        monitors = [
            cb.get("monitor")
            for cb in tr_cfg["trainer"]["callbacks"]
            if isinstance(cb, dict)
            and cb.get("_target_", "").endswith("ModelCheckpoint")
        ]
        checkpoints = [f.path for f in client.list_artifacts(train_id, "checkpoints")]
        rows.append(
            {
                "seed": seed,
                "training_run": train_id,
                "eval_run": eval_id,
                **model_config(tr_cfg),
                **{f"eval_{k}": v for k, v in model_config(ev_cfg).items()},
                "params_not_logged": ",".join(
                    k for k in config.expected_config if k not in tr.data.params
                ),
                "params_disagreeing_with_config": ",".join(
                    k
                    for k in config.expected_config
                    if k in tr.data.params
                    and tr.data.params[k] != model_config(tr_cfg)[k]
                ),
                "checkpoint_monitor": ",".join(map(str, monitors)),
                "training_split_size": tr_cfg["data"]["split_size"],
                "checkpoints_in_training_run": len(checkpoints),
                "checkpoint_run": ckpt.split("/37/")[1].split("/")[0],
                "checkpoint_epoch": epoch,
                "best_validation_epoch": int(tr.data.metrics["best/epoch"]),
                "best_validation_loss": tr.data.metrics.get("best/validation/loss"),
                "best_validation_AUPRC": tr.data.metrics.get("best/validation/AUPRC"),
                "last_logged_epoch": int(tr.data.metrics["epoch"]),
                "max_epochs": tr_cfg["trainer"]["max_epochs"],
                "training_status": tr.info.status,
                "training_resumed_from": (tr_cfg.get("checkpoint") or "")
                .split("/37/")[-1]
                .split("/")[0]
                or None,
                "training_end": pd.Timestamp(tr.info.end_time, unit="ms", tz="UTC")
                if tr.info.end_time
                else None,
                "trained_before_block_mask_fix": pd.Timestamp(
                    max(
                        m.timestamp
                        for m in client.get_metric_history(train_id, "epoch")
                    ),
                    unit="ms",
                    tz="UTC",
                )
                < fix,
                "evaluated_before_block_mask_fix": pd.Timestamp(
                    ev.info.start_time, unit="ms", tz="UTC"
                )
                < fix,
            }
        )
    runs = pd.DataFrame(rows)

    assert len(runs) == 3 and runs["training_run"].is_unique, (
        "need exactly 3 distinct seeds"
    )
    assert (runs["params_disagreeing_with_config"] == "").all(), (
        "MLflow params contradict the config"
    )
    for key, value in config.expected_config.items():
        assert (runs[key] == str(value)).all(), f"training {key} != {value}"
        assert (runs[f"eval_{key}"].astype(str) == str(value)).all(), (
            f"evaluation {key} != {value}"
        )
    assert (runs["checkpoint_monitor"] == config.checkpoint_monitor).all()
    assert (runs["training_split_size"] > 0).all(), "no validation split"
    assert (runs["checkpoints_in_training_run"] == 1).all()
    assert (runs["checkpoint_run"] == runs["training_run"]).all(), (
        "evaluation loads another run's checkpoint"
    )
    assert (runs["checkpoint_epoch"] == runs["best_validation_epoch"]).all(), (
        "evaluated checkpoint is not the best validation epoch"
    )
    return runs


# --------------------------------------------------------------------------
# 1-3. Labels, metrics, bootstrap
# --------------------------------------------------------------------------


def compute(config: DictConfig, client: MlflowClient, out: Path) -> dict:
    with TemporaryDirectory() as tmp:
        runs = check_runs(config, client, Path(tmp))
    print(runs.T.to_string())

    slides = pd.read_parquet(download_artifacts(config.metadata_uri))[
        ["slide_id", "is_carcinoma"]
    ].sort_values("slide_id", ignore_index=True)
    assert slides["slide_id"].is_unique
    slide_ids = slides["slide_id"].tolist()
    carcinoma = slides["is_carcinoma"].to_numpy(bool)
    labels = load_labels(slides, Path(config.supervision_dir), config.label_column)
    assert set(np.unique(labels["label_sup"])) <= {0, 1}, (
        "Radboud labels must be dense 0/1"
    )

    frames = []
    for eval_id in config.eval_runs:
        df, info = load_run(
            eval_id, slide_ids, Path(config.cache_dir), config.predictions_artifact
        )
        assert info["test_slides_without_predictions"] == 0
        assert info["files_outside_test_metadata"] == 0
        frames.append(df)
    ref = frames[0][["slide", "key"]]
    for f in frames[1:]:
        assert np.array_equal(f["slide"].to_numpy(), ref["slide"].to_numpy())
        assert np.array_equal(f["key"].to_numpy(), ref["key"].to_numpy()), (
            "seeds cover different nuclei"
        )
    y, unmatched = label_predictions(ref, labels, carcinoma)
    slide = ref["slide"].to_numpy()
    probs = np.stack([f["p"].to_numpy() for f in frames])
    n_slides = len(slides)

    positives_per_slide = np.bincount(slide, weights=(y == 1), minlength=n_slides)
    positive = positives_per_slide > 0
    counts = {
        "test_slides": n_slides,
        "positive_slides": int(positive.sum()),
        "negative_slides": int((~positive).sum()),
        "patients": None,  # not applicable (PANDA)
        "labeled_nuclei": len(y),
        "positive_nuclei": int((y == 1).sum()),
        "negative_nuclei": int((y == 0).sum()),
        "ignored_nuclei": 0,  # dense supervision; asserted above
        "prevalence": float(np.mean(y == 1)),
        "carcinoma_slide_nuclei_without_supervision_row": unmatched,
    }
    assert np.bincount(slide, minlength=n_slides).min() > 0, (
        "a test slide has no nuclei"
    )

    exact = [torch_metrics(y, p) for p in probs]
    for i, e in enumerate(exact):
        runs.loc[i, [f"{m}_exact" for m in METRICS]] = [e[m] for m in METRICS]
    print("exact (torchmetrics):", exact)

    # canonical resamples -----------------------------------------------------
    resamples = Path(download_artifacts(config.resamples))
    weights = load_resamples(
        config.resamples, slide_ids, positive, int(config.resamples_seed)
    )

    # histograms, validated against the exact metrics --------------------------
    logits = [to_logits(p) for p in probs]
    finite = np.concatenate([lg[np.isfinite(lg)] for lg in logits])
    lo, hi = float(finite.min()), float(finite.max())
    del finite
    n_bins = int(config.histogram.n_bins)
    while True:
        hists, errors = [], []
        for lg, e in zip(logits, exact, strict=True):
            pos, neg = slide_histograms(
                slide, bin_logits(lg, lo, hi, n_bins), y, n_slides, n_bins
            )
            full = hist_metrics(pos.sum(0), neg.sum(0))
            errors.append({m: float(full[m] - e[m]) for m in METRICS})
            hists.append((pos, neg))
        max_err = max(abs(v) for err in errors for v in err.values())
        print(
            f"histogram grid {n_bins} bins over logit [{lo:.3f}, {hi:.3f}]: max |error| {max_err:.2e}"
        )
        if max_err <= config.histogram.tolerance or n_bins >= config.histogram.max_bins:
            break
        n_bins *= 2
    assert max_err <= config.histogram.tolerance, (
        "histogram grid too coarse at max_bins"
    )
    for i, err in enumerate(errors):
        runs.loc[i, [f"{m}_hist_minus_exact" for m in METRICS]] = [
            err[m] for m in METRICS
        ]

    rep = {m: np.empty((len(probs), len(weights))) for m in METRICS}
    for i, (pos, neg) in enumerate(hists):
        for m, v in replicate_metrics(pos, neg, weights).items():
            rep[m][i] = v
    del hists
    np.savez_compressed(
        out / "replicates.npz", eval_runs=np.array(list(config.eval_runs)), **rep
    )

    # results -----------------------------------------------------------------
    q = (1 - config.ci_level) / 2 * 100
    row = {
        "dataset": config.dataset_label,
        **{
            k: counts[k]
            for k in (
                "test_slides",
                "patients",
                "labeled_nuclei",
                "positive_nuclei",
                "ignored_nuclei",
                "prevalence",
            )
        },
    }
    for m in METRICS:
        per_seed = np.array([e[m] for e in exact])
        lo_ci, hi_ci = np.percentile(rep[m].mean(0), [q, 100 - q])
        row |= {
            m: float(per_seed.mean()),
            f"{m}_ci_lo": float(lo_ci),
            f"{m}_ci_hi": float(hi_ci),
            **{f"{m}_seed_{k + 1}": float(v) for k, v in enumerate(per_seed)},
            f"{m}_seed_sd": float(per_seed.std(ddof=1)),
        }
    results = pd.DataFrame([row])
    results.to_csv(out / "nucleus_results.csv", index=False)
    runs.to_csv(out / "runs.csv", index=False)

    checks = {
        "counts": counts,
        "labels": "annot_label left-joined on (slide_id, id), missing -> 0, is_carcinoma = False -> 0; "
        "dense labels, no nucleus ignored",
        "positive_slide_rule": "at least one nucleus labelled carcinoma",
        "metrics": "torchmetrics binary_average_precision / binary_auroc (thresholds=None), exact, "
        "per seed over all labelled test nuclei pooled; seed mean and SD (ddof=1)",
        "resamples": {
            "file": resamples.name,
            "source": str(config.resamples),
            "sha256": sha256(resamples),
            "seed": int(config.resamples_seed),
            "n_resamples": len(weights),
            "stratified": "positive and negative slides resampled separately with replacement",
            "slides_and_strata_match": True,
        },
        "histogram": {
            "n_bins": n_bins,
            "logit_range": [lo, hi],
            "tolerance": float(config.histogram.tolerance),
            "max_abs_error": max_err,
            "errors": dict(zip(config.eval_runs, errors, strict=True)),
        },
    }
    (out / "checks.json").write_text(json.dumps(checks, indent=1, default=str))
    check_private(out, slide_ids)
    return checks


@with_cli_args(["+postprocessing=main_results/nucleus_results"])
@hydra.main(
    config_path="../../configs", config_name="postprocessing", version_base=None
)
@autolog
def main(config: DictConfig, logger: MLFlowLogger) -> None:
    client = logger.experiment
    client.set_tag(logger.run_id, "code_commit", code_commit())
    with TemporaryDirectory() as tmp:
        out = Path(tmp)
        checks = compute(config, client, out)
        logger.log_artifacts(tmp)
        runs = pd.read_csv(out / "runs.csv")
        params = {"resamples_sha256": checks["resamples"]["sha256"]}
        for r in runs.itertuples():
            params |= {
                f"eval_run_{r.seed}": r.eval_run,
                f"training_run_{r.seed}": r.training_run,
            }
        logger.log_hyperparams(params)
        res = pd.read_csv(out / "nucleus_results.csv").iloc[0]
        logger.log_metrics(
            {
                f"test/{k}": float(res[k])
                for k in res.index
                if k not in {"dataset", "patients"} and pd.notna(res[k])
            }
            | {"histogram/max_abs_error": checks["histogram"]["max_abs_error"]}
        )


if __name__ == "__main__":
    main()
