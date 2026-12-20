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

from postprocessing.common import results_folder, sha256
from postprocessing.predictions import (
    label_predictions,
    load_labels,
    load_resamples,
    load_runs,
    load_slides,
    model_config,
)
from postprocessing.privacy import check_private
from postprocessing.stats import logit_grid, replicate_runs, torch_metrics
from postprocessing.test_results.common import (
    RESULT_COUNTS,
    check_training_runs,
    load_evaluated_run,
    result_columns,
    run_metric_columns,
    training_columns,
)


CHECKPOINT = re.compile(r"/([0-9a-f]{32})/artifacts/checkpoints/epoch=(\d+)-step=\d+/")


def check_runs(config: DictConfig, client: MlflowClient, tmp: Path) -> pd.DataFrame:
    """The settings and checkpoint of every evaluation run, as expected by the config."""
    rows = []
    for seed, eval_id in enumerate(config.eval_runs, start=1):
        run = load_evaluated_run(client, eval_id, tmp)
        checkpoint_run, epoch = CHECKPOINT.search(
            run.eval_config["checkpoint"]
        ).groups()
        resumed = CHECKPOINT.search(str(run.train_config.get("checkpoint")))
        end = run.training.info.end_time
        rows.append(
            {
                "seed": seed,
                **training_columns(client, run, config),
                **{f"eval_{k}": v for k, v in model_config(run.eval_config).items()},
                "params_not_logged": ",".join(
                    k
                    for k in config.expected_config
                    if k not in run.training.data.params
                ),
                "checkpoint_run": checkpoint_run,
                "checkpoint_epoch": int(epoch),
                "training_resumed_from": resumed[1] if resumed else None,
                "training_end": pd.Timestamp(end, unit="ms", tz="UTC") if end else None,
            }
        )
    runs = pd.DataFrame(rows)
    check_training_runs(runs, config)
    return runs


def compute(config: DictConfig, client: MlflowClient, out: Path) -> dict:
    with TemporaryDirectory() as tmp:
        runs = check_runs(config, client, Path(tmp))
    print(runs.T.to_string())

    slides = load_slides(config.metadata_uri)
    slide_ids = slides["slide_id"].tolist()
    nuclei, probs, infos = load_runs(
        config.eval_runs, slide_ids, Path(config.cache_dir), config.predictions_artifact
    )
    for info in infos:
        assert info["test_slides_without_predictions"] == 0
        assert info["files_outside_test_metadata"] == 0
    labels = load_labels(slides, Path(config.supervision_dir), config.label_column)
    y, unmatched = label_predictions(
        nuclei, labels, slides["is_carcinoma"].to_numpy(bool)
    )
    slide = nuclei["slide"].to_numpy()
    assert np.bincount(slide, minlength=len(slides)).min() > 0, "a slide has no nuclei"
    positive = np.bincount(slide, weights=(y == 1), minlength=len(slides)) > 0
    counts = {
        "test_slides": len(slides),
        "positive_slides": int(positive.sum()),
        "negative_slides": int((~positive).sum()),
        "patients": None,  # not applicable (PANDA)
        "labeled_nuclei": len(y),
        "positive_nuclei": int((y == 1).sum()),
        "negative_nuclei": int((y == 0).sum()),
        "ignored_nuclei": 0,  # dense supervision (0/1, checked by load_labels)
        "prevalence": float(np.mean(y == 1)),
        "carcinoma_slide_nuclei_without_supervision_row": unmatched,
    }

    exact = [torch_metrics(y, p) for p in probs]
    grid = logit_grid(probs, y, exact, **config.histogram)
    weights = load_resamples(
        config.resamples, slide_ids, positive, int(config.resamples_seed)
    )
    replicates = replicate_runs(probs, y, slide, weights, grid)
    np.savez_compressed(
        out / "replicates.npz", eval_runs=np.array(list(config.eval_runs)), **replicates
    )
    row = {
        "dataset": config.dataset_label,
        **{k: counts[k] for k in RESULT_COUNTS},
        **result_columns(exact, replicates, config.ci_level),
    }
    pd.DataFrame([row]).to_csv(out / "nucleus_results.csv", index=False)
    runs = runs.assign(**run_metric_columns(exact, grid))
    runs.to_csv(out / "runs.csv", index=False)

    resamples = Path(download_artifacts(config.resamples))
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
            **grid.summary(),
            "tolerance": float(config.histogram.tolerance),
            "errors": dict(zip(config.eval_runs, grid.errors, strict=True)),
        },
    }
    (out / "checks.json").write_text(json.dumps(checks, indent=1, default=str))
    check_private(out, slide_ids)
    return checks


@with_cli_args(["+postprocessing=test_results/radboud"])
@hydra.main(
    config_path="../../configs", config_name="postprocessing", version_base=None
)
@autolog
def main(config: DictConfig, logger: MLFlowLogger) -> None:
    with results_folder(logger) as out:
        checks = compute(config, logger.experiment, out)
        runs = pd.read_csv(out / "runs.csv")
        res = pd.read_csv(out / "nucleus_results.csv").iloc[0]
    params = {"resamples_sha256": checks["resamples"]["sha256"]}
    for r in runs.itertuples():
        params |= {
            f"eval_run_{r.seed}": r.eval_run,
            f"training_run_{r.seed}": r.training_run,
        }
    logger.log_hyperparams(params)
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
