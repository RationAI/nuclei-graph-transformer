"""Run checks and result columns shared by the nucleus-level test results."""

from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
from mlflow.entities import Run
from mlflow.tracking import MlflowClient
from numpy.typing import NDArray
from omegaconf import DictConfig

from postprocessing.predictions import model_config, run_config
from postprocessing.stats import METRICS, LogitGrid, percentile_interval


RESULT_COUNTS = (
    "test_slides",
    "patients",
    "labeled_nuclei",
    "positive_nuclei",
    "ignored_nuclei",
    "prevalence",
)


# --------------------------------------------------------------------------
# Runs
# --------------------------------------------------------------------------


class EvaluatedRun(NamedTuple):
    """An evaluation run and its training run, with their resolved configs."""

    evaluation: Run
    training: Run
    eval_config: dict
    train_config: dict
    checkpoints: list[str]  # kept in the training run


def load_evaluated_run(client: MlflowClient, eval_id: str, tmp: Path) -> EvaluatedRun:
    evaluation = client.get_run(eval_id)
    train_id = evaluation.data.tags["mlflow.parentRunId"]
    return EvaluatedRun(
        evaluation,
        client.get_run(train_id),
        run_config(client, eval_id, tmp),
        run_config(client, train_id, tmp),
        [f.path for f in client.list_artifacts(train_id, "checkpoints")],
    )


def checkpoint_monitors(train_config: dict) -> str:
    """The metrics monitored by the training's ModelCheckpoint callbacks."""
    callbacks = train_config["trainer"].get("callbacks") or []
    if isinstance(callbacks, dict):
        callbacks = list(callbacks.values())
    return ",".join(
        str(c.get("monitor"))
        for c in callbacks
        if isinstance(c, dict) and c.get("_target_", "").endswith("ModelCheckpoint")
    )


def training_columns(
    client: MlflowClient, run: EvaluatedRun, config: DictConfig
) -> dict:
    """The model settings and training state of a run, for `runs.csv`."""
    training, train_config = run.training, run.train_config
    settings = model_config(train_config)
    params, metrics = training.data.params, training.data.metrics
    fix = pd.Timestamp(config.block_mask_fix_date, tz="UTC")
    epochs = client.get_metric_history(training.info.run_id, "epoch")

    def before_fix(milliseconds: int) -> bool:
        return pd.Timestamp(milliseconds, unit="ms", tz="UTC") < fix

    return {
        "training_run": training.info.run_id,
        "eval_run": run.evaluation.info.run_id,
        **settings,
        "params_disagreeing_with_config": ",".join(
            k
            for k in config.expected_config
            if params.get(k, settings[k]) != settings[k]
        ),
        "checkpoint_monitor": checkpoint_monitors(train_config),
        "training_split_size": train_config["data"]["split_size"],
        "checkpoints_in_training_run": len(run.checkpoints),
        "best_validation_epoch": int(metrics["best/epoch"]),
        "best_validation_loss": metrics.get("best/validation/loss"),
        "best_validation_AUPRC": metrics.get("best/validation/AUPRC"),
        "last_logged_epoch": int(metrics["epoch"]),
        "max_epochs": train_config["trainer"]["max_epochs"],
        "training_status": training.info.status,
        "trained_before_block_mask_fix": before_fix(max(m.timestamp for m in epochs)),
        "evaluated_before_block_mask_fix": before_fix(run.evaluation.info.start_time),
    }


def check_training_runs(runs: pd.DataFrame, config: DictConfig) -> None:
    """Three seeds with the expected settings, each evaluated at its best validation epoch."""
    assert len(runs) == 3 and runs["training_run"].is_unique, "need 3 distinct seeds"
    assert (runs["params_disagreeing_with_config"] == "").all(), (
        "MLflow params contradict the config"
    )
    for key, value in config.expected_config.items():
        assert (runs[key] == str(value)).all(), f"training {key} != {value}"
        if f"eval_{key}" in runs:
            evaluated = runs[f"eval_{key}"].dropna().astype(str)
            assert (evaluated == str(value)).all(), f"evaluation {key} != {value}"
    assert (runs["checkpoint_monitor"] == config.checkpoint_monitor).all()
    assert (runs["training_split_size"] > 0).all(), "no validation split"
    assert (runs["checkpoints_in_training_run"] == 1).all()
    assert (runs["checkpoint_run"] == runs["training_run"]).all(), (
        "evaluation loads another run's checkpoint"
    )
    assert (runs["checkpoint_epoch"] == runs["best_validation_epoch"]).all(), (
        "evaluated checkpoint is not the best validation epoch"
    )


# --------------------------------------------------------------------------
# Results
# --------------------------------------------------------------------------


def run_metric_columns(exact: list[dict], grid: LogitGrid) -> dict[str, list[float]]:
    """Each run's exact metrics and their histogram errors, for `runs.csv`."""
    return {
        f"{m}_{name}": [run[m] for run in values]
        for name, values in (("exact", exact), ("hist_minus_exact", grid.errors))
        for m in METRICS
    }


def result_columns(
    exact: list[dict[str, float]],
    replicates: dict[str, NDArray],
    ci_level: float,
    metrics: tuple[str, ...] = METRICS,
) -> dict[str, float]:
    """Each metric's seed mean with its interval, the seeds and their SD."""
    row: dict[str, float] = {}
    for m in metrics:
        seeds = np.array([run[m] for run in exact])
        lo, hi = percentile_interval(replicates[m].mean(0), ci_level)
        row |= {
            m: float(seeds.mean()),
            f"{m}_ci_lo": lo,
            f"{m}_ci_hi": hi,
            **{f"{m}_seed_{k}": float(v) for k, v in enumerate(seeds, start=1)},
            f"{m}_seed_sd": float(seeds.std(ddof=1)),
        }
    return row
