"""Information sources, context and positions: comparisons and table (PANDA Radboud test).

Extends `postprocessing.comparisons.bootstrap_sources` to all compared configurations, with the same labels,
slide resamples and histogram grid. Comparisons are grouped into families; Holm is applied to
the AUPRC comparisons of a family, and the AUROC is supporting.

Every evaluation run is checked: the nuclei covered, the logged metrics, the checkpoint used and
the learning rate schedule across resumed trainings (`checks.csv`). Also writes precision-recall
curves. Everything is logged to one MLflow run.
"""

import json
import re
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import hydra
import numpy as np
import pandas as pd
import torch
import yaml
from mlflow.artifacts import download_artifacts
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient
from omegaconf import DictConfig
from rationai.mlkit import autolog, with_cli_args
from rationai.mlkit.lightning.loggers import MLFlowLogger

from postprocessing.common import logged_commit, results_folder
from postprocessing.comparisons.common import (
    COMPARISON_VALUES,
    CONFIGURATION_VALUES,
    LABEL_RULE,
    LOGGED_KEYS,
    SeedMeans,
    TestSet,
    comparison_table,
    configuration_table,
    eval_run_tags,
    load_test_set,
    max_difference,
    pr_curve,
    save_replicates,
    table_metrics,
)
from postprocessing.predictions import load_resamples
from postprocessing.stats import (
    METRICS,
    LogitGrid,
    exact_metrics,
    logit_grid,
    replicate_runs,
)


CHECKPOINT = re.compile(r"epoch=(\d+)-step=(\d+)")
RESUME = re.compile(r"/\d+/([0-9a-f]{32})/artifacts/checkpoints/(epoch=\d+-step=\d+)")


# --------------------------------------------------------------------------
# Per-run checks
# --------------------------------------------------------------------------


def date(ms: int | None) -> str | None:
    return datetime.fromtimestamp(ms / 1000, UTC).strftime("%Y-%m-%d") if ms else None


def resolved_config(run_id: str) -> dict:
    with TemporaryDirectory() as tmp:
        for name in ("configs/config-resolved.yaml", "configs/config.yaml"):
            try:
                path = download_artifacts(
                    run_id=run_id, artifact_path=name, dst_path=tmp
                )
            except MlflowException:
                continue
            return yaml.safe_load(Path(path).read_text())
    return {}


def monitored_metric(train_config: dict) -> tuple[str, str]:
    """The metric and mode of the training run's ModelCheckpoint."""
    if train_config.get("monitor"):
        return train_config["monitor"], train_config["checkpoint_mode"]
    text = json.dumps(train_config, default=str)
    return (
        re.search(r'"monitor": "([^"]+)"', text).group(1),  # type: ignore[union-attr]
        re.search(r'"mode": "(min|max)"', text).group(1),  # type: ignore[union-attr]
    )


def checkpoint_check(client: MlflowClient, run_id: str, fix_date: str) -> dict:
    """The checkpoint this evaluation used vs the training run's best validation epoch."""
    run = client.get_run(run_id)
    parent = run.data.tags["mlflow.parentRunId"]
    train = client.get_run(parent)
    train_config = resolved_config(parent)
    artifacts = [a.path for a in client.list_artifacts(parent, "checkpoints")]

    match = CHECKPOINT.search(str(resolved_config(run_id).get("checkpoint")))
    source = "evaluation config"
    if match is None and len(artifacts) == 1:
        match = CHECKPOINT.search(artifacts[0])
        source = "not recorded; the training run's only checkpoint artifact"
    epoch, step = (int(match[1]), int(match[2])) if match else (None, None)

    monitor, mode = monitored_metric(train_config)
    history = client.get_metric_history(parent, monitor)
    best = (min if mode == "min" else max)(history, key=lambda m: m.value)
    epochs = {m.step: int(m.value) for m in client.get_metric_history(parent, "epoch")}
    at_checkpoint = [m.value for m in history if abs(m.step - (step or -9)) <= 1]
    eval_date, train_date = date(run.info.start_time), date(train.info.start_time)
    return {
        "eval_run": run_id,
        "eval_date": eval_date,
        "eval_commit": logged_commit(run.data.tags)[:8] or None,
        "training_run": parent,
        "training_run_name": train.info.run_name,
        "training_status": train.info.status,
        "training_date": train_date,
        "checkpoint_epoch": epoch,
        "checkpoint_step": step,
        "checkpoint_source": source,
        "monitor": monitor,
        "monitor_mode": mode,
        "best_epoch": epochs.get(best.step),
        "best_value": best.value,
        "value_at_checkpoint": at_checkpoint[0] if at_checkpoint else None,
        "last_logged_epoch": epochs.get(max(m.step for m in history)),
        "checkpoint_is_best": epoch == epochs.get(best.step),
        "training_unfinished": train.info.status != "FINISHED",
        "validation_AUROC_at_evaluation": run.data.metrics.get("validation/AUROC"),
        "validation_AUROC_best_in_training": train.data.metrics.get(
            "best/validation/AUROC"
        ),
        "evaluated_before_block_mask_fix": eval_date < fix_date,
        "trained_before_block_mask_fix": train_date < fix_date,
        "logged": {m: run.data.metrics.get(k) for m, k in LOGGED_KEYS.items()},
    }


def scheduler_state(run_id: str, artifact: str) -> dict | None:
    """T_max, warmup steps and steps per epoch stored in a training checkpoint."""
    with TemporaryDirectory() as tmp:
        try:
            path = download_artifacts(
                run_id=run_id,
                artifact_path=f"checkpoints/{artifact}/checkpoint.ckpt",
                dst_path=tmp,
            )
        except MlflowException:
            return None
        state = torch.load(path, map_location="cpu", weights_only=False)
    schedulers = state.get("lr_schedulers")
    if not schedulers or "_schedulers" not in schedulers[0]:
        return None
    return {
        "t_max": int(schedulers[0]["_schedulers"][-1]["T_max"]),
        "warmup_steps": int(schedulers[0]["_milestones"][0]),
        "steps_per_epoch": state["global_step"] / (state["epoch"] + 1),
    }


def training_schedule_check(client: MlflowClient, training_run: str) -> dict:
    """`max_epochs` and the scheduler's T_max along a training run's chain of resumes."""
    artifacts = [a.path for a in client.list_artifacts(training_run, "checkpoints")]
    run_id: str | None = training_run
    artifact = CHECKPOINT.search(artifacts[0])[0] if len(artifacts) == 1 else None  # type: ignore[index]
    links = []
    while run_id:
        config = resolved_config(run_id)
        state = scheduler_state(run_id, artifact) if artifact else None
        max_epochs = (config.get("trainer") or {}).get("max_epochs")
        links.append(
            {
                "run": run_id[:8],
                "max_epochs": max_epochs,
                "t_max": state["t_max"] if state else None,
                "t_max_implied": round(
                    max_epochs * state["steps_per_epoch"] - state["warmup_steps"]
                )
                if state and max_epochs
                else None,
            }
        )
        resume = RESUME.search(str(config.get("checkpoint")))
        run_id, artifact = (resume[1], resume[2]) if resume else (None, None)

    def chain(key: str) -> str:
        return " <- ".join(str(link[key]) for link in links)

    max_epochs_changed = len({link["max_epochs"] for link in links}) > 1
    t_max_changed = len({link["t_max"] for link in links}) > 1
    t_max_mismatch = any(link["t_max"] != link["t_max_implied"] for link in links)
    unknown = any(link["t_max"] is None or link["max_epochs"] is None for link in links)
    if max_epochs_changed or (not unknown and (t_max_changed or t_max_mismatch)):
        verdict = "flagged"
    else:
        verdict = "unknown" if unknown else "ok"
    return {
        "resumes": len(links) - 1,
        "resume_chain": chain("run"),
        "max_epochs_chain": chain("max_epochs"),
        "scheduler_t_max_chain": chain("t_max"),
        "scheduler_t_max_implied_chain": chain("t_max_implied"),
        "max_epochs_changed_across_resume": max_epochs_changed,
        "scheduler_t_max_changed_across_resume": t_max_changed,
        "scheduler_t_max_differs_from_max_epochs": t_max_mismatch,
        "schedule_check": verdict,
    }


def run_table(
    config: DictConfig,
    client: MlflowClient,
    test: TestSet,
    exact: list[dict],
    grid: LogitGrid,
) -> pd.DataFrame:
    """Per run: checkpoint and schedule checks, recomputed against logged metrics."""
    rows = []
    for run, info, own, error in zip(
        test.runs, test.load_info, exact, grid.errors, strict=True
    ):
        check = checkpoint_check(client, run.eval_run, str(config.block_mask_fix_date))
        logged = check.pop("logged")
        schedule = training_schedule_check(client, check["training_run"])
        row = {**run._asdict(), **check, **schedule, **info}
        row["same_nuclei_as_first_run"] = True  # asserted by load_runs
        for m in METRICS:
            row[f"{m}_recomputed"] = own[m]
            row[f"{m}_logged"] = logged[m]
            row[f"{m}_recomputed_minus_logged"] = (
                None if logged[m] is None else own[m] - logged[m]
            )
            row[f"{m}_hist_minus_exact"] = error[m]
        rows.append(row)
        print(f"{run.configuration} seed {run.seed}: checked, {own}", flush=True)
    return pd.DataFrame(rows)


def run_summary(runs: pd.DataFrame) -> dict:
    """The runs that each check singles out."""
    evals = runs["eval_run"]
    logged = runs.dropna(subset=["AUPRC_logged"])
    difference = logged[[f"{m}_recomputed_minus_logged" for m in METRICS]]
    unfinished = ["eval_run", "training_run", "checkpoint_epoch", "last_logged_epoch"]
    return {
        "reproduction": {
            "runs_with_logged_test_metrics": logged["eval_run"].tolist(),
            "runs_without_logged_test_metrics": evals[
                runs["AUPRC_logged"].isna()
            ].tolist(),
            "max_abs_recomputed_minus_logged": float(
                np.abs(difference.to_numpy(float)).max()
            ),
        },
        "checkpoints": {
            "not_best_validation": evals[~runs["checkpoint_is_best"]].tolist(),
            "not_recorded_in_evaluation": evals[
                runs["checkpoint_source"] != "evaluation config"
            ].tolist(),
            "training_unfinished": runs.loc[
                runs["training_unfinished"], unfinished
            ].to_dict("records"),
        },
        "training_schedule": {
            status: sorted(
                set(runs.loc[runs["schedule_check"] == status, "training_run"])
            )
            for status in ("flagged", "unknown")
        },
        "evaluation_commits": {
            str(commit): evals[runs["eval_commit"] == commit].str[:8].tolist()
            for commit in runs["eval_commit"].unique()
        },
        **{
            key: evals[runs[key]].tolist()
            for key in (
                "evaluated_before_block_mask_fix",
                "trained_before_block_mask_fix",
            )
        },
    }


# --------------------------------------------------------------------------
# Main computation
# --------------------------------------------------------------------------


def pr_curves(config: DictConfig, test: TestSet, grid: LogitGrid) -> dict:
    """Each seed's precision on the recall grid, for the configurations of the figure."""
    recall = np.linspace(0, 1, int(config.pr_curves.recall_grid))
    curves = {
        name: np.stack(
            [
                pr_curve(*grid.histogram(p, test.y), recall)
                for run, p in zip(test.runs, test.probs, strict=True)
                if run.configuration == name
            ]
        )
        for name in config.pr_curves.configurations
    }
    return {"recall": recall, **curves}


def against_first_analysis(
    folder: Path, configurations: pd.DataFrame, comparisons: pd.DataFrame
) -> dict:
    """The differences to the tables of the Q2 run, whose configurations are repeated here."""
    conf = pd.read_csv(folder / "configurations.csv").merge(
        configurations, on=["configuration", "metric"], suffixes=("_q2", "")
    )
    comp = pd.read_csv(folder / "comparisons.csv").merge(
        comparisons[comparisons["family"] == "sources"],
        on=["comparison", "metric"],
        suffixes=("_q2", ""),
    )
    return {
        "max_abs_configuration_difference": max_difference(
            conf, ["point", "ci_lo", "ci_hi"], "_q2"
        ),
        "max_abs_comparison_difference": max_difference(
            comp, ["difference", "ci_lo", "ci_hi", "p"], "_q2"
        ),
    }


def compute(config: DictConfig, client: MlflowClient, out: Path) -> dict:
    b = config.bootstrap
    q2_dir = Path(download_artifacts(config.q2_uri))
    q2_checks = json.loads((q2_dir / "checks.json").read_text())
    test = load_test_set(config)
    counts = test.counts()
    for key in ("nuclei", "carcinoma_nuclei"):
        assert counts[key] == q2_checks["counts"][key], "not the Q2 nucleus set"

    exact = [exact_metrics(test.y, p) for p in test.probs]
    grid = logit_grid(
        test.probs,
        test.y,
        exact,
        q2_checks["histogram"]["logit_range"],
        n_bins=int(q2_checks["histogram"]["n_bins"]),
        **config.histogram,
    )
    runs = run_table(config, client, test, exact, grid)

    resamples = str(q2_dir / config.resamples_file)
    weights = load_resamples(resamples, test.slides["slide_id"].tolist(), test.positive)
    replicates = replicate_runs(test.probs, test.y, test.slide, weights, grid)
    save_replicates(out / "replicates.npz", test.runs, replicates)
    np.savez_compressed(out / "pr_curves.npz", **pr_curves(config, test, grid))

    means = SeedMeans(test.runs, exact, replicates, b.ci_level)
    configurations = configuration_table(
        config.configurations, means, ("label", "source")
    )
    comparisons = pd.concat(
        [
            comparison_table(name, family.comparisons, means, b.alpha)
            for name, family in config.families.items()
        ],
        ignore_index=True,
    )
    pd.DataFrame([counts]).to_csv(out / "counts.csv", index=False)
    runs.to_csv(out / "checks.csv", index=False)
    configurations.to_csv(out / "configurations.csv", index=False)
    comparisons.to_csv(out / "comparisons.csv", index=False)

    checks = {
        "counts": counts,
        "labels": LABEL_RULE,
        "resamples": {
            "file": f"{config.q2_uri}/{config.resamples_file}",
            "n_resamples": len(weights),
            "seed": int(np.load(resamples)["seed"]),
            "slides_identical": True,
            "strata_identical": True,
        },
        **run_summary(runs),
        "histogram": {
            "n_bins": grid.n_bins,
            "logit_range_q2": [grid.lo, grid.hi],
            "tolerance": float(config.histogram.tolerance),
            "max_abs_error": grid.max_error,
        },
        "q2_reproduced": {
            "third_shape_model_run_q2": config.q2_third_shape_model_run,
            **against_first_analysis(q2_dir, configurations, comparisons),
        },
    }
    (out / "checks.json").write_text(json.dumps(checks, indent=1, default=str))
    return checks


@with_cli_args(["+postprocessing=comparisons/results_sources"])
@hydra.main(
    config_path="../../configs", config_name="postprocessing", version_base=None
)
@autolog
def main(config: DictConfig, logger: MLFlowLogger) -> None:
    tags = eval_run_tags(config.configurations)
    with results_folder(logger, tags=tags) as out:
        checks = compute(config, logger.experiment, out)
        configurations = pd.read_csv(out / "configurations.csv")
        comparisons = pd.read_csv(out / "comparisons.csv")
    histogram = checks["histogram"]
    logger.log_metrics(
        {f"counts/{k}": float(v) for k, v in checks["counts"].items()}
        | {f"histogram/{k}": histogram[k] for k in ("n_bins", "max_abs_error")}
        | table_metrics("test", configurations, ["configuration"], CONFIGURATION_VALUES)
        | table_metrics(
            "diff", comparisons, ["family", "comparison"], COMPARISON_VALUES
        )
    )


if __name__ == "__main__":
    main()
