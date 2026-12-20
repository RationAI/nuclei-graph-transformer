"""Checks of the runs behind the position ablation on PANDA Radboud test.

Stages:
    runs: per evaluation run, whether the model settings are those of its configuration and of
        the training run, whether the checkpoint is the best epoch, the evaluation commit and the
        test table (preflight_runs.csv). Downloads the predictions, configs and checkpoints for the
        next stage.
    commits: whether the stored predictions of runs evaluated at another commit reproduce at
        `reference_commit`. Re-predicts a sample of slides at both commits (the run's own commit
        gives the noise of re-prediction; commit_check.csv). On its own it reads `runs_table`.

    python -m postprocessing.comparisons.positions_checks
"""

import re
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import hydra
import numpy as np
import pandas as pd
import yaml
from mlflow.artifacts import download_artifacts
from mlflow.tracking import MlflowClient
from omegaconf import DictConfig
from rationai.mlkit import autolog, with_cli_args
from rationai.mlkit.lightning.loggers import MLFlowLogger

from postprocessing.comparisons.results_sources import (
    checkpoint_check,
    training_schedule_check,
)
from postprocessing.concepts.context_probes_extract import compare
from postprocessing.predictions import label_predictions, load_labels, load_run, remap
from postprocessing.run_at_commit import run_worker


CONFIG_FILE = "configs/config-resolved.yaml"
COMMIT_TAGS = ("mlflow.source.git.commit", "code_commit", "git.commit", "git_commit")
DEFAULTS = {"context": "knn", "use_rope": True, "attention_variant": "standard"}


# --------------------------------------------------------------------------
# runs
# --------------------------------------------------------------------------


def run_config(run_id: str, config: DictConfig) -> dict:
    """The resolved config of a run, kept in the work folder."""
    folder = Path(config.work_dir) / run_id
    if not (folder / CONFIG_FILE).exists():
        download_artifacts(
            run_id=run_id, artifact_path=CONFIG_FILE, dst_path=str(folder)
        )
    return yaml.safe_load((folder / CONFIG_FILE).read_text())


def model_settings(run: dict) -> dict:
    """Model settings of a run config; `DEFAULTS` for those that old configs lack."""
    net, data = run["model"]["net"]["config"], run["data"]
    context = data.get("context", DEFAULTS["context"])
    return {
        "embedding_mode": data["dataset"]["embedding_mode"],
        "net_embedding_mode": net.get("embedding_mode"),
        "context": context,
        "net_context": net.get("context", context),
        "k": data["k"],
        "block_size": data["block_size"],
        "use_rope": net.get("use_rope", DEFAULTS["use_rope"]),
        "attention_variant": net.get(
            "attention_variant", DEFAULTS["attention_variant"]
        ),
        "dim": net.get("dim"),
        "num_layers": net.get("num_layers"),
        "num_heads": net.get("num_heads"),
    }


def as_expected(settings: dict, expected: dict) -> bool:
    allowed = {k: v if isinstance(v, list) else [v] for k, v in expected.items()}
    return all(settings[k] in values for k, values in allowed.items())


def download_checkpoint(
    client: MlflowClient, training_run: str, config: DictConfig
) -> str:
    """Path of the training run's checkpoint, relative to the work folder."""
    folder = Path(config.work_dir) / training_run
    (artifact,) = client.list_artifacts(training_run, "checkpoints")
    if not list((folder / artifact.path).rglob("*.ckpt")):
        client.download_artifacts(training_run, artifact.path, str(folder))
    (checkpoint,) = (folder / artifact.path).rglob("*.ckpt")
    return checkpoint.relative_to(config.work_dir).as_posix()


def check_run(
    client: MlflowClient,
    eval_run: str,
    training_run: str,
    expected: dict,
    slide_ids: list[str],
    config: DictConfig,
) -> dict:
    run = client.get_run(eval_run)
    assert run.data.tags["mlflow.parentRunId"] == training_run, eval_run
    eval_config = run_config(eval_run, config)
    training = model_settings(run_config(training_run, config))
    # a later metrics step in the same run replaces the config of the prediction
    recorded = "model" in eval_config
    evaluation = model_settings(eval_config) if recorded else training
    if recorded:
        table = "predict" if eval_config.get("mode") == "predict" else "test"
        metadata_uri = eval_config["data"]["metadata"].get(table)
    else:
        metadata_uri = eval_config.get("metadata_uri")
    commit = next((run.data.tags[t] for t in COMMIT_TAGS if t in run.data.tags), "")
    checkpoint = checkpoint_check(client, eval_run, config.block_mask_fix_date)
    checkpoint.pop("logged")
    source = re.search(r"/([0-9a-f]{32})/", str(eval_config.get("checkpoint")))
    _, predictions = load_run(
        eval_run,
        slide_ids,
        Path(config.predictions_cache_dir),
        config.predictions_artifact,
    )
    return {
        "eval_run": eval_run,
        "training_run": training_run,
        "eval_commit": commit[:8],
        "at_reference_commit": commit.startswith(config.reference_commit),
        "eval_status": run.info.status,
        "eval_config_recorded": recorded,
        "eval_test_metadata_is_thesis": metadata_uri == config.metadata_uri,
        **{f"train_{k}": v for k, v in training.items()},
        "train_eval_model_differ_in": ",".join(
            k for k in training if training[k] != evaluation[k]
        ),
        "config_as_expected": as_expected(training, expected)
        and as_expected(evaluation, expected),
        "checkpoint_from_training_run": bool(source) and source[1] == training_run,
        **checkpoint,
        **training_schedule_check(client, training_run),
        **{f"predictions_{k}": v for k, v in predictions.items()},
        "local_checkpoint": download_checkpoint(client, training_run, config),
    }


def check_runs(config: DictConfig) -> pd.DataFrame:
    client = MlflowClient()
    slides = pd.read_parquet(download_artifacts(config.metadata_uri))
    slide_ids = sorted(slides["slide_id"])
    rows = []
    for name, configuration in config.configurations.items():
        expected = {**config.common, **configuration.expected}
        for seed, (eval_run, training_run) in enumerate(configuration.runs.items(), 1):
            row = check_run(client, eval_run, training_run, expected, slide_ids, config)
            rows.append({"configuration": name, "seed": seed, **row})
    table = pd.DataFrame(rows)
    checks = [
        "config_as_expected",
        "checkpoint_from_training_run",
        "checkpoint_is_best",
        "eval_test_metadata_is_thesis",
    ]
    columns = ["configuration", "seed", "eval_commit", *checks]
    print(table[[*columns, "train_eval_model_differ_in"]].to_string(index=False))
    return table


# --------------------------------------------------------------------------
# commits
# --------------------------------------------------------------------------


def repredict(run: pd.Series, commit: str, config: DictConfig) -> pd.DataFrame:
    """Predictions of the run's checkpoint on the sample, with the code of `commit`."""
    folder = Path(config.repredictions_dir) / commit
    out = folder / f"{run.training_run}_testsample.parquet"
    if not out.exists():
        work_dir = Path(config.work_dir)
        cfg = run_config(run.eval_run, config)
        if "model" not in cfg:
            cfg = run_config(run.training_run, config)
        cfg = remap(cfg, config)
        cfg["data"].setdefault("context", DEFAULTS["context"])
        cfg_path = work_dir / run.eval_run / "config-remapped.yaml"
        cfg_path.write_text(yaml.safe_dump(cfg))
        checkpoint = work_dir / run.local_checkpoint
        job = {
            "slides": config.commit_check.slides,
            "runs": [{"checkpoint": str(checkpoint), "config": str(cfg_path)}],
            "outputs": [str(out)],
            "device": config.device,
        }
        name = f"testsample_{run.training_run[:8]}"
        run_worker("nucleus_inference_at_commit", commit, job, work_dir / "jobs", name)
    return pd.read_parquet(out)


def check_commits(config: DictConfig, runs: pd.DataFrame) -> pd.DataFrame:
    runs = runs.set_index("eval_run", drop=False)
    slides = pd.read_parquet(config.commit_check.slides)
    test = pd.read_parquet(download_artifacts(config.metadata_uri))
    position = {s: i for i, s in enumerate(sorted(test["slide_id"]))}
    sample = {position[s]: i for i, s in enumerate(slides["slide_id"])}
    labels = load_labels(slides, Path(config.supervision_dir), config.label_column)

    rows = []
    for eval_run in config.commit_check.eval_runs:
        run = runs.loc[eval_run]
        stored = pd.read_parquet(
            Path(config.predictions_cache_dir) / f"{eval_run}.parquet"
        )
        stored = stored[stored["slide"].isin(sample)]
        stored = stored.assign(slide=stored["slide"].map(sample).astype(np.int16))
        stored = stored.sort_values(["slide", "key"], ignore_index=True)
        y, _ = label_predictions(stored, labels, slides["is_carcinoma"].to_numpy(bool))
        for commit, role in (
            (config.reference_commit, "reference"),
            (str(run.eval_commit), "own (noise floor)"),
        ):
            row = {
                "configuration": run.configuration,
                "seed": run.seed,
                "eval_run": eval_run,
                "training_run": run.training_run,
                "repredicted_at": commit,
                "role": role,
            }
            try:
                new = repredict(run, commit, config)
            except subprocess.CalledProcessError:
                if role == "reference":
                    raise
                row["role"] = f"{role}: the inference does not run at this commit"
            else:
                row |= {"sample_slides": len(slides), **compare(stored, new, y)}
            rows.append(row)
            print(row, flush=True)
    return pd.DataFrame(rows)


@with_cli_args(["+postprocessing=comparisons/positions_checks"])
@hydra.main(
    config_path="../../configs", config_name="postprocessing", version_base=None
)
@autolog
def main(config: DictConfig, logger: MLFlowLogger) -> None:
    with TemporaryDirectory() as tmp:
        if "runs" in config.stages:
            runs = check_runs(config)
            runs.to_csv(Path(tmp, "preflight_runs.csv"), index=False)
        else:
            runs = pd.read_csv(download_artifacts(config.runs_table))
        if "commits" in config.stages:
            commits = check_commits(config, runs)
            commits.to_csv(Path(tmp, "commit_check.csv"), index=False)
        logger.log_artifacts(tmp)


if __name__ == "__main__":
    main()
