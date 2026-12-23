"""Test predictions of the outline ladder: the command for every training run.

The ladder is the control model trained with the outline of each nucleus cut to K elliptic
Fourier harmonics (K = 1, 2, 4, 8, 16, three seeds each, PANDA Radboud). For every training
run of the config this reads its state, its seed and the checkpoint it stored from MLflow.
A finished run without test predictions gets its prediction command, after a check that the
prediction config repeats the model of the run's stored config. The commands are printed, or
run here one after another with `run=true`. Runs that still train are listed and left out,
so the call can be repeated as the trainings end.

No analysis and no MLflow run of its own: each prediction is a child run of its training run.

    python -m postprocessing.context_paper.outline_ladder_predictions
    python -m postprocessing.context_paper.outline_ladder_predictions run=true
"""

import json
import os
import re
import shlex
import subprocess
import sys
from collections.abc import Iterable, Mapping
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NamedTuple

import hydra
from mlflow.tracking import MlflowClient
from omegaconf import DictConfig
from rationai.mlkit import with_cli_args

from postprocessing.common import REPO
from postprocessing.predictions import run_config


CHECKPOINT_FOLDER = re.compile(r"epoch=\d+-step=\d+")
# what a prediction has to repeat of its training run
MODEL_KEYS = (
    "model._target_",
    "model.net.",
    "data.k",
    "data.context",
    "data.block_size",
    "data.dataset.efd_order",
    "data.dataset.embedding_mode",
)
# options deleted from the code since the control of 2026-11-18 (slide-level pooling, self
# head): a stored config may hold them, but only at these defaults, which left the model as
# it is now
REMOVED_DEFAULTS = {
    "model.net.config.pooling": "attention",
    "model.net.config.topk_frac": 0.01,
    "model.net.config.topk_min": 50,
    "model.net.config.self_head": False,
}
COMPOSE = """
import json, sys
import nuclei_graph.__main__  # resolvers
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
with initialize_config_dir(sys.argv[1], version_base=None, job_name="ml"):
    c = compose("ml", overrides=sys.argv[2:])
parts = {k: OmegaConf.to_container(c[k], resolve=True) for k in ("model", "data")}
print(json.dumps(parts | {"role": OmegaConf.select(c, "logger.tags.role")}))
"""


class TrainingRun(NamedTuple):
    order: int
    seed: int
    run_id: str
    experiment_id: str
    status: str
    checkpoint: str | None  # folder of the stored checkpoint, of a finished run
    model: dict  # MODEL_KEYS of the stored config
    predictions: dict[str, str]  # status of its prediction runs, by run id


def flat(d: Mapping, prefix: str = "") -> dict:
    out: dict = {}
    for k, v in d.items():
        out |= (
            flat(v, f"{prefix}{k}.") if isinstance(v, Mapping) else {f"{prefix}{k}": v}
        )
    return out


def model_keys(config: Mapping) -> dict:
    return {k: v for k, v in flat(config).items() if k.startswith(MODEL_KEYS)}


def stored_checkpoint(folders: Iterable[str]) -> str:
    """The checkpoint a finished run kept: its only `epoch=E-step=S` folder."""
    kept = sorted(f for f in folders if CHECKPOINT_FOLDER.fullmatch(f))
    assert len(kept) == 1, f"one stored checkpoint expected, found {kept}"
    return kept[0]


def model_differences(trained: Mapping, predicted: Mapping) -> dict[str, tuple]:
    """Keys of the model that differ: (value of the training run, value of the prediction)."""
    absent = "<absent>"
    return {
        k: (trained.get(k, absent), predicted.get(k, absent))
        for k in sorted(set(trained) | set(predicted))
        if trained.get(k, absent) != predicted.get(k, absent)
        and not (k not in predicted and trained[k] == REMOVED_DEFAULTS.get(k, absent))
    }


def prediction_arguments(run: TrainingRun, config: DictConfig) -> list[str]:
    """The arguments of `nuclei_graph` for the test predictions of a finished run."""
    assert run.checkpoint is not None, f"{run.run_id} stored no checkpoint yet"
    checkpoint = (
        f"mlflow-artifacts:/{run.experiment_id}/{run.run_id}/artifacts/checkpoints/"
        f"{run.checkpoint}/checkpoint.ckpt"
    )
    arguments = [
        "~experiment/modeling/training",
        f"+experiment/modeling/prediction={config.prediction_config}",
        f"data.dataset.efd_order={run.order}",
        # the checkpoint folder holds equals signs: Hydra needs the value in quotes
        f'checkpoint="{checkpoint}"',
        f"mlflow_parent_run_id={run.run_id}",
    ]
    return arguments + ([] if config.masks else ["~trainer.callbacks.nuclei_masks"])


def command(arguments: Iterable[str]) -> str:
    """The shell command of a cluster job."""
    return shlex.join(["uv", "run", "-m", "nuclei_graph", *arguments])


@cache
def composed_prediction(prediction_config: str, order: int) -> dict:
    """Model keys and role tag of the prediction config at an outline order (own process)."""
    out = subprocess.run(
        [
            sys.executable,
            "-c",
            COMPOSE,
            str(REPO / "configs"),
            "~experiment/modeling/training",
            f"+experiment/modeling/prediction={prediction_config}",
            f"data.dataset.efd_order={order}",
        ],
        cwd=REPO,
        env={**os.environ, "PYTHONPATH": str(REPO)},
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    composed = json.loads(out.strip().splitlines()[-1])
    return {"role": composed.pop("role"), "model": model_keys(composed)}


def read_run(
    client: MlflowClient, config: DictConfig, order: int, run_id: str, tmp: Path
) -> TrainingRun:
    run = client.get_run(run_id)
    stored = run_config(client, run_id, tmp)
    assert stored["mode"] == "fit", f"{run_id} is not a training run"
    assert stored["data"]["dataset"]["efd_order"] == order, (
        f"{run_id} was trained with order {stored['data']['dataset']['efd_order']}, "
        f"listed under {order}"
    )
    children = client.search_runs(
        [run.info.experiment_id],
        f"tags.mlflow.parentRunId = '{run_id}' "
        f"and tags.role = '{config.prediction_role}'",
    )
    checkpoint = None
    if run.info.status == "FINISHED":
        folders = client.list_artifacts(run_id, "checkpoints")
        checkpoint = stored_checkpoint(Path(f.path).name for f in folders)
    return TrainingRun(
        order=order,
        seed=int(stored["seed"]),
        run_id=run_id,
        experiment_id=run.info.experiment_id,
        status=run.info.status,
        checkpoint=checkpoint,
        model=model_keys(stored),
        predictions={c.info.run_id: c.info.status for c in children},
    )


def pending(runs: Iterable[TrainingRun]) -> list[TrainingRun]:
    """Finished training runs with no finished and no running test predictions."""
    return [
        r
        for r in runs
        if r.status == "FINISHED"
        and not {"FINISHED", "RUNNING"} & set(r.predictions.values())
    ]


def table(runs: Iterable[TrainingRun]) -> str:
    lines = [
        f"{'K':>2}  seed  {'training run':32}  {'state':8}  checkpoint, predictions"
    ]
    for r in runs:
        done = [f"{i} ({s.lower()})" for i, s in r.predictions.items()]
        notes = [r.checkpoint or "", f"test predictions: {', '.join(done) or 'none'}"]
        lines.append(
            f"{r.order:>2}  {r.seed:>4}  {r.run_id:32}  {r.status:8}  "
            + ", ".join(n for n in notes if n)
        )
    return "\n".join(lines)


@with_cli_args(["+postprocessing=context_paper/outline_ladder_predictions"])
@hydra.main(
    config_path="../../configs", config_name="postprocessing", version_base=None
)
def main(config: DictConfig) -> None:
    client = MlflowClient()
    with TemporaryDirectory() as tmp:
        runs = [
            read_run(client, config, int(order), run_id, Path(tmp))
            for order, run_ids in config.ladder.items()
            for run_id in run_ids
        ]
    rungs = [(r.order, r.seed) for r in runs]
    assert len(set(rungs)) == len(rungs), "two runs of one order share a seed"
    print(table(runs))

    todo = pending(runs)
    for run in todo:
        prediction = composed_prediction(str(config.prediction_config), run.order)
        assert prediction["role"] == config.prediction_role, prediction["role"]
        differ = model_differences(run.model, prediction["model"])
        assert not differ, f"{run.run_id}: the prediction config differs in {differ}"
    print(
        f"\n{len(todo)} of {len(runs)} training runs are finished and have no test "
        "predictions; the prediction config repeats the model of each."
    )
    for run in todo:
        arguments = prediction_arguments(run, config)
        print(f"\n# K = {run.order}, seed {run.seed}\n{command(arguments)}", flush=True)
        if config.run:
            subprocess.run(
                [sys.executable, "-m", "nuclei_graph", *arguments],
                cwd=REPO,
                env={**os.environ, "PYTHONPATH": str(REPO)},
                check=True,
            )


if __name__ == "__main__":
    main()
