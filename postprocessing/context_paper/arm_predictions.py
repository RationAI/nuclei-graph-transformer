"""Predictions of the trained arms: the commands for every training run.

An arm is a configuration trained for the paper on PANDA Radboud, with its seeds: the rungs
of the outline ladder (the control model with the outline of each nucleus cut to K elliptic
Fourier harmonics) and the models with explicit neighbor lists. For every training run of
the config this reads its state, its seed and the weights it stored from MLflow. A run whose
weights are final gets a command for every kind of predictions that it does not have of them:

    pieces      the crops of the exchange test (piece_size_sweep, stage predict_comparisons)
    validation  the validation slides, for its thresholds (coupling_table, stage validation)
    test        the test slides (nuclei_graph), after a check that the prediction config
                repeats the model of the run's stored config
    same_slide  pieces of the exchange test with tissue of their own slide around them
                (same_slide_exchange, stage predict_comparisons); only on request
    same_slide_alone  the same pieces as the only tumour of their crop: the slide's other
                carcinoma is left out (same_slide.other_carcinoma=removed); only on request
    same_slide_controls  the controls of these crops (same_slide.crops=controls): an intact
                field of the other slide, and tissue of another slide that holds carcinoma;
                only on request

The commands are printed, or run here one after another with `run=true`. The other runs are
listed and left out, so the call can be repeated as the trainings go on.

The weights are the checkpoint a finished run kept, or those a run logged after a fixed epoch
(`epoch`), which are final while the run still trains.

No analysis and no MLflow run of its own: each prediction is a child run of its training run,
found again by its role.

    python -m postprocessing.context_paper.arm_predictions
    python -m postprocessing.context_paper.arm_predictions epoch=199
    python -m postprocessing.context_paper.arm_predictions run=true 'kinds=[pieces,validation]'
"""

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
from mlflow.entities import Run
from mlflow.tracking import MlflowClient
from omegaconf import DictConfig
from rationai.mlkit import with_cli_args

from postprocessing.common import REPO, composed_config
from postprocessing.predictions import run_config


CHECKPOINT_FOLDER = re.compile(r"epoch=\d+-step=\d+")
# what a prediction has to repeat of its training run
MODEL_KEYS = (
    "model._target_",
    "model.net.",
    "data.k",
    "data.context",
    "data.block_size",
    "data.dilation",
    "data.dataset.efd_order",
    "data.dataset.embedding_mode",
    "data.dataset.patch_size",
)
KEPT = "checkpoint"  # the checkpoint a finished run kept
ANALYSES = "postprocessing.context_paper"
# the modules that make each kind of predictions, and the role of its runs (test: the arm's)
MODULES = {
    "pieces": f"{ANALYSES}.piece_size_sweep",
    "validation": f"{ANALYSES}.coupling_table",
    "test": "nuclei_graph",
    "same_slide": f"{ANALYSES}.same_slide_exchange",
    "same_slide_alone": f"{ANALYSES}.same_slide_exchange",
    "same_slide_controls": f"{ANALYSES}.same_slide_exchange",
}
ROLES = {
    "pieces": "piece_predictions",
    "validation": "validation_predictions",
    "same_slide": "same_slide_predictions",
    "same_slide_alone": "same_slide_alone_predictions",
    "same_slide_controls": "same_slide_controls_predictions",
}
SAME_SLIDE = (
    "same_slide",
    "same_slide_alone",
    "same_slide_controls",
)  # the kinds that `same_slide_exchange` makes
# the arguments that tell its crops from those of the kind same_slide
SAME_SLIDE_CROPS = {
    "same_slide_alone": ["same_slide.other_carcinoma=removed"],
    "same_slide_controls": [
        "same_slide.other_carcinoma=removed",
        "same_slide.crops=controls",
    ],
}
# what a run of each kind has stored once its predictions are made
STORED = {
    "pieces": "predictions",
    "validation": "validation",
    "test": "predictions",
    "same_slide": "units.parquet",
    "same_slide_alone": "units.parquet",
    "same_slide_controls": "units.parquet",
}
# options added to the code since: a stored config without them was trained at these values
ADDED_DEFAULTS = {"data.dilation": 1}
WITHOUT_PATCHES = ("efd", "blank")  # tokens that read no patches: outlines, positions
PATCH_KEYS = ("data.dataset.patch_size",)
# options deleted from the code since the control of 2026-11-18 (slide-level pooling, self
# head): a stored config may hold them, but only at these defaults, which left the model as
# it is now
REMOVED_DEFAULTS = {
    "model.net.config.pooling": "attention",
    "model.net.config.topk_frac": 0.01,
    "model.net.config.topk_min": 50,
    "model.net.config.self_head": False,
}


class TrainingRun(NamedTuple):
    arm: str
    seed: int
    run_id: str
    experiment_id: str
    status: str
    commit: str
    checkpoint: str | None  # artifact folder of the weights, once they are final
    model: dict  # MODEL_KEYS of the stored config
    arguments: dict  # values of the stored config that the prediction config asks for
    # per kind the status of its prediction runs of these weights, by run id
    predictions: dict[str, dict[str, str]]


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


def weights_name(config: DictConfig) -> str:
    """The weights to predict with: `KEPT`, or the folder of a fixed epoch."""
    return KEPT if config.epoch is None else f"epoch={int(config.epoch)}"


def model_differences(trained: Mapping, predicted: Mapping) -> dict[str, tuple]:
    """Keys of the model that differ: (value of the training run, value of the prediction)."""
    absent = "<absent>"
    no_patches = trained.get("data.dataset.embedding_mode") in WITHOUT_PATCHES
    return {
        k: (trained.get(k, absent), predicted.get(k, absent))
        for k in sorted(set(trained) | set(predicted))
        if trained.get(k, absent) != predicted.get(k, absent)
        and not (k not in predicted and trained[k] == REMOVED_DEFAULTS.get(k, absent))
        and not (k not in trained and predicted[k] == ADDED_DEFAULTS.get(k, absent))
        and not (no_patches and k in PATCH_KEYS)
    }


def kinds_of(config: DictConfig, arm: str) -> list[str]:
    """The kinds of predictions asked for that the arm takes part in, in the order asked for."""
    kinds = [str(k) for k in config.kinds]
    assert set(kinds) <= set(MODULES), kinds
    own = config.arms[arm].get("kinds")
    return [k for k in kinds if own is None or k in own]


def model_name(run: TrainingRun) -> str:
    """The arm with its arguments, which names its logits: radboud_rpv_dilation_85."""
    arguments = (f"{k.rsplit('.', 1)[-1]}_{v}" for k, v in run.arguments.items())
    return "_".join([run.arm, *arguments])


def weights_reference(run: TrainingRun, config: DictConfig) -> str:
    """The run for its kept checkpoint, `<run>@epoch=<E>` for the weights of an epoch."""
    weights = weights_name(config)
    return run.run_id if weights == KEPT else f"{run.run_id}@{weights}"


def analysis_arguments(run: TrainingRun, config: DictConfig, kind: str) -> list[str]:
    """The arguments of the module that predicts the pieces or the validation slides.

    The pieces are read in the same way in both kinds of surroundings.
    """
    assert run.checkpoint is not None, (
        f"{run.run_id} stored no weights of this kind yet"
    )
    name, weights = model_name(run), weights_name(config)
    ref = weights_reference(run, config)
    if kind in ("pieces", *SAME_SLIDE):
        model = (
            f"from_training_runs:true,title:{name},eval_runs:['{ref}'],"
            f"commits:['{run.commit[:8]}'],thresholds:[0.0]"  # the logits need none
        )
        arguments = [
            "stages=[predict_comparisons]",
            "~sweep.comparisons",
            f"+sweep.comparisons={{{name}:{{{model}}}}}",
            f"ct.shards_gpu={int(config.crop_workers)}",
        ]
        if kind in SAME_SLIDE:
            # its config names the stored models by the comparisons that are replaced here
            arguments += ["~natural.models", "+natural.models={}"]
        arguments += SAME_SLIDE_CROPS.get(kind, [])
    else:
        arguments = [
            "stages=[validation]",
            "~coupling.thresholds_only",
            f"+coupling.thresholds_only={{{name}:['{ref}']}}",
            # a model listed there as predicted elsewhere would be skipped
            "~coupling.validation_runs",
            f"coupling.loader_workers={int(config.slide_workers)}",
        ]
    read = kind.replace("_", " ")
    title = f"{read} of {name}, seed {run.seed}, {weights}"
    return [
        *arguments,
        f"mlflow_parent_run_id={run.run_id}",
        f"+logger.tags.role={ROLES[kind]}",
        f'+logger.tags.weights="{weights}"',
        f'metadata.run_name="context paper: {title}"',
        f'metadata.description="{title}: predictions only, no analysis"',
    ]


def prediction_arguments(run: TrainingRun, config: DictConfig) -> list[str]:
    """The arguments of `nuclei_graph` for the test predictions of a run with final weights."""
    assert run.checkpoint is not None, (
        f"{run.run_id} stored no weights of this kind yet"
    )
    checkpoint = (
        f"mlflow-artifacts:/{run.experiment_id}/{run.run_id}/artifacts/"
        f"{run.checkpoint}/checkpoint.ckpt"
    )
    arguments = [
        "~experiment/modeling/training",
        f"+experiment/modeling/prediction={config.arms[run.arm].prediction_config}",
        *(f"{k}={v}" for k, v in run.arguments.items()),
        # the checkpoint folder holds equals signs: Hydra needs the value in quotes
        f'checkpoint="{checkpoint}"',
        f"mlflow_parent_run_id={run.run_id}",
    ]
    if config.epoch is not None:  # tells them from those of the kept checkpoint
        arguments.append(f'+logger.tags.weights="{weights_name(config)}"')
    return arguments + ([] if config.masks else ["~trainer.callbacks.nuclei_masks"])


def kind_arguments(run: TrainingRun, config: DictConfig, kind: str) -> list[str]:
    if kind == "test":
        return prediction_arguments(run, config)
    return analysis_arguments(run, config, kind)


def command(arguments: Iterable[str], module: str = MODULES["test"]) -> str:
    """The shell command of a cluster job."""
    return shlex.join(["uv", "run", "-m", module, *arguments])


@cache
def composed_prediction(prediction_config: str, *arguments: str) -> dict:
    """Model keys and role tag of the prediction config with its arguments (own process)."""
    composed = composed_config(
        "~experiment/modeling/training",
        f"+experiment/modeling/prediction={prediction_config}",
        *arguments,
    )
    return {
        "role": composed["logger"]["tags"].get("role"),
        "model": model_keys({k: composed[k] for k in ("model", "data")}),
    }


def state(client: MlflowClient, run: Run, kind: str) -> str:
    """The state of a run of predictions: FAILED if it is finished without having stored any.

    The logger marks a run that stopped with an error as finished too.
    """
    if run.info.status != "FINISHED":
        return run.info.status
    stored = {a.path for a in client.list_artifacts(run.info.run_id)}
    return "FINISHED" if STORED[kind] in stored else "FAILED"


def read_run(
    client: MlflowClient, config: DictConfig, arm: str, run_id: str, tmp: Path
) -> TrainingRun:
    run = client.get_run(run_id)
    stored = run_config(client, run_id, tmp)
    assert stored["mode"] == "fit", f"{run_id} is not a training run"
    values = flat(stored)
    for key, value in config.arms[arm].trained.items():
        assert values.get(key) == value, (
            f"{run_id} was trained with {key} = {values.get(key)}, "
            f"listed under {arm} ({value})"
        )
    weights = weights_name(config)
    predictions = {}
    for kind in kinds_of(config, arm):
        role = ROLES.get(kind, config.arms[arm].role)
        children = client.search_runs(
            [run.info.experiment_id],
            f"tags.mlflow.parentRunId = '{run_id}' and tags.role = '{role}'",
        )
        predictions[kind] = {
            c.info.run_id: state(client, c, kind)
            for c in children
            if c.data.tags.get("weights", KEPT) == weights
        }
    checkpoint = None
    if weights != KEPT:
        folders = client.list_artifacts(run_id, "epoch_weights")
        if weights in {Path(f.path).name for f in folders}:  # not before the epoch
            checkpoint = f"epoch_weights/{weights}"
    elif run.info.status == "FINISHED":
        folders = client.list_artifacts(run_id, "checkpoints")
        kept = stored_checkpoint(Path(f.path).name for f in folders)
        checkpoint = f"checkpoints/{kept}"
    return TrainingRun(
        arm=arm,
        seed=int(stored["seed"]),
        run_id=run_id,
        experiment_id=run.info.experiment_id,
        status=run.info.status,
        commit=run.data.tags["mlflow.source.git.commit"],
        checkpoint=checkpoint,
        model=model_keys(stored),
        arguments={k: values[k] for k in config.arms[arm].arguments},
        predictions=predictions,
    )


def pending(runs: Iterable[TrainingRun]) -> list[tuple[TrainingRun, str]]:
    """The runs with final weights and the kinds they have no finished and no running run of."""
    return [
        (r, kind)
        for r in runs
        if r.checkpoint is not None
        for kind, made in r.predictions.items()
        if not {"FINISHED", "RUNNING"} & set(made.values())
    ]


def table(runs: Iterable[TrainingRun]) -> str:
    runs = list(runs)
    width = max(len(r.arm) for r in runs)
    lines = [
        f"{'arm':{width}}  seed  {'training run':32}  {'state':8}  weights, predictions"
    ]
    for r in runs:
        notes = [
            *(f"{k.rsplit('.', 1)[-1]} {v}" for k, v in r.arguments.items()),
            r.checkpoint or "",
        ]
        for kind, made in r.predictions.items():
            done = [f"{i} ({s.lower()})" for i, s in made.items()]
            notes.append(f"{kind}: {', '.join(done) or 'none'}")
        lines.append(
            f"{r.arm:{width}}  {r.seed:>4}  {r.run_id:32}  {r.status:8}  "
            + ", ".join(n for n in notes if n)
        )
    return "\n".join(lines)


@with_cli_args(["+postprocessing=context_paper/arm_predictions"])
@hydra.main(
    config_path="../../configs", config_name="postprocessing", version_base=None
)
def main(config: DictConfig) -> None:
    arms = [str(a) for a in config.only or config.arms]
    client = MlflowClient()
    with TemporaryDirectory() as tmp:
        runs = [
            read_run(client, config, arm, run_id, Path(tmp))
            for arm in arms
            for run_id in config.arms[arm].runs
        ]
    seeds = [(r.arm, *sorted(r.arguments.items()), r.seed) for r in runs]
    assert len(set(seeds)) == len(seeds), (
        "two runs of one arm share their arguments and their seed"
    )
    print(f"weights: {weights_name(config)}\n{table(runs)}")

    todo = pending(runs)
    for run, kind in todo:
        if kind != "test":  # predicted with the run's own config at its commit
            continue
        arm = config.arms[run.arm]
        arguments = (f"{k}={v}" for k, v in run.arguments.items())
        prediction = composed_prediction(str(arm.prediction_config), *arguments)
        assert prediction["role"] == arm.role, prediction["role"]
        differ = model_differences(run.model, prediction["model"])
        assert not differ, f"{run.run_id}: the prediction config differs in {differ}"
    print(
        f"\n{len(todo)} predictions to make, of {len({r.run_id for r, _ in todo})} of the "
        f"{len(runs)} training runs; the prediction configs repeat the models."
    )
    failed = []
    for run, kind in todo:
        arguments, module = kind_arguments(run, config, kind), MODULES[kind]
        title = f"{model_name(run)}, seed {run.seed}: {kind}"
        print(f"\n# {title}\n{command(arguments, module)}", flush=True)
        if config.run:
            made = subprocess.run(
                [sys.executable, "-m", module, *arguments],
                cwd=REPO,
                env={**os.environ, "PYTHONPATH": str(REPO)},
                check=False,  # the others do not need it
            )
            failed += [title] if made.returncode else []
    assert not failed, f"failed: {failed}"


if __name__ == "__main__":
    main()
