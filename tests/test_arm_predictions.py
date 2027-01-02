"""Predictions of the trained arms: the prediction configs and the commands of the runs."""

import importlib
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from omegaconf import OmegaConf
from omegaconf.errors import InterpolationToMissingValueError, MissingMandatoryValue

from postprocessing.context_paper.arm_predictions import (
    MODULES,
    REMOVED_DEFAULTS,
    ROLES,
    SAME_SLIDE,
    TrainingRun,
    analysis_arguments,
    command,
    composed_prediction,
    flat,
    kinds_of,
    model_differences,
    model_keys,
    model_name,
    pending,
    prediction_arguments,
    read_run,
    stored_checkpoint,
    weights_name,
)


ORDERS = (1, 2, 4, 8, 16)
PREDICTION = "nuclei_level/context_paper/outline_ladder"
TRAINING_RUN = "0123456789abcdef" * 2
COMMIT = "81280196" + "0" * 32
FOLDER = "epoch=292-step=63874"
CHECKPOINT = f"mlflow-artifacts:/37/{TRAINING_RUN}/artifacts/checkpoints/{FOLDER}/checkpoint.ckpt"


def composed(*overrides: str, name: str = "ml", resolve: bool = True) -> dict:
    from hydra import compose, initialize_config_dir

    import nuclei_graph.__main__  # noqa: F401  (resolvers)

    with initialize_config_dir(
        str(Path(__file__).parents[1] / "configs"), version_base=None, job_name=name
    ):
        c = compose(name, overrides=list(overrides))
        return OmegaConf.to_container(c, resolve=resolve)  # type: ignore[return-value]


def launcher() -> dict:
    return composed(
        "+postprocessing=context_paper/arm_predictions",
        name="postprocessing",
        resolve=False,
    )


def finished(order: int, **changes) -> TrainingRun:
    run = TrainingRun(
        arm=f"efd_order_{order}",
        seed=2,
        run_id=TRAINING_RUN,
        experiment_id="37",
        status="FINISHED",
        commit=COMMIT,
        checkpoint=f"checkpoints/{FOLDER}",
        model={},
        arguments={"data.dataset.efd_order": order},
        predictions={"test": {}},
    )
    return run._replace(**changes)


def test_prediction_repeats_the_model_of_its_training() -> None:
    config = OmegaConf.create(launcher())
    for order in ORDERS:
        train = composed(
            "experiment/modeling/training=nuclei_level/small_foci/control",
            f"data.dataset.efd_order={order}",
            "seed=0",
        )
        arguments = prediction_arguments(finished(order), config)
        prediction = composed(*arguments)
        repeated = model_keys(train)
        assert len(repeated) > 15
        assert repeated["model.net.config.node_features"] == 4 * order + 3
        assert repeated["model.net.config.norm_dim"] == 4 * order + 1
        assert (repeated["data.k"], repeated["data.context"]) == (24, "knn")
        assert repeated["model.net.config.attention_variant"] == "vrope"
        assert model_differences(repeated, model_keys(prediction)) == {}

        pred = flat(prediction)
        assert (pred["mode"], pred["data.batch_size"]) == ("predict", 1)
        assert pred["checkpoint"] == CHECKPOINT
        assert pred["mlflow_parent_run_id"] == TRAINING_RUN
        # every nucleus of the test slides
        assert pred["data.metadata.predict"] == train["data"]["metadata"]["test"]
        assert pred["data.metadata.predict"].endswith("slides_mapping_test.parquet")
        callbacks = {
            k.split(".")[2] for k in pred if k.startswith("trainer.callbacks.")
        }
        assert callbacks == {"parent_run_tag", "predictions"}
        assert (
            pred["trainer.callbacks.predictions.mlflow_artifact_path"] == "predictions"
        )
        assert pred["logger.tags.study"] == "context_paper"
        assert pred["logger.tags.intervention"] == f"efd_order_{order}"
        assert pred["logger.tags.role"] == config.arms[f"efd_order_{order}"].role
        assert pred["metadata.run_name"].endswith(f"outline ladder K = {order}")


def test_prediction_repeats_the_model_of_every_new_arm() -> None:
    config = OmegaConf.create(launcher())
    arms = [a for a in config.arms if a.startswith("radboud_")]
    assert len(arms) >= 6
    for arm in arms:
        name = f"nuclei_level/context_paper/{arm}"
        assert config.arms[arm].prediction_config == name
        dilation = 1 if arm == "radboud_self_mask" else 85
        train = composed(
            f"experiment/modeling/training={name}",
            f"data.dilation={dilation}",
            "seed=0",
        )
        run = finished(
            16,
            arm=arm,
            arguments={"data.dilation": dilation},
            checkpoint="epoch_weights/epoch=199",
        )
        config.epoch = 199
        prediction = composed(*prediction_arguments(run, config))
        repeated = model_keys(train)
        assert repeated["data.dilation"] == dilation
        assert model_differences(repeated, model_keys(prediction)) == {}
        pred = flat(prediction)
        assert pred["logger.tags.role"] == config.arms[arm].role
        assert pred["logger.tags.intervention"] == arm
        assert flat(train)["logger.tags.intervention"] == arm
        # predictions of a fixed epoch are told from those of the kept checkpoint
        assert pred["logger.tags.weights"] == "epoch=199"
        assert pred["checkpoint"].endswith("/epoch_weights/epoch=199/checkpoint.ckpt")


def test_prediction_repeats_the_control_with_12_neighbors() -> None:
    config = OmegaConf.create(launcher())
    arm, name = config.arms.nearest_12, "nuclei_level/context_paper/radboud_rpv"
    assert arm.prediction_config == name
    # a run of the control cannot be listed under the arm it is trained from, nor the reverse
    assert dict(arm.trained)["data.k"] == 12
    assert dict(config.arms.radboud_rpv.trained)["data.k"] == 24
    arguments = {"data.k": 12, "data.dilation": 1}
    assert list(arm.arguments) == list(arguments)
    train = composed(
        f"experiment/modeling/training={name}", "data.k=12", "data.dilation=1", "seed=0"
    )
    run = finished(16, arm="nearest_12", arguments=arguments)
    assert model_name(run) == "nearest_12_k_12_dilation_1"
    prediction = composed(*prediction_arguments(run, config))
    repeated = model_keys(train)
    assert (repeated["data.k"], repeated["data.dilation"]) == (12, 1)
    assert model_differences(repeated, model_keys(prediction)) == {}
    pred = flat(prediction)
    assert pred["logger.tags.role"] == arm.role
    assert pred["logger.tags.intervention"] == "radboud_rpv"


def test_prediction_needs_the_outline_order() -> None:
    arguments = prediction_arguments(finished(4), OmegaConf.create(launcher()))
    without = [a for a in arguments if not a.startswith("data.dataset.efd_order=")]
    assert len(without) == len(arguments) - 1
    missing = (MissingMandatoryValue, InterpolationToMissingValueError)
    with pytest.raises(missing, match=r"data\.dataset\.efd_order"):
        composed(*without)


def test_masks_only_on_request() -> None:
    config = OmegaConf.create(launcher())
    assert config.masks is False
    assert prediction_arguments(finished(1), config)[-1] == (
        "~trainer.callbacks.nuclei_masks"
    )
    config.masks = True
    with_masks = flat(composed(*prediction_arguments(finished(1), config)))
    assert any(k.startswith("trainer.callbacks.nuclei_masks.") for k in with_masks)


def test_command_of_a_finished_run() -> None:
    arguments = prediction_arguments(finished(1), OmegaConf.create(launcher()))
    # the checkpoint folder holds equals signs: double quotes for Hydra, single for the shell
    assert command(arguments) == (
        "uv run -m nuclei_graph '~experiment/modeling/training' "
        f"+experiment/modeling/prediction={PREDICTION} data.dataset.efd_order=1 "
        f"'checkpoint=\"{CHECKPOINT}\"' mlflow_parent_run_id={TRAINING_RUN} "
        "'~trainer.callbacks.nuclei_masks'"
    )
    with pytest.raises(AssertionError, match="stored no weights"):
        prediction_arguments(finished(1, status="RUNNING", checkpoint=None), None)


def test_stored_checkpoint() -> None:
    assert stored_checkpoint([FOLDER]) == FOLDER
    assert stored_checkpoint(["last", FOLDER]) == FOLDER
    for folders in ([], ["last"], [FOLDER, "epoch=299-step=65400"]):
        with pytest.raises(AssertionError, match="one stored checkpoint"):
            stored_checkpoint(folders)


def test_weights_from_the_command_line() -> None:
    config = OmegaConf.create(launcher())
    assert (config.epoch, weights_name(config)) == (None, "checkpoint")
    # a number: Hydra takes no second equals sign in an unquoted value
    at_epoch = composed(
        "+postprocessing=context_paper/arm_predictions",
        "epoch=199",
        name="postprocessing",
        resolve=False,
    )
    assert weights_name(OmegaConf.create(at_epoch)) == "epoch=199"


def test_model_differences() -> None:
    predicted = {"data.k": 24, "model.net.config.dim": 256}
    assert model_differences(dict(predicted), predicted) == {}
    # options removed from the code pass at their defaults only
    assert model_differences(predicted | REMOVED_DEFAULTS, predicted) == {}
    trained = predicted | {"model.net.config.self_head": True}
    assert model_differences(trained, predicted) == {
        "model.net.config.self_head": (True, "<absent>")
    }
    assert model_differences(predicted | {"data.k": 44}, predicted) == {
        "data.k": (44, 24)
    }
    assert model_differences({"data.k": 24}, predicted) == {
        "model.net.config.dim": ("<absent>", 256)
    }
    # a run from before the dilated lists has the neighbor lists of dilation 1
    assert model_differences(predicted, predicted | {"data.dilation": 1}) == {}
    assert model_differences(predicted, predicted | {"data.dilation": 85}) == {
        "data.dilation": ("<absent>", 85)
    }
    # the patch size matters only where patches are read
    patch = "data.dataset.patch_size"
    for mode, differ in (("efd", {}), ("blank", {}), ("bbox", {patch: (48, 40)})):
        shared = {"data.dataset.embedding_mode": mode}
        assert model_differences(shared | {patch: 48}, shared | {patch: 40}) == differ


def test_pending_runs() -> None:
    runs = [
        finished(1),
        finished(1, seed=0, predictions={"test": {"a": "FAILED"}}),
        finished(2, predictions={"test": {"a": "FAILED", "b": "FINISHED"}}),
        finished(4, predictions={"test": {"a": "RUNNING"}}),
        finished(8, status="RUNNING", checkpoint=None),
        finished(8, status="RUNNING", checkpoint="epoch_weights/epoch=199"),
        finished(16, status="FAILED", checkpoint=None),
        finished(16, predictions={"pieces": {"a": "FINISHED"}, "test": {}}),
    ]
    assert pending(runs) == [(runs[i], "test") for i in (0, 1, 5, 7)]


def test_kinds_of_an_arm() -> None:
    config = OmegaConf.create(launcher())
    assert set(ROLES) | {"test"} == set(MODULES)
    assert kinds_of(config, "radboud_rpv") == ["pieces", "validation", "test"]
    # the pieces of the ladder were predicted before this module did it
    assert kinds_of(config, "efd_order_4") == ["test"]
    config.kinds = ["validation"]
    assert kinds_of(config, "radboud_rpv") == ["validation"]
    assert kinds_of(config, "efd_order_4") == []
    config.kinds = ["crops"]
    with pytest.raises(AssertionError, match="crops"):
        kinds_of(config, "radboud_rpv")


@pytest.mark.parametrize("kind", sorted(ROLES))
def test_the_module_of_a_kind_names_the_training_run_as_its_parent(kind: str) -> None:
    # `read_run` finds the predictions of a training run among its child runs only
    source = Path(importlib.import_module(MODULES[kind]).__file__).read_text()
    main = source[source.index("\ndef main(") :]
    assert "config.mlflow_parent_run_id" in main, MODULES[kind]


@pytest.mark.parametrize("epoch", [None, 199])
def test_analyses_predict_one_model(epoch: int | None) -> None:
    config = OmegaConf.create(launcher() | {"epoch": epoch, "crop_workers": 5})
    run = finished(16, arm="radboud_rpv", arguments={"data.dilation": 85})
    ref = TRAINING_RUN if epoch is None else f"{TRAINING_RUN}@epoch=199"
    weights = "checkpoint" if epoch is None else "epoch=199"

    def composed_for(kind: str, resolve: bool = False) -> dict:
        module = MODULES[kind].rpartition(".")[-1]
        return composed(
            f"+postprocessing=context_paper/{module}",
            *analysis_arguments(run, config, kind),
            *(["project_path=/project"] if resolve else []),
            name="postprocessing",
            resolve=resolve,
        )

    all_made = {kind: composed_for(kind) for kind in ROLES}
    for (
        kind
    ) in ROLES:  # the run stores its config resolved: nothing may point at what is gone
        assert composed_for(kind, resolve=True)["stages"] == all_made[kind]["stages"]
    crops = {
        "same_slide": ("kept", "exchange"),
        "same_slide_alone": ("removed", "exchange"),
        "same_slide_controls": ("removed", "controls"),
    }
    assert set(crops) == set(SAME_SLIDE)
    for kind, (other, built) in crops.items():  # the same pieces in other crops
        assert all_made[kind]["natural"]["models"] == {}
        assert all_made[kind]["same_slide"]["other_carcinoma"] == other
        assert all_made[kind]["same_slide"]["crops"] == built
    for kind in ("pieces", *SAME_SLIDE):
        pieces = all_made[kind]
        assert pieces["stages"] == ["predict_comparisons"]
        model = pieces["sweep"]["comparisons"].pop("radboud_rpv_dilation_85")
        assert pieces["sweep"]["comparisons"] == {}
        assert (model["from_training_runs"], model["eval_runs"]) == (True, [ref])
        # a commit of digits alone stays a string
        assert (model["commits"], model["thresholds"]) == (["81280196"], [0.0])
        assert pieces["ct"]["shards_gpu"] == 5

    slides = all_made["validation"]
    assert slides["stages"] == ["validation"]
    assert slides["coupling"]["thresholds_only"] == {"radboud_rpv_dilation_85": [ref]}
    assert slides["coupling"]["loader_workers"] == config.slide_workers

    for kind, made in all_made.items():
        # a child run that `read_run` finds by its role and its weights
        assert made["mlflow_parent_run_id"] == TRAINING_RUN
        assert made["logger"]["tags"]["role"] == ROLES[kind]
        assert made["logger"]["tags"]["weights"] == weights
        assert "dilation_85, seed 2" in made["metadata"]["run_name"]
    with pytest.raises(AssertionError, match="stored no weights"):
        analysis_arguments(run._replace(checkpoint=None), config, "pieces")


def test_composed_prediction_in_its_own_process() -> None:
    prediction = composed_prediction(PREDICTION, "data.dataset.efd_order=4")
    assert prediction["role"] == launcher()["arms"]["efd_order_4"]["role"]
    assert prediction["model"]["model.net.config.node_features"] == 19
    assert prediction["model"]["data.dataset.efd_order"] == 4


def test_arms_of_the_config() -> None:
    config = launcher()
    assert config["run"] is False  # a call without arguments predicts nothing
    arms = config["arms"]
    ladder = {a: v for a, v in arms.items() if a.startswith("efd_order_")}
    assert set(ladder) <= {f"efd_order_{k}" for k in ORDERS}
    for arm, settings in ladder.items():
        assert settings["prediction_config"] == PREDICTION
        order = int(arm.removeprefix("efd_order_"))
        assert settings["trained"] == {"data.dataset.efd_order": order}
    runs = [run for settings in arms.values() for run in settings["runs"]]
    assert all(re.fullmatch(r"[0-9a-f]{32}", run) for run in runs)
    # the control of the losses is the ladder at its full order, predicted there on the test
    # slides alone; no other run is listed twice
    twice = sorted(run for run in set(runs) if runs.count(run) > 1)
    assert twice == list(arms["loss_control"]["runs"])
    assert twice[0] in ladder["efd_order_16"]["runs"]
    for (
        arm,
        settings,
    ) in arms.items():  # three seeds, of each dilation where there are two
        most = 6 if "data.dilation" in settings["arguments"] else 3
        most += 3 if arm == "radboud_rpv" else 0  # and seed 0 of dilation 9, 20 and 40
        least = (
            0 if arm == "radboud_rpv_surroundings" else 1
        )  # listed when it has started
        assert least <= len(settings["runs"]) <= most


class Client:
    """The four calls `read_run` makes, answered for one training run."""

    def __init__(self, status: str, order: int, folders: list[str], children: dict):
        self.status, self.order, self.folders = status, order, folders
        self.children = children
        self.empty: set[str] = set()  # children that stored nothing
        self.filters: list[str] = []

    def get_run(self, run_id: str) -> SimpleNamespace:
        info = SimpleNamespace(run_id=run_id, experiment_id="37", status=self.status)
        tags = {"mlflow.source.git.commit": COMMIT}
        return SimpleNamespace(info=info, data=SimpleNamespace(tags=tags))

    def download_artifacts(self, run_id: str, path: str, dst_path: str) -> str:
        assert path == "configs/config-resolved.yaml"
        stored = {
            "mode": "fit",
            "seed": 2,
            "data": {
                "k": 24,
                "num_workers": 10,
                "dataset": {"efd_order": self.order, "embedding_mode": "efd"},
            },
            "model": {"lr": 1e-4, "net": {"config": {"dim": 256}}},
        }
        target = Path(dst_path) / "config-resolved.yaml"
        target.write_text(yaml.safe_dump(stored))
        return str(target)

    def search_runs(self, experiments: list[str], filter_string: str) -> list:
        assert experiments == ["37"]
        self.filters.append(filter_string)
        return [
            SimpleNamespace(
                info=SimpleNamespace(run_id=run_id, status=status),
                data=SimpleNamespace(tags=tags),
            )
            for run_id, (status, tags) in self.children.items()
        ]

    def list_artifacts(self, run_id: str, path: str | None = None) -> list:
        if path is None:  # the files of a run of predictions
            files = ["configs", "console.log"]
            files += [] if run_id in self.empty else ["predictions"]
            return [SimpleNamespace(path=f) for f in files]
        assert path in ("checkpoints", "epoch_weights")
        return [
            SimpleNamespace(path=f"{path}/{f}")
            for f in self.folders
            if (path == "epoch_weights") == bool(re.fullmatch(r"epoch=\d+", f))
        ]


def test_read_run(tmp_path: Path) -> None:
    config = OmegaConf.create(launcher())
    at_epoch = ("FINISHED", {"weights": "epoch=199"})
    client = Client(
        "FINISHED", 1, [FOLDER], {"c" * 32: ("FINISHED", {}), "d" * 32: at_epoch}
    )
    run = read_run(client, config, "efd_order_1", TRAINING_RUN, tmp_path)  # type: ignore[arg-type]
    assert run == TrainingRun(
        arm="efd_order_1",
        seed=2,
        run_id=TRAINING_RUN,
        experiment_id="37",
        status="FINISHED",
        commit=COMMIT,
        checkpoint=f"checkpoints/{FOLDER}",
        model={
            "data.k": 24,
            "data.dataset.efd_order": 1,
            "data.dataset.embedding_mode": "efd",
            "model.net.config.dim": 256,
        },
        arguments={"data.dataset.efd_order": 1},
        # not those of the weights of epoch 200
        predictions={"test": {"c" * 32: "FINISHED"}},
    )
    # its test predictions: the child runs with the role of the prediction config
    children = (
        f"tags.mlflow.parentRunId = '{TRAINING_RUN}' "
        "and tags.role = 'ladder_test_predictions'"
    )
    assert client.filters == [children]
    assert pending([run]) == []

    # a run that stopped with an error is marked finished, but stored no predictions
    client.empty = {"c" * 32}
    run = read_run(client, config, "efd_order_1", TRAINING_RUN, tmp_path)  # type: ignore[arg-type]
    assert run.predictions == {"test": {"c" * 32: "FAILED"}}
    assert pending([run]) == [(run, "test")]

    # a run that still trains holds a best checkpoint that can change, and last
    folders = ["epoch=195-step=42728", "last"]
    training = Client("RUNNING", 4, folders, {})
    run = read_run(training, config, "efd_order_4", TRAINING_RUN, tmp_path)  # type: ignore[arg-type]
    assert (run.status, run.checkpoint, pending([run])) == ("RUNNING", None, [])

    # a run listed under another order than it was trained with
    with pytest.raises(
        AssertionError, match=r"efd_order = 4, listed under efd_order_8"
    ):
        read_run(training, config, "efd_order_8", TRAINING_RUN, tmp_path)  # type: ignore[arg-type]

    # the weights of a fixed epoch: none before it, final afterwards while the run trains
    config.epoch = 199
    run = read_run(training, config, "efd_order_4", TRAINING_RUN, tmp_path)  # type: ignore[arg-type]
    assert (run.checkpoint, pending([run])) == (None, [])
    later = Client("RUNNING", 4, [*folders, "epoch=199"], {"d" * 32: ("FINISHED", {})})
    run = read_run(later, config, "efd_order_4", TRAINING_RUN, tmp_path)  # type: ignore[arg-type]
    assert run.checkpoint == "epoch_weights/epoch=199"
    assert (run.predictions, pending([run])) == ({"test": {}}, [(run, "test")])
