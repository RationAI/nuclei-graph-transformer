"""Models of the arms in stated pairs, on small cases with known values."""

import numpy as np
import pytest
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig

import postprocessing.context_paper.model_pairs as mp
import postprocessing.context_paper.piece_size_sweep as ps
import postprocessing.context_paper.reach_by_token as rbt
from postprocessing.common import REPO
from postprocessing.context_paper.arm_predictions import TrainingRun


NEAREST = "model_pairs_nearest_12"


def config_of(*overrides: str, name: str = "model_pairs") -> DictConfig:
    name = f"+postprocessing=context_paper/{name}"
    with initialize_config_dir(str(REPO / "configs"), version_base=None):
        return compose("postprocessing", overrides=[name, *overrides])


def run_of(arm: str, seed: int, arguments: dict, **predictions: str) -> TrainingRun:
    made = dict.fromkeys(("pieces", "validation", "test"), "FINISHED") | predictions
    named = "_".join(str(v) for v in arguments.values())
    return TrainingRun(
        arm=arm,
        seed=seed,
        run_id=f"{arm}_{named}_{seed}",
        experiment_id="37",
        status="FINISHED",
        commit="0" * 40,
        checkpoint="checkpoints/epoch=1-step=2",
        model={},
        arguments=arguments,
        predictions={k: {f"{k}{seed}": s} for k, s in made.items()},
    )


def readings_of(config: DictConfig, size: float) -> rbt.Readings:
    """Recall curves that reach one half at `size` with everything replaced (three resamples)."""
    ms = np.array(ps.sizes(config), float)

    def curve(recall: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return recall, np.tile(recall, (3, 1))

    curves = {("model", "piece", "none", 0.0): curve(np.ones(len(ms)))}
    for R, at in zip(ps.radii(config), (1, 50, size), strict=True):
        recall = np.clip(0.5 + 0.1 * np.log2(ms / at), 0, 1)
        curves["model", "piece", "T2", R] = curve(recall)
        curves["model", "piece", "S2", R] = curve(np.ones(len(ms)))
    return rbt.readings(config, curves)


def test_a_model_is_named_by_its_arm_and_its_arguments() -> None:
    config = config_of(name=NEAREST)
    assert mp.models_named(config) == {
        "24 nearest": ("radboud_rpv", {"data.dilation": 1}),
        "12 nearest": ("nearest_12", {"data.k": 12, "data.dilation": 1}),
        "12 nearest and 12 far": ("radboud_rpv", {"data.dilation": 85}),
    }
    control = {"data.k": 12, "data.dilation": 1}
    runs = [
        run_of("radboud_rpv", 0, {"data.dilation": 85}),
        run_of("radboud_rpv", 0, {"data.dilation": 1}),
        run_of("radboud_rpv", 1, {"data.dilation": 1}),
        run_of("radboud_rpv", 2, {"data.dilation": 1}, test="RUNNING"),
        run_of("radboud_rpv", 0, {"data.dilation": 9}),  # no model of the config
        run_of("nearest_12", 0, control),
        run_of("radboud_rpv_texture", 0, {"data.dilation": 85}),  # another arm
    ]
    models = mp.models_of(config, runs)
    assert {label: sorted(of) for label, of in models.items()} == {
        "24 nearest": [0, 1],  # the third seed has no test slides yet
        "12 nearest": [0],
        "12 nearest and 12 far": [0],
    }
    assert models["12 nearest"][0].arguments == control
    assert mp.seeds_of(config, models) == [0]
    read = mp.predictions_read(config, models, [0])
    assert len(read) == 3 * 3 and set(read["predictions"]) == set(config.kinds)
    assert read["run"].str.match(r"(pieces|validation|test)0").all()

    two = config_of("reach_by_token.seeds=[0,1]", name=NEAREST)
    with pytest.raises(AssertionError, match=r"'12 nearest': \[1\]"):
        mp.seeds_of(two, models)
    with pytest.raises(AssertionError, match="two runs of seed 0"):
        mp.models_of(config, [*runs, run_of("nearest_12", 0, control)])


def test_the_models_and_pairs_of_the_config() -> None:
    config = config_of()
    assert list(mp.models_named(config)) == ["outlines", "own texture", "texture"]
    assert mp.pairs_named(config)[:2] == [
        ("own texture", "outlines"),
        ("own texture", "texture"),
    ]
    twice = "{label:a,arm:x,arguments:{}}"
    with pytest.raises(AssertionError, match="named twice"):
        mp.models_named(config_of(f"model_pairs.models=[{twice},{twice}]"))
    with pytest.raises(AssertionError, match="two models"):
        mp.models_named(config_of(f"model_pairs.models=[{twice}]"))
    other = "model_pairs.pairs=[{model:own texture,reference:silhouette}]"
    with pytest.raises(AssertionError, match="not read: \\['silhouette'\\]"):
        mp.pairs_named(config_of(other))
    same = "{model:texture,reference:outlines}"
    with pytest.raises(AssertionError, match="pair is named twice"):
        mp.pairs_named(config_of(f"model_pairs.pairs=[{same},{same}]"))


@pytest.mark.parametrize(
    ("own", "read"),
    [
        # better evidence of the nucleus itself lowers the size
        (150, ["holds", "holds"]),
        # it does not: the coupling does not explain the size
        (330, ["fails", "fails"]),
        # it does, and the patches of the neighbors lower it more
        (250, ["holds", "fails"]),
    ],
)
def test_rules_of_the_own_texture(own: int, read: list[str]) -> None:
    config = config_of("kinds=[pieces,validation]")
    sizes = {"outlines": 320, "own texture": own, "texture": 210}
    of_model = {model: readings_of(config, size) for model, size in sizes.items()}
    table = mp.pair_table(config, of_model)
    sized = table[(table["quantity"] == rbt.SIZE) & (table["replaced"] == "all")]
    t = sized.set_index(["contrast", "of", "scale"])
    assert t.loc[("", "own texture", ""), "value"] == pytest.approx(own)
    pair = "own texture against outlines"
    assert t.loc[(mp.PAIR, pair, "difference"), "value"] == pytest.approx(own - 320)
    assert t.loc[(mp.PAIR, pair, "ratio"), "lo"] == pytest.approx(own / 320)
    known = t.loc[(mp.PAIR, "texture against outlines", "ratio"), "value"]
    assert known == pytest.approx(210 / 320)
    # the recall has differences only
    at = table[table["quantity"] == "recall at 160"]
    assert len(at) and set(at["scale"]) == {"", "difference"}

    rules = rbt.rule_table(config, table)
    assert rules["of"].tolist() == [pair, "own texture against texture"]
    assert rules["value"].tolist() == pytest.approx([own / 320, own / 210])
    assert rules["read"].tolist() == read


@pytest.mark.parametrize(
    ("control", "read"),
    [
        (70, ["holds", "holds"]),  # the far neighbors raise the size
        (200, ["fails", "fails"]),  # the lost near neighbors do
        (110, ["fails", "holds"]),  # both
    ],
)
def test_rules_of_the_12_nearest(control: int, read: list[str]) -> None:
    config = config_of("kinds=[pieces,validation]", name=NEAREST)
    sizes = {"24 nearest": 80, "12 nearest": control, "12 nearest and 12 far": 320}
    of_model = {model: readings_of(config, size) for model, size in sizes.items()}
    by_threshold = {rbt.STATED: of_model, rbt.NEGATIVE: of_model}
    pairs = mp.pairs_of(config, by_threshold)
    assert set(pairs["same_rate_on"]) == {rbt.STATED, rbt.NEGATIVE}
    rules = rbt.rule_table(config, pairs, pairs.assign(seed=0))
    stated = rules[rules["same_rate_on"] == rbt.STATED]
    assert stated["of"].tolist() == [
        "12 nearest against 24 nearest",
        "12 nearest and 12 far against 12 nearest",
    ]
    assert stated["value"].tolist() == pytest.approx([control / 80, 320 / control])
    assert stated["read"].tolist() == read
    assert stated["over_seeds"].tolist() == read
