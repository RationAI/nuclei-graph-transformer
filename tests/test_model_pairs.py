"""Models of the arms in stated pairs, on small cases with known values."""

from types import SimpleNamespace

import numpy as np
import pytest
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig

import postprocessing.context_paper.model_pairs as mp
import postprocessing.context_paper.piece_size_sweep as ps
import postprocessing.context_paper.reach_by_token as rbt
import postprocessing.context_paper.stored_scores as ss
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


@pytest.mark.parametrize(
    ("sizes", "steps", "grows", "floor_20", "floor_9"),
    [
        # the size grows with the reach all the way
        ([78, 114, 157, 216, 324], "holds", "holds", "fails", "fails"),
        # a floor up to dilation 20
        ([78, 80, 85, 130, 324], "holds", "fails", "holds", "holds"),
        # a size that falls at one step
        ([78, 120, 90, 216, 324], "fails", "fails", "holds", "fails"),
    ],
)
def test_rules_of_the_reaches_in_between(
    sizes: list[int], steps: str, grows: str, floor_20: str, floor_9: str
) -> None:
    config = config_of("kinds=[pieces,validation]", name="model_pairs_between")
    labels = [f"dilation {d}" for d in (1, 9, 20, 40, 85)]
    assert list(mp.models_named(config)) == labels
    named = mp.models_named(config)
    assert named["dilation 20"] == ("radboud_rpv", {"data.dilation": 20})
    of_model = {
        label: readings_of(config, size)
        for label, size in zip(labels, sizes, strict=True)
    }
    table = mp.pair_table(config, of_model)
    rules = rbt.rule_table(config, table).set_index("of")
    by_size = dict(zip(labels, sizes, strict=True))

    def ratio(model: str, reference: str) -> float:
        return by_size[f"dilation {model}"] / by_size[f"dilation {reference}"]

    # (4): the four steps, each read alone, and dilation 40 against dilation 1
    step = rules.loc["dilation 20 against dilation 9"]
    assert step["value"] == pytest.approx(ratio("20", "9"))
    assert step["read"] == steps
    assert rules.loc["dilation 85 against dilation 40", "read"] == "holds"
    assert rules.loc["dilation 40 against dilation 1", "read"] == "holds"
    # (5) and (6) at dilation 20: the guess and the floor, of which at most one holds
    at_20 = rules.loc["dilation 20 against dilation 1"]
    assert at_20["value"].tolist() == pytest.approx([ratio("20", "1")] * 2)
    assert at_20["inside"].tolist() == [[1.25, float("inf")], [0.8, 1.25]]
    assert at_20["read"].tolist() == [grows, floor_20]
    assert "holds" not in {grows, floor_20} or grows != floor_20
    # (4) and (6) at dilation 9
    at_9 = rules.loc["dilation 9 against dilation 1"]
    assert at_9["inside"].tolist() == [[1.0, float("inf")], [0.8, 1.25]]
    assert at_9["read"].tolist() == ["holds", floor_9]
    assert len(rules) == len(config.reach_by_token.rules) == 8


AT_85 = "texture against outlines with dilation 85"
RISE = "the rise of texture against the rise of outlines"


def sizes_of_families(texture_85: dict[str, float]) -> dict[str, float]:
    """Outlines 80 and 320, texture 80 and the named size with dilation 85, per family."""
    sizes = {}
    for family, size in texture_85.items():
        sizes |= {
            f"{family}, outlines, dilation 1": 80,
            f"{family}, outlines, dilation 85": 320,
            f"{family}, texture, dilation 1": 80,
            f"{family}, texture, dilation 85": size,
        }
    return sizes


@pytest.mark.parametrize(
    ("sage", "read"),
    [
        (
            320,
            ["holds", "holds"],
        ),  # the plain mean gives texture nothing: twice the ratio
        (120, ["fails", "fails"]),  # texture lowers the size more with GraphSAGE
    ],
)
def test_the_ratio_of_one_family_over_that_of_another(sage: int, read: list) -> None:
    config = config_of("kinds=[pieces,validation]", name="model_pairs_aggregations")
    sizes = sizes_of_families({"attention": 160, "GraphSAGE": sage})
    assert list(mp.models_named(config)) == list(sizes)
    of_model = {model: readings_of(config, size) for model, size in sizes.items()}
    table = mp.pairs_of(config, {rbt.STATED: of_model})
    rules = rbt.rule_table(config, table, table.assign(seed=0))
    over = "GraphSAGE over attention"
    assert rules["of"].tolist() == [f"{AT_85}, {over}", f"{RISE}, {over}"]
    quotient = (sage / 320) / (160 / 320)
    assert rules["value"].tolist() == pytest.approx([quotient, quotient])
    assert rules["read"].tolist() == read
    assert rules["over_seeds"].tolist() == read
    size = table[table["quantity"].eq(rbt.SIZE) & table["replaced"].eq("all")]
    own = size[size["contrast"].eq(mp.COMBINATION) & size["scale"].eq("ratio")]
    own = own.set_index("of")["value"]
    assert own[f"{RISE}, attention"] == pytest.approx(0.5)
    assert own[f"{RISE}, GraphSAGE"] == pytest.approx(sage / 320)
    # as a difference: what texture lowers the size by, of one family minus the other
    apart = size[size["contrast"].eq(mp.COMBINATION) & size["scale"].eq("difference")]
    apart = apart.set_index("of")["value"]
    assert apart[f"{AT_85}, {over}"] == pytest.approx((sage - 320) - (160 - 320))


def test_the_third_family_is_read_beside_both_others() -> None:
    name = "model_pairs_aggregations_three"
    config = config_of("kinds=[pieces,validation]", name=name)
    texture = {"attention": 180, "GraphSAGE": 330, "message passing": 210}
    sizes = sizes_of_families(texture)
    assert list(mp.models_named(config)) == list(sizes)
    assert len(mp.combined_named(config)) == 3 + 2 * 3
    of_model = {model: readings_of(config, size) for model, size in sizes.items()}
    rules = rbt.rule_table(config, mp.pair_table(config, of_model))
    at_85 = rules[rules["of"].str.startswith(AT_85)].set_index("of")["value"]
    for over, value in at_85.items():
        first, second = str(over).removeprefix(f"{AT_85}, ").split(" over ")
        assert value == pytest.approx(texture[first] / texture[second])
    assert len(at_85) == 3 and len(rules) == 6


@pytest.mark.parametrize(
    ("combined", "message"),
    [
        ("{label: a, plus: [outlines, texture], minus: [own texture]}", "as many"),
        ("{label: a, plus: [outlines], minus: [silhouette]}", "not read"),
    ],
)
def test_a_combination_names_models_that_are_read(combined: str, message: str) -> None:
    config = config_of(f"+model_pairs.combined=[{combined}]")
    with pytest.raises(AssertionError, match=message):
        mp.combined_named(config)


def test_without_combinations_the_pairs_are_read_alone() -> None:
    config = config_of("kinds=[pieces,validation]")
    assert mp.combined_named(config) == {}
    sizes = {"outlines": 320, "own texture": 100, "texture": 210}
    of_model = {model: readings_of(config, size) for model, size in sizes.items()}
    assert set(mp.pair_table(config, of_model)["contrast"]) == {"", mp.PAIR}


def test_the_losses_are_each_read_against_the_control() -> None:
    config = config_of(name="model_pairs_losses")
    named = mp.models_named(config)
    assert {arguments["data.dataset.efd_order"] for _, arguments in named.values()} == {
        16
    }
    assert all(len(config.arms[arm].runs) == 1 for arm, _ in named.values())
    pairs = mp.pairs_named(config)
    assert [model for model, _ in pairs] == list(named)[1:]
    assert {reference for _, reference in pairs} == {"mean loss"}
    # every rule names a stated pair, and every pair has the three rules
    stated = [rule.of for rule in config.reach_by_token.rules]
    assert sorted(stated) == sorted(3 * [mp.pair_name(*pair) for pair in pairs])


def test_the_recovery_sizes_of_the_losses() -> None:
    config = config_of("kinds=[pieces,validation]", name="model_pairs_losses")
    sizes = dict(zip(mp.models_named(config), (160, 80, 100, 200, 130), strict=True))
    of_model = {model: readings_of(config, size) for model, size in sizes.items()}
    rules = rbt.rule_table(config, mp.pair_table(config, of_model))
    assert rules["value"].tolist() == pytest.approx(
        [80 / 160, 100 / 160, 1.25, 130 / 160]
    )
    assert rules["read"].tolist()[2] == "fails"


SURROUNDINGS = "model_pairs_surroundings"


def test_the_balanced_loss_is_read_by_its_stated_rules() -> None:
    config = config_of(name=SURROUNDINGS)
    average = "average of both reaches"
    both = ["mean loss, dilation 1", "mean loss, dilation 85"]
    assert mp.averaged_named(config) == {average: both}
    of = {mp.pair_name(*pair) for pair in mp.pairs_named(config)}
    of |= set(mp.combined_named(config))
    rules = config.reach_by_token.rules
    assert {rule.of for rule in rules} <= of
    assert [str(rule.rule)[:2] for rule in rules] == [
        "c1",
        "c2",
        "c3",
        "c4",
        "m1",
        "m1",
        "m2",
        "m3",
        "m3",
    ]

    config = config_of("kinds=[pieces,validation]", name=SURROUNDINGS)
    sizes = dict(zip(mp.models_named(config), (80, 320, 75, 200), strict=True))
    of_model = {m: readings_of(config, n) for m, n in {**sizes, average: 120}.items()}
    table = rbt.rule_table(config, mp.pair_table(config, of_model))
    assert table["value"].tolist() == pytest.approx(
        [200 / 320, (200 / 75) / (320 / 80), 200 / 75]
    )
    assert table["read"].tolist() == ["holds"] * 3


def test_half_of_the_gain_stays() -> None:
    config = config_of(name=SURROUNDINGS)
    label = (
        "twice the gain with balanced surroundings against the gain with the mean loss"
    )
    plus, minus = mp.combined_named(config)[label]
    for auroc, stays in ((0.956, True), (0.954, False)):  # the gain is 0.95 to 0.96
        a = {"mean loss, dilation 1": 0.95, "mean loss, dilation 85": 0.96}
        a["balanced surroundings, dilation 85"] = auroc
        assert (sum(a[m] for m in plus) - sum(a[m] for m in minus) > 0) is stays


@pytest.mark.parametrize(
    ("averaged", "message"),
    [
        ("{label: a, of: [texture, silhouette]}", "not read"),
        ("{label: a, of: [texture, texture]}", "two different models"),
        ("{label: texture, of: [texture, outlines]}", "label of a model"),
    ],
)
def test_an_average_names_models_that_are_read(averaged: str, message: str) -> None:
    with pytest.raises(AssertionError, match=message):
        mp.averaged_named(config_of(f"+model_pairs.averaged=[{averaged}]"))


def test_an_average_is_the_mean_of_calibrated_logits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rng = np.random.default_rng(0)
    y = np.repeat([1, 0], 400)
    z = rng.normal(y * 1.0, 1.0)
    on = SimpleNamespace(val={"data": {"y": y}, "g": {"benign_epi": y == 0}})
    # the second model stores the logits of the first on another scale
    stored = {
        "a": ss.Scores(z, z[:5], z[5:9]),
        "b": ss.Scores(*(3 * x + 1 for x in (z, z[:5], z[5:9]))),
    }
    monkeypatch.setattr(mp.StoredScores, "of", lambda self, run: stored[run])
    monkeypatch.setattr(mp.StoredScores, "logits", lambda self, scores: scores)
    kept = {}
    monkeypatch.setattr(
        mp.ModelsRead,
        "add",
        lambda self, label, seed, z_val, logits: kept.update({(label, seed): logits}),
    )
    averaged = "+model_pairs.averaged=[{label: both, of: [texture, outlines]}]"
    models = {"texture": {0: "a"}, "outlines": {0: "b"}}
    mp.averages(config_of(averaged), on, models, [0])  # type: ignore[arg-type]
    alone, _, _ = ss.calibrated(on.val, stored["a"])
    assert list(kept) == [("both", 0)]
    for mean, x in zip(kept["both", 0], alone, strict=True):
        assert mean == pytest.approx(x, abs=1e-3)
