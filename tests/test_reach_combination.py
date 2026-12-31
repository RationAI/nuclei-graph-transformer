"""The models of both reaches read together, on small cases with known values."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig, OmegaConf

import postprocessing.context_paper.model_pairs as mp
import postprocessing.context_paper.natural_foci as nf
import postprocessing.context_paper.reach_by_token as rbt
import postprocessing.context_paper.reach_combination as rc
import postprocessing.context_paper.separation_by_distance as sbd


GAIN = "AUROC, slides with more carcinoma, against benign epithelium of slides with no carcinoma"
INSIDE = (
    "AUROC, slides with more carcinoma, against benign epithelium of the same slide"
)
FOCI, RATE = "recall, isolated foci", f"rate on {rbt.NEGATIVE}"
NOTHING = rbt.UNTOUCHED
WEIGHT_KEPT, BOUND_KEPT = (
    "three quarters of the short reach",
    "the long reach within 1 logit of the short reach",
)


def config(*overrides: str) -> DictConfig:
    folder = str(Path(__file__).parents[1] / "configs")
    name = "+postprocessing=context_paper/reach_combination"
    with initialize_config_dir(config_dir=folder, version_base=None):
        return compose("postprocessing", [name, *overrides])


def test_a_combination_is_a_weighted_mean_a_rule_or_a_bound() -> None:
    short, long = np.array([2.0, -1.0, 0.0]), np.array([0.0, 3.0, -4.0])
    mean = rc.combined(short, long, OmegaConf.create({"short": 0.75}))
    assert np.allclose(mean, [1.5, 0.0, -1.0])
    higher = rc.combined(short, long, OmegaConf.create({"rule": "higher"}))
    lower = rc.combined(short, long, OmegaConf.create({"rule": "lower"}))
    assert higher.tolist() == [2.0, 3.0, 0.0] and lower.tolist() == [0.0, -1.0, -4.0]
    # the long reach moves the short one by no more than the bound; a wide bound is the long reach
    within = rc.combined(short, long, OmegaConf.create({"bound": 1}))
    assert within.tolist() == [1.0, 0.0, -1.0]
    assert rc.combined(short, long, OmegaConf.create({"bound": 9})).tolist() == [
        0.0,
        3.0,
        -4.0,
    ]
    with pytest.raises(AssertionError):
        rc.combined(short, long, OmegaConf.create({"short": 0.5, "bound": 1}))
    a = rc.Scores(short, short[:2], long)
    b = rc.Scores(long, long[:2], short)
    both = rc.join(a, b, OmegaConf.create({"short": 0.5}))
    assert np.allclose(both.validation, both.untouched)
    assert np.allclose(both.pieces, [1.0, 1.0])


def test_the_logits_of_a_model_are_fitted_to_its_validation_labels() -> None:
    rng = np.random.default_rng(0)
    n = 60_000
    carcinoma = rng.random(n) < 0.2
    benign = ~carcinoma & (
        rng.random(n) < 0.5
    )  # the other nuclei take no part in the fit
    # two normal scores one apart on each side of 0: the log odds of equal classes are twice the score
    odds = 2 * rng.normal(np.where(carcinoma, 1.0, -1.0), 1.0)
    stored = (odds - 1.0) / 3.0
    stored[~carcinoma & ~benign] = 40.0
    val = {"data": {"y": carcinoma.astype(int)}, "g": {"benign_epi": benign}}
    scores = rc.Scores(stored, stored[:5] - 2.0, stored[5:9])
    fitted, slope, offset = rc.calibrated(val, scores)
    assert slope == pytest.approx(3.0, abs=0.1) and offset == pytest.approx(
        1.0, abs=0.1
    )
    for part, of in zip(
        fitted, scores, strict=True
    ):  # one line for all nuclei of the model
        assert np.allclose(part, slope * of + offset)
    use = carcinoma | benign
    assert np.allclose(fitted.validation[use], odds[use], atol=0.25)
    with pytest.raises(AssertionError):  # a model that scores carcinoma lower
        rc.calibrated(val, rc.Scores(-stored, stored[:5], stored[5:9]))


def test_a_perfect_choice_finds_with_either_and_calls_with_both() -> None:
    a = np.array([True, True, False, False] * 2)
    b = np.array([True, False, True, False] * 2)
    carcinoma = np.repeat([True, False], 4)
    calls = rc.choice(a, b, carcinoma)
    assert (calls >= 0).tolist() == [True, True, True, False, True, False, False, False]
    assert set(calls.tolist()) == {-0.5, 0.5}


def test_the_families_and_their_chosen_members() -> None:
    cfg = config()
    of = rc.families(cfg)
    assert of[rc.WEIGHT] == [
        WEIGHT_KEPT,
        "the mean of both reaches",
        "one quarter of the short reach",
    ]
    assert of[rc.BOUND][0].startswith("the long reach within 0.5 logits")
    assert of[rc.BOUND][-1].startswith("the long reach within 4 logits")
    # the most of the long reach whose loss and that of every member before it is allowed
    members, loss = ["a", "b", "c"], {"a": 0.0, "b": 0.001, "c": 0.01}
    assert rc.chosen_member(members, loss, 0.002) == "b"
    assert rc.chosen_member(members, loss, 0.02) == "c"
    assert rc.chosen_member(members, loss, -1.0) == "a"
    assert rc.chosen_member(members, {"a": 0.0, "b": 0.01, "c": 0.0}, 0.002) == "a"

    control = rc.references(cfg)
    assert control["outlines, the mean of both reaches"] == rc.control_name(
        "outlines", 1
    )
    assert (
        control[f"texture, {BOUND_KEPT}"] == f"texture, {BOUND_KEPT}, {rc.SAME_REACH}"
    )
    assert len(control) == 2 * 9 and len(set(control.values())) == 2 * 9

    def inside(far: float, weights: list[float], bounds: list[float]) -> dict:
        """The controls of the members at 0.9, but for one that lies 0.1 lower."""
        named = dict(zip(of[rc.WEIGHT], weights, strict=True))
        named |= dict(zip(of[rc.BOUND], bounds, strict=True))
        named = {rc.combination_name("outlines", k): v for k, v in named.items()}
        named |= {control[k]: 0.9 for k in named}
        lower = f"outlines, {of[rc.BOUND][-1]}"
        named[control[lower]], named[lower] = 0.8, named[lower] - 0.1
        named[rc.control_name("outlines", 85)] = far
        return {k: [v - 0.01, v, v + 0.01] for k, v in named.items()}

    # a quarter of the loss of the long reach (0.04) is allowed
    table = rc.chosen_table(
        cfg,
        "outlines",
        inside(0.86, [0.895, 0.885, 0.895], [0.899, 0.892, 0.88, 0.87]),
    )
    kept = table[table["chosen"]].set_index("family")["model"].to_dict()
    assert kept == {
        rc.WEIGHT: f"outlines, {WEIGHT_KEPT}",
        rc.BOUND: f"outlines, {BOUND_KEPT}",
    }
    assert table["allowed"].to_numpy() == pytest.approx(0.01)
    assert table["loss"].iloc[1] == pytest.approx(0.015)
    # the loss of a member is that against its own control
    assert table["loss"].iloc[-1] == pytest.approx(0.03)
    assert table["validation_auroc_inside_a_slide"].iloc[-1] == pytest.approx(0.77)
    # where the long reach loses nothing no loss is allowed, and the first member is kept
    table = rc.chosen_table(
        cfg, "outlines", inside(0.91, [0.899] * 3, [0.9, 0.9, 0.899, 0.9])
    )
    kept = table[table["chosen"]].set_index("family")["model"].to_dict()
    assert kept[rc.WEIGHT] == f"outlines, {WEIGHT_KEPT}"
    assert kept[rc.BOUND] == f"outlines, {BOUND_KEPT}"
    assert (table["allowed"] == 0).all()


def test_the_separation_inside_a_validation_slide() -> None:
    cfg = config()
    # slides 0 and 1 hold more carcinoma than the pieces, slide 2 none
    slide = np.repeat([0, 0, 1, 1, 2], [1900, 40, 1900, 40, 40])
    y = np.repeat([1, 0, 1, 0, 0], [1900, 40, 1900, 40, 40]).astype(np.int8)
    val = {
        "data": {"y": y, "slide": slide.astype(np.int32), "slides": ["a", "b", "c"]},
        "g": {"benign_epi": y == 0},
    }
    sides = rc.validation_sides(cfg, val)
    assert sides.slides[nf.MORE].tolist() == [0, 1]
    # slide 0: all carcinoma above its benign epithelium; slide 1: above one half of it
    z = np.repeat([2.0, 1.0, -1.0, 0.0, 5.0], [1900, 40, 1900, 40, 40])
    z[slide == 1] = np.r_[np.full(1900, -1.0), np.full(20, -2.0), np.full(20, 0.0)]
    assert rc.inside_a_slide(sides, nf.MORE, z[y == 1], z[y == 0]) == pytest.approx(
        0.75
    )
    z[slide == 1] += 10  # a shift of all scores of a slide changes nothing
    assert rc.inside_a_slide(sides, nf.MORE, z[y == 1], z[y == 0]) == pytest.approx(
        0.75
    )


def inputs_of(slide: np.ndarray, y: np.ndarray, groups: dict) -> rbt.Inputs:
    n = sbd.Nuclei(
        [],
        slide,
        slide,
        slide >= 0,
        np.zeros((len(slide), 2)),
        y,
        {nf.EPITHELIUM: y == 0},
        None,
        [],
    )
    empty = pd.DataFrame()
    weights = np.ones((2, int(slide.max()) + 1))
    return rbt.Inputs({}, 0.1, weights, empty, empty, empty, n, groups, None)


def test_the_calls_of_another_model_by_the_local_margin() -> None:
    cfg = config(
        "natural.nuclei=[2,4]",
        "reach_by_token.min_benign=2",
        "reach_combination.margins=[1]",
    )
    assert rc.margin_bins(cfg)[1] == ["below -1", "-1 to 0", "0 to 1", "1 or more"]
    # slide 0: three carcinoma nuclei (one small focus) and two benign; slide 1: three benign
    slide = np.array([0, 0, 0, 0, 0, 1, 1, 1])
    y = np.array([1, 1, 1, 0, 0, 0, 0, 0], np.int8)
    one = nf.Groups(np.array([0]), np.array([3]), np.zeros(3, np.int64), ())
    on = inputs_of(slide, y, {nf.LITTLE: one, nf.ISOLATED: one})
    local = np.array([1.5, 0.5, -0.5, 0.2, -2.0, 0.4, 1.2, -0.3])  # called at 0
    other = np.array([0.0, 2.0, 3.0, 5.0, 5.0, 0.0, 0.0, 0.0])  # called at 1
    read = rc.by_confidence(cfg, on, local, other, 0.0, 1.0)

    def value(quantity: str, population: str) -> float:
        x = read[quantity, population]
        assert np.allclose(x, x[0]) and len(x) == 3
        return float(x[0])

    foci = f"carcinoma, {nf.ISOLATED}"
    assert value(rc.CHANGE, foci) == pytest.approx(0)  # one lost, one found
    assert value(rc.BACK, foci) == pytest.approx(-1 / 3)
    assert value(rc.ADDED, foci) == pytest.approx(1 / 3)
    # the lost nucleus was called with a margin of 1.5: a bound of 1 would have kept it
    assert value(rc.back_name(1), foci) == pytest.approx(0)
    assert value(f"{rc.CHANGE}, local margin 1 or more", foci) == pytest.approx(-1 / 3)
    assert value("share with a local margin 0 to 1", foci) == pytest.approx(1 / 3)
    assert value(rc.BACK, rbt.NEGATIVE) == pytest.approx(-2 / 3)
    assert value(rc.back_name(1), rbt.NEGATIVE) == pytest.approx(-1 / 3)
    assert value(rc.ADDED, rbt.NEGATIVE) == pytest.approx(0)
    assert value(rc.CHANGE, rbt.POSITIVE) == pytest.approx(0.5)
    populations = {population for _, population in read}
    assert populations == {
        foci,
        f"carcinoma, {nf.LITTLE}",
        rbt.NEGATIVE,
        rbt.POSITIVE,
    }
    for population in populations:  # the bins add up to the whole change
        bins = [
            read[q, p][0]
            for q, p in read
            if p == population and q.startswith(f"{rc.CHANGE}, ")
        ]
        assert len(bins) == 4 and sum(bins) == pytest.approx(
            value(rc.CHANGE, population)
        )
        back_added = value(rc.BACK, population) + value(rc.ADDED, population)
        assert back_added == pytest.approx(value(rc.CHANGE, population))

    # against a model that changes nothing: the share of the calls taken back below a margin
    same = rc.by_confidence(cfg, on, local, local, 0.0, 0.0)
    assert all(np.allclose(x, 0) for (q, _), x in same.items() if "share" not in q)
    of_model = {
        rbt.STATED: {
            rc.in_place_name(token, other): r
            for token in rbt.tokens_of(cfg)
            for other, r in ((rc.FAR, read), (rc.AGAIN, same))
        }
    }
    table = rc.confidence_table(cfg, of_model)
    assert "population" in table and "bound" not in table
    pair = mp.pair_name(
        rc.in_place_name("outlines", rc.FAR), rc.in_place_name("outlines", rc.AGAIN)
    )
    of_pair = table[(table["of"] == pair) & (table["population"] == rbt.NEGATIVE)]
    share = of_pair[of_pair["scale"] == rc.SHARE]
    assert share["quantity"].tolist() == [rc.back_name(1)]
    assert share["value"].to_numpy() == pytest.approx(0.5)
    back = of_pair[(of_pair["quantity"] == rc.BACK) & (of_pair["scale"] != rc.SHARE)]
    assert back["value"].to_numpy() == pytest.approx(-2 / 3)
    nowhere = table[(table["scale"] == rc.SHARE) & (table["population"] == foci)]
    assert len(nowhere) == 2 and nowhere["value"].notna().all()
    none = table[(table["scale"] == rc.SHARE) & (table["population"] == rbt.POSITIVE)]
    assert none["value"].isna().all()  # nothing is taken back there


def chosen_of(cfg: DictConfig) -> dict[tuple[str, str], str]:
    return {
        (token, kind): rc.combination_name(token, label)
        for token in rbt.tokens_of(cfg)
        for kind, label in ((rc.WEIGHT, WEIGHT_KEPT), (rc.BOUND, BOUND_KEPT))
    }


def test_every_rule_names_a_pair_that_is_read() -> None:
    cfg = config()
    assert list(rbt.tokens_of(cfg)) == ["outlines", "texture"]
    labels = [str(c.label) for c in cfg.reach_combination.combinations]
    for c in cfg.reach_combination.combinations:
        rc.combined(np.zeros(2), np.ones(2), c)
    assert len(set(labels)) == 9
    listed = rc.pairs_named(cfg)
    pairs = {mp.pair_name(m, r) for m, r in listed}
    # per token: the long reach, 2 controls, 9 combinations twice, 8 controls of a rule,
    # the choice between both reaches against a training of each reach and two choices twice
    assert len(pairs) == len(listed) == 2 * (1 + 2 + 2 * 9 + 8 + 2 + 2 * 2)
    control = rc.references(cfg)
    assert all(mp.pair_name(label, of) in pairs for label, of in control.items())
    rules = cfg.reach_by_token.rules
    assert len(rules) == 4 and len({r.rule for r in rules}) == 4
    assert all(r.contrast == "pair" and r.of in pairs for r in rules)
    chosen = chosen_of(cfg)
    with_chosen = {mp.pair_name(m, r) for m, r in rc.pairs_named(cfg, chosen)}
    assert len(with_chosen) == len(pairs) + 2
    room = rc.room_rules(cfg, chosen)
    # per token and reading: two trainings of the long reach and four candidates
    assert len(room) == 2 * 3 * (1 + 4)
    assert len({rule.rule for _, rule in room}) == 2 * (2 + 3 * 4)
    assert {where for where, _ in room} == {rbt.FREE, rbt.STATED}
    assert all(rule.of in with_chosen for _, rule in room)
    against = [rule.of.split(" against ")[1] for _, rule in room]
    assert sum(a.endswith(rc.SAME_REACH) for a in against) == 2 * 3 * 4
    assert all(rule.replaced == NOTHING for _, rule in room)
    gains = [rule for _, rule in room if rule.rule.endswith("a gain")]
    assert [list(rule.inside) for rule in gains] == [[0.0, np.inf]] * 2


def test_rules_are_read_where_their_models_are() -> None:
    cfg = config()
    chosen = chosen_of(cfg)
    listed = rc.pairs_named(cfg, chosen)
    short, long = 1, 85

    def readings(values: dict[str, float]) -> rbt.Readings:
        return {(q, NOTHING): np.full(4, v) for q, v in values.items()}

    def of_seed(shift: float) -> dict[str, dict[str, rbt.Readings]]:
        free, at = {}, {}
        for token in rbt.tokens_of(cfg):
            near, far = rc.control_name(token, short), rc.control_name(token, long)
            models = {m for pair in listed for m in pair if m.startswith(token)}
            for model in models:
                gain, inside, foci, rate = 0.94, 0.92, 0.60, 0.13
                if model == far:
                    gain, inside, foci = 0.951, 0.897, 0.48
                elif model == chosen[token, rc.WEIGHT]:  # room, in every seed
                    gain, inside, foci = 0.948 + shift, 0.9195, 0.595
                elif model == chosen[token, rc.BOUND]:  # too little of the gain
                    gain, inside, foci = 0.941, 0.92, 0.60
                elif model == rc.choice_name(token, rc.BOTH):
                    foci, rate = 0.66, 0.05
                elif model == rc.choice_name(token, rc.two_trainings(short)):
                    foci, rate = 0.65, 0.09
                assert near in models
                at[model] = readings({FOCI: foci, RATE: rate})
                if "perfect choice" not in model:
                    free[model] = readings({GAIN: gain, INSIDE: inside})
        return {rbt.FREE: free, rbt.STATED: dict(at), rbt.NEGATIVE: dict(at)}

    seeds = {0: of_seed(-0.0005), 1: of_seed(0.0), 2: of_seed(0.0005)}
    pairs = rc.pairs_at(cfg, rbt.mean_of_seeds(seeds), listed)  # type: ignore[arg-type]
    by_seed = pd.concat(
        [rc.pairs_at(cfg, of, listed).assign(seed=seed) for seed, of in seeds.items()],
        ignore_index=True,
    )
    # a choice exists at a threshold only
    free = pairs[pairs["same_rate_on"] == rbt.FREE]
    assert not free["of"].str.contains("perfect choice").any()
    rules = rc.rule_tables(cfg, pairs, by_seed, chosen)
    assert len(rules) == 4 * 2 + 2 * 3 * 5
    read = {
        (r["rule"], r["same_rate_on"]): r["over_seeds"]
        for r in rules.to_dict("records")
    }
    for token in rbt.tokens_of(cfg):
        calls = f"{token}, the choice between both reaches calls less benign epithelium of slides without carcinoma than the choice between two trainings"
        finds = f"{token}, the choice between both reaches finds no more isolated foci than the choice between two trainings"
        for where in (rbt.STATED, rbt.NEGATIVE):
            assert read[calls, where] == "holds" and read[finds, where] == "fails"
        weight = f"{token}, {rc.WEIGHT} chosen on the validation slides"
        bound = f"{token}, {rc.BOUND} chosen on the validation slides"
        assert read[f"{weight}: keeps at least half of the gain", rbt.FREE] == "holds"
        assert (
            read[f"{weight}: loses no more than a quarter inside a slide", rbt.FREE]
            == "holds"
        )
        assert (
            read[
                f"{weight}: loses no more than a quarter of the isolated foci",
                rbt.STATED,
            ]
            == "holds"
        )
        assert read[f"{bound}: keeps at least half of the gain", rbt.FREE] == "fails"
        long_reach = f"{token}, two trainings of the long reach"
        assert read[f"{long_reach}: a gain", rbt.FREE] == "holds"
        assert read[f"{long_reach}: a loss", rbt.FREE] == "holds"
        assert read[f"{long_reach}: a loss", rbt.STATED] == "holds"
        higher = f"{token}, the higher of both reaches: keeps at least half of the gain"
        assert read[higher, rbt.FREE] == "fails"
