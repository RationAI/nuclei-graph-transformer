"""The regions of a slide beside a random placement of the same calls, on small known cases."""

from itertools import combinations

import numpy as np
import pytest
from hydra import compose, initialize_config_dir
from numpy.typing import NDArray
from omegaconf import DictConfig, OmegaConf

import postprocessing.context_paper.model_pairs as mp
import postprocessing.context_paper.reach_by_token as rbt
import postprocessing.context_paper.regions_by_reach as rr
import postprocessing.context_paper.separation_by_distance as sbd
from postprocessing.common import REPO


SEEDS = "regions_by_reach_seeds"
NONE = "regions_by_reach_none"
STROMA, EPITHELIUM, PATTERN_3, PATTERN_4 = 1, 2, 3, 4
Tissue = dict[
    tuple[int, int, int], dict[int, int]
]  # (slide, column, row): class: nuclei


def config_of(*overrides: str, name: str = "regions_by_reach") -> DictConfig:
    name = f"+postprocessing=context_paper/{name}"
    with initialize_config_dir(str(REPO / "configs"), version_base=None):
        return compose("postprocessing", overrides=[name, *overrides])


def nuclei_of(tissue: Tissue, side: float = 125.0) -> tuple[sbd.Nuclei, NDArray]:
    """The nuclei of these squares of the grid, every one in the middle of its square."""
    rows = [
        (slide, (column + 0.5) * side, (row + 0.5) * side, cls)
        for (slide, column, row), held in sorted(tissue.items())
        for cls, count in held.items()
        for _ in range(count)
    ]
    slide, x, y, cls = (np.array(column) for column in zip(*rows, strict=True))
    label = (cls >= PATTERN_3).astype(np.int8)
    n = sbd.Nuclei(
        slide_ids=[str(s) for s in range(int(slide.max()) + 1)],
        slide=slide.astype(np.int64),
        key=np.arange(len(label), dtype=np.uint64),
        kept=np.ones(len(label), bool),
        xy=np.stack([x, y], 1).astype(np.float64),
        y=label,
        negatives={
            "benign epithelium": cls == EPITHELIUM,
            "all benign nuclei": label == 0,
        },
        weights=np.ones((1, int(slide.max()) + 1)),
        private=[],
    )
    return n, cls


def square(slide: int, size: int, held: dict[int, int]) -> Tissue:
    return {(slide, c, r): dict(held) for c in range(size) for r in range(size)}


def region_at(on: rr.Regions, n: sbd.Nuclei, slide: int, column: int, row: int) -> int:
    """The region of the nuclei in this square."""
    x, y = (column + 0.5) * 125.0, (row + 0.5) * 125.0
    there = (n.slide == slide) & (n.xy[:, 0] == x) & (n.xy[:, 1] == y)
    (region,) = np.unique(on.of[there])
    return int(region)


def test_a_region_and_its_rings_hold_the_shares_of_the_annotation() -> None:
    tissue = square(0, 5, {STROMA: 20})
    tissue[0, 2, 2] = {PATTERN_3: 15, PATTERN_4: 5}  # the middle square is carcinoma
    tissue |= square(1, 5, {PATTERN_4: 20})  # another slide, at the same places
    n, cls = nuclei_of(tissue)
    on = rr.regions_of(config_of(), n, cls)
    assert on.names == [rr.OWN, "adjacent regions", "far surroundings"]
    assert len(on.slide) == 50 and on.read.all()
    assert on.carcinoma.tolist() == [False, True, True]
    middle = region_at(on, n, 0, 2, 2)
    assert on.shares[middle].tolist() == [1.0, 0.0, 0.0]
    assert on.nuclei[middle] == 20 and on.cancer[middle] == 20
    beside = region_at(on, n, 0, 1, 2)
    assert on.shares[beside].tolist() == [0.0, 20 / 160, 0.0]
    corner = region_at(on, n, 0, 0, 0)  # three squares beside it, five two steps away
    assert on.shares[corner].tolist() == [0.0, 0.0, 20 / 100]
    assert on.slide[corner] == 0 and on.slide[region_at(on, n, 1, 0, 0)] == 1
    assert (on.shares[on.slide == 1] == 1).all()  # the slides do not see each other
    assert on.away[corner] and not on.away[beside] and not on.away[middle]


def test_a_region_is_read_if_it_and_its_rings_hold_enough_nuclei() -> None:
    tissue = square(0, 5, {STROMA: 20})
    tissue[0, 0, 0] = {STROMA: 19}
    tissue[0, 9, 9] = {STROMA: 50}  # alone: nothing beside it
    n, cls = nuclei_of(tissue)
    on = rr.regions_of(config_of(), n, cls)
    assert not on.read[region_at(on, n, 0, 0, 0)]
    assert not on.read[region_at(on, n, 0, 9, 9)]
    assert on.read.sum() == 24
    mixed = square(0, 5, {STROMA: 20}) | {(0, 2, 2): {PATTERN_3: 20}}
    n, cls = nuclei_of(mixed)
    with pytest.raises(AssertionError, match="both labels"):
        rr.regions_of(config_of(), n, np.zeros_like(cls))


def test_groups_by_the_share_of_the_far_surroundings() -> None:
    assert rr.share_labels([0.1, 0.3]) == [
        "far share below 0.1",
        "far share 0.1 to 0.3",
        "far share 0.3 or more",
    ]
    tissue = square(0, 5, {STROMA: 20})
    tissue[0, 2, 2] = {PATTERN_3: 20}
    tissue[0, 0, 2] = {STROMA: 10, PATTERN_3: 10}
    n, cls = nuclei_of(tissue)
    config = config_of()
    on = rr.regions_of(config, n, cls)
    groups = rr.share_groups(config, on)
    found = {g: len(c) for (q, g), c in groups.items() if q == rr.BESIDE_FOUND}
    # the middle has 10 of 320 two steps away, the mixed square 20 of 180
    assert found == {
        "far share below 0.1": 1,
        "far share 0.1 to 0.3": 1,
        "far share 0.3 to 0.6": 0,
        "far share 0.6 or more": 0,
    }
    called = {g: c for (q, g), c in groups.items() if q == rr.BESIDE_FALSE}
    assert list(called) == [
        f"{rr.AWAY}, {rr.NO_SHARE}",
        f"{rr.AWAY}, far share below 0.1",
        f"{rr.AWAY}, far share 0.1 to 0.3",
        f"{rr.AWAY}, far share 0.3 or more",
    ]
    away = np.concatenate(list(called.values()))
    assert len(away) == len(set(away)) == int(on.away.sum())
    corner = region_at(on, n, 0, 4, 4)  # 20 of 100 two steps away
    assert corner in called[f"{rr.AWAY}, far share 0.1 to 0.3"]
    table = rr.group_table(config, on).set_index("regions")
    assert table.loc[rr.ALL, "number of regions"] == 25
    assert table.loc["far share below 0.1", "carcinoma nuclei"] == 20
    # the 10 carcinoma nuclei of the mixed square are the slide's other carcinoma
    with_others = "carcinoma nuclei with other carcinoma in the slide"
    assert table.loc["far share below 0.1", with_others] == 20
    assert table.loc["far share below 0.1", "slides with them"] == 1


def test_the_random_placement_is_the_mean_and_variance_of_all_placements() -> None:
    # five stroma nuclei in two regions (3 and 2), two of them called; four carcinoma nuclei
    tissue = {
        (0, 0, 0): {STROMA: 3, PATTERN_3: 1},
        (0, 1, 0): {STROMA: 2, PATTERN_3: 3},
    }
    n, cls = nuclei_of(tissue)
    on = rr.regions_of(config_of("regions.min_nuclei=1"), n, cls)
    first = region_at(on, n, 0, 0, 0)
    stroma, cancer = np.flatnonzero(cls == STROMA), np.flatnonzero(cls == PATTERN_3)
    seen = []
    for pair in combinations(stroma, 2):
        for one in cancer:
            called = np.zeros(len(cls))
            called[[*pair, one]] = 1
            beside = rr.beside_random(n, on, called)
            in_first = called[on.of == first]
            assert beside.false[first] == pytest.approx(in_first[:3].sum() - 3 * 2 / 5)
            assert beside.found[first] == pytest.approx(in_first[3:].sum() - 1 / 4)
            assert beside.false.sum() == pytest.approx(0)
            assert beside.found.sum() == pytest.approx(0)
            seen.append(
                (beside.false[first], beside.found[first], beside.spread[first])
            )
    false, found, spread = np.array(seen).T
    assert false.mean() == pytest.approx(0) and found.mean() == pytest.approx(0)
    # drawing without replacement: 3 * 0.4 * 0.6 * (5 - 3) / (5 - 1), and 1 * 0.25 * 0.75
    assert np.var(false) == pytest.approx(0.36)
    assert np.var(found) == pytest.approx(0.1875)
    assert spread == pytest.approx(np.var(false + found))


def test_a_random_placement_keeps_the_calls_of_every_slide_and_class() -> None:
    tissue = square(0, 4, {STROMA: 30, EPITHELIUM: 10, PATTERN_3: 20})
    tissue |= square(1, 4, {STROMA: 40, PATTERN_4: 5})
    n, cls = nuclei_of(tissue)
    on = rr.regions_of(config_of(), n, cls)
    rng = np.random.default_rng(0)
    called = (rng.random(len(cls)) < np.where(n.y == 1, 0.7, 0.1)).astype(np.float64)
    ranks = rr.random_ranks(on, seed=1)
    placed = rr.placed_at_random(on, ranks, called)
    assert set(np.unique(placed)) == {0.0, 1.0}
    assert np.array_equal(np.bincount(on.group, placed), np.bincount(on.group, called))
    assert not np.array_equal(placed, called)
    for group in np.unique(on.group):  # every place of a class of a slide is taken once
        own = np.sort(ranks[on.group == group])
        assert np.array_equal(own, np.arange(len(own)))
    assert np.array_equal(ranks, rr.random_ranks(on, seed=1))
    assert not np.array_equal(ranks, rr.random_ranks(on, seed=2))


def test_the_pull_is_read_inside_slides() -> None:
    rng = np.random.default_rng(0)
    slide = np.repeat(np.arange(6), 50)
    x = rng.random((300, 2))
    x[:, 1] = 0.6 * x[:, 0] + 0.4 * x[:, 1]  # the shares go together, as in tissue
    weight = rng.integers(20, 60, 300).astype(np.float64)
    level = np.array([0.3, -0.2, 0.0, 0.1, -0.4, 0.2])[slide]  # a slide's own level
    difference = weight * (0.25 * x[:, 0] - 0.1 * x[:, 1] + level)
    W = rng.multinomial(6, np.full(6, 1 / 6), size=20).astype(np.float64)
    read = rr.pulls(x, difference, weight, slide, W)
    assert read.shape == (21, 2)
    assert np.allclose(read[np.isfinite(read[:, 0])], [0.25, -0.1])
    assert np.isfinite(read[0]).all()
    # a share that is the same in every region of a slide tells nothing
    flat = np.stack([x[:, 0], np.ones(300)], 1)
    assert np.isnan(rr.pulls(flat, difference, weight, slide, W)).all()


def gradient_tissue() -> Tissue:
    """Two slides of stroma and epithelium, with carcinoma in the right third of each."""
    tissue: Tissue = {}
    for slide in range(2):
        for c in range(12):
            for r in range(6):
                held = {STROMA: 25, EPITHELIUM: 15}
                if c >= 8:  # with more stroma from row to row
                    held = {STROMA: 15 + 2 * r, PATTERN_3: 25 - 2 * r}
                tissue[slide, c, r] = held
    return tissue


def test_a_model_that_follows_its_far_surroundings_is_pulled_and_its_placement_is_not() -> (
    None
):
    n, cls = nuclei_of(gradient_tissue())
    config = config_of()
    on = rr.regions_of(config, n, cls)
    far = on.shares[on.of, 2]
    rng = np.random.default_rng(0)
    # epithelium is called by the carcinoma two steps away, carcinoma is missed without it
    chance = np.where(cls == EPITHELIUM, 0.8 * far, 0.0)
    chance = np.where(n.y == 1, 0.3 + 0.6 * far, chance)
    called = (rng.random(len(cls)) < chance).astype(np.float64)
    W = np.ones((3, 2))
    read = rr.region_readings(config, on, rr.beside_random(n, on, called), W)
    assert set(read) >= {
        (rr.pull_on(q), name)
        for q in (rr.SHARE, rr.FOUND, rr.FALSE)
        for name in on.names
    }
    for quantity in (rr.SHARE, rr.FOUND, rr.FALSE):
        assert read[rr.pull_on(quantity), "far surroundings"][0] > 0.1
    assert all(x.shape == (4,) for x in read.values())
    assert np.isnan(
        read[rr.BESIDE_FOUND, "far share below 0.1"]
    ).all()  # no such region
    less = read[rr.BESIDE_FOUND, "far share 0.1 to 0.3"][0]
    assert less < 0 < read[rr.BESIDE_FOUND, "far share 0.3 to 0.6"][0]
    assert read[rr.BESIDE_FALSE, f"{rr.AWAY}, {rr.NO_SHARE}"][0] < 0
    assert read[rr.DISPERSION, rr.ALL][0] > 1
    # the share that is found itself: it rises with the carcinoma far around
    fewer = read[rr.RATE_FOUND, "far share 0.1 to 0.3"][0]
    assert 0.3 < fewer < read[rr.RATE_FOUND, "far share 0.3 to 0.6"][0] < 0.9
    assert read[rr.RATE_FALSE, f"{rr.AWAY}, {rr.NO_SHARE}"][0] == 0
    # the same calls at random places: no pull, and the dispersion of drawing at random
    pulled, spread = [], []
    for seed in range(30):
        placed = rr.placed_at_random(on, rr.random_ranks(on, seed), called)
        at_random = rr.region_readings(config, on, rr.beside_random(n, on, placed), W)
        pulled.append(at_random[rr.pull_on(rr.SHARE), "far surroundings"][0])
        spread.append(at_random[rr.DISPERSION, rr.ALL][0])
    assert abs(np.mean(pulled)) < 3 * np.std(pulled) / np.sqrt(len(pulled))
    assert np.std(pulled) < read[rr.pull_on(rr.SHARE), "far surroundings"][0] / 2
    assert np.mean(spread) == pytest.approx(1, abs=0.05)


def test_calls_in_whole_regions_have_the_dispersion_of_their_size() -> None:
    n, cls = nuclei_of(square(0, 10, {STROMA: 40}))
    config = config_of()
    on = rr.regions_of(config, n, cls)
    called = (on.of % 2 == 0).astype(np.float64)  # every other region as a whole
    read = rr.region_readings(
        config, on, rr.beside_random(n, on, called), np.ones((1, 1))
    )
    # a region of 40 nuclei: 40 * (N - 1) / (N - 40) with N = 4000 nuclei of the class
    assert read[rr.DISPERSION, rr.ALL][0] == pytest.approx(40 * 3999 / 3960)
    assert np.isnan(
        read[rr.pull_on(rr.SHARE), "far surroundings"]
    ).all()  # no carcinoma


def test_the_called_share_of_a_group_is_that_of_its_nuclei() -> None:
    n, cls = nuclei_of(gradient_tissue())
    config = config_of()
    on = rr.regions_of(config, n, cls)
    rows = n.xy[:, 1] // 125
    # every carcinoma nucleus of the upper three rows, every fifth benign nucleus
    called = np.where(n.y == 1, rows < 3, np.arange(len(cls)) % 5 == 0).astype(float)
    W = np.array([[1.0, 1.0], [2.0, 0.0]])
    read = rr.region_readings(config, on, rr.beside_random(n, on, called), W)
    groups = rr.share_groups(config, on)
    for (quantity, group), chosen in groups.items():
        found = quantity == rr.BESIDE_FOUND
        rate = read[rr.RATE_FOUND if found else rr.RATE_FALSE, group]
        assert rate.shape == (3,)
        if not len(chosen):
            assert np.isnan(rate).all()
            continue
        inside = np.isin(on.of, chosen) & ((n.y == 1) == found)
        assert rate[0] == pytest.approx(called[inside].mean())
        assert rate[1] == pytest.approx(rate[0])  # both slides alike
        assert rate[2] == pytest.approx(called[inside & (n.slide == 0)].mean())
    assert sum(len(c) > 0 for c in groups.values()) >= 4


def readings_of(config: DictConfig, pulled: bool) -> rbt.Readings:
    """A model that follows its far surroundings, or one whose calls lie at random."""
    n, cls = nuclei_of(gradient_tissue())
    on = rr.regions_of(config, n, cls)
    far = on.shares[on.of, 2]
    rng = np.random.default_rng(0)
    chance = np.where(n.y == 1, 0.3 + 0.6 * far, 0.5 * far) if pulled else 0.4
    called = (rng.random(len(cls)) < chance).astype(np.float64)
    W = np.array([[1.0, 1.0], [2.0, 0.0], [0.0, 2.0]])
    return rr.region_readings(config, on, rr.beside_random(n, on, called), W)


@pytest.mark.parametrize(("name", "rows"), [("regions_by_reach", 218), (SEEDS, 65)])
def test_rules_are_read_on_the_models_and_pairs_they_name(name: str, rows: int) -> None:
    config = config_of(name=name)
    models = mp.models_named(config)
    # every model of the longer reach follows its far surroundings, the others do not
    of_model = {m: readings_of(config, m.endswith("dilation 85")) for m in models}
    wheres = [rbt.STATED, rbt.NEGATIVE, rr.HALF]
    pairs = mp.pairs_of(config, dict.fromkeys(wheres, of_model))
    rules = rr.rules_read(config, pairs, pairs.assign(seed=0))
    assert len(rules) == rows
    kinds = rr.kinds_of(config)
    first = rules[rules["rule"].str.startswith("1 ")]
    assert (first["of"].map(kinds) == "longer").all() and (first["value"] > 0.1).all()
    assert len(first) == 3 * sum(kind == "longer" for kind in kinds.values())
    second = rules[rules["rule"].str.startswith("2 ")]
    assert (second["of"].map(kinds) == "reach").all() and (second["value"] > 0.1).all()
    sized = rules[rules["rule"].str.startswith("5")]
    assert len(sized) == 2 and set(sized["same_rate_on"]) == {rr.HALF}
    assert sized["of"].str.startswith("attention, outlines, dilation 85").all()
    by_token = rules[rules["rule"].str.startswith("7 ")]
    assert (by_token["of"].map(kinds) == "token").all()
    assert (by_token["value"] == 0).all()  # both tokens are the same model here
    assert (by_token["read"] == "undecided").all()
    assert len(by_token) == (3 if name == SEEDS else 6)
    clusters = rules[rules["rule"].str.startswith("8a")]
    assert len(clusters) == 3 * len(models)
    named = rr.named_by_regions(rules)
    assert "regions" in named and "replaced" not in named and "bound" not in named


@pytest.mark.parametrize("name", ["regions_by_reach", SEEDS])
def test_configs_name_known_models_quantities_and_regions(name: str) -> None:
    config = config_of(name=name)
    assert list(config.kinds) == ["validation", "test"]
    kinds = rr.kinds_of(config)
    for model, reference in mp.pairs_named(config):
        kind = kinds[mp.pair_name(model, reference)]
        same = model.removesuffix("dilation 85")
        assert model != same
        if kind == "reach":
            assert reference == f"{same}dilation 1"
        else:
            assert kind == "token" and "texture" in model
            assert reference == model.replace("texture", "outlines")
    for label in mp.models_named(config):
        longer = label.endswith("dilation 85")
        assert kinds[label] == ("longer" if longer else "shorter")
    rings = rr.rings_of(config)
    assert list(rings) == ["adjacent regions", "far surroundings"]
    cfg = config.regions
    known = {(rr.pull_on(q), r) for q in (rr.SHARE, rr.FOUND, rr.FALSE) for r in rings}
    known |= {(rr.BESIDE_FOUND, g) for g in rr.share_labels(list(cfg.found_edges))}
    away = [rr.NO_SHARE, *rr.share_labels(list(cfg.called_edges))]
    known |= {(rr.BESIDE_FALSE, f"{rr.AWAY}, {g}") for g in away}
    known |= {(rr.DISPERSION, rr.ALL)}
    for rule in cfg.rules:
        assert (rule.quantity, rule.regions) in known, rule.rule
        assert (rule.contrast, rule.scale) in {("", ""), (mp.PAIR, "difference")}
        assert rule.get("among") in {None, *kinds.values()}, rule.rule
        assert set(rule.get("at", [])) <= {rbt.STATED, rbt.NEGATIVE, rr.HALF}
    numbers = [str(rule.rule).split()[0].rstrip("ab") for rule in cfg.rules]
    assert list(dict.fromkeys(numbers)) == [str(i + 1) for i in range(8)]
    seeds = [0, 1, 2] if name == SEEDS else [0]
    assert list(config.reach_by_token.seeds) == seeds


def test_the_config_without_context_sets_either_reach_beside_it() -> None:
    config = config_of(name=NONE)
    assert list(config.kinds) == ["validation", "test"]
    assert list(config.reach_by_token.seeds) == [0]
    models, kinds = mp.models_named(config), rr.kinds_of(config)
    assert [kinds[label] for label in models] == ["none", "shorter", "longer"]
    without, shorter, longer = models
    arm = models[without][0]
    training = REPO / "configs/experiment/modeling/training/nuclei_level/context_paper"
    assert OmegaConf.load(training / f"{arm}.yaml").data.context == "none"
    # the same token at either reach, and nothing else than the reach between them
    assert models[shorter][0] == models[longer][0] != arm
    assert f"{models[shorter][0]}" in (training / f"{arm}.yaml").read_text()
    assert models[shorter][1] == {"data.dilation": 1}
    assert models[longer][1] == {"data.dilation": 85}
    pairs = mp.pairs_named(config)
    assert pairs == [(shorter, without), (longer, without), (longer, shorter)]
    named = [kinds[mp.pair_name(*pair)] for pair in pairs]
    assert named == ["context", "context", "reach"]
    cfg = config.regions
    known = {(rr.pull_on(rr.SHARE), ring) for ring in rr.rings_of(config)}
    below = rr.share_labels(list(cfg.found_edges))[0]
    known |= {(rr.BESIDE_FOUND, below), (rr.RATE_FOUND, below), (rr.DISPERSION, rr.ALL)}
    for rule in cfg.rules:
        assert (rule.quantity, rule.regions) in known, rule.rule
        assert (rule.contrast, rule.scale) in {("", ""), (mp.PAIR, "difference")}
        assert (rule.get("among") is None) != (rule.get("of") is None), rule.rule
        assert rule.get("among") in {None, "context"}, rule.rule
        assert rule.get("of") is None or rule.of in kinds, rule.rule
        assert set(rule.get("at", [])) <= {rbt.STATED}
    numbers = [str(rule.rule).split()[0].rstrip("ab") for rule in cfg.rules]
    assert list(dict.fromkeys(numbers)) == ["9", "10", "11", "12", "13"]


def test_the_rules_without_context_are_read_on_their_model_and_pairs() -> None:
    config = config_of(name=NONE)
    models = mp.models_named(config)
    of_model = {m: readings_of(config, m.endswith("dilation 85")) for m in models}
    wheres = [rbt.STATED, rbt.NEGATIVE, rr.HALF]
    pairs = mp.pairs_of(config, dict.fromkeys(wheres, of_model))
    rules = rr.rules_read(config, pairs, pairs.assign(seed=0))
    kinds = rr.kinds_of(config)
    # one model, one pair, two pairs, one model, two pairs at three thresholds; two pairs at one
    assert len(rules) == 3 * (1 + 1 + 2 + 1 + 2) + 2
    alone = rules[rules["rule"].str.startswith(("9 ", "11b"))]
    assert set(alone["of"]) == {next(iter(models))}
    beside = rules[rules["rule"].str.startswith(("11a", "12 ", "13 "))]
    assert (beside["of"].map(kinds) == "context").all()
    last = rules[rules["rule"].str.startswith("13 ")]
    assert set(last["same_rate_on"]) == {rbt.STATED} and len(last) == 2
    # the regions beside a region: the shorter reach against the model without context alone
    tenth = rules[rules["rule"].str.startswith("10 ")]
    without, shorter, _ = models
    assert set(tenth["of"]) == {mp.pair_name(shorter, without)}
    assert (tenth["replaced"] == "adjacent regions").all()


def test_the_reaches_in_between_are_read_step_by_step() -> None:
    config = config_of(name="regions_by_reach_between")
    models = mp.models_named(config)
    assert list(models) == [f"dilation {d}" for d in (1, 9, 20, 40, 85)]
    kinds = rr.kinds_of(config)
    assert [pair for pair, kind in kinds.items() if kind == "step"] == [
        "dilation 9 against dilation 1",
        "dilation 20 against dilation 9",
        "dilation 40 against dilation 20",
        "dilation 85 against dilation 40",
    ]
    # every rule names a quantity and regions that the module reads
    cfg = config.regions
    known = {(rr.pull_on(rr.SHARE), ring) for ring in rr.rings_of(config)}
    known |= {(rr.RATE_FOUND, g) for g in rr.share_labels(list(cfg.found_edges))}
    for rule in cfg.rules:
        assert (rule.quantity, rule.regions) in known, rule.rule
        assert (rule.contrast, rule.scale) == (mp.PAIR, "difference")
        assert rule.among in {"step", "apart"}
        assert set(rule.at) <= {rbt.STATED, rbt.NEGATIVE, rr.HALF}

    # from dilation 20 on a model follows its far surroundings, the others do not
    pulled = {"dilation 20", "dilation 40", "dilation 85"}
    of_model = {m: readings_of(config, m in pulled) for m in models}
    wheres = [rbt.STATED, rbt.NEGATIVE, rr.HALF]
    pairs = mp.pairs_of(config, dict.fromkeys(wheres, of_model))
    rules = rr.rules_read(config, pairs, pairs.assign(seed=0))
    assert len(rules) == 4 + 1 + 4 + 1 + 2 * 4
    far = rules[rules["rule"].str.startswith("the far surroundings pull")]
    assert set(far["same_rate_on"]) == {rr.HALF}
    by = far.set_index("of")
    assert by.loc["dilation 20 against dilation 9", "read"] == "holds"
    assert by.loc["dilation 20 against dilation 9", "value"] > 0.1
    assert by.loc["dilation 40 against dilation 1", "read"] == "holds"
    # both models of this step are the same one here
    assert by.loc["dilation 40 against dilation 20", "value"] == 0
    found = rules[rules["quantity"] == rr.RATE_FOUND]
    assert set(found["same_rate_on"]) == {rbt.STATED, rbt.NEGATIVE}
    assert (found["of"].map(kinds) == "step").all()


def test_binary_classes_place_the_calls_among_carcinoma_and_all_other_nuclei() -> None:
    tissue = square(0, 5, {STROMA: 30, EPITHELIUM: 10})
    tissue[0, 2, 2] = {PATTERN_3: 15, PATTERN_4: 5, STROMA: 20}
    n, cls = nuclei_of(tissue)
    config = config_of("regions.classes=binary")
    binary = rr.classes_of(config, n)
    assert set(binary.tolist()) == {0, 1} and np.array_equal(binary == 1, n.y == 1)
    on_classes = rr.regions_of(config, n, cls)
    on_binary = rr.regions_of(config, n, binary)
    # the regions and their shares are the same either way
    assert np.array_equal(on_classes.of, on_binary.of)
    np.testing.assert_allclose(on_classes.shares, on_binary.shares)
    assert on_classes.counts.shape[1] == 4 and on_binary.counts.shape[1] == 2
    # a model that calls every nucleus of benign epithelium and nothing else
    called = (cls == EPITHELIUM).astype(np.float64)
    by_class = rr.beside_random(n, on_classes, called)
    by_label = rr.beside_random(n, on_binary, called)
    # placed among the epithelium alone, every region holds what it is expected to hold
    np.testing.assert_allclose(by_class.false, 0)
    # placed among all benign nuclei, a region holds fewer calls the less epithelium it has
    rate = called[n.y == 0].mean()
    middle = region_at(on_binary, n, 0, 2, 2)
    assert by_label.false[middle] == pytest.approx(0 - 20 * rate)
    corner = region_at(on_binary, n, 0, 0, 0)
    assert by_label.false[corner] == pytest.approx(10 - 40 * rate)
    np.testing.assert_allclose(by_label.found, 0)  # no carcinoma is called
    assert str(config_of().regions.classes) == rr.ANNOTATION
    with pytest.raises(AssertionError, match="classes: other"):
        rr.classes_of(config_of("regions.classes=other"), n)


@pytest.mark.parametrize("parent", [SEEDS, NONE])
def test_the_binary_configs_differ_from_their_parents_in_the_classes_alone(
    parent: str,
) -> None:
    child, base = config_of(name=f"{parent}_binary"), config_of(name=parent)
    assert child.regions.classes == rr.BINARY
    assert base.regions.classes == rr.ANNOTATION
    ours, theirs = (OmegaConf.to_container(c.regions) for c in (child, base))
    assert isinstance(ours, dict) and isinstance(theirs, dict)
    assert {k: v for k, v in ours.items() if k != "classes"} == {
        k: v for k, v in theirs.items() if k != "classes"
    }
    assert child.model_pairs == base.model_pairs
    assert child.reach_by_token.seeds == base.reach_by_token.seeds
    assert child.metadata.run_name != base.metadata.run_name


def test_the_reaches_in_between_with_binary_classes_add_the_measure_from_a_table() -> (
    None
):
    child = config_of(name="regions_by_reach_between_binary")
    base = config_of(name="regions_by_reach_between")
    assert child.regions.classes == rr.BINARY
    assert child.model_pairs == base.model_pairs
    assert child.reach_by_token.seeds == base.reach_by_token.seeds
    assert child.metadata.run_name != base.metadata.run_name
    # the rules of the parent word for word, then the two on the random placement
    n = len(base.regions.rules)
    assert list(child.regions.rules[:n]) == list(base.regions.rules)
    added = child.regions.rules[n:]
    low = rr.share_labels(list(child.regions.found_edges))[0]
    assert [(r.quantity, r.regions, r.among) for r in added] == [
        (rr.BESIDE_FOUND, low, "step"),
        (rr.BESIDE_FOUND, low, "apart"),
    ]
    # at the own call and at the rate that the table gives itself
    own = [rr.HALF, rr.TABLE]
    assert all(list(r.at) == own for r in added)
    assert child.regions.table_rate == 0.05 and base.regions.table_rate is None

    # from dilation 20 on a model follows its far surroundings, the others do not
    models = mp.models_named(child)
    pulled = {"dilation 20", "dilation 40", "dilation 85"}
    of_model = {m: readings_of(child, m in pulled) for m in models}
    wheres = [rbt.STATED, rbt.NEGATIVE, rr.HALF, rr.TABLE]
    pairs = rr.pairs_and_trends(child, dict.fromkeys(wheres, of_model))
    rules = rr.rules_read(child, pairs, pairs.assign(seed=0))
    beside = rules[
        (rules["quantity"] == rr.BESIDE_FOUND) & (rules["contrast"] == "pair")
    ]
    assert len(beside) == 2 * (4 + 1) and set(beside["same_rate_on"]) == set(own)
    # read on the four steps and on dilation 40 against dilation 1 (the tissue of this test
    # holds no carcinoma in benign far surroundings, so the values are not read here)
    kinds = rr.kinds_of(child)
    at_own = beside[beside["same_rate_on"] == rr.HALF]
    assert list(at_own["of"].map(kinds)) == ["step"] * 4 + ["apart"]
    assert at_own["of"].iloc[-1] == "dilation 40 against dilation 1"
    # the trends: over the five reaches (difference and ratio, beside the random placement
    # and beside the slide's other carcinoma) and over the three new ones
    five, three = (str(t.label) for t in child.regions.trends)
    assert list(child.regions.trends[0].along) == list(models)
    assert list(child.regions.trends[1].along) == list(models)[1:4]
    trends = rules[rules["contrast"] == rr.TREND]
    assert set(trends["scale"]) == {rr.DOUBLING} and len(trends) == 5 * 2
    over_five = [rr.BESIDE_FOUND, rr.OVER_RANDOM, rr.BESIDE_REST, rr.OVER_REST]
    assert sorted(zip(trends["quantity"], trends["of"], strict=True)) == sorted(
        2 * [*((q, five) for q in over_five), (rr.BESIDE_FOUND, three)]
    )


def test_a_trend_is_the_slope_along_the_logarithm_of_the_position() -> None:
    config = config_of(name="regions_by_reach_between_binary")
    five, three = config.regions.trends
    key, other = ("a quantity", "a group"), ("another", "a group")
    slope = np.array([-0.02, -0.03, 0.01])  # the value and two resamples
    of_model = {}
    for model, position in five.along.items():
        # on the line in the first reading; the second steps up once, at dilation 20
        step = np.full(3, float(position >= 115))
        of_model[str(model)] = {key: 0.5 + slope * np.log2(position), other: step}
    table = rr.trend_table(config, of_model).set_index(["of", "quantity"])
    assert set(table["contrast"]) == {rr.TREND} and len(table) == 2 * 2
    row = table.loc[str(five.label), key[0]]
    assert row["value"] == pytest.approx(slope[0])
    assert row["lo"] <= -0.01 and row["hi"] >= -0.03 and row["resolved"] == 1
    assert table.loc[str(three.label), key[0]]["value"] == pytest.approx(slope[0])
    # a step is no line, yet it has a slope: the mean rise per doubling by least squares
    x = np.log2([float(v) for v in five.along.values()])
    rise = np.polyfit(x, [0, 0, 1, 1, 1], 1)[0]
    assert table.loc[str(five.label), other[0]]["value"] == pytest.approx(rise)
    # without trends nothing is added to the pairs
    plain = config_of(name="regions_by_reach_between")
    assert not len(rr.trend_table(plain, of_model))
    pairs = rr.pairs_and_trends(plain, {rr.HALF: of_model})
    assert rr.TREND not in set(pairs["contrast"])


def test_the_rate_from_the_table_is_set_on_the_benign_nuclei_alone() -> None:
    n, _ = nuclei_of(square(0, 6, {STROMA: 40, PATTERN_3: 10}))
    rng = np.random.default_rng(0)
    z = rng.normal(size=len(n.y)) + 3 * n.y
    t = rr.table_threshold(n, z, 0.05)
    assert (z[n.y == 0] >= t).mean() == pytest.approx(0.05, abs=1 / (n.y == 0).sum())
    # what the carcinoma nuclei score does not move it
    assert rr.table_threshold(n, np.where(n.y == 1, 9.0, z), 0.05) == t


def test_the_ratio_to_the_random_placement_is_what_is_found_over_what_it_finds() -> (
    None
):
    config = config_of()
    read = readings_of(config, True)
    seen = 0
    for (quantity, group), ratio in read.items():
        if quantity != rr.OVER_RANDOM or not np.isfinite(ratio).all():
            continue
        found, beside = read[rr.RATE_FOUND, group], read[rr.BESIDE_FOUND, group]
        np.testing.assert_allclose(ratio, found / (found - beside))
        seen += 1
    assert seen >= 2
    # a model that calls every nucleus finds what its random placement finds
    n, cls = nuclei_of(gradient_tissue())
    on = rr.regions_of(config, n, cls)
    W = np.array([[1.0, 1.0], [2.0, 0.0], [0.0, 2.0]])
    everything = rr.beside_random(n, on, np.ones(len(cls)))
    for (quantity, _), ratio in rr.region_readings(config, on, everything, W).items():
        if quantity == rr.OVER_RANDOM and np.isfinite(ratio).all():
            np.testing.assert_allclose(ratio, 1)


@pytest.mark.parametrize(
    ("parent", "rows"),
    [
        (SEEDS, {"t1": 1, "t2": 1, "t3": 2, "r1": 2, "r2": 2, "r3": 2}),
        (NONE, {"t4": 2, "t5": 2, "t6": 2, "r5": 2, "r6": 2}),
    ],
)
def test_the_configs_at_the_rate_from_the_table_add_rules_to_their_parents(
    parent: str, rows: dict[str, int]
) -> None:
    child, base = config_of(name=f"{parent}_table"), config_of(name=f"{parent}_binary")
    assert child.regions.table_rate == 0.05 and base.regions.table_rate is None
    assert child.regions.rules == base.regions.rules and not base.regions.added_rules
    ours, theirs = (OmegaConf.to_container(c.regions) for c in (child, base))
    assert isinstance(ours, dict) and isinstance(theirs, dict)
    changed = {"table_rate", "added_rules"}
    assert {k for k in ours if ours[k] != theirs[k]} == changed
    assert child.model_pairs == base.model_pairs
    assert child.metadata.run_name != base.metadata.run_name

    models = mp.models_named(child)
    of_model = {m: readings_of(child, m.endswith("dilation 85")) for m in models}
    wheres = [rbt.STATED, rbt.NEGATIVE, rr.HALF, rr.TABLE]
    pairs = rr.pairs_and_trends(child, dict.fromkeys(wheres, of_model))
    rules = rr.rules_read(child, pairs, pairs.assign(seed=0))
    # the parent's rules are read as before, and at the rate from the table where they
    # name no threshold
    before = rr.rules_read(base, pairs, pairs.assign(seed=0))
    assert len(rules) > len(before)
    kinds = rr.kinds_of(child)
    for name, thresholds in rows.items():
        read = rules[rules["rule"].str.startswith(f"{name} ")]
        assert read["same_rate_on"].nunique() == thresholds and len(read)
        assert rr.TABLE in set(read["same_rate_on"])
        rule = next(r for r in child.regions.added_rules if r.rule.startswith(name))
        if rule.get("among") is not None:
            assert (read["of"].map(kinds) == rule.among).all()
        else:
            assert set(read["of"]) == {rule.of}
    # the rules beside the slide's other carcinoma name its two readings
    rest = [r for r in child.regions.added_rules if r.rule.startswith("r")]
    assert {r.quantity for r in rest} <= {rr.BESIDE_REST, rr.OVER_REST} and len(
        rest
    ) == 3
    assert set(rules[rules["rule"].str.startswith("r")]["quantity"]) == {
        r.quantity for r in rest
    }


def test_the_config_of_sizes_reads_the_measure_along_the_recovery_size() -> None:
    child, base = config_of(name="regions_by_reach_sizes"), config_of()
    assert child.regions.classes == rr.BINARY and child.regions.table_rate == 0.05
    assert child.model_pairs == base.model_pairs
    assert child.regions.rules == base.regions.rules
    models = mp.models_named(child)
    longer, graphs, shorter = child.regions.trends
    assert set(longer.along) == {m for m in models if m.endswith("dilation 85")}
    assert set(shorter.along) == {m for m in models if m.endswith("dilation 1")}
    assert set(graphs.along) == {m for m in longer.along if "attention" not in m}
    # a model stands at one size in both trends, and the sizes are written in rising order
    assert all(longer.along[m] == size for m, size in graphs.along.items())
    for trend in child.regions.trends:
        sizes = list(trend.along.values())
        assert sizes == sorted(sizes)

    of_model = {m: readings_of(child, m.endswith("dilation 85")) for m in models}
    wheres = [rbt.STATED, rbt.NEGATIVE, rr.HALF, rr.TABLE]
    pairs = rr.pairs_and_trends(child, dict.fromkeys(wheres, of_model))
    rules = rr.rules_read(child, pairs, pairs.assign(seed=0))
    added = rules[rules["rule"].str.startswith(("s1 ", "s2 ", "s3 "))]
    # three slopes and three pairs of tokens, at the two equal rates
    assert set(added["same_rate_on"]) == {rbt.STATED, rr.TABLE}
    assert len(added) == 6 * 2 and (added["contrast"] == rr.TREND).sum() == 3 * 2
    kinds = rr.kinds_of(child)
    assert set(added[added["contrast"] == "pair"]["of"].map(kinds)) == {"token"}
    # the same beside the slide's other carcinoma, as a ratio: two slopes and three pairs
    rest = rules[rules["rule"].str.startswith(("r7 ", "r8 ", "r9 "))]
    assert set(rest["quantity"]) == {rr.OVER_REST} and len(rest) == 5 * 2
    assert set(rest["same_rate_on"]) == {rbt.STATED, rr.TABLE}
    assert (rest["contrast"] == rr.TREND).sum() == 2 * 2


def test_the_slides_other_carcinoma_is_a_reference_without_the_groups_own_nuclei() -> (
    None
):
    # one classifier finds half of the carcinoma of a group and 0.9 of the other carcinoma;
    # in slide 0 a tenth of the carcinoma lies in the group, in slide 1 nine tenths
    tissue: Tissue = {
        (slide, column, 0): {PATTERN_3: 100, STROMA: 20}
        for slide in range(2)
        for column in range(10)
    }
    n, cls = nuclei_of(tissue)
    on = rr.regions_of(config_of(), n, cls)
    columns = {0: [0], 1: list(range(9))}
    chosen = np.array(
        [region_at(on, n, slide, c, 0) for slide, cs in columns.items() for c in cs]
    )
    called = np.zeros(len(cls))
    for region in range(len(on.slide)):
        here = np.flatnonzero((on.of == region) & (n.y == 1))
        called[here[: 50 if region in chosen else 90]] = 1
    beside, W, slide = rr.beside_random(n, on, called), np.eye(2), on.slide[chosen]
    # beside the random placement the same classifier reads nine times as low in slide 0
    at_random = rr.over_regions(beside.found[chosen], on.cancer[chosen], slide, W)
    np.testing.assert_allclose(at_random[1:], [-0.36, -0.04])
    # beside the slide's other carcinoma it reads alike in both
    found, given, nuclei = rr.beside_rest(on, beside, chosen)
    np.testing.assert_allclose(rr.over_regions(found - given, nuclei, slide, W), -0.4)
    np.testing.assert_allclose(rr.over_regions(found, given, slide, W), 0.5 / 0.9)
    np.testing.assert_allclose(rr.over_regions(given, nuclei, slide, W), 0.9)


def test_carcinoma_that_a_slide_holds_in_the_group_alone_has_no_reference() -> None:
    # slide 0 holds pattern 4 in the group alone and pattern 3 also outside it; slide 1 holds
    # all of its carcinoma in the group
    tissue: Tissue = {
        (0, 0, 0): {PATTERN_3: 40, PATTERN_4: 60, STROMA: 20},
        (0, 1, 0): {PATTERN_3: 100, STROMA: 20},
        (1, 0, 0): {PATTERN_3: 80, STROMA: 20},
        (1, 1, 0): {STROMA: 50},
    }
    n, cls = nuclei_of(tissue)
    config = config_of("regions.classes=binary")
    called = ((n.y == 1) & (np.arange(len(cls)) % 3 == 0)).astype(np.float64)
    on = rr.regions_of(config, n, cls)
    first, second = region_at(on, n, 0, 0, 0), region_at(on, n, 1, 0, 0)
    chosen = np.array([first, second])
    found, given, nuclei = rr.beside_rest(on, rr.beside_random(n, on, called), chosen)
    np.testing.assert_array_equal(nuclei, [40, 0])
    assert found[1] == given[1] == 0
    outside = (n.slide == 0) & (cls == PATTERN_3) & (on.of != first)
    assert given[0] == pytest.approx(40 * called[outside].mean())
    assert found[0] == called[(on.of == first) & (cls == PATTERN_3)].sum()
    # with binary classes the patterns are one class, and all 100 nuclei have a reference
    on = rr.regions_of(config, n, rr.classes_of(config, n))
    found, given, nuclei = rr.beside_rest(on, rr.beside_random(n, on, called), chosen)
    np.testing.assert_array_equal(nuclei, [100, 0])
    outside = (n.slide == 0) & (n.y == 1) & (on.of != first)
    assert given[0] == pytest.approx(100 * called[outside].mean())
    assert found[0] == called[(on.of == first) & (n.y == 1)].sum()


def test_the_readings_beside_the_other_carcinoma_are_those_of_the_groups() -> None:
    config = config_of()
    read = readings_of(config, True)
    groups = {g for q, g in read if q == rr.BESIDE_FOUND}
    assert {g for q, g in read if q == rr.BESIDE_REST} == groups
    seen = 0
    for group in groups:
        beside, over = read[rr.BESIDE_REST, group], read[rr.OVER_REST, group]
        if not np.isfinite(over).all():
            continue
        rest = read[rr.RATE_REST, group]
        np.testing.assert_allclose(over, (rest + beside) / rest)
        seen += 1
    assert seen >= 2
    # a model that calls every nucleus finds what the other carcinoma gives
    n, cls = nuclei_of(gradient_tissue())
    on = rr.regions_of(config, n, cls)
    W = np.array([[1.0, 1.0], [2.0, 0.0], [0.0, 2.0]])
    everything = rr.beside_random(n, on, np.ones(len(cls)))
    for (quantity, _), value in rr.region_readings(config, on, everything, W).items():
        if quantity == rr.OVER_REST and np.isfinite(value).all():
            np.testing.assert_allclose(value, 1)
        if quantity == rr.BESIDE_REST and np.isfinite(value).all():
            np.testing.assert_allclose(value, 0, atol=1e-12)


@pytest.mark.parametrize(
    ("name", "rows"), [(NONE, 14), (SEEDS, 18), ("regions_by_reach_between", 4)]
)
def test_the_profile_configs_read_the_pull_on_five_rings(name: str, rows: int) -> None:
    child, base = config_of(name=f"{name}_profile"), config_of(name=f"{name}_binary")
    rings = rr.rings_of(child)
    assert list(rings)[:2] == list(rr.rings_of(base)) and len(rings) == 5
    steps = list(rings.values())
    assert steps == [(1, 1), (2, 2), (3, 3), (4, 4), (5, 6)]
    assert child.model_pairs == base.model_pairs
    assert child.regions.classes == rr.BINARY and child.regions.table_rate == 0.05
    assert child.metadata.run_name != base.metadata.run_name
    # rules on the pull alone: the groups by share are those of the last ring here
    stated = rr.rules_of(child)
    assert {r.quantity for r in stated} == {rr.pull_on(rr.SHARE)}
    assert {r.regions for r in stated} <= set(rings)
    assert all(list(r.at) == [rr.HALF, rr.TABLE] for r in stated)

    models = mp.models_named(child)
    of_model = {m: readings_of(child, m.endswith("dilation 85")) for m in models}
    assert {ring for _, ring in next(iter(of_model.values()))} >= set(rings)
    wheres = [rbt.STATED, rbt.NEGATIVE, rr.HALF, rr.TABLE]
    pairs = rr.pairs_and_trends(child, dict.fromkeys(wheres, of_model))
    rules = rr.rules_read(child, pairs, pairs.assign(seed=0))
    assert len(rules) == 2 * rows and set(rules["same_rate_on"]) == {rr.HALF, rr.TABLE}


def test_the_profile_of_the_control_reads_the_12_nearest_beside_either_reach() -> None:
    child = config_of(name="regions_by_reach_nearest_profile")
    control = config_of(name="model_pairs_nearest_12")

    def trained(config: DictConfig) -> list[tuple[str, dict]]:
        return [(str(m.arm), dict(m.arguments)) for m in config.model_pairs.models]

    assert trained(child) == trained(control)  # the three trainings of the control
    rings = rr.rings_of(child)
    assert list(rings.values()) == [(1, 1), (2, 2), (3, 3), (4, 4), (5, 6)]
    assert child.regions.classes == rr.BINARY and child.regions.table_rate == 0.05
    stated = rr.rules_of(child)
    assert {r.quantity for r in stated} == {rr.pull_on(rr.SHARE)}
    assert {r.regions for r in stated} <= set(rings)
    assert all(list(r.at) == [rr.HALF, rr.TABLE] for r in stated)
    kinds = rr.kinds_of(child)
    assert (
        {r.among for r in stated} == {"nearest", "fewer", "far"} <= set(kinds.values())
    )

    # the model with far neighbors follows its far surroundings, the two others do not
    models = mp.models_named(child)
    of_model = {m: readings_of(child, m.endswith("12 far")) for m in models}
    wheres = [rbt.STATED, rbt.NEGATIVE, rr.HALF, rr.TABLE]
    pairs = rr.pairs_and_trends(child, dict.fromkeys(wheres, of_model))
    rules = rr.rules_read(child, pairs, pairs.assign(seed=0))
    assert len(rules) == 2 * len(stated)
    assert set(rules["same_rate_on"]) == {rr.HALF, rr.TABLE}
    fewer = rules[rules["rule"].str.startswith("n2 ")]
    assert len(fewer) == 2 and (fewer["value"] == 0).all()  # the same model here
    assert (
        fewer["of"]
        .str.endswith("12 nearest against attention, outlines, 24 nearest")
        .all()
    )
    far = rr.named_by_regions(rules[rules["rule"].str.startswith("n3 ")])
    assert len(far) == 8
    assert (
        far["of"].str.endswith("12 far against attention, outlines, 12 nearest").all()
    )
    second = far[far["regions"] == "far surroundings"]
    assert (second["value"] > 0).all()


@pytest.mark.parametrize(
    ("name", "seeds", "rows"),
    [
        ("regions_by_reach_sage_profile", [0, 1, 2], 9),
        ("regions_by_reach_graph_profile", [0], 36),
    ],
)
def test_the_profiles_of_the_graph_networks_keep_the_rules_of_the_attention(
    name: str, seeds: list[int], rows: int
) -> None:
    child, parent = config_of(name=name), config_of(name=f"{SEEDS}_profile")
    assert child.regions == parent.regions  # rings, classes, rate and every rule
    assert list(child.reach_by_token.seeds) == seeds
    arms = {m.arm for m in child.model_pairs.models}
    assert not arms & {m.arm for m in parent.model_pairs.models}
    assert {p.kind for p in child.model_pairs.pairs} == {"reach"}
    assert child.metadata.run_name != parent.metadata.run_name

    models = mp.models_named(child)
    assert len(models) == 2 * len(child.model_pairs.pairs)
    of_model = {m: readings_of(child, m.endswith("dilation 85")) for m in models}
    wheres = [rbt.STATED, rbt.NEGATIVE, rr.HALF, rr.TABLE]
    pairs = rr.pairs_and_trends(child, dict.fromkeys(wheres, of_model))
    rules = rr.rules_read(child, pairs, pairs.assign(seed=0))
    assert len(rules) == 2 * rows and set(rules["same_rate_on"]) == {rr.HALF, rr.TABLE}
    # the model of the test follows its second ring at the longer reach, in every pair
    named = rr.named_by_regions(rules)
    moved = named[
        named["rule"].str.startswith("p3") & (named["regions"] == "far surroundings")
    ]
    assert (
        len(moved) == 2 * len(child.model_pairs.pairs) and (moved["value"] > 0.1).all()
    )
