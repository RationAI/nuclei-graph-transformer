"""The rules at an equal gain and on close nuclei (postprocessing.context_paper.equal_gain)."""

import numpy as np
import pandas as pd
import pytest
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig

import nuclei_graph.__main__  # noqa: F401  (the resolvers of the training configs)
import postprocessing.context_paper.equal_gain as eg
import postprocessing.context_paper.reach_by_token as rbt
from postprocessing.common import REPO


@pytest.fixture(scope="module", params=["", "_sage", "_mpnn", "_recipients"])
def config(request: pytest.FixtureRequest) -> DictConfig:
    with initialize_config_dir(str(REPO / "configs"), version_base=None):
        return compose(
            "postprocessing",
            [f"+postprocessing=context_paper/equal_gain{request.param}"],
        )


def parts(n: int = 500) -> eg.Parts:
    rng = np.random.default_rng(0)
    return eg.Parts(
        *rng.normal(0, 2, (3, n)), gate=rng.uniform(0, 1, n), slide=rng.normal(0, 2, n)
    )


@pytest.mark.parametrize("rule", eg.RULES)
def test_a_rule_starts_at_the_short_reach(rule: str) -> None:
    x = parts()
    np.testing.assert_allclose(eg.joined(rule, x, 0.0), x.near, atol=1e-6)
    assert np.abs(eg.joined(rule, x, 0.5) - x.near).max() > 0.1


def test_the_average_ends_at_the_long_reach() -> None:
    x = parts()
    np.testing.assert_allclose(eg.joined(eg.AVERAGE, x, 1.0), x.far)


def test_the_pairs_are_close_and_of_both_classes() -> None:
    rng = np.random.default_rng(1)
    xy, y = rng.uniform(0, 1000, (3000, 2)), rng.integers(0, 2, 3000)
    far = np.flatnonzero(y == 1)[:5]
    xy[far] += 5000  # carcinoma without a benign nucleus close by
    found = eg.slide_pairs(
        xy, np.flatnonzero(y == 1), np.flatnonzero(y == 0), 50.0, 200, rng
    )
    assert found.shape == (200, 2) and len(np.unique(found[:, 0])) == 200
    assert (y[found] == [1, 0]).all()
    assert np.hypot(*(xy[found[:, 0]] - xy[found[:, 1]]).T).max() <= 50
    assert not np.isin(found[:, 0], far).any()
    assert eg.slide_pairs(xy, far, np.empty(0, int), 50.0, 9, rng).shape == (0, 2)


def test_the_pairs_put_right_and_wrong_by_hand() -> None:
    # slide 0: right stays, right is broken, wrong is mended; slide 1: wrong stays
    pairs = eg.Pairs(
        np.array([0, 1, 2, 6]), np.array([3, 4, 5, 7]), np.array([0, 0, 0, 1])
    )
    own = np.array([1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0])
    z = np.array([1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0])
    W = np.array([[2.0, 0.0], [1.0, 1.0]])
    read = {k: v for (k, _), v in eg.pair_readings({"all": pairs}, own, z, W).items()}
    np.testing.assert_allclose(
        read["close pairs put right, all"], [1 / 6, 1 / 3, 1 / 6]
    )
    np.testing.assert_allclose(
        read["close pairs put wrong, all"], [1 / 6, 1 / 3, 1 / 6]
    )
    np.testing.assert_allclose(read["close pairs, net benefit, all"], 0, atol=1e-12)
    np.testing.assert_allclose(
        read["close pairs in the right order, all"], [1 / 3, 2 / 3, 1 / 3]
    )


def test_the_readings_at_an_equal_gain() -> None:
    gain = np.array(
        [[0.5, 0.5, 0.5, 0.5], [0.6, 0.7, 0.45, 0.52], [0.8, 0.6, 0.55, 0.53]]
    )
    key, cost = (eg.GAIN, rbt.UNTOUCHED), ("cost", rbt.UNTOUCHED)
    reads = [{key: g, cost: np.full(4, 10.0 * i)} for i, g in enumerate(gain)]
    # between the strengths, before the first one, from the second one on, never
    out = eg.at_gain(reads, np.array([0.2, 0.1, 0.05, 0.2]))
    np.testing.assert_allclose(out[key], [0.7, 0.6, 0.55, np.nan])
    np.testing.assert_allclose(out[cost], [15, 5, 20, np.nan])
    # nothing to gain: the short reach
    np.testing.assert_allclose(eg.at_gain(reads, np.full(4, -0.1))[cost], 0)


def test_no_verdict_where_the_gain_is_not_reached() -> None:
    rules = pd.DataFrame(
        {"value": [0.1, np.nan], "read": "holds", "over_seeds": "holds"}
    )
    read = eg.without_unreached(rules)
    assert read["read"].tolist() == ["holds", eg.NOT_REACHED]
    assert read["over_seeds"].tolist() == ["holds", eg.NOT_REACHED]


def test_every_rule_names_a_pair_and_a_reading(config: DictConfig) -> None:
    named = eg.pairs_of(config)
    assert len(named) == len(set(named)), "a pair is read twice"
    pairs = {f"{a} against {b}" for a, b in named}
    assert {str(r.of) for r in config.reach_by_token.rules} <= pairs
    for r in config.equal_gain.rules:
        strengths = [float(s) for s in r.strengths]
        assert strengths == sorted(set(strengths)) and strengths[0] > 0
        assert str(r.rule) in eg.RULES
        assert str(r.get("recipients", eg.EVERYONE)) in eg.RECIPIENTS


def test_another_seed_is_read_only_where_there_is_one(config: DictConfig) -> None:
    seeds = list(config.reach_by_token.seeds)
    labels = [m.label for m in eg.models_of(config)]
    assert (eg.OTHER_SEED in labels) == (len(seeds) > 1)


def test_a_slide_shift_keeps_the_order_inside_a_slide() -> None:
    slide = np.array([3, 3, 3, 7, 7])
    z = np.array([-40.0, 0.0, 40.0, -40.0, -40.0])
    term = eg.slide_term(slide, z, 1e-4)
    # mean called probability one half and the clip
    low = np.log(1e-4 / (1 - 1e-4))
    np.testing.assert_allclose(term, [-low / 2] * 3 + [low / 2] * 2)


def test_the_recipients_by_hand() -> None:
    # one slide: carcinoma, benign epithelium, stroma near, stroma far; one without carcinoma
    slide, y = np.array([0, 0, 0, 0, 1]), np.array([1, 0, 0, 0, 0])
    xy = np.array([[0, 0], [10, 0], [0, 90], [0, 110], [0, 0]], float)
    near = eg.near_carcinoma(slide, xy, y, 100.0)
    assert near.tolist() == [True, True, True, False, False]
    of = eg.recipients_of(y, np.array([0, 1, 0, 0, 0], bool), near)
    assert set(of) == set(eg.RECIPIENTS) and of[eg.EVERYONE].all()
    assert of[eg.ON_EPITHELIUM].tolist() == [True, True, False, False, False]
    assert of[eg.ON_OTHERS].tolist() == [False, False, True, True, True]
    assert of[eg.NOT_NEAR].tolist() == [True, True, False, True, True]
