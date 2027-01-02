"""A gate that learns where the surroundings help."""

import numpy as np
import pytest
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig, OmegaConf
from scipy.special import expit
from sklearn.metrics import roc_auc_score

import nuclei_graph.__main__  # noqa: F401  (the resolvers of the training configs)
import postprocessing.context_paper.benefit_gate as bg
import postprocessing.context_paper.explicit_surroundings as ex
from postprocessing.common import REPO
from postprocessing.context_paper.stored_scores import Scores


@pytest.fixture
def config() -> DictConfig:
    with initialize_config_dir(str(REPO / "configs"), version_base=None):
        config = compose(
            "postprocessing", ["+postprocessing=context_paper/benefit_gate"]
        )
    for gate in config.explicit_surroundings.gates:
        gate.trees.min_samples_leaf = 20
        gate.trees.max_iter = 30
    return config


def scores(seed: int = 0, slides: int = 20, each: int = 300) -> dict:
    """Nuclei whose long reach is right where `seen` is high and wrong where it is low."""
    rng = np.random.default_rng(seed)
    n = slides * each
    y, seen = rng.integers(0, 2, n), rng.uniform(-1, 1, n)
    near = (2 * y - 1) * 0.5 + rng.normal(0, 1, n)
    far = (2 * y - 1) * 2 * np.sign(seen) + rng.normal(0, 0.5, n)
    on = bg.Labeled(np.repeat(np.arange(slides), each), y, rng.uniform(0, 1, n))
    return {"near": near, "far": far, "around": seen[:, None], "on": on}


def test_what_is_seen_against_all_distances(config: DictConfig) -> None:
    rule = config.explicit_surroundings.gates[0]
    rng = np.random.default_rng(3)
    xy = np.floor(rng.uniform(0, 70, (250, 2))) * 10  # the corners of the cells
    slide, z = np.repeat([0, 1], [150, 100]), rng.normal(0, 2, 250)
    got = bg.calls_around(config, rule, slide, xy, z)
    d = np.hypot(*(xy[:, None] - xy[None]).transpose(2, 0, 1))
    d[slide[:, None] != slide[None]] = np.inf
    other, p = ~np.eye(250, dtype=bool), expit(z)

    def odds(use: np.ndarray) -> np.ndarray:
        mean = (use @ p + 0.5 * 0.3) / (use.sum(1) + 0.5)
        return np.log(mean / (1 - mean))

    expected = [
        odds(d <= 30),
        odds(d <= 50),
        odds((d <= 50) & other),
        odds((d <= 200) & (d > 50)),
        odds((d <= 450) & (d > 200)),
        odds((d <= 450) & other),
        ((d <= 50) & other).sum(1),
        ((d <= 200) & other).sum(1),
    ]
    assert got == pytest.approx(np.column_stack(expected), abs=1e-6)


def test_the_benefit_is_the_loss_that_is_saved() -> None:
    near, far, y = np.array([1.0, 1.0, -2.0]), np.array([3.0, -1.0, 2.0]), [1, 1, 0]
    loss = [
        -np.log(expit(z) * y + (1 - expit(z)) * (1 - np.array(y))) for z in (near, far)
    ]
    assert bg.benefit(near, far, np.array(y)) == pytest.approx(loss[0] - loss[1])


def test_every_situation_of_a_class_weighs_alike(config: DictConfig) -> None:
    rule = config.explicit_surroundings.gates[0]
    y = np.array([1, 1, 1, 0, 0, 1])
    share = np.array([0.0, np.nan, 0.9, 0.3, 0.7, 0.05])
    assert bg.situation_weights(rule, y, share).tolist() == [0.5, 0.5, 1, 1, 1, 1]


def test_the_gate_opens_where_the_far_score_is_right(config: DictConfig) -> None:
    rule, s, new = config.explicit_surroundings.gates[0], scores(), scores(1)
    for around, lowest in ((True, 0.95), (False, 0.0)):
        seen = [d["around"] if around else None for d in (s, new)]
        own, gate = bg.fitted_gate(rule, s["near"], s["far"], seen[0], s["on"])
        other = gate(new["near"], new["far"], seen[1])
        for d, g in ((s, own), (new, other)):
            right = bg.benefit(d["near"], d["far"], d["on"].y) > 0
            assert ((g >= 0) & (g <= 1)).all()
            assert roc_auc_score(right, g) > lowest
    assert gate(np.empty(0), np.empty(0), None).shape == (0,)


def test_a_half_is_joined_without_its_own_labels(config: DictConfig) -> None:
    rule, s = config.explicit_surroundings.gates[0], scores()
    args = (rule, s["near"], s["far"], s["around"])
    before, _ = bg.fitted_gate(*args, s["on"])
    half = np.random.default_rng(int(rule.seed)).permutation(20)[s["on"].slide] % 2
    y = np.where(half == 0, 1 - s["on"].y, s["on"].y)
    after, _ = bg.fitted_gate(*args, s["on"]._replace(y=y))
    assert after[half == 0] == pytest.approx(before[half == 0])
    assert np.abs(after - before)[half == 1].max() > 0.1


def test_nuclei_without_a_label_are_joined_and_not_fitted_on(
    config: DictConfig,
) -> None:
    rule, s = config.explicit_surroundings.gates[0], scores()
    on, far = s["on"], s["far"].copy()
    y = on.y.copy()
    y[::5] = -1
    got, _ = bg.fitted_gate(rule, s["near"], far, s["around"], on._replace(y=y))
    far[::5] += 3
    moved, _ = bg.fitted_gate(rule, s["near"], far, s["around"], on._replace(y=y))
    keep = np.arange(len(y)) % 5 > 0
    assert moved[keep] == pytest.approx(got[keep])
    assert np.isfinite(got).all()


@pytest.mark.parametrize("split", ["validation", "test"])
def test_the_gates_are_read_beside_the_other_models(
    config: DictConfig, split: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    s = scores(slides=6, each=200)
    slide, y = s["on"].slide, s["on"].y.astype(np.int8)
    xy = np.random.default_rng(5).uniform(0, 900, (len(y), 2))
    monkeypatch.setattr(ex, "calibrated", lambda _, x: (x, 1.0, 0.0))
    val = {"data": {"y": y}, "g": {"benign_epi": y == 0}}
    on = type("On", (), {"nuclei": type("N", (), {"slide": slide, "xy": xy})()})()
    own = OmegaConf.merge(config, {"explicit_surroundings": {"split": split}})
    short, long = (Scores(z, ex.NO_PIECES, z) for z in (s["near"], s["far"]))
    got = ex.scores_of(own, val, (slide, xy), on, short, long)  # type: ignore[arg-type]
    named = {str(p[k]) for p in own.explicit_surroundings.pairs for k in p}
    assert named == set(got)
    for gate in own.explicit_surroundings.gates:
        z = got[str(gate.label)]
        low, high = np.sort([s["near"], s["far"]], axis=0)
        for joined in (z.validation, z.untouched):
            assert ((joined >= low - 1e-9) & (joined <= high + 1e-9)).all()
        # the slides of the validation split are the ones a gate was fitted on
        same = z.untouched == pytest.approx(z.validation)
        assert same == (split == "validation") and not len(z.pieces)
