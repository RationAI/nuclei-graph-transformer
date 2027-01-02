"""Known remedies that join two stored models nucleus by nucleus."""

import numpy as np
import pytest
from omegaconf import OmegaConf
from scipy.special import expit

from postprocessing.context_paper import gated_reaches as gated


GRID = OmegaConf.create({"a": [0.5, 2], "t": [-1, 1]})
LEARNED = OmegaConf.create(
    {"rule": "learned gate", "seed": 0, "per_class": 4000, "hidden": 8, "steps": 100}
)


def views(seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The near view is right where it is sure, the far view where the near one is not."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, 8000).astype(np.float64)
    sure = rng.random(8000) < 0.5
    right = 2 * y - 1
    near = np.where(sure, 4 * right, rng.normal(0, 0.3, 8000))
    far = np.where(sure, -2 * right, 3 * right)
    return near, far, y


def test_the_gates_on_the_local_score() -> None:
    near, far = np.array([-2.0, 2, 2]), np.array([3.0, 3, -3])
    assert gated.hard_gate(near, far, 0.5, 0) == pytest.approx([-2, 3.5, 2])
    soft = gated.soft_gate(near, far, 0.5, 0)
    assert soft == pytest.approx([-2, 3.5, 0.5], abs=1e-3)


def test_the_bound_holds_for_any_far_view() -> None:
    near = np.linspace(-6, 6, 25)
    p = expit(near)
    up, down = (
        expit(gated.smooth_bound(near, np.full(25, s * 50.0), 1)) for s in (1, -1)
    )
    assert up == pytest.approx(p * (2 - p))
    assert down == pytest.approx(p**2)
    assert gated.smooth_bound(near, np.zeros(25), 1) == pytest.approx(near)


def test_a_sure_call_keeps_its_score() -> None:
    got = gated.confidence_gate(np.array([9.0, 0.0]), np.array([-3.0, -3.0]))
    assert got[0] > 5
    assert got[1] == pytest.approx(-3)


def test_the_member_with_the_lowest_loss() -> None:
    near, far, y = views()
    member = gated.chosen(gated.soft_gate, GRID, near, far, y)
    losses = {
        (a, t): gated.balanced_loss(gated.soft_gate(near, far, a, t), y)
        for a in GRID.a
        for t in GRID.t
    }
    assert losses[member["a"], member["t"]] == min(losses.values())


def test_the_learned_gate_trusts_the_better_view() -> None:
    near, far, y = views()
    rule, share = gated.fitted_rule(LEARNED, near, far, y)
    joined = rule(near, far)
    worst = min(gated.balanced_loss(z, y) for z in (near, far))
    assert gated.balanced_loss(joined, y) < 0.3 * worst
    assert 0.3 < share["mean_share_of_the_long_reach"] < 0.7
    assert np.array_equal(
        joined, gated.fitted_rule(LEARNED, near, far, y)[0](near, far)
    )
    assert not len(rule(np.empty(0), np.empty(0)))
    between = np.sort(np.c_[near, far], 1)
    assert (joined >= between[:, 0] - 1e-6).all()
    assert (joined <= between[:, 1] + 1e-6).all()
