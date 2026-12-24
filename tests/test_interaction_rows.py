"""Interaction of token and context: difference of the two changes, on both scales."""

import numpy as np
import pytest

from postprocessing.stats import interaction_rows, log_odds


def values(rows: list[dict], scale: str) -> dict[str, dict]:
    return {r["quantity"]: r for r in rows if r["scale"] == scale}


def test_interaction_is_the_difference_of_the_changes() -> None:
    rng = np.random.default_rng(0)
    base = {"a0": 0.6, "a1": 0.8, "b0": 0.55, "b1": 0.7}
    noise = np.r_[0.0, rng.normal(0, 0.01, 4000)]
    cells = {k: v + noise for k, v in base.items()}  # paired: the noise cancels
    rows = interaction_rows(cells, ["a0", "a1"], ["b0", "b1"], 0.95)
    r = values(rows, "AUROC")
    assert r["change along step"]["value"] == pytest.approx(0.2)
    assert r["interaction"]["value"] == pytest.approx(0.05)
    assert r["interaction"]["hi"] - r["interaction"]["lo"] < 1e-9
    logit = values(rows, "log odds of the AUROC")["interaction"]["value"]
    expected = log_odds(np.array([0.8, 0.6, 0.7, 0.55])) @ [1, -1, -1, 1]
    assert logit == pytest.approx(expected)


def test_a_step_from_none_starts_at_guessing() -> None:
    cells = {
        "a1": np.array([0.7, 0.6, 0.8]),
        "b0": np.full(3, 0.5),
        "b1": np.full(3, 0.6),
    }
    rows = interaction_rows(cells, [None, "a1"], ["b0", "b1"], 0.95)
    r = values(rows, "AUROC")
    assert r["change along step"]["value"] == pytest.approx(0.2)
    assert r["interaction"]["value"] == pytest.approx(0.1)
    assert rows[0]["step"] == "None to a1"
