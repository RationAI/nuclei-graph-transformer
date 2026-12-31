"""The same-surroundings AUROC of a list of models against direct counts."""

import numpy as np
import pytest
from omegaconf import OmegaConf

import postprocessing.context_paper.environment_auroc as em
import postprocessing.context_paper.same_surroundings as ss
import postprocessing.context_paper.separation_by_distance as sbd
from postprocessing.transplants.context_transplant import shares_within


def test_shares_leave_the_nucleus_itself_out() -> None:
    xy = np.array([[0.0, 0], [3, 0], [0, 4], [100, 0], [0, 0], [1, 0]])
    y, slide = np.array([1, 1, 0, 1, 0, 1]), np.array([0, 0, 0, 0, 1, 1])
    share, others = shares_within(xy, y, slide, [4.0, 200.0], "cpu")
    assert others[:, 0].tolist() == [2, 1, 1, 0, 1, 1]
    assert np.allclose(share[:, 0], [0.5, 1, 1, np.nan, 1, 0], equal_nan=True)
    assert np.allclose(share[:4, 1], [2 / 3, 2 / 3, 1, 2 / 3])


def test_values_differences_interactions_and_patients() -> None:
    rng = np.random.default_rng(0)
    N, slides = 4000, 6
    slide = np.sort(rng.integers(0, slides, N))
    y = rng.integers(0, 2, N).astype(np.int8)
    share = rng.integers(0, 4, N) / 4 + 0.005  # four occupied bins
    scores = {
        "a": 1.0 * y + 2.0 * share + rng.normal(size=N),
        "b": 0.4 * y + 5.0 * share + rng.normal(size=N),
    }
    weights = rng.multinomial(slides, np.ones(slides) / slides, 200).astype(float)
    large = (y == 1) & (rng.random(N) < 0.8)
    n = sbd.Nuclei(
        [],
        slide,
        slide,
        y >= 0,
        np.zeros((N, 2)),
        y,
        {"benign": y == 0},
        weights,
        [],
        {"large": large},
    )
    config = OmegaConf.create(
        {
            "same_surroundings": {"bins": 100, "score_bins": 1024},
            "separation": {
                "ci_level": 0.95,
                "comparisons": [{"kind": "token", "model": "a", "reference": "b"}],
                "interactions": [
                    {"name": "x", "step": ["b", "a"], "against": [None, "b"]}
                ],
            },
        }
    )
    one_hot = np.array([[1.0, 1, 1, 0, 0, 0], [0, 0, 0, 1, 1, 1]])
    trainings = {"a": [scores["a"] + 0.3 * rng.normal(size=N) for _ in range(3)]}
    trainings["b"] = [scores["b"]]
    table, single, of_seeds = ss.tables(
        config, n, {450.0: share}, scores, (["P1", "P2"], one_hot), trainings
    )
    assert set(table["name"]) == {"a", "b", "a - b", "x", em.SHARE_SCORE}
    s = of_seeds[
        (of_seeds["scale"] == "AUROC") & (of_seeds["positives"] == sbd.ALL_CARCINOMA)
    ].set_index("name")["value"]
    alone = [s[f"a, training {k}"] for k in range(3)]
    assert s["a"] == pytest.approx(np.mean(alone)) and len(set(alone)) == 3
    assert s["b"] == pytest.approx(s["b, training 0"])
    assert s["a - b"] == pytest.approx(s["a"] - s["b"])
    assert set(of_seeds["kind"]) == {"training", "model", "token", "interaction"}

    def direct(p: np.ndarray, use: np.ndarray) -> float:
        wins = pairs = 0.0
        for s in np.unique(share):
            x1, x0 = (p[use & (share == s) & (y == c)] for c in (1, 0))
            wins += (x1[:, None] > x0).sum()
            pairs += len(x1) * len(x0)
        return wins / pairs

    assert table["positives"].unique().tolist() == ["large", sbd.ALL_CARCINOMA]
    part = table[(table["scale"] == "AUROC") & (table["positives"] == "large")]
    of_large = direct(scores["a"], large | (y == 0))
    assert part.set_index("name").loc["a", "value"] == pytest.approx(of_large, abs=2e-3)
    table = table[table["positives"] == sbd.ALL_CARCINOMA]
    single = single[single["positives"] == sbd.ALL_CARCINOMA]
    t = table[table["scale"] == "AUROC"].set_index("name")
    everyone = np.ones(N, bool)
    a, b = (direct(scores[k], everyone) for k in "ab")
    assert t.loc["a", "value"] == pytest.approx(a, abs=2e-3)
    assert t.loc["a - b", "value"] == pytest.approx(a - b, abs=3e-3)
    assert t.loc["x", "value"] == pytest.approx((a - b) - (b - 0.5), abs=5e-3)
    assert (t["lo"] <= t["value"]).all() and (t["value"] <= t["hi"]).all()
    assert t.loc["surroundings share as the score", "value"] == pytest.approx(0.5)
    p = single[(single["scale"] == "AUROC") & (single["name"] == "a")]
    assert p["patient"].tolist() == ["P1", "P2"]
    assert p["value"].iloc[1] == pytest.approx(direct(scores["a"], slide > 2), abs=2e-3)
