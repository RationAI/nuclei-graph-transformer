"""Context paper A1 and A3: the coupling tables and the burden directions."""

import numpy as np
import pandas as pd
import pytest
import torch
from omegaconf import OmegaConf
from scipy.stats import rankdata, spearmanr

import postprocessing.context_paper.burden_direction as bd
import postprocessing.context_paper.coupling_table as ct
import postprocessing.context_paper.local_prior_posthoc as lp


def partial(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> float:
    """Partial Spearman of x and y given z, from the residuals of the ranks on those of z."""
    rx, ry, rz = (rankdata(v) - (len(v) + 1) / 2 for v in (x, y, z))
    ex, ey = rx - rz * (rx @ rz) / (rz @ rz), ry - rz * (ry @ rz) / (rz @ rz)
    return float(ex @ ey / np.sqrt((ex @ ex) * (ey @ ey)))


def test_rank_correlations_match_direct_computation() -> None:
    rng = np.random.default_rng(0)
    n, n_slides = 4000, 7
    slide = np.sort(rng.integers(0, n_slides, n))
    control = rng.normal(size=n)
    share = 0.6 * control + rng.normal(size=n)
    zs = [share + 0.8 * control + rng.normal(size=n) for _ in range(2)]
    once = np.ones((1, n_slides))
    res = ct.rank_correlations(zs, share, control, slide, once)
    for k, z in enumerate(zs):
        assert res["spearman"][0][k] == pytest.approx(spearmanr(z, share)[0])
        assert res["partial_log_area"][0][k] == pytest.approx(
            partial(z, share, control)
        )
    # every slide once: the resample is the sample
    assert res["spearman"][1][0] == pytest.approx(res["spearman"][0].mean())
    # a resample of one slide: the correlation of that slide's ranks within the subset
    only = np.zeros((1, n_slides))
    only[0, 3] = 1
    res = ct.rank_correlations(zs[:1], share, None, slide, only)
    m = slide == 3
    expected = np.corrcoef(rankdata(zs[0])[m], rankdata(share)[m])[0, 1]
    assert res["spearman"][1][0] == pytest.approx(expected)
    assert np.isnan(res["partial_log_area"][0]).all()


def test_coupling_tables(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(1)
    n, n_slides = 3000, 6
    slide = np.sort(rng.integers(0, n_slides, n)).astype(np.int16)
    share = rng.uniform(size=n)
    logits = {
        "a": [share + rng.normal(size=n) for _ in range(3)],
        "b": [0.2 * share + rng.normal(size=n) for _ in range(3)],
    }
    weights = rng.multinomial(n_slides, np.full(n_slides, 1 / n_slides), 50)
    monkeypatch.setattr(ct, "load_resamples", lambda *_: weights.astype(float))
    config = OmegaConf.create(
        {
            "bootstrap": {"resamples": "", "resamples_seed": 0, "ci_level": 0.95},
            "coupling": {
                "comparisons": [
                    {
                        "name": "a_vs_b",
                        "label": "a minus b",
                        "weights": {"a": 1, "b": -1},
                    }
                ]
            },
        }
    )
    test = {
        "data": {"slide": slide, "slides": pd.DataFrame({"slide_id": range(n_slides)})},
        "ix": {"positive_slides": np.ones(n_slides, bool)},
    }
    subs = [
        {
            "subset": "carcinoma",
            "radius": "200 um",
            "idx": np.arange(n),
            "share": share,
            "control": rng.normal(size=n),
        }
    ]
    tables = ct.coupling_tables(config, test, logits, subs)
    curve = tables["coupling_radius_curve"].set_index("configuration")
    diff = tables["coupling_differences"].iloc[0]
    assert len(tables["coupling_radius_curve_per_seed"]) == 2 * 3 * len(ct.STATS)
    assert curve.loc["a", "spearman"] > curve.loc["b", "spearman"]
    assert diff["spearman"] == pytest.approx(
        curve.loc["a", "spearman"] - curve.loc["b", "spearman"]
    )
    assert diff["spearman_lo"] < diff["spearman"] < diff["spearman_hi"]


def test_burden_directions_remove_the_linear_signal() -> None:
    g = torch.Generator().manual_seed(0)
    n, d = 6000, 12
    x = torch.randn(n, d, generator=g, dtype=torch.float64)
    y = (torch.rand(n, generator=g) < 0.4).numpy().astype(np.int8)
    x[torch.as_tensor(y == 1)] += 2.0  # a class offset that is not the burden
    w = torch.randn(d, generator=g, dtype=torch.float64)
    z = x @ w + 0.1 * torch.randn(n, generator=g, dtype=torch.float64)
    u = bd.directions(x, z, y, 3, 1e-4)
    assert torch.allclose(u.T @ u, torch.eye(3, dtype=torch.float64), atol=1e-8)
    xc, zc = bd.class_centered(x, z, y)
    before = bd.r2(zc, xc @ bd.ridge(xc, zc, 1e-4))
    xp = xc - (xc @ u[:, :1]) @ u[:, :1].T
    after = bd.r2(zc, xp @ bd.ridge(xp, zc, 1e-4))
    assert before > 0.99
    assert after < 0.01


def test_burden_summary_is_the_difference_to_no_removal() -> None:
    rng = np.random.default_rng(2)
    rows = [
        {"configuration": c, "seed": s, "variant": v}
        | {m: rng.random() for m in lp.METRICS}
        for c in ("shape", "texture")
        for s in (1, 2, 3)
        for v in ("k0", "burden_k1", "random_k1")
    ]
    mets = pd.DataFrame(rows)
    out = bd.summarize(mets).set_index(["configuration", "variant"])
    assert np.allclose(out.xs("k0", level="variant").filter(like="delta_"), 0)
    pick = lambda v: mets[(mets.configuration == "shape") & (mets.variant == v)]
    expected = pick("burden_k1")["M2"].to_numpy() - pick("k0")["M2"].to_numpy()
    assert out.loc[("shape", "burden_k1"), "delta_M2"] == pytest.approx(expected.mean())
    assert out.loc[("shape", "burden_k1"), "M2_std"] == pytest.approx(
        pick("burden_k1")["M2"].std()
    )
