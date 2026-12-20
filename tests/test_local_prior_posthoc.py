"""Context paper P1: the neighbour prior of postprocessing.context_paper.local_prior_posthoc."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from nuclei_graph.data.foci import nucleus_keys
from postprocessing.context_paper.local_prior_posthoc import (
    auroc,
    prior_logit,
    slide_prior,
)


def test_slide_prior_matches_brute_force(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    n = 500
    ids = [f"{i:064x}" for i in rng.permutation(10**6)[:n]]
    xy_px = rng.uniform(0, 1000, (n, 2))
    xy_px[1] = xy_px[0]  # a duplicate centroid counts as a neighbour
    path = tmp_path / "nuclei.parquet"
    pd.DataFrame({"id": ids, "centroid": list(xy_px)}).to_parquet(path)
    keys = nucleus_keys(np.asarray(ids))
    order = np.argsort(keys, kind="stable")
    p = rng.uniform(size=(n, 3))
    y = rng.integers(0, 2, n).astype(np.int8)
    mpp = (0.5, 0.5)
    got = slide_prior(
        {
            "path": str(path),
            "mpp_x": mpp[0],
            "mpp_y": mpp[1],
            "keys": keys[order],
            "p": p,
            "y": y,
            "radius": 60.0,
            "chunk": 97,
        }
    )
    xy = xy_px[order] * np.array(mpp)
    d = np.linalg.norm(xy[:, None] - xy[None], axis=-1)
    near = (d <= 60.0) & ~np.eye(n, dtype=bool)
    assert np.array_equal(got["count"], near.sum(1))
    assert np.allclose(got["sum_p"], near.astype(float) @ p)
    assert np.allclose(got["sum_y"], near.astype(float) @ y)
    assert got["count"].min() >= 0 and (got["count"] > 0).any()


def test_prior_logit_smoothing() -> None:
    prior = {"sum_p": np.array([[0.0], [3.0], [0.0]]), "count": np.array([0, 3, 4])}
    z = prior_logit(prior, 0, 0.2, 1.0, 16.0)
    assert np.isclose(z[0], np.log(0.2 / 0.8))  # no neighbours: the mean
    assert np.isclose(z[1], np.log(0.8 / 0.2))  # (3 + 0.2) / 4
    assert np.isclose(z[2], np.log(0.04 / 0.96))  # 0.2 / 5


def test_auroc_ties() -> None:
    rng = np.random.default_rng(1)
    pos, neg = (
        rng.integers(0, 5, 50).astype(float),
        rng.integers(0, 5, 70).astype(float),
    )
    y = np.r_[np.ones(50), np.zeros(70)]
    assert np.isclose(auroc(pos, neg), roc_auc_score(y, np.r_[pos, neg]))
