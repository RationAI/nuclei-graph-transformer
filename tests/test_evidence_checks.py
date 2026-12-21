"""AUROC split by negative population and the within-piece ranking (context paper)."""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import postprocessing.context_paper.accuracy_ranking as ar
import postprocessing.context_paper.negative_split as ns


def test_pooled_auroc_is_the_weighted_mean_of_the_populations() -> None:
    rng = np.random.default_rng(0)
    n = 3000
    y = rng.integers(0, 2, n)
    cls = np.where(y == 1, 3, rng.choice([0, 1, 2], n))
    z = y * 1.0 + rng.normal(size=n) + (cls == 2) * 0.7
    z[:50] = 0.0  # ties
    pops = ns.populations(y, cls, 2)
    a = ns.auroc_by_population(z, pops)
    assert np.isclose(a["all"], roc_auc_score(y, z))
    sel = pops["carcinoma"] | pops["benign_epithelium"]
    assert np.isclose(a["benign_epithelium"], roc_auc_score(y[sel], z[sel]))
    w = pops["other_negatives"].sum() / pops["all"].sum()
    assert np.isclose(
        a["all"], (1 - w) * a["benign_epithelium"] + w * a["other_negatives"]
    )


def test_gain_split_parts_add_up() -> None:
    a = {"all": 0.80, "benign_epithelium": 0.60, "other_negatives": 0.85}
    b = {"all": 0.84, "benign_epithelium": 0.60, "other_negatives": 0.90}
    g = ns.split_gain(a, b, 0.8)
    assert np.isclose(g["share_from_other_negatives"], 0.8 * 0.05 / 0.04)
    assert np.isclose(g["part_from_benign_epithelium"], 0.0)
    assert np.isclose(g["identity_error"], 0.04 - 0.04)


def test_crop_pairs_count_concordant_pairs_within_crops() -> None:
    p = pd.DataFrame(
        {
            "crop_id": [0, 0, 0, 0, 1, 1, 1],
            "row": [0, 0, 0, 0, 1, 1, 1],
            "group": ["a", "a", "b", "c", "a", "b", "b"],
            "z": [3.0, 1.0, 2.0, 9.0, 0.5, 0.5, 1.0],
        }
    )
    g = ar.crop_pairs(p, "a", "b", "z").sort_index()
    # crop 0: a=3 beats b=2, a=1 does not; crop 1: a=0.5 ties b=0.5 (half), loses to 1.0
    assert g["pairs"].tolist() == [2, 2]
    assert np.allclose(g["conc"].to_numpy(), [1.0, 0.5])
    W = np.array([[1.0, 0.0], [0.0, 2.0]])
    auc, reps = ar.pooled_auc(g, W, 2)
    assert np.isclose(auc, 1.5 / 4)
    assert np.allclose(reps, [0.5, 0.25])
