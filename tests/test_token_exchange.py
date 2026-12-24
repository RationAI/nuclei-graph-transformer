"""The crops with exchanged tokens and the division of their effects (context paper)."""

import numpy as np
import pandas as pd

import postprocessing.context_paper.token_exchange as te


def test_only_the_wanted_tokens_change() -> None:
    piece = np.array([1, 2, 3])
    tumour, benign = np.arange(100, 110), np.arange(200, 206)
    crops = {
        te.TUMOUR: (np.r_[piece, tumour], np.arange(13) < 3),
        te.BENIGN: (np.r_[benign, piece], np.arange(9) >= 6),
    }
    pools = {te.TUMOUR: tumour[:2], te.BENIGN: benign[:4]}
    for name, cell in te.CELLS.items():
        gid, target = crops[cell[0]]
        token = te.exchanged_tokens(np.random.default_rng(0), crops, pools, cell)
        assert len(token) == len(gid), name
        for members, source, pool in (
            (~target, cell[1], {k: v[0][~v[1]] for k, v in crops.items()}),
            (target, cell[2], pools),
        ):
            if source == "own":
                assert np.array_equal(token[members], gid[members]), name
                continue
            drawn = token[members]
            assert np.isin(drawn, pool[source]).all(), name
            uses = np.bincount(drawn, minlength=300)[pool[source]]  # evenly drawn
            assert uses.max() - uses.min() <= 1, name


def test_effects_of_an_additive_model() -> None:
    # logit = 2 x (tumour arrangement) + 3 x (tumour tokens around) + 1 x (own tumour tokens)
    def logit(cell: tuple[str, str, str]) -> float:
        arrangement, around, piece = cell
        around = arrangement if around == "own" else around
        own = te.TUMOUR if piece == "own" else piece
        return (
            2.0 * (arrangement == te.TUMOUR)
            + 3.0 * (around == te.TUMOUR)
            + (own == te.TUMOUR)
        )

    values = np.array([[logit(c) for c in te.CELLS.values()]] * 4)
    means = te.cell_means(values, np.random.default_rng(0).integers(0, 3, (20, 4)) + 1)
    effects = te.contrasts(means)
    for quantity, expected in {
        "surroundings: total effect": 5.0,
        "surroundings: effect of the tokens": 3.0,
        "surroundings: effect of the arrangement": 2.0,
        "surroundings: share of the tokens": 0.6,
        "surroundings: interaction": 0.0,
        "cost of the random order in tumour": 0.0,
        "cost of the random order in benign tissue": 0.0,
        "piece: effect of its own tokens": 1.0,
        "piece: effect of the surroundings": 5.0,
        "piece: share of its own tokens": 1 / 6,
    }.items():
        np.testing.assert_allclose(effects[quantity], expected, atol=1e-12)


def test_cells_are_read_per_piece() -> None:
    names = list(te.CELLS)
    meta = pd.DataFrame(
        {
            "crop_id": np.arange(2 * len(names)),
            "unit": np.repeat([7, 9], len(names)),
            "cell": names * 2,
        }
    )
    logits = pd.DataFrame(
        {
            "crop_id": np.repeat(meta["crop_id"], 2),
            "gid": 0,
            "z_model": np.tile([-1.0, 3.0], len(meta)),
        }
    )
    tables = te.per_piece(logits, meta, threshold=0.0)
    assert list(tables["z"].columns) == names and list(tables["z"].index) == [7, 9]
    assert (tables["z"] == 1.0).all(axis=None) and (tables["hits"] == 0.5).all(
        axis=None
    )
