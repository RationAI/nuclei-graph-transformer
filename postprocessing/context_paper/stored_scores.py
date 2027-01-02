"""The stored logits of a training run on everything it is read on, and two of them joined.

The logits of two trainings need not lie on one scale. Before they are averaged, those of
every training are fitted to the labels of its validation nuclei (`calibrated`).
"""

from typing import NamedTuple

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from omegaconf import DictConfig

import postprocessing.context_paper.arm_predictions as arms
import postprocessing.context_paper.late_fusion as lf
import postprocessing.context_paper.reach_by_token as rbt
import postprocessing.context_paper.transplant_heads as th_mod


class Scores(NamedTuple):
    """The logits of one model: validation nuclei, the read nuclei of the crops, test nuclei."""

    validation: NDArray[np.float64]
    pieces: NDArray[np.float64]  # in the order of the keys of the first model
    untouched: NDArray[np.float64]


def calibrated(val: dict, scores: Scores) -> tuple[Scores, float, float]:
    """The logits of one model on the scale of its validation labels: scores, slope, offset.

    A logistic fit of carcinoma against benign epithelium on the validation nuclei, both
    weighing alike (`late_fusion.fit`), applied to all of its logits.
    """
    carcinoma, benign = val["data"]["y"] == 1, val["g"]["benign_epi"]
    use = carcinoma | benign
    z, y = scores.validation[use, None], carcinoma[use].astype(np.float64)
    slope, offset = (float(b) for b in lf.fit(z, y))
    assert slope > 0, "the logits do not rise with the label"
    return Scores(*(slope * x + offset for x in scores)), slope, offset


def mean_of(listed: list[Scores]) -> Scores:
    """The mean logit of several models, nucleus by nucleus."""
    return Scores(*(np.mean(x, axis=0) for x in zip(*listed, strict=True)))


class StoredScores:
    """The stored logits of training runs, the pieces of every run in the order of the first.

    `keys`: the read nuclei of the crops of the exchange test, known after the first run.
    """

    def __init__(self, config: DictConfig, on: rbt.Inputs) -> None:
        self.config, self.on = config, on
        self.keys: pd.DataFrame | None = None

    def of(self, run: arms.TrainingRun) -> Scores:
        logits = rbt.logits_of(self.config, self.on, run)
        assert logits.untouched is not None, "the untouched slides are read"
        if self.keys is None:
            self.keys = logits.pieces[th_mod.KEYS].reset_index(drop=True)
        z = self.keys.merge(logits.pieces, on=th_mod.KEYS, how="left", validate="1:1")
        assert z["z_model"].notna().all() and len(logits.pieces) == len(self.keys)
        validation = rbt.validation_logits(self.config, self.on.val["data"], run)
        return Scores(
            validation.astype(np.float64),
            z["z_model"].to_numpy(np.float64),
            logits.untouched,
        )

    def logits(self, scores: Scores) -> rbt.Logits:
        """As `reach_by_token.read_logits` takes them."""
        assert self.keys is not None, "no run is read"
        pieces = self.keys.assign(z_model=scores.pieces)
        return rbt.Logits(pieces, None, scores.untouched)
