import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from scipy.special import logit

import postprocessing.context_paper.mmci_pieces as mp
import postprocessing.context_paper.piece_size_sweep as ps


def test_seeds_are_read_at_the_false_positive_rate_of_the_thesis_model(
    monkeypatch,
) -> None:
    # ten benign nuclei, two carcinoma nuclei and one that is not evaluated
    y = np.array([0] * 10 + [1, 1, -1], np.int8)
    benign = np.arange(10) / 10
    scores = {
        "a": np.r_[benign, 0.9, 0.9, 0.99],
        "b": np.r_[benign, 0.9, 0.9, 0.99],
        "m": np.r_[benign**2, 0.9, 0.9, 0.99],
    }
    monkeypatch.setattr(
        mp.sbd,
        "mmci_predictions",
        lambda config, slide_ids, run: pd.DataFrame({"p": scores[run]}),
    )
    config = OmegaConf.create(
        {
            "thesis": {"eval_runs": ["a", "b"], "validation_threshold": 0.8},
            "probability_clip": 1.0e-6,
            "sweep": {"comparisons": {"model": {"test_runs": ["m"], "thresholds": []}}},
        }
    )
    test = mp.Test(ps.Cohort({}, np.zeros(1), {}), ["s"], y, np.ones((1, 1)), [])
    t = mp.operating_points(config, test)
    # two of the ten benign nuclei reach 0.8: every model is read where two of ten do
    assert t["false_positive_rate"].tolist() == [0.2]
    (threshold,) = config.sweep.comparisons.model.thresholds
    assert threshold == t["threshold_logit"].iloc[0]
    assert (logit(np.clip(benign**2, 1e-6, None)) >= threshold).sum() == 2


def test_donor_class_defaults_to_every_nucleus(monkeypatch) -> None:
    arrays = {"y": np.zeros(3), "cls": np.array([1, 2, 2])}
    monkeypatch.setattr(
        ps.ct_mod, "load_array", lambda config, name, mmap=True: arrays[name]
    )
    known = OmegaConf.create({"ct": {"benign_donor_class": 2}})
    assert ps.donor_class(known).tolist() == [False, True, True]
    unknown = OmegaConf.create({"ct": {"benign_donor_class": None}})
    assert ps.donor_class(unknown).tolist() == [True, True, True]
