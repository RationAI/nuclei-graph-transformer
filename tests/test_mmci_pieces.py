import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from scipy.special import logit

import postprocessing.context_paper.mmci_pieces as mp
import postprocessing.context_paper.piece_size_sweep as ps
from postprocessing.common import REPO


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


def test_every_patient_is_read_alone_and_against_the_other_model(monkeypatch) -> None:
    monkeypatch.setattr(ps, "model_pairs", lambda config: [("texture", "outlines")])
    config = OmegaConf.create(
        {
            "sweep": {
                "sizes": [10, 100, 1000],
                "core": 5,
                "recall_levels": [0.5],
                "radii_um": [200, 450],
                "all_radius_um": 1.0e6,
            }
        }
    )
    key = ("model", "piece", "T2", 1.0e6)
    a = np.array([[0.0, 0.5, 1.0], [0.0, 0.0, 0.5]])  # critical sizes 100 and 1,000
    b = np.array([[0.5, 1.0, 1.0], [0.0, 0.5, 1.0]])  # 10 and 100
    curves = {
        "texture": (["P1", "P3"], {key: (a.mean(0), a)}),
        "outlines": (["P1", "P3"], {key: (b.mean(0), b)}),
    }
    t = mp.per_patient(config, curves)
    pair = t[(t["reference"] == "outlines") & (t["quantity"] == "critical size")]
    assert pair["patient"].tolist() == ["P1", "P3"]
    assert np.allclose(pair["ratio"], 10)
    recall = t[(t["reference"] == "outlines") & (t["piece_nuclei"] == 100)]
    assert np.allclose(recall["difference"], [-0.5, -0.5])
    assert len(t[t["reference"] == ""]) == 2 * 2 * 4


def test_rules_are_read_for_the_pairs_that_are_compared(monkeypatch) -> None:
    monkeypatch.setattr(ps, "model_pairs", lambda config: [("long", "short")])

    def rule(name: str, model: str, inside: list[float]) -> dict:
        return {
            "rule": name,
            "model": model,
            "reference": "short",
            "quantity": "critical size",
            "replaced": "all",
            "scale": "ratio",
            "inside": inside,
        }

    rules = [
        rule("larger", "long", [1, float("inf")]),
        rule("not twice", "long", [0, 2]),
        rule("smaller", "long", [0, 1]),
        rule("not trained yet", "texture", [0, 1]),
    ]
    config = OmegaConf.create({"sweep": {"rules": rules}})
    base = {"model": "long", "reference": "short", "nuclei_set": "piece"}
    base |= {"condition": "T2", "quantity": "critical size", "resamples_compared": 0.9}
    rows = [
        base
        | {"surroundings_replaced": "all"}
        | {"ratio": 3.0, "ratio_lo": 1.5, "ratio_hi": 4.0},
        # other rows of the pair are not the rule's: another radius, the core, the tumour donor
        base
        | {
            "surroundings_replaced": "450 um",
            "ratio": 0.5,
            "ratio_lo": 0.4,
            "ratio_hi": 0.6,
        },
        base | {"nuclei_set": "core", "surroundings_replaced": "all", "ratio": 0.5},
        base | {"condition": "S2", "surroundings_replaced": "all", "ratio": 0.5},
        base
        | {"quantity": "recall", "surroundings_replaced": "all", "piece_nuclei": 160.0},
    ]
    t = mp.rule_table(config, pd.DataFrame(rows)).set_index("rule")
    assert t["read"].to_dict() == {
        "larger": "holds",
        "not twice": "undecided",
        "smaller": "fails",
        "not trained yet": mp.NOT_READ,
    }
    read = t.loc["larger"]
    assert (read["value"], read["lo"], read["hi"]) == (3.0, 1.5, 4.0)
    assert read["resamples_compared"] == 0.9
    assert np.isnan(t.loc["not trained yet", "value"])
    # without rules the table is empty and keeps its columns
    none = mp.rule_table(OmegaConf.create({"sweep": {}}), pd.DataFrame(rows))
    assert len(none) == 0 and "read" in none


def test_the_stated_rules_name_pairs_of_the_arms_with_exact_neighbors() -> None:
    config = OmegaConf.load(
        REPO / "configs" / "postprocessing" / "context_paper" / "mmci_pieces.yaml"
    )
    rules = config.sweep.rules
    assert [(r.model, r.reference, list(r.inside)) for r in rules] == [
        ("rpv_dilation_85", "rpv_dilation_1", [1, float("inf")]),
        ("rpv_texture_dilation_85", "rpv_dilation_85", [0.8, float("inf")]),
        ("rpv_texture_dilation_1", "rpv_dilation_1", [0.8, float("inf")]),
        ("rpv_texture_dilation_85", "rpv_dilation_85", [0, 1]),
        ("rpv_positions_dilation_85", "rpv_dilation_85", [1, float("inf")]),
    ]
    assert {(r.quantity, r.replaced, r.scale) for r in rules} == {
        ("critical size", "all", "ratio")
    }
    # none of them is read yet: the arms are not among the comparisons
    assert not {r.model for r in rules} & set(config.sweep.comparisons)
