import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from omegaconf import DictConfig, OmegaConf

import postprocessing.context_paper.model_pairs as mp
import postprocessing.context_paper.regions_by_reach as rr
import postprocessing.context_paper.regions_by_runs as rb
import postprocessing.context_paper.separation_by_distance as sbd
from tests.test_regions_by_reach import config_of, gradient_tissue, nuclei_of


MMCI = "regions_by_runs_mmci"
SHARED = ("side_um", "rings", "min_nuclei", "found_edges", "called_edges")


def test_the_config_reads_the_regions_of_regions_by_reach_from_a_table() -> None:
    config, base = config_of(name=MMCI), config_of()
    ours, theirs = (OmegaConf.to_container(c.regions) for c in (config, base))
    assert isinstance(ours, dict) and isinstance(theirs, dict)
    assert {k: ours[k] for k in SHARED} == {k: theirs[k] for k in SHARED}
    assert set(ours) == set(theirs)
    assert config.regions.classes == rr.BINARY and config.regions.table_rate == 0.05
    assert config.rf.ci_level == config.ci_level and config.separation.cohort == "mmci"
    # the models are those of the separation by distance, by their names there
    models = rb.models_of(config)
    assert [len(runs) for runs in models.values()] == [1, 3, 3]
    assert all(m.of in config.separation.models for m in config.model_pairs.models)
    pairs = rb.pairs_of(config)
    assert [mp.pair_name(*p) for p in pairs] == [
        f"{b} against {a}" for a, b in zip(models, list(models)[1:], strict=False)
    ]


def test_the_rules_name_models_pairs_quantities_and_regions_that_are_read() -> None:
    config = config_of(name=MMCI)
    n, _ = nuclei_of(gradient_tissue())
    on = rr.regions_of(config, n, rr.classes_of(config, n))
    W = np.array([[1.0, 1.0], [2.0, 0.0], [0.0, 2.0]])
    called = (np.random.default_rng(0).random(len(n.y)) < 0.4).astype(np.float64)
    read = rr.region_readings(config, on, rr.beside_random(n, on, called), W)
    wheres = [rr.HALF, rr.TABLE]
    of_model = dict.fromkeys(wheres, dict.fromkeys(rb.models_of(config), read))
    pairs = rr.pairs_and_trends(config, of_model, rb.pairs_of(config))
    rules = rr.rules_read(config, pairs)
    stated = rr.rules_of(config)
    # every rule names one model or pair and is read at the own call and the rate of the table
    assert len(rules) == 2 * len(stated) and set(rules["same_rate_on"]) == set(wheres)
    assert set(rules["of"]) <= set(rr.kinds_of(config))
    assert "over_seeds" not in rules  # models hold different numbers of runs
    assert {r.quantity for r in stated} <= {q for q, _ in read}


def small_config() -> DictConfig:
    config = config_of(name=MMCI)
    models = {
        "alone": {"label": "a model without context", "eval_runs": ["a"]},
        "pulled": {"label": "a model with context", "eval_runs": ["b", "c"]},
    }
    named = [
        {"label": "no context", "of": "alone", "kind": "none"},
        {"label": "context", "of": "pulled", "kind": "context"},
    ]
    pair = {"model": "context", "reference": "no context", "kind": "context"}
    rule = {
        "rule": "with context the far surroundings move the called share more",
        "quantity": rr.pull_on(rr.SHARE),
        "regions": "far surroundings",
        "contrast": "pair",
        "scale": "difference",
        "of": "context against no context",
        "inside": [0, float("inf")],
    }
    OmegaConf.set_struct(config, False)
    config.separation.models = models
    config.model_pairs = {"models": named, "pairs": [pair]}
    config.regions.rules = [rule]
    return config


def test_a_model_is_the_mean_of_its_runs_and_a_pair_their_difference(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = small_config()
    n, cls = nuclei_of(gradient_tissue())
    W = np.array([[1.0, 1.0], [2.0, 0.0], [0.0, 2.0]])
    n = n._replace(weights=W[1:])
    on = rr.regions_of(config, n, rr.classes_of(config, n))
    far = on.shares[on.of, 2]
    rng = np.random.default_rng(0)
    # without context a score that knows the nucleus alone; with context one that follows
    # the carcinoma share of the far surroundings, in two runs
    alone = 0.35 * n.y + 0.5 * rng.random(len(n.y))
    scores = {"a": alone}
    for run in ("b", "c"):
        scores[run] = 0.2 * n.y + 0.5 * far + 0.4 * rng.random(len(n.y))
    read = []

    def stored(config: DictConfig, nuclei: sbd.Nuclei, run: str) -> np.ndarray:
        read.append(run)
        return scores[run].astype(np.float32)

    monkeypatch.setattr(sbd, "probabilities", stored)
    rb.analyze(config, n, tmp_path)
    assert read == ["a", "b", "c"]
    na = {"keep_default_na": False, "na_values": ["nan"]}
    table = pd.read_csv(tmp_path / "regions_by_runs.csv")
    assert set(table["same_rate_on"]) == {rr.HALF, rr.TABLE}
    assert {"regions", "quantity", "contrast", "of", "value", "lo", "hi"} <= set(table)

    # the mean of the two runs, read here by hand at the own call
    by_hand = []
    for run in ("b", "c"):
        called = (scores[run].astype(np.float32) >= rb.OWN_CALL).astype(np.float64)
        beside = rr.beside_random(n, on, called)
        by_hand.append(rr.region_readings(config, on, beside, n.weights))
    key = rr.pull_on(rr.SHARE), "far surroundings"
    own = table[(table["same_rate_on"] == rr.HALF) & (table["quantity"] == key[0])]
    own = own[own["regions"] == key[1]].set_index("of")["value"]
    assert own["context"] == pytest.approx(np.mean([r[key][0] for r in by_hand]))
    pair = own["context against no context"]
    assert pair == pytest.approx(own["context"] - own["no context"])
    assert own["context"] > 0.2 and abs(own["no context"]) < 0.05

    # the rate of the table: each run calls 5 % of the benign nuclei at its threshold
    models = pd.read_csv(tmp_path / "models.csv")
    assert list(models["model"]) == ["no context", "context", "context"]
    for row, run in zip(models.to_dict("records"), "abc", strict=True):
        t = row[f"threshold, {rr.TABLE}"]
        benign = scores[run].astype(np.float32)[n.y == 0]
        assert (benign >= t).mean() == pytest.approx(0.05, abs=1 / len(benign))
        assert row[f"threshold, {rr.HALF}"] == rb.OWN_CALL
    rules = pd.read_csv(tmp_path / "rules.csv", **na)
    assert len(rules) == 2 and set(rules["read"]) <= {"holds", "undecided"}
    control = pd.read_csv(tmp_path / "control.csv", **na)
    assert set(control["of"]) == {"no context", "context"}
    checks = json.loads((tmp_path / "checks.json").read_text())
    assert checks["classes_of_the_placement"] == 2 and checks["resamples"] == 2
    assert checks["nuclei"] == len(cls)


def test_a_pair_of_a_model_that_is_not_read_stops_the_run() -> None:
    config = small_config()
    config.model_pairs.pairs[0].reference = "another model"
    with pytest.raises(AssertionError, match="not read"):
        rb.pairs_of(config)
    with pytest.raises(AssertionError, match="binary"):
        config.regions.classes = rr.ANNOTATION
        n, _ = nuclei_of(gradient_tissue())
        rb.analyze(config, n, Path("unused"))
