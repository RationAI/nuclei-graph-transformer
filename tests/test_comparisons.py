"""The shared tables of the configuration comparisons and of the test results."""

import numpy as np
import pandas as pd
import pytest
from omegaconf import OmegaConf

from postprocessing import stats
from postprocessing.comparisons import common as comparisons
from postprocessing.comparisons.common import (
    Run,
    SeedMeans,
    comparison_table,
    configuration_table,
    max_difference,
    pr_curve,
    table_metrics,
)
from postprocessing.comparisons.positions_checks import as_expected
from postprocessing.test_results.common import checkpoint_monitors, result_columns


CONFIGURATIONS = OmegaConf.create({"a": {"label": "A"}, "b": {"label": "B"}})
COMPARISONS = OmegaConf.create(
    [
        {"name": "b_minus_a", "label": "B - A", "weights": {"b": 1, "a": -1}},
        {"name": "a", "label": "A", "weights": {"a": 1}},
    ]
)


@pytest.fixture
def means():
    """Seeds 0.1 / 0.2 / 0.3 and 0.5 / 0.6 / 0.7 with replicates around them."""
    runs = [Run(name, seed, f"{name}{seed}") for name in "ab" for seed in (1, 2, 3)]
    values = np.array([0.1, 0.2, 0.3, 0.5, 0.6, 0.7])
    noise = np.linspace(-0.05, 0.05, 101)
    exact = [dict.fromkeys(stats.METRICS, float(v)) for v in values]
    replicates = dict.fromkeys(stats.METRICS, values[:, None] + noise)
    return SeedMeans(runs, exact, replicates, 0.9)


def test_configurations_average_the_seeds(means):
    table = configuration_table(CONFIGURATIONS, means).set_index("configuration")
    assert len(table) == 2 * len(stats.METRICS)
    b = table.loc["b"].iloc[0]
    assert b[["point", "seed_sd", "ci_lo", "ci_hi"]].tolist() == pytest.approx(
        [0.6, 0.1, 0.555, 0.645]
    )
    assert b[["label", "run_1", "run_3"]].tolist() == ["B", "b1", "b3"]


def test_comparisons_are_paired_and_corrected(means):
    table = comparison_table("all", COMPARISONS, means, alpha=0.05)
    main = table[table["metric"] == "AUPRC"].set_index("comparison")
    difference = main.loc["b_minus_a"]
    # the noise is shared by the configurations, so it cancels
    assert difference[["difference", "ci_lo", "ci_hi"]].tolist() == pytest.approx(
        [0.4, 0.4, 0.4]
    )
    assert difference["ci_excludes_zero"] and difference["significant"] == "yes"
    assert main["p_holm"].tolist() == pytest.approx(stats.holm(main["p"].to_numpy()))
    # only the primary metric is corrected, unless others are asked for
    other = table[table["metric"] != "AUPRC"]
    assert other["p_holm"].isna().all() and (other["status"] == "supporting").all()
    both = comparison_table("all", COMPARISONS, means, 0.05, stats.METRICS)
    assert both["p_holm"].notna().all() and (both["status"] == "final").all()


def test_metrics_leave_out_empty_cells(means):
    table = comparison_table("all", COMPARISONS, means, alpha=0.05)
    metrics = table_metrics("c", table, ["comparison"], ["difference", "p_holm"])
    assert metrics["c/b_minus_a/AUPRC_difference"] == pytest.approx(0.4)
    assert "c/a/AUPRC_p_holm" in metrics
    assert "c/a/AUROC_p_holm" not in metrics


def test_max_difference():
    merged = pd.DataFrame(
        {"x": [1, 2], "x_ref": [1, 2.5], "y": [0, 1], "y_ref": [0, 1]}
    )
    assert max_difference(merged, ["x", "y"], "_ref") == 0.5
    assert max_difference(merged, ["y"], "_ref") == 0


def test_pr_curve():
    # scores ascending: one negative, a tie of one positive and one negative, one positive;
    # at recall 1 the curve ends at the prevalence, its last operating point
    pos, neg = np.array([0.0, 1, 1]), np.array([1.0, 1, 0])
    curve = pr_curve(pos, neg, np.array([0, 0.5, 1]))
    assert curve == pytest.approx([1, 1, 0.5])


def test_subset_of_the_test_set():
    test = comparisons.TestSet(
        slides=pd.DataFrame({"slide_id": ["s", "t"]}),
        runs=[Run("a", 1, "a1")],
        load_info=[{}],
        keys=pd.DataFrame({"slide": [0, 0, 1], "key": [1, 2, 1]}),
        y=np.array([0, 1, 0], dtype=np.int8),
        probs=np.array([[0.1, 0.2, 0.3]], dtype=np.float32),
    )
    assert test.positive.tolist() == [True, False]
    subset = test.select(np.array([True, False, True]))
    assert subset.counts()["nuclei"] == 2
    assert subset.counts()["positive_slides"] == 0
    assert subset.probs.tolist() == [pytest.approx([0.1, 0.3])]


def test_result_columns():
    exact = [dict.fromkeys(stats.METRICS, v) for v in (0.1, 0.2, 0.3)]
    replicates = {m: np.tile(np.arange(101.0), (3, 1)) for m in stats.METRICS}
    row = result_columns(exact, replicates, 0.9)
    columns = ["AUPRC", "AUPRC_ci_lo", "AUPRC_ci_hi", "AUPRC_seed_2", "AUPRC_seed_sd"]
    assert [row[c] for c in columns] == pytest.approx([0.2, 5, 95, 0.2, 0.1])


@pytest.mark.parametrize("as_list", [True, False])
def test_checkpoint_monitors(as_list):
    callbacks = {
        "checkpoint": {"_target_": "x.ModelCheckpoint", "monitor": "validation/loss"},
        "stop": {"_target_": "x.EarlyStopping", "monitor": "other"},
    }
    if as_list:
        callbacks = list(callbacks.values())
    assert checkpoint_monitors({"trainer": {"callbacks": callbacks}}) == (
        "validation/loss"
    )
    assert checkpoint_monitors({"trainer": {"callbacks": None}}) == ""


def test_expected_settings_may_list_values():
    """The expected values come from a Hydra config, whose lists are no Python lists."""
    config = OmegaConf.create({"k": 24, "attention_variant": ["standard", "vrope"]})
    expected = {**config}
    assert as_expected({"k": 24, "attention_variant": "vrope"}, expected)
    assert not as_expected({"k": 24, "attention_variant": "rel_value"}, expected)
    assert not as_expected({"k": 8, "attention_variant": "vrope"}, expected)
