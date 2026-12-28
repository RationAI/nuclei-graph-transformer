"""Recovery size against the measured range, on small tables with known values."""

import numpy as np
import pandas as pd
import pytest
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig, OmegaConf

import postprocessing.context_paper.size_by_range as sr
from postprocessing.common import REPO


def config_of(*overrides: str) -> DictConfig:
    name = "+postprocessing=context_paper/size_by_range"
    with initialize_config_dir(str(REPO / "configs"), version_base=None):
        return compose("postprocessing", overrides=[name, *overrides])


def range_table(values: dict[str, float]) -> pd.DataFrame:
    """The table `ranges` of jacobian_range, with rows that are not the range asked for."""
    rows = []
    for model, r in values.items():
        for kind, shift in (("tokens", 0.0), ("positions", 7.0)):
            for place in ("its own (tumour)", "benign tissue"):
                row = {"model": model, "influence_of": kind, "surroundings": place}
                row |= {"quantity": "range of the influence of others (um)"}
                far = 100.0 if place == "benign tissue" else 0.0
                value = r + shift + far
                rows.append({**row, "value": value, "lo": value - 5, "hi": value + 5})
        other = {"model": model, "influence_of": "tokens"}
        other |= {"surroundings": "its own (tumour)"}
        other |= {"quantity": "share of the influence that is its own"}
        rows.append({**other, "value": 0.05, "lo": 0.04, "hi": 0.06})
    return pd.DataFrame(rows)


def stored_sizes(values: dict[str, tuple[float, float]]) -> pd.DataFrame:
    """The table of natural_foci: (stated, no carcinoma) per model, with other rows."""
    rows = []
    for model, pair in values.items():
        for where, size in zip(
            ("stated thresholds", "no carcinoma"), pair, strict=True
        ):
            for level, factor in ((0.5, 1.0), (0.9, 5.0)):
                row = {"model": model, "same_rate_on": where, "recall_level": level}
                row |= {"surroundings_replaced": "all", "critical_size": size * factor}
                row |= {"critical_size_lo": size * factor - 9}
                rows.append({**row, "critical_size_hi": size * factor + 9})
    return pd.DataFrame(rows)


def reach_sizes(values: dict[str, tuple[float, float]]) -> pd.DataFrame:
    """The table `contrasts` of reach_by_token, with other rows."""
    names = ("benign epithelium", "benign epithelium of slides without carcinoma")
    rows = []
    for what, pair in values.items():
        for where, size in zip(names, pair, strict=True):
            for replaced, factor in (("all", 1.0), ("450 um", 0.5)):
                for quantity in ("recovery size", "recall at 160"):
                    value = size * factor if quantity == "recovery size" else 0.5
                    row = {"same_rate_on": where, "quantity": quantity}
                    row |= {"replaced": replaced, "what": what, "value": value}
                    rows.append({**row, "lo": value - 9, "hi": value + 9})
    return pd.DataFrame(rows)


def test_the_rule_gives_the_stated_sizes():
    rule = config_of().size_by_range.rule
    # the numbers of the dated statement: texture and outlines with the longer reach
    assert sr.predicted(rule["stated thresholds"], 240.0) == pytest.approx(172.8)
    assert sr.predicted(rule["no carcinoma"], 240.0) == pytest.approx(155.6)
    assert sr.predicted(rule["stated thresholds"], 277.0) == pytest.approx(
        230.2, abs=0.1
    )
    assert sr.predicted(rule["no carcinoma"], 277.0) == pytest.approx(170.0, abs=0.1)
    # below the floor the stated rule is the model on its exact 24 neighbours
    assert sr.predicted(rule["stated thresholds"], [71.0, 100.6]).tolist() == [
        95.0,
        95.0,
    ]


def test_ranges_and_sizes_are_read_from_the_logged_tables():
    config = config_of()
    r = sr.ranges(config, range_table({"a": 100.0, "b": 300.0}))
    assert r.loc["b"].to_dict() == {
        "range_um": 300.0,
        "range_lo": 295.0,
        "range_hi": 305.0,
    }
    stored = config.size_by_range.sources.stored.sizes
    s = sr.sizes(stored, stored_sizes({"m": (150.0, 120.0)}))
    assert s.loc[("m", "stated thresholds"), "size"] == 150.0
    assert s.loc[("m", "no carcinoma")].tolist() == [120.0, 111.0, 129.0]
    reach = config.size_by_range.sources.reach.sizes
    s = sr.sizes(reach, reach_sizes({"texture D85": (209.0, 211.0)}))
    assert s.loc[("texture D85", "stated thresholds"), "size"] == 209.0
    assert s.loc[("texture D85", "no carcinoma"), "size"] == 211.0
    assert len(s) == 2


def test_a_source_without_runs_is_left_out():
    config = config_of()
    assert list(sr.logged(config)) == ["stored"]
    both = config_of(
        "size_by_range.sources.reach.ranges.run=aa",
        "size_by_range.sources.reach.sizes.run=bb",
    )
    assert list(sr.logged(both)) == ["stored", "reach"]


def test_models_are_set_against_the_rule():
    config = OmegaConf.merge(
        config_of(),
        {"size_by_range": {"carried_over": {"models": 3}}},
    )
    stored = config.size_by_range.sources.stored
    reach = config.size_by_range.sources.reach
    # stored models on the rule itself, at ranges from 100 to 500 um
    spread = np.linspace(100.0, 500.0, len(stored.models))
    r_stored = dict(zip(stored.models, spread, strict=True))
    rule = config.size_by_range.rule
    s_stored = {
        str(m.size): (
            float(sr.predicted(rule["stated thresholds"], r_stored[k])),
            float(sr.predicted(rule["no carcinoma"], r_stored[k])),
        )
        for k, m in stored.models.items()
    }
    # new models: three inside the margin, one at twice the rule (stated) or all inside
    r_reach = {"outlines_1": 80.0, "outlines_85": 280.0, "texture_1": 70.0}
    r_reach |= {"texture_85": 240.0}
    factor = {
        "outlines_1": 0.9,
        "outlines_85": 2.0,
        "texture_1": 0.8,
        "texture_85": 1.2,
    }
    s_reach = {
        str(m.size): (
            factor[k] * float(sr.predicted(rule["stated thresholds"], r_reach[k])),
            1.4 * float(sr.predicted(rule["no carcinoma"], r_reach[k])),
        )
        for k, m in reach.models.items()
    }
    tables = {
        "stored": (range_table(r_stored), stored_sizes(s_stored)),
        "reach": (range_table(r_reach), reach_sizes(s_reach)),
    }
    rows = sr.model_rows(config, tables)
    assert len(rows) == 2 * (len(stored.models) + 4)
    made = rows[rows["models"] == sr.MADE_FROM]
    assert made["size_over_rule"].to_numpy() == pytest.approx(1.0)
    assert made["predicted"].all()
    new = rows[(rows["models"] == sr.NEW) & (rows["threshold"] == "stated thresholds")]
    by = new.set_index("model")
    assert by.loc["outlines, 12 of 24 up to 400 um", "size_over_rule"] == pytest.approx(
        2
    )
    assert not by.loc["outlines, 12 of 24 up to 400 um", "predicted"]
    assert by.loc["texture, 12 of 24 up to 400 um", "predicted"]
    assert by.loc["texture, 24 nearest", "range_um"] == 70.0

    summary = sr.rule_summary(config, rows).set_index(["threshold", "models"])
    one = summary.loc[("stated thresholds", sr.NEW)]
    assert (one["n"], one["predicted"]) == (4, 3)
    assert one["largest_size_over_rule"] == pytest.approx(2.0)
    # three in four predicted, and the sizes rise with the ranges
    assert one["spearman_range_size"] == pytest.approx(1.0)
    assert one["carried_over"]
    other = summary.loc[("no carcinoma", sr.NEW)]
    assert (other["predicted"], other["carried_over"]) == (4, True)
    assert pd.isna(summary.loc[("stated thresholds", sr.MADE_FROM), "carried_over"])

    # fewer new models than asked for decide nothing
    few = OmegaConf.merge(config, {"size_by_range": {"carried_over": {"models": 5}}})
    assert "carried_over" not in sr.rule_summary(few, rows)


def test_greatest_dimension_and_its_interpolation():
    # pieces on a line: m nuclei one um apart are m - 1 um across
    xy = np.c_[np.arange(40.0), np.zeros(40)]
    units = pd.DataFrame({"unit": [0, 1, 2, 3], "m": [5, 17, 5, 17]})
    members = pd.DataFrame(
        {
            "unit": [0] * 5 + [1] * 17 + [2] * 5 + [3] * 17,
            "gid": [*range(5), *range(17), *range(10, 20, 2), *range(0, 34, 2)],
        }
    )
    d = sr.greatest_dimensions(units, members, xy)
    assert d["piece_nuclei"].tolist() == [5, 17]
    assert d["pieces"].tolist() == [2, 2]
    assert d["greatest_dimension_um"].tolist() == [
        6.0,
        24.0,
    ]  # medians of (4, 8), (16, 32)
    assert d["quartile_1"].tolist() == [5.0, 20.0]
    # between the sizes on logarithmic axes; nothing outside them
    got = sr.across(d, [5.0, 17.0, np.sqrt(5 * 17), 4.0, 18.0])
    assert got[:3] == pytest.approx([6.0, 24.0, 12.0])
    assert np.isnan(got[3:]).all()
