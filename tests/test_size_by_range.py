"""Recovery size against the measured range, on small tables with known values."""

import io

import numpy as np
import pandas as pd
import pytest
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig, OmegaConf

import postprocessing.context_paper.reach_by_token as rbt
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


def reach_sizes(
    values: dict[str, tuple[float, float]], family: str = "reach_by_token"
) -> pd.DataFrame:
    """The table `contrasts` that reach_by_token writes, read back from its file.

    `values`: per model ("outlines, dilation 1") its recovery sizes at the two thresholds; the
    other models of the family's tokens and two reaches get 100 nuclei. `family`: the config of
    reach_by_token that names the tokens.
    """
    name = f"+postprocessing=context_paper/{family}"
    with initialize_config_dir(str(REPO / "configs"), version_base=None):
        config = compose("postprocessing", overrides=[name])
    cells = [
        (t, int(d))
        for t in rbt.tokens_of(config)
        for d in config.reach_by_token.dilations
    ]
    spread = np.array([0.0, -9.0, 0.0, 9.0])  # the value, then three resamples
    tables = []
    for i, where in enumerate((rbt.STATED, rbt.NEGATIVE)):
        of_cell = {}
        for token, dilation in cells:
            size = values.get(f"{token}, dilation {dilation}", (100.0, 100.0))[i]
            of_cell[token, dilation] = {
                (rbt.SIZE, "all"): size + spread,
                (rbt.SIZE, "450 um"): size / 2 + spread,
                ("recall at 160", "all"): np.full(4, 0.5),
            }
        tables.append(rbt.contrast_table(config, of_cell).assign(same_rate_on=where))
    written = pd.concat(tables, ignore_index=True).to_csv(index=False)
    return pd.read_csv(io.StringIO(written))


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
    written = reach_sizes({"texture, dilation 85": (209.0, 211.0)})
    assert (
        written["contrast"].isna().any()
    )  # the models themselves: an empty field of the file
    assert {"reach", "token", "interaction"} <= set(written["contrast"].dropna())
    s = sr.sizes(reach, written)
    assert s.loc[("texture, dilation 85", "stated thresholds"), "size"] == 209.0
    assert s.loc[("texture, dilation 85", "no carcinoma"), "size"] == 211.0
    assert s.loc[("outlines, dilation 1", "no carcinoma"), "size"] == 100.0
    assert len(s) == 2 * 4  # two thresholds, four models; no row of a contrast
    names = {str(m.size) for m in config.size_by_range.sources.reach.models.values()}
    assert names == set(s.index.get_level_values("model"))


def test_a_family_with_one_token_is_read_from_its_own_table():
    config = config_of()
    sage = config.size_by_range.sources.sage
    written = reach_sizes(
        {"outlines, dilation 85": (333.0, 277.0)}, "reach_by_token_sage"
    )
    # one token: the models themselves and what the reach changes, nothing of a second token
    assert set(written["contrast"].dropna()) == {"reach"}
    s = sr.sizes(sage.sizes, written)
    assert s.loc[("outlines, dilation 85", "stated thresholds"), "size"] == 333.0
    assert s.loc[("outlines, dilation 85", "no carcinoma"), "size"] == 277.0
    assert s.loc[("outlines, dilation 1", "stated thresholds"), "size"] == 100.0
    assert len(s) == 2 * 2  # two thresholds, two models
    assert {str(m.size) for m in sage.models.values()} == set(
        s.index.get_level_values("model")
    )
    # the family's models beside those of the token by reach, each against the rule
    rule = config.size_by_range.rule
    ranges = range_table({"sage_1": 65.0, "sage_85": 272.0})
    rows = sr.model_rows(config, {"sage": sr.Logged(ranges, written, [])})
    by = rows.set_index(["threshold", "model"])
    far = by.loc[("stated thresholds", "GraphSAGE, outlines, 12 of 24 up to 400 um")]
    assert far["size_by_rule"] == pytest.approx(
        float(sr.predicted(rule["stated thresholds"], 272.0))
    )
    assert far["size"] == 333.0 and far["models"] == sr.NEW
    near = by.loc[("stated thresholds", "GraphSAGE, outlines, 24 nearest")]
    assert near["size_by_rule"] == 95.0  # the floor of the rule


def test_a_source_without_runs_is_left_out():
    sources = config_of().size_by_range.sources
    every = [name for name, s in sources.items() if s.ranges.run is not None]
    assert set(sources) - set(every) <= {"between"}  # named once its models are read
    without = [
        "size_by_range.sources.reach.ranges.run=null",
        "size_by_range.sources.sage.sizes.run=null",
    ]
    left = [name for name in every if name not in ("reach", "sage")]
    assert list(sr.logged(config_of(*without))) == left
    named = [
        "size_by_range.sources.reach.ranges.run=aa",
        "size_by_range.sources.reach.sizes.run=bb",
    ]
    unnamed = "size_by_range.sources.reach.curves.0.run=null"
    with pytest.raises(AssertionError, match="name the run of the curves"):
        sr.logged(config_of(*named, unnamed))
    both = config_of(*named, "size_by_range.sources.reach.curves.0.run=bb", without[1])
    assert list(sr.logged(both)) == [name for name in every if name != "sage"]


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
        "stored": sr.Logged(range_table(r_stored), stored_sizes(s_stored), []),
        "reach": sr.Logged(range_table(r_reach), reach_sizes(s_reach), []),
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
    assert by.loc["texture, 24 nearest", "lists"] == "24 nearest"
    assert by.loc["outlines, 12 of 24 up to 400 um", "lists"] == "12 of 24 up to 400 um"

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


def test_range_and_size_among_models_that_share_their_lists():
    config = config_of()
    sources = config.size_by_range.sources.values()
    # every model names its lists, or its sizes were stated and it names its distance
    for source in sources:
        names = "distance_um" if source.get("stated", False) else "lists"
        other = "lists" if names == "distance_um" else "distance_um"
        assert all(m.get(names) and not m.get(other) for m in source.models.values())
    assert {
        str(m.lists) for m in config.size_by_range.sources.stored.models.values()
    } == {
        "24 nearest",
        "blocks",
        "all nuclei",
    }

    def frame(
        lists: str | None, models: str, ranges: list, sizes: list
    ) -> pd.DataFrame:
        columns = {"threshold": "stated thresholds", "lists": lists, "models": models}
        return pd.DataFrame({**columns, "range_um": ranges, "size": sizes})

    near = frame("24 nearest", sr.NEW, [60, 70, 80, 90, 100], [50, 60, 70, 80, 90])
    far = frame("spread", sr.NEW, [200, 210, 220, 230, 240], [290, 280, 270, 260, 250])
    few = frame("blocks", sr.MADE_FROM, [250, 300], [200, 300])
    unnamed = frame(None, sr.NEW, [500], [900])
    rows = pd.concat([near, far, few, unnamed], ignore_index=True)

    inside = sr.within_lists(config, rows).set_index(["lists", "models"])
    # the sizes rise with the ranges in one group and fall in the other; two models are too few
    assert inside.loc[("24 nearest", sr.NEW), "spearman_range_size"] == pytest.approx(1)
    assert inside.loc[("spread", sr.ALL), "spearman_range_size"] == pytest.approx(-1)
    assert set(inside.index.get_level_values("lists")) == {"24 nearest", "spread"}
    one = inside.loc[("24 nearest", sr.ALL)]
    assert (one["n"], one["smallest_range_um"], one["largest_size"]) == (5, 60, 90)

    alone = sr.lists_alone(rows).set_index("models")
    new = alone.loc[sr.NEW]
    assert (new["n"], new["lists"]) == (10, 2)  # the model without lists is left out
    # two lists whose sizes do not overlap: the lists alone rank the sizes as two levels can,
    # and the measured range ranks them worse here, because it is wrong inside one group
    assert new["spearman_lists_size"] == pytest.approx(np.sqrt(62.5 / 82.5))
    assert new["spearman_range_size"] == pytest.approx(25 / 33)
    assert (alone.loc[sr.ALL, "n"], alone.loc[sr.ALL, "lists"]) == (12, 3)
    only = sr.lists_alone(near).set_index("models")
    assert np.isnan(only.loc[sr.NEW, "spearman_lists_size"])  # one kind of lists


def test_new_models_are_predicted_from_the_other_families():
    config = config_of()
    sources = config.size_by_range.sources
    assert all(
        s.get("family") for s in sources.values()
    )  # every source names its family
    new = {str(s.family) for s in sources.values() if not s.rule_made_from}
    assert new == {"attention", "GraphSAGE", "message passing"}

    # three families at two lists; the size is twice the range, and the rule gives double
    ranges = {"a": (60.0, 200.0), "b": (80.0, 250.0), "c": (100.0, 300.0)}
    records = []
    for family, (near, far) in ranges.items():
        for lists, r in (("near", near), ("far", far)):
            row = {"threshold": "stated thresholds", "models": sr.NEW, "family": family}
            row |= {"lists": lists, "model": f"{family} {lists}", "range_um": r}
            records.append(row | {"size": 2 * r, "size_by_rule": 4 * r})
    rows = pd.DataFrame(records)
    made = rows.iloc[[0]].assign(models=sr.MADE_FROM, model="made", size=1.0)
    unnamed = rows.iloc[[1]].assign(family=None, model="unnamed", size=1.0)
    held = sr.held_out(config, pd.concat([rows, made, unnamed], ignore_index=True))
    assert (
        len(held) == 6 * 3
    )  # the model the rule was made from and the unnamed one are out
    by = held.set_index(["model", "predictor"])
    # the other families lie on the same power of the range: it predicts every model
    assert by.xs(sr.RANGE, level="predictor")["factor"].to_numpy() == pytest.approx(1)
    assert by.xs(sr.RULE, level="predictor")["factor"].to_numpy() == pytest.approx(2)
    assert not by.xs(sr.RULE, level="predictor")["within_margin"].any()
    # the lists alone: the geometric mean of the other two families at the same lists
    assert by.loc[("a near", sr.LISTS), "size_given"] == pytest.approx(
        np.sqrt(160 * 200)
    )
    assert by.loc[("a near", sr.LISTS), "factor"] == pytest.approx(
        np.sqrt(160 * 200) / 120
    )
    assert by.loc[("c far", sr.LISTS), "factor"] == pytest.approx(
        600 / np.sqrt(400 * 500)
    )
    assert by.loc[("a near", sr.LISTS), "within_margin"]  # a factor of 1.49

    summary = sr.held_out_summary(held).set_index(["lists", "predictor"])
    every = summary.loc[sr.ALL_LISTS]
    assert (every.loc[sr.RANGE, "n"], every.loc[sr.RANGE, "within_margin"]) == (6, 6)
    assert every.loc[sr.RANGE, "closer_than_lists"] == 6
    assert every.loc[sr.RULE, "within_margin"] == 0
    assert every.loc[sr.RULE, "closer_than_lists"] == 0
    assert every.loc[sr.RULE, "mean_factor"] == pytest.approx(2)
    assert pd.isna(every.loc[sr.LISTS, "closer_than_lists"])
    factors = [np.sqrt(160 * 200) / 120, 160 / np.sqrt(120 * 200)]
    factors += [200 / np.sqrt(120 * 160)]
    near = summary.loc["near"]
    assert near.loc[sr.LISTS, "n"] == 3
    assert near.loc[sr.LISTS, "largest_factor"] == pytest.approx(max(factors))
    assert near.loc[sr.LISTS, "median_factor"] == pytest.approx(np.median(factors))
    assert near.loc[sr.LISTS, "mean_factor"] == pytest.approx(
        np.exp(np.mean(np.log(factors)))
    )

    # one family alone: the others give nothing, only the rule is left
    alone = sr.held_out(config, rows[rows["family"] == "a"])
    assert alone[alone["predictor"] != sr.RULE]["factor"].isna().all()
    left = sr.held_out_summary(alone).set_index(["lists", "predictor"])
    assert left.loc[(sr.ALL_LISTS, sr.RANGE), "n"] == 0
    assert left.loc[(sr.ALL_LISTS, sr.RULE), "n"] == 2
    nothing = sr.held_out(config, rows.iloc[:0])
    assert nothing.empty and sr.held_out_summary(nothing).empty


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


def curve_table(models: dict[str, float], **columns: str) -> pd.DataFrame:
    """Recall by piece size of models whose recall is the share of what they look at.

    `models`: name: range in um. The recall is a tenth of the binary logarithm of the piece
    nuclei per (100 um)^2 of squared range, so models with different ranges share one curve,
    and the reading between two sizes on a logarithmic axis is exact.
    """
    rows = []
    for model, r in models.items():
        for m in (20, 40, 80, 160, 320, 640):
            for condition in ("T2", "S2"):
                share = m / (r / 100.0) ** 2
                recall = np.log2(share) / 10 if condition == "T2" else 0.99
                row = {"model": model, "piece_nuclei": m, "condition": condition}
                rows.append({**row, **columns, "recall": recall})
    return pd.DataFrame(rows)


def test_recall_at_equal_shares_and_at_equal_sizes():
    config = config_of()
    stored = config.size_by_range.sources.stored
    # three stored models with a curve; two of them share one at the stated thresholds
    kept = ["proposed", "dense_nopos", "relpos_knn"]
    r = dict(zip(kept, (200.0, 400.0, 100.0), strict=True))
    ranges = range_table({k: r.get(k, 250.0) for k in stored.models})
    sized = stored_sizes({str(m.size): (150.0, 120.0) for m in stored.models.values()})
    names = {str(stored.models[k].curve): r[k] for k in kept}
    rates = ("stated thresholds", "no carcinoma", "another rate")
    table = pd.concat(
        curve_table(names, surroundings_replaced="all", same_rate_on=rate)
        for rate in rates
    )
    rows = sr.model_rows(config, {"stored": sr.Logged(ranges, sized, [table])})
    curve = {"stored": sr.curves(stored.curves, [table])}
    at_160 = curve["stored"].loc[("outline_blocks", "stated thresholds", 160)]
    assert at_160 == pytest.approx(np.log2(40) / 10)
    # the rows of the other condition and of the rate that is not named are left out
    assert len(curve["stored"]) == 3 * 6 * 2

    by = sr.recall_by_share(config, rows, curve)
    assert set(by["model"]) == {
        "outlines, blocks",
        "outlines, all nuclei, no positions",
        "outlines, exact 24 neighbours",
    }
    assert set(by["threshold"]) == {"stated thresholds", "no carcinoma"}
    stated = by[by["threshold"] == "stated thresholds"]
    share = stated[stated["axis"] == sr.SHARE].set_index(["model", "value"])["recall"]
    # at equal shares the two ranges give the same recall: 32 nuclei per (100 um)^2 is 0.5
    assert share["outlines, blocks", 32.0] == pytest.approx(0.5)
    assert share["outlines, all nuclei, no positions", 32.0] == pytest.approx(0.5)
    # the range of 400 um reaches 40 nuclei per (100 um)^2 at most: nothing beyond it
    assert np.isnan(share["outlines, all nuclei, no positions", 48.0])
    size = stated[stated["axis"] == sr.SIZE].set_index(["model", "value"])["recall"]
    assert size["outlines, blocks", 160.0] == pytest.approx(np.log2(40) / 10)
    assert size["outlines, all nuclei, no positions", 160.0] == pytest.approx(
        np.log2(10) / 10
    )

    spread = sr.share_spread(by).set_index(["threshold", "axis", "value"])
    one = spread.loc["stated thresholds"]
    assert one.loc[(sr.SHARE, 32.0), "models"] == 2  # exact 24 is not of the one curve
    assert one.loc[(sr.SHARE, 32.0), "spread"] == pytest.approx(0.0, abs=1e-9)
    assert one.loc[(sr.SIZE, 160.0), "spread"] == pytest.approx(0.2)
    assert one.loc[(sr.SHARE, 48.0), "models"] == 1
    # with the rate on the slides without carcinoma the dense model is not of the one curve
    assert spread.loc[("no carcinoma", sr.SHARE, 32.0), "models"] == 1

    beside = sr.against_the_curve(config, by, spread.reset_index())
    beside = beside.set_index(["threshold", "model"])
    # exact 24 lies on the same curve here, and its range is below the floor of the rule
    near = beside.loc[("stated thresholds", "outlines, exact 24 neighbours")]
    assert near["values"] > 0
    assert abs(near["highest_minus_mean"]) < 1e-9
    assert pd.isna(near["on_the_curve"])
    # the dense model is set against the curve where it is not expected on it
    assert (
        "stated thresholds",
        "outlines, all nuclei, no positions",
    ) not in beside.index
    dense = beside.loc[("no carcinoma", "outlines, all nuclei, no positions")]
    assert abs(dense["highest_minus_mean"]) < 1e-9
    assert dense["on_the_curve"]


def test_a_model_shares_the_curve_at_the_thresholds_it_names():
    always = OmegaConf.create({"one_curve": True})
    stated = OmegaConf.create({"one_curve": ["stated thresholds"]})
    never = OmegaConf.create({"title": "x"})
    for threshold in ("stated thresholds", "no carcinoma"):
        assert sr.shares_the_curve(always, threshold)
        assert not sr.shares_the_curve(never, threshold)
    assert sr.shares_the_curve(stated, "stated thresholds")
    assert not sr.shares_the_curve(stated, "no carcinoma")


def test_a_curve_passes_through_one_half_at_the_recovery_size():
    rows = pd.DataFrame(
        {
            "source": "s",
            "threshold": ["t", "t", "u", "t"],
            "curve": ["a", "b", "a", None],
            "size": 80.0,
        }
    )
    names = ["model", "threshold", "piece_nuclei"]
    index = pd.MultiIndex.from_product([["a", "b"], ["t"], [40, 160]], names=names)
    curve = {"s": pd.Series([0.25, 0.75, 0.5, 0.9], index=index)}
    got = sr.recall_at_the_size(rows, curve)
    # 80 nuclei lie halfway between 40 and 160 on a logarithmic axis
    assert got[0] == pytest.approx(0.5)
    assert got[1] == pytest.approx(0.7)  # a curve of another threshold than the size
    assert np.isnan(got[2])  # no curve at this threshold
    assert np.isnan(got[3])  # no curve of this model


def test_a_new_model_is_set_against_the_mean_curve():
    config = config_of()
    by = pd.DataFrame(
        [
            ("a", True, sr.MADE_FROM, 250.0, 16.0, 0.30),
            ("b", True, sr.MADE_FROM, 300.0, 16.0, 0.40),
            ("a", True, sr.MADE_FROM, 250.0, 32.0, 0.50),
            ("b", True, sr.MADE_FROM, 300.0, 32.0, 0.60),
            ("near", False, sr.NEW, 240.0, 16.0, 0.41),
            ("near", False, sr.NEW, 240.0, 32.0, 0.47),
            ("far", False, sr.NEW, 240.0, 16.0, 0.36),
            ("far", False, sr.NEW, 240.0, 32.0, 0.70),
            ("short", False, sr.NEW, 80.0, 32.0, 0.20),
        ],
        columns=["model", "one_curve", "models", "range_um", "value", "recall"],
    ).assign(threshold="stated thresholds", source="s", axis=sr.SHARE)
    spread = sr.share_spread(by)
    assert spread.set_index("value")["mean"].to_dict() == pytest.approx(
        {16.0: 0.35, 32.0: 0.55}
    )
    beside = sr.against_the_curve(config, by, spread).set_index("model")
    assert beside.loc["near", "lowest_minus_mean"] == pytest.approx(-0.08)
    assert beside.loc["near", "highest_minus_mean"] == pytest.approx(0.06)
    assert beside.loc["near", "on_the_curve"]
    assert not beside.loc["far", "on_the_curve"]  # 0.15 above the mean at 32
    # below the floor of the rule a model is not expected on the curve
    assert pd.isna(beside.loc["short", "on_the_curve"])
    assert beside.loc["short", "lowest_minus_mean"] == pytest.approx(-0.35)


def pair_sizes(values: dict[str, tuple[float, float]]) -> pd.DataFrame:
    """The table `pairs` that model_pairs writes, read back from its file.

    `values`: per model its recovery sizes at the two thresholds; with rows of another
    replacement, of a pair and of the model's own call, which are not read.
    """
    rows = []
    for i, where in enumerate((rbt.STATED, rbt.NEGATIVE, "probability of one half")):
        row = {"quantity": rbt.SIZE, "replaced": "all", "same_rate_on": where}
        for model, pair in values.items():
            size = pair[min(i, 1)]
            own = {**row, "contrast": "", "of": model, "scale": ""}
            rows.append({**own, "value": size, "lo": size - 9, "hi": size + 9})
            near = {**own, "replaced": "450 um"}
            rows.append({**near, "value": size / 2, "lo": 1.0, "hi": size})
        first, second = list(values)[:2]
        pair_row = {**row, "contrast": "pair", "of": f"{second} against {first}"}
        rows.append({**pair_row, "scale": "ratio", "value": 1.6, "lo": 1.2, "hi": 2.0})
    return pd.read_csv(io.StringIO(pd.DataFrame(rows).to_csv(index=False)))


def test_stated_sizes_are_those_of_the_statement():
    config = config_of()
    between = config.size_by_range.sources.between
    titles = [str(m.title) for m in between.models.values()]
    # the ranges that were guessed, and sizes that are found
    ranges = range_table(
        {"outlines_9": 120.0, "outlines_20": 155.0, "outlines_40": 200.0}
    )
    found = {"dilation 9": (100.0, 110.0), "dilation 20": (160.0, 150.0)}
    found |= {"dilation 40": (330.0, 200.0)}
    logged = {"between": sr.Logged(ranges, pair_sizes(found), [])}
    rows = sr.model_rows(config, logged)
    assert set(rows["models"]) == {sr.STATED} and rows["lists"].isna().all()
    assert rows.set_index(["threshold", "model"]).loc[
        ("no carcinoma", titles[2]), "size"
    ] == pytest.approx(200.0)
    stated = sr.stated_sizes(config, rows)
    assert len(stated) == 2 * 3 * 3  # thresholds, models, predictors
    keys = ["threshold", "predictor", "model"]
    given = stated.set_index(keys)["size_given"].sort_index()
    # the statement of 2027-01-01 at 14:45 UTC in the training config radboud_rpv
    statement = {
        ("stated thresholds", sr.RULE): [95, 95, 120],
        ("stated thresholds", "a power of the range"): [114, 157, 216],
        ("stated thresholds", "a power of the distance"): [126, 167, 222],
        ("no carcinoma", sr.RULE): [109, 122, 140],
        ("no carcinoma", "a power of the range"): [118, 154, 201],
        ("no carcinoma", "a power of the distance"): [129, 162, 206],
    }
    for key, sizes in statement.items():
        assert given.loc[key].reindex(titles).round().tolist() == sizes, key
    one = stated.drop_duplicates(["threshold", "model"]).set_index(
        ["threshold", "model"]
    )
    line = one.loc["stated thresholds"].reindex(titles)
    assert line["range_by_line_um"].round().tolist() == [130, 163, 205]
    assert line["range_over_line"].tolist() == pytest.approx(
        [120 / 130.0, 155 / 162.6, 200 / 204.9], abs=2e-3
    )
    assert line["range_on_the_line"].all()  # the guesses lie within 16 % of the line
    # the powers pass through the two models they were made from
    through = config.size_by_range.stated.through
    for of in ("range", "distance"):
        for sizes in through.sizes.values():
            back = sr.power_through(through[of], sizes, np.array(through[of], float))
            assert back.tolist() == pytest.approx([float(s) for s in sizes])
    # against the sizes found
    by = stated.set_index(keys).sort_index()
    rule_40 = by.loc[("stated thresholds", sr.RULE, titles[2])]
    assert rule_40["log_error"] == pytest.approx(np.log(330 / 120))
    assert rule_40["factor"] == pytest.approx(330 / 120)
    assert not rule_40["within_margin"] and not rule_40["inside_interval"]
    power_20 = by.loc[("stated thresholds", "a power of the range", titles[1])]
    assert power_20["factor"] == pytest.approx(160 / 157.02, abs=1e-3)
    assert (
        power_20["within_margin"] and power_20["inside_interval"]
    )  # 157 in 151 to 169
    summary = sr.stated_summary(stated).set_index(["threshold", "predictor"])
    rule = summary.loc[("stated thresholds", sr.RULE)]
    assert rule["n"] == 3 and rule["within_margin"] == 1  # 100 / 95; not 160 / 95
    assert rule["largest_factor"] == pytest.approx(330 / 120)
    errors = np.log([100 / 95, 160 / 95, 330 / 120])
    assert rule["mean_log_error"] == pytest.approx(errors.mean())
    assert rule["mean_factor"] == pytest.approx(np.exp(errors.mean()))
    assert summary.loc["stated thresholds", "closest"].sum() == 3
    assert summary.loc[("stated thresholds", sr.RULE), "closest"] == 1  # dilation 9
    # a model whose range leaves the line by more than 16 %
    ranges = range_table(
        {"outlines_9": 152.0, "outlines_20": 155.0, "outlines_40": 171.0}
    )
    logged = {"between": sr.Logged(ranges, pair_sizes(found), [])}
    off = sr.stated_sizes(config, sr.model_rows(config, logged))
    off = off.drop_duplicates("model").set_index("model").reindex(titles)
    assert off["range_on_the_line"].tolist() == [False, True, False]


def test_stated_sizes_leave_the_counts_of_the_new_models_alone():
    config = config_of()
    ranges = range_table({"outlines_1": 89.0, "outlines_85": 277.0})
    ranges = pd.concat([ranges, range_table({"texture_1": 76.0, "texture_85": 241.0})])
    sizes = reach_sizes({"outlines, dilation 85": (324.0, 282.0)})
    reach = {"reach": sr.Logged(ranges, sizes, [])}
    between_ranges = range_table(
        {"outlines_9": 120.0, "outlines_20": 155.0, "outlines_40": 200.0}
    )
    found = {"dilation 9": (100.0, 110.0), "dilation 20": (160.0, 150.0)}
    found |= {"dilation 40": (330.0, 200.0)}
    both = reach | {"between": sr.Logged(between_ranges, pair_sizes(found), [])}
    alone, together = sr.model_rows(config, reach), sr.model_rows(config, both)
    assert (together["models"] == sr.STATED).sum() == 2 * 3
    for table in (sr.lists_alone, lambda rows: sr.held_out(config, rows)):
        pd.testing.assert_frame_equal(table(alone), table(together))
    pd.testing.assert_frame_equal(
        sr.within_lists(config, alone), sr.within_lists(config, together)
    )
    new = sr.rule_summary(config, together)
    kept = new[new["models"] != sr.STATED].reset_index(drop=True)
    before = sr.rule_summary(config, alone).reindex(columns=kept.columns)
    pd.testing.assert_frame_equal(kept, before, check_dtype=False)
    assert new.loc[new["models"] == sr.STATED, "n"].tolist() == [3, 3]
    # without a model of this kind the tables are empty and have their columns
    none = sr.stated_sizes(config, alone)
    assert none.empty and "size_given" in none.columns
    assert sr.stated_summary(none).empty
