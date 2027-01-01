"""Does the range of a model give the tumour size at which it finds a piece? (context paper).

The range of a model is how far away the nuclei lie that move its decision (`jacobian_range`,
um). Its recovery size is the number of carcinoma nuclei a piece of tumour must hold before half
of it is found with benign tissue everywhere else (`natural_foci` for the stored models,
`reach_by_token` for the models that differ in their reach alone). Both are read from logged
runs. A rule that gives the size from the range was written down from the stored models before
the others were read (`size_by_range.rule`; the dated statement is in the config of
`jacobian_range_reach`). Here every model is set against that rule: a model counts as predicted
if its recovery size lies within the margin of the rule, and the rule as carried over to the
models it was not made from if the stated share of them is predicted and their ranges and sizes
rank alike. A source whose runs are not named yet is left out.

The recovery size is also given as a length: the greatest dimension of the sweep's pieces of
that many nuclei (median over the pieces, between the sizes of the sweep on logarithmic axes).

The share. If a piece is found once it fills a fixed share of what a model looks at, the recall
depends on the piece size divided by the squared range, and the curves of models with different
ranges fall on one curve. The recall of every model with a logged curve is therefore given at
equal piece nuclei per (100 um)^2 of squared range beside the recall at equal piece size, with
the spread over the models that are expected to share a curve (`one_curve`, which may name the
thresholds at which a model is); every other model is set against the mean of those curves, and
one above the floor of the rule counts as on the curve within a margin. A curve has to pass
through one half at the recovery size of its model, or the two were read at different thresholds.

The lists. The lists of neighbors say what a model may look at (`lists` of a model); the range is
measured on the trained model. What the measurement tells beyond the lists is read in two ways:
the rank agreement of range and size among the models that share their lists, and the rank
agreement of the sizes with the lists alone, for which every model gets the mean range of the
models that share its lists. And as predictions: every model new to the rule is predicted from
the new models of the other families (`family` of a source; its seeds and tokens are held out
together), by the rule as it was written, by the lists alone and by a power of the measured
range.

Stated sizes. For the models of a source with `stated`, the recovery sizes were written down
before the models were read (`size_by_range.stated`): the rule as written, a power of the
measured range and a power of the root mean square distance of the neighbors, which is known
without a training. Each is set against the size that was found. These models are no part of the
counts over the models new to the rule.

    python -m postprocessing.context_paper.size_by_range
"""

import json
from collections.abc import Iterable
from pathlib import Path
from typing import NamedTuple

import hydra
import numpy as np
import pandas as pd
from numpy.typing import NDArray
from omegaconf import DictConfig, OmegaConf
from rationai.mlkit import autolog, with_cli_args
from rationai.mlkit.lightning.loggers import MLFlowLogger
from scipy.spatial.distance import pdist

import postprocessing.context_paper.piece_size_sweep as ps
import postprocessing.transplants.context_transplant as ct_mod
from postprocessing.common import results_folder
from postprocessing.privacy import check_private
from postprocessing.stats import spearman


MADE_FROM = "the rule was made from them"
NEW = "new to the rule"
STATED = "sizes stated before they were read"
ALL = "all models"
ALL_LISTS = "all lists"
RULE = "the rule as written"
LISTS = "the lists alone"
RANGE = "a power of the range"
SHARE = "piece nuclei per (100 um)^2 of squared range"
SIZE = "piece nuclei"


class Logged(NamedTuple):
    """The logged tables of a source: ranges, recovery sizes and recall by piece size."""

    ranges: pd.DataFrame
    sizes: pd.DataFrame
    curves: list[pd.DataFrame]


def logged(config: DictConfig) -> dict[str, DictConfig]:
    """The sources whose runs are named."""
    out = {}
    for name, s in config.size_by_range.sources.items():
        if s.ranges.run is None or s.sizes.run is None:
            continue
        missing = [c.table for c in s.get("curves", []) if c.run is None]
        assert not missing, f"{name}: name the run of the curves {missing}"
        out[str(name)] = s
    return out


def logged_table(run: str, artifact: str) -> pd.DataFrame:
    return pd.read_csv(ps.downloaded(str(run), str(artifact)))


def ranges(config: DictConfig, table: pd.DataFrame) -> pd.DataFrame:
    """Range, lo and hi per model, from the table `ranges` of `jacobian_range`."""
    r = config.size_by_range.range
    keep = (
        (table["influence_of"] == str(r.influence_of))
        & (table["surroundings"] == str(r.surroundings))
        & (table["quantity"] == str(r.quantity))
    )
    out = table[keep].set_index("model")[["value", "lo", "hi"]]
    assert out.index.is_unique, "several ranges per model"
    return out.rename(columns={"value": "range_um", "lo": "range_lo", "hi": "range_hi"})


def named(spec: DictConfig, table: pd.DataFrame) -> pd.DataFrame:
    """The rows of a logged table that `spec` asks for, with model and threshold as named here.

    `spec.where`: the values of the rows that are read (null: the rows without a value);
    `spec.model`: the name of the model as a format of the columns; `spec.thresholds`: per
    threshold here its name in the column `spec.threshold_column`, or `spec.threshold`: the
    one threshold of all the rows.
    """
    for column, value in spec.where.items():
        values = table[str(column)]
        table = table[values.isna() if value is None else values == value]
    if spec.get("threshold_column") is None:
        threshold = pd.Series(str(spec.threshold), index=table.index)
    else:
        theirs = {str(v): str(k) for k, v in spec.thresholds.items()}
        table = table[table[str(spec.threshold_column)].isin(theirs)]
        threshold = table[str(spec.threshold_column)].map(theirs)
    model = [str(spec.model).format(**row) for row in table.to_dict("records")]
    return table.assign(model=model, threshold=threshold)


def sizes(spec: DictConfig, table: pd.DataFrame) -> pd.DataFrame:
    """Recovery size, lo and hi per (model, threshold), from a table described by `spec`."""
    table = named(spec, table)
    out = table[["model", "threshold"]].copy()
    for ours, column in zip(("size", "size_lo", "size_hi"), spec.columns, strict=True):
        out[ours] = table[str(column)].astype(float)
    out = out.set_index(["model", "threshold"])
    assert out.index.is_unique, "several recovery sizes per model and threshold"
    return out


def curves(specs: Iterable[DictConfig], tables: Iterable[pd.DataFrame]) -> pd.DataFrame:
    """Recall per (model, threshold, piece nuclei), from tables of recall by piece size."""
    columns = ["model", "threshold", "piece_nuclei", "recall"]
    parts = [named(s, t)[columns] for s, t in zip(specs, tables, strict=True)]
    out = pd.concat(parts) if parts else pd.DataFrame(columns=columns)
    out = out.set_index(columns[:3])["recall"].astype(float)
    assert out.index.is_unique, "several recalls per model, threshold and size"
    return out.sort_index()


def predicted(rule: DictConfig, range_um: NDArray | float) -> NDArray:
    """The recovery size that a rule gives for a range."""
    r = np.asarray(range_um, float)
    if str(rule.form) == "square":
        return np.maximum(float(rule.floor), float(rule.coefficient) * r**2)
    assert str(rule.form) == "line", rule.form
    return float(rule.intercept) + float(rule.slope) * r


def shares_the_curve(model: DictConfig, threshold: str) -> bool:
    """Whether a model is expected on the curve that models share, at a threshold.

    `one_curve` of the model: true (at every threshold) or the thresholds at which it is.
    """
    one = model.get("one_curve", False)
    if isinstance(one, bool):
        return one
    return threshold in {str(t) for t in one}


def greatest_dimensions(
    units: pd.DataFrame, members: pd.DataFrame, xy: NDArray
) -> pd.DataFrame:
    """Per piece size: the greatest dimension of the pieces (um), median and quartiles."""
    size = units.set_index("unit")["m"]
    rows = []
    for unit, g in members.groupby("unit")["gid"]:
        points = np.asarray(xy[np.sort(g.to_numpy())], float)
        rows.append({"piece_nuclei": int(size[unit]), "d": float(pdist(points).max())})
    d = pd.DataFrame(rows).groupby("piece_nuclei")["d"]
    return pd.DataFrame(
        {
            "pieces": d.size(),
            "greatest_dimension_um": d.median(),
            "quartile_1": d.quantile(0.25),
            "quartile_3": d.quantile(0.75),
        }
    ).reset_index()


def piece_dimension(config: DictConfig) -> pd.DataFrame:
    folder = ps.sweep_dir(config, "units")
    units = pd.read_parquet(folder / "units.parquet")
    members = pd.read_parquet(folder / "target_members.parquet")
    return greatest_dimensions(units, members, ct_mod.load_array(config, "xy"))


def across(dimension: pd.DataFrame, nuclei: NDArray | float) -> NDArray:
    """Greatest dimension of a piece of that many nuclei; NaN outside the sweep's sizes."""
    m = np.log(dimension["piece_nuclei"].to_numpy(float))
    d = np.log(dimension["greatest_dimension_um"].to_numpy(float))
    n = np.asarray(nuclei, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.exp(np.interp(np.log(n), m, d, left=np.nan, right=np.nan))


def model_rows(config: DictConfig, tables: dict[str, Logged]) -> pd.DataFrame:
    """One row per model and threshold: range, recovery size and what the rule gives.

    `tables`: per source its tables as logged.
    """
    c = config.size_by_range
    margin = float(c.margin)
    rows = []
    for name, (range_table, size_table, _) in tables.items():
        source = c.sources[name]
        kind = MADE_FROM if source.rule_made_from else NEW
        if source.get("stated", False):
            assert not source.rule_made_from, f"{name}: stated and made from"
            kind = STATED
        rng, siz = ranges(config, range_table), sizes(source.sizes, size_table)
        for model, m in source.models.items():
            assert model in rng.index, f"{name}: no range of {model}"
            for threshold, rule in c.rule.items():
                key = (str(m.size), str(threshold))
                assert key in siz.index, f"{name}: no recovery size of {key}"
                found, given = (
                    siz.loc[key],
                    float(predicted(rule, rng.loc[model, "range_um"])),
                )
                ratio = float(found["size"]) / given
                rows.append(
                    {
                        "threshold": str(threshold),
                        "source": name,
                        "models": kind,
                        "model": str(m.title),
                        "curve": m.get("curve"),
                        "lists": m.get("lists"),
                        "distance_um": m.get("distance_um"),
                        "family": source.get("family"),
                        "one_curve": shares_the_curve(m, str(threshold)),
                        **rng.loc[model].to_dict(),
                        **found.to_dict(),
                        "size_by_rule": given,
                        "size_over_rule": ratio,
                        "predicted": bool(1 / margin <= ratio <= margin),
                    }
                )
    return pd.DataFrame(rows)


def rule_summary(config: DictConfig, rows: pd.DataFrame) -> pd.DataFrame:
    """Per threshold and kind of model: how many the rule predicts, and the rank agreement."""
    c = config.size_by_range.carried_over
    out = []
    for (threshold, kind), g in rows.groupby(["threshold", "models"], sort=False):
        rho = spearman(g["range_um"].to_numpy(), g["size"].to_numpy())
        share = float(g["predicted"].mean())
        row = {"threshold": threshold, "models": kind, "n": len(g)}
        row |= {"predicted": int(g["predicted"].sum()), "share_predicted": share}
        row |= {"spearman_range_size": rho}
        row |= {"smallest_size_over_rule": float(g["size_over_rule"].min())}
        row |= {"largest_size_over_rule": float(g["size_over_rule"].max())}
        if kind == NEW and len(g) >= int(c.models):
            row["carried_over"] = bool(
                share >= float(c.share) and rho > float(c.spearman)
            )
        out.append(row)
    return pd.DataFrame(out)


def within_lists(config: DictConfig, rows: pd.DataFrame) -> pd.DataFrame:
    """Per threshold and lists of neighbors: do range and size rank alike among their models?

    Among models that share their lists, the agreement of range and size is what the measured
    range tells beyond the lists. Given for all models of the lists and for those new to the
    rule; fewer than `within_lists.models` are left out, and so is a model without `lists`.
    """
    least = int(config.size_by_range.within_lists.models)
    columns = ["threshold", "lists", "models", "n", "spearman_range_size"]
    columns += [
        "smallest_range_um",
        "largest_range_um",
        "smallest_size",
        "largest_size",
    ]
    out = []
    for (threshold, lists), g in rows.groupby(["threshold", "lists"], sort=False):
        for which, part in ((ALL, g), (NEW, g[g["models"] == NEW])):
            if len(part) < least:
                continue
            r, s = part["range_um"].to_numpy(), part["size"].to_numpy()
            row = {"threshold": threshold, "lists": lists, "models": which}
            row |= {"n": len(part), "spearman_range_size": spearman(r, s)}
            row |= {"smallest_range_um": float(r.min())}
            row |= {"largest_range_um": float(r.max())}
            row |= {"smallest_size": float(s.min()), "largest_size": float(s.max())}
            out.append(row)
    return pd.DataFrame(out, columns=columns)


def lists_alone(rows: pd.DataFrame) -> pd.DataFrame:
    """Per threshold: how the sizes rank with the measured range and with the lists alone.

    The lists alone: every model gets the mean range of the models that share its lists. With
    one kind of lists there is nothing to rank (NaN).
    """
    columns = ["threshold", "models", "n", "lists"]
    columns += ["spearman_range_size", "spearman_lists_size"]
    out = []
    named = rows[rows["lists"].notna()]
    for threshold, g in named.groupby("threshold", sort=False):
        for which, part in ((ALL, g), (NEW, g[g["models"] == NEW])):
            kinds = int(part["lists"].nunique())
            r, s = part["range_um"].to_numpy(), part["size"].to_numpy()
            of_lists = part.groupby("lists")["range_um"].transform("mean").to_numpy()
            row = {"threshold": threshold, "models": which, "n": len(part)}
            row |= {"lists": kinds, "spearman_range_size": spearman(r, s)}
            row |= {
                "spearman_lists_size": spearman(of_lists, s) if kinds > 1 else np.nan
            }
            out.append(row)
    return pd.DataFrame(out, columns=columns)


def held_out(config: DictConfig, rows: pd.DataFrame) -> pd.DataFrame:
    """Every model new to the rule, predicted from the new models of the other families.

    Three predictions of its recovery size: the rule as it was written (nothing is fitted), the
    lists alone (the geometric mean of the sizes of the other families' models that share its
    lists) and a power of the measured range (a line in logarithms through the other families'
    models). The seeds and tokens of a family are held out together. `factor`: found over given
    or given over found, whichever is above one; NaN where the other families give nothing.
    """
    margin = float(config.size_by_range.margin)
    named = rows[rows["family"].notna() & rows["lists"].notna()]
    new = named[named["models"] == NEW]
    keep = ["threshold", "family", "lists", "model", "range_um", "size"]
    columns = [*keep, "predictor", "size_given", "factor", "within_margin"]
    out = []
    for (threshold, family), held in new.groupby(["threshold", "family"], sort=False):
        rest = new[(new["threshold"] == threshold) & (new["family"] != family)]
        log_size = np.log(rest["size"])
        of_lists = np.exp(log_size.groupby(rest["lists"]).mean())
        by_range = pd.Series(np.nan, index=held.index)
        if rest["range_um"].nunique() > 1:
            slope, intercept = np.polyfit(np.log(rest["range_um"]), log_size, 1)
            by_range = np.exp(intercept + slope * np.log(held["range_um"]))
        given = {RULE: held["size_by_rule"], LISTS: held["lists"].map(of_lists)}
        for predictor, size in (given | {RANGE: by_range}).items():
            out.append(held[keep].assign(predictor=predictor, size_given=size))
    if not out:
        return pd.DataFrame(columns=columns)
    table = pd.concat(out, ignore_index=True)
    ratio = (table["size_given"] / table["size"]).astype(float)
    table["factor"] = np.exp(np.abs(np.log(ratio)))
    table["within_margin"] = table["factor"] <= margin
    return table[columns]


def held_out_summary(held: pd.DataFrame) -> pd.DataFrame:
    """Per threshold, lists and predictor: how close the predictions of `held_out` come.

    `n`: the models with a prediction; `mean_factor`: the geometric mean of their factors;
    `closer_than_lists`: the models for which the prediction comes closer than the lists alone.
    """
    columns = ["threshold", "lists", "predictor", "n", "within_margin"]
    columns += ["mean_factor", "median_factor", "largest_factor", "closer_than_lists"]
    if held.empty:
        return pd.DataFrame(columns=columns)
    out = []
    for lists, part in ((ALL_LISTS, held), *held.groupby("lists", sort=False)):
        keys = ["threshold", "predictor"]
        wide = part.pivot(index=["threshold", "model"], columns="predictor")["factor"]
        for (threshold, predictor), g in part.groupby(keys, sort=False):
            f = g["factor"].dropna()
            row = {"threshold": threshold, "lists": lists, "predictor": predictor}
            row |= {"n": len(f), "within_margin": int(g["within_margin"].sum())}
            if len(f):
                row |= {"mean_factor": float(np.exp(np.log(f).mean()))}
                row |= {"median_factor": float(f.median())}
                row |= {"largest_factor": float(f.max())}
            if predictor != LISTS and LISTS in wide:
                w = wide.loc[threshold]
                row["closer_than_lists"] = int((w[predictor] < w[LISTS]).sum())
            out.append(row)
    return pd.DataFrame(out, columns=columns)


def power_through(
    x: list[float], y: list[float], at: NDArray[np.float64] | pd.Series
) -> NDArray[np.float64]:
    """The power of x that passes through two points (x, y), at the values `at`."""
    (x0, x1), (y0, y1) = (float(v) for v in x), (float(v) for v in y)
    exponent = np.log(y1 / y0) / np.log(x1 / x0)
    return y0 * (np.asarray(at, float) / x0) ** exponent


def stated_sizes(config: DictConfig, rows: pd.DataFrame) -> pd.DataFrame:
    """The models whose sizes were stated before they were read, against every stated size.

    Per model, threshold and predictor the size that was given: by the rule as written, and by
    every power of `stated.predictors`, which passes through the two models of
    `stated.through` and is a power of the measured range of the model or of the root mean
    square distance of its neighbors (`distance_um`). `log_error`: the absolute logarithm of
    given over found; `factor` its exponential. `inside_interval` (no stated criterion): the
    size given lies inside the interval of the size found. `range_by_line_um`: the range that
    the distance gives on the line through the same two models; a measured range within
    `stated.line_within` of it leaves the two powers untold apart (`range_on_the_line`).
    """
    c = config.size_by_range
    keep = ["threshold", "model", "distance_um", "range_um", "range_lo", "range_hi"]
    line_columns = ["range_by_line_um", "range_over_line", "range_on_the_line"]
    found = ["size", "size_lo", "size_hi"]
    columns = [*keep, *line_columns, *found, "predictor", "size_given", "log_error"]
    columns += ["factor", "within_margin", "inside_interval"]
    models = rows[rows["models"] == STATED]
    if models.empty:
        return pd.DataFrame(columns=columns)
    through, distance = c.stated.through, models["distance_um"].astype(float)
    assert distance.notna().all(), "a model with stated sizes needs its distance_um"
    assert set(through.sizes) == set(c.rule), "the thresholds of the rule"
    by_line = power_through(through.distance, through.range, distance)
    base = models[[*keep, *found]].assign(range_by_line_um=by_line)
    base["range_over_line"] = base["range_um"] / by_line
    base["range_on_the_line"] = (base["range_over_line"] - 1).abs() <= float(
        c.stated.line_within
    )
    out = [base.assign(predictor=RULE, size_given=models["size_by_rule"])]
    of_model = {"range": models["range_um"].astype(float), "distance": distance}
    for name, of in c.stated.predictors.items():
        size = pd.Series(np.nan, index=models.index)
        for threshold, sizes_through in through.sizes.items():
            here = models["threshold"] == str(threshold)
            x = of_model[str(of)][here]
            size[here] = power_through(through[str(of)], sizes_through, x)
        out.append(base.assign(predictor=str(name), size_given=size))
    table = pd.concat(out, ignore_index=True)
    ratio = (table["size_given"] / table["size"]).astype(float)
    table["log_error"] = np.abs(np.log(ratio))
    table["factor"] = np.exp(table["log_error"])
    table["within_margin"] = table["factor"] <= float(c.margin)
    table["inside_interval"] = table["size_given"].between(
        table["size_lo"], table["size_hi"]
    )
    return table[columns]


def stated_summary(stated: pd.DataFrame) -> pd.DataFrame:
    """Per threshold and predictor: how close the stated sizes of `stated_sizes` come.

    `n`: the models with a size found; `mean_log_error` over them, with `mean_factor` its
    exponential; `closest`: the models for which this predictor comes closest of all.
    """
    columns = ["threshold", "predictor", "n", "within_margin", "inside_interval"]
    columns += ["mean_log_error", "mean_factor", "largest_factor", "closest"]
    if stated.empty:
        return pd.DataFrame(columns=columns)
    wide = stated.pivot(index=["threshold", "model"], columns="predictor")["log_error"]
    best = wide.dropna(how="all").idxmin(axis=1)
    out = []
    for (threshold, predictor), g in stated.groupby(
        ["threshold", "predictor"], sort=False
    ):
        e = g["log_error"].dropna()
        row = {"threshold": threshold, "predictor": predictor, "n": len(e)}
        row |= {"within_margin": int(g["within_margin"].sum())}
        row |= {"inside_interval": int(g["inside_interval"].sum())}
        if len(e):
            row |= {"mean_log_error": float(e.mean())}
            row |= {"mean_factor": float(np.exp(e.mean()))}
            row |= {"largest_factor": float(np.exp(e.max()))}
        at_threshold = best[best.index.get_level_values("threshold") == threshold]
        row["closest"] = int((at_threshold == predictor).sum())
        out.append(row)
    return pd.DataFrame(out, columns=columns)


def at(x: NDArray, recall: NDArray, grid: list[float]) -> NDArray:
    """Recall at the values of `grid`, between the points on a logarithmic axis; NaN outside."""
    return np.interp(np.log(grid), np.log(x), recall, left=np.nan, right=np.nan)


def recall_at_the_size(rows: pd.DataFrame, curve: dict[str, pd.Series]) -> NDArray:
    """The recall that the curve of every model has at its recovery size; NaN without a curve.

    One half where the curve and the recovery size were read at the same threshold.
    """
    out = []
    for r in rows.to_dict("records"):
        key = (r["curve"], r["threshold"])
        if r["curve"] is None or key not in curve[r["source"]].index.droplevel(2):
            out.append(np.nan)
            continue
        g = curve[r["source"]].loc[key]
        out.append(float(at(g.index.to_numpy(float), g.to_numpy(), [r["size"]])[0]))
    return np.array(out)


def recall_by_share(
    config: DictConfig, rows: pd.DataFrame, curve: dict[str, pd.Series]
) -> pd.DataFrame:
    """Recall of every model with a curve at equal shares and at equal piece sizes.

    `curve`: per source the recall per (model, threshold, piece nuclei). `axis` says what the
    value is: piece nuclei per (100 um)^2 of squared range, or piece nuclei.
    """
    c = config.size_by_range.share
    grids = {SHARE: [float(x) for x in c.grid], SIZE: [float(m) for m in c.sizes]}
    out = []
    for r in rows.itertuples():
        key = (r.curve, r.threshold)
        if r.curve is None or key not in curve[r.source].index.droplevel(2):
            continue
        g = curve[r.source].loc[key]
        m = g.index.to_numpy(float)
        x = {SHARE: m / (r.range_um / 100.0) ** 2, SIZE: m}
        info = {"threshold": r.threshold, "source": r.source, "models": r.models}
        info |= {"model": r.model, "one_curve": r.one_curve, "range_um": r.range_um}
        for axis, grid in grids.items():
            for value, recall in zip(
                grid, at(x[axis], g.to_numpy(), grid), strict=True
            ):
                out.append({**info, "axis": axis, "value": value, "recall": recall})
    return pd.DataFrame(out)


def share_spread(by_share: pd.DataFrame) -> pd.DataFrame:
    """Per threshold, axis and value: the recall of the models that share a curve."""
    one = by_share[by_share["one_curve"] & by_share["recall"].notna()]
    g = one.groupby(["threshold", "axis", "value"], sort=False)["recall"]
    out = g.agg(models="size", mean="mean", lowest="min", highest="max").reset_index()
    return out.assign(spread=out["highest"] - out["lowest"])


def against_the_curve(
    config: DictConfig, by_share: pd.DataFrame, spread: pd.DataFrame
) -> pd.DataFrame:
    """Every model outside `one_curve` against the mean curve, at equal shares.

    A model whose range lies above the floor of the rule is on the curve if its recall differs
    from the mean by no more than `share.margin` wherever both are known.
    """
    c = config.size_by_range
    stated = next(r for r in c.rule.values() if str(r.form) == "square")
    floor_range = (float(stated.floor) / float(stated.coefficient)) ** 0.5
    mean = spread[spread["axis"] == SHARE].set_index(["threshold", "value"])["mean"]
    others = by_share[~by_share["one_curve"] & (by_share["axis"] == SHARE)]
    out = []
    keys = ["threshold", "source", "models", "model", "range_um"]
    for key, g in others.groupby(keys, sort=False):
        d = (
            g["recall"].to_numpy()
            - mean.reindex(
                pd.MultiIndex.from_arrays([g["threshold"], g["value"]])
            ).to_numpy()
        )
        d = d[np.isfinite(d)]
        row = dict(zip(keys, key, strict=True)) | {"values": len(d)}
        if len(d):
            row |= {"lowest_minus_mean": float(d.min())}
            row |= {"highest_minus_mean": float(d.max())}
            if row["range_um"] >= floor_range:
                row["on_the_curve"] = bool(np.abs(d).max() <= float(c.share.margin))
        out.append(row)
    return pd.DataFrame(out)


def stage_analyze(config: DictConfig, out: Path) -> set[str]:
    """Writes the tables; returns the runs they were read from."""
    c = config.size_by_range
    sources = logged(config)
    assert sources, "no source with logged runs"
    tables = {
        name: Logged(
            logged_table(s.ranges.run, "ranges.csv"),
            logged_table(s.sizes.run, s.sizes.table),
            [logged_table(spec.run, spec.table) for spec in s.get("curves", [])],
        )
        for name, s in sources.items()
    }
    dimension = piece_dimension(config)
    rows = model_rows(config, tables)
    for column in ("size", "size_lo", "size_hi", "size_by_rule"):
        name = column.replace("size", "across_um", 1)
        rows[name] = across(dimension, rows[column].to_numpy())
    summary = rule_summary(config, rows)
    curve = {
        name: curves(sources[name].get("curves", []), t.curves)
        for name, t in tables.items()
    }
    rows["recall_at_size"] = recall_at_the_size(rows, curve)
    off = rows[(rows["recall_at_size"] - 0.5).abs() > float(c.half_within)]
    columns = ["source", "model", "threshold", "recall_at_size"]
    assert off.empty, (
        f"curves of another threshold than the sizes: {off[columns].to_dict('records')}"
    )
    by_share = recall_by_share(config, rows, curve)
    spread = share_spread(by_share)
    beside = against_the_curve(config, by_share, spread)
    named_tables = {"sizes_by_range": rows, "rule_summary": summary}
    named_tables |= {"within_lists": within_lists(config, rows)}
    named_tables |= {"lists_alone": lists_alone(rows)}
    held = held_out(config, rows)
    named_tables |= {"held_out": held, "held_out_summary": held_out_summary(held)}
    stated = stated_sizes(config, rows)
    named_tables |= {"stated_sizes": stated, "stated_summary": stated_summary(stated)}
    named_tables |= {"piece_dimension": dimension, "recall_by_share": by_share}
    named_tables |= {"share_spread": spread, "against_the_curve": beside}
    pd.set_option("display.width", 250)
    for name, table in named_tables.items():
        table.to_csv(out / f"{name}.csv", index=False)
        print(f"== {name}\n{table.round(3).to_string()}", flush=True)
    settings = OmegaConf.to_container(c, resolve=True)
    (out / "settings.json").write_text(json.dumps(settings, indent=1))
    runs = {str(s[k].run) for s in sources.values() for k in ("ranges", "sizes")}
    return runs | {str(c.run) for s in sources.values() for c in s.get("curves", [])}


@with_cli_args(["+postprocessing=context_paper/size_by_range"])
@hydra.main(
    config_path="../../configs", config_name="postprocessing", version_base=None
)
@autolog
def main(config: DictConfig, logger: MLFlowLogger) -> None:
    with results_folder(logger) as out:
        runs = stage_analyze(config, out)
        check_private(out, run_ids=ct_mod.run_ids(config) | runs)


if __name__ == "__main__":
    main()
