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
                        "models": MADE_FROM if source.rule_made_from else NEW,
                        "model": str(m.title),
                        "curve": m.get("curve"),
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
