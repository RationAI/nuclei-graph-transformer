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

    python -m postprocessing.context_paper.size_by_range
"""

import json
from pathlib import Path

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


def logged(config: DictConfig) -> dict[str, DictConfig]:
    """The sources whose runs are named."""
    sources = config.size_by_range.sources
    return {
        str(name): s
        for name, s in sources.items()
        if s.ranges.run is not None and s.sizes.run is not None
    }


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


def sizes(spec: DictConfig, table: pd.DataFrame) -> pd.DataFrame:
    """Recovery size, lo and hi per (model, threshold), from a table described by `spec`."""
    for column, value in spec.where.items():
        table = table[table[str(column)] == value]
    theirs = {str(v): str(k) for k, v in spec.thresholds.items()}
    table = table[table[str(spec.threshold_column)].isin(theirs)]
    out = pd.DataFrame(
        {
            "model": table[str(spec.model_column)].astype(str),
            "threshold": table[str(spec.threshold_column)].map(theirs),
        }
    )
    for ours, column in zip(("size", "size_lo", "size_hi"), spec.columns, strict=True):
        out[ours] = table[str(column)].astype(float)
    out = out.set_index(["model", "threshold"])
    assert out.index.is_unique, "several recovery sizes per model and threshold"
    return out


def predicted(rule: DictConfig, range_um: NDArray | float) -> NDArray:
    """The recovery size that a rule gives for a range."""
    r = np.asarray(range_um, float)
    if str(rule.form) == "square":
        return np.maximum(float(rule.floor), float(rule.coefficient) * r**2)
    assert str(rule.form) == "line", rule.form
    return float(rule.intercept) + float(rule.slope) * r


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


def model_rows(
    config: DictConfig, tables: dict[str, tuple[pd.DataFrame, pd.DataFrame]]
) -> pd.DataFrame:
    """One row per model and threshold: range, recovery size and what the rule gives.

    `tables`: per source its tables of ranges and of recovery sizes, as logged.
    """
    c = config.size_by_range
    margin = float(c.margin)
    rows = []
    for name, (range_table, size_table) in tables.items():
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


def stage_analyze(config: DictConfig, out: Path) -> set[str]:
    """Writes the tables; returns the runs they were read from."""
    sources = logged(config)
    assert sources, "no source with logged runs"
    tables = {
        name: (
            logged_table(s.ranges.run, "ranges.csv"),
            logged_table(s.sizes.run, s.sizes.table),
        )
        for name, s in sources.items()
    }
    dimension = piece_dimension(config)
    rows = model_rows(config, tables)
    for column in ("size", "size_lo", "size_hi", "size_by_rule"):
        name = column.replace("size", "across_um", 1)
        rows[name] = across(dimension, rows[column].to_numpy())
    summary = rule_summary(config, rows)
    rows.to_csv(out / "sizes_by_range.csv", index=False)
    summary.to_csv(out / "rule_summary.csv", index=False)
    dimension.to_csv(out / "piece_dimension.csv", index=False)
    settings = OmegaConf.to_container(config.size_by_range, resolve=True)
    (out / "settings.json").write_text(json.dumps(settings, indent=1))
    pd.set_option("display.width", 250)
    print(rows.round(2).to_string())
    print(summary.round(3).to_string())
    print(dimension.round(1).to_string())
    return {str(s[k].run) for s in sources.values() for k in ("ranges", "sizes")}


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
