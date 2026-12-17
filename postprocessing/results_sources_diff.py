"""Compares two results of results_sources after the runs of one configuration changed.

Takes the scores and paired differences of both output folders and rebuilds the differences in
every bootstrap resample from their replicates.npz, to count the resamples at or across zero.
Writes old_vs_new_configurations.csv, old_vs_new_comparisons.csv, zero_crossings.csv and report.md.

    python -m postprocessing.results_sources_diff old_dir=<folder> new_dir=<folder> output_dir=<folder>
"""

import json
from pathlib import Path

import hydra
import numpy as np
import pandas as pd
from omegaconf import DictConfig
from rationai.mlkit import with_cli_args


def old_vs_new(
    old: pd.DataFrame, new: pd.DataFrame, keys: list[str], values: list[str]
) -> pd.DataFrame:
    """Both tables side by side, with the changes of the numeric `values`."""
    table = old.merge(new, on=keys, suffixes=("_old", "_new"), validate="1:1")
    for v in values:
        table[f"{v}_change"] = table[f"{v}_new"] - table[f"{v}_old"]
    return table


def zero_crossings(folder: Path, comparisons: pd.DataFrame, tag: str) -> pd.DataFrame:
    """Per paired difference, the resamples in which it is zero or has the other sign."""
    replicates = np.load(folder / "replicates.npz")
    names = replicates["configurations"]
    rows = []
    for c in comparisons.itertuples():
        differences = sum(
            float(weight) * replicates[c.metric][names == name].mean(0)
            for name, weight in json.loads(c.weights).items()
        )
        wrong = differences <= 0 if c.difference > 0 else differences >= 0
        rows.append(
            {
                "run": tag,
                "comparison": c.comparison,
                "metric": c.metric,
                "difference": c.difference,
                "replicate_min": float(differences.min()),
                "replicate_max": float(differences.max()),
                "resamples": len(differences),
                "resamples_at_or_across_zero": int(wrong.sum()),
            }
        )
    return pd.DataFrame(rows)


def md_table(df: pd.DataFrame) -> str:
    def cell(v: object) -> str:
        return f"{v:.4f}" if isinstance(v, float) else str(v)

    rows = [list(map(str, df.columns)), ["---"] * len(df.columns)]
    rows += [[cell(v) for v in row] for row in df.itertuples(index=False)]
    return "\n".join("| " + " | ".join(row) + " |" for row in rows)


def report(
    scores: pd.DataFrame, pairs: pd.DataFrame, zero: pd.DataFrame, config: DictConfig
) -> str:
    changed = config.changed_configuration
    others = scores[scores["configuration"] != changed].filter(like="_change")
    largest = float(others.abs().to_numpy().max())
    columns = ["point_old", "point_new", "point_change", "seed_sd_old", "seed_sd_new"]
    of_changed = scores[scores["configuration"] == changed]
    pair_columns = ["label", "metric"] + [
        f"{v}_{tag}"
        for v in ("difference", "ci_lo", "ci_hi", "significant")
        for tag in ("old", "new")
    ]
    with_changed = pairs[pairs["weights"].str.contains(changed)]
    summary = (
        f"Old: `{config.old_dir}`. New: `{config.new_dir}`. Largest change of another "
        f"configuration (point, interval, seed SD): {largest:.1e}."
    )
    return "\n\n".join(
        [
            "# Sources: old vs new results",
            summary,
            f"## {changed}",
            md_table(of_changed[["metric", *columns]]),
            f"## Paired differences with {changed}",
            md_table(with_changed[pair_columns]),
            "## Resamples at or across zero",
            md_table(zero),
            "",
        ]
    )


@with_cli_args(["+postprocessing=results_sources_diff"])
@hydra.main(config_path="../configs", config_name="postprocessing", version_base=None)
def main(config: DictConfig) -> None:
    out = Path(config.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    folders = {"old": Path(config.old_dir), "new": Path(config.new_dir)}

    values = ["point", "ci_lo", "ci_hi", "seed_sd"]
    columns = [
        "configuration",
        "metric",
        *values,
        "seed_1",
        "seed_2",
        "seed_3",
        "run_1",
    ]
    old, new = (pd.read_csv(d / "configurations.csv") for d in folders.values())
    old = old[old["configuration"].isin(config.configurations)]
    scores = old_vs_new(old[columns], new[columns], ["configuration", "metric"], values)
    scores.to_csv(out / "old_vs_new_configurations.csv", index=False)

    values = ["difference", "ci_lo", "ci_hi"]
    columns = ["comparison", "metric", *values, "p", "p_holm", "significant"]
    comparisons = {}
    for tag, folder in folders.items():
        table = pd.read_csv(folder / "comparisons.csv")
        comparisons[tag] = table[table["family"] == config.comparison_family]
    pairs = old_vs_new(
        comparisons["old"][columns],
        comparisons["new"][[*columns, "label", "weights"]],
        ["comparison", "metric"],
        values,
    )
    pairs.to_csv(out / "old_vs_new_comparisons.csv", index=False)

    zero = pd.concat(
        [zero_crossings(folders[tag], c, tag) for tag, c in comparisons.items()]
    )
    zero.to_csv(out / "zero_crossings.csv", index=False)

    text = report(scores, pairs, zero, config)
    (out / "report.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
