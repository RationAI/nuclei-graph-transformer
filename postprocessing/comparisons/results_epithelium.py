"""Comparisons of configurations on all and on the epithelial test nuclei of PANDA Radboud.

The epithelial nuclei are the carcinoma and benign epithelium nuclei (classes of
`xai.prediction.epithelium_separation`) and form their own comparison family. Predictions,
resamples, logit grid and statistics are those of `postprocessing.comparisons.results_sources`,
whose results on all nuclei must be reproduced (`checks.json`). Two configs:

- `results_context` (default): tissue context, i.e. self-only, k-NN and dense attention
  (tab:res-context), with precision-recall curves;
- `results_sources_epithelium`: shape, texture and position, with each difference on epithelial
  nuclei against its value on all nuclei, checked against the context run.

    python -m postprocessing.comparisons.results_epithelium
    python -m postprocessing.comparisons.results_epithelium \
        postprocessing=comparisons/results_sources_epithelium
"""

import json
import subprocess
from pathlib import Path
from typing import NamedTuple

import hydra
import numpy as np
import pandas as pd
from mlflow.artifacts import download_artifacts
from mlflow.tracking import MlflowClient
from numpy.typing import NDArray
from omegaconf import DictConfig
from rationai.mlkit import autolog, with_cli_args
from rationai.mlkit.lightning.loggers import MLFlowLogger

from postprocessing.common import REPO, logged_commit, results_folder
from postprocessing.comparisons.common import (
    COMPARISON_VALUES,
    CONFIGURATION_VALUES,
    LABEL_RULE,
    PRIMARY_METRIC,
    SeedMeans,
    TestSet,
    comparison_table,
    configuration_table,
    eval_run_tags,
    load_test_set,
    max_difference,
    pr_curve,
    save_replicates,
    table_metrics,
)
from postprocessing.predictions import epithelium_classes, load_resamples
from postprocessing.stats import (
    METRICS,
    LogitGrid,
    exact_metrics,
    logit_grid,
    replicate_runs,
)


SUBSETS = ("all", "epithelium")
CONFIGURATION_COLUMNS = ["point", "ci_lo", "ci_hi", "seed_1", "seed_2", "seed_3"]
RUN_COLUMNS = ["run_1", "run_2", "run_3"]
# copied from the reference run's checks.csv
PER_RUN_CHECKS = [
    "training_run",
    "eval_date",
    "eval_commit",
    "training_date",
    "checkpoint_epoch",
    "best_epoch",
    "monitor",
    "checkpoint_is_best",
    "checkpoint_source",
    "last_logged_epoch",
    "training_unfinished",
    "schedule_check",
]


# --------------------------------------------------------------------------
# Subsets
# --------------------------------------------------------------------------


def epithelial_nuclei(config: DictConfig, test: TestSet) -> tuple[NDArray, dict]:
    """Mask of the epithelial nuclei, and how the labels agree with the vertex-rule classes."""
    classes, label_vs_class = epithelium_classes(
        config, test.slides, test.slide, test.y
    )
    epithelial = (test.y == 1) | (classes == 2)
    counts = pd.read_csv(download_artifacts(config.epithelium.counts))
    counts = counts.set_index("split").loc["test"]
    assert int(epithelial.sum()) == int(counts["n_epithelial"])
    assert int((test.y == 1).sum()) == int(counts["n_carcinoma"])
    return epithelial, label_vs_class


def subset_counts(test: TestSet) -> dict:
    counts = test.counts()
    return {
        "slides_with_nuclei": int((test.per_slide() > 0).sum()),
        "slides_with_carcinoma": counts["positive_slides"],
        "nuclei": counts["nuclei"],
        "carcinoma_nuclei": counts["carcinoma_nuclei"],
        "non_carcinoma_nuclei": counts["benign_nuclei"],
        "prevalence": counts["prevalence"],
    }


# --------------------------------------------------------------------------
# Checks against earlier runs
# --------------------------------------------------------------------------


def replicate_difference(means: SeedMeans, path: Path, prefix: str = "") -> dict:
    """Largest difference to the replicates saved in `path`, over the shared runs."""
    with np.load(path) as saved:
        rows = {run: i for i, run in enumerate(saved["eval_runs"].tolist())}
        shared = [i for i, r in enumerate(means.runs) if r.eval_run in rows]
        saved_rows = [rows[means.runs[i].eval_run] for i in shared]
        difference = {
            m: np.abs(means.replicates[m][shared] - saved[f"{prefix}{m}"][saved_rows])
            for m in METRICS
        }
    return {
        "shared_runs": [means.runs[i].eval_run for i in shared],
        "max_abs_replicate_difference": float(
            max(d.max() for d in difference.values())
        ),
    }


def merge_configurations(
    table: pd.DataFrame, saved: pd.DataFrame, names: dict[str, str]
) -> pd.DataFrame:
    """The configurations next to the saved ones, called `names[configuration]` there."""
    saved = saved.assign(
        configuration=saved["configuration"].map({v: k for k, v in names.items()})
    )
    merged = table.merge(
        saved.dropna(subset=["configuration"]),
        on=["configuration", "metric"],
        suffixes=("", "_ref"),
    )
    assert len(merged) == len(METRICS) * len(names)
    other_runs = merged[[f"{c}_ref" for c in RUN_COLUMNS]].to_numpy()
    assert (merged[RUN_COLUMNS].to_numpy() == other_runs).all(), "other evaluation runs"
    return merged


def reference_check(
    config: DictConfig,
    folder: Path,
    means: SeedMeans,
    configurations: pd.DataFrame,
    comparisons: pd.DataFrame,
) -> dict:
    """The results on all nuclei against the same family of the reference run."""
    names = config.get("reference_names") or {n: n for n in config.configurations}
    conf = merge_configurations(
        configurations, pd.read_csv(folder / "configurations.csv"), dict(names)
    )
    saved = pd.read_csv(folder / "comparisons.csv")
    saved = saved[saved["family"] == config.reference_family]
    comp = comparisons.merge(
        saved, on=["comparison", "metric"], suffixes=("", "_ref"), validate="1:1"
    )
    assert len(comp) == len(comparisons)
    primary = comp[comp["metric"] == PRIMARY_METRIC]
    replicates = replicate_difference(means, folder / "replicates.npz")
    assert len(replicates.pop("shared_runs")) == len(means.runs)
    return {
        "run": config.reference_run,
        "family": config.reference_family,
        "family_identical": len(saved) == len(comparisons),
        **replicates,
        "max_abs_configuration_difference": max_difference(
            conf, CONFIGURATION_COLUMNS, "_ref"
        ),
        "max_abs_comparison_difference": max_difference(
            comp, ["difference", "ci_lo", "ci_hi", "p"], "_ref"
        ),
        "max_abs_p_holm_difference": max_difference(primary, ["p_holm"], "_ref"),
        "significance_identical": bool(
            (primary["significant"] == primary["significant_ref"]).all()
        ),
    }


def context_run_check(
    config: DictConfig,
    counts: pd.DataFrame,
    means: SeedMeans,
    configurations: pd.DataFrame,
) -> dict:
    """The counts and the shared runs' epithelial results against the context run."""
    folder = Path(download_artifacts(config.context_uri))
    pd.testing.assert_frame_equal(counts, pd.read_csv(folder / "counts.csv"))
    saved = pd.read_csv(folder / "configurations.csv")
    merged = merge_configurations(
        configurations, saved[saved["subset"] == "epithelium"], config.context_names
    )
    return {
        "run": config.context_run,
        "counts_identical": True,
        **replicate_difference(means, folder / "replicates.npz", "epithelium/"),
        "max_abs_configuration_difference": max_difference(
            merged, CONFIGURATION_COLUMNS, "_ref"
        ),
    }


def contains_commit(commit: str | None, fix: str) -> bool | None:
    if not commit:
        return None
    result = subprocess.run(
        ["git", "merge-base", "--is-ancestor", fix, commit],
        cwd=REPO,
        capture_output=True,
        check=False,
    )
    return {0: True, 1: False}.get(result.returncode)  # other: commit not in this clone


def run_table(
    config: DictConfig, client: MlflowClient, folder: Path, means: dict[str, SeedMeans]
) -> pd.DataFrame:
    """Per run: the reference run's checks, the block-mask fix and the metrics per subset."""
    saved = pd.read_csv(folder / "checks.csv").set_index("eval_run")
    fix = config.block_mask_fix_commit
    rows = []
    for i, run in enumerate(means["all"].runs):
        checks = saved.loc[run.eval_run, PER_RUN_CHECKS].to_dict()
        expected = config.configurations[run.configuration].training_runs[run.seed - 1]
        assert checks["training_run"].startswith(expected), (run.eval_run, expected)
        tags = client.get_run(checks["training_run"]).data.tags
        commit = logged_commit(tags)[:8] or None
        rows.append(
            {
                **run._asdict(),
                **checks,
                **{f"{m}_{s}": means[s].exact[i][m] for s in SUBSETS for m in METRICS},
                "training_commit": commit,
                "training_has_fix": contains_commit(commit, fix),
                "eval_has_fix": contains_commit(str(checks["eval_commit"]), fix),
            }
        )
    return pd.DataFrame(rows)


def run_summary(config: DictConfig, runs: pd.DataFrame) -> dict:
    """The runs that each check singles out, and the code commits per configuration."""
    evals = runs["eval_run"]
    unfinished = ["eval_run", "checkpoint_epoch", "last_logged_epoch"]
    commits = ["seed", "training_commit", "training_has_fix", "eval_commit"]
    return {
        "per_run_checks_from_reference_run": {
            "checkpoint_not_best": evals[~runs["checkpoint_is_best"]].tolist(),
            "training_unfinished": runs.loc[
                runs["training_unfinished"], unfinished
            ].to_dict("records"),
            "schedule_not_ok": evals[runs["schedule_check"] != "ok"].tolist(),
        },
        "block_mask_fix": {
            "commit": config.block_mask_fix_commit,
            "runs": {
                name: rows[[*commits, "eval_has_fix"]].to_dict("records")
                for name, rows in runs.groupby("configuration", sort=False)
            },
        },
    }


# --------------------------------------------------------------------------
# Optional parts of a config
# --------------------------------------------------------------------------


def subset_contrasts(config: DictConfig, means: dict[str, SeedMeans]) -> pd.DataFrame:
    """Differences on epithelial minus on all nuclei (supporting, outside Holm)."""
    rows = []
    for c in config.comparisons:
        if c.name not in config.subset_contrasts:
            continue
        for m in METRICS:
            epithelium, replicates = means["epithelium"].combine(c.weights, m)
            everything, replicates_all = means["all"].combine(c.weights, m)
            contrast = replicates - replicates_all
            rows.append(
                {
                    "comparison": c.name,
                    "metric": m,
                    "epithelium": epithelium,
                    "all": everything,
                    "difference": epithelium - everything,
                    **means["all"].interval(contrast),
                    **means["all"].p_value(contrast),
                    "abs_gap_epithelium_minus_all": abs(epithelium) - abs(everything),
                }
            )
    return pd.DataFrame(rows)


def rankings(config: DictConfig, comparisons: pd.DataFrame) -> dict[str, bool]:
    """Per ranking, whether its comparisons are significant with the given signs."""
    rows = comparisons[comparisons["metric"] == PRIMARY_METRIC].set_index("comparison")
    direction = np.sign(rows["difference"]) * (rows["significant"] == "yes")
    return {
        name: all(direction[comparison] == sign for comparison, sign in signs.items())
        for name, signs in config.rankings.items()
    }


def thesis_check(config: DictConfig, means: SeedMeans) -> dict:
    """The thesis model's metrics against those of tab:res-nucleus."""
    checks = {}
    for m, table in config.thesis_reference.items():
        point, _ = means.combine({"thesis": 1}, m)
        rounded = round(point, 3)
        checks[m] = {
            "point": point,
            "rounded": rounded,
            "table": table,
            "reproduced": rounded == table,
        }
    return checks


# --------------------------------------------------------------------------
# Main computation
# --------------------------------------------------------------------------


class SubsetResults(NamedTuple):
    counts: dict
    grid: LogitGrid
    means: SeedMeans
    curves: dict[str, NDArray]  # precision of each configuration's seeds


def evaluate_subset(
    config: DictConfig, test: TestSet, weights: NDArray, histogram: dict
) -> SubsetResults:
    """Metrics and replicates on the nuclei of `test`, from the reference run's logit grid."""
    exact = [exact_metrics(test.y, p) for p in test.probs]
    grid = logit_grid(
        test.probs,
        test.y,
        exact,
        histogram["logit_range_q2"],
        n_bins=int(histogram["n_bins"]),
        **config.histogram,
    )
    replicates = replicate_runs(test.probs, test.y, test.slide, weights, grid)
    means = SeedMeans(test.runs, exact, replicates, config.bootstrap.ci_level)
    curves = {}
    if "pr_curves" in config:
        recall = np.linspace(0, 1, int(config.pr_curves.recall_grid))
        for name in config.configurations:
            histograms = [
                grid.histogram(test.probs[i], test.y) for i in means.seeds(name)
            ]
            curves[name] = np.stack([pr_curve(*h, recall) for h in histograms])
    return SubsetResults(subset_counts(test), grid, means, curves)


def stack_subsets(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """One table with the column `subset` first."""
    stacked = pd.concat(tables, names=["subset", None])
    return stacked.reset_index(level="subset").reset_index(drop=True)


def compute(config: DictConfig, client: MlflowClient, out: Path) -> dict:
    folder = Path(download_artifacts(config.reference_uri))
    histogram = json.loads((folder / "checks.json").read_text())["histogram"]
    test = load_test_set(config)
    epithelial, label_vs_class = epithelial_nuclei(config, test)
    weights = load_resamples(
        config.resamples,
        test.slides["slide_id"].tolist(),
        test.positive,
        int(config.resamples_seed),
    )

    results = {
        "all": evaluate_subset(config, test, weights, histogram),
        "epithelium": evaluate_subset(
            config, test.select(epithelial), weights, histogram
        ),
    }
    means = {s: r.means for s, r in results.items()}
    counts = pd.DataFrame([{"subset": s, **r.counts} for s, r in results.items()])
    configurations = {
        s: configuration_table(config.configurations, m) for s, m in means.items()
    }
    comparisons = {
        s: comparison_table(
            f"{config.reference_family}_{s}",
            config.comparisons,
            m,
            config.bootstrap.alpha,
        )
        for s, m in means.items()
    }
    runs = run_table(config, client, folder, means)
    counts.to_csv(out / "counts.csv", index=False)
    stack_subsets(configurations).to_csv(out / "configurations.csv", index=False)
    stack_subsets(comparisons).to_csv(out / "comparisons.csv", index=False)
    runs.to_csv(out / "runs.csv", index=False)
    save_replicates(
        out / "replicates.npz",
        test.runs,
        {
            f"{s}/{metric}": means[s].replicates[metric]
            for s in SUBSETS
            for metric in METRICS
        },
    )

    checks = {
        "counts": counts.set_index("subset").to_dict("index"),
        "labels": LABEL_RULE,
        "epithelium": {
            "rule": "carcinoma = label 1; benign epithelium = vertex-rule class 2 (>= 50 % of "
            "polygon vertices in mask value 2); xai.prediction.epithelium_separation (0b24e5db)",
            "classes_dir": str(config.epithelium.classes_dir),
            **label_vs_class,
            "n_epithelial_equals_xai_counts": True,
        },
        "resamples": {
            "file": str(config.resamples),
            "n_resamples": len(weights),
            "seed": int(config.resamples_seed),
            "slides_identical": True,
            "strata_identical": True,
        },
        "histogram": {
            "logit_range": histogram["logit_range_q2"],
            "tolerance": float(config.histogram.tolerance),
            **{
                s: {"n_bins": r.grid.n_bins, "max_abs_error": r.grid.max_error}
                for s, r in results.items()
            },
        },
        "reference_run": reference_check(
            config, folder, means["all"], configurations["all"], comparisons["all"]
        ),
        **run_summary(config, runs),
        "holm_family": [f"{c.label} ({PRIMARY_METRIC})" for c in config.comparisons],
    }
    if "pr_curves" in config:
        recall = np.linspace(0, 1, int(config.pr_curves.recall_grid))
        curves = {
            f"{s}/{n}": c for s, r in results.items() for n, c in r.curves.items()
        }
        np.savez_compressed(out / "pr_curves.npz", recall=recall, **curves)
    if "thesis_reference" in config:
        checks["thesis_model_vs_tab_res_nucleus"] = thesis_check(config, means["all"])
    if "context_run" in config:
        checks["context_run"] = context_run_check(
            config, counts, means["epithelium"], configurations["epithelium"]
        )
    if "subset_contrasts" in config:
        contrasts = subset_contrasts(config, means)
        contrasts.to_csv(out / "subset_contrasts.csv", index=False)
    if "rankings" in config:
        checks["rankings"] = rankings(config, comparisons["epithelium"])
    (out / "checks.json").write_text(json.dumps(checks, indent=1, default=str))
    return checks


@with_cli_args(["+postprocessing=comparisons/results_context"])
@hydra.main(
    config_path="../../configs", config_name="postprocessing", version_base=None
)
@autolog
def main(config: DictConfig, logger: MLFlowLogger) -> None:
    tags = eval_run_tags(config.configurations)
    tags |= {k: config[k] for k in ("reference_run", "context_run") if k in config}
    with results_folder(logger, config.get("parent_run_id"), tags) as out:
        checks = compute(config, logger.experiment, out)
        tables = {path.stem: pd.read_csv(path) for path in out.glob("*.csv")}
    path = ["subset", "comparison"]
    metrics = {
        **table_metrics(
            "test",
            tables["configurations"],
            ["subset", "configuration"],
            CONFIGURATION_VALUES,
        ),
        **table_metrics("diff", tables["comparisons"], path, COMPARISON_VALUES),
    }
    for subset, counts in checks["counts"].items():
        metrics |= {f"counts/{subset}/{k}": float(v) for k, v in counts.items()}
    if "subset_contrasts" in tables:
        metrics |= table_metrics(
            "epithelium_minus_all",
            tables["subset_contrasts"],
            ["comparison"],
            ("difference", "ci_lo", "ci_hi", "p"),
        )
    for key in ("reference", "context"):
        for name, value in checks.get(f"{key}_run", {}).items():
            if name.startswith("max_abs_"):
                metrics[f"check/{key}_{name}"] = value
    logger.log_metrics(metrics)


if __name__ == "__main__":
    main()
