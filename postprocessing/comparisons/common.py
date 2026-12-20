"""Loading, statistics and tables shared by the comparisons of configurations (PANDA Radboud test).

A configuration is a model trained with several seeds. Its metrics and their bootstrap replicates
are averaged over the seeds before configurations are compared.
"""

import json
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from omegaconf import DictConfig

from postprocessing.predictions import (
    label_predictions,
    load_labels,
    load_runs,
    load_slides,
)
from postprocessing.stats import (
    METRICS,
    bootstrap_p,
    fmt_p,
    holm,
    percentile_interval,
)


PRIMARY_METRIC = "AUPRC"
LOGGED_KEYS = {m: f"test_thresholded/nuclei_{m}" for m in METRICS}
CONFIGURATION_VALUES = ("point", "ci_lo", "ci_hi", "seed_sd")
COMPARISON_VALUES = ("difference", "ci_lo", "ci_hi", "p", "p_holm")
LABEL_RULE = (
    "annot_label left-joined on (slide_id, id), missing -> 0, is_carcinoma = False -> 0 "
    "(postprocessing.crop.metrics.load_and_merge_data); no nucleus excluded"
)


# --------------------------------------------------------------------------
# Runs and predictions
# --------------------------------------------------------------------------


class Run(NamedTuple):
    configuration: str
    seed: int
    eval_run: str


class TestSet(NamedTuple):
    """The labelled test nuclei, sorted by (slide, key), with every run's predictions."""

    slides: pd.DataFrame
    runs: list[Run]
    load_info: list[dict]  # per run
    keys: pd.DataFrame  # (slide, key)
    y: NDArray[np.int8]
    probs: NDArray[np.float32]  # (runs, nuclei)

    @property
    def slide(self) -> NDArray:
        return self.keys["slide"].to_numpy()

    @property
    def positive(self) -> NDArray[np.bool_]:
        """Slides with at least one nucleus labelled carcinoma."""
        return self.per_slide(self.y == 1) > 0

    def per_slide(self, weights: NDArray | None = None) -> NDArray:
        return np.bincount(self.slide, weights=weights, minlength=len(self.slides))

    def select(self, mask: NDArray[np.bool_]) -> "TestSet":
        """The test set with the nuclei of `mask` only."""
        keys = self.keys[mask].reset_index(drop=True)
        return self._replace(keys=keys, y=self.y[mask], probs=self.probs[:, mask])

    def counts(self) -> dict:
        positive = self.positive
        return {
            "test_slides": len(self.slides),
            "positive_slides": int(positive.sum()),
            "negative_slides": int((~positive).sum()),
            "nuclei": len(self.y),
            "carcinoma_nuclei": int((self.y == 1).sum()),
            "benign_nuclei": int((self.y == 0).sum()),
            "prevalence": float(np.mean(self.y == 1)),
            "runs_covering_identical_nuclei": True,  # asserted by load_runs
        }


def load_test_set(config: DictConfig) -> TestSet:
    """The test set with the predictions of all configured runs, three seeds each."""
    runs = [
        Run(name, seed, run)
        for name, c in config.configurations.items()
        for seed, run in enumerate(c.eval_runs, start=1)
    ]
    assert all(len(c.eval_runs) == 3 for c in config.configurations.values())
    assert len({r.eval_run for r in runs}) == len(runs), "a run is listed twice"
    slides = load_slides(config.metadata_uri)
    assert slides["slide_id"].is_unique
    keys, probs, infos = load_runs(
        [r.eval_run for r in runs],
        slides["slide_id"].tolist(),
        Path(config.cache_dir),
        config.predictions_artifact,
    )
    labels = load_labels(slides, Path(config.supervision_dir), config.label_column)
    y, missing = label_predictions(keys, labels, slides["is_carcinoma"].to_numpy(bool))
    for info in infos:
        info["carcinoma_slide_nuclei_without_supervision_row"] = missing
    test = TestSet(slides, runs, infos, keys, y, probs)
    assert (test.per_slide() > 0).all(), "a test slide has no nuclei"
    return test


def eval_run_tags(configurations: DictConfig) -> dict[str, str]:
    return {f"eval_runs.{n}": ",".join(c.eval_runs) for n, c in configurations.items()}


# --------------------------------------------------------------------------
# Statistics
# --------------------------------------------------------------------------


class SeedMeans:
    """Metrics averaged over each configuration's seeds, with their bootstrap replicates."""

    def __init__(
        self,
        runs: list[Run],
        exact: list[dict[str, float]],
        replicates: dict[str, NDArray],
        ci_level: float,
    ) -> None:
        self.runs, self.exact, self.replicates = runs, exact, replicates
        self.ci_level = ci_level
        self.n_resamples = replicates[PRIMARY_METRIC].shape[1]

    def seeds(self, configuration: str) -> list[int]:
        """The configuration's rows in `runs`."""
        return [i for i, r in enumerate(self.runs) if r.configuration == configuration]

    def per_seed(self, configuration: str, metric: str) -> NDArray:
        return np.array([self.exact[i][metric] for i in self.seeds(configuration)])

    def combine(
        self, weights: Mapping[str, float], metric: str
    ) -> tuple[float, NDArray]:
        """Value and replicates of the weighted sum of configurations."""
        value = sum(w * self.per_seed(n, metric).mean() for n, w in weights.items())
        replicates = sum(
            w * self.replicates[metric][self.seeds(n)].mean(0)
            for n, w in weights.items()
        )
        return float(value), np.asarray(replicates)

    def interval(self, replicates: NDArray) -> dict[str, float]:
        lo, hi = percentile_interval(replicates, self.ci_level)
        return {"ci_lo": lo, "ci_hi": hi}

    def p_value(self, replicates: NDArray) -> dict:
        p = bootstrap_p(replicates)
        return {"p": p, "p_display": fmt_p(p, self.n_resamples)}


def configuration_table(
    configurations: DictConfig, means: SeedMeans, columns: Sequence[str] = ("label",)
) -> pd.DataFrame:
    """Seed means with intervals, and the seeds; `columns` are copied from the config."""
    rows = []
    for name, c in configurations.items():
        runs = [means.runs[i].eval_run for i in means.seeds(name)]
        for m in METRICS:
            point, replicates = means.combine({name: 1}, m)
            seeds = means.per_seed(name, m)
            rows.append(
                {
                    "configuration": name,
                    **{k: c[k] for k in columns},
                    "metric": m,
                    "n_seeds": len(seeds),
                    "point": point,
                    **means.interval(replicates),
                    "seed_sd": float(seeds.std(ddof=1)),
                    **{f"seed_{k}": float(v) for k, v in enumerate(seeds, start=1)},
                    **{f"run_{k}": run for k, run in enumerate(runs, start=1)},
                }
            )
    return pd.DataFrame(rows)


def comparison_table(
    family: str,
    comparisons: Iterable[DictConfig],
    means: SeedMeans,
    alpha: float,
    holm_metrics: Sequence[str] = (PRIMARY_METRIC,),
) -> pd.DataFrame:
    """Paired differences of a family; Holm over its comparisons, for each of `holm_metrics`."""
    tables = []
    for m in METRICS:
        rows = []
        for c in comparisons:
            difference, replicates = means.combine(c.weights, m)
            interval = means.interval(replicates)
            rows.append(
                {
                    "family": family,
                    "status": "final" if m in holm_metrics else "supporting",
                    "metric": m,
                    "comparison": c.name,
                    "label": c.label,
                    "weights": json.dumps(dict(c.weights)),
                    "difference": difference,
                    **interval,
                    "ci_excludes_zero": interval["ci_lo"] > 0 or interval["ci_hi"] < 0,
                    "replicate_mean": float(replicates.mean()),
                    **means.p_value(replicates),
                }
            )
        table = pd.DataFrame(rows)
        if m in holm_metrics:
            table["p_holm"] = holm(table["p"].to_numpy())
            table["p_holm_display"] = [
                fmt_p(p, means.n_resamples) for p in table["p_holm"]
            ]
            table["significant"] = np.where(table["p_holm"] < alpha, "yes", "no")
        tables.append(table)
    return pd.concat(tables, ignore_index=True)


def pr_curve(pos: NDArray, neg: NDArray, grid: NDArray) -> NDArray:
    """Precision on `grid` (recall), from ascending-score histogram counts."""
    pos_d, neg_d = pos[::-1], neg[::-1]
    keep = (pos_d + neg_d) > 0
    tp, fp = np.cumsum(pos_d)[keep], np.cumsum(neg_d)[keep]
    recall, precision = tp / pos.sum(), tp / (tp + fp)
    last = np.r_[recall[1:] != recall[:-1], True]  # last operating point per recall
    recall, precision = recall[last], precision[last]
    if recall[0] > 0:
        recall, precision = np.r_[0.0, recall], np.r_[precision[0], precision]
    return np.interp(grid, recall, precision)


# --------------------------------------------------------------------------
# Outputs
# --------------------------------------------------------------------------


def save_replicates(path: Path, runs: list[Run], replicates: dict) -> None:
    np.savez_compressed(
        path,
        eval_runs=np.array([r.eval_run for r in runs]),
        configurations=np.array([r.configuration for r in runs]),
        **replicates,
    )


def max_difference(merged: pd.DataFrame, columns: list[str], suffix: str) -> float:
    """The largest |x - x<suffix>| over the `columns` of two merged tables."""
    other = merged[[f"{c}{suffix}" for c in columns]].to_numpy(float)
    return float(np.abs(merged[columns].to_numpy(float) - other).max())


def table_metrics(
    prefix: str, table: pd.DataFrame, path: Sequence[str], values: Sequence[str]
) -> dict[str, float]:
    """The table as MLflow metrics `<prefix>/<path columns>/<metric>_<value>`; empty cells left out."""
    return {
        "/".join([prefix, *(row[c] for c in path), f"{row['metric']}_{v}"]): row[v]
        for row in table.to_dict("records")
        for v in values
        if pd.notna(row[v])
    }
