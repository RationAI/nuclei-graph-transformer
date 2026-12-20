"""Slide-level error analysis on MMCI: slide-supervised nuclei model against attention-MIL.

From stored test predictions: the scores and errors of every model per slide,
the dependence of the slide score on the share of carcinoma, slide AUROC / AUPRC with
patient-bootstrap intervals and the paired difference to the Virchow2 model, and the nucleus-level
metrics of the nuclei model. Each model is used at its own validation threshold.

Slides are named by patient label and running number (`P3 s2`), never by slide id.
"""

import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NamedTuple

import hydra
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from mlflow.artifacts import download_artifacts
from mlflow.tracking import MlflowClient
from numpy.typing import NDArray
from omegaconf import DictConfig
from rationai.mlkit import autolog, with_cli_args
from rationai.mlkit.lightning.loggers import MLFlowLogger
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score

from postprocessing.common import results_folder
from postprocessing.predictions import (
    label_predictions,
    load_ignore,
    load_labels,
    load_patient_resamples,
    nucleus_keys,
    run_config,
)
from postprocessing.privacy import check_private
from postprocessing.stats import (
    bootstrap_p,
    logit_grid,
    percentile_interval,
    replicate_runs,
    torch_metrics,
)


METRICS = ("AUROC", "AUPRC")
LOGGED = ("AUROC", "AUPRC", "recall", "specificity")
NUCLEI = "nuclei model"
VIRCHOW = "MIL Virchow2"


def slide_metrics(y: NDArray, s: NDArray, w: NDArray | None = None) -> dict[str, float]:
    return {
        "AUROC": float(roc_auc_score(y, s, sample_weight=w)),
        "AUPRC": float(average_precision_score(y, s, sample_weight=w)),
    }


def errors_at(y: NDArray, s: NDArray, t: float) -> dict:
    pred = s >= t
    tp, fp = int((pred & y).sum()), int((pred & ~y).sum())
    fn, tn = int((~pred & y).sum()), int((~pred & ~y).sum())
    return {
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,
        "recall": tp / (tp + fn),
        "specificity": tn / (tn + fp),
    }


def read_eval_run(
    client: MlflowClient, run: str, slides: list[str], artifact: str, tmp: Path
) -> tuple[pd.Series, pd.DataFrame]:
    """(slide score per slide, (slide, key, p) of every nucleus sorted) of an evaluation run."""
    (tmp / run).mkdir(parents=True, exist_ok=True)
    local = Path(client.download_artifacts(run, artifact, str(tmp / run)))
    scores, frames = {}, []
    for s, slide_id in enumerate(slides):
        d = pq.read_table(
            local / f"{slide_id}.parquet",
            columns=["id", "nuclei_prediction", "graph_prediction"],
        ).to_pandas()
        g = d["graph_prediction"].unique()
        assert len(g) == 1, f"{run}: several slide scores in one slide"
        scores[slide_id] = float(g[0])
        assert d["id"].is_unique
        frames.append(
            pd.DataFrame(
                {
                    "slide": np.full(len(d), s, np.int16),
                    "key": nucleus_keys(d["id"]),
                    "p": d["nuclei_prediction"].to_numpy(np.float32),
                }
            )
        )
    shutil.rmtree(tmp / run, ignore_errors=True)
    nuclei = pd.concat(frames, ignore_index=True).sort_values(
        ["slide", "key"], ignore_index=True
    )
    return pd.Series(scores), nuclei


# --------------------------------------------------------------------------
# Slides and models
# --------------------------------------------------------------------------


def named_slides(config: DictConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The test slides sorted by id and named "<patient> s<number>", and the label mapping."""
    meta = pd.read_parquet(download_artifacts(config.metadata_uri)).sort_values(
        "slide_id", ignore_index=True
    )
    meta["patient_id"] = meta["patient_id"].astype(str)
    mapping = pd.read_csv(config.patient_label_mapping, dtype=str)
    old_labels = dict(zip(mapping["patient"], mapping["thesis_label"], strict=True))
    assert old_labels == dict(config.thesis_from_old)
    labels = mapping.set_index("patient_id")["thesis_label"]
    meta["patient"] = meta["patient_id"].map(labels)
    assert meta["patient"].notna().all()
    number = meta.groupby("patient").cumcount() + 1
    meta["slide"] = meta["patient"] + " s" + number.astype(str)
    return meta, mapping


def carcinoma_share(config: DictConfig, meta: pd.DataFrame) -> pd.DataFrame:
    """Nuclei counts per slide; Another pathology and Exclude nuclei are ignored."""
    rows = []
    for r in meta.itertuples():
        positive, ignored = set(), set()
        if r.is_carcinoma:
            path = Path(config.supervision_dir) / f"{r.slide_id}.parquet"
            labels = pd.read_parquet(path, columns=["id", config.label_column])
            positive = set(labels.loc[labels[config.label_column] == 1, "id"])
        path = Path(config.ignore_dir) / f"{r.slide_id}.parquet"
        if path.exists():
            ignore = pd.read_parquet(path, columns=["id", "ignore_label"])
            ignored = set(ignore.loc[ignore["ignore_label"] == 1, "id"])
        assert not positive & ignored, "an ignored nucleus is labelled 1"
        assert bool(positive) == r.is_carcinoma
        rows.append(
            {
                "ignored_nuclei": len(ignored),
                "labelled_nuclei": int(r.nuclei_count) - len(ignored),
                "carcinoma_nuclei": len(positive),
            }
        )
    counts = pd.DataFrame(rows)
    counts["carcinoma_share"] = counts["carcinoma_nuclei"] / counts["labelled_nuclei"]
    return pd.concat([meta, counts], axis=1)


class SlideModel(NamedTuple):
    run: str
    scores: NDArray[np.float64]  # per slide
    threshold: float
    logged: dict[str, float]  # the run's own slide metrics


def nuclei_models(
    config: DictConfig, client: MlflowClient, slides: list[str], tmp: Path
) -> tuple[dict[str, SlideModel], list[pd.DataFrame]]:
    """The seeds of the nuclei model, and their nucleus predictions."""
    models, nuclei = {}, []
    for seed, run in enumerate(config.eval_runs, start=1):
        scores, predictions = read_eval_run(
            client, run, slides, config.predictions_artifact, tmp
        )
        nuclei.append(predictions)
        logged = client.get_run(run).data.metrics
        models[f"{NUCLEI} seed {seed}"] = SlideModel(
            run,
            scores.reindex(slides).to_numpy(),
            float(logged[config.threshold_metric]),
            {m: logged[f"test_thresholded/graph_{m}"] for m in LOGGED},
        )
    return models, nuclei


def mil_models(
    config: DictConfig, client: MlflowClient, slides: list[str], tmp: Path
) -> dict[str, SlideModel]:
    """The attention-MIL models, from their stored slide predictions."""
    models = {}
    for name, run in config.mil_runs.items():
        path = client.download_artifacts(run, "tables/sl_predictions.json", str(tmp))
        table = json.loads(Path(path).read_text())
        if "columns" in table:
            scores = pd.DataFrame(table["data"], columns=table["columns"])
        else:
            scores = pd.DataFrame(table)
        scores = scores.set_index("slide")["sl_prediction"]
        assert set(scores.index) == set(slides), f"{name}: slides != test slides"
        logged = client.get_run(run).data.metrics
        models[f"MIL {name}"] = SlideModel(
            run,
            scores.reindex(slides).to_numpy(np.float64),
            float(run_config(client, run, tmp)["slide_threshold"]),
            {m: logged[f"sl_test/{'AUC' if m == 'AUROC' else m}"] for m in LOGGED},
        )
    return models


# --------------------------------------------------------------------------
# Slide level
# --------------------------------------------------------------------------


def error_tables(
    meta: pd.DataFrame, models: dict[str, SlideModel]
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Scores and errors per slide, the errors, and their counts per model.

    Also returns the differences to the metrics logged by each model's run (< 1e-4).
    """
    y = meta["is_carcinoma"].to_numpy(bool)
    table = meta[
        [
            "slide",
            "patient",
            "is_carcinoma",
            "nuclei_count",
            "ignored_nuclei",
            "labelled_nuclei",
            "carcinoma_nuclei",
            "carcinoma_share",
        ]
    ].rename(columns={"is_carcinoma": "label_carcinoma", "nuclei_count": "nuclei"})
    errors, counts, differences = [], [], {}
    for name, m in models.items():
        column = name.replace(" ", "_")
        pred = m.scores >= m.threshold
        error = np.where(y & ~pred, "FN", np.where(~y & pred, "FP", ""))
        table[f"score_{column}"] = m.scores
        table[f"error_{column}"] = error
        wrong = table.loc[error != "", ["slide", "patient", "carcinoma_share"]]
        wrong = wrong.assign(
            model=name,
            error=error[error != ""],
            score=m.scores[error != ""],
            threshold=m.threshold,
        )
        errors.append(wrong)
        values = errors_at(y, m.scores, m.threshold) | slide_metrics(y, m.scores)
        counts.append({"model": name, "threshold": m.threshold, **values})
        differences[name] = {k: abs(values[k] - m.logged[k]) for k in LOGGED}
        assert max(differences[name].values()) < 1e-4, (name, differences[name])
    columns = ["model", "error", "slide", "patient", "carcinoma_share"]
    errors = pd.concat(errors)[[*columns, "score", "threshold"]]
    return table, errors, pd.DataFrame(counts), differences


def share_table(
    models: dict[str, SlideModel], y: NDArray, share: NDArray, small: float
) -> pd.DataFrame:
    """Slide score against carcinoma share, and the AUROC of small and larger shares."""
    positive, negative = np.flatnonzero(y), np.flatnonzero(~y)
    groups = {
        f"positives share < {small:g}": positive[share[positive] < small],
        f"positives share >= {small:g}": positive[share[positive] >= small],
    }
    rows = []
    for name, seeds in model_seeds(models).items():
        scores = np.mean([s.scores for s in seeds], axis=0)
        r = spearmanr(share[positive], scores[positive])
        row = {
            "model": f"{name} (seed mean)" if name == NUCLEI else name,
            "positive_slides": len(positive),
            "spearman_rho_share_vs_score": float(r.statistic),
            "spearman_p": float(r.pvalue),
        }
        for group, idx in groups.items():
            sel = np.r_[idx, negative]
            row[f"slides ({group})"] = len(idx)
            row[f"AUROC ({group} vs all negatives)"] = float(
                np.mean([roc_auc_score(y[sel], s.scores[sel]) for s in seeds])
            )
        rows.append(row)
    return pd.DataFrame(rows)


def model_seeds(models: dict[str, SlideModel]) -> dict[str, list[SlideModel]]:
    """The compared models with their seeds; the MIL models have one."""
    seeds = [m for name, m in models.items() if name.startswith(NUCLEI)]
    return {NUCLEI: seeds, VIRCHOW: [models[VIRCHOW]], "MIL PGP": [models["MIL PGP"]]}


def interval_row(
    model: str, metric: str, seeds: list[float], replicates: NDArray, level: float
) -> dict:
    """Seed mean and its interval; the seeds and their SD if there are several."""
    lo, hi = percentile_interval(replicates, level)
    row = {
        "model": model,
        "metric": metric,
        "value": float(np.mean(seeds)),
        "ci_lo": lo,
        "ci_hi": hi,
    }
    if len(seeds) > 1:
        row |= {f"seed_{i}": v for i, v in enumerate(seeds, start=1)}
        row["seed_sd"] = float(np.std(seeds, ddof=1))
    return row


def slide_intervals(
    models: dict[str, SlideModel], y: NDArray, weights: NDArray, level: float
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Slide metrics over the resampled patients, and the nuclei model minus MIL Virchow2."""
    assert ((weights * y).sum(1) > 0).all() and ((weights * ~y).sum(1) > 0).all()

    def replicate(scores: NDArray) -> pd.DataFrame:
        return pd.DataFrame(
            [slide_metrics(y[w > 0], scores[w > 0], w[w > 0]) for w in weights]
        )

    rows, values, replicates = [], {}, {}
    for name, seeds in model_seeds(models).items():
        values[name] = pd.DataFrame([slide_metrics(y, s.scores) for s in seeds])
        reps = [replicate(s.scores) for s in seeds]
        for m in METRICS:
            replicates[name, m] = np.mean([r[m] for r in reps], axis=0)
            per_seed = values[name][m].tolist()
            rows.append(
                interval_row(name, f"slide {m}", per_seed, replicates[name, m], level)
            )
    paired = []
    for m in METRICS:
        d = replicates[NUCLEI, m] - replicates[VIRCHOW, m]
        lo, hi = percentile_interval(d, level)
        paired.append(
            {
                "metric": f"slide {m}",
                f"difference ({NUCLEI} - {VIRCHOW})": float(
                    values[NUCLEI][m].mean() - values[VIRCHOW][m].mean()
                ),
                "ci_lo": lo,
                "ci_hi": hi,
                "share_of_resamples_le_0": float((d <= 0).mean()),
                "bootstrap_p_two_sided": bootstrap_p(d),
            }
        )
    return pd.DataFrame(rows), pd.DataFrame(paired)


# --------------------------------------------------------------------------
# Nucleus level
# --------------------------------------------------------------------------


def nucleus_intervals(
    config: DictConfig,
    meta: pd.DataFrame,
    predictions: list[pd.DataFrame],
    weights: NDArray,
) -> tuple[pd.DataFrame, dict]:
    """Nucleus metrics of the nuclei model; Another pathology and Exclude nuclei ignored."""
    keys = predictions[0][["slide", "key"]]
    for p in predictions[1:]:
        assert p[["slide", "key"]].equals(keys), "seeds cover different nuclei"
    labels = load_labels(meta, Path(config.supervision_dir), config.label_column)
    y, unmatched = label_predictions(keys, labels, meta["is_carcinoma"].to_numpy(bool))
    files = load_ignore(meta, Path(config.ignore_dir))[["slide", "key", "ignore"]]
    merged = keys.merge(files, on=["slide", "key"], how="left", validate="1:1")
    ignore = merged["ignore"].eq(True).to_numpy()
    assert int(ignore.sum()) == len(files) and not y[ignore].any()

    y, slide = y[~ignore], keys["slide"].to_numpy()[~ignore]
    probs = np.stack([p["p"].to_numpy()[~ignore] for p in predictions])
    exact = [torch_metrics(y, p) for p in probs]
    grid = logit_grid(probs, y, exact, **config.histogram)
    replicates = replicate_runs(probs, y, slide, weights, grid)
    table = pd.DataFrame(
        interval_row(
            f"{NUCLEI} (slide-supervised)",
            f"nucleus {m}",
            [e[m] for e in exact],
            replicates[m].mean(0),
            float(config.ci_level),
        )
        for m in METRICS
    )
    return table, {
        "ignored": int(ignore.sum()),
        "labelled": len(y),
        "positive": int(y.sum()),
        "carcinoma_slide_nuclei_without_supervision_row": unmatched,
        "histogram_bins": grid.n_bins,
        "histogram_max_abs_error": grid.max_error,
    }


# --------------------------------------------------------------------------
# Main computation
# --------------------------------------------------------------------------


def compute(
    config: DictConfig, client: MlflowClient, out: Path, tmp: Path
) -> list[str]:
    meta, mapping = named_slides(config)
    meta = carcinoma_share(config, meta)
    slides = meta["slide_id"].tolist()
    y = meta["is_carcinoma"].to_numpy(bool)
    models, predictions = nuclei_models(config, client, slides, tmp)
    models |= mil_models(config, client, slides, tmp)
    resamples = load_patient_resamples(
        config.resamples_run, config.resamples_artifact, meta["patient_id"]
    )
    assert resamples.sha256 == config.resamples_sha256, "patient resamples changed"

    table, errors, counts, differences = error_tables(meta, models)
    table[f"score_{NUCLEI.replace(' ', '_')}_seed_mean"] = np.mean(
        [m.scores for m in model_seeds(models)[NUCLEI]], axis=0
    )
    share = table["carcinoma_share"].to_numpy()
    intervals, paired = slide_intervals(
        models, y, resamples.weights, float(config.ci_level)
    )
    nucleus, nucleus_checks = nucleus_intervals(
        config, meta, predictions, resamples.weights
    )

    # flagged slides (private list)
    flagged_ids = pd.read_csv(config.flagged_slides)["slide_id"].tolist()
    assert set(flagged_ids) <= set(slides)
    flagged = table[meta["slide_id"].isin(flagged_ids).to_numpy()].copy()
    for name, m in models.items():
        flagged[f"threshold_{name.replace(' ', '_')}"] = m.threshold

    for name, df in {
        "slides": table,
        "errors": errors,
        "error_counts": counts,
        "share_analysis": share_table(models, y, share, float(config.small_share)),
        "intervals": intervals,
        "paired_difference": paired,
        "nucleus": nucleus,
        "flagged_slides": flagged,
    }.items():
        df.to_csv(out / f"{name}_mmci.csv", index=False)
    checks = {
        "eval_runs": list(config.eval_runs),
        "mil_runs": dict(config.mil_runs),
        "slides": len(meta),
        "positive_slides": int(y.sum()),
        "negative_slides": int((~y).sum()),
        "thresholds": {name: m.threshold for name, m in models.items()},
        "recomputed_minus_logged_abs": differences,
        "carcinoma_share": "carcinoma nuclei / (slide nuclei - Another pathology and Exclude nuclei)",
        "resamples": {
            "run": config.resamples_run,
            "sha256": resamples.sha256,
            "n_resamples": len(resamples.weights),
            "unit": "patient; each slide weighted by its patient's multiplicity",
        },
        "nucleus": nucleus_checks,
    }
    (out / "checks.json").write_text(json.dumps(checks, indent=1, default=str))
    return [*mapping["patient_id"], *mapping["case_id"], *slides]


@with_cli_args(["+postprocessing=error_analysis/slides_mmci"])
@hydra.main(
    config_path="../../configs", config_name="postprocessing", version_base=None
)
@autolog
def main(config: DictConfig, logger: MLFlowLogger) -> None:
    with results_folder(logger) as out, TemporaryDirectory() as downloads:
        check_private(out, compute(config, logger.experiment, out, Path(downloads)))
        intervals = pd.read_csv(out / "intervals_mmci.csv")
    metrics = {}
    for r in intervals.itertuples():
        key = f"{r.model}/{r.metric}".replace(" ", "_")
        metrics |= {key: r.value, f"{key}_ci_lo": r.ci_lo, f"{key}_ci_hi": r.ci_hi}
    logger.log_metrics(metrics)


if __name__ == "__main__":
    main()
