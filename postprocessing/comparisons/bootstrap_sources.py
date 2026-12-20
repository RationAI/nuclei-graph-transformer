"""Shape, texture and position: paired slide-level bootstrap on the PANDA Radboud test set.

Computes the AUPRC and AUROC of five configurations (three seeds each) from their stored
nucleus predictions, with intervals and paired comparisons (Holm-corrected). Replicates come
from per-slide histograms of the logits, refined until they reproduce the exact metrics.

The slide resamples are drawn here once and saved (`resamples_file`); later analyses reuse
them. Everything is logged to one MLflow run.
"""

import json
from pathlib import Path

import hydra
import numpy as np
import pandas as pd
from mlflow.tracking import MlflowClient
from numpy.typing import NDArray
from omegaconf import DictConfig
from rationai.mlkit import autolog, with_cli_args
from rationai.mlkit.lightning.loggers import MLFlowLogger

from postprocessing.common import results_folder
from postprocessing.comparisons.common import (
    COMPARISON_VALUES,
    CONFIGURATION_VALUES,
    LABEL_RULE,
    LOGGED_KEYS,
    SeedMeans,
    TestSet,
    comparison_table,
    configuration_table,
    eval_run_tags,
    load_test_set,
    save_replicates,
    table_metrics,
)
from postprocessing.predictions import nucleus_keys
from postprocessing.stats import (
    METRICS,
    LogitGrid,
    exact_metrics,
    logit_grid,
    replicate_runs,
    stratified_resamples,
)


# --------------------------------------------------------------------------
# Inputs and checks
# --------------------------------------------------------------------------


def test_counts(test: TestSet) -> dict:
    """The counts of the test set, also on its positive and is_carcinoma slides."""
    positive, nuclei = test.positive, test.per_slide()
    carcinoma = test.slides["is_carcinoma"].to_numpy(bool)
    carcinoma_nuclei = test.per_slide(test.y == 1)
    return {
        **test.counts(),
        "is_carcinoma_slides": int(carcinoma.sum()),
        "is_carcinoma_slides_without_carcinoma_nuclei": int(
            (carcinoma & ~positive).sum()
        ),
        "nuclei_on_positive_slides": int(nuclei[positive].sum()),
        "prevalence_on_positive_slides": float(
            carcinoma_nuclei[positive].sum() / nuclei[positive].sum()
        ),
        "carcinoma_slide_nuclei_without_supervision_row": test.load_info[0][
            "carcinoma_slide_nuclei_without_supervision_row"
        ],
    }


def run_table(
    client: MlflowClient, test: TestSet, exact: list[dict], grid: LogitGrid
) -> pd.DataFrame:
    """Per run: its training run, and the recomputed metrics against the logged ones."""
    rows = []
    for run, info, own, error in zip(
        test.runs, test.load_info, exact, grid.errors, strict=True
    ):
        data = client.get_run(run.eval_run).data
        parent = data.tags.get("mlflow.parentRunId")
        name = (
            client.get_run(parent).data.tags.get("mlflow.runName") if parent else None
        )
        row = {
            **run._asdict(),
            "training_run": parent,
            "training_run_name": name,
            **info,
        }
        for m in METRICS:
            logged = data.metrics.get(LOGGED_KEYS[m])
            row[f"{m}_own"] = own[m]
            row[f"{m}_logged"] = logged
            row[f"{m}_own_minus_logged"] = None if logged is None else own[m] - logged
            row[f"{m}_hist_minus_exact"] = error[m]
        rows.append(row)
    return pd.DataFrame(rows)


def logged_metrics_check(runs: pd.DataFrame) -> dict:
    """Whether the metrics logged by the evaluations are reproduced."""
    logged = runs.dropna(subset=["AUPRC_logged"])
    difference = logged[[f"{m}_own_minus_logged" for m in METRICS]].to_numpy(float)
    return {
        "logged_metrics_reproduced": {
            r["eval_run"]: {
                m: {"logged": r[f"{m}_logged"], "recomputed": r[f"{m}_own"]}
                for m in METRICS
            }
            for r in logged.to_dict("records")
        },
        "logged_max_abs_difference": float(np.abs(difference).max())
        if len(logged)
        else None,
        "runs_without_logged_test_metrics": runs.loc[
            runs["AUPRC_logged"].isna(), "eval_run"
        ].tolist(),
    }


def reference_logits_check(ref: DictConfig, test: TestSet) -> dict:
    """The XAI chapter's stored test logits of the same model vs its evaluation run."""
    index = pd.read_parquet(ref.index, columns=["slide_id", "nucleus_id", "label"])
    slide_of = {s: i for i, s in enumerate(test.slides["slide_id"])}
    xai = pd.DataFrame(
        {
            "slide": index["slide_id"].map(slide_of).to_numpy(np.int16),
            "key": nucleus_keys(index["nucleus_id"]),
            "label_xai": index["label"].to_numpy(np.int8),
            "logit_xai": np.load(ref.logits),
        }
    )
    row = next(i for i, r in enumerate(test.runs) if r.eval_run == ref.eval_run)
    run = test.keys.assign(p=test.probs[row], label=test.y)
    m = run.merge(xai, on=["slide", "key"], how="inner", validate="1:1")
    p_xai = 1 / (1 + np.exp(-m["logit_xai"].to_numpy(np.float64)))
    return {
        "eval_run": ref.eval_run,
        "model_run": ref.model_run,
        "quoted": dict(ref.quoted),
        "xai_nuclei": len(xai),
        "eval_nuclei": len(run),
        "matched_nuclei": len(m),
        "labels_agree": bool((m["label"] == m["label_xai"]).all()),
        "xai_logits_on_xai_index": exact_metrics(xai["label_xai"], xai["logit_xai"]),
        "eval_run_on_matched": exact_metrics(m["label"], m["p"]),
        "max_abs_probability_difference": float(np.abs(p_xai - m["p"]).max()),
        "mean_abs_probability_difference": float(np.abs(p_xai - m["p"]).mean()),
        "pearson_probability": float(np.corrcoef(p_xai, m["p"])[0, 1]),
        "same_side_of_0.5": float(np.mean((p_xai >= 0.5) == (m["p"] >= 0.5))),
    }


# --------------------------------------------------------------------------
# Main computation
# --------------------------------------------------------------------------


def draw_resamples(config: DictConfig, test: TestSet, out: Path) -> NDArray:
    """Draws and saves the slide resamples, which later analyses reuse."""
    b = config.bootstrap
    multiplicities = stratified_resamples(
        test.positive, int(b.n_resamples), int(b.seed)
    )
    np.savez_compressed(
        out / config.resamples_file,
        slide_ids=np.array(test.slides["slide_id"].tolist()),
        positive=test.positive,
        multiplicities=multiplicities,
        seed=int(b.seed),
        rule=np.array(
            "positive slide = at least one test nucleus labelled carcinoma (annot_label = 1 on an "
            "is_carcinoma slide); resampled with replacement separately among positive and "
            "negative slides; rows = resamples, columns = slide_ids"
        ),
    )
    return multiplicities.astype(np.float64)


def compute(config: DictConfig, client: MlflowClient, out: Path) -> dict:
    b = config.bootstrap
    test = load_test_set(config)
    counts = test_counts(test)
    print(json.dumps(counts, indent=1))
    exact = [exact_metrics(test.y, p) for p in test.probs]
    grid = logit_grid(test.probs, test.y, exact, **config.histogram)
    runs = run_table(client, test, exact, grid)

    weights = draw_resamples(config, test, out)
    replicates = replicate_runs(test.probs, test.y, test.slide, weights, grid)
    save_replicates(out / "replicates.npz", test.runs, replicates)
    means = SeedMeans(test.runs, exact, replicates, b.ci_level)
    configurations = configuration_table(
        config.configurations, means, ("label", "source", "context")
    )
    comparisons = comparison_table(
        "sources", config.comparisons, means, b.alpha, holm_metrics=METRICS
    )

    pd.DataFrame([counts]).to_csv(out / "counts.csv", index=False)
    runs.to_csv(out / "runs.csv", index=False)
    configurations.to_csv(out / "configurations.csv", index=False)
    comparisons.to_csv(out / "comparisons.csv", index=False)
    checks = {
        "counts": counts,
        "labels": LABEL_RULE,
        "positive_slide_rule": "at least one nucleus labelled carcinoma",
        **logged_metrics_check(runs),
        "histogram": {
            **grid.summary(),
            "tolerance": float(config.histogram.tolerance),
        },
        "bootstrap": {
            "n_resamples": int(b.n_resamples),
            "seed": int(b.seed),
            "ci_level": float(b.ci_level),
            "positive_slides": counts["positive_slides"],
            "negative_slides": counts["negative_slides"],
        },
        "reference_logits": reference_logits_check(config.reference_logits, test),
    }
    (out / "checks.json").write_text(json.dumps(checks, indent=1))
    return checks


@with_cli_args(["+postprocessing=comparisons/bootstrap_sources"])
@hydra.main(
    config_path="../../configs", config_name="postprocessing", version_base=None
)
@autolog
def main(config: DictConfig, logger: MLFlowLogger) -> None:
    tags = eval_run_tags(config.configurations)
    with results_folder(logger, tags=tags) as out:
        checks = compute(config, logger.experiment, out)
        configurations = pd.read_csv(out / "configurations.csv")
        comparisons = pd.read_csv(out / "comparisons.csv")
    histogram = checks["histogram"]
    logger.log_metrics(
        {f"counts/{k}": float(v) for k, v in checks["counts"].items()}
        | {f"histogram/{k}": histogram[k] for k in ("n_bins", "max_abs_error")}
        | table_metrics("test", configurations, ["configuration"], CONFIGURATION_VALUES)
        | table_metrics("diff", comparisons, ["comparison"], COMPARISON_VALUES)
    )


if __name__ == "__main__":
    main()
