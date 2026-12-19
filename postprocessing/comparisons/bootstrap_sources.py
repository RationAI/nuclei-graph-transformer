"""Shape, texture and position: paired slide-level bootstrap on the PANDA Radboud test set.

Computes the AUPRC and AUROC of five configurations (three seeds each) from their stored
nucleus predictions, with intervals and paired comparisons (Holm-corrected). Replicates come
from per-slide histograms of the logits, refined until they reproduce the exact metrics.

The slide resamples are drawn here once and saved (`resamples_file`); later analyses reuse
them. Everything is logged to one MLflow run.
"""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import hydra
import numpy as np
import pandas as pd
from mlflow.artifacts import download_artifacts
from mlflow.tracking import MlflowClient
from numpy.typing import NDArray
from omegaconf import DictConfig
from rationai.mlkit import autolog, with_cli_args
from rationai.mlkit.lightning.loggers import MLFlowLogger
from tqdm import tqdm

from postprocessing.common import code_commit
from postprocessing.predictions import (
    label_predictions,
    load_labels,
    load_run,
    nucleus_keys,
)
from postprocessing.stats import (
    METRICS,
    bin_logits,
    bootstrap_p,
    exact_metrics,
    fmt_p,
    hist_metrics,
    holm,
    replicate_metrics,
    slide_histograms,
    stratified_resamples,
    to_logits,
)


LOGGED_KEYS = {m: f"test_thresholded/nuclei_{m}" for m in METRICS}


# --------------------------------------------------------------------------
# Main computation
# --------------------------------------------------------------------------


def reference_logits_check(
    ref: DictConfig, df: pd.DataFrame, y: NDArray, slides: pd.DataFrame
) -> dict:
    """The XAI chapter's stored test logits of the same model vs its evaluation run."""
    index = pd.read_parquet(ref.index, columns=["slide_id", "nucleus_id", "label"])
    logits = np.load(ref.logits)
    slide_of = {s: i for i, s in enumerate(slides["slide_id"])}
    xai = pd.DataFrame(
        {
            "slide": index["slide_id"].map(slide_of).to_numpy(np.int16),
            "key": nucleus_keys(index["nucleus_id"]),
            "label_xai": index["label"].to_numpy(np.int8),
            "logit_xai": logits,
        }
    )
    run = df.assign(label=y)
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


def compute(config: DictConfig, client: MlflowClient, out: Path) -> dict:
    cache = Path(config.cache_dir)
    b = config.bootstrap

    slides = pd.read_parquet(download_artifacts(config.metadata_uri))[
        ["slide_id", "is_carcinoma"]
    ].sort_values("slide_id", ignore_index=True)
    slide_ids = slides["slide_id"].tolist()
    assert slides["slide_id"].is_unique
    labels = load_labels(slides, Path(config.supervision_dir), config.label_column)
    carcinoma = slides["is_carcinoma"].to_numpy(bool)

    names = list(config.configurations)
    runs = [
        (n, i, r)
        for n in names
        for i, r in enumerate(config.configurations[n].eval_runs)
    ]
    assert len({r for _, _, r in runs}) == len(runs), (
        "an evaluation run is listed twice"
    )

    # 1. data and checks ------------------------------------------------------
    frames, run_rows = [], []
    for name, seed_i, run_id in runs:
        df, info = load_run(run_id, slide_ids, cache, config.predictions_artifact)
        y, missing = label_predictions(df, labels, carcinoma)
        mlrun = client.get_run(run_id)
        parent = mlrun.data.tags.get("mlflow.parentRunId")
        logged = {m: mlrun.data.metrics.get(k) for m, k in LOGGED_KEYS.items()}
        own = exact_metrics(y, df["p"].to_numpy())
        run_rows.append(
            {
                "configuration": name,
                "seed": seed_i + 1,
                "eval_run": run_id,
                "training_run": parent,
                "training_run_name": client.get_run(parent).data.tags.get(
                    "mlflow.runName"
                )
                if parent
                else None,
                **info,
                "carcinoma_slide_nuclei_without_supervision_row": missing,
                **{f"{m}_own": v for m, v in own.items()},
                **{f"{m}_logged": logged[m] for m in METRICS},
                **{
                    f"{m}_own_minus_logged": (own[m] - logged[m])
                    if logged[m] is not None
                    else None
                    for m in METRICS
                },
            }
        )
        frames.append(df)
        print(
            f"{name} seed {seed_i + 1} {run_id[:8]}: {len(df):,} nuclei, own {own}, logged {logged}"
        )

    ref = frames[0][["slide", "key"]]
    same = [
        len(f) == len(ref)
        and np.array_equal(f["slide"].to_numpy(), ref["slide"].to_numpy())
        and np.array_equal(f["key"].to_numpy(), ref["key"].to_numpy())
        for f in frames
    ]
    common = ref
    if not all(same):
        for f, s in zip(frames, same, strict=True):
            if not s:
                common = common.merge(
                    f[["slide", "key"]], on=["slide", "key"], how="inner"
                )
        common = common.sort_values(["slide", "key"], ignore_index=True)
    for row, f in zip(run_rows, frames, strict=True):
        row["nuclei_dropped_by_intersection"] = len(f) - len(common)
        row["slides_with_dropped_nuclei"] = int(
            (
                f.groupby("slide").size().reindex(range(len(slides)), fill_value=0)
                - common.groupby("slide")
                .size()
                .reindex(range(len(slides)), fill_value=0)
            )
            .ne(0)
            .sum()
        )

    aligned = []
    for f, s in zip(frames, same, strict=True):
        aligned.append(
            f["p"].to_numpy()
            if s and len(common) == len(f)
            else common.merge(f, on=["slide", "key"], how="left")["p"].to_numpy()
        )
    probs = np.stack(aligned)  # (runs, nuclei)
    y, missing_common = label_predictions(common, labels, carcinoma)
    slide = common["slide"].to_numpy()
    n_slides = len(slides)

    pos_per_slide = np.bincount(slide, weights=(y == 1), minlength=n_slides)
    nuc_per_slide = np.bincount(slide, minlength=n_slides)
    positive = pos_per_slide > 0
    counts = {
        "test_slides": n_slides,
        "slides_with_nuclei": int((nuc_per_slide > 0).sum()),
        "positive_slides": int(positive.sum()),
        "negative_slides": int((~positive).sum()),
        "is_carcinoma_slides": int(carcinoma.sum()),
        "is_carcinoma_slides_without_carcinoma_nuclei": int(
            (carcinoma & ~positive).sum()
        ),
        "nuclei": len(y),
        "carcinoma_nuclei": int((y == 1).sum()),
        "benign_nuclei": int((y == 0).sum()),
        "prevalence": float(np.mean(y == 1)),
        "nuclei_on_positive_slides": int(nuc_per_slide[positive].sum()),
        "prevalence_on_positive_slides": float(
            pos_per_slide[positive].sum() / nuc_per_slide[positive].sum()
        ),
        "carcinoma_slide_nuclei_without_supervision_row": missing_common,
        "runs_covering_identical_nuclei": bool(all(same)),
        "nuclei_dropped_by_intersection_max": int(
            max(r["nuclei_dropped_by_intersection"] for r in run_rows)
        ),
    }
    assert (nuc_per_slide > 0).all(), "a test slide has no nuclei"
    print(json.dumps(counts, indent=1))

    exact = [exact_metrics(y, p) for p in probs]
    for row, e in zip(run_rows, exact, strict=True):
        row.update({f"{m}_common": e[m] for m in METRICS})

    # 3. histograms, validated against the exact metrics ----------------------
    logit_rows = [to_logits(p) for p in probs]
    finite = np.concatenate([lg[np.isfinite(lg)] for lg in logit_rows])
    lo, hi = float(finite.min()), float(finite.max())
    del finite
    n_bins = int(config.histogram.n_bins)
    while True:
        hists, errors = [], []
        for lg, e in zip(logit_rows, exact, strict=True):
            pos, neg = slide_histograms(
                slide, bin_logits(lg, lo, hi, n_bins), y, n_slides, n_bins
            )
            full = hist_metrics(pos.sum(0), neg.sum(0))
            errors.append({m: float(full[m] - e[m]) for m in METRICS})
            hists.append((pos, neg))
        max_err = max(abs(v) for err in errors for v in err.values())
        print(
            f"histogram grid {n_bins} bins over logit [{lo:.3f}, {hi:.3f}]: max |error| {max_err:.2e}"
        )
        if max_err <= config.histogram.tolerance or n_bins >= config.histogram.max_bins:
            break
        n_bins *= 2
    assert max_err <= config.histogram.tolerance, (
        "histogram grid too coarse at max_bins"
    )
    for row, err in zip(run_rows, errors, strict=True):
        row.update({f"{m}_hist_minus_exact": err[m] for m in METRICS})

    multiplicities = stratified_resamples(positive, int(b.n_resamples), int(b.seed))
    np.savez_compressed(
        out / config.resamples_file,
        slide_ids=np.array(slide_ids),
        positive=positive,
        multiplicities=multiplicities,
        seed=int(b.seed),
        rule=np.array(
            "positive slide = at least one test nucleus labelled carcinoma (annot_label = 1 on an "
            "is_carcinoma slide); resampled with replacement separately among positive and "
            "negative slides; rows = resamples, columns = slide_ids"
        ),
    )

    weights = multiplicities.astype(np.float64)
    rep = {m: np.empty((len(runs), len(weights))) for m in METRICS}
    for i, (pos, neg) in enumerate(tqdm(hists, desc="bootstrap replicates")):
        for m, v in replicate_metrics(pos, neg, weights).items():
            rep[m][i] = v
    del hists
    np.savez_compressed(
        out / "replicates.npz",
        eval_runs=np.array([r for _, _, r in runs]),
        configurations=np.array([n for n, _, _ in runs]),
        **{m: rep[m] for m in METRICS},
    )

    # 3b. configurations ------------------------------------------------------
    alpha_ci = (1 - b.ci_level) / 2 * 100
    seed_avg_rep: dict[str, dict[str, NDArray]] = {m: {} for m in METRICS}
    seed_avg_point: dict[str, dict[str, float]] = {m: {} for m in METRICS}
    conf_rows = []
    for name in names:
        idx = [i for i, (n, _, _) in enumerate(runs) if n == name]
        c = config.configurations[name]
        for m in METRICS:
            per_seed = np.array([exact[i][m] for i in idx])
            seed_avg_rep[m][name] = rep[m][idx].mean(0)
            seed_avg_point[m][name] = float(per_seed.mean())
            lo_ci, hi_ci = np.percentile(
                seed_avg_rep[m][name], [alpha_ci, 100 - alpha_ci]
            )
            conf_rows.append(
                {
                    "configuration": name,
                    "label": c.label,
                    "source": c.source,
                    "context": c.context,
                    "metric": m,
                    "point": seed_avg_point[m][name],
                    "ci_lo": float(lo_ci),
                    "ci_hi": float(hi_ci),
                    "seed_sd": float(per_seed.std(ddof=1)),
                    **{f"seed_{k + 1}": float(v) for k, v in enumerate(per_seed)},
                    **{f"run_{k + 1}": runs[i][2] for k, i in enumerate(idx)},
                }
            )
    conf = pd.DataFrame(conf_rows)
    conf.to_csv(out / "configurations.csv", index=False)
    for name in names:
        conf[conf["configuration"] == name].to_csv(
            out / f"configuration_{name}.csv", index=False
        )

    # 4. paired comparisons ---------------------------------------------------
    comp_rows = []
    for m in METRICS:
        rows = []
        for c in config.comparisons:
            diff = sum(w * seed_avg_rep[m][n] for n, w in c.weights.items())
            point = sum(w * seed_avg_point[m][n] for n, w in c.weights.items())
            lo_ci, hi_ci = np.percentile(diff, [alpha_ci, 100 - alpha_ci])
            rows.append(
                {
                    "metric": m,
                    "comparison": c.name,
                    "label": c.label,
                    "weights": json.dumps(dict(c.weights)),
                    "difference": float(point),
                    "ci_lo": float(lo_ci),
                    "ci_hi": float(hi_ci),
                    "ci_excludes_zero": bool(lo_ci > 0 or hi_ci < 0),
                    "replicate_mean": float(diff.mean()),
                    "p": bootstrap_p(diff),
                }
            )
        adjusted = holm(np.array([r["p"] for r in rows]))
        for r, a in zip(rows, adjusted, strict=True):
            r["p_holm"] = float(a)
            r["significant"] = bool(a < b.alpha)
            r["p_display"] = fmt_p(r["p"], int(b.n_resamples))
            r["p_holm_display"] = fmt_p(float(a), int(b.n_resamples))
        comp_rows += rows
    comp = pd.DataFrame(comp_rows)
    comp.to_csv(out / "comparisons.csv", index=False)

    # 5. outputs --------------------------------------------------------------
    pd.DataFrame([counts]).to_csv(out / "counts.csv", index=False)
    runs_df = pd.DataFrame(run_rows)
    runs_df.to_csv(out / "runs.csv", index=False)

    ref_idx = next(
        i for i, (_, _, r) in enumerate(runs) if r == config.reference_logits.eval_run
    )
    ref_check = reference_logits_check(
        config.reference_logits,
        frames[ref_idx],
        label_predictions(frames[ref_idx], labels, carcinoma)[0],
        slides,
    )
    logged = runs_df.dropna(subset=["AUPRC_logged"])
    checks = {
        "counts": counts,
        "labels": "annot_label left-joined on (slide_id, id), missing -> 0, is_carcinoma = False -> 0 "
        "(postprocessing.crop.metrics.load_and_merge_data); no nucleus excluded",
        "positive_slide_rule": "at least one nucleus labelled carcinoma",
        "runs_covering_identical_nuclei": counts["runs_covering_identical_nuclei"],
        "logged_metrics_reproduced": {
            r.eval_run: {
                m: {
                    "logged": getattr(r, f"{m}_logged"),
                    "recomputed": getattr(r, f"{m}_own"),
                }
                for m in METRICS
            }
            for r in logged.itertuples()
        },
        "logged_max_abs_difference": float(
            np.abs(
                logged[[f"{m}_own_minus_logged" for m in METRICS]].to_numpy(float)
            ).max()
        )
        if len(logged)
        else None,
        "runs_without_logged_test_metrics": runs_df.loc[
            runs_df["AUPRC_logged"].isna(), "eval_run"
        ].tolist(),
        "histogram": {
            "n_bins": n_bins,
            "logit_range": [lo, hi],
            "tolerance": float(config.histogram.tolerance),
            "max_abs_error": max_err,
        },
        "bootstrap": {
            "n_resamples": int(b.n_resamples),
            "seed": int(b.seed),
            "ci_level": float(b.ci_level),
            "positive_slides": int(positive.sum()),
            "negative_slides": int((~positive).sum()),
        },
        "reference_logits": ref_check,
    }
    (out / "checks.json").write_text(json.dumps(checks, indent=1))
    return checks


@with_cli_args(["+postprocessing=comparisons/bootstrap_sources"])
@hydra.main(
    config_path="../../configs", config_name="postprocessing", version_base=None
)
@autolog
def main(config: DictConfig, logger: MLFlowLogger) -> None:
    client = logger.experiment
    client.set_tag(logger.run_id, "code_commit", code_commit())
    for name in config.configurations:
        client.set_tag(
            logger.run_id,
            f"eval_runs.{name}",
            ",".join(config.configurations[name].eval_runs),
        )
    with TemporaryDirectory() as tmp:
        out = Path(tmp)
        checks = compute(config, client, out)
        logger.log_artifacts(tmp)

        conf = pd.read_csv(out / "configurations.csv")
        comp = pd.read_csv(out / "comparisons.csv")
        metrics = {f"counts/{k}": float(v) for k, v in checks["counts"].items()}
        metrics["histogram/n_bins"] = checks["histogram"]["n_bins"]
        metrics["histogram/max_abs_error"] = checks["histogram"]["max_abs_error"]
        for r in conf.itertuples():
            for key in ("point", "ci_lo", "ci_hi", "seed_sd"):
                metrics[f"test/{r.configuration}/{r.metric}_{key}"] = getattr(r, key)
        for r in comp.itertuples():
            for key in ("difference", "ci_lo", "ci_hi", "p", "p_holm"):
                metrics[f"diff/{r.comparison}/{r.metric}_{key}"] = getattr(r, key)
        logger.log_metrics(metrics)


if __name__ == "__main__":
    main()
