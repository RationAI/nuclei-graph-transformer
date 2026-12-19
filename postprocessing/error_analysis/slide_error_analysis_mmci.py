"""Slide-level error analysis on MMCI: slide-supervised nuclei model against attention-MIL.

From stored test predictions: the scores and errors of every model per slide,
the dependence of the slide score on the share of carcinoma, slide AUROC / AUPRC with
patient-bootstrap intervals and the paired difference to the Virchow2 model, and the nucleus-level
metrics of the nuclei model. Each model is used at its own validation threshold.

Slides are named by patient label and running number (`P3 s2`), never by slide id.
"""

import hashlib
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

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

from postprocessing.common import code_commit, preflight
from postprocessing.comparisons.bootstrap_sources import (
    bin_logits,
    hist_metrics,
    label_predictions,
    load_labels,
    nucleus_keys,
    replicate_metrics,
    slide_histograms,
    to_logits,
)
from postprocessing.main_results.nucleus_results_mmci import (
    exact_metrics,
    load_ignore,
)


CODE = (
    "postprocessing/error_analysis/slide_error_analysis_mmci.py",
    "configs/postprocessing/error_analysis/slide_error_analysis_mmci.yaml",
)
METRICS = ("AUROC", "AUPRC")
NUCLEI = "nuclei model"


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


def value_of(df: pd.DataFrame, model: str, metric: str) -> float:
    row = df[(df["model"] == model) & (df["metric"] == metric)]
    assert len(row) == 1, (model, metric)
    return float(row["value"].iloc[0])


def ci(values: NDArray, level: float) -> tuple[float, float]:
    q = (1 - level) / 2 * 100
    lo, hi = np.percentile(values, [q, 100 - q])
    return float(lo), float(hi)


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


def compute(
    config: DictConfig, client: MlflowClient, out: Path, tmp: Path
) -> list[str]:
    level = float(config.ci_level)

    meta = pd.read_parquet(download_artifacts(config.metadata_uri)).sort_values(
        "slide_id", ignore_index=True
    )
    meta["patient_id"] = meta["patient_id"].astype(str)
    slides = meta["slide_id"].tolist()
    y = meta["is_carcinoma"].to_numpy(bool)

    # patients and slide names -------------------------------------------------------------------
    mapping = pd.read_csv(config.patient_label_mapping, dtype=str)
    thesis = dict(config.thesis_from_old)
    assert dict(zip(mapping["patient"], mapping["thesis_label"], strict=True)) == thesis
    label_of = dict(zip(mapping["patient_id"], mapping["thesis_label"], strict=True))
    meta["patient"] = meta["patient_id"].map(label_of)
    assert meta["patient"].notna().all()
    meta["slide"] = (
        meta["patient"] + " s" + (meta.groupby("patient").cumcount() + 1).astype(str)
    )

    # carcinoma share (Another pathology and Exclude ignored) ------------------------------------
    sup, ign_dir = Path(config.supervision_dir), Path(config.ignore_dir)
    carc, ignored, ignored_pos = [], [], []
    for r in meta.itertuples():
        pos = (
            pd.read_parquet(
                sup / f"{r.slide_id}.parquet", columns=["id", config.label_column]
            )
            if r.is_carcinoma
            else pd.DataFrame(columns=["id", config.label_column])
        )
        pos_ids = set(pos.loc[pos[config.label_column] == 1, "id"])
        f = ign_dir / f"{r.slide_id}.parquet"
        ign_ids = (
            set(
                pd.read_parquet(f, columns=["id", "ignore_label"]).query(
                    "ignore_label == 1"
                )["id"]
            )
            if f.exists()
            else set()
        )
        carc.append(len(pos_ids - ign_ids))
        ignored.append(len(ign_ids))
        ignored_pos.append(len(pos_ids & ign_ids))
    meta["ignored_nuclei"] = ignored
    meta["labelled_nuclei"] = meta["nuclei_count"].astype(int) - meta["ignored_nuclei"]
    meta["carcinoma_nuclei"] = carc
    meta["carcinoma_share"] = meta["carcinoma_nuclei"] / meta["labelled_nuclei"]
    assert sum(ignored_pos) == 0, "an ignored nucleus is labelled 1"
    assert (meta.loc[meta["is_carcinoma"], "carcinoma_nuclei"] > 0).all()

    # scores and thresholds ---------------------------------------------------------------------
    models: dict[str, dict] = {}
    nuclei_frames = []
    for i, run in enumerate(config.eval_runs, start=1):
        scores, nuclei = read_eval_run(
            client, run, slides, config.predictions_artifact, tmp
        )
        nuclei_frames.append(nuclei)
        m = client.get_run(run).data.metrics
        models[f"{NUCLEI} seed {i}"] = {
            "run": run,
            "scores": scores.reindex(slides).to_numpy(),
            "threshold": float(m[config.threshold_metric]),
            "logged": {
                "AUROC": m["test_thresholded/graph_AUROC"],
                "AUPRC": m["test_thresholded/graph_AUPRC"],
                "recall": m["test_thresholded/graph_recall"],
                "specificity": m["test_thresholded/graph_specificity"],
            },
        }
    for name, run in config.mil_runs.items():
        j = json.loads(
            Path(
                client.download_artifacts(run, "tables/sl_predictions.json", str(tmp))
            ).read_text()
        )
        sl = (
            pd.DataFrame(j["data"], columns=j["columns"])
            if "columns" in j
            else pd.DataFrame(j)
        )
        sl = sl.set_index("slide")["sl_prediction"]
        assert set(sl.index) == set(slides), f"{name}: slides != test slides"
        cfg_path = client.download_artifacts(
            run, "configs/config-resolved.yaml", str(tmp)
        )
        import yaml

        thr = float(yaml.safe_load(Path(cfg_path).read_text())["slide_threshold"])
        m = client.get_run(run).data.metrics
        models[f"MIL {name}"] = {
            "run": run,
            "scores": sl.reindex(slides).to_numpy(np.float64),
            "threshold": thr,
            "logged": {
                "AUROC": m["sl_test/AUC"],
                "AUPRC": m["sl_test/AUPRC"],
                "recall": m["sl_test/recall"],
                "specificity": m["sl_test/specificity"],
            },
        }
    seeds = [k for k in models if k.startswith(NUCLEI)]
    seed_mean = np.mean([models[k]["scores"] for k in seeds], axis=0)

    # per-slide table, errors, counts -----------------------------------------------------------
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
    error_rows, count_rows, checks_logged = [], [], {}
    for name, m in models.items():
        col = name.replace(" ", "_")
        table[f"score_{col}"] = m["scores"]
        pred = m["scores"] >= m["threshold"]
        err = np.where(y & ~pred, "FN", np.where(~y & pred, "FP", ""))
        table[f"error_{col}"] = err
        e = errors_at(y, m["scores"], m["threshold"])
        exact = slide_metrics(y, m["scores"])
        count_rows.append({"model": name, "threshold": m["threshold"], **e, **exact})
        for s in np.flatnonzero(err != ""):
            error_rows.append(
                {
                    "model": name,
                    "error": err[s],
                    "slide": table["slide"].iloc[s],
                    "patient": table["patient"].iloc[s],
                    "carcinoma_share": float(table["carcinoma_share"].iloc[s]),
                    "score": float(m["scores"][s]),
                    "threshold": m["threshold"],
                }
            )
        diffs = {
            "AUROC": abs(exact["AUROC"] - m["logged"]["AUROC"]),
            "AUPRC": abs(exact["AUPRC"] - m["logged"]["AUPRC"]),
            "recall": abs(e["recall"] - m["logged"]["recall"]),
            "specificity": abs(e["specificity"] - m["logged"]["specificity"]),
        }
        checks_logged[name] = diffs
        assert max(diffs.values()) < 1e-4, (name, diffs)
    table[f"score_{NUCLEI.replace(' ', '_')}_seed_mean"] = seed_mean
    counts = pd.DataFrame(count_rows)
    errors = pd.DataFrame(error_rows)

    # carcinoma share vs score -----------------------------------------------------------------
    small = float(config.small_share)
    pos_idx = np.flatnonzero(y)
    share = table["carcinoma_share"].to_numpy()
    groups = {
        f"positives share < {small:g}": pos_idx[share[pos_idx] < small],
        f"positives share >= {small:g}": pos_idx[share[pos_idx] >= small],
    }
    neg_idx = np.flatnonzero(~y)
    share_rows = []
    for name, scores in [
        (f"{NUCLEI} (seed mean)", seed_mean),
        ("MIL Virchow2", models["MIL Virchow2"]["scores"]),
        ("MIL PGP", models["MIL PGP"]["scores"]),
    ]:
        r = spearmanr(share[pos_idx], scores[pos_idx])
        row = {
            "model": name,
            "positive_slides": len(pos_idx),
            "spearman_rho_share_vs_score": float(r.statistic),
            "spearman_p": float(r.pvalue),
        }
        for g, idx in groups.items():
            sel = np.r_[idx, neg_idx]
            if name.startswith(NUCLEI):  # mean of the per-seed AUROCs
                auc = float(
                    np.mean(
                        [roc_auc_score(y[sel], models[k]["scores"][sel]) for k in seeds]
                    )
                )
            else:
                auc = float(roc_auc_score(y[sel], scores[sel]))
            row[f"slides ({g})"] = len(idx)
            row[f"AUROC ({g} vs all negatives)"] = auc
        share_rows.append(row)
    shares = pd.DataFrame(share_rows)

    # patient bootstrap of the slide metrics -----------------------------------------------------
    res_path = Path(
        download_artifacts(
            run_id=config.resamples_run, artifact_path=config.resamples_artifact
        )
    )
    sha = hashlib.sha256(res_path.read_bytes()).hexdigest()
    assert sha == config.resamples_sha256, "patient resamples changed"
    r = np.load(res_path)
    patients = [str(p) for p in r["patients"]]
    assert sorted(patients) == sorted(meta["patient_id"].unique())
    pidx = {p: i for i, p in enumerate(patients)}
    weights = r["multiplicities"][:, meta["patient_id"].map(pidx).to_numpy()].astype(
        np.float64
    )
    assert ((weights * y).sum(1) > 0).all() and ((weights * ~y).sum(1) > 0).all()
    rep = {k: {m: np.empty(len(weights)) for m in METRICS} for k in models}
    for b, w in enumerate(weights):
        keep = w > 0
        for k, m in models.items():
            v = slide_metrics(y[keep], m["scores"][keep], w[keep])
            for metric in METRICS:
                rep[k][metric][b] = v[metric]
    nuclei_rep = {m: np.mean([rep[k][m] for k in seeds], axis=0) for m in METRICS}
    int_rows = []
    for name in [NUCLEI, "MIL Virchow2", "MIL PGP"]:
        for metric in METRICS:
            if name == NUCLEI:
                per_seed = [
                    slide_metrics(y, models[k]["scores"])[metric] for k in seeds
                ]
                point, values = float(np.mean(per_seed)), nuclei_rep[metric]
            else:
                per_seed = []
                point, values = (
                    slide_metrics(y, models[name]["scores"])[metric],
                    rep[name][metric],
                )
            lo, hi = ci(values, level)
            int_rows.append(
                {
                    "model": name,
                    "metric": f"slide {metric}",
                    "value": point,
                    "ci_lo": lo,
                    "ci_hi": hi,
                    **{f"seed_{i}": v for i, v in enumerate(per_seed, start=1)},
                    **(
                        {"seed_sd": float(np.std(per_seed, ddof=1))} if per_seed else {}
                    ),
                }
            )
    intervals = pd.DataFrame(int_rows)
    pd_rows = []
    for metric in METRICS:
        d = nuclei_rep[metric] - rep["MIL Virchow2"][metric]
        point = float(
            value_of(intervals, NUCLEI, f"slide {metric}")
            - value_of(intervals, "MIL Virchow2", f"slide {metric}")
        )
        lo, hi = ci(d, level)
        pd_rows.append(
            {
                "metric": f"slide {metric}",
                "difference (nuclei model - MIL Virchow2)": point,
                "ci_lo": lo,
                "ci_hi": hi,
                "share_of_resamples_le_0": float((d <= 0).mean()),
                "bootstrap_p_two_sided": float(
                    min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
                ),
            }
        )
    paired = pd.DataFrame(pd_rows)

    # nucleus AUROC of the nuclei model (Another pathology and Exclude ignored) ------------------
    keys = nuclei_frames[0][["slide", "key"]]
    for f in nuclei_frames[1:]:
        assert np.array_equal(f["slide"].to_numpy(), keys["slide"].to_numpy())
        assert np.array_equal(f["key"].to_numpy(), keys["key"].to_numpy())
    labels = load_labels(meta, sup, config.label_column)
    ny, unmatched = label_predictions(keys, labels, y)
    ign = load_ignore(meta, ign_dir)
    merged = keys.merge(
        ign[["slide", "key", "ignore"]], on=["slide", "key"], how="left", validate="1:1"
    )
    nign = merged["ignore"].eq(True).to_numpy()
    assert int(nign.sum()) == len(ign) and int(ny[nign].sum()) == 0
    keepn = ~nign
    nslide, ny = keys["slide"].to_numpy()[keepn], ny[keepn]
    probs = np.stack([f["p"].to_numpy()[keepn] for f in nuclei_frames])
    del nuclei_frames, merged, labels
    nexact = [exact_metrics(ny, p) for p in probs]
    logits = [to_logits(p) for p in probs]
    finite = np.concatenate([lg[np.isfinite(lg)] for lg in logits])
    lo_l, hi_l = float(finite.min()), float(finite.max())
    del finite
    n_bins = int(config.histogram.n_bins)
    while True:
        hists, errs = [], []
        for lg, e in zip(logits, nexact, strict=True):
            pos_h, neg_h = slide_histograms(
                nslide, bin_logits(lg, lo_l, hi_l, n_bins), ny, len(meta), n_bins
            )
            full = hist_metrics(pos_h.sum(0), neg_h.sum(0))
            errs.append(max(abs(float(full[m]) - e[m]) for m in METRICS))
            hists.append((pos_h, neg_h))
        if (
            max(errs) <= config.histogram.tolerance
            or n_bins >= config.histogram.max_bins
        ):
            break
        n_bins *= 2
    assert max(errs) <= config.histogram.tolerance, "histogram grid too coarse"
    nrep = {m: np.empty((len(probs), len(weights))) for m in METRICS}
    for i, (pos_h, neg_h) in enumerate(hists):
        for m, v in replicate_metrics(pos_h, neg_h, weights).items():
            nrep[m][i] = v
    del hists
    nuc_rows = []
    for m in METRICS:
        per = [e[m] for e in nexact]
        lo, hi = ci(nrep[m].mean(0), level)
        nuc_rows.append(
            {
                "model": f"{NUCLEI} (slide-supervised)",
                "metric": f"nucleus {m}",
                "value": float(np.mean(per)),
                "ci_lo": lo,
                "ci_hi": hi,
                **{f"seed_{i}": v for i, v in enumerate(per, start=1)},
                "seed_sd": float(np.std(per, ddof=1)),
            }
        )
    nucleus = pd.DataFrame(nuc_rows)

    # flagged slides (private list) -------------------------------------------------------------
    flagged_ids = pd.read_csv(config.flagged_slides)["slide_id"].tolist()
    assert set(flagged_ids) <= set(slides)
    flagged = table[meta["slide_id"].isin(flagged_ids).to_numpy()].copy()
    for name, m in models.items():
        flagged[f"threshold_{name.replace(' ', '_')}"] = m["threshold"]

    table.to_csv(out / "slides_mmci.csv", index=False)
    errors.to_csv(out / "errors_mmci.csv", index=False)
    counts.to_csv(out / "error_counts_mmci.csv", index=False)
    shares.to_csv(out / "share_analysis_mmci.csv", index=False)
    intervals.to_csv(out / "intervals_mmci.csv", index=False)
    paired.to_csv(out / "paired_difference_mmci.csv", index=False)
    nucleus.to_csv(out / "nucleus_mmci.csv", index=False)
    flagged.to_csv(out / "flagged_slides_mmci.csv", index=False)
    checks = {
        "eval_runs": list(config.eval_runs),
        "mil_runs": dict(config.mil_runs),
        "slides": len(meta),
        "positive_slides": int(y.sum()),
        "negative_slides": int((~y).sum()),
        "thresholds": {k: m["threshold"] for k, m in models.items()},
        "recomputed_minus_logged_abs": checks_logged,
        "carcinoma_share": "carcinoma nuclei / (slide nuclei - Another pathology and Exclude nuclei)",
        "resamples": {
            "run": config.resamples_run,
            "sha256": sha,
            "n_resamples": len(weights),
            "unit": "patient; each slide weighted by its patient's multiplicity",
        },
        "nucleus": {
            "ignored": int(nign.sum()),
            "labelled": len(ny),
            "positive": int(ny.sum()),
            "carcinoma_slide_nuclei_without_supervision_row": unmatched,
            "histogram_bins": n_bins,
            "histogram_max_abs_error": float(max(errs)),
        },
    }
    (out / "checks.json").write_text(json.dumps(checks, indent=1, default=str))
    private = [*mapping["patient_id"], *mapping["case_id"], *slides]
    return private


@with_cli_args(["+postprocessing=error_analysis/slide_error_analysis_mmci"])
@hydra.main(
    config_path="../../configs", config_name="postprocessing", version_base=None
)
@autolog
def main(config: DictConfig, logger: MLFlowLogger) -> None:
    logger.experiment.set_tag(logger.run_id, "code_commit", code_commit(*CODE))
    with TemporaryDirectory() as tmp, TemporaryDirectory() as downloads:
        out = Path(tmp)
        preflight(out, compute(config, logger.experiment, out, Path(downloads)))
        logger.log_artifacts(tmp)
        intervals = pd.read_csv(out / "intervals_mmci.csv")
    metrics = {}
    for r in intervals.itertuples():
        key = f"{r.model}/{r.metric}".replace(" ", "_")
        metrics |= {key: r.value, f"{key}_ci_lo": r.ci_lo, f"{key}_ci_hi": r.ci_hi}
    logger.log_metrics(metrics)


if __name__ == "__main__":
    main()
