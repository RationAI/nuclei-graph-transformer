"""Per-patient analysis of the nucleus-level shape model on the MMCI test set.

From the stored test predictions, per patient and pooled: prevalence, AUPRC, calibrated AUPRC
and AUROC, recall and false positive rate at the validation thresholds, and score quantiles. Another
pathology and Exclude nuclei are ignored, as at the tile level; the config also allows counting
them as benign. The labels and metrics are checked against `results_run`
(`nucleus_results_mmci.py`).

Patients are named P1-P10. The run is a child of `results_run`.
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

from nuclei_graph.mlflow_utils import tag_parent_run
from postprocessing.common import code_commit, preflight, sha256
from postprocessing.comparisons.bootstrap_sources import (
    bin_logits,
    label_predictions,
    load_labels,
    load_run,
    replicate_metrics,
    slide_histograms,
    to_logits,
)
from postprocessing.error_analysis.patient_error_analysis_mmci import (
    calibrated_ap,
    calibration,
    ignored,
    operating_point,
)
from postprocessing.main_results.nucleus_results_mmci import (
    IGNORE_RULES,
    exact_metrics,
    ignore_directory,
    ignore_rule,
    load_ignore,
)


CODE = (
    "postprocessing/error_analysis/patient_analysis_mmci.py",
    "configs/postprocessing/error_analysis/patient_analysis_mmci.yaml",
    "configs/experiment/postprocessing/error_analysis/patient_analysis_mmci/another_negative.yaml",
)
METRICS = ("AUPRC", "AUROC")
OPS = ("recall", "FPR", "TP", "FP", "FN")


def reference(config: DictConfig, client: MlflowClient, tmp: Path) -> dict:
    """The results run (labels, eval runs, tables, replicates) and the threshold runs."""
    files = {
        name: client.download_artifacts(config.results_run, name, str(tmp))
        for name in (
            "checks.json",
            "runs.csv",
            "nucleus_results_mmci.csv",
            "nucleus_per_patient_mmci.csv",
            "replicates.npz",
        )
    }
    checks = json.loads(Path(files["checks.json"]).read_text())
    params = client.get_run(config.results_run).data.params
    rule = ignore_rule(config)
    run_rule = (
        params.get("ignore_another_pathology", "False") == "True",
        params.get("ignore_exclude", "False") == "True",
    )
    assert run_rule == rule, f"results run rule {run_rule} != {rule}"
    assert checks["resamples"]["run"] == config.resamples_run
    runs = pd.read_csv(files["runs.csv"])
    eval_runs, training_runs = list(runs["eval_run"]), list(runs["training_run"])
    for e, t in zip(eval_runs, training_runs, strict=True):
        assert client.get_run(e).data.tags["mlflow.parentRunId"] == t

    th = {k: float(v) for k, v in config.thresholds.items()}
    q = client.get_run(config.quantiles_run).data.params
    a = client.get_run(config.error_analysis_run).data.params
    assert float(q["threshold_youden"]) == th["youden"]
    assert float(q["threshold_recall_0.90"]) == th["recall_0.90"]
    assert float(a["threshold"]) == th["recall_0.90"]
    assert q["parent_run"] == config.error_analysis_run
    a_eval = [a[f"eval_run_{i}"] for i in (1, 2, 3)]
    a_train = [a[f"training_run_{i}"] for i in (1, 2, 3)]
    assert a_eval == eval_runs and a_train == training_runs, (
        "threshold runs rest on other models"
    )
    rep = np.load(files["replicates.npz"])
    assert [str(r) for r in rep["eval_runs"]] == eval_runs
    return {
        "checks": checks,
        "eval_runs": eval_runs,
        "training_runs": training_runs,
        "pooled": pd.read_csv(files["nucleus_results_mmci.csv"]).iloc[0],
        "per_patient": pd.read_csv(files["nucleus_per_patient_mmci.csv"]),
        "replicates": {m: rep[m] for m in METRICS},
        "thresholds": th,
    }


def ignore_masks(
    config: DictConfig, meta: pd.DataFrame, keys: pd.DataFrame
) -> dict[str, NDArray]:
    """Nuclei ignored at test under the rule, and the Another pathology / Exclude parts."""
    n = len(keys)
    out = {k: np.zeros(n, bool) for k in ("ignore", "another_pathology", "exclude")}
    d = ignore_directory(config)
    if d is None:
        return out
    ign = load_ignore(meta, d)
    merged = keys.merge(ign, on=["slide", "key"], how="left", validate="1:1")
    out["ignore"] = merged["ignore"].eq(True).to_numpy()
    assert int(out["ignore"].sum()) == len(ign), "ignore rows without a nucleus"
    for part in ("another_pathology", "exclude"):
        out[part] = (
            merged[part].eq(1).to_numpy() if part in merged else out["ignore"].copy()
        )
    if "exclude" not in merged:  # Another pathology files only
        out["exclude"][:] = False
    return out


def bootstrap(
    config: DictConfig,
    ref: dict,
    meta: pd.DataFrame,
    slide: NDArray,
    y: NDArray,
    probs: NDArray,
) -> dict:
    """Replicates over the results run's patient resamples, on its histogram grid; compared to its own."""
    res_path = Path(
        download_artifacts(
            run_id=config.resamples_run, artifact_path=config.resamples_artifact
        )
    )
    res_sha = sha256(res_path)
    assert res_sha == ref["checks"]["resamples"]["sha256"]
    r = np.load(res_path)
    assert int(r["seed"]) == int(config.resamples_seed)
    patients = [str(p) for p in r["patients"]]
    assert sorted(patients) == sorted(meta["patient_id"].unique())
    pidx = {p: i for i, p in enumerate(patients)}
    weights = r["multiplicities"][:, meta["patient_id"].map(pidx).to_numpy()].astype(
        np.float64
    )
    n_slides = len(meta)

    hist = ref["checks"]["histogram"]
    n_bins = int(hist["n_bins"])
    logits = [to_logits(p) for p in probs]
    finite = np.concatenate([lg[np.isfinite(lg)] for lg in logits])
    lo, hi = float(finite.min()), float(finite.max())
    del finite
    assert [lo, hi] == hist["logit_range"], "logit range != results run's"

    rep = {m: np.empty((len(probs), len(weights))) for m in METRICS}
    for i, lg in enumerate(logits):
        pos, neg = slide_histograms(
            slide, bin_logits(lg, lo, hi, n_bins), y, n_slides, n_bins
        )
        for m, v in replicate_metrics(pos, neg, weights).items():
            rep[m][i] = v
        del pos, neg
    q = (1 - float(config.ci_level)) / 2 * 100
    out = {
        "resamples_run": config.resamples_run,
        "resamples_sha256": res_sha,
        "n_resamples": len(weights),
        "unit": "patient (all slides and nuclei of a drawn patient, with multiplicity)",
        "histogram_bins": n_bins,
        "logit_range": [lo, hi],
    }
    for m in METRICS:
        diff = float(np.abs(rep[m] - ref["replicates"][m]).max())
        assert diff <= float(config.replicate_tolerance), (
            f"{m} replicates differ: {diff}"
        )
        ci = np.percentile(rep[m].mean(0), [q, 100 - q])
        out[m] = {
            "ci_lo": float(ci[0]),
            "ci_hi": float(ci[1]),
            "max_abs_diff_replicates_vs_results_run": diff,
            "ci_lo_results_run": float(ref["pooled"][f"{m}_ci_lo"]),
            "ci_hi_results_run": float(ref["pooled"][f"{m}_ci_hi"]),
        }
    return out


def compute(
    config: DictConfig, client: MlflowClient, out: Path, tmp: Path
) -> tuple[dict, list[str]]:
    ref = reference(config, client, tmp)
    th = ref["thresholds"]
    ignore_ap, ignore_ex = ignore_rule(config)

    # test: stored predictions and labels under the rule
    meta = pd.read_parquet(download_artifacts(config.metadata_uri)).sort_values(
        "slide_id", ignore_index=True
    )
    meta["patient_id"] = meta["patient_id"].astype(str)
    stored = [
        load_run(
            e,
            meta["slide_id"].tolist(),
            Path(config.test_cache_dir),
            config.predictions_artifact,
        )[0]
        for e in ref["eval_runs"]
    ]
    keys = stored[0][["slide", "key"]]
    for f in stored[1:]:
        assert np.array_equal(f["slide"].to_numpy(), keys["slide"].to_numpy())
        assert np.array_equal(f["key"].to_numpy(), keys["key"].to_numpy())
    carcinoma = meta["is_carcinoma"].to_numpy(bool)
    labels = load_labels(meta, Path(config.supervision_dir), config.label_column)
    y, unmatched = label_predictions(keys, labels, carcinoma)
    slide = keys["slide"].to_numpy()
    probs = np.stack([f["p"].to_numpy() for f in stored])
    another = ignored(meta, Path(config.another_pathology_dir), keys)
    masks = ignore_masks(config, meta, keys)
    del stored, labels

    regions = ref["checks"]["regions"]
    assert int(another.sum()) == regions["another_ignore_files"]
    assert int(y[another].sum()) == 0, "an Another pathology nucleus is labelled 1"
    ignore = masks["ignore"]
    ignore_counts = {
        "rule": IGNORE_RULES[(ignore_ap, ignore_ex)],
        "ignored": int(ignore.sum()),
        "ignored_slides": int(np.unique(slide[ignore]).size),
        "ignored_labelled_1": int(y[ignore].sum()),
        **{
            f"{part}_ignored": int(masks[part].sum())
            for part in ("another_pathology", "exclude")
        },
        **{
            f"{part}_ignored_slides": int(np.unique(slide[masks[part]]).size)
            for part in ("another_pathology", "exclude")
        },
        **{
            f"{part}_ignored_labelled_1": int(y[masks[part]].sum())
            for part in ("another_pathology", "exclude")
        },
        "exclude_nuclei_in_polygons": regions["exclude"],
        "exclude_polygon_slides": regions["slides_with_exclude"],
    }
    assert ignore_counts["ignored_labelled_1"] == 0, "an ignored nucleus was positive"
    if ignore_ex:
        assert ignore_counts["exclude_ignored"] == regions["exclude"]
    if ignore_ap:
        assert ignore_counts["another_pathology_ignored"] == int(another.sum())
    keep = ~ignore
    y, slide, probs, another = y[keep], slide[keep], probs[:, keep], another[keep]

    counts = ref["checks"]["counts"]
    assert len(y) == counts["labeled_nuclei"]
    assert int(y.sum()) == counts["positive_nuclei"]
    assert int(ignore.sum()) == counts["ignored_nuclei"]
    assert unmatched == counts["carcinoma_slide_nuclei_without_supervision_row"]

    # patients: old labels (results run) -> thesis labels
    mapping = pd.read_csv(config.patient_label_mapping, dtype=str)
    thesis = dict(config.thesis_from_old)
    assert dict(zip(mapping["patient"], mapping["thesis_label"], strict=True)) == thesis
    new_of = dict(zip(mapping["patient_id"], mapping["thesis_label"], strict=True))
    assert set(new_of) == set(meta["patient_id"])
    patient = meta["patient_id"].map(new_of).to_numpy()[slide]
    order = sorted(new_of.values(), key=lambda p: int(p[1:]))
    groups = [(p, patient == p) for p in order] + [("pooled", np.ones(len(y), bool))]

    pooled_pi = float(y.mean())
    pi0s = [pooled_pi if str(v) == "pooled" else float(v) for v in config.pi0]
    pi0_names = ["pooled" if str(v) == "pooled" else str(v) for v in config.pi0]
    tmean = probs.astype(np.float64).mean(0)
    tol = float(config.calibration_check_tolerance)

    # 1-2. per patient -----------------------------------------------------------------------
    rows, per_seed, ops_rows, max_check = [], [], [], 0.0
    for name, sel in groups:
        ys = y[sel]
        pi = float(ys.mean())
        seeds = []
        for p in probs:
            ps = p[sel]
            e = exact_metrics(ys, ps)
            max_check = max(max_check, abs(calibrated_ap(ys, ps, 1.0) - e["AUPRC"]))
            seeds.append(
                {
                    "AUPRC": e["AUPRC"],
                    **{
                        f"calibrated_AUPRC_pi0_{n}": calibrated_ap(
                            ys, ps, calibration(pi, q)
                        )
                        for n, q in zip(pi0_names, pi0s, strict=True)
                    },
                    "AUROC": e["AUROC"],
                }
            )
        per_seed.append({"patient": name, "seeds": seeds})
        yd = operating_point(ys, tmean[sel], th["youden"])
        rows.append(
            {
                "patient": name,
                "labelled_nuclei": int(sel.sum()),
                "carcinoma_nuclei": int(ys.sum()),
                "prevalence": pi,
                **pd.DataFrame(seeds).mean().to_dict(),
                **{f"{k}_youden": yd[k] for k in OPS},
            }
        )
        op_row: dict[str, object] = {"patient": name}
        for key in ("recall_0.90", "youden"):
            o = operating_point(ys, tmean[sel], th[key])
            suffix = "recall90" if key == "recall_0.90" else key
            op_row |= {f"{k}_{suffix}": o[k] for k in OPS}
        ops_rows.append(op_row)
    assert max_check <= tol, f"calibrated AP with c = 1 != AUPRC ({max_check:.2e})"
    table = pd.DataFrame(rows)
    ops = pd.DataFrame(ops_rows)

    # agreement with the results run (its per-patient table uses the old labels)
    pp = ref["per_patient"].copy()
    pp["patient"] = pp["patient"].map(thesis)
    pp = pp.set_index("patient").loc[order]
    t = table.set_index("patient")
    agree = {
        "labelled_nuclei_equal": bool(
            (pp["labeled_nuclei"] == t.loc[order, "labelled_nuclei"]).all()
        ),
        "carcinoma_nuclei_equal": bool(
            (pp["positive_nuclei"] == t.loc[order, "carcinoma_nuclei"]).all()
        ),
        "prevalence_max_abs_diff": float(
            (pp["prevalence"] - t.loc[order, "prevalence"]).abs().max()
        ),
        **{
            f"{m}_max_abs_diff": float((pp[m] - t.loc[order, m]).abs().max())
            for m in METRICS
        },
        **{
            f"pooled_{m}_seed_{k}_abs_diff": abs(
                float(ref["pooled"][f"{m}_seed_{k}"]) - per_seed[-1]["seeds"][k - 1][m]
            )
            for m in METRICS
            for k in (1, 2, 3)
        },
        "pooled_prevalence_abs_diff": abs(
            float(ref["pooled"]["prevalence"]) - pooled_pi
        ),
    }
    assert agree["labelled_nuclei_equal"] and agree["carcinoma_nuclei_equal"], agree
    assert agree["prevalence_max_abs_diff"] < 1e-12, agree
    assert agree["pooled_prevalence_abs_diff"] < 1e-12, agree
    # torchmetrics computes in float32: recomputations agree to a few float32 ulps (~1e-7)
    assert max(v for k, v in agree.items() if k.endswith("diff")) <= float(
        config.agreement_tolerance
    ), agree

    # 3. quantiles -----------------------------------------------------------------------------
    qs = [float(q) for q in config.quantiles]
    qrows = []
    for p in order:
        sel = patient == p
        for cls, label in (("carcinoma", 1), ("benign", 0)):
            s = tmean[sel & (y == label)]
            qrows.append(
                {
                    "patient": p,
                    "class": cls,
                    "n": len(s),
                    "prevalence": float(y[sel].mean()),
                    **{
                        f"p{round(q * 100)}": float(v)
                        for q, v in zip(qs, np.quantile(s, qs), strict=True)
                    },
                }
            )
    quantiles = pd.DataFrame(qrows)
    assert quantiles["n"].sum() == len(y)

    # 4. hard negatives (Another pathology labelled 0 only) ------------------------------------
    hard_neg = None
    if not ignore_ap:
        ap_slides = np.unique(slide[another])
        slide_label = {}
        for p in order:
            mine = [s for s in ap_slides if new_of[meta["patient_id"].iloc[s]] == p]
            for k, s in enumerate(mine, start=1):
                slide_label[s] = f"{p} slide {k}/{len(mine)}"
        hn_rows = []
        for name, sel_slides in [
            *(
                (slide_label[s], np.array([s]))
                for s in sorted(ap_slides, key=slide_label.get)
            ),
            ("pooled", ap_slides),
        ]:
            on = np.isin(slide, sel_slides)
            for group, mask in (
                ("another_pathology", on & another),
                ("other_benign", on & ~another & (y == 0)),
            ):
                s = tmean[mask]
                fp = int((s >= th["youden"]).sum())
                hn_rows.append(
                    {
                        "slide": name,
                        "group": group,
                        "n": len(s),
                        "FP_youden": fp,
                        "FPR_youden": fp / len(s),
                        "median_score": float(np.median(s)),
                        "FPR_youden_seed_mean": float(
                            np.mean([(p[mask] >= th["youden"]).mean() for p in probs])
                        ),
                    }
                )
        hard_neg = pd.DataFrame(hn_rows)

    # 5. thesis order --------------------------------------------------------------------------
    prev = t.loc[order, "prevalence"]
    order_tab = pd.DataFrame(
        {
            "patient": order,
            "prevalence": prev.to_numpy(),
            "rank_by_prevalence": prev.rank(ascending=False, method="first")
            .astype(int)
            .to_numpy(),
        }
    )
    order_tab["order_holds"] = order_tab["rank_by_prevalence"] == np.arange(
        1, len(order) + 1
    )

    # bootstrap (same patient resamples as the results run) ------------------------------------
    boot = bootstrap(config, ref, meta, slide, y, probs)

    table.to_csv(out / "patient_analysis_mmci.csv", index=False)
    ops.to_csv(out / "patient_operating_points_mmci.csv", index=False)
    quantiles.to_csv(out / "patient_score_quantiles_mmci.csv", index=False)
    order_tab.to_csv(out / "thesis_order_mmci.csv", index=False)
    if hard_neg is not None:
        hard_neg.to_csv(out / "hard_negatives_mmci.csv", index=False)
    checks = {
        "results_run": config.results_run,
        "error_analysis_run": config.error_analysis_run,
        "quantiles_run": config.quantiles_run,
        "eval_runs": ref["eval_runs"],
        "training_runs": ref["training_runs"],
        "labels": "annot_label left-joined on (slide_id, id), missing -> 0, is_carcinoma = False -> 0; "
        "Another pathology and Exclude nuclei labelled 0, then the ignore rule",
        "ignore": ignore_counts,
        "test": {
            "slides": len(meta),
            "carcinoma_slides": int(carcinoma.sum()),
            "patients": len(order),
            "labelled_nuclei": len(y),
            "carcinoma_nuclei": int(y.sum()),
            "pooled_prevalence": pooled_pi,
        },
        "pi0": dict(zip(pi0_names, pi0s, strict=True)),
        "thresholds": {
            **th,
            "score": "seed-mean probability; chosen on the seed-mean validation score "
            "(Another pathology ignored, as the training supervision)",
        },
        "agreement_with_results_run": agree,
        "calibration_check": {"c": 1.0, "max_abs_diff_vs_torchmetrics": max_check},
        "bootstrap": boot,
        "thesis_order_holds": bool(order_tab["order_holds"].all()),
        "per_seed": per_seed,
    }
    (out / "checks.json").write_text(json.dumps(checks, indent=1, default=str))
    private = [*mapping["patient_id"], *mapping["case_id"], *meta["slide_id"]]
    return checks, private


@with_cli_args(["+postprocessing=error_analysis/patient_analysis_mmci"])
@hydra.main(
    config_path="../../configs", config_name="postprocessing", version_base=None
)
@autolog
def main(config: DictConfig, logger: MLFlowLogger) -> None:
    tag_parent_run(logger.run_id, config.results_run)
    logger.experiment.set_tag(logger.run_id, "code_commit", code_commit(*CODE))
    with TemporaryDirectory() as tmp, TemporaryDirectory() as downloads:
        out = Path(tmp)
        checks, private = compute(config, logger.experiment, out, Path(downloads))
        preflight(out, private)
        logger.log_artifacts(tmp)
        table = pd.read_csv(out / "patient_analysis_mmci.csv").set_index("patient")
    boot = checks["bootstrap"]
    logger.log_metrics(
        {f"pooled/{k}": float(v) for k, v in table.loc["pooled"].items()}
        | {
            f"pooled/{m}_{ci}": boot[m][ci]
            for m in METRICS
            for ci in ("ci_lo", "ci_hi")
        }
    )


if __name__ == "__main__":
    main()
