"""Case-balanced tile-level metrics on the MMCI test set.

Re-weights the tiles of the pixel-vs-nuclei bootstrap (`source_run`,
`bootstrap_pixel_vs_nuclei.py`) so that every patient contributes equally to each class, as
`postprocessing/main_results/case_balanced.py` does for nuclei. Reports AUPRC, calibrated AUPRC and AUROC under
both weightings, with the same patient resamples and comparisons; the pooled replicates must be
reproduced exactly. Patients are named P1-P10.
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
from sklearn.metrics import average_precision_score, roc_auc_score

from postprocessing.common import code_commit, preflight
from postprocessing.main_results.case_balanced import metrics_from_steps
from postprocessing.tile.bootstrap_pixel_vs_nuclei import (
    bootstrap_p,
    holm,
)


CODE = (
    "postprocessing/tile/case_balanced_tile.py",
    "configs/postprocessing/tile/case_balanced_tile.yaml",
)
METRICS = ("AUPRC", "AUPRC_cal", "AUROC")
WEIGHTINGS = ("pooled", "balanced")


class Steps:
    """Per distinct score (descending): positive and negative tile counts per patient."""

    def __init__(self, score: NDArray, y: NDArray, patient: NDArray, n_patients: int):
        order = np.argsort(-score, kind="stable")
        s = score[order]
        starts = np.flatnonzero(np.r_[True, s[1:] != s[:-1]])
        group = np.repeat(np.arange(len(starts)), np.diff(np.r_[starts, len(s)]))
        yo, po = y[order].astype(bool), patient[order]
        self.pos = np.zeros((len(starts), n_patients))
        self.neg = np.zeros((len(starts), n_patients))
        np.add.at(self.pos, (group[yo], po[yo]), 1.0)
        np.add.at(self.neg, (group[~yo], po[~yo]), 1.0)

    def cumulative(self, wp: NDArray, wn: NDArray) -> tuple[NDArray, NDArray]:
        """Cumulative weighted TP / FP, wp / wn of shape (n_patients, k)."""
        return np.cumsum(self.pos @ wp, axis=0), np.cumsum(self.neg @ wn, axis=0)


def metrics_matrix(tp: NDArray, fp: NDArray, pi0: float) -> dict[str, NDArray]:
    """`metrics_from_steps` for k columns at once (cumulative TP / FP, shape (G, k))."""
    w_pos, w_neg = tp[-1], fp[-1]
    d_tp = np.diff(tp, axis=0, prepend=0.0)
    d_fp = np.diff(fp, axis=0, prepend=0.0)
    c = w_pos / w_neg * (1 - pi0) / pi0
    with np.errstate(invalid="ignore", divide="ignore"):
        prec = np.where(tp + fp > 0, tp / (tp + fp), 0.0)
        prec_c = np.where(tp + fp > 0, tp / (tp + c * fp), 0.0)
    return {
        "AUPRC": (d_tp * prec).sum(0) / w_pos,
        "AUPRC_cal": (d_tp * prec_c).sum(0) / w_pos,
        "AUROC": (d_tp * (w_neg - fp + 0.5 * d_fp)).sum(0) / (w_pos * w_neg),
    }


def patient_auroc(steps: Steps) -> NDArray:
    """Per patient: AUROC of its positive tiles against all negative tiles (pooled)."""
    neg = steps.neg.sum(1)
    neg_below = neg.sum() - np.cumsum(neg)  # negatives with a lower score
    n_pos = steps.pos.sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (steps.pos * (neg_below + 0.5 * neg)[:, None]).sum(0) / (
            n_pos * neg.sum()
        )


def compute(config: DictConfig, out: Path) -> list[str]:
    run = config.source_run
    tiles = pd.read_parquet(
        download_artifacts(run_id=run, artifact_path=config.aligned_artifact)
    )
    r = np.load(download_artifacts(run_id=run, artifact_path=config.resamples_artifact))
    ref_reps = np.load(
        download_artifacts(run_id=run, artifact_path=config.replicates_artifact)
    )
    assert int(r["seed"]) == int(config.resamples_seed)
    patients = [str(p) for p in r["patients"]]
    mult = r["multiplicities"].astype(np.float64)  # (B, P)
    n_b, n_p = mult.shape
    tiles["patient_id"] = tiles["patient_id"].astype(str)
    assert sorted(tiles["patient_id"].unique()) == sorted(patients)
    pidx = tiles["patient_id"].map({p: i for i, p in enumerate(patients)}).to_numpy()
    y = tiles["label"].to_numpy().astype(np.int64)

    mapping = pd.read_csv(config.patient_label_mapping, dtype=str)
    thesis = dict(zip(mapping["patient_id"], mapping["thesis_label"], strict=True))
    labels = [thesis[p] for p in patients]
    private = [*mapping["patient_id"], *mapping["case_id"]]

    n_pos = np.bincount(pidx, weights=(y == 1), minlength=n_p)
    n_neg = np.bincount(pidx, weights=(y == 0), minlength=n_p)
    inv_pos = np.divide(1.0, n_pos, out=np.zeros(n_p), where=n_pos > 0)
    inv_neg = np.divide(1.0, n_neg, out=np.zeros(n_p), where=n_neg > 0)
    pi0 = float(config.pi0)

    # weights (P, B + 1): column 0 = the full test set
    full = np.r_[np.ones((1, n_p)), mult].T
    weights = {
        "pooled": (full, full),
        "balanced": (full * inv_pos[:, None], full * inv_neg[:, None]),
    }
    columns = [c for m in config.models.values() for c in m.columns]
    vals = {  # (column, weighting, metric) -> (B + 1,)
        (c, w, m): np.empty(n_b + 1)
        for c in columns
        for w in WEIGHTINGS
        for m in METRICS
    }
    checks: dict = {"sklearn": {}, "per_patient_auroc": {}}
    pat_auroc = {}
    for c in columns:
        score = tiles[c].to_numpy(np.float64)
        steps = Steps(score, y, pidx, n_p)
        pat_auroc[c] = patient_auroc(steps)
        for w, (wp, wn) in weights.items():
            for s in range(0, n_b + 1, config.chunk):
                tp, fp = steps.cumulative(
                    wp[:, s : s + config.chunk], wn[:, s : s + config.chunk]
                )
                res = metrics_matrix(tp, fp, pi0)
                for m in METRICS:
                    vals[(c, w, m)][s : s + config.chunk] = res[m]
            # full set: scalar helper of the nucleus-level run and sklearn with sample weights
            tp, fp = steps.cumulative(wp[:, :1], wn[:, :1])
            ref = metrics_from_steps(tp[:, 0], fp[:, 0], pi0)
            sw = np.where(y == 1, wp[pidx, 0], wn[pidx, 0])
            sk = {
                "AUPRC": average_precision_score(y, score, sample_weight=sw),
                "AUROC": roc_auc_score(y, score, sample_weight=sw),
            }
            checks["sklearn"][f"{c}/{w}"] = {
                "vs_case_balanced_helper": max(
                    abs(ref[m] - vals[(c, w, m)][0]) for m in METRICS
                ),
                "vs_sklearn": max(abs(sk[m] - vals[(c, w, m)][0]) for m in sk),
            }
        print(
            c,
            {w: {m: round(vals[(c, w, m)][0], 4) for m in METRICS} for w in WEIGHTINGS},
        )
    worst = max(max(v.values()) for v in checks["sklearn"].values())
    assert worst < 1e-9, checks["sklearn"]

    # model values: mean over seeds (per resample)
    model = {
        (k, w, m): np.mean([vals[(c, w, m)] for c in spec.columns], axis=0)
        for k, spec in config.models.items()
        for w in WEIGHTINGS
        for m in METRICS
    }
    # reproduce the pooled replicates and points of the source run
    rep_err = 0.0
    for k, spec in config.models.items():
        for m in ("AUPRC", "AUROC"):
            src = np.mean([ref_reps[f"{c}__{m}"] for c in spec.columns], axis=0)
            rep_err = max(
                rep_err, float(np.abs(src - model[(k, "pooled", m)][1:]).max())
            )
    checks["pooled_replicates_max_abs_diff_vs_source"] = rep_err
    assert rep_err < 1e-9, rep_err
    client = MlflowClient()
    logged = client.get_run(run).data.metrics
    point_err = max(
        abs(logged[f"test/{k}/{m}"] - model[(k, "pooled", m)][0])
        for k in config.models
        for m in ("AUPRC", "AUROC")
    )
    checks["pooled_points_max_abs_diff_vs_logged"] = point_err
    assert point_err < 1e-6, point_err

    lo_q, hi_q = 100 * (1 - config.ci_level) / 2, 100 * (1 + config.ci_level) / 2
    rows = []
    for k, spec in config.models.items():
        for w in WEIGHTINGS:
            for m in METRICS:
                v = model[(k, w, m)]
                row = {
                    "model": k,
                    "label": spec.label,
                    "weighting": w,
                    "metric": m,
                    "point": v[0],
                    "ci_lo": np.percentile(v[1:], lo_q),
                    "ci_hi": np.percentile(v[1:], hi_q),
                }
                for i, c in enumerate(spec.columns, start=1):
                    row[f"seed{i}"] = (
                        vals[(c, w, m)][0] if len(spec.columns) > 1 else np.nan
                    )
                rows.append(row)
    models = pd.DataFrame(rows)
    models.to_csv(out / "models.csv", index=False)

    comp_rows = []
    for w in WEIGHTINGS:
        for m in METRICS:
            block = []
            for a, b in config.comparisons:
                d = model[(a, w, m)] - model[(b, w, m)]
                block.append(
                    {
                        "a": a,
                        "b": b,
                        "comparison": f"{config.models[a].label} − {config.models[b].label}",
                        "weighting": w,
                        "metric": m,
                        "diff": d[0],
                        "ci_lo": np.percentile(d[1:], lo_q),
                        "ci_hi": np.percentile(d[1:], hi_q),
                        "p_raw": bootstrap_p(d[1:]),
                    }
                )
            p_h = holm([x["p_raw"] for x in block])
            for x, ph in zip(block, p_h, strict=True):
                x["p_holm"] = float(ph)
            comp_rows += block
    comps = pd.DataFrame(comp_rows)
    comps.to_csv(out / "comparisons.csv", index=False)
    # the pooled AUPRC Holm p of the source run must come out unchanged
    holm_err = max(
        abs(logged[f"diff/{x.a}_minus_{x.b}/AUPRC_p_holm"] - x.p_holm)
        for x in comps.query("weighting == 'pooled' and metric == 'AUPRC'").itertuples()
    )
    checks["pooled_auprc_p_holm_max_abs_diff_vs_logged"] = holm_err
    assert holm_err < 1e-12, holm_err

    # patients, thesis labels only
    pat = pd.DataFrame(
        {
            "patient": labels,
            "n_pos_tiles": n_pos.astype(int),
            "n_neg_tiles": n_neg.astype(int),
            "pooled_share_pos": n_pos / n_pos.sum(),
            "pooled_share_neg": n_neg / n_neg.sum(),
        }
    )
    for k, spec in config.models.items():
        pat[f"auroc_pos_vs_all_neg_{k}"] = np.mean(
            [pat_auroc[c] for c in spec.columns], axis=0
        )
    pat = pat.sort_values("patient", key=lambda s: s.str[1:].astype(int))
    pat.to_csv(out / "patients.csv", index=False)
    share = n_pos / n_pos.sum()
    checks["counts"] = {
        "n_tiles": len(tiles),
        "n_pos": int(n_pos.sum()),
        "n_neg": int(n_neg.sum()),
        "n_patients": n_p,
        "patients_with_pos_tiles": int((n_pos > 0).sum()),
        "patients_with_neg_tiles": int((n_neg > 0).sum()),
        "largest_patient_share_pos": float(share.max()),
        "largest_patient_share_neg": float((n_neg / n_neg.sum()).max()),
        "effective_n_patients_pos": float(1 / (share**2).sum()),
        "pooled_prevalence": float(n_pos.sum() / len(tiles)),
        "balanced_prevalence": float(
            (n_pos > 0).sum() / ((n_pos > 0).sum() + (n_neg > 0).sum())
        ),
        "n_resamples": n_b,
        "resamples_seed": int(r["seed"]),
    }
    (out / "checks.json").write_text(json.dumps(checks, indent=2))
    np.savez_compressed(
        out / "replicates.npz",
        **{f"{k}__{w}__{m}": v[1:] for (k, w, m), v in model.items()},
    )
    return private


@with_cli_args(["+postprocessing=tile/case_balanced_tile"])
@hydra.main(
    config_path="../../configs", config_name="postprocessing", version_base=None
)
@autolog
def main(config: DictConfig, logger: MLFlowLogger) -> None:
    logger.experiment.set_tag(logger.run_id, "code_commit", code_commit(*CODE))
    with TemporaryDirectory() as tmp:
        out = Path(tmp)
        preflight(out, compute(config, out))
        logger.log_artifacts(tmp)
        models = pd.read_csv(out / "models.csv")
        comps = pd.read_csv(out / "comparisons.csv")
    metrics = {
        f"test/{x.model}/{x.weighting}/{x.metric}_{s}": float(getattr(x, s))
        for x in models.itertuples()
        for s in ("point", "ci_lo", "ci_hi")
    }
    metrics |= {
        f"diff/{x.a}_minus_{x.b}/{x.weighting}/{x.metric}_{s}": float(getattr(x, s))
        for x in comps.itertuples()
        for s in ("diff", "ci_lo", "ci_hi", "p_raw", "p_holm")
    }
    logger.log_metrics(metrics)


if __name__ == "__main__":
    main()
