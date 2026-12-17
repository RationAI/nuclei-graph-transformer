# ruff: noqa: RUF001, RUF002, RUF003, ISC004  (mathematical symbols in text are intended)
"""Check: does local context rank small-focus carcinoma nuclei lower without a threshold?

The groups run f666d5c2 reports recall at each model's own Youden threshold: k-NN − self-only is
−50.1 pp on slides with < 5 % carcinoma nuclei. Recall mixes ranking and calibration, so this asks
the same with AUROC (PANDA Radboud test, seed-mean probability, carcinoma nuclei binned by the
carcinoma share of their slide as f666d5c2). Per model and bin: AUROC against every benign nucleus,
AUROC against the benign nuclei of the bin's slides, and recall at the own Youden threshold
(asserted equal to f666d5c2). AUROC under a slide resample is exact, from pair counts per
(carcinoma slide, benign slide); CIs and paired k-NN − self-only p values from the saved stratified
slide resamples, Holm over the AUROC differences.

Writes `results.csv`, `differences.csv`, `report.md` and `checks.json` to `out_dir` and logs them
in a run nested under the thesis model (`compute_only=true`: files only).
"""

import json
import multiprocessing as mp
from pathlib import Path

import hydra
import numpy as np
import pandas as pd
from numpy.typing import NDArray
from omegaconf import DictConfig, OmegaConf
from rationai.mlkit import autolog, with_cli_args
from rationai.mlkit.lightning.loggers import MLFlowLogger
from sklearn.metrics import roc_auc_score
from tqdm import tqdm

from nuclei_graph.mlflow_utils import tag_parent_run
from postprocessing.bootstrap_sources import bootstrap_p, holm
from postprocessing.common import REPO, code_commit
from postprocessing.disagreement_groups import load_test, metric_slug


SOURCES = (
    "postprocessing/checks/small_foci_threshold_free.py",
    "configs/postprocessing/checks/small_foci_threshold_free.yaml",
    "postprocessing/disagreement_groups.py",
    "configs/postprocessing/disagreement_groups.yaml",
)
OUTPUTS = ("results.csv", "differences.csv", "report.md", "checks.json")


# --------------------------------------------------------------------------
# Exact pair counts per (carcinoma slide, benign slide)
# --------------------------------------------------------------------------

_G: dict = {}


def _column(t: int) -> tuple[int, NDArray]:
    lo, hi = _G["neg_starts"][t], _G["neg_starts"][t + 1]
    neg = np.sort(_G["neg_p"][lo:hi])
    pos_p = _G["pos_p"]
    below = np.searchsorted(neg, pos_p, "left")
    tied = np.searchsorted(neg, pos_p, "right") - below
    count = below + 0.5 * tied
    return t, np.bincount(_G["pos_s"], weights=count, minlength=_G["n_slides"])


def pair_counts(
    p: NDArray, y: NDArray, slide: NDArray, n_slides: int, workers: int
) -> NDArray[np.float64]:
    """C[s, t]: carcinoma nuclei of slide s ranked above benign nuclei of slide t (ties ½)."""
    pos = y == 1
    order = np.argsort(p[pos], kind="stable")
    neg_slide = slide[~pos]
    assert (np.diff(neg_slide) >= 0).all(), "predictions not sorted by slide"
    _G.update(
        pos_p=p[pos][order],
        pos_s=slide[pos][order],
        neg_p=p[~pos],
        neg_starts=np.r_[0, np.cumsum(np.bincount(neg_slide, minlength=n_slides))],
        n_slides=n_slides,
    )
    c = np.zeros((n_slides, n_slides))
    todo = [t for t in range(n_slides) if _G["neg_starts"][t + 1] > _G["neg_starts"][t]]
    with mp.get_context("fork").Pool(workers) as pool:
        for t, col in tqdm(
            pool.imap_unordered(_column, todo, chunksize=4), total=len(todo), desc="C"
        ):
            c[:, t] = col
    _G.clear()
    return c


def auroc_reps(
    c: NDArray, pos_n: NDArray, neg_n: NDArray, rows: NDArray, cols: NDArray, w: NDArray
) -> tuple[float, NDArray]:
    """Point AUROC and its replicates: Σ w_s w_t C[s, t] / (Σ w_s P_s · Σ w_t N_t)."""
    sub = c[np.ix_(rows, cols)]
    point = sub.sum() / (pos_n[rows].sum() * neg_n[cols].sum())
    wr, wc = w[:, rows], w[:, cols]
    num = ((wr @ sub) * wc).sum(1)
    den = (wr @ pos_n[rows]) * (wc @ neg_n[cols])
    return float(point), num / den


def ci(reps: NDArray, level: float) -> tuple[float, float]:
    a = (1 - level) / 2 * 100
    lo, hi = np.percentile(reps[np.isfinite(reps)], [a, 100 - a])
    return float(lo), float(hi)


# --------------------------------------------------------------------------
# Computation
# --------------------------------------------------------------------------


def share_bins(
    config: DictConfig, slide: NDArray, carc: NDArray, n_slides: int
) -> list:
    """Slides of each share bin (≥ 1 carcinoma nucleus), sizes asserted against f666d5c2."""
    per_n = np.bincount(slide, minlength=n_slides)
    per_c = np.bincount(slide, weights=carc, minlength=n_slides)
    edges = np.asarray(config.groups.share_edges, float)
    b = np.clip(
        np.searchsorted(edges, per_c / per_n, side="right") - 1, 0, len(edges) - 2
    )
    stored = pd.read_csv(Path(config.group_dir) / "groups.csv")
    stored = stored[stored["section"] == "carcinoma share of slide"]
    bins = []
    for i, label in enumerate(config.groups.share_labels):
        rows = np.flatnonzero((b == i) & (per_c > 0))
        ref = stored[stored["group"] == label].iloc[0]
        assert int(per_c[rows].sum()) == ref["n"] and len(rows) == ref["n_slides"], (
            label
        )
        bins.append({"label": label, "rows": rows})
    return bins


def compute(config: DictConfig) -> tuple[Path, dict]:
    out = Path(config.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    group_dir = Path(config.group_dir)
    level = float(config.bootstrap.ci_level)
    models = list(config.models)
    runs = {m: list(config.configurations[m].eval_runs) for m in models}
    data = load_test(config, runs)
    slide, y = data["slide"], data["y"]
    n_slides = len(data["slides"])
    carc, ben = y == 1, y == 0

    saved = np.load(config.resamples)
    w = saved["multiplicities"].astype(np.float64)
    assert w.shape[1] == n_slides and int(saved["seed"]) == config.resamples_seed
    per_c = np.bincount(slide, weights=carc, minlength=n_slides)
    per_b = np.bincount(slide, weights=ben, minlength=n_slides)
    # strata of the saved resamples: slides with >= 1 carcinoma nucleus vs the rest
    assert np.array_equal(saved["positive"], per_c > 0)
    bins = share_bins(config, slide, carc, n_slides)
    all_cols = np.flatnonzero(per_b > 0)

    th = pd.read_csv(group_dir / "thresholds.csv").set_index("configuration")
    stored_metrics = pd.read_csv(group_dir / "metrics.csv")
    stored_deltas = pd.read_csv(group_dir / "deltas.csv")

    results, reps = [], {}
    checks: dict = {
        "nuclei": len(y),
        "carcinoma_nuclei": int(carc.sum()),
        "benign_nuclei": int(ben.sum()),
        "slides": n_slides,
        "slides_with_carcinoma": int((per_c > 0).sum()),
        "resamples": str(config.resamples),
        "eval_runs": runs,
        "group_run": config.links.group_run,
        "sklearn_max_abs_diff": 0.0,
        "overall_auroc_seed_mean_probability": {},
    }
    for m in models:
        p = data["p_mean"][m]
        c = pair_counts(p, y, slide, n_slides, int(config.workers))
        overall = c.sum() / (carc.sum() * ben.sum())
        assert abs(overall - roc_auc_score(y, p)) < 1e-9, m
        checks["overall_auroc_seed_mean_probability"][m] = float(overall)

        t = float(th.loc[m, "threshold"])
        hit = carc & (p >= t)
        for bn in bins:
            rows = bn["rows"]
            row: dict = {
                "model": m,
                "bin": bn["label"],
                "carcinoma_nuclei": int(per_c[rows].sum()),
                "slides": len(rows),
            }
            for v, cols in {"pooled": all_cols, "same": rows[per_b[rows] > 0]}.items():
                point, r = auroc_reps(c, per_c, per_b, rows, cols, w)
                sel = (carc & np.isin(slide, rows)) | (ben & np.isin(slide, cols))
                diff = abs(point - roc_auc_score(y[sel], p[sel]))
                assert diff < 1e-9, (m, bn["label"], v)
                checks["sklearn_max_abs_diff"] = max(
                    checks["sklearn_max_abs_diff"], diff
                )
                lo, hi = ci(r, level)
                row |= {
                    f"auroc_{v}": point,
                    f"auroc_{v}_lo": lo,
                    f"auroc_{v}_hi": hi,
                    f"benign_nuclei_{v}": int(per_b[cols].sum()),
                    f"undefined_{v}": int((~np.isfinite(r)).sum()),
                }
                reps[m, bn["label"], v] = r
            # recall at the model's own Youden threshold, as f666d5c2
            k = np.bincount(slide[hit], minlength=n_slides).astype(np.float64)
            r = 100 * (w[:, rows] @ k[rows]) / (w[:, rows] @ per_c[rows])
            point = 100 * k[rows].sum() / per_c[rows].sum()
            lo, hi = ci(r, level)
            ref = stored_metrics[
                (stored_metrics["group"] == bn["label"])
                & (stored_metrics["configuration"] == m)
            ].iloc[0]
            assert abs(point - ref["value_pct"]) < 1e-9, (m, bn["label"])
            assert np.allclose((lo, hi), (ref["ci_lo"], ref["ci_hi"]), atol=1e-9)
            row |= {
                "threshold": t,
                "recall_pct": point,
                "recall_lo": lo,
                "recall_hi": hi,
            }
            reps[m, bn["label"], "recall"] = r
            results.append(row)
        print(f"{m}: done", flush=True)
    res = pd.DataFrame(results)
    dif = differences(res, reps, bins, stored_deltas, level)

    res.to_csv(out / "results.csv", index=False)
    dif.to_csv(out / "differences.csv", index=False)
    checks["recall_matches_group_run"] = True
    checks["code_commit"] = code_commit(*SOURCES)
    (out / "checks.json").write_text(json.dumps(checks, indent=1, default=str))
    (out / "report.md").write_text(report(config, res, dif, checks, th, len(w)))
    return out, checks


def differences(
    res: pd.DataFrame, reps: dict, bins: list, stored: pd.DataFrame, level: float
) -> pd.DataFrame:
    """Paired k-NN − self-only per bin and metric; Holm over the AUROC differences."""
    rows = []
    for bn in bins:
        for v in ("pooled", "same", "recall"):
            d = reps["knn", bn["label"], v] - reps["self", bn["label"], v]
            ok = np.isfinite(d)
            col = "recall_pct" if v == "recall" else f"auroc_{v}"
            a = res[(res["model"] == "knn") & (res["bin"] == bn["label"])].iloc[0]
            s = res[(res["model"] == "self") & (res["bin"] == bn["label"])].iloc[0]
            lo, hi = ci(d, level)
            rows.append(
                {
                    "bin": bn["label"],
                    "metric": col,
                    "knn": a[col],
                    "self": s[col],
                    "difference": a[col] - s[col],
                    "ci_lo": lo,
                    "ci_hi": hi,
                    "p": bootstrap_p(d[ok]),
                    "resamples_used": int(ok.sum()),
                }
            )
            if v == "recall":  # f666d5c2: Δ = self − k-NN
                ref = stored[
                    (stored["pair"] == "self_vs_knn") & (stored["group"] == bn["label"])
                ].iloc[0]
                assert abs(rows[-1]["difference"] + ref["delta_pp"]) < 1e-9
                assert np.allclose((lo, hi), (-ref["ci_hi"], -ref["ci_lo"]), atol=1e-9)
    dif = pd.DataFrame(rows)
    auc = dif["metric"] != "recall_pct"
    dif["p_holm_auroc"] = np.nan
    floored = np.maximum(dif.loc[auc, "p"].to_numpy(), 1 / dif["resamples_used"].min())
    dif.loc[auc, "p_holm_auroc"] = holm(floored)
    return dif


def fmt_p(p: float, n: int) -> str:
    return f"< {2 / n:.3f}" if p == 0 else f"{p:.3f}"


def report(
    config: DictConfig,
    res: pd.DataFrame,
    dif: pd.DataFrame,
    checks: dict,
    th: pd.DataFrame,
    n: int,
) -> str:
    o = checks["overall_auroc_seed_mean_probability"]
    short = dict(config.models)
    lines = [
        "# Small foci without a threshold: self-only vs k-NN (PANDA Radboud test)",
        "",
        "Shape embedding, no position encoding; probability = mean of three seeds per nucleus. "
        "Carcinoma nuclei binned by the carcinoma share of their slide (as run f666d5c2). "
        "AUROC pooled = bin's carcinoma nuclei vs all "
        f"{checks['benign_nuclei']:,} benign nuclei; AUROC same-slide = vs the benign nuclei of "
        "the bin's slides only. Recall at each model's own seed-mean validation Youden threshold "
        f"(self-only {th.loc['self', 'threshold']:.4f}, k-NN {th.loc['knn', 'threshold']:.4f}). "
        f"95 % percentile CIs: stratified slide bootstrap (B = {n:,}, seed {config.resamples_seed}, "
        "shared across models). Overall AUROC (all carcinoma vs all benign, seed-mean probability): "
        f"self-only {o['self']:.4f}, k-NN {o['knn']:.4f}.",
        "",
        "## Per model",
        "",
        "| bin | carcinoma nuclei (slides) | model | AUROC vs all benign | "
        "AUROC vs same-slide benign | recall at own Youden (%) |",
        "|---|---:|---|---|---|---|",
    ]
    order = {lab: i for i, lab in enumerate(res["bin"].unique())} | {
        "self": 0,
        "knn": 1,
    }
    for r in res.sort_values(["bin", "model"], key=lambda s: s.map(order)).itertuples():
        lines.append(
            f"| {r.bin} | {r.carcinoma_nuclei:,} ({r.slides}) | {short[r.model]} | "
            f"{r.auroc_pooled:.3f} [{r.auroc_pooled_lo:.3f}, {r.auroc_pooled_hi:.3f}] | "
            f"{r.auroc_same:.3f} [{r.auroc_same_lo:.3f}, {r.auroc_same_hi:.3f}] | "
            f"{r.recall_pct:.1f} [{r.recall_lo:.1f}, {r.recall_hi:.1f}] |"
        )
    lines += [
        "",
        "## Paired difference k-NN − self-only",
        "",
        "Two-sided bootstrap p = 2 × the smaller tail fraction; p (Holm) over the eight AUROC "
        "differences (p = 0 enters as 1/B, so those adjusted values are upper bounds). Recall "
        "differences reproduce f666d5c2 (sign flipped).",
        "",
        "| bin | metric | k-NN | self-only | k-NN − self-only [95 % CI] | p | p (Holm) |",
        "|---|---|---:|---:|---|---:|---:|",
    ]
    name = {
        "auroc_pooled": "AUROC vs all benign",
        "auroc_same": "AUROC vs same-slide benign",
        "recall_pct": "recall (%) at own Youden",
    }
    for r in dif.itertuples():
        f = ".1f" if r.metric == "recall_pct" else ".3f"
        sf = "+" + f
        if np.isnan(r.p_holm_auroc):
            ph = "–"
        else:
            ph = f"≤ {r.p_holm_auroc:.3f}" if r.p == 0 else f"{r.p_holm_auroc:.3f}"
        lines.append(
            f"| {r.bin} | {name[r.metric]} | {r.knn:{f}} | {r.self:{f}} | "
            f"{r.difference:{sf}} [{r.ci_lo:{sf}}, {r.ci_hi:{sf}}] | "
            f"{fmt_p(r.p, r.resamples_used)} | {ph} |"
        )
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------
# Logging
# --------------------------------------------------------------------------


@autolog
def logged(config: DictConfig, logger: MLFlowLogger) -> None:
    tag_parent_run(logger.run_id, config.parent_run_id)
    client = logger.experiment
    for key, value in config.links.items():
        client.set_tag(logger.run_id, key, value)
    out, checks = compute(config)
    client.set_tag(logger.run_id, "code_commit", checks["code_commit"])
    for m in config.models:
        client.log_param(
            logger.run_id, f"{m}_eval_runs", ",".join(checks["eval_runs"][m])
        )

    metrics = {}
    for r in pd.read_csv(out / "results.csv").itertuples():
        for k in ("auroc_pooled", "auroc_same", "recall_pct"):
            metrics[f"{r.model}/{metric_slug(r.bin)}/{k}"] = float(getattr(r, k))
    for r in pd.read_csv(out / "differences.csv").itertuples():
        stem = f"knn_minus_self/{metric_slug(r.bin)}/{r.metric}"
        for k in ("difference", "ci_lo", "ci_hi", "p"):
            metrics[f"{stem}/{k}"] = float(getattr(r, k))
    logger.log_metrics(metrics)
    for name in OUTPUTS:
        logger.log_artifact(str(out / name))
    for source in SOURCES:
        logger.log_artifact(str(REPO / source), "code")
    (out / "config-resolved.yaml").write_text(OmegaConf.to_yaml(config, resolve=True))
    logger.log_artifact(str(out / "config-resolved.yaml"), "code")


@with_cli_args(["+postprocessing=checks/small_foci_threshold_free"])
@hydra.main(
    config_path="../../configs", config_name="postprocessing", version_base=None
)
def main(config: DictConfig) -> None:
    if config.compute_only:
        compute(config)
    else:
        logged(config)


if __name__ == "__main__":
    main()
