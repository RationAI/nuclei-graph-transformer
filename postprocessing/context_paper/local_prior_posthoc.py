"""Post-hoc local-prior correction of the proposed model (context paper, test P1).

Each nucleus's logit minus β times the logit of a local prior: the mean predicted probability of
the other nuclei within 200 µm, smoothed toward the validation mean. β is chosen on validation;
the fixed metrics M1-M5 of the plan are reported on PANDA Radboud test, per seed and as the seed
mean, with the canonical slide bootstrap for the difference to β = 0.

Stages:
    prior    per nucleus and split: neighbours within the radius, their summed probabilities
             (per seed) and their carcinoma labels (disk)
    analyze  the β curve on validation and test, the chosen β, bootstrap

    python -m postprocessing.context_paper.local_prior_posthoc stages=[prior,analyze]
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
from scipy.spatial import cKDTree
from tqdm import tqdm

import postprocessing.foci_training.small_foci_radboud as w1
from nuclei_graph.data.foci import nucleus_keys
from postprocessing.common import results_folder
from postprocessing.predictions import load_resamples
from postprocessing.privacy import check_private
from postprocessing.stats import (
    bin_logits,
    bootstrap_p,
    hist_metrics,
    percentile_interval,
    slide_histograms,
    spearman,
    youden_threshold,
)


BENIGN_CLASS = 2  # vertex-rule class of the Radboud label masks: benign epithelium
METRICS = ("M1", "M2", "M2_within", "M3_carcinoma", "M3_benign", "M4", "M5")


# --------------------------------------------------------------------------
# Inputs
# --------------------------------------------------------------------------


def load(config: DictConfig, split: str) -> tuple[dict, dict, list[NDArray]]:
    """Nuclei of the split, their evaluation index and the proposed model's logits per seed."""
    data = w1.load_split(config, split)
    ix = w1.eval_index(config, data)
    zs = w1.existing_scores(config, "main", data)
    assert len(zs) == 3, "three seeds expected"
    return data, ix, zs


def slide_prior(job: dict) -> dict:
    """One slide: neighbour count, summed probabilities and carcinoma labels within the radius.

    The nucleus itself is excluded (a pair at distance 0 with itself; duplicate centroids of
    two nuclei both count).
    """
    nuc = pd.read_parquet(job["path"], columns=["id", "centroid"])
    keys = nucleus_keys(nuc["id"].to_numpy())
    order = np.argsort(keys, kind="stable")
    assert np.array_equal(keys[order], job["keys"]), "nuclei differ"
    xy = np.stack(nuc["centroid"].to_numpy()[order]).astype(np.float64)
    xy *= np.array([job["mpp_x"], job["mpp_y"]])
    p, y, r = job["p"], job["y"].astype(np.float64), job["radius"]
    n = len(xy)
    tree = cKDTree(xy)
    count = np.zeros(n, np.int32)
    sum_p = np.zeros_like(p, dtype=np.float64)
    sum_y = np.zeros(n, np.float64)
    for lo in range(0, n, job["chunk"]):
        hi = min(lo + job["chunk"], n)
        pairs = cKDTree(xy[lo:hi]).sparse_distance_matrix(
            tree, r, output_type="ndarray"
        )
        i, j = pairs["i"], pairs["j"]
        keep = i + lo != j
        i, j = i[keep], j[keep]
        count[lo:hi] = np.bincount(i, minlength=hi - lo)
        sum_y[lo:hi] = np.bincount(i, weights=y[j], minlength=hi - lo)
        for s in range(p.shape[1]):
            sum_p[lo:hi, s] = np.bincount(i, weights=p[j, s], minlength=hi - lo)
    return {"count": count, "sum_p": sum_p, "sum_y": sum_y}


def stage_prior(config: DictConfig) -> None:
    out = Path(config.write_path)
    out.mkdir(parents=True, exist_ok=True)
    for split in ("validation", "test"):
        path = out / f"prior_{split}.npz"
        if path.exists():
            continue
        data, _, zs = load(config, split)
        p = 1.0 / (1.0 + np.exp(-np.stack(zs, 1).astype(np.float64)))
        starts = np.r_[0, np.cumsum(np.bincount(data["slide"]))]
        jobs = [
            {
                "path": row.slide_nuclei_path,
                "mpp_x": float(row.mpp_x),
                "mpp_y": float(row.mpp_y),
                "keys": data["key"][starts[s] : starts[s + 1]],
                "p": p[starts[s] : starts[s + 1]],
                "y": data["y"][starts[s] : starts[s + 1]],
                "radius": float(config.prior.radius_um),
                "chunk": int(config.prior.chunk),
            }
            for s, row in enumerate(data["slides"].itertuples())
        ]
        with mp.get_context("spawn").Pool(int(config.prior.workers)) as pool:
            parts = list(
                tqdm(pool.imap(slide_prior, jobs), total=len(jobs), desc=split)
            )
        np.savez(
            path,
            count=np.concatenate([q["count"] for q in parts]),
            sum_p=np.concatenate([q["sum_p"] for q in parts]),
            sum_y=np.concatenate([q["sum_y"] for q in parts]),
            key=data["key"],
        )


def read_prior(config: DictConfig, data: dict) -> dict:
    prior = dict(np.load(Path(config.write_path) / f"prior_{data['split']}.npz"))
    assert np.array_equal(prior["key"], data["key"]), "prior: nuclei differ"
    return prior


def prior_logit(
    prior: dict, seed: int, mean_p: float, m: float, clip: float
) -> NDArray:
    """The logit of the neighbours' mean probability, smoothed toward `mean_p` with m pseudo-nuclei."""
    pi = (prior["sum_p"][:, seed] + m * mean_p) / (prior["count"] + m)
    pi = np.clip(pi, 1e-7, 1 - 1e-7)
    return np.clip(np.log(pi) - np.log1p(-pi), -clip, clip)


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------


def groups(data: dict, ix: dict, prior: dict) -> dict:
    y = data["y"]
    small = np.isin(ix["bin"], ix["small_bins"])
    benign_epi = (y == 0) & (data["cls"] == BENIGN_CLASS)
    with np.errstate(invalid="ignore", divide="ignore"):
        share = np.where(prior["count"] > 0, prior["sum_y"] / prior["count"], np.nan)
    return {"small": small, "benign_epi": benign_epi, "share": share}


def auroc(pos: NDArray, neg: NDArray) -> float:
    """Mann-Whitney AUROC (ties count half)."""
    s = np.concatenate([pos, neg])
    order = np.argsort(s, kind="stable")
    ranks = np.empty(len(s))
    ss = s[order]
    first = np.r_[0, np.flatnonzero(ss[1:] != ss[:-1]) + 1]
    last = np.r_[first[1:], len(ss)]
    mid = (first + last - 1) / 2.0 + 1.0
    ranks[order] = np.repeat(mid, last - first)
    n1, n0 = len(pos), len(neg)
    return float((ranks[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def within_slide_auroc(z: NDArray, data: dict, g: dict) -> float:
    """Per-slide AUROC of small-focus nuclei against the same slide's benign epithelium.

    Averaged with weights = small-focus nuclei, over the slides holding both.
    """
    total, weight = 0.0, 0
    starts = np.r_[0, np.cumsum(np.bincount(data["slide"]))]
    for s in range(len(starts) - 1):
        sl = slice(starts[s], starts[s + 1])
        pos, neg = z[sl][g["small"][sl]], z[sl][g["benign_epi"][sl]]
        if len(pos) and len(neg):
            total += auroc(pos, neg) * len(pos)
            weight += len(pos)
    return total / weight


def average_precision(y: NDArray, z: NDArray) -> float:
    from sklearn.metrics import average_precision_score

    return float(average_precision_score(y, z))


def metrics(z: NDArray, data: dict, g: dict, t_m1: float, t_youden: float) -> dict:
    y = data["y"]
    small, be, share = g["small"], g["benign_epi"], g["share"]
    out = {
        "M1": float((z[small] >= t_m1).mean()),
        "M2": auroc(z[small], z[be]),
        "M2_within": within_slide_auroc(z, data, g),
        "M4": average_precision(y, z),
        "M5": float((z[be] >= t_youden).mean()),
    }
    for name, cls in (("carcinoma", 1), ("benign", 0)):
        sel = (y == cls) & np.isfinite(share)
        out[f"M3_{name}"] = spearman(z[sel], share[sel])
    return out


def threshold_at_fpr(neg: NDArray, fpr: float) -> float:
    return w1.threshold_at_fpr(neg, fpr)


# --------------------------------------------------------------------------
# analyze
# --------------------------------------------------------------------------


def curves(config: DictConfig) -> tuple[pd.DataFrame, dict]:
    """Validation and test metrics along the β grid, per seed; the validation thresholds."""
    betas = [float(b) for b in config.prior.betas]
    m, clip = float(config.prior.pseudo_count), float(config.fusion.logit_clip)
    val, ix_v, z_v = load(config, "validation")
    pr_v = read_prior(config, val)
    g_v = groups(val, ix_v, pr_v)
    mean_p = [float((1 / (1 + np.exp(-z.astype(np.float64)))).mean()) for z in z_v]
    thresholds: dict = {"mean_p_validation": mean_p, "seeds": []}
    rows = []
    for seed, z in enumerate(z_v):
        lp = prior_logit(pr_v, seed, mean_p[seed], m, clip)
        t0, _ = youden_threshold(val["y"], z)
        target = float(
            (z[g_v["benign_epi"]] >= t0).mean()
        )  # M1: β = 0's benign-epithelium FPR
        per_beta = {}
        for b in betas:
            zb = z - b * lp
            t_y, _ = youden_threshold(val["y"], zb)
            t_m1 = threshold_at_fpr(zb[g_v["benign_epi"]], target)
            per_beta[b] = {"youden": t_y, "m1": t_m1}
            rows.append(
                {
                    "split": "validation",
                    "seed": seed,
                    "beta": b,
                    **metrics(zb, val, g_v, t_m1, t_y),
                }
            )
        thresholds["seeds"].append(
            {"benign_epi_fpr_target": target, "thresholds": per_beta}
        )
    del val, z_v, pr_v
    test, ix_t, z_t = load(config, "test")
    pr_t = read_prior(config, test)
    g_t = groups(test, ix_t, pr_t)
    for seed, z in enumerate(z_t):
        lp = prior_logit(pr_t, seed, mean_p[seed], m, clip)
        for b in betas:
            t = thresholds["seeds"][seed]["thresholds"][b]
            rows.append(
                {
                    "split": "test",
                    "seed": seed,
                    "beta": b,
                    **metrics(z - b * lp, test, g_t, t["m1"], t["youden"]),
                }
            )
    return pd.DataFrame(rows), {
        "thresholds": thresholds,
        "test": (test, ix_t, z_t, pr_t, g_t),
    }


def chosen_betas(curve: pd.DataFrame) -> dict[str, float]:
    """β maximising the validation seed mean of M2, and of M4."""
    v = curve[curve["split"] == "validation"].groupby("beta")[["M2", "M4"]].mean()
    return {"max_M2": float(v["M2"].idxmax()), "max_M4": float(v["M4"].idxmax())}


def bootstrap(config: DictConfig, inputs: dict, beta: float) -> pd.DataFrame:
    """Seed-mean difference (β - 0) of M1, M2, M4 and M5 over the canonical slide resamples."""
    test, ix, zs, prior, g = inputs["test"]
    thr = inputs["thresholds"]
    m, clip = float(config.prior.pseudo_count), float(config.fusion.logit_clip)
    b = config.bootstrap
    weights = load_resamples(
        b.resamples,
        test["slides"]["slide_id"].tolist(),
        ix["positive_slides"],
        int(b.resamples_seed),
    )
    n_s, n_bins = len(test["slides"]), int(b.histogram.n_bins)
    slide, y = test["slide"], test["y"]
    reps: dict[float, dict[str, list]] = {}
    for bb in (0.0, beta):
        per = {k: [] for k in ("M1", "M2", "M4", "M5")}
        for seed, z in enumerate(zs):
            lp = prior_logit(prior, seed, thr["mean_p_validation"][seed], m, clip)
            zb = z - bb * lp
            t = thr["seeds"][seed]["thresholds"][bb]
            bins = bin_logits(zb, -clip, clip, n_bins)
            pos_all, neg_all = slide_histograms(slide, bins, y, n_s, n_bins)
            sel = g["small"] | g["benign_epi"]
            pos_m2, neg_m2 = slide_histograms(
                slide[sel], bins[sel], g["small"][sel].astype(np.int8), n_s, n_bins
            )
            per["M4"].append(
                hist_metrics(weights @ pos_all, weights @ neg_all)["AUPRC"]
            )
            per["M2"].append(hist_metrics(weights @ pos_m2, weights @ neg_m2)["AUROC"])
            hit = np.bincount(
                slide, weights=g["small"] & (zb >= t["m1"]), minlength=n_s
            )
            n_small = np.bincount(slide, weights=g["small"], minlength=n_s)
            fp = np.bincount(
                slide, weights=g["benign_epi"] & (zb >= t["youden"]), minlength=n_s
            )
            n_be = np.bincount(slide, weights=g["benign_epi"], minlength=n_s)
            per["M1"].append((weights @ hit) / (weights @ n_small))
            per["M5"].append((weights @ fp) / (weights @ n_be))
        reps[bb] = {k: np.mean(v, axis=0) for k, v in per.items()}
    rows = []
    level = float(b.ci_level)
    for k in ("M1", "M2", "M4", "M5"):
        diff = reps[beta][k] - reps[0.0][k]
        lo, hi = percentile_interval(diff, level)
        rows.append(
            {
                "metric": k,
                "beta": beta,
                "delta_ci_lo": lo,
                "delta_ci_hi": hi,
                "p": bootstrap_p(diff),
            }
        )
    return pd.DataFrame(rows)


def summary(curve: pd.DataFrame, betas: dict[str, float]) -> pd.DataFrame:
    """Test seed mean and SD at β = 0 and the chosen β values, with the difference to β = 0."""
    t = curve[curve["split"] == "test"]
    keep = {"beta_0": 0.0, **{f"beta_{k}": v for k, v in betas.items()}}
    rows = []
    base = t[t["beta"] == 0.0][list(METRICS)]
    for name, b in keep.items():
        cur = t[t["beta"] == b][list(METRICS)]
        for k in METRICS:
            rows.append(
                {
                    "setting": name,
                    "beta": b,
                    "metric": k,
                    "mean": float(cur[k].mean()),
                    "seed_sd": float(cur[k].std(ddof=1)),
                    "delta_vs_beta0": float(cur[k].mean() - base[k].mean()),
                    "seed_sd_beta0": float(base[k].std(ddof=1)),
                }
            )
    return pd.DataFrame(rows)


def stage_analyze(config: DictConfig, out: Path) -> None:
    curve, inputs = curves(config)
    curve.to_csv(out / "beta_curve_per_seed.csv", index=False)
    mean = curve.groupby(["split", "beta"])[list(METRICS)].agg(["mean", "std"])
    mean.columns = [f"{a}_{b}" for a, b in mean.columns]
    mean.reset_index().to_csv(out / "beta_curve.csv", index=False)
    betas = chosen_betas(curve)
    summary(curve, betas).to_csv(out / "summary_test.csv", index=False)
    boot = pd.concat(
        [bootstrap(config, inputs, b) for b in sorted(set(betas.values())) if b != 0.0]
        or [pd.DataFrame()],
        ignore_index=True,
    )
    boot.to_csv(out / "bootstrap_test.csv", index=False)
    test = inputs["test"]
    settings = {
        "chosen_betas": betas,
        "thresholds": inputs["thresholds"],
        "prior": OmegaConf.to_container(config.prior, resolve=True),
        "counts_test": {
            "nuclei": len(test[0]["y"]),
            "small_focus_nuclei": int(test[4]["small"].sum()),
            "benign_epithelium_nuclei": int(test[4]["benign_epi"].sum()),
            "nuclei_without_neighbours": int((test[3]["count"] == 0).sum()),
        },
        "models": {
            "training_runs": list(config.existing_models.main.training_runs),
            "eval_runs": list(config.existing_models.main.eval_runs),
        },
        "definitions": {
            "M1": "small-focus recall at the threshold with beta 0's validation FPR on benign epithelium (that seed's Youden threshold)",
            "M2": "AUROC of small-focus carcinoma nuclei against benign-epithelium nuclei of all slides",
            "M2_within": "per-slide AUROC of small-focus nuclei against the same slide's benign epithelium, mean weighted by small-focus nuclei",
            "M3": "Spearman of the logit with the carcinoma share of the other nuclei within the radius, within each class (not partial: the plan names no control variable)",
            "M4": "average precision over all nuclei",
            "M5": "FPR on benign epithelium at the variant's validation Youden threshold",
        },
    }
    (out / "settings.json").write_text(json.dumps(settings, indent=1, default=float))
    print(summary(curve, betas).round(4).to_string())
    print(boot.round(4).to_string())


STAGES = {"analyze": stage_analyze}


@with_cli_args(["+postprocessing=context_paper/local_prior_posthoc"])
@hydra.main(
    config_path="../../configs", config_name="postprocessing", version_base=None
)
@autolog
def main(config: DictConfig, logger: MLFlowLogger) -> None:
    if "prior" in config.stages:
        stage_prior(config)
    with results_folder(logger) as out:
        for name in config.stages:
            if name in STAGES:
                (out / name).mkdir()
                STAGES[name](config, out / name)
        check_private(out, run_ids=w1.study_run_ids(config))


if __name__ == "__main__":
    main()
