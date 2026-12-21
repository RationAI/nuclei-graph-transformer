# ruff: noqa: N803  (W and S as in the transplant analysis)
"""Test accuracy beside the critical size, and ranking within pieces (context paper).

Two checks on the models of the size sweep (postprocessing.context_paper.piece_size_sweep).
First, the standard nucleus-level test metrics of every model (AUROC, AUPRC, recall and benign
false-positive rate at the sweep's thresholds), from stored predictions, next to its critical
size and donor gap from the logged sweep run. Second, a check that does not depend on the logit
scale: within each crop, how often a piece nucleus that only one token recognises without
context scores above one that it does not, for the compared model and for the proposed model
on the same pairs, with intervals from the sweep's slide resamples.

    python -m postprocessing.context_paper.accuracy_ranking
"""

import json
from pathlib import Path

import hydra
import numpy as np
import pandas as pd
from mlflow.artifacts import download_artifacts
from numpy.typing import NDArray
from omegaconf import DictConfig, OmegaConf
from rationai.mlkit import autolog, with_cli_args
from rationai.mlkit.lightning.loggers import MLFlowLogger
from sklearn.metrics import average_precision_score, roc_auc_score

import postprocessing.context_paper.piece_size_sweep as ps
import postprocessing.context_paper.transplant_heads as th_mod
import postprocessing.foci.receptive_field_radboud as rf
from postprocessing.common import results_folder
from postprocessing.foci.foci_radboud import stored_scores
from postprocessing.privacy import check_private


def models(config: DictConfig) -> dict[str, tuple[list[str], list[float]]]:
    """Title: (evaluation runs, thresholds) of every model of the sweep."""
    a = config.accuracy_ranking
    out = {
        str(a.proposed_title): (
            list(config.proposed_model.eval_runs),
            [float(t) for t in rf.thresholds(config)],
        )
    }
    refs = [config.sweep.reference]
    for c in config.sweep.comparisons.values():
        out[str(c.title)] = (list(c.eval_runs), [float(t) for t in c.thresholds])
        if c.get("reference") is not None:
            refs.append(c.reference)
    for r in refs:
        out[str(r.title)] = (list(r.eval_runs), [float(t) for t in r.thresholds])
    return out


def test_accuracy(config: DictConfig, data: dict) -> pd.DataFrame:
    y = data["y"]
    known = y >= 0
    rows = []
    for title, (runs, thr) in models(config).items():
        scores = stored_scores(config, data, runs)
        for run, t, z in zip(runs, thr, scores, strict=True):
            yy, zz = y[known], z[known]
            rows.append(
                {
                    "model": title,
                    "eval_run": run[:8],
                    "auroc": roc_auc_score(yy, zz),
                    "auprc": average_precision_score(yy, zz),
                    "recall_at_threshold": float((zz[yy == 1] >= t).mean()),
                    "benign_fpr_at_threshold": float((zz[yy == 0] >= t).mean()),
                }
            )
            print(rows[-1], flush=True)
    return pd.DataFrame(rows)


def sweep_sizes(config: DictConfig) -> pd.DataFrame:
    """Critical size (benign surroundings, everything replaced) and donor gap per model."""
    a = config.accuracy_ranking
    uri = f"mlflow-artifacts:/37/{a.sweep_run}/artifacts"
    crit, rec = [], []
    for c_file, r_file, key in (
        ("critical_size.csv", "recall_by_size.csv", "head"),
        ("comparison_critical_size.csv", "comparison_recall_by_size.csv", "model"),
    ):
        c = pd.read_csv(download_artifacts(f"{uri}/{c_file}"))
        r = pd.read_csv(download_artifacts(f"{uri}/{r_file}"))
        if key == "head":
            c, r = c[c["head"] == "model"], r[r["head"] == "model"]
            c, r = (
                c.assign(model=str(a.proposed_title)),
                r.assign(model=str(a.proposed_title)),
            )
        crit.append(c)
        rec.append(r)
    c, r = pd.concat(crit), pd.concat(rec)
    c = c[
        (c["nuclei_set"] == "piece")
        & (c["condition"] == "T2")
        & (c["surroundings_replaced"] == "all")
        & (c["recall_level"] == 0.5)
    ]
    r = r[
        (r["nuclei_set"] == "piece")
        & (r["surroundings_replaced"] == "all")
        & (r["piece_nuclei"] == int(a.gap_size))
    ]
    gap = r.pivot_table(index="model", columns="condition", values="recall")
    out = c.set_index("model")[
        ["critical_size", "critical_size_lo", "critical_size_hi"]
    ]
    out[f"donor_gap_at_{int(a.gap_size)}"] = gap["S2"] - gap["T2"]
    return out.reset_index()


def crop_pairs(p: pd.DataFrame, a: str, b: str, col: str) -> pd.DataFrame:
    """Per crop: the (a, b) nucleus pairs and the concordant ones (a above b, ties half)."""
    q = p[p["group"].isin([a, b])].copy()
    q["is_a"] = q["group"] == a
    q["r_all"] = q.groupby("crop_id")[col].rank(method="average")
    q["r_a"] = q[q["is_a"]].groupby("crop_id")[col].rank(method="average")
    qa = q[q["is_a"]]
    conc = (qa["r_all"] - qa["r_a"]).groupby(qa["crop_id"]).sum()
    na = q.groupby("crop_id")["is_a"].sum()
    nb = q.groupby("crop_id")["is_a"].size() - na
    g = pd.DataFrame({"conc": conc, "na": na, "nb": nb}).fillna(0.0)
    g["pairs"] = g["na"] * g["nb"]
    g["row"] = q.groupby("crop_id")["row"].first()
    return g[g["pairs"] > 0]


def pooled_auc(g: pd.DataFrame, W: NDArray, S: int) -> tuple[float, NDArray]:
    """Concordant share of all pairs, and in each slide resample."""
    r = g["row"].to_numpy()
    c = np.bincount(r, weights=g["conc"].to_numpy(), minlength=S)
    t = np.bincount(r, weights=g["pairs"].to_numpy(), minlength=S)
    return c.sum() / max(t.sum(), 1e-9), (W @ c) / np.maximum(W @ t, 1e-9)


def piece_scores(config: DictConfig, name: str, meta, units, members, z) -> dict:
    """Seed-mean logits of the proposed model and of the comparison `name` per piece nucleus."""
    lg = z[th_mod.KEYS].copy()
    lg["z_model"] = (
        z[list(th_mod.main_models(config)["name"])].to_numpy(np.float64).mean(1)
    )
    pts = {"proposed": ps.piece_table(config, lg, meta, units, members)[0]}
    runs = ps.comparison_runs(config)[name]
    n = int(config.ct.shards_cpu)
    zc = None
    for commit in sorted(set(runs["commit"])):
        d = ps.comparison_dir(config, name, commit)
        part = pd.concat(
            [pd.read_parquet(d / f"heads_{j}.parquet") for j in range(n)],
            ignore_index=True,
        )
        zc = part if zc is None else zc.merge(part, on=th_mod.KEYS, validate="1:1")
    lg = zc[th_mod.KEYS].copy()
    lg["z_model"] = zc[list(runs["name"])].to_numpy(np.float64).mean(1)
    pts["model"] = ps.piece_table(config, lg, meta, units, members)[0]
    return pts


def within_piece_auc(config: DictConfig, data: dict, W: NDArray) -> pd.DataFrame:
    a = config.accuracy_ranking
    comp = config.sweep.comparisons[str(a.ranking_model)]
    level = float(config.rf.ci_level)
    units_dir = ps.sweep_dir(config, "units")
    units = pd.read_parquet(units_dir / "units.parquet")
    members = pd.read_parquet(units_dir / "members.parquet")
    meta, z = ps.load_sweep(config)
    refs = {"model": comp.reference, "proposed": config.sweep.reference}
    own = ps.own_token_groups(config, data, members, refs)
    names = {
        "both": "both",
        "neither": "neither",
        f"only {comp.reference.title}": "only model token",
        f"only {config.sweep.reference.title}": "only proposed token",
    }
    own["group"] = own["group"].map(names)
    per = {}
    for k, pt in piece_scores(
        config, str(a.ranking_model), meta, units, members, z
    ).items():
        p = pt.merge(units[["unit", "m"]], on="unit", validate="m:1")
        p = p.merge(own, on="gid", validate="m:1")
        keep = [ps.radius_label(config, R) in ("own", "all") for R in p["R_um"]]
        per[k] = p[keep]
    rows = []
    for cond in ("T2", "S2", "none"):
        for m in ps.sizes(config):
            for c in a.contrasts:
                vals = {}
                for k, p in per.items():
                    q = p[(p["condition"] == cond) & (p["m"] == m)]
                    g = crop_pairs(q, str(c.above), str(c.below), "z_model")
                    vals[k] = (*pooled_auc(g, W, W.shape[1]), len(g), g["pairs"].sum())
                (vm, bm, crops, pairs), (vp, bp, _, _) = vals["model"], vals["proposed"]
                lo, hi = ps.crossing_interval(bm - bp, level)
                lo_m, hi_m = ps.crossing_interval(bm, level)
                rows.append(
                    {
                        "condition": cond,
                        "piece_nuclei": m,
                        "contrast": str(c.title),
                        "above": str(c.above),
                        "below": str(c.below),
                        "crops": crops,
                        "pairs": int(pairs),
                        "auc_model": vm,
                        "auc_model_lo": lo_m,
                        "auc_model_hi": hi_m,
                        "auc_proposed": vp,
                        "difference": vm - vp,
                        "difference_lo": lo,
                        "difference_hi": hi,
                    }
                )
    return pd.DataFrame(rows)


def stage_analyze(config: DictConfig, out: Path) -> None:
    data, ix = rf.test_data(config)
    per = test_accuracy(config, data)
    per.to_csv(out / "test_accuracy_per_seed.csv", index=False)
    acc = (
        per.groupby("model", sort=False)
        .agg(
            seeds=("eval_run", "size"),
            auroc=("auroc", "mean"),
            auroc_sd=("auroc", "std"),
            auprc=("auprc", "mean"),
            auprc_sd=("auprc", "std"),
            recall_at_threshold=("recall_at_threshold", "mean"),
            benign_fpr_at_threshold=("benign_fpr_at_threshold", "mean"),
        )
        .reset_index()
    )
    acc = acc.merge(sweep_sizes(config), on="model", how="left", validate="1:1")
    acc.to_csv(out / "test_accuracy_and_critical_size.csv", index=False)
    W = rf.resample_weights(config, data, ix)
    rank = within_piece_auc(config, data, W)
    rank.to_csv(out / "within_piece_auc.csv", index=False)
    (out / "settings.json").write_text(
        json.dumps(
            {
                "accuracy_ranking": OmegaConf.to_container(
                    config.accuracy_ranking, resolve=True
                ),
                "nuclei": len(data["y"]),
                "labelled": int((data["y"] >= 0).sum()),
                "resamples": int(W.shape[0]),
                "auc_within_piece": "pairs of piece nuclei in the same crop (surroundings 'own' or 'all'), one of group `above`, one of `below`; share where the `above` nucleus has the higher seed-mean logit, ties half; pooled over crops, slides weighted by the resamples",
            },
            indent=1,
        )
    )
    pd.set_option("display.width", 250)
    print(acc.round(4).to_string())
    print(rank.round(3).to_string())


@with_cli_args(["+postprocessing=context_paper/accuracy_ranking"])
@hydra.main(
    config_path="../../configs", config_name="postprocessing", version_base=None
)
@autolog
def main(config: DictConfig, logger: MLFlowLogger) -> None:
    with results_folder(logger) as out:
        stage_analyze(config, out)
        runs = {r for v in models(config).values() for r in v[0]}
        check_private(out, run_ids=runs | {str(config.accuracy_ranking.sweep_run)})


if __name__ == "__main__":
    main()
