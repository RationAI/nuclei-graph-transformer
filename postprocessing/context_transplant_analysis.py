# ruff: noqa: RUF001, N803, ISC004  (symbols in text; W and R as in the text)
"""Analysis stages of `postprocessing.context_transplant`: checks, tables, report and MLflow run."""

import json
from itertools import pairwise
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from numpy.typing import NDArray
from omegaconf import DictConfig

import postprocessing.context_transplant as ct_mod
import postprocessing.receptive_field_radboud as rf
from postprocessing.common import markdown_table
from postprocessing.foci_radboud import preflight, stored_scores, weighted_median
from postprocessing.tile.bootstrap_pixel_vs_nuclei import git_info


MODELS = ("main", "knn", "self")
SEEDS = (0, 1, 2)


class PipelineCheckError(AssertionError):
    pass


def safe_weighted_median(values: NDArray, weights: NDArray) -> NDArray:
    """weighted_median over the resamples with positive total weight; NaN for the others."""
    out = np.full(weights.shape[0], np.nan)
    ok = weights.sum(1) > 0
    if ok.any():
        out[ok] = weighted_median(values, weights[ok])
    return out


def ci(reps: NDArray, level: float) -> tuple[float, float]:
    return rf.ci(np.asarray(reps, float), level)


def fmt(v: float, lo: float | None = None, hi: float | None = None, d: int = 3) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "–"
    if lo is None:
        return f"{v:+.{d}f}"
    return f"{v:+.{d}f} [{lo:+.{d}f}, {hi:+.{d}f}]"


def pct(v: float, lo: float | None = None, hi: float | None = None) -> str:
    if lo is None:
        return f"{100 * v:.1f}"
    return f"{100 * v:.1f} [{100 * lo:.1f}, {100 * hi:.1f}]"


# --------------------------------------------------------------------------
# loading
# --------------------------------------------------------------------------


def load_crops(config: DictConfig) -> pd.DataFrame:
    d = ct_mod.run_dir(config, "build")
    n = int(config.ct.shards_cpu)
    meta = pd.concat(
        [pd.read_parquet(d / f"crops_{j}.parquet") for j in range(n)], ignore_index=True
    )
    assert meta["crop_id"].is_unique
    return meta


def load_logits(config: DictConfig, models: pd.DataFrame) -> pd.DataFrame:
    """Logits of every role > 0 nucleus of every crop, one column per model seed."""
    d = ct_mod.run_dir(config, "predictions")
    n = int(config.ct.shards_cpu)
    keys = ["crop_id", "gid", "src", "role"]
    commits = list(dict.fromkeys([str(config.ct.commit), *models["commit"]]))
    out = None
    for commit in commits:
        part = pd.concat(
            [pd.read_parquet(d / f"logits_{commit}_{j}.parquet") for j in range(n)],
            ignore_index=True,
        )
        assert not part.duplicated(keys).any()
        out = (
            part
            if out is None
            else out.merge(part, on=keys, how="left", validate="1:1")
        )
    assert set(models["name"]) <= set(out.columns)
    return out


def seed_means(logits: pd.DataFrame) -> pd.DataFrame:
    for m in MODELS:
        cols = [f"{m}_{s}" for s in SEEDS]
        z = logits[cols].to_numpy(np.float64)
        # a model is either predicted with all seeds on a crop or not at all
        assert (np.isnan(z).all(1) | ~np.isnan(z).any(1)).all(), m
        logits[f"z_{m}"] = z.mean(1)
    return logits


# --------------------------------------------------------------------------
# checks
# --------------------------------------------------------------------------


def paired(logits: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    """Target nuclei (role 1) with crop metadata and their logits in the unmodified crop."""
    t = logits[logits["role"] == 1].merge(
        meta[["crop_id", "unit", "target", "row", "condition", "R_um"]],
        on="crop_id",
        validate="m:1",
    )
    base = t[t["condition"] == "none"]
    cols = [c for c in t.columns if c.startswith(("main_", "knn_", "self_", "z_"))]
    base = base[["unit", "target", "gid", *cols]].rename(
        columns={c: f"{c}_unmod" for c in cols}
    )
    out = t.merge(base, on=["unit", "target", "gid"], validate="m:1")
    assert len(out) == len(t)
    return out


def self_check(config: DictConfig, pt: pd.DataFrame) -> dict:
    """Self-only logits of the target nuclei: unchanged by every transplant."""
    tol = float(config.ct.self_check_tolerance)
    mod = pt[pt["condition"] != "none"]
    out = {}
    for s in SEEDS:
        d = (mod[f"self_{s}"] - mod[f"self_{s}_unmod"]).abs()
        out[f"self_{s}_max_abs_dlogit"] = float(d.max())
        out[f"self_{s}_nuclei_above_tol"] = int((d > tol).sum())
    d = (mod["z_self"] - mod["z_self_unmod"]).abs()
    out["seed_mean_max_abs_dlogit"] = float(d.max())
    out["tolerance"] = tol
    out["passed"] = bool(all(out[f"self_{s}_nuclei_above_tol"] == 0 for s in SEEDS))
    out["target_nuclei_compared"] = len(mod)
    return out


def rf_reproduction(
    config: DictConfig,
    data: dict,
    units: pd.DataFrame,
    pt: pd.DataFrame,
    ts: list[float],
) -> tuple[dict, pd.DataFrame]:
    """Unmodified focus crops against the receptive-field run (N = 4,096, same nuclei)."""
    d = Path(config.rf.predictions_dir)
    n = int(config.rf.shards)
    rf_crops = pd.concat(
        [pd.read_parquet(d / f"crops_{s}.parquet") for s in range(n)], ignore_index=True
    )
    rf_crops = rf_crops[rf_crops["size"] == int(config.ct.crop_size)]
    whole = pd.concat(
        [pd.read_parquet(d / f"whole_{s}.parquet") for s in range(n)], ignore_index=True
    )
    key = ct_mod.load_array(config, "key", mmap=False)
    slide = ct_mod.load_array(config, "slide", mmap=False)
    f0 = pt[(pt["target"] == "F") & (pt["condition"] == "none")].copy()
    f0 = f0.merge(units[["unit", "region"]], on="unit", validate="m:1")
    f0["key"] = key[f0["gid"].to_numpy()]
    f0["slide"] = slide[f0["gid"].to_numpy()]
    m = f0.merge(
        rf_crops.rename(columns={f"logit_{s}": f"rf_{s}" for s in SEEDS}),
        on=["region", "key"],
        how="left",
        validate="1:1",
    )
    assert m["rf_0"].notna().all(), (
        "focus nuclei missing from the receptive-field crops"
    )
    w = whole.rename(columns={"row": "slide"}).set_index(["slide", "key"])
    idx = w.index.get_indexer(pd.MultiIndex.from_arrays([m["slide"], m["key"]]))
    assert (idx >= 0).all()
    out = {"nuclei": len(m), "foci": int(m["unit"].nunique())}
    for s in SEEDS:
        out[f"seed{s}_max_abs_dlogit_vs_rf_crop"] = float(
            (m[f"main_{s}"] - m[f"rf_{s}"]).abs().max()
        )
        m[f"ws_{s}"] = w[f"logit_{s}"].to_numpy()[idx]
    # the row of tab:app-receptive-crops on these foci, computed as the receptive-field run did
    # (per seed: median over foci of per-focus medians; recall pooled; then the mean over seeds)
    row = {}
    for what, col in (("crop", "main"), ("rf_crop", "rf"), ("ws", "ws")):
        meds, recs = [], []
        for s in SEEDS:
            g = m.groupby("unit")[f"{col}_{s}"]
            meds.append(float(g.median().median()))
            recs.append(float((m[f"{col}_{s}"] >= ts[s]).mean()))
        row[f"median_logit_{what}"] = float(np.mean(meds))
        row[f"recall_{what}"] = float(np.mean(recs))
    diffs = []
    for s in SEEDS:
        m[f"d_{s}"] = m[f"main_{s}"] - m[f"ws_{s}"]
        diffs.append(float(m.groupby("unit")[f"d_{s}"].median().median()))
    row["median_dlogit_crop_minus_whole"] = float(np.mean(diffs))
    row["recall_diff_crop_minus_whole"] = row["recall_crop"] - row["recall_ws"]
    printed = pd.read_csv(config.ct.rf_results)
    p = printed[
        (printed["group"] == "small_focus") & (printed["N"] == int(config.ct.crop_size))
    ]
    p = p.iloc[0]
    ref = {
        "median_logit_crop": float(p["region_median_crop"]),
        "median_dlogit_crop_minus_whole": float(p["region_median_diff"]),
        "recall_crop": float(p["recall_crop"]),
        "recall_diff_crop_minus_whole": float(p["recall_diff"]),
    }
    tab = pd.DataFrame(
        [
            {
                "statistic": k,
                "this_run_units": row[k],
                "receptive_field_run_all_4621": v,
            }
            for k, v in ref.items()
        ]
    )
    out["row"] = row
    out["receptive_field_row"] = ref
    return out, tab


# --------------------------------------------------------------------------
# transplant tables
# --------------------------------------------------------------------------


def target_stats(pt: pd.DataFrame, model: str, threshold: float) -> pd.DataFrame:
    """Per crop (target x condition x R): median logit, median paired Δ, hits, n, slide row."""
    z, z0 = pt[f"z_{model}"], pt[f"z_{model}_unmod"]
    ok = z.notna()
    d = pt[ok].assign(
        z=z[ok],
        dz=(z - z0)[ok],
        hit=(z[ok] >= threshold).astype(float),
        hit0=(z0[ok] >= threshold).astype(float),
    )
    g = d.groupby(["unit", "target", "condition", "R_um"])
    out = pd.concat(
        [
            g["z"].median().rename("med"),
            g["dz"].median().rename("med_d"),
            g["hit"].sum().rename("hits"),
            g["hit0"].sum().rename("hits0"),
            g.size().rename("n"),
            g["row"].first().rename("row"),
        ],
        axis=1,
    ).reset_index()
    return out


class Summ:
    """Point estimate and resample replicates of the summaries of one set of crops."""

    def __init__(self, st: pd.DataFrame, W: NDArray) -> None:
        w = W[:, st["row"].to_numpy()]
        self.n_targets = len(st)
        self.n_slides = int(st["row"].nunique())
        self.n_nuclei = int(st["n"].sum())
        self.med = float(np.median(st["med"]))
        self.med_b = weighted_median(st["med"].to_numpy(), w)
        self.dmed = float(np.median(st["med_d"]))
        self.dmed_b = weighted_median(st["med_d"].to_numpy(), w)
        h, h0, n = (st[c].to_numpy(float) for c in ("hits", "hits0", "n"))
        self.rec = float(h.sum() / n.sum())
        self.rec_b = (w @ h) / (w @ n)
        self.drec = float((h.sum() - h0.sum()) / n.sum())
        self.drec_b = (w @ (h - h0)) / (w @ n)


def transplant_tables(
    config: DictConfig, pt: pd.DataFrame, W: NDArray, th: dict
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    level = float(config.rf.ci_level)
    radii = [float(r) for r in config.ct.radii_um]
    rows, effects, closure = [], [], []
    summaries = {}
    for model in MODELS:
        st = target_stats(pt, model, th["mean"][model])
        r_model = (
            radii if model != "knn" else [float(r) for r in config.ct.knn_radii_um]
        )
        base = {}
        for tgt in ("F", "P"):
            s = st[(st["target"] == tgt) & (st["condition"] == "none")]
            base[tgt] = Summ(s, W)
            summaries[(model, tgt, "none", 0.0)] = base[tgt]
            rows.append(row_of(model, tgt, "none", 0.0, base[tgt], level))
        gap = base["P"].med - base["F"].med
        gap_b = base["P"].med_b - base["F"].med_b
        for R in r_model:
            sm = {}
            for tgt, conds in ct_mod.CONDITIONS.items():
                for cond in conds:
                    s = st[
                        (st["target"] == tgt)
                        & (st["condition"] == cond)
                        & (st["R_um"] == R)
                    ]
                    sm[cond] = Summ(s, W)
                    summaries[(model, tgt, cond, R)] = sm[cond]
                    rows.append(row_of(model, tgt, cond, R, sm[cond], level))
            for a, b in (("T1", "S1"), ("T2", "S2")):
                e = {"model": model, "contrast": f"{a} - {b}", "R_um": R}
                v = sm[a].dmed - sm[b].dmed
                e["dmedian_logit"] = v
                e["dmedian_logit_lo"], e["dmedian_logit_hi"] = ci(
                    sm[a].dmed_b - sm[b].dmed_b, level
                )
                v = sm[a].drec - sm[b].drec
                e["drecall"] = v
                e["drecall_lo"], e["drecall_hi"] = ci(
                    sm[a].drec_b - sm[b].drec_b, level
                )
                e["median_logit_diff"] = sm[a].med - sm[b].med
                lo, hi = ci(sm[a].med_b - sm[b].med_b, level)
                e["median_logit_diff_lo"], e["median_logit_diff_hi"] = lo, hi
                effects.append(e)
            c = {"model": model, "R_um": R, "gap": gap}
            c["gap_lo"], c["gap_hi"] = ci(gap_b, level)
            for name, num, num_b in (
                (
                    "T1_closed",
                    sm["T1"].med - base["F"].med,
                    sm["T1"].med_b - base["F"].med_b,
                ),
                (
                    "T1_minus_S1_closed",
                    sm["T1"].med - sm["S1"].med,
                    sm["T1"].med_b - sm["S1"].med_b,
                ),
                (
                    "T2_opened",
                    base["P"].med - sm["T2"].med,
                    base["P"].med_b - sm["T2"].med_b,
                ),
                (
                    "S2_minus_T2_opened",
                    sm["S2"].med - sm["T2"].med,
                    sm["S2"].med_b - sm["T2"].med_b,
                ),
                (
                    "residual_P_T2_minus_F_T1",
                    sm["T2"].med - sm["T1"].med,
                    sm["T2"].med_b - sm["T1"].med_b,
                ),
            ):
                if name.startswith("residual"):
                    c[name] = num
                    c[f"{name}_lo"], c[f"{name}_hi"] = ci(num_b, level)
                    continue
                c[name] = num / gap
                c[f"{name}_lo"], c[f"{name}_hi"] = ci(num_b / gap_b, level)
            closure.append(c)
    return pd.DataFrame(rows), pd.DataFrame(effects), pd.DataFrame(closure), summaries


def row_of(model: str, tgt: str, cond: str, R: float, s: Summ, level: float) -> dict:
    r = {
        "model": model,
        "target": "small focus" if tgt == "F" else "tumour piece",
        "condition": cond,
        "R_um": R,
        "targets": s.n_targets,
        "slides": s.n_slides,
        "nuclei": s.n_nuclei,
        "median_logit": s.med,
        "recall": s.rec,
        "dmedian_logit": s.dmed if cond != "none" else np.nan,
        "drecall": s.drec if cond != "none" else np.nan,
    }
    r["median_logit_lo"], r["median_logit_hi"] = ci(s.med_b, level)
    r["recall_lo"], r["recall_hi"] = ci(s.rec_b, level)
    if cond != "none":
        r["dmedian_logit_lo"], r["dmedian_logit_hi"] = ci(s.dmed_b, level)
        r["drecall_lo"], r["drecall_hi"] = ci(s.drec_b, level)
    return r


def dose_table(
    config: DictConfig, meta: pd.DataFrame, donors: pd.DataFrame
) -> pd.DataFrame:
    share = float(config.ct.donor_share)
    rows = []
    m = meta[meta["condition"] != "none"]
    for (cond, R), g in m.groupby(["condition", "R_um"]):
        d = donors[donors["condition"] == cond]
        ins, rem, area = g["n_inserted"], g["n_removed"], g["zone_area_mm2"]
        rows.append(
            {
                "condition": cond,
                "R_um": R,
                "targets": len(g),
                "inserted_carcinoma_share_pooled": float(
                    g["n_inserted_carcinoma"].sum() / ins.sum()
                ),
                "inserted_carcinoma_share_median": float(
                    (g["n_inserted_carcinoma"] / ins.where(ins > 0)).median()
                ),
                "removed_carcinoma_share_pooled": float(
                    g["n_removed_carcinoma"].sum() / rem.sum()
                ),
                "removed_median": float(rem.median()),
                "inserted_median": float(ins.median()),
                "inserted_over_removed_pooled": float(ins.sum() / rem.sum()),
                "removed_density_per_mm2_median": float((rem / area).median()),
                "inserted_density_per_mm2_median": float((ins / area).median()),
                "zone_area_mm2_median": float(area.median()),
                "inserted_not_in_crop_share": float(
                    1 - g["n_inserted_in_crop"].sum() / max(ins.sum(), 1)
                ),
                "targets_with_inserted_outside_crop": int(
                    (g["n_inserted_in_crop"] < ins).sum()
                ),
                "targets_without_insertion": int((ins == 0).sum()),
                "donors_below_rule_share": float((d[f"share_R{R:g}"] < share).mean()),
                "donor_share_median": float(d[f"share_R{R:g}"].median()),
                "d_min_um_median": float(g["d_min_um"].median()),
            }
        )
    return pd.DataFrame(rows)


def spill_table(
    config: DictConfig, logits: pd.DataFrame, meta: pd.DataFrame, W: NDArray, th: dict
) -> pd.DataFrame:
    """Specificity of benign nuclei within spill_um of the target: inserted (T2 vs S1) and host."""
    level = float(config.rf.ci_level)
    y = ct_mod.load_array(config, "y", mmap=False)
    d = logits[logits["role"].isin([2, 3])].merge(
        meta[["crop_id", "target", "condition", "R_um", "row"]], on="crop_id"
    )
    d = d[y[d["gid"].to_numpy()] == 0]
    rows = []

    def spec(part: pd.DataFrame, model: str) -> tuple[float, NDArray, int, int]:
        z = part[f"z_{model}"].to_numpy()
        ok = ~np.isnan(z)
        neg = (z[ok] < th["mean"][model]).astype(float)
        slides = part["row"].to_numpy()[ok]
        n_s = W.shape[1]
        num = np.bincount(slides, weights=neg, minlength=n_s)
        den = np.bincount(slides, minlength=n_s).astype(float)
        return (
            float(neg.mean()) if len(neg) else np.nan,
            (W @ num) / (W @ den),
            int(ok.sum()),
            int(np.unique(slides).size),
        )

    for model in ("main", "knn"):
        r_model = [
            float(r)
            for r in (config.ct.radii_um if model == "main" else config.ct.knn_radii_um)
        ]
        for R in r_model:
            t2 = d[(d["condition"] == "T2") & (d["R_um"] == R) & (d["role"] == 2)]
            s1 = d[(d["condition"] == "S1") & (d["R_um"] == R) & (d["role"] == 2)]
            a, a_b, na, sa = spec(t2, model)
            b, b_b, nb, sb = spec(s1, model)
            r = {
                "model": model,
                "R_um": R,
                "T2_inserted_benign_specificity": a,
                "T2_nuclei": na,
                "T2_slides": sa,
                "S1_inserted_benign_specificity": b,
                "S1_nuclei": nb,
                "S1_slides": sb,
                "T2_minus_S1": a - b,
            }
            r["T2_lo"], r["T2_hi"] = ci(a_b, level)
            r["S1_lo"], r["S1_hi"] = ci(b_b, level)
            r["T2_minus_S1_lo"], r["T2_minus_S1_hi"] = ci(a_b - b_b, level)
            rows.append(r)
        for tgt in (
            "F",
            "P",
        ):  # reference: host benign nuclei near the unmodified target
            h = d[(d["condition"] == "none") & (d["target"] == tgt) & (d["role"] == 3)]
            a, a_b, na, sa = spec(h, model)
            r = {
                "model": model,
                "R_um": 0.0,
                f"host_benign_near_{tgt}_unmodified": a,
                f"host_{tgt}_nuclei": na,
                f"host_{tgt}_slides": sa,
            }
            r[f"host_{tgt}_lo"], r[f"host_{tgt}_hi"] = ci(a_b, level)
            rows.append(r)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# observational checks
# --------------------------------------------------------------------------


def stored_logits(config: DictConfig, data: dict) -> dict[str, NDArray]:
    out = {}
    for name in MODELS:
        z = stored_scores(config, data, list(config.ct.models[name].eval_runs))
        out[name] = np.mean(np.stack(z).astype(np.float64), 0)
    return out


def hist_median_reps(
    z: NDArray, slide: NDArray, W: NDArray, clip: float, bins: int
) -> NDArray:
    """Bootstrap medians from per-slide histograms (bin centres; resolution 2 clip / bins)."""
    n_s = W.shape[1]
    b = np.clip(((z + clip) / (2 * clip) * bins).astype(np.int64), 0, bins - 1)
    H = np.bincount(slide * bins + b, minlength=n_s * bins).reshape(n_s, bins)
    C = np.cumsum(W.astype(np.float32) @ H.astype(np.float32), axis=1)
    idx = (C[:, -1:] / 2 <= C).argmax(1)
    return -clip + (idx + 0.5) * (2 * clip / bins)


def bin_of(share: NDArray, edges: list[float]) -> NDArray:
    e = np.asarray(edges, float)
    b = np.searchsorted(e, share, side="right") - 1
    b[share >= e[-1]] = len(e) - 2  # last bin closed
    b[np.isnan(share)] = -1
    return b


def bin_labels(edges: list[float]) -> list[str]:
    return [
        f"[{lo:.1f}, {hi:.1f}{']' if i == len(edges) - 2 else ')'}"
        for i, (lo, hi) in enumerate(pairwise(edges))
    ]


def focus_groups(data: dict, ix: dict, which: str) -> list[NDArray]:
    sel = (
        np.isin(ix["bin"], ix["small_bins"])
        if which == "small"
        else ix["bin"] == ix["large_bin"]
    )
    idx = np.flatnonzero(sel)
    gid = data["slide"][idx].astype(np.int64) * 10_000_000 + data["focus"][idx]
    order = np.argsort(gid, kind="stable")
    idx, gid = idx[order], gid[order]
    return np.split(idx, np.flatnonzero(np.diff(gid)) + 1)


def observe(config: DictConfig) -> None:
    import postprocessing.disagreement_groups as dg

    ct = config.ct
    level = float(config.rf.ci_level)
    out = ct_mod.base_dir(config, "observe")
    data, ix = rf.test_data(config)
    W = rf.resample_weights(config, data, ix)
    th = ct_mod.thresholds(config)
    z = stored_logits(config, data)
    y, slide = data["y"], data["slide"].astype(np.int64)
    share = ct_mod.load_array(config, "share_200", mmap=False).astype(np.float64)
    edges = [float(v) for v in ct.o_bins]
    labels = bin_labels(edges)
    lb = bin_of(share, edges)
    n_s = len(data["slides"])
    slide_share = np.bincount(slide, weights=(y == 1), minlength=n_s) / np.bincount(
        slide, minlength=n_s
    )
    small = np.isin(ix["bin"], ix["small_bins"])
    focus_id = slide * 10_000_000 + data["focus"]
    checks = {
        "small_focus_nuclei": int(small.sum()),
        "small_focus_nuclei_without_neighbours_200um": int((small & (lb < 0)).sum()),
    }

    # O1: local vs slide-wide
    low, high = float(ct.o1_slide_share.low), float(ct.o1_slide_share.high)
    group = np.where(
        slide_share[slide] < low, 0, np.where(slide_share[slide] > high, 1, -1)
    )
    rows = []
    for b, lab in enumerate(labels):
        for model in ("main", "self"):
            t = th["mean"][model]
            cell = {}
            for gname, gv in (("slide < 5 %", 0), ("slide > 50 %", 1)):
                m = small & (lb == b) & (group == gv)
                zz = z[model][m]
                r = {
                    "local_share_200um": lab,
                    "model": model,
                    "slide_share": gname,
                    "nuclei": int(m.sum()),
                    "foci": int(np.unique(focus_id[m]).size),
                    "slides": int(np.unique(slide[m]).size),
                    "median_logit": float(np.median(zz)) if m.any() else np.nan,
                    "recall": float((zz >= t).mean()) if m.any() else np.nan,
                }
                if m.sum() >= 1:
                    w = W[:, slide[m]]
                    r["median_b"] = safe_weighted_median(zz, w)
                    with np.errstate(invalid="ignore", divide="ignore"):
                        r["recall_b"] = (w @ (zz >= t).astype(float)) / w.sum(1)
                    r["resamples_undefined"] = int((w.sum(1) == 0).sum())
                    r["median_logit_lo"], r["median_logit_hi"] = ci(
                        r["median_b"], level
                    )
                    r["recall_lo"], r["recall_hi"] = ci(r["recall_b"], level)
                cell[gv] = r
                rows.append(r)
            if cell[0]["nuclei"] and cell[1]["nuclei"]:
                d = {
                    "local_share_200um": lab,
                    "model": model,
                    "slide_share": "> 50 % minus < 5 %",
                    "nuclei": cell[0]["nuclei"] + cell[1]["nuclei"],
                    "median_logit": cell[1]["median_logit"] - cell[0]["median_logit"],
                    "recall": cell[1]["recall"] - cell[0]["recall"],
                }
                d["median_logit_lo"], d["median_logit_hi"] = ci(
                    cell[1]["median_b"] - cell[0]["median_b"], level
                )
                d["recall_lo"], d["recall_hi"] = ci(
                    cell[1]["recall_b"] - cell[0]["recall_b"], level
                )
                rows.append(d)
    o1 = pd.DataFrame(rows).drop(columns=["median_b", "recall_b"], errors="ignore")
    o1.to_csv(out / "o1_local_vs_slide.csv", index=False)

    # O2: grade-stratified small-vs-large gap (per-focus medians, then across foci)
    pattern, pcheck = dg.gleason_patterns(
        config, data["slides"], data["slide"], data["key"], y
    )
    checks["gleason"] = pcheck
    groups = {
        "small": focus_groups(data, ix, "small"),
        "large": focus_groups(data, ix, "large"),
    }
    checks["foci"] = {k: len(v) for k, v in groups.items()}
    assert checks["foci"] == {"small": 4621, "large": 310}, checks["foci"]
    rows = []
    for stratum in ("all", 3, 4):
        for model in MODELS:
            side = {}
            for name, foci in groups.items():
                meds, rows_s, nuc = [], [], 0
                for f in foci:
                    sel = f if stratum == "all" else f[pattern[f] == stratum]
                    if len(sel):
                        meds.append(np.median(z[model][sel]))
                        rows_s.append(slide[f[0]])
                        nuc += len(sel)
                meds, rows_s = np.asarray(meds), np.asarray(rows_s)
                side[name] = (meds, rows_s, nuc)
            r = {
                "stratum": f"G{stratum}" if stratum != "all" else "all carcinoma",
                "model": model,
                "small_foci": len(side["small"][0]),
                "large_foci": len(side["large"][0]),
                "small_nuclei": side["small"][2],
                "large_nuclei": side["large"][2],
                "small_slides": int(np.unique(side["small"][1]).size),
                "large_slides": int(np.unique(side["large"][1]).size),
            }
            if min(r["small_foci"], r["large_foci"]) < int(ct.o2_min_foci):
                r["skipped"] = True
                rows.append(r)
                continue
            r["skipped"] = False
            ms = np.median(side["small"][0])
            ml = np.median(side["large"][0])
            bs = safe_weighted_median(side["small"][0], W[:, side["small"][1]])
            bl = safe_weighted_median(side["large"][0], W[:, side["large"][1]])
            r["median_small"], r["median_large"] = float(ms), float(ml)
            r["gap_large_minus_small"] = float(ml - ms)
            r["gap_lo"], r["gap_hi"] = ci(bl - bs, level)
            r["median_small_lo"], r["median_small_hi"] = ci(bs, level)
            r["median_large_lo"], r["median_large_hi"] = ci(bl, level)
            rows.append(r)
    o2 = pd.DataFrame(rows)
    o2.to_csv(out / "o2_grade_gap.csv", index=False)

    # O3: dose-response by model (median logit per bin of the local carcinoma share)
    clip, nb = float(ct.logit_clip), int(ct.hist_bins)
    rows = []
    for cname, cv in (("carcinoma", 1), ("benign", 0)):
        for b, lab in enumerate(labels):
            m = (y == cv) & (lb == b)
            r0 = {
                "class": cname,
                "local_share_200um": lab,
                "nuclei": int(m.sum()),
                "slides": int(np.unique(slide[m]).size),
            }
            if not m.any():
                rows.append(r0)
                continue
            reps = {}
            for model in MODELS:
                r0[f"median_{model}"] = float(np.median(z[model][m]))
                reps[model] = hist_median_reps(z[model][m], slide[m], W, clip, nb)
                r0[f"median_{model}_lo"], r0[f"median_{model}_hi"] = ci(
                    reps[model], level
                )
            r0["knn_minus_self"] = r0["median_knn"] - r0["median_self"]
            r0["knn_minus_self_lo"], r0["knn_minus_self_hi"] = ci(
                reps["knn"] - reps["self"], level
            )
            r0["main_minus_self"] = r0["median_main"] - r0["median_self"]
            r0["main_minus_self_lo"], r0["main_minus_self_hi"] = ci(
                reps["main"] - reps["self"], level
            )
            rows.append(r0)
    o3 = pd.DataFrame(rows)
    o3.to_csv(out / "o3_dose_response.csv", index=False)
    checks["nuclei_without_neighbours_200um"] = int((lb < 0).sum())
    checks["thresholds_mean_logit"] = th["mean"]

    # O4: the homophily run's thesis-model columns, and the definition of A4
    hres = Path(ct.homophily_results)
    deltas = pd.read_csv(hres / "deltas.csv")
    secs = {
        "h: carcinoma": "A1",
        "h: benign": "A2",
        "h: benign, benign epithelium": "A2",
        "h: benign, stroma": "A2",
        "h: carcinoma, small focus": "A5",
        "h: carcinoma, other focus": "A5",
    }
    o4 = deltas[
        (deltas["pair"] == "rove_vs_self") & deltas["section"].isin(secs)
    ].copy()
    o4.insert(0, "item", o4["section"].map(secs))
    o4 = o4[
        [
            "item",
            "section",
            "group",
            "metric",
            "x",
            "y",
            "n",
            "n_slides",
            "value_x_pct",
            "value_y_pct",
            "delta_pp",
            "ci_lo",
            "ci_hi",
        ]
    ]
    o4.to_csv(out / "o4_homophily_thesis_minus_self.csv", index=False)
    a4 = pd.read_csv(hres / "within_slide_spearman.csv")
    a4.to_csv(out / "o4_a4_within_slide_spearman.csv", index=False)
    (out / "observe_checks.json").write_text(json.dumps(checks, indent=1, default=int))
    print(json.dumps(checks, indent=1, default=int))


# --------------------------------------------------------------------------
# analyze
# --------------------------------------------------------------------------


def choose_examples(config: DictConfig, st_main: pd.DataFrame) -> dict:
    """The typical T1 and T2 crops at the example radius among the example candidates.

    Typical: the per-target Δ median logit closest to the median over all targets.
    """
    R = float(config.ct.example_radius_um)
    d = ct_mod.run_dir(config, "predictions")
    ex = pd.concat([pd.read_parquet(f) for f in sorted(d.glob("examples_*.parquet"))])
    have = set(ex["crop_id"])
    out = {}
    for cond, tgt, base in (("T1", "F", 0), ("T2", "P", 50)):
        s = st_main[(st_main["condition"] == cond) & (st_main["R_um"] == R)]
        med = float(np.median(s["med_d"]))
        radii = [float(r) for r in config.ct.radii_um]
        s = s.assign(crop_id=s["unit"] * 100 + base + 1 + radii.index(R))
        s = s[s["crop_id"].isin(have)]
        best = s.iloc[np.argmin(np.abs(s["med_d"] - med))]
        out[cond] = {
            "crop_id": int(best["crop_id"]),
            "unit": int(best["unit"]),
            "target": tgt,
            "median_dlogit_this_crop": float(best["med_d"]),
            "median_dlogit_all_targets": med,
            "nuclei": ex[ex["crop_id"] == best["crop_id"]],
        }
    return out


def analyze(config: DictConfig) -> None:
    ct = config.ct
    res = ct_mod.run_dir(config, "results")
    data, ix = rf.test_data(config)
    W = rf.resample_weights(config, data, ix)
    th = ct_mod.thresholds(config)
    models = ct_mod.model_table(config)
    units = pd.read_parquet(ct_mod.run_dir(config, "units") / "units.parquet")
    donors = pd.read_parquet(ct_mod.run_dir(config, "units") / "donors.parquet")
    uinfo = json.loads((ct_mod.run_dir(config, "units") / "units.json").read_text())
    meta = load_crops(config)
    logits = seed_means(load_logits(config, models))
    pt = paired(logits, meta)

    checks = {"units": uinfo}
    checks["self_pipeline"] = self_check(config, pt)
    (res / "checks.json").write_text(json.dumps(checks, indent=1, default=int))
    if not checks["self_pipeline"]["passed"]:
        raise PipelineCheckError(json.dumps(checks["self_pipeline"], indent=1))
    rep, rep_tab = rf_reproduction(config, data, units, pt, th["main"])
    checks["receptive_field_reproduction"] = rep
    rep_tab.to_csv(res / "reproduction_rf_4096.csv", index=False)
    max_rep = max(rep[f"seed{s}_max_abs_dlogit_vs_rf_crop"] for s in SEEDS)
    checks["targets_all_in_crop"] = bool(
        (meta["targets_in_crop"] == meta["n_target"]).all()
    )
    checks["arrays"] = json.loads((ct_mod.arrays_dir(config) / "done.json").read_text())
    r450 = meta[
        (meta["R_um"] == max(float(r) for r in ct.radii_um))
        & (meta["condition"] != "none")
    ]
    checks["inserted_within_450_not_in_crop"] = {
        cond: float(1 - g["n_inserted_in_crop"].sum() / max(g["n_inserted"].sum(), 1))
        for cond, g in r450.groupby("condition")
    }
    checks["thresholds"] = th
    timing = ct_mod.run_dir(config) / "timing.json"
    checks["timing_s"] = json.loads(timing.read_text()) if timing.exists() else None
    pilot = ct_mod.base_dir(config) / "pilot.json"
    checks["pilot_estimate"] = json.loads(pilot.read_text()) if pilot.exists() else None
    (res / "checks.json").write_text(json.dumps(checks, indent=1, default=int))
    assert checks["targets_all_in_crop"], "target nuclei missing from crops"
    if max_rep > 1e-2:
        raise PipelineCheckError(
            f"unmodified crops differ from the receptive-field run: {rep}"
        )

    scores, effects, closure, _ = transplant_tables(config, pt, W, th)
    dose = dose_table(config, meta, donors)
    spill = spill_table(config, logits, meta, W, th)
    scores.to_csv(res / "scores.csv", index=False)
    effects.to_csv(res / "content_effects.csv", index=False)
    closure.to_csv(res / "gap_closure.csv", index=False)
    dose.to_csv(res / "dose.csv", index=False)
    spill.to_csv(res / "spill.csv", index=False)
    per_seed = per_seed_table(config, pt, th)
    per_seed.to_csv(res / "scores_per_seed.csv", index=False)

    st_main = target_stats(pt, "main", th["mean"]["main"])
    ex = choose_examples(config, st_main)
    checks["examples"] = {
        k: {kk: vv for kk, vv in v.items() if kk != "nuclei"} for k, v in ex.items()
    }
    (res / "checks.json").write_text(json.dumps(checks, indent=1, default=int))

    obs = ct_mod.base_dir(config, "observe")
    report = write_report(
        config, checks, scores, effects, closure, dose, spill, rep_tab, obs
    )
    (res / "report.md").write_text(report)
    print(report)
    for f in obs.glob("*"):
        if f.is_file():
            (res / f.name).write_bytes(f.read_bytes())
    allowed = allowed_ids(config, models)
    preflight(res, allowed)
    if bool(ct.log_mlflow) and int(ct.pilot_units) == 0:
        log_run(config, res, models)


def per_seed_table(config: DictConfig, pt: pd.DataFrame, th: dict) -> pd.DataFrame:
    """Median logit and recall per model seed (each seed at its own threshold), no intervals."""
    rows = []
    for model in MODELS:
        for s in SEEDS:
            z = pt[f"{model}_{s}"]
            ok = z.notna()
            d = pt[ok].assign(z=z[ok])
            g = d.groupby(["unit", "target", "condition", "R_um"])["z"]
            med = g.median().groupby(["target", "condition", "R_um"]).median()
            rec = (
                d.assign(h=d["z"] >= th[model][s])
                .groupby(["target", "condition", "R_um"])["h"]
                .mean()
            )
            for (tgt, cond, R), v in med.items():
                rows.append(
                    {
                        "model": model,
                        "seed": s,
                        "target": tgt,
                        "condition": cond,
                        "R_um": R,
                        "median_logit": float(v),
                        "recall": float(rec[(tgt, cond, R)]),
                    }
                )
    return pd.DataFrame(rows)


def allowed_ids(config: DictConfig, models: pd.DataFrame) -> set[str]:
    ids = set(models["eval_run"])
    ids |= set(config.proposed_model.training_runs)
    ids |= {
        str(config.ct.rf_run),
        str(config.ct.homophily_run),
        str(config.ct.groups_run),
        str(config.gleason.run),
    }
    return ids


def log_run(config: DictConfig, res: Path, models: pd.DataFrame) -> None:
    ct = config.ct
    hashes = ct_mod.code_hashes()
    with mlflow.start_run(
        experiment_id=str(config.metadata.experiment_id),
        run_name=str(ct.run_name),
        tags={
            "study": "context_transplant",
            "role": "post_hoc",
            "post_hoc": "true",
            "mlflow.note.content": str(ct.run_description),
            **git_info(*ct_mod.CODE),
        },
    ) as run:
        mlflow.log_params(
            {
                "post_hoc": True,
                "split": "test",
                "evaluation_commit": str(ct.commit),
                "radii_um": ",".join(f"{r:g}" for r in ct.radii_um),
                "crop_size": int(ct.crop_size),
                "bootstrap_seed": int(config.bootstrap.resamples_seed),
                "seeds": json.dumps(dict(ct.seeds)),
                "receptive_field_run": str(ct.rf_run),
                "homophily_run": str(ct.homophily_run),
                "groups_run": str(ct.groups_run),
                **{f"eval_run_{r.name}": r.eval_run for r in models.itertuples()},
                **{f"code_sha256_{Path(f).name}": h[:16] for f, h in hashes.items()},
            }
        )
        for f in ct_mod.CODE:
            if (ct_mod.REPO / f).exists():
                mlflow.log_artifact(str(ct_mod.REPO / f), "code")
        (res / "code_sha256.json").write_text(json.dumps(hashes, indent=1))
        mlflow.log_artifacts(str(res), "results")
        print(f"MLflow run {run.info.run_id}")
        (res / "mlflow_run.txt").write_text(run.info.run_id)


# --------------------------------------------------------------------------
# report
# --------------------------------------------------------------------------


COND_TEXT = {
    "none": "unmodified",
    "T1": "T1 focus + carcinoma donor",
    "S1": "S1 focus + benign donor (sham)",
    "T2": "T2 piece + benign donor",
    "S2": "S2 piece + carcinoma donor (sham)",
}


def score_md(scores: pd.DataFrame, model: str) -> str:
    s = scores[scores["model"] == model]
    t = pd.DataFrame(
        {
            "condition": s["condition"].map(COND_TEXT),
            "R (µm)": s["R_um"].map(lambda v: "–" if v == 0 else f"{v:g}"),
            "targets / slides / nuclei": [
                f"{a} / {b} / {c}"
                for a, b, c in zip(s["targets"], s["slides"], s["nuclei"], strict=True)
            ],
            "median logit": [
                fmt(*r)
                for r in s[
                    ["median_logit", "median_logit_lo", "median_logit_hi"]
                ].to_numpy()
            ],
            "recall %": [
                pct(*r) for r in s[["recall", "recall_lo", "recall_hi"]].to_numpy()
            ],
            "Δ median logit": [
                fmt(*r) if not np.isnan(r[0]) else "–"
                for r in s[
                    ["dmedian_logit", "dmedian_logit_lo", "dmedian_logit_hi"]
                ].to_numpy()
            ],
            "Δ recall (pp)": [
                fmt(100 * r[0], 100 * r[1], 100 * r[2], 1)
                if not np.isnan(r[0])
                else "–"
                for r in s[["drecall", "drecall_lo", "drecall_hi"]].to_numpy()
            ],
        }
    )
    return markdown_table(t)


def effect_md(effects: pd.DataFrame, model: str) -> str:
    e = effects[effects["model"] == model]
    t = pd.DataFrame(
        {
            "contrast": e["contrast"],
            "R (µm)": e["R_um"].map(lambda v: f"{v:g}"),
            "Δ median logit (paired Δs)": [
                fmt(*r)
                for r in e[
                    ["dmedian_logit", "dmedian_logit_lo", "dmedian_logit_hi"]
                ].to_numpy()
            ],
            "difference of median logits": [
                fmt(*r)
                for r in e[
                    [
                        "median_logit_diff",
                        "median_logit_diff_lo",
                        "median_logit_diff_hi",
                    ]
                ].to_numpy()
            ],
            "Δ recall (pp)": [
                fmt(100 * a, 100 * b, 100 * c, 1)
                for a, b, c in e[["drecall", "drecall_lo", "drecall_hi"]].to_numpy()
            ],
        }
    )
    return markdown_table(t)


def closure_md(closure: pd.DataFrame, model: str) -> str:
    c = closure[closure["model"] == model]
    t = pd.DataFrame(
        {
            "R (µm)": c["R_um"].map(lambda v: f"{v:g}"),
            "baseline gap (P − F)": [
                fmt(*r) for r in c[["gap", "gap_lo", "gap_hi"]].to_numpy()
            ],
            "T1: share closed %": [
                pct(*r)
                for r in c[["T1_closed", "T1_closed_lo", "T1_closed_hi"]].to_numpy()
            ],
            "T1 − S1 (net of sham) %": [
                pct(*r)
                for r in c[
                    [
                        "T1_minus_S1_closed",
                        "T1_minus_S1_closed_lo",
                        "T1_minus_S1_closed_hi",
                    ]
                ].to_numpy()
            ],
            "T2: share opened %": [
                pct(*r)
                for r in c[["T2_opened", "T2_opened_lo", "T2_opened_hi"]].to_numpy()
            ],
            "S2 − T2 (net of sham) %": [
                pct(*r)
                for r in c[
                    [
                        "S2_minus_T2_opened",
                        "S2_minus_T2_opened_lo",
                        "S2_minus_T2_opened_hi",
                    ]
                ].to_numpy()
            ],
            "P under T2 − F under T1": [
                fmt(*r)
                for r in c[
                    [
                        "residual_P_T2_minus_F_T1",
                        "residual_P_T2_minus_F_T1_lo",
                        "residual_P_T2_minus_F_T1_hi",
                    ]
                ].to_numpy()
            ],
        }
    )
    return markdown_table(t)


def write_report(
    config: DictConfig,
    checks: dict,
    scores: pd.DataFrame,
    effects: pd.DataFrame,
    closure: pd.DataFrame,
    dose: pd.DataFrame,
    spill: pd.DataFrame,
    rep_tab: pd.DataFrame,
    obs: Path,
) -> str:
    ct = config.ct
    u = checks["units"]
    sp = checks["self_pipeline"]
    rep = checks["receptive_field_reproduction"]
    L = [
        "# Context transplants around small carcinoma foci: PANDA Radboud test (POST HOC)",
        "",
        "**POST HOC.** Not pre-registered; no training; existing checkpoints, labels and inference code.",
        "",
        str(ct.run_description),
        "",
        "## Predictions (stated before the results)",
        "",
        *[f"- {p}" for p in ct.predictions],
        "",
        "## Units",
        "",
        f"- Selection: {u['selection']}; {u['units']} small foci on {u['focus_slides']} slides, "
        f"each paired with one tumour piece ({u['piece_slides']} piece slides).",
    ]
    pe = checks.get("pilot_estimate")
    if pe:
        L.append(
            f"- Runtime rule: the pilot ({pe['pilot_units']} foci) took {pe['seconds_per_unit']:.1f} s per "
            f"focus, so all 4,621 foci would take {pe['estimated_hours_all_4621']:.1f} h "
            f"(limit {pe['max_runtime_h']:g} h); sample used: {pe['use_sample']}."
        )
    ts = checks.get("timing_s")
    if ts:
        L.append(
            f"- Actual runtime of the full run (build + prediction): {sum(ts.values()) / 3600:.1f} h "
            f"({', '.join(f'{k} {v / 3600:.2f} h' for k, v in ts.items())}); the pilot underestimated it, "
            "so the 4 h limit was exceeded after the decision. All foci were kept, as decided before the run."
        )
    L += [
        f"- Piece seeds: {u['piece_seed_pool']} carcinoma nuclei on {u['piece_seed_pool_slides']} slides "
        f"have ≥ {ct.piece_seed_share:g} carcinoma among the other nuclei within {ct.piece_seed_radius_um:g} µm; "
        f"median non-carcinoma nuclei grown inside a piece: {u['piece_grown_benign_median']:g} (context, not part of P).",
        f"- Donor pools: {json.dumps(u['donor_pools'])} nuclei on {json.dumps(u['donor_pool_slides'])} slides. "
        f"Donors below the {ct.donor_share:g} rule (best available share used), by condition and R: "
        f"{json.dumps(u['donor_below_share_by_R'])}; fallbacks: {json.dumps(u['donor_fallbacks'])}.",
        "",
        "## Checks",
        "",
        f"- Self-only pipeline check: max |Δ logit| of the target nuclei over all transplants = "
        f"{sp['seed_mean_max_abs_dlogit']:.2e} (seed mean); per seed "
        + ", ".join(f"{sp[f'self_{s}_max_abs_dlogit']:.2e}" for s in SEEDS)
        + f"; tolerance {sp['tolerance']:g}; passed: {sp['passed']} ({sp['target_nuclei_compared']} nucleus-crops).",
        f"- Unmodified focus crops vs the receptive-field run's 4,096 crops (same nuclei, {rep['nuclei']} nuclei of "
        f"{rep['foci']} foci): max |Δ logit| per seed "
        + ", ".join(f"{rep[f'seed{s}_max_abs_dlogit_vs_rf_crop']:.1e}" for s in SEEDS)
        + ".",
        "- The N = 4,096 row of tab:app-receptive-crops (small foci), recomputed on these foci as the "
        "receptive-field run did (per seed, then the seed mean; each seed at its own threshold). "
        "Note: the printed −0.25 is the crop's median logit; the median Δ (crop − whole slide) is +0.024.",
        "",
        markdown_table(rep_tab.round(4)),
        "",
        f"- Every target nucleus is inside its crop: {checks['targets_all_in_crop']}.",
        f"- Inserted nuclei (R = 450 µm) that did not end up in the crop, share by condition: "
        f"{json.dumps({k: round(v, 5) for k, v in checks['inserted_within_450_not_in_crop'].items()})}.",
        f"- Contours: the EFD features are centroid-relative (no DC term) and the donor nuclei keep the "
        f"features computed on their own slide; every commit's EFD code reproduces the cached features "
        f"(asserted). Dataset vs receptive-field centroids: max {checks['arrays']['max_abs_centroid_diff_um_vs_rf']:.1e} µm.",
        f"- Thresholds (seed-mean validation Youden, logits): {json.dumps({k: round(v, 4) for k, v in checks['thresholds']['mean'].items()})}.",
        "",
        "## Results: proposed model (primary)",
        "",
        "Median logit: median over each target's nuclei, then over targets. Recall pooled over nuclei. "
        "Δ: paired against the unmodified 4,096 crop of the same target (per-nucleus differences, median "
        "per target, then over targets). 95 % intervals over slide resamples (T1/S1: focus slides; "
        "T2/S2: piece slides).",
        "",
        score_md(scores, "main"),
        "",
        "### Content effects",
        "",
        effect_md(effects, "main"),
        "",
        "### Gap closure",
        "",
        closure_md(closure, "main"),
        "",
        "## Delivered dose",
        "",
        markdown_table(dose.round(3)),
        "",
        "Densities: nuclei per mm² of the zone (the union of the discs of radius R around the target nuclei); "
        "the same zone area is the denominator for removed and inserted nuclei.",
        "",
        "## Spill (secondary): benign nuclei within 50 µm of the target",
        "",
        markdown_table(spill.round(4)),
        "",
        "## Secondary: k-NN without positions (H3), R = 200 and 450 µm",
        "",
        score_md(scores, "knn"),
        "",
        effect_md(effects, "knn"),
        "",
        closure_md(closure, "knn"),
        "",
        "## Self-only (H3): pipeline check model",
        "",
        score_md(scores, "self"),
        "",
    ]
    L += observe_md(obs)
    L += [
        "",
        "## Runs and code",
        "",
        f"- Receptive-field run {ct.rf_run} (foci, seeds, unmodified crops, thresholds); groups run "
        f"{ct.groups_run} (self-only / k-NN thresholds); homophily run {ct.homophily_run} (O4, code "
        f"{ct.homophily_commit}); Gleason cache of run {config.gleason.run}.",
        "- Evaluation runs (seeds 0-2): "
        + "; ".join(f"{k}: " + ", ".join(m.eval_runs) for k, m in ct.models.items()),
        f"- Evaluation commits: {sorted({c for m in ct.models.values() for c in m.commits})}; crop "
        f"growth and features at {ct.commit}.",
        f"- Code: {git_info(*ct_mod.CODE)['code_commit']}.",
    ]
    return "\n".join(L)


def observe_md(obs: Path) -> list[str]:
    if not (obs / "o1_local_vs_slide.csv").exists():
        return ["## Observational checks", "", "(not run)"]
    o1 = pd.read_csv(obs / "o1_local_vs_slide.csv")
    o2 = pd.read_csv(obs / "o2_grade_gap.csv")
    o3 = pd.read_csv(obs / "o3_dose_response.csv")
    o4 = pd.read_csv(obs / "o4_homophily_thesis_minus_self.csv")
    a4 = pd.read_csv(obs / "o4_a4_within_slide_spearman.csv")
    L = [
        "## Observational checks (stored test predictions)",
        "",
        "### O1. Local vs slide-wide",
        "",
        "Small-focus nuclei by the carcinoma share among the other nuclei within 200 µm, split by the "
        "carcinoma share of their slide (< 5 % vs > 50 %). Nucleus-level median logit and recall.",
        "",
    ]
    t = o1.assign(
        median=[
            fmt(a, b, c) if not np.isnan(b) else fmt(a)
            for a, b, c in o1[
                ["median_logit", "median_logit_lo", "median_logit_hi"]
            ].to_numpy()
        ],
        recall_pct=[
            pct(a, b, c) if not np.isnan(b) else (pct(a) if not np.isnan(a) else "–")
            for a, b, c in o1[["recall", "recall_lo", "recall_hi"]].to_numpy()
        ],
    )
    cols = [
        "local_share_200um",
        "model",
        "slide_share",
        "nuclei",
        "foci",
        "slides",
        "median",
        "recall_pct",
    ]
    L += [markdown_table(t[[c for c in cols if c in t.columns]].fillna("")), ""]
    L += [
        "### O2. Small-vs-large gap within Gleason pattern",
        "",
        "Per focus the median over its pattern-g nuclei, then the median over foci; gap = large − small.",
        "",
    ]
    keep = o2[~o2["skipped"]]
    t = pd.DataFrame(
        {
            "stratum": keep["stratum"],
            "model": keep["model"],
            "small foci / nuclei": [
                f"{a} / {b}" for a, b in keep[["small_foci", "small_nuclei"]].to_numpy()
            ],
            "large foci / nuclei": [
                f"{a} / {b}" for a, b in keep[["large_foci", "large_nuclei"]].to_numpy()
            ],
            "median small": [
                fmt(*r)
                for r in keep[
                    ["median_small", "median_small_lo", "median_small_hi"]
                ].to_numpy()
            ],
            "median large": [
                fmt(*r)
                for r in keep[
                    ["median_large", "median_large_lo", "median_large_hi"]
                ].to_numpy()
            ],
            "gap": [
                fmt(*r)
                for r in keep[["gap_large_minus_small", "gap_lo", "gap_hi"]].to_numpy()
            ],
        }
    )
    L += [markdown_table(t), ""]
    sk = o2[o2["skipped"]]
    if len(sk):
        L += [f"Skipped (< 20 foci on a side): {sorted(set(sk['stratum']))}.", ""]
    L += [
        "### O3. Dose-response by model",
        "",
        "Median logit per bin of the carcinoma share among the other nuclei within 200 µm (all test nuclei).",
        "",
    ]
    t = pd.DataFrame(
        {
            "class": o3["class"],
            "share bin": o3["local_share_200um"],
            "nuclei": o3["nuclei"],
            "self": [
                fmt(*r)
                for r in o3[
                    ["median_self", "median_self_lo", "median_self_hi"]
                ].to_numpy()
            ],
            "k-NN": [
                fmt(*r)
                for r in o3[["median_knn", "median_knn_lo", "median_knn_hi"]].to_numpy()
            ],
            "proposed": [
                fmt(*r)
                for r in o3[
                    ["median_main", "median_main_lo", "median_main_hi"]
                ].to_numpy()
            ],
            "k-NN − self": [
                fmt(*r)
                for r in o3[
                    ["knn_minus_self", "knn_minus_self_lo", "knn_minus_self_hi"]
                ].to_numpy()
            ],
            "proposed − self": [
                fmt(*r)
                for r in o3[
                    ["main_minus_self", "main_minus_self_lo", "main_minus_self_hi"]
                ].to_numpy()
            ],
        }
    )
    L += [
        markdown_table(t),
        "",
        "### O4. Homophily run (thesis model − self-only columns)",
        "",
        markdown_table(
            o4.assign(
                **{
                    c: o4[c].round(2)
                    for c in (
                        "value_x_pct",
                        "value_y_pct",
                        "delta_pp",
                        "ci_lo",
                        "ci_hi",
                    )
                }
            )
        ),
        "",
        "A4, exactly as computed (postprocessing/homophily_groups.py, within_slide): per slide with at "
        "least 50 carcinoma nuclei whose homophily is defined, the Spearman correlation between (i) h, the "
        "share of the labelled nuclei among the 24 nearest nuclei of the same slide (centroid distance, the "
        "nucleus itself excluded) that carry the nucleus's own label (undefined with fewer than 12 labelled; "
        "every test nucleus is labelled), and (ii) the logit of the seed-mean probability (three seeds, "
        "clipped at ±20) of each model, over that slide's carcinoma nuclei; slides with constant h are dropped. "
        "Reported: the median over slides with a 95 % slide-resample interval, and the paired median "
        "difference to self-only. Nuclei: carcinoma only. Slides: Radboud test slides with ≥ 50 carcinoma nuclei.",
        "",
        markdown_table(a4.round(4)),
        "",
    ]
    return L
