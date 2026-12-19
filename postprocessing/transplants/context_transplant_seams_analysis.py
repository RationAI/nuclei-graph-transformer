# ruff: noqa: N803  (symbols as in the text)
"""Stage `analyze`: tables and checks of `postprocessing.transplants.context_transplant_seams`.

A transplant condition passes if
    density    its median ratio of seam to adjoining density is within the IQR of unmodified crops
    spacing    its share of extreme nearest-neighbour distances is not above a natural boundary's
    inner gap  its median gap is within the IQRs of the natural boundaries
    identity   the logits of the focus change by at most 1e-4 without a clearance
    clearance  the content effects keep their sign and stay in the interval of the transplant run
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from omegaconf import DictConfig

import postprocessing.foci.receptive_field_radboud as rf
import postprocessing.transplants.context_transplant as ct_mod
import postprocessing.transplants.context_transplant_analysis as an
import postprocessing.transplants.context_transplant_seams as cs
import postprocessing.transplants.context_transplant_seams_sham as sh
from postprocessing.stats import percentile_interval, weighted_median
from postprocessing.transplants.context_transplant_seams_extra import variant_tables


def q(v: NDArray) -> tuple[float, float, float]:
    return tuple(float(x) for x in np.nanquantile(v, [0.25, 0.5, 0.75]))


# --------------------------------------------------------------------------
# geometry
# --------------------------------------------------------------------------


def profile_table(prof: list, width: float) -> tuple[pd.DataFrame, dict]:
    df = pd.DataFrame(prof)
    rows, stacks = [], {}
    for (cond, tgt, R), g in df.groupby(["condition", "target", "R_um"]):
        d = np.stack(g["density"].to_numpy())
        stacks[(cond, tgt, R)] = d
        lo, med, hi = np.nanquantile(d, [0.25, 0.5, 0.75], axis=0)
        for k in range(d.shape[1]):
            rows.append(
                {
                    "condition": cond,
                    "target": tgt,
                    "R_um": R,
                    "ring_lo_um": k * width,
                    "ring_hi_um": (k + 1) * width,
                    "targets": len(d),
                    "density_median_per_mm2": med[k],
                    "density_q25": lo[k],
                    "density_q75": hi[k],
                }
            )
    return pd.DataFrame(rows), stacks


def seam_ratios(d: NDArray, R: float, width: float) -> dict[str, NDArray]:
    """Per target: inner [0, 20) / [20, 40); outer [R-10, R+10) / mean([R-30, R-10), [R+10, R+30))."""
    k = lambda a, b: d[:, int(a / width) : int(b / width)].mean(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = {"inner": k(0, 20) / k(20, 40)}
        if R > 0:
            out["outer"] = k(R - 10, R + 10) / (
                (k(R - 30, R - 10) + k(R + 10, R + 30)) / 2
            )
    return out


def ratio_table(stacks: dict, radii: list[float], width: float) -> pd.DataFrame:
    rows = []
    for (cond, tgt, R), d in stacks.items():
        if cond in ("none", "large focus edge"):
            continue
        base = stacks[("none", tgt, 0.0)]
        for seam, v in seam_ratios(d, R, width).items():
            ref = seam_ratios(base, R, width)[seam]
            r25, r50, r75 = q(ref)
            v25, v50, v75 = q(v)
            rows.append(
                {
                    "condition": cond,
                    "R_um": R,
                    "seam": seam,
                    "targets": len(v),
                    "ratio_median": v50,
                    "ratio_q25": v25,
                    "ratio_q75": v75,
                    "unmodified_ratio_median": r50,
                    "unmodified_q25": r25,
                    "unmodified_q75": r75,
                    "passed": bool(r25 <= v50 <= r75),
                }
            )
    for tgt in ("F", "P"):
        v25, v50, v75 = q(seam_ratios(stacks[("none", tgt, 0.0)], 0, width)["inner"])
        rows.append(
            {
                "condition": f"unmodified {tgt}",
                "R_um": 0.0,
                "seam": "inner",
                "targets": len(stacks[("none", tgt, 0.0)]),
                "ratio_median": v50,
                "ratio_q25": v25,
                "ratio_q75": v75,
            }
        )
    d = stacks[("large focus edge", "L", 0.0)]
    v25, v50, v75 = q(seam_ratios(d, 0, width)["inner"])
    rows.append(
        {
            "condition": "large focus edge (natural)",
            "R_um": 0.0,
            "seam": "inner",
            "targets": len(d),
            "ratio_median": v50,
            "ratio_q25": v25,
            "ratio_q75": v75,
        }
    )
    return pd.DataFrame(rows)


def spacing_table(band_rows: list, radii: list[float]) -> pd.DataFrame:
    df = pd.DataFrame(band_rows)
    pooled = {
        (c, t, R, b): np.concatenate(g["nn"].to_numpy())
        for (c, t, R, b), g in df.groupby(["condition", "target", "R_um", "band"])
    }
    rows = []

    def row(name, tgt, R, band, v, ref, n_targets):
        p1, p99 = np.quantile(ref, [0.01, 0.99])
        below, above = float((v < p1).mean()), float((v > p99).mean())
        return {
            "condition": name,
            "target": tgt,
            "R_um": R,
            "seam": band,
            "targets": n_targets,
            "nuclei": len(v),
            "median_nn_um": float(np.median(v)),
            "reference_median_nn_um": float(np.median(ref)),
            "reference_p1_um": float(p1),
            "reference_p99_um": float(p99),
            "share_below_p1": below,
            "share_above_p99": above,
            "share_outside": below + above,
        }

    counts = df.groupby(["condition", "target", "R_um", "band"]).size()
    natural = row(
        "large focus edge (natural)",
        "L",
        0.0,
        "inner",
        pooled[("large focus edge", "L", 0.0, "inner")],
        pooled[("none", "F", 0.0, "inner")],
        int(counts[("large focus edge", "L", 0.0, "inner")]),
    )
    for (cond, tgt, R, band), v in pooled.items():
        if cond in ("none", "large focus edge"):
            continue
        ref = pooled[("none", tgt, 0.0, "inner" if band == "inner" else f"outer_{R:g}")]
        r = row(cond, tgt, R, band, v, ref, int(counts[(cond, tgt, R, band)]))
        r["natural_share_outside"] = natural["share_outside"]
        r["passed"] = bool(r["share_outside"] <= natural["share_outside"])
        rows.append(r)
    for tgt in ("F", "P"):
        ref = pooled[("none", tgt, 0.0, "inner")]
        rows.append(
            row(
                f"unmodified {tgt} (reference itself)",
                tgt,
                0.0,
                "inner",
                ref,
                ref,
                int(counts[("none", tgt, 0.0, "inner")]),
            )
        )
    rows.append(natural)
    return pd.DataFrame(rows)


def gap_table(gaps: pd.DataFrame, W: NDArray, level: float) -> pd.DataFrame:
    g = gaps[gaps["target"] != "L"]
    base = g[g["condition"] == "none"].set_index(["unit", "target"])["inner_gap_um"]
    small = base.xs("F", level="target")
    large = gaps[gaps["target"] == "L"]
    s25, _, s75 = q(small.to_numpy())
    l25, _, l75 = q(large["inner_gap_edge_um"].to_numpy())
    lo_env, hi_env = min(s25, l25), max(s75, l75)
    rows = []
    for (cond, tgt, R), part in g.groupby(["condition", "target", "R_um"]):
        v = part["inner_gap_um"].to_numpy()
        a, m, b = q(v)
        r = {
            "condition": cond,
            "target": tgt,
            "R_um": R,
            "targets": len(v),
            "gap_median_um": m,
            "gap_q25": a,
            "gap_q75": b,
            "d_min_median_um": float(part["d_min_um"].median()),
        }
        if cond != "none":
            ref = base.reindex(
                pd.MultiIndex.from_arrays([part["unit"], part["target"]])
            ).to_numpy()
            diff = v - ref
            r["paired_diff_median_um"] = float(np.median(diff))
            r["paired_diff_lo"], r["paired_diff_hi"] = percentile_interval(
                weighted_median(diff, W[:, part["row"].to_numpy()]), level
            )
            r["natural_envelope_um"] = f"[{lo_env:.2f}, {hi_env:.2f}]"
            r["passed"] = bool(lo_env <= m <= hi_env)
        rows.append(r)
    for name, v in (
        ("small foci, native (natural)", small.to_numpy()),
        (
            "large focus edge, all focus nuclei (natural)",
            large["inner_gap_um"].to_numpy(),
        ),
        (
            "large focus edge, edge nuclei (natural)",
            large["inner_gap_edge_um"].to_numpy(),
        ),
    ):
        a, m, b = q(v)
        rows.append(
            {
                "condition": name,
                "target": "",
                "R_um": 0.0,
                "targets": len(v),
                "gap_median_um": m,
                "gap_q25": a,
                "gap_q75": b,
            }
        )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# inference variants
# --------------------------------------------------------------------------


def identity_table(
    config: DictConfig, W: NDArray, th: dict
) -> tuple[pd.DataFrame, dict]:
    level = float(config.rf.ci_level)
    t0 = th["main"][0]
    rows, check = [], {}
    for name in ("identity_no_dmin", "identity_dmin_0.8"):
        pt, meta = cs.variant_pairs(config, name)
        m = pt[pt["condition"] == "I"]
        for tgt in ("F", "P"):
            p = m[m["target"] == tgt]
            d = (p["main_0"] - p["main_0_unmod"]).to_numpy(np.float64)
            per = (
                p.assign(d=d)
                .groupby("unit")
                .agg(med=("d", "median"), row=("row", "first"))
            )
            hit = (p["main_0"] >= t0).to_numpy(float)
            hit0 = (p["main_0_unmod"] >= t0).to_numpy(float)
            rows_s = p["row"].to_numpy()
            n_s = W.shape[1]
            dh = np.bincount(rows_s, weights=hit - hit0, minlength=n_s)
            nn = np.bincount(rows_s, minlength=n_s).astype(float)
            r = {
                "variant": name,
                "target": tgt,
                "targets": len(per),
                "nuclei": len(p),
                "seed": 0,
                "max_abs_dlogit": float(np.abs(d).max()),
                "median_dlogit": float(np.median(per["med"])),
                "drecall": float((hit - hit0).mean()),
            }
            r["median_dlogit_lo"], r["median_dlogit_hi"] = percentile_interval(
                weighted_median(per["med"].to_numpy(), W[:, per["row"].to_numpy()]),
                level,
            )
            r["drecall_lo"], r["drecall_hi"] = percentile_interval(
                (W @ dh) / (W @ nn), level
            )
            mi = meta[(meta["condition"] == "I") & (meta["target"] == tgt)]
            r["removed_median"] = float(mi["n_removed"].median())
            r["reinserted_median"] = float(mi["n_inserted"].median())
            r["not_reinserted_share"] = float(
                1 - mi["n_inserted"].sum() / mi["n_removed"].sum()
            )
            rows.append(r)
            if name == "identity_no_dmin":
                check[tgt] = r["max_abs_dlogit"]
    tol = float(config.seams.identity_tolerance)
    return pd.DataFrame(rows), {
        "max_abs_dlogit_F_seed0": check["F"],
        "max_abs_dlogit_P_seed0": check["P"],
        "tolerance": tol,
        "passed": bool(check["F"] <= tol),
    }


def variant_summary(
    config: DictConfig,
    name: str,
    W: NDArray,
    th: dict,
    label: str,
    matched_only: bool = False,
) -> tuple[list, list]:
    """Content effects, S2 vs unmodified, pooled dose-response and inner gaps of one variant.

    matched_only (density matching): only the units whose donors could be matched by thinning in
    both conditions of their target type (T1 and S1, or T2 and S2); the others are rejected.
    """
    level = float(config.rf.ci_level)
    R = float(config.seams.radius_um)
    pt, meta = cs.variant_pairs(config, name)
    n_units = meta.groupby("target")["unit"].nunique().to_dict()
    if matched_only:
        ok = (
            meta[meta["condition"] != "none"]
            .groupby(["unit", "target"])["matched"]
            .all()
        )
        keep = ok[ok].index
        on = pd.MultiIndex.from_frame(pt[["unit", "target"]])
        pt = pt[on.isin(keep)]
        meta = meta[pd.MultiIndex.from_frame(meta[["unit", "target"]]).isin(keep)]
    st = an.target_stats(pt, "main", th["mean"]["main"])
    summ = {}
    scores = []
    for tgt, conds in ct_mod.CONDITIONS.items():
        for cond in conds:
            s = an.Summ(st[(st["condition"] == cond) & (st["R_um"] == R)], W)
            summ[cond] = s
            scores.append(
                an.row_of("main", tgt, cond, R, s, level) | {"variant": label}
            )
    r = {"variant": label, "R_um": R}
    kept = meta.groupby("target")["unit"].nunique().to_dict()
    r |= {f"units_{t}": int(kept.get(t, 0)) for t in ("F", "P")}
    r |= {f"units_{t}_rejected": int(n_units[t] - kept.get(t, 0)) for t in ("F", "P")}
    for a, b in (("T1", "S1"), ("T2", "S2")):
        A, B = summ[a], summ[b]
        for key, pa, pb, ra, rb in (
            ("dmedian_logit", A.dmed, B.dmed, A.dmed_b, B.dmed_b),
            ("median_logit_diff", A.med, B.med, A.med_b, B.med_b),
            ("drecall", A.drec, B.drec, A.drec_b, B.drec_b),
        ):
            k = f"{a}-{b}_{key}"
            r[k] = pa - pb
            r[f"{k}_lo"], r[f"{k}_hi"] = percentile_interval(ra - rb, level)
    S2 = summ["S2"]
    r["S2_dmedian_logit"] = S2.dmed
    r["S2_dmedian_logit_lo"], r["S2_dmedian_logit_hi"] = percentile_interval(
        S2.dmed_b, level
    )
    r["S2_drecall"] = S2.drec
    r["S2_drecall_lo"], r["S2_drecall_hi"] = percentile_interval(S2.drec_b, level)
    u = sh.unit_table(st, meta)
    reg = sh.regression_table(u, W, level, ["R_um"]).set_index("outcome")
    for out in ("dlogit", "drecall"):
        for k in ("intercept", "slope"):
            for suf in ("", "_lo", "_hi"):
                r[f"{out}_{k}{suf}"] = float(reg.loc[out, f"{k}{suf}"])
    gaps = pd.read_parquet(
        cs.seams_dir(config, "variants", name) / "inner_gaps.parquet"
    )
    for cond in ("T1", "S1", "T2", "S2"):
        r[f"inner_gap_{cond}_median_um"] = float(
            gaps.loc[gaps["condition"] == cond, "inner_gap_um"].median()
        )
    r["d_min_F_median_um"] = float(meta.loc[meta["target"] == "F", "d_min_um"].median())
    r["d_min_P_median_um"] = float(meta.loc[meta["target"] == "P", "d_min_um"].median())
    return [r], scores


def main_reference_row(config: DictConfig, W: NDArray, gaps: pd.DataFrame) -> dict:
    """The transplant run at R (d_min = 0.8 x median NN) in the columns of variant_summary."""
    R = float(config.seams.radius_um)
    eff = cs.main_table(config, "content_effects")
    eff = eff[(eff["model"] == "main") & (eff["R_um"] == R)].set_index("contrast")
    r = {"variant": "transplant run: 0.8 x median NN", "R_um": R}
    for contrast in ("T1 - S1", "T2 - S2"):
        for key in ("dmedian_logit", "median_logit_diff", "drecall"):
            k = f"{contrast.replace(' ', '')}_{key}"
            for suf in ("", "_lo", "_hi"):
                r[f"{k}{suf}"] = float(eff.loc[contrast, f"{key}{suf}"])
    sc = cs.main_table(config, "scores")
    s2 = sc[
        (sc["model"] == "main") & (sc["condition"] == "S2") & (sc["R_um"] == R)
    ].iloc[0]
    for key in ("dmedian_logit", "drecall"):
        for suf in ("", "_lo", "_hi"):
            r[f"S2_{key}{suf}"] = float(s2[f"{key}{suf}"])
    units = pd.read_parquet(cs.seams_dir(config, "cache") / "sham_units.parquet")
    reg = sh.regression_table(units, W, float(config.rf.ci_level), ["R_um"])
    reg = reg[reg["R_um"] == R].set_index("outcome")
    for out in ("dlogit", "drecall"):
        for k in ("intercept", "slope"):
            for suf in ("", "_lo", "_hi"):
                r[f"{out}_{k}{suf}"] = float(reg.loc[out, f"{k}{suf}"])
    g = gaps[gaps["R_um"] == R].set_index("condition")
    for cond in ("T1", "S1", "T2", "S2"):
        r[f"inner_gap_{cond}_median_um"] = float(g.loc[cond, "gap_median_um"])
    native = gaps[gaps["condition"] == "none"].set_index("target")["d_min_median_um"]
    r["d_min_F_median_um"], r["d_min_P_median_um"] = (
        float(native["F"]),
        float(native["P"]),
    )
    return r


def clearance_table(
    config: DictConfig, W: NDArray, th: dict, gaps: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, scores = [main_reference_row(config, W, gaps)], []
    for c in config.seams.clearances_um:
        name = f"clearance_{float(c):g}um"
        r, s = variant_summary(config, name, W, th, f"fixed clearance {float(c):g} um")
        rows += r
        scores += s
    eff = pd.DataFrame(rows)
    ref = eff.iloc[0]
    native = gaps[gaps["condition"] == "none"].set_index("target")["gap_median_um"]
    eff["native_inner_gap_F_um"], eff["native_inner_gap_P_um"] = (
        native["F"],
        native["P"],
    )
    ok = pd.Series(True, index=eff.index)
    for contrast in ("T1-S1", "T2-S2"):
        for key in ("dmedian_logit", "median_logit_diff", "drecall"):
            k = f"{contrast}_{key}"
            same = np.sign(eff[k]) == np.sign(ref[k])
            inside = eff[k].between(ref[f"{k}_lo"], ref[f"{k}_hi"])
            eff[f"{k}_same_sign_as_main"] = same
            eff[f"{k}_inside_main_interval"] = inside
            ok &= same & inside
    eff["passed"] = ok
    eff.loc[0, "passed"] = np.nan
    return eff, pd.DataFrame(scores)


# --------------------------------------------------------------------------
# analyze
# --------------------------------------------------------------------------


def identity_diagnosis(config: DictConfig) -> dict:
    """Crops of the identity variant (d_min disabled) against their unmodified crops."""
    d = cs.seams_dir(config, "variants", "identity_no_dmin")
    n = int(config.ct.shards_cpu)
    metas, mem = [], {}
    for j in range(n):
        m = pd.read_parquet(d / "build" / f"crops_{j}.parquet")
        m["shard"] = j
        metas.append(m)
        with np.load(d / "build" / f"members_{j}.npz") as z:
            mem[j] = z["gid"]
    meta = pd.concat(metas, ignore_index=True)
    pt, _ = cs.variant_pairs(config, "identity_no_dmin")
    m = pt[pt["condition"] == "I"]
    dmax = (
        (m["main_0"] - m["main_0_unmod"]).abs().groupby([m["unit"], m["target"]]).max()
    )
    tol = float(config.seams.identity_tolerance)
    mi = meta.set_index(["unit", "target", "condition"])

    def members(r) -> NDArray:
        return mem[int(r.shard)][int(r.start) : int(r.start) + int(r.length)]

    same_set = same_order = 0
    fail_reordered = fail = 0
    max_same_order = 0.0
    for (u, t), v in dmax.items():
        a, b = members(mi.loc[(u, t, "none")]), members(mi.loc[(u, t, "I")])
        ss, so = set(a.tolist()) == set(b.tolist()), bool(np.array_equal(a, b))
        same_set += ss
        same_order += so
        if so:
            max_same_order = max(max_same_order, float(v))
        if v > tol:
            fail += 1
            fail_reordered += not so
    fm = m[m["target"] == "F"]
    dF = (fm["main_0"] - fm["main_0_unmod"]).abs()
    return {
        "crops": len(dmax),
        "crops_same_nuclei": int(same_set),
        "crops_same_order": int(same_order),
        "crops_reordered": int(len(dmax) - same_order),
        "max_abs_dlogit_same_order": max_same_order,
        "targets_above_tolerance": int(fail),
        "targets_above_tolerance_reordered": int(fail_reordered),
        "focus_nuclei": len(fm),
        "focus_nuclei_above_tolerance": int((dF > tol).sum()),
        "focus_nuclei_above_1e-3": int((dF > 1e-3).sum()),
        "max_abs_dlogit_focus": float(dF.max()),
        "max_abs_dlogit_all_targets": float(dmax.max()),
        "tolerance": tol,
    }


def analyze(config: DictConfig, out: Path) -> None:
    sc = config.seams
    level = float(config.rf.ci_level)
    data, ix = rf.test_data(config)
    W = rf.resample_weights(config, data, ix)
    th = ct_mod.thresholds(config)
    radii = [float(r) for r in config.ct.radii_um]
    width = float(sc.ring_um)
    geo = pd.read_pickle(cs.seams_dir(config, "geometry") / "geometry.pkl")
    prof, stacks = profile_table(geo["profiles"], width)
    ratios = ratio_table(stacks, radii, width)
    spacing = spacing_table(geo["bands"], radii)
    gaps = gap_table(geo["gaps"], W, level)
    ident, tolerance = identity_table(config, W, th)
    idiag = identity_diagnosis(config)
    clear, clear_scores = clearance_table(config, W, th, gaps)
    dm_dir = cs.seams_dir(config, "variants", "density_match")
    density = None
    if (dm_dir / "inner_gaps.parquet").exists():
        choice = json.loads((dm_dir / "choice.json").read_text())
        rows = []
        for matched in (True, False):
            r, _ = variant_summary(
                config,
                "density_match",
                W,
                th,
                f"density matched ({'matched units' if matched else 'all units'}), "
                f"clearance {choice['clearance_um']:g} um",
                matched_only=matched,
            )
            rows += r
        density = pd.DataFrame(rows)
        ref = clear.iloc[0]
        ok = pd.Series(True, index=density.index)
        for contrast in ("T1-S1", "T2-S2"):
            for key in ("dmedian_logit", "median_logit_diff", "drecall"):
                k = f"{contrast}_{key}"
                ok &= (np.sign(density[k]) == np.sign(ref[k])) & density[k].between(
                    ref[f"{k}_lo"], ref[f"{k}_hi"]
                )
        density["passed"] = ok
        dmeta = pd.concat(
            [
                pd.read_parquet(f)
                for f in sorted((dm_dir / "build").glob("crops_*.parquet"))
            ]
        )
        dmeta = dmeta[dmeta["condition"] != "none"]
        density_units = (
            dmeta.groupby("condition")
            .agg(
                units=("unit", "size"),
                matched=("matched", "sum"),
                inserted_before_median=("n_inserted_before_matching", "median"),
                inserted_after_median=("n_inserted", "median"),
                removed_median=("n_removed", "median"),
            )
            .reset_index()
        )
        density_units.to_csv(out / "density_matching_units.csv", index=False)
    else:
        choice = None
    s2 = sh.s2_table(cs.main_table(config, "scores"))
    for name, df in (
        ("seams_radial_profile.csv", prof),
        ("seams_density_ratios.csv", ratios),
        ("seams_spacing.csv", spacing),
        ("seams_inner_gap.csv", gaps),
        ("identity_check.csv", ident),
        ("clearance_table.csv", clear),
        ("clearance_scores.csv", clear_scores),
        *([("density_matching.csv", density)] if density is not None else []),
    ):
        df.to_csv(out / name, index=False)
    checks = {
        "identity": idiag | {"passed": tolerance["passed"]},
        "s2_within_0.25": s2.set_index("R_um")["within_0.25_incl_interval"].to_dict(),
        "clearance_passed": clear.set_index("variant")["passed"].to_dict(),
        "density_matching": None
        if density is None
        else {
            "clearance_um": choice["clearance_um"],
            "passed": density.set_index("variant")["passed"].to_dict(),
        },
        "density_ratio_cells_passed": f"{int(ratios['passed'].sum())}/{int(ratios['passed'].notna().sum())}",
        "spacing_cells_passed": f"{int(spacing['passed'].sum())}/{int(spacing['passed'].notna().sum())}",
        "inner_gap_cells_passed": f"{int(gaps['passed'].sum())}/{int(gaps['passed'].notna().sum())}",
    }
    checks |= variant_tables(config, W, th, out, clear)
    checks = json.dumps(checks, indent=1, default=str)
    (out / "checks.json").write_text(checks)
    print(checks)
