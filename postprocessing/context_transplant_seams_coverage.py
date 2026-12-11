# ruff: noqa: N803  (W, R, A, B as in the text; typographic minus in the text)
"""Context transplants: coverage of the replaced zone (POST HOC; definition received 2026-12-11).

Zone: the replaced zone of the build, the points within R of the nearest target nucleus (the
union of discs of radius R around the focus / piece nuclei; ``zone_area_mm2`` of the build).
Tissue area: the part of the zone within 20 um of any nucleus, as a share of the zone's area.
Before: every nucleus of the host slide. After: the nuclei of the modified slide, i.e. the
target nuclei, the host nuclei farther than R from the targets (kept) and the inserted donor
nuclei (within R of the targets, not closer than d_min). Reconstructed from the builds' crop
tables on the whole slides (not the 4,096-nucleus crops); the removed and inserted counts must
equal the builds' (checked). Raster: 1 um for R <= 50 um, 2 um otherwise. No inference.

Per unit, condition and R (the transplant run's T1, S1, T2, S2 at 25-450 um and the stromal
donor's S1, T2 at 200 and 450 um): before, after, after / before. Well-covered units: ratio in
[0.8, 1.25] in both conditions of a contrast; on them, at R = 200 and 450 um, T1 - S1 and T2 - S2
(paired Δ median logit, Δ recall) and the matched-context gaps S2 - T1 (carcinoma context) and
T2 - S1 (benign context) as differences of median logit and recall, proposed model (seed-mean
logits, the transplant run's mean threshold), slide resamples as in the transplant run; next to
the same quantities on all units.
"""

import json
import multiprocessing as mp
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from omegaconf import DictConfig
from scipy.spatial import cKDTree
from tqdm import tqdm

import postprocessing.context_transplant as ct_mod
import postprocessing.context_transplant_analysis as an


TISSUE_UM = 20.0
LOW, HIGH = 0.8, 1.25
CONTRAST_RADII = (200.0, 450.0)
PARTS = 3  # jobs per build shard


def _covered_share(pts: NDArray, *sets: NDArray) -> float:
    """Share of the points within TISSUE_UM of any nucleus of the given sets."""
    hit = np.zeros(len(pts), bool)
    for xy in sets:
        if len(xy) == 0:
            continue
        free = ~hit
        d, _ = cKDTree(xy).query(pts[free], distance_upper_bound=TISSUE_UM * 1.0001)
        hit[np.flatnonzero(free)[d <= TISSUE_UM]] = True
    return float(hit.mean())


def _zone_points(xy_t: NDArray, tree_t: cKDTree, R: float) -> tuple[NDArray, float]:
    h = 1.0 if R <= 50.0 else 2.0
    lo = xy_t.min(0) - R - h
    hi = xy_t.max(0) + R + h
    gx = np.arange(lo[0], hi[0], h) + h / 2
    gy = np.arange(lo[1], hi[1], h) + h / 2
    pts = np.stack(np.meshgrid(gx, gy, indexing="ij"), -1).reshape(-1, 2)
    d, _ = tree_t.query(pts, distance_upper_bound=R * 1.0001)
    pts = pts[d <= R]
    return pts, float(len(pts) * h * h / 1e6)


def _coverage_job(args: tuple) -> list[dict]:
    build_dir, arrays_dir, members_path, donor_set, j, part = args
    xy_all = np.load(Path(arrays_dir) / "xy.npy", mmap_mode="r")
    starts = np.load(Path(arrays_dir) / "starts.npy")
    meta = pd.read_parquet(Path(build_dir) / f"crops_{j}.parquet")
    meta = meta[(meta["unit"] % PARTS == part) & (meta["condition"] != "none")]
    tm = pd.read_parquet(members_path)
    tm = tm[tm["unit"].isin(meta["unit"].unique())]
    by_target = {k: g["gid"].to_numpy() for k, g in tm.groupby(["unit", "target"])}
    rows = []
    for (unit, tgt), g in meta.groupby(["unit", "target"]):
        s = int(g["row"].iloc[0])
        lo, hi = int(starts[s]), int(starts[s + 1])
        xy_h = np.asarray(xy_all[lo:hi])
        members = by_target[(unit, tgt)] - lo
        is_t = np.zeros(hi - lo, bool)
        is_t[members] = True
        xy_t = xy_h[members]
        tree_t = cKDTree(xy_t)
        r_max = float(g["R_um"].max())
        ub = r_max + TISSUE_UM + 1.0
        d_h, _ = tree_t.query(xy_h, distance_upper_bound=ub)
        donors = {}
        for c in g.drop_duplicates("condition").itertuples():
            dlo, dhi = int(starts[int(c.donor_row)]), int(starts[int(c.donor_row) + 1])
            xy_d2 = np.asarray(xy_all[dlo:dhi]) + np.array([c.offset_x, c.offset_y])
            d_d, _ = tree_t.query(xy_d2, distance_upper_bound=r_max * 1.01 + 1)
            donors[c.condition] = (xy_d2, d_d)
        for R, gr in g.groupby("R_um"):
            pts, area = _zone_points(xy_t, tree_t, float(R))
            near = d_h <= R + TISSUE_UM
            before = _covered_share(pts, xy_h[near])
            kept = near & (is_t | (d_h > R))
            for c in gr.itertuples():
                xy_d2, d_d = donors[c.condition]
                ins = (d_d <= R) & (d_d >= float(c.d_min_um))
                after = _covered_share(pts, xy_h[kept], xy_d2[ins])
                rows.append(
                    {
                        "donor": donor_set,
                        "unit": int(unit),
                        "target": tgt,
                        "condition": c.condition,
                        "R_um": float(R),
                        "row": s,
                        "zone_area_mm2": area,
                        "zone_area_mm2_build": float(c.zone_area_mm2),
                        "tissue_before": before,
                        "tissue_after": after,
                        "ratio": after / before if before > 0 else np.nan,
                        "n_removed_ok": int(((~is_t) & (d_h <= R)).sum())
                        == int(c.n_removed),
                        "n_inserted_ok": int(ins.sum()) == int(c.n_inserted),
                    }
                )
    return rows


def coverage_units(config: DictConfig, workers: int) -> pd.DataFrame:
    import postprocessing.context_transplant_seams as cs

    members = cs.main_dir(config, "units") / "target_members.parquet"
    builds = (
        ("epithelial", cs.main_dir(config, "build")),
        ("stromal", cs.seams_dir(config, "variants", "stromal", "build")),
    )
    jobs = [
        (str(b), str(ct_mod.arrays_dir(config)), str(members), name, j, p)
        for name, b in builds
        for j in range(int(config.ct.shards_cpu))
        for p in range(PARTS)
    ]
    with mp.get_context("spawn").Pool(workers) as pool:
        parts = list(
            tqdm(
                pool.imap_unordered(_coverage_job, jobs),
                total=len(jobs),
                desc="coverage",
            )
        )
    return pd.DataFrame([r for p in parts for r in p])


def coverage_summary(cov: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (donor, cond, R), g in cov.groupby(["donor", "condition", "R_um"]):
        r = {"donor": donor, "condition": cond, "R_um": R, "units": len(g)}
        for k in ("tissue_before", "tissue_after", "ratio"):
            v = g[k]
            r[f"{k}_median"] = float(v.median())
            r[f"{k}_q25"] = float(v.quantile(0.25))
            r[f"{k}_q75"] = float(v.quantile(0.75))
        r["share_ratio_below_0.8"] = float((g["ratio"] < LOW).mean())
        r["share_ratio_above_1.25"] = float((g["ratio"] > HIGH).mean())
        r["share_ratio_in_0.8_1.25"] = float(g["ratio"].between(LOW, HIGH).mean())
        rows.append(r)
    out = pd.DataFrame(rows)
    order = {"T1": 0, "S1": 1, "T2": 2, "S2": 3}
    return out.sort_values(
        ["donor", "R_um", "condition"], key=lambda c: c.map(order) if c.name == "condition" else c
    ).reset_index(drop=True)


# --------------------------------------------------------------------------
# contrasts on the well-covered units
# --------------------------------------------------------------------------


CONTRASTS = (
    # name, (donor, condition) A, (donor, condition) B, kind
    ("T1 - S1", ("epithelial", "T1"), ("epithelial", "S1"), "paired"),
    ("T2 - S2", ("epithelial", "T2"), ("epithelial", "S2"), "paired"),
    ("S2 - T1 (carcinoma context: piece - focus)", ("epithelial", "S2"), ("epithelial", "T1"), "level"),
    ("T2 - S1 (benign context: piece - focus)", ("epithelial", "T2"), ("epithelial", "S1"), "level"),
    ("stromal T2 - S2", ("stromal", "T2"), ("epithelial", "S2"), "paired"),
    ("stromal T2 - stromal S1 (benign context: piece - focus)", ("stromal", "T2"), ("stromal", "S1"), "level"),
)


def contrast_table(
    stats: dict, cov: pd.DataFrame, W: NDArray, level: float
) -> pd.DataFrame:
    """stats[(donor, condition)]: per unit stats (an.target_stats columns) for every R."""
    ok = cov.assign(ok=cov["ratio"].between(LOW, HIGH)).set_index(
        ["donor", "condition", "R_um", "unit"]
    )["ok"]
    rows = []
    for R in CONTRAST_RADII:
        for name, a, b, kind in CONTRASTS:
            A0 = stats[a][stats[a]["R_um"] == R].set_index("unit")
            B0 = stats[b][stats[b]["R_um"] == R].set_index("unit")
            common = A0.index.intersection(B0.index)
            okA = ok.loc[(*a, R)].reindex(common).fillna(False).to_numpy(bool)
            okB = ok.loc[(*b, R)].reindex(common).fillna(False).to_numpy(bool)
            for subset, keep in (("all units", np.ones(len(common), bool)), ("well covered", okA & okB)):
                u = common[keep]
                A, B = A0.loc[u].reset_index(), B0.loc[u].reset_index()
                SA, SB = an.Summ(A, W), an.Summ(B, W)
                r = {
                    "R_um": R,
                    "contrast": name,
                    "kind": kind,
                    "subset": subset,
                    "units": len(u),
                    "share_of_units": len(u) / len(common),
                    "slides_A": SA.n_slides,
                    "slides_B": SB.n_slides,
                    "nuclei_A": SA.n_nuclei,
                    "nuclei_B": SB.n_nuclei,
                }
                if kind == "paired":
                    vals = (
                        ("dmedian_logit", SA.dmed - SB.dmed, SA.dmed_b - SB.dmed_b),
                        ("drecall", SA.drec - SB.drec, SA.drec_b - SB.drec_b),
                    )
                else:
                    vals = (
                        ("median_logit_diff", SA.med - SB.med, SA.med_b - SB.med_b),
                        ("recall_diff", SA.rec - SB.rec, SA.rec_b - SB.rec_b),
                    )
                vals += (
                    ("A_median_logit", SA.med, SA.med_b),
                    ("B_median_logit", SB.med, SB.med_b),
                    ("A_recall", SA.rec, SA.rec_b),
                    ("B_recall", SB.rec, SB.rec_b),
                )
                for k, v, reps in vals:
                    r[k] = v
                    r[f"{k}_lo"], r[f"{k}_hi"] = an.ci(reps, level)
                rows.append(r)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# stage
# --------------------------------------------------------------------------


def stage_coverage(config: DictConfig) -> None:
    import postprocessing.context_transplant_seams as cs
    import postprocessing.receptive_field_radboud as rf

    level = float(config.rf.ci_level)
    res = cs.seams_dir(config, "results")
    path = cs.seams_dir(config, "cache") / "coverage_units.parquet"  # per unit: not logged
    if path.exists():
        cov = pd.read_parquet(path)
    else:
        cov = coverage_units(config, int(config.seams.workers))
        cov.to_parquet(path)
    checks = {
        "units_by_donor_condition_R": {
            f"{d} {c} {r:g}": int(n)
            for (d, c, r), n in cov.groupby(["donor", "condition", "R_um"]).size().items()
        },
        "n_removed_equal_build": bool(cov["n_removed_ok"].all()),
        "n_inserted_equal_build": bool(cov["n_inserted_ok"].all()),
        "zone_area_vs_build_max_rel_diff": float(
            (cov["zone_area_mm2"] / cov["zone_area_mm2_build"] - 1).abs().max()
        ),
        "tissue_um": TISSUE_UM,
        "well_covered": [LOW, HIGH],
    }
    assert checks["n_removed_equal_build"] and checks["n_inserted_equal_build"], checks
    summ = coverage_summary(cov)

    data, ix = rf.test_data(config)
    W = rf.resample_weights(config, data, ix)
    th = ct_mod.thresholds(config)
    units = pd.read_parquet(cs.seams_dir(config, "cache") / "sham_units.parquet")
    pt, _ = cs.variant_pairs(config, "stromal")
    st_s = an.target_stats(pt, "main", th["mean"]["main"])
    stats = {("epithelial", c): units[units["condition"] == c] for c in ("T1", "S1", "T2", "S2")}
    stats |= {("stromal", c): st_s[st_s["condition"] == c] for c in ("T2", "S1")}
    tab = contrast_table(stats, cov, W, level)

    # the all-units rows reproduce the logged content effects of the transplant run
    eff = pd.read_csv(cs.main_dir(config, "results") / "content_effects.csv")
    eff = eff[eff["model"] == "main"].set_index(["contrast", "R_um"])
    rep = []
    for r in tab[(tab["subset"] == "all units") & (tab["kind"] == "paired")].itertuples():
        if (r.contrast, r.R_um) in eff.index:
            e = eff.loc[(r.contrast, r.R_um)]
            rep.append(max(abs(e["dmedian_logit"] - r.dmedian_logit), abs(e["drecall"] - r.drecall)))
    checks["all_units_reproduce_content_effects_max_abs"] = float(max(rep))
    assert max(rep) < 1e-9, rep

    summ.to_csv(res / "coverage.csv", index=False)
    tab.to_csv(res / "coverage_well_covered_contrasts.csv", index=False)
    (res / "coverage_checks.json").write_text(json.dumps(checks, indent=1))
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        print(summ.round(3).to_string())
        cols = ["R_um", "contrast", "subset", "units", "dmedian_logit", "drecall",
                "median_logit_diff", "recall_diff"]
        print(tab[cols].round(3).to_string())
    print(json.dumps(checks, indent=1))
