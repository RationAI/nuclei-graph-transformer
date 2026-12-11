# ruff: noqa: N803, RUF001  (symbols in text; typographic minus in the report text)
"""Context transplants, further POST HOC items (definitions as received on 2026-12-11).

Item 6, Gleason split (stored per-nucleus logits; no inference): a focus is pattern 3 (4) if more
    than half of its carcinoma nuclei carry mask class 3 (4); ties and other majorities are
    excluded; the tumour pieces are assigned the same way by their own nuclei. At R = 200 and 450
    um per stratum: T1 - S1 (foci) and T2 - S2 (pieces), Δ median logit and Δ recall, slide
    resamples; a stratum with fewer than 50 units is skipped.
Item 4, hull rule: geometry on the transplant run's crops (R = 200 and 450 um): inserted nuclei
    whose centroid lies inside the convex hull of the target nuclei; host nuclei inside the hull
    in the unmodified crops. Inference (``hull`` variant, R = 200 um) only if more than 10 % of the
    units have at least one inserted nucleus inside the hull.
Item 5, compartments (stromal benign donor): core nucleus stroma (mask class 1) on a negative
    slide other than the host's; among the labelled nuclei (mask class >= 1) within R + r_T of
    it at R = 200 and 450 um, >= 90 % benign (classes 1-2) and >= 70 % stroma; the same donor at
    both R; else the candidate with the highest worst-radius stroma share among those meeting the
    benign rule (reported). T2 and S1 with this donor at R = 200 and 450 um.
"""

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


MIN_UNITS = 50


# --------------------------------------------------------------------------
# item 6: Gleason split
# --------------------------------------------------------------------------


def gleason_strata(config: DictConfig) -> pd.DataFrame:
    """Per unit and target: the majority pattern (3, 4) of its carcinoma nuclei, else excluded."""
    tm = pd.read_parquet(
        ct_mod.base_dir(config, "main", "units") / "target_members.parquet"
    )
    cls = ct_mod.load_array(config, "cls", mmap=False)
    y = ct_mod.load_array(config, "y", mmap=False)
    tm = tm[y[tm["gid"].to_numpy()] == 1].assign(cls=lambda d: cls[d["gid"].to_numpy()])
    g = tm.groupby(["unit", "target"])["cls"]
    out = pd.DataFrame(
        {
            "n_carcinoma": g.size(),
            "share_g3": g.apply(lambda c: float((c == 3).mean())),
            "share_g4": g.apply(lambda c: float((c == 4).mean())),
        }
    ).reset_index()
    out["stratum"] = np.select(
        [out["share_g3"] > 0.5, out["share_g4"] > 0.5],
        ["pattern 3", "pattern 4"],
        "excluded",
    )
    return out


def contrast_rows(
    st: pd.DataFrame,
    W: NDArray,
    level: float,
    label: dict,
    pairs=(("T1", "S1"), ("T2", "S2")),
) -> list[dict]:
    """T1 - S1 and T2 - S2 (paired Δ median logit, Δ recall) per R on the given units."""
    rows = []
    for R, g in st.groupby("R_um"):
        for a, b in pairs:
            A, B = g[g["condition"] == a], g[g["condition"] == b]
            r = label | {
                "R_um": R,
                "contrast": f"{a} - {b}",
                "units": len(A),
                "slides": int(A["row"].nunique()),
                "nuclei": int(A["n"].sum()),
            }
            if len(A) < MIN_UNITS:
                rows.append(r | {"skipped": f"fewer than {MIN_UNITS} units"})
                continue
            SA, SB = an.Summ(A, W), an.Summ(B, W)
            for key, pa, pb, ra, rb in (
                ("dmedian_logit", SA.dmed, SB.dmed, SA.dmed_b, SB.dmed_b),
                ("drecall", SA.drec, SB.drec, SA.drec_b, SB.drec_b),
            ):
                r[key] = pa - pb
                r[f"{key}_lo"], r[f"{key}_hi"] = an.ci(ra - rb, level)
            rows.append(r)
    return rows


def gleason_table(
    config: DictConfig, units: pd.DataFrame, W: NDArray
) -> tuple[pd.DataFrame, pd.DataFrame]:
    level = float(config.rf.ci_level)
    strata = gleason_strata(config)
    u = units[units["R_um"].isin([200.0, 450.0])].merge(
        strata[["unit", "target", "stratum"]], on=["unit", "target"], validate="m:1"
    )
    rows = []
    for (tgt, stratum), g in u.groupby(["target", "stratum"]):
        if stratum == "excluded":
            continue
        pairs = (("T1", "S1"),) if tgt == "F" else (("T2", "S2"),)
        rows += contrast_rows(g, W, level, {"target": tgt, "stratum": stratum}, pairs)
    counts = strata.groupby(["target", "stratum"]).size().rename("units").reset_index()
    return pd.DataFrame(rows), counts


# --------------------------------------------------------------------------
# item 4: hull rule, geometry
# --------------------------------------------------------------------------


def _hull_shard(args: tuple) -> list[dict]:
    import shapely

    build_dir, arrays_dir, j, radii = args
    xy_all = np.load(Path(arrays_dir) / "xy.npy", mmap_mode="r")
    meta = pd.read_parquet(Path(build_dir) / f"crops_{j}.parquet")
    with np.load(Path(build_dir) / f"members_{j}.npz") as z:
        mem = {k: z[k] for k in ("gid", "src", "role")}
    meta = meta[meta["R_um"].isin([0.0, *radii])]
    rows = []
    for c in meta.itertuples():
        sl = slice(int(c.start), int(c.start) + int(c.length))
        gid, src, role = mem["gid"][sl], mem["src"][sl], mem["role"][sl]
        xy = np.asarray(xy_all[gid]) + src[:, None] * np.array([c.offset_x, c.offset_y])
        is_t = role == 1
        hull = shapely.MultiPoint(xy[is_t]).convex_hull
        inside = shapely.contains_xy(hull, xy[:, 0], xy[:, 1]) & ~is_t
        rows.append(
            {
                "unit": int(c.unit),
                "target": c.target,
                "condition": c.condition,
                "R_um": float(c.R_um),
                "row": int(c.row),
                "hull_area_um2": float(hull.area),
                "inserted_inside": int((inside & (src == 1)).sum()),
                "host_inside": int((inside & (src == 0)).sum()),
            }
        )
    return rows


def hull_geometry(config: DictConfig, build_dir: Path, workers: int) -> pd.DataFrame:
    jobs = [
        (str(build_dir), str(ct_mod.arrays_dir(config)), j, [200.0, 450.0])
        for j in range(int(config.ct.shards_cpu))
    ]
    with mp.get_context("spawn").Pool(workers) as pool:
        parts = list(
            tqdm(pool.imap_unordered(_hull_shard, jobs), total=len(jobs), desc="hull")
        )
    return pd.DataFrame([r for p in parts for r in p])


def hull_summary(h: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (cond, R), g in h.groupby(["condition", "R_um"]):
        v = g["inserted_inside"] if cond != "none" else g["host_inside"]
        rows.append(
            {
                "condition": cond
                if cond != "none"
                else "unmodified (host nuclei inside the hull)",
                "target": ",".join(sorted(g["target"].unique())),
                "R_um": R,
                "units": len(g),
                "share_units_with_any": float((v > 0).mean()),
                "median_per_unit": float(v.median()),
                "mean_per_unit": float(v.mean()),
                "q75_per_unit": float(v.quantile(0.75)),
            }
        )
    out = pd.DataFrame(rows)
    # unmodified crops: one row per target type
    base = h[h["condition"] == "none"]
    extra = [
        {
            "condition": f"unmodified {t} (host nuclei inside the hull)",
            "target": t,
            "R_um": 0.0,
            "units": len(g),
            "share_units_with_any": float((g["host_inside"] > 0).mean()),
            "median_per_unit": float(g["host_inside"].median()),
            "mean_per_unit": float(g["host_inside"].mean()),
            "q75_per_unit": float(g["host_inside"].quantile(0.75)),
        }
        for t, g in base.groupby("target")
    ]
    return pd.concat([out[out["R_um"] > 0], pd.DataFrame(extra)], ignore_index=True)


# --------------------------------------------------------------------------
# item 5: stromal benign donor
# --------------------------------------------------------------------------


class ClassShares:
    """Shares of mask classes among the labelled (class >= 1) other nuclei within a radius."""

    def __init__(self, config: DictConfig) -> None:
        self.xy = ct_mod.load_array(config, "xy", mmap=False)
        self.cls = ct_mod.load_array(config, "cls", mmap=False)
        self.starts = ct_mod.load_array(config, "starts", mmap=False)
        self.slide = ct_mod.load_array(config, "slide", mmap=False)
        self.trees: dict[int, cKDTree] = {}

    def tree(self, s: int) -> cKDTree:
        if s not in self.trees:
            if len(self.trees) > 64:
                self.trees.clear()
            self.trees[s] = cKDTree(self.xy[self.starts[s] : self.starts[s + 1]])
        return self.trees[s]

    def shares(self, core: int, radii: list[float]) -> tuple[list[float], list[float]]:
        s = int(self.slide[core])
        lo = int(self.starts[s])
        benign, stroma = [], []
        for r in radii:
            hit = np.asarray(self.tree(s).query_ball_point(self.xy[core], r), int) + lo
            c = self.cls[hit[hit != core]]
            c = c[c >= 1]
            benign.append(float(np.isin(c, (1, 2)).mean()) if len(c) else np.nan)
            stroma.append(float((c == 1).mean()) if len(c) else np.nan)
        return benign, stroma


def pick_stromal_donor(
    sh: ClassShares,
    pool: NDArray,
    exclude_slide: int,
    radii: list[float],
    benign_min: float,
    stroma_min: float,
    rng: np.random.Generator,
    max_draws: int,
) -> dict:
    best, best_key = None, (-1, -1.0)
    draws = 0
    while draws < max_draws:
        cand = pool[rng.integers(len(pool), size=64)]
        cand = cand[sh.slide[cand] != exclude_slide]
        for c in cand:
            draws += 1
            b, s = sh.shares(int(c), radii)
            if np.isnan(b).any():
                continue
            ok_b = min(b) >= benign_min
            if ok_b and min(s) >= stroma_min:
                return {
                    "donor_gid": int(c),
                    "benign": b,
                    "stroma": s,
                    "draws": draws,
                    "fallback": False,
                }
            key = (int(ok_b), min(s) if ok_b else min(b))
            if key > best_key:
                best, best_key = (int(c), b, s), key
            if draws >= max_draws:
                break
    assert best is not None
    return {
        "donor_gid": best[0],
        "benign": best[1],
        "stroma": best[2],
        "draws": draws,
        "fallback": True,
    }


def stromal_donors(config: DictConfig, out: Path) -> pd.DataFrame:
    """Stromal donors for S1 (focus) and T2 (piece), at R = 200 and 450 um (+ r_T)."""
    if out.exists():
        return pd.read_parquet(out)
    ct = config.ct
    data, _ = __import__(
        "postprocessing.receptive_field_radboud", fromlist=["x"]
    ).test_data(config)
    negative = ~data["slides"]["is_carcinoma"].to_numpy(bool)
    sh = ClassShares(config)
    y = ct_mod.load_array(config, "y", mmap=False)
    pool = np.flatnonzero((sh.cls == 1) & negative[sh.slide] & (y == 0))
    targets = pd.read_parquet(
        ct_mod.base_dir(config, "main", "units") / "targets.parquet"
    )
    radii = [200.0, 450.0]
    rows = []
    for t in tqdm(targets.itertuples(), total=len(targets), desc="stromal donors"):
        cond = "S1" if t.target == "F" else "T2"
        rng = np.random.default_rng(
            [int(ct.seeds.donors) + 1, int(t.unit), int(t.target == "P")]
        )
        d = pick_stromal_donor(
            sh,
            pool,
            int(t.row),
            [R + t.r_target_um for R in radii],
            0.9,
            0.7,
            rng,
            int(ct.donor_max_draws),
        )
        rows.append(
            {
                "unit": int(t.unit),
                "target": t.target,
                "condition": cond,
                "donor_gid": d["donor_gid"],
                "donor_row": int(sh.slide[d["donor_gid"]]),
                "fallback": d["fallback"],
                "draws": d["draws"],
                **{
                    f"benign_share_R{R:g}": v
                    for R, v in zip(radii, d["benign"], strict=True)
                },
                **{
                    f"stroma_share_R{R:g}": v
                    for R, v in zip(radii, d["stroma"], strict=True)
                },
            }
        )
    df = pd.DataFrame(rows)
    df.attrs["pool"] = len(pool)
    df.to_parquet(out, index=False)
    return df


# --------------------------------------------------------------------------
# stages
# --------------------------------------------------------------------------


def _common(config: DictConfig):
    import postprocessing.context_transplant_seams as cs
    import postprocessing.receptive_field_radboud as rf

    data, ix = rf.test_data(config)
    W = rf.resample_weights(config, data, ix)
    return cs, W, float(config.rf.ci_level), cs.seams_dir(config, "results")


def stage_gleason(config: DictConfig) -> None:
    cs, W, _, res = _common(config)
    units = pd.read_parquet(cs.seams_dir(config, "cache") / "sham_units.parquet")
    tab, counts = gleason_table(config, units, W)
    tab.to_csv(res / "gleason_split.csv", index=False)
    counts.to_csv(res / "gleason_strata_counts.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(counts.to_string())
        print(tab.round(4).to_string())


def stage_hull_geometry(config: DictConfig) -> None:
    import json

    cs, _, _, res = _common(config)
    h = hull_geometry(config, cs.main_dir(config, "build"), int(config.seams.workers))
    h.to_parquet(cs.seams_dir(config, "cache") / "hull_units.parquet")
    summ = hull_summary(h)
    summ.to_csv(res / "hull_geometry.csv", index=False)
    mod = h[(h["condition"] != "none")]
    share = mod.groupby(["condition", "R_um"]).apply(
        lambda g: float((g["inserted_inside"] > 0).mean()), include_groups=False
    )
    decision = {
        "max_share_units_with_inserted_inside": float(share.max()),
        "share_by_condition_R": {f"{c} {r:g}": v for (c, r), v in share.items()},
        "threshold": 0.10,
        "run_inference": bool(share.max() > 0.10),
    }
    (res / "hull_decision.json").write_text(json.dumps(decision, indent=1))
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(summ.round(3).to_string())
    print(decision)


def stage_hull(config: DictConfig) -> None:
    import json

    cs, _, _, res = _common(config)
    decision = json.loads((res / "hull_decision.json").read_text())
    if not decision["run_inference"]:
        print("hull inference not needed", decision)
        return
    # main clearance: d_min = 0.8 x the median NN of the unmodified crop
    cs.run_variant(
        config, "hull", {"hull": True, "d_min_factor": float(config.ct.d_min_factor)}
    )


def stage_stromal(config: DictConfig) -> None:
    cs, _, _, _ = _common(config)
    path = cs.seams_dir(config, "cache") / "stromal_donors.parquet"
    donors = stromal_donors(config, path)
    print(donors.groupby("condition")["fallback"].agg(["size", "sum"]))
    cs.run_variant(
        config,
        "stromal",
        {"donors": str(path), "radii_um": [200.0, 450.0], "conditions": ["S1", "T2"]},
    )


# --------------------------------------------------------------------------
# summaries for the report
# --------------------------------------------------------------------------


def hull_table(
    config: DictConfig, W: NDArray, th: dict
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Hull variant (R = 200 um) next to the transplant run: T1 - S1, T2 - S2."""
    import postprocessing.context_transplant_seams as cs

    level = float(config.rf.ci_level)
    pt, meta = cs.variant_pairs(config, "hull")
    st = an.target_stats(pt, "main", th["mean"]["main"])
    rows = contrast_rows(
        st[st["condition"] != "none"], W, level, {"variant": "hull rule"}
    )
    main = pd.read_csv(cs.main_dir(config, "results") / "content_effects.csv")
    main = main[(main["model"] == "main") & (main["R_um"] == 200.0)]
    for _, r in main.iterrows():
        rows.append(
            {
                "variant": "transplant run",
                "R_um": 200.0,
                "contrast": r["contrast"],
                **{
                    k: r[k]
                    for k in (
                        "dmedian_logit",
                        "dmedian_logit_lo",
                        "dmedian_logit_hi",
                        "drecall",
                        "drecall_lo",
                        "drecall_hi",
                    )
                },
            }
        )
    m = meta[meta["condition"] != "none"]
    dose = (
        m.groupby("condition")
        .agg(
            units=("unit", "size"),
            host_in_hull_median=("n_host_in_hull", "median"),
            host_in_hull_units_any=("n_host_in_hull", lambda v: float((v > 0).mean())),
            donor_dropped_hull_median=("n_donor_dropped_hull", "median"),
            inserted_median=("n_inserted", "median"),
        )
        .reset_index()
    )
    return pd.DataFrame(rows), dose


def stromal_table(
    config: DictConfig, W: NDArray, th: dict, units: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stromal donor: T2 - S2 (S2 of the transplant run) and S1 vs unmodified, R = 200, 450 um."""
    import postprocessing.context_transplant_seams as cs

    level = float(config.rf.ci_level)
    pt, meta = cs.variant_pairs(config, "stromal")
    st = an.target_stats(pt, "main", th["mean"]["main"])
    rows = []
    for R in (200.0, 450.0):
        t2 = st[(st["condition"] == "T2") & (st["R_um"] == R)]
        s1 = st[(st["condition"] == "S1") & (st["R_um"] == R)]
        s2 = units[(units["condition"] == "S2") & (units["R_um"] == R)]
        t2_main = units[(units["condition"] == "T2") & (units["R_um"] == R)]
        s1_main = units[(units["condition"] == "S1") & (units["R_um"] == R)]
        for donor, T2, S1 in (
            ("stromal", t2, s1),
            ("epithelial (transplant run)", t2_main, s1_main),
        ):
            A, B, C = an.Summ(T2, W), an.Summ(s2, W), an.Summ(S1, W)
            r = {"donor": donor, "R_um": R, "units_T2": len(T2), "units_S1": len(S1)}
            for key, pa, pb, ra, rb in (
                ("T2-S2_dmedian_logit", A.dmed, B.dmed, A.dmed_b, B.dmed_b),
                ("T2-S2_drecall", A.drec, B.drec, A.drec_b, B.drec_b),
            ):
                r[key] = pa - pb
                r[f"{key}_lo"], r[f"{key}_hi"] = an.ci(ra - rb, level)
            for key, pa, ra in (
                ("S1_dmedian_logit", C.dmed, C.dmed_b),
                ("S1_drecall", C.drec, C.drec_b),
            ):
                r[key] = pa
                r[f"{key}_lo"], r[f"{key}_hi"] = an.ci(ra, level)
            rows.append(r)
    m = meta[meta["condition"] != "none"]
    deliv = []
    for (cond, R), g in m.groupby(["condition", "R_um"]):
        with np.errstate(invalid="ignore", divide="ignore"):
            per = g["n_inserted_stroma"] / g["n_inserted_labelled"]
        deliv.append(
            {
                "condition": cond,
                "R_um": R,
                "units": len(g),
                "stroma_share_pooled": float(
                    g["n_inserted_stroma"].sum() / g["n_inserted_labelled"].sum()
                ),
                "stroma_share_median": float(per.median()),
                "stroma_share_q25": float(per.quantile(0.25)),
                "stroma_share_q75": float(per.quantile(0.75)),
                "carcinoma_share_pooled": float(
                    g["n_inserted_carcinoma"].sum() / g["n_inserted"].sum()
                ),
                "inserted_median": float(g["n_inserted"].median()),
            }
        )
    return pd.DataFrame(rows), pd.DataFrame(deliv)


def _ci(r, k: str, fmt: str = "+.3f", scale: float = 1.0) -> str:
    return f"{r[k] * scale:{fmt}} [{r[f'{k}_lo'] * scale:{fmt}}, {r[f'{k}_hi'] * scale:{fmt}}]"


def report_parts(
    config: DictConfig, W: NDArray, th: dict, res: Path, clear: pd.DataFrame
) -> dict:
    """Verdict lines and sections of items 4, 5 and 6 (skipped where not run)."""
    import json

    import postprocessing.context_transplant_seams as cs

    verdicts, sections = [], []
    # item 4: hull rule
    if (res / "hull_geometry.csv").exists():
        hg = pd.read_csv(res / "hull_geometry.csv")
        dec = json.loads((res / "hull_decision.json").read_text())
        hv = cs.seams_dir(config, "variants", "hull")
        if dec["run_inference"] and any((hv / "predictions").glob("logits_*.parquet")):
            ht, hdose = hull_table(config, W, th)
            ht.to_csv(res / "hull_effects.csv", index=False)
            hdose.to_csv(res / "hull_dose.csv", index=False)
            ref = clear.iloc[0]
            ok = True
            for contrast, key in (("T1 - S1", "T1-S1"), ("T2 - S2", "T2-S2")):
                r = ht[
                    (ht["variant"] == "hull rule") & (ht["contrast"] == contrast)
                ].iloc[0]
                for m in ("dmedian_logit", "drecall"):
                    k = f"{key}_{m}"
                    ok &= bool(np.sign(r[m]) == np.sign(ref[k])) and bool(
                        ref[f"{k}_lo"] <= r[m] <= ref[f"{k}_hi"]
                    )
            verdicts.append(
                f"- **Item 4, hull rule: {'passed' if ok else 'failed'}** (inference run: "
                f"{100 * dec['max_share_units_with_inserted_inside']:.0f} % of units had an "
                "inserted nucleus inside the hull, threshold 10 %; same rule as item 3: same sign "
                "as, and inside the interval of, the transplant run at R = 200 um, in Δ median "
                "logit and Δ recall)."
            )
            rows = [
                {
                    "variant": r["variant"],
                    "contrast": r["contrast"].replace("-", "−"),
                    "units": r.get("units", ""),
                    "Δ median logit": _ci(r, "dmedian_logit"),
                    "Δ recall (pp)": _ci(r, "drecall", "+.1f", 100),
                }
                for _, r in ht.iterrows()
            ]
            inf = [
                (
                    "Inference (R = 200 um, proposed model, three seeds; clearance 0.8 x median NN as "
                    "in the transplant run): host nuclei inside the convex hull of the target nuclei "
                    "are kept (part of the focus or piece; the readout stays on the original target "
                    "nuclei, as in the transplant run), the hull is excluded from the replaced zone, "
                    "and donor nuclei inside the hull dilated by the clearance are dropped."
                ),
                "",
                an.md_table(pd.DataFrame(rows)),
                "",
                an.md_table(hdose.round(3)),
                "",
            ]
        else:
            verdicts.append(
                "- **Item 4, hull rule: geometry only** (at most "
                f"{100 * dec['max_share_units_with_inserted_inside']:.0f} % of units had an "
                "inserted nucleus inside the hull; inference only above 10 %)."
            )
            inf = []
        sections += [
            "## Item 4. Hull rule",
            "",
            (
                "Geometry on the transplant run's crops: inserted nuclei whose centroid lies inside "
                "the convex hull of the focus or piece nuclei (R = 200 and 450 um); for reference, host "
                "nuclei inside the hull in the unmodified crops."
            ),
            "",
            an.md_table(hg.round(3)),
            "",
            *inf,
        ]
    else:
        verdicts.append("- **Item 4, hull rule: skipped** (not run).")
    # item 5: compartments (stromal benign donor)
    sv = cs.seams_dir(config, "variants", "stromal")
    if any((sv / "predictions").glob("logits_*.parquet")):
        units = pd.read_parquet(cs.seams_dir(config, "cache") / "sham_units.parquet")
        stt, deliv = stromal_table(config, W, th, units)
        donors = pd.read_parquet(
            cs.seams_dir(config, "cache") / "stromal_donors.parquet"
        )
        dd = (
            donors.groupby("condition")
            .agg(
                units=("unit", "size"),
                fallback=("fallback", "sum"),
                stroma_share_R200_median=("stroma_share_R200", "median"),
                stroma_share_R450_median=("stroma_share_R450", "median"),
                benign_share_min=("benign_share_R450", "min"),
            )
            .reset_index()
        )
        for name, df in (
            ("stromal_effects.csv", stt),
            ("stromal_delivered.csv", deliv),
            ("stromal_donors_summary.csv", dd),
        ):
            df.to_csv(res / name, index=False)
        verdicts.append(
            "- **Item 5, compartments (stromal benign donor): done** (descriptive; no pass "
            f"criterion given). The 70 % stroma rule was not met for {int(dd['fallback'].sum())} of "
            f"{int(dd['units'].sum())} donors (highest available share used)."
        )
        rows = [
            {
                "donor": r["donor"],
                "R (um)": f"{r['R_um']:g}",
                "T2 − S2 Δ median logit": _ci(r, "T2-S2_dmedian_logit"),
                "T2 − S2 Δ recall (pp)": _ci(r, "T2-S2_drecall", "+.1f", 100),
                "S1 vs unmodified Δ median logit": _ci(r, "S1_dmedian_logit"),
                "S1 vs unmodified Δ recall (pp)": _ci(r, "S1_drecall", "+.1f", 100),
            }
            for _, r in stt.iterrows()
        ]
        sections += [
            "## Item 5. Compartments: stromal benign donor",
            "",
            (
                "Donor core: a stroma nucleus (mask class 1) on a negative slide other than the host's; "
                "among the labelled nuclei (mask class >= 1) within R + r_T at R = 200 and 450 um, "
                ">= 90 % benign (classes 1-2) and >= 70 % stroma; the same donor at both R; else the "
                "candidate with the highest worst-radius stroma share among those meeting the benign "
                "rule. T2 and S1 with this donor; S2 from the transplant run (same units)."
            ),
            "",
            an.md_table(dd.round(3)),
            "",
            an.md_table(pd.DataFrame(rows)),
            "",
            "Delivered (inserted nuclei within R; shares among the labelled inserted nuclei):",
            "",
            an.md_table(deliv.round(3)),
            "",
        ]
    else:
        verdicts.append("- **Item 5, compartments: skipped** (not run before 20:00).")
    # item 6: Gleason split
    if (res / "gleason_split.csv").exists():
        gs = pd.read_csv(res / "gleason_split.csv")
        gc = pd.read_csv(res / "gleason_strata_counts.csv")
        skipped = (
            gs[gs.get("skipped", pd.Series(dtype=object)).notna()]
            if "skipped" in gs
            else gs.iloc[:0]
        )
        verdicts.append(
            "- **Item 6, Gleason split: done** (descriptive; no pass criterion given; "
            f"{len(skipped)} strata skipped for fewer than {MIN_UNITS} units)."
        )
        rows = [
            {
                "target": r["target"],
                "stratum": r["stratum"],
                "R (um)": f"{r['R_um']:g}",
                "contrast": r["contrast"].replace("-", "−"),
                "units / slides / nuclei": f"{int(r['units'])} / {int(r['slides'])} / {int(r['nuclei'])}",
                "Δ median logit": _ci(r, "dmedian_logit")
                if pd.notna(r.get("dmedian_logit"))
                else r.get("skipped"),
                "Δ recall (pp)": _ci(r, "drecall", "+.1f", 100)
                if pd.notna(r.get("drecall"))
                else "",
            }
            for _, r in gs.iterrows()
        ]
        sections += [
            "## Item 6. Gleason split (stored per-nucleus logits; no inference)",
            "",
            (
                "A unit is pattern 3 (4) if more than half of its carcinoma nuclei carry mask class 3 "
                "(4); ties and other majorities excluded. Foci: T1 − S1; pieces: T2 − S2."
            ),
            "",
            an.md_table(gc),
            "",
            an.md_table(pd.DataFrame(rows)),
            "",
        ]
    else:
        verdicts.append("- **Item 6, Gleason split: skipped** (not run).")
    return {"verdicts": verdicts, "sections": sections}
