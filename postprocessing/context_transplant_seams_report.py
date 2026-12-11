# ruff: noqa: N803  (symbols in text; W and R as in the text)
"""Tables, verdicts, figure and report of the seam addendum (POST HOC); one MLflow run.

Verdict rules (operationalisations fixed in this file before the geometry was looked at):
- Radial density (no seam artefact): per seam the ratio of the density in the seam rings to the
  density of the adjoining rings (inner seam: [0, 20) um vs [20, 40) um; outer seam: [R - 10,
  R + 10) um vs the mean of [R - 30, R - 10) and [R + 10, R + 30) um), per target; passed if the
  median ratio of a condition lies within the interquartile range of the same ratio in the
  unmodified crops of the same targets.
- Seam spacing: passed if the share of seam nuclei whose NN distance is below the 1st or above the
  99th percentile of the unmodified NN distances (same band, same target type) does not exceed
  that share at the natural boundary (edges of the large foci against the small foci's native
  inner band).
- Inner-seam gap: passed if a condition's median per-target gap lies within the interquartile
  ranges spanned by the natural boundaries (small foci in their native context; large-focus edge
  nuclei).
- Identity: passed if max |Δ logit| of the focus nuclei with d_min disabled is <= 1e-4 (seed 0).
- Clearance: passed if T1 - S1 and T2 - S2 (Δ median logit, difference of median logits,
  Δ recall) keep the sign of the transplant run's R = 200 um estimate at every d_min and every
  point estimate lies inside that run's 95 % slide-resample interval (content_effects.csv).
"""

import json
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from numpy.typing import NDArray
from omegaconf import DictConfig

import postprocessing.context_transplant as ct_mod
import postprocessing.context_transplant_analysis as an
import postprocessing.context_transplant_seams as cs
import postprocessing.receptive_field_radboud as rf
import postprocessing.small_foci_radboud as w1
from postprocessing.small_foci_radboud import weighted_median
from postprocessing.tile.bootstrap_pixel_vs_nuclei import git_info


TARGET_TYPE = {"T1": "F", "S1": "F", "T2": "P", "S2": "P", "I": "F"}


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
            r["paired_diff_lo"], r["paired_diff_hi"] = an.ci(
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
            r["median_dlogit_lo"], r["median_dlogit_hi"] = an.ci(
                weighted_median(per["med"].to_numpy(), W[:, per["row"].to_numpy()]),
                level,
            )
            r["drecall_lo"], r["drecall_hi"] = an.ci((W @ dh) / (W @ nn), level)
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


def clearance_table(
    config: DictConfig, W: NDArray, th: dict
) -> tuple[pd.DataFrame, pd.DataFrame]:
    level = float(config.rf.ci_level)
    R = float(config.seams.radius_um)
    rows, scores = [], []
    summ = {}
    for f in config.seams.d_min_factors:
        pt, _ = cs.variant_pairs(config, f"clearance_{float(f):g}")
        st = an.target_stats(pt, "main", th["mean"]["main"])
        for tgt, conds in ct_mod.CONDITIONS.items():
            for cond in conds:
                s = an.Summ(st[(st["condition"] == cond) & (st["R_um"] == R)], W)
                summ[(float(f), cond)] = s
                scores.append(
                    an.row_of("main", tgt, cond, R, s, level)
                    | {"d_min_factor": float(f)}
                )
        for a, b in (("T1", "S1"), ("T2", "S2")):
            A, B = summ[(float(f), a)], summ[(float(f), b)]
            r = {"d_min_factor": float(f), "contrast": f"{a} - {b}", "R_um": R}
            for key, pa, pb, ra, rb in (
                ("dmedian_logit", A.dmed, B.dmed, A.dmed_b, B.dmed_b),
                ("median_logit_diff", A.med, B.med, A.med_b, B.med_b),
                ("drecall", A.drec, B.drec, A.drec_b, B.drec_b),
            ):
                r[key] = pa - pb
                r[f"{key}_lo"], r[f"{key}_hi"] = an.ci(ra - rb, level)
            rows.append(r)
    eff = pd.DataFrame(rows)
    # reference: the transplant run's own content effects at R (point estimates and intervals)
    ref = pd.read_csv(cs.main_dir(config, "results") / "content_effects.csv")
    ref = ref[(ref["model"] == "main") & (ref["R_um"] == R)].set_index("contrast")
    assert len(ref) == 2, ref
    for key in ("dmedian_logit", "median_logit_diff", "drecall"):
        eff[f"{key}_main_run"] = eff["contrast"].map(ref[key])
        eff[f"{key}_main_run_lo"] = eff["contrast"].map(ref[f"{key}_lo"])
        eff[f"{key}_main_run_hi"] = eff["contrast"].map(ref[f"{key}_hi"])
        eff[f"{key}_same_sign_as_main"] = np.sign(eff[key]) == np.sign(
            eff[f"{key}_main_run"]
        )
        eff[f"{key}_inside_main_interval"] = eff[key].between(
            eff[f"{key}_main_run_lo"], eff[f"{key}_main_run_hi"]
        )
    return eff, pd.DataFrame(scores)


def main_run_match(config: DictConfig, scores: pd.DataFrame) -> float:
    """d_min = 0.8 here against the transplant run's R = 200 scores (identical crops expected)."""
    main = pd.read_csv(cs.main_dir(config, "results") / "scores.csv")
    main = main[
        (main["model"] == "main") & (main["R_um"] == float(config.seams.radius_um))
    ]
    here = scores[scores["d_min_factor"] == 0.8]
    m = here.merge(main, on=["target", "condition"], suffixes=("", "_main"))
    return float(
        max(
            (m["median_logit"] - m["median_logit_main"]).abs().max(),
            (m["recall"] - m["recall_main"]).abs().max(),
        )
    )


# --------------------------------------------------------------------------
# analyze
# --------------------------------------------------------------------------


def analyze(config: DictConfig) -> None:
    sc = config.seams
    level = float(config.rf.ci_level)
    res = cs.seams_dir(config, "results")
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
    ident, ident_check = identity_table(config, W, th)
    clear, clear_scores = clearance_table(config, W, th)
    match = main_run_match(config, clear_scores)
    for name, df in (
        ("seams_radial_profile.csv", prof),
        ("seams_density_ratios.csv", ratios),
        ("seams_spacing.csv", spacing),
        ("seams_inner_gap.csv", gaps),
        ("identity_check.csv", ident),
        ("clearance_content_effects.csv", clear),
        ("clearance_scores.csv", clear_scores),
    ):
        df.to_csv(res / name, index=False)
    from visualization.context_transplant_seams_figure import profile_figure

    profile_figure(
        str(config.ct.style_dir),
        prof,
        [float(r) for r in sc.figure_radii_um],
        gaps,
        res / "context_transplant_seams_density.pdf",
    )
    checks = {
        "identity": ident_check,
        "clearance_0.8_vs_transplant_run_max_abs_diff": match,
        "density_ratio_passed": ratios.dropna(subset=["passed"])
        .groupby(["condition", "seam"])["passed"]
        .all()
        .to_dict(),
        "spacing_passed": spacing.dropna(subset=["passed"])
        .groupby(["condition", "seam"])["passed"]
        .all()
        .to_dict(),
        "inner_gap_passed": gaps.dropna(subset=["passed"])
        .groupby("condition")["passed"]
        .all()
        .to_dict(),
    }
    checks = json.loads(json.dumps(checks, default=str))
    (res / "checks.json").write_text(json.dumps(checks, indent=1))
    report = write_report(config, checks, ratios, spacing, gaps, ident, clear)
    (res / "report.md").write_text(report)
    print(report)
    allowed = an.allowed_ids(config, ct_mod.model_table(config))
    if sc.transplant_run:
        allowed.add(str(sc.transplant_run))
    w1.preflight(res, allowed)
    if bool(sc.log_mlflow):
        log_run(config, res)


def write_report(config, checks, ratios, spacing, gaps, ident, clear) -> str:
    sc = config.seams
    tr = sc.transplant_run or "(the context-transplant run)"
    yes = lambda b: "PASSED" if b else "NOT PASSED"
    r = ratios.dropna(subset=["passed"])
    s = spacing.dropna(subset=["passed"])
    g = gaps.dropna(subset=["passed"])
    ic = checks["identity"]
    clear_ok = bool(
        clear[[c for c in clear.columns if c.endswith("_same_sign_as_main")]]
        .all()
        .all()
        and clear[[c for c in clear.columns if c.endswith("_inside_main_interval")]]
        .all()
        .all()
    )
    L = [
        "# Context transplants: seam diagnostics and clearance sensitivity (POST HOC)",
        "",
        "**POST HOC addendum** to the context-transplant run "
        + str(tr)
        + " (experiment 37). "
        "Same code, commit, seeds, foci, pieces, donors and crops.",
        "",
        str(sc.run_description),
        "",
        "## Verdicts",
        "",
        (
            "Rules (fixed in postprocessing/context_transplant_seams_report.py before the results were "
            "read; they operationalise 'within the range of natural boundaries'):"
        ),
        "",
        __import__("postprocessing.context_transplant_seams_report", fromlist=["x"])
        .__doc__.split("Verdict rules")[1]
        .split(":", 1)[1]
        .strip(),
        "",
        (
            f"- 1a Radial density at the seams: {yes(r['passed'].all())} "
            f"({int(r['passed'].sum())}/{len(r)} condition x R x seam cells within the unmodified IQR)."
        ),
        (
            f"- 1b Seam spacing: {yes(s['passed'].all())} "
            f"({int(s['passed'].sum())}/{len(s)} cells at or below the natural boundary's outlier share "
            f"{s['natural_share_outside'].iloc[0]:.3f})."
        ),
        (
            f"- 1c Inner-seam gap: {yes(g['passed'].all())} "
            f"({int(g['passed'].sum())}/{len(g)} cells inside the natural envelope "
            f"{g['natural_envelope_um'].iloc[0]} um)."
        ),
        (
            f"- 2 Identity (d_min disabled, seed 0): {yes(ic['passed'])}: max |Δ logit| of the focus nuclei "
            f"{ic['max_abs_dlogit_F_seed0']:.2e} (tolerance {ic['tolerance']:g}); tumour pieces "
            f"{ic['max_abs_dlogit_P_seed0']:.2e}."
        ),
        (
            f"- 3 Clearance sensitivity: {yes(clear_ok)} (T1 - S1 and T2 - S2 at every "
            f"d_min = {list(sc.d_min_factors)} x median NN: same sign as, and inside the slide-resample "
            f"interval of, the transplant run's R = 200 estimate). d_min = 0.8 reproduces the transplant run "
            f"(max |difference| of the R = 200 scores {checks['clearance_0.8_vs_transplant_run_max_abs_diff']:.1e})."
        ),
        "",
        "## 1a. Radial density at the seams (ratio of seam rings to adjoining rings)",
        "",
        an.md_table(ratios.round(3).fillna("")),
        "",
        (
            "Full profiles: seams_radial_profile.csv (median and IQR over targets, nuclei per mm² of "
            "ring area; target nuclei themselves not counted). Figure: context_transplant_seams_density.pdf."
        ),
        "",
        "## 1b. Seam spacing (NN distance within 20 µm of the seam)",
        "",
        an.md_table(spacing.round(4).fillna("")),
        "",
        "## 1c. Inner-seam gap (per target: median distance of its nuclei to the nearest non-target nucleus)",
        "",
        an.md_table(gaps.round(3).fillna("")),
        "",
        "## 2. Identity check (R = 200 µm, proposed model, seed 0)",
        "",
        an.md_table(ident.round(5)),
        "",
        "## 3. Clearance sensitivity (R = 200 µm, proposed model, three seeds)",
        "",
        an.md_table(clear.round(4)),
        "",
        "## 4. Density matching (optional)",
        "",
        str(sc.get("density_matching_note", "Not run.")),
        "",
        "## Runs and code",
        "",
        f"- Transplant run {tr}; receptive-field run {config.ct.rf_run}; evaluation runs of the "
        "proposed model: " + ", ".join(config.ct.models.main.eval_runs) + ".",
        f"- Code: {git_info(*cs.CODE)['code_commit']}.",
    ]
    return "\n".join(L)


def log_run(config: DictConfig, res: Path) -> None:
    sc = config.seams
    hashes = dict(ct_mod.code_hashes())
    with mlflow.start_run(
        experiment_id=str(config.metadata.experiment_id),
        run_name=str(sc.run_name),
        tags={
            "study": "context_transplant_seams",
            "role": "post_hoc",
            "post_hoc": "true",
            "mlflow.note.content": str(sc.run_description),
            **({"transplant_run": str(sc.transplant_run)} if sc.transplant_run else {}),
            **git_info(*cs.CODE),
        },
    ) as run:
        mlflow.log_params(
            {
                "post_hoc": True,
                "split": "test",
                "evaluation_commit": str(config.ct.commit),
                "radius_um": float(sc.radius_um),
                "d_min_factors": ",".join(f"{float(f):g}" for f in sc.d_min_factors),
                "bootstrap_seed": int(config.bootstrap.resamples_seed),
                "transplant_run": str(sc.transplant_run),
            }
        )
        for f in cs.CODE:
            if (ct_mod.REPO / f).exists():
                mlflow.log_artifact(str(ct_mod.REPO / f), "code")
        (res / "code_sha256.json").write_text(json.dumps(hashes, indent=1))
        mlflow.log_artifacts(str(res), "results")
        (res / "mlflow_run.txt").write_text(run.info.run_id)
        print(f"MLflow run {run.info.run_id}")
