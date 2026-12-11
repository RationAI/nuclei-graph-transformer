# ruff: noqa: RUF001  (typographic minus in the text)
"""thesis_numbers.md for the context transplants, from the logged result tables only.

Reads the CSVs logged in the transplant run (d15c9a9e, ``<out>/main/results``) and the addendum
run (91955db8, ``<out>/seams/results``); no new computation beyond arithmetic on logged numbers
(marked where an interval is not available). Intervals: the runs' stratified slide resamples
(seed 20261108, B = 2000, 95 % percentile).
"""

import json
from pathlib import Path

import pandas as pd


RADII = (25.0, 50.0, 100.0, 200.0, 450.0)
TARGET = {"F": "small focus", "P": "tumour piece"}


def ci(r, k: str, fmt: str = "+.3f", scale: float = 1.0) -> str:
    return f"{r[k] * scale:{fmt}} [{r[f'{k}_lo'] * scale:{fmt}}, {r[f'{k}_hi'] * scale:{fmt}}]"


def md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    out += [
        "| " + " | ".join(str(v) for v in row) + " |"
        for row in df.itertuples(index=False)
    ]
    return "\n".join(out)


def build(main: Path, seams: Path, main_run: str, seams_run: str) -> str:
    sc = pd.read_csv(main / "scores.csv")
    eff = pd.read_csv(main / "content_effects.csv")
    gap = pd.read_csv(main / "gap_closure.csv")
    checks = json.loads((main / "checks.json").read_text())
    s2 = pd.read_csv(seams / "sham_s2.csv")
    clear = pd.read_csv(seams / "clearance_table.csv")
    dens = pd.read_csv(seams / "density_matching.csv")
    gaps = pd.read_csv(seams / "seams_inner_gap.csv")
    m = sc[sc["model"] == "main"]

    L = [
        "# Context transplants: numbers for the thesis (POST HOC)",
        "",
        (
            f"From the logged tables of the transplant run {main_run} and the addendum run {seams_run} "
            "(experiment 37). PANDA Radboud test, 4,621 small foci (662 slides) and their tumour pieces "
            "(118 slides). Proposed model (shape, k-NN, RoVE), three seeds, seed-mean logits, mean "
            "validation threshold. Intervals: stratified slide resamples (seed 20261108, B = 2000, 95 % "
            "percentile). Δ median logit: median over units of the unit's median paired Δ."
        ),
        "",
        "## (a) Focus / piece nuclei by condition and R",
        "",
    ]
    rows = []
    for tgt, label in TARGET.items():
        u = m[(m["target"] == label) & (m["condition"] == "none")].iloc[0]
        rows.append(
            {
                "target": label,
                "condition": "unmodified",
                "R (µm)": "–",
                "median logit": ci(u, "median_logit"),
                "recall (%)": ci(u, "recall", ".1f", 100),
            }
        )
        for R in RADII:
            for cond in ("T1", "S1") if tgt == "F" else ("T2", "S2"):
                r = m[
                    (m["target"] == label) & (m["condition"] == cond) & (m["R_um"] == R)
                ].iloc[0]
                rows.append(
                    {
                        "target": label,
                        "condition": cond,
                        "R (µm)": f"{R:g}",
                        "median logit": ci(r, "median_logit"),
                        "recall (%)": ci(r, "recall", ".1f", 100),
                    }
                )
    L += [md(pd.DataFrame(rows)), ""]
    rows = []
    e = eff[eff["model"] == "main"]
    for R in RADII:
        for contrast in ("T1 - S1", "T2 - S2"):
            r = e[(e["R_um"] == R) & (e["contrast"] == contrast)].iloc[0]
            rows.append(
                {
                    "contrast": contrast.replace("-", "−"),
                    "R (µm)": f"{R:g}",
                    "Δ median logit (paired)": ci(r, "dmedian_logit"),
                    "difference of median logits": ci(r, "median_logit_diff"),
                    "Δ recall (pp)": ci(r, "drecall", "+.1f", 100),
                }
            )
    L += ["Content effects:", "", md(pd.DataFrame(rows)), ""]

    # (b)
    f0 = m[(m["target"] == "small focus") & (m["condition"] == "none")].iloc[0]
    p0 = m[(m["target"] == "tumour piece") & (m["condition"] == "none")].iloc[0]
    g = gap[gap["model"] == "main"].set_index("R_um")
    rec_gap = p0["recall"] - f0["recall"]
    L += [
        "## (b) Baseline gap and its closure",
        "",
        f"- Gap (unmodified pieces − unmodified small foci), median logit: {ci(g.iloc[0], 'gap')}.",
        (
            f"- Gap in recall: {100 * rec_gap:+.1f} pp ({100 * p0['recall']:.1f} % − "
            f"{100 * f0['recall']:.1f} %; no interval for the recall gap was logged)."
        ),
        "",
    ]
    rows = []
    for R in (200.0, 450.0):
        r = g.loc[R]
        t1 = m[
            (m["target"] == "small focus") & (m["condition"] == "T1") & (m["R_um"] == R)
        ].iloc[0]
        t2 = m[
            (m["target"] == "tumour piece")
            & (m["condition"] == "T2")
            & (m["R_um"] == R)
        ].iloc[0]
        rows.append(
            {
                "R (µm)": f"{R:g}",
                "median logit: T1 closed (%)": ci(r, "T1_closed", ".1f", 100),
                "T1 − S1 net of sham (%)": ci(r, "T1_minus_S1_closed", ".1f", 100),
                "median logit: T2 opened (%)": ci(r, "T2_opened", ".1f", 100),
                "S2 − T2 net of sham (%)": ci(r, "S2_minus_T2_opened", ".1f", 100),
                "recall: T1 closed (%)": f"{100 * (t1['recall'] - f0['recall']) / rec_gap:.1f}",
                "recall: T2 opened (%)": f"{100 * (p0['recall'] - t2['recall']) / rec_gap:.1f}",
            }
        )
    L += [
        md(pd.DataFrame(rows)),
        "",
        "Recall shares: arithmetic on the logged recalls (no interval logged).",
        "",
    ]

    # (c)
    k = eff[eff["model"] == "knn"]
    rows = []
    for R in (200.0, 450.0):
        for contrast in ("T1 - S1", "T2 - S2"):
            r = k[(k["R_um"] == R) & (k["contrast"] == contrast)].iloc[0]
            rows.append(
                {
                    "contrast": contrast.replace("-", "−"),
                    "R (µm)": f"{R:g}",
                    "Δ median logit": ci(r, "dmedian_logit"),
                    "Δ recall (pp)": ci(r, "drecall", "+.1f", 100),
                }
            )
    sp = checks["self_pipeline"]
    L += [
        "## (c) k-NN without positions (H3) and the self-only check",
        "",
        md(pd.DataFrame(rows)),
        "",
        (
            f"Self-only check: max |Δ logit| of the target nuclei over all transplants = "
            f"{sp['seed_mean_max_abs_dlogit']:g} (every seed: "
            f"{max(sp[f'self_{s}_max_abs_dlogit'] for s in range(3)):g}; "
            f"{sp['target_nuclei_compared']:,} nucleus-crops; tolerance {sp['tolerance']:g})."
        ),
        "",
    ]

    # (d)
    rows = [
        {
            "R (µm)": f"{r['R_um']:g}",
            "Δ median logit": ci(r, "dmedian_logit"),
            "Δ recall (pp)": ci(r, "drecall", "+.2f", 100),
            "within ±0.25 incl. interval": bool(r["within_0.25_incl_interval"]),
        }
        for _, r in s2.iterrows()
    ]
    L += ["## (d) S2 against the unmodified crop", "", md(pd.DataFrame(rows)), ""]

    # (e)
    def eff_rows(df: pd.DataFrame, extra: list[str]) -> pd.DataFrame:
        out = []
        for _, r in df.iterrows():
            row = {"variant": r["variant"]}
            for c in extra:
                row[c] = r[c] if pd.notna(r[c]) else ""
            for contrast in ("T1-S1", "T2-S2"):
                cc = contrast.replace("-", " − ")
                row[f"{cc} Δ median logit"] = ci(r, f"{contrast}_dmedian_logit")
                row[f"{cc} diff. of median logits"] = ci(
                    r, f"{contrast}_median_logit_diff"
                )
                row[f"{cc} Δ recall (pp)"] = ci(r, f"{contrast}_drecall", "+.1f", 100)
            row["S2 Δ median logit"] = ci(r, "S2_dmedian_logit")
            row["S2 Δ recall (pp)"] = ci(r, "S2_drecall", "+.2f", 100)
            row["intercept (logit)"] = ci(r, "dlogit_intercept")
            row["slope (logit)"] = ci(r, "dlogit_slope", "+.2f")
            row["intercept (recall, pp)"] = ci(r, "drecall_intercept", "+.1f", 100)
            row["slope (recall, pp)"] = ci(r, "drecall_slope", "+.1f", 100)
            row["inner gap T1/S1/T2/S2 (µm)"] = "/".join(
                f"{r[f'inner_gap_{c}_median_um']:.1f}" for c in ("T1", "S1", "T2", "S2")
            )
            row["passed"] = "" if pd.isna(r["passed"]) else bool(r["passed"])
            out.append(row)
        return pd.DataFrame(out)

    L += [
        "## (e) Clearance sensitivity and density matching (R = 200 µm)",
        "",
        (
            "Clearance: the transplant run (0.8 × median NN, the reference intervals) and fixed "
            "clearances 7, 10, 13, 16 µm (POST HOC deviation from 0.5 / 0.8 / 1.2 × median NN, "
            "calibrated on geometry). Passed: same sign as, and inside the interval of, the "
            "transplant run in all three measures of both contrasts."
        ),
        "",
        md(eff_rows(clear, [])),
        "",
        (
            "Density matching (clearance 10 µm; donors denser than the removed context thinned to the "
            "removed count, units with a sparser donor rejected):"
        ),
        "",
        md(eff_rows(dens, ["units_F", "units_P"])),
        "",
    ]

    # (f)
    nat = gaps[gaps["condition"] == "none"].set_index("target")
    t = gaps[
        (gaps["condition"].isin(["T1", "S1", "T2", "S2"])) & (gaps["R_um"] == 200.0)
    ]
    c13 = clear[clear["variant"] == "fixed clearance 13 um"].iloc[0]
    rows = [
        {
            "condition": r["condition"],
            "target": r["target"],
            "main clearance (0.8 × median NN): median [IQR] (µm)": f"{r['gap_median_um']:.1f} [{r['gap_q25']:.1f}, {r['gap_q75']:.1f}]",
            "paired Δ vs native (µm)": f"{r['paired_diff_median_um']:+.2f} [{r['paired_diff_lo']:+.2f}, {r['paired_diff_hi']:+.2f}]",
            "13 µm clearance: median (µm)": f"{c13[f'inner_gap_{r["condition"]}_median_um']:.1f}",
        }
        for _, r in t.iterrows()
    ]
    L += [
        "## (f) Inner-seam gap (median distance from the target nuclei to the nearest other nucleus)",
        "",
        (
            f"- Native: small foci {nat.loc['F', 'gap_median_um']:.1f} µm "
            f"[{nat.loc['F', 'gap_q25']:.1f}, {nat.loc['F', 'gap_q75']:.1f}]; tumour pieces "
            f"{nat.loc['P', 'gap_median_um']:.1f} µm [{nat.loc['P', 'gap_q25']:.1f}, "
            f"{nat.loc['P', 'gap_q75']:.1f}] (median [IQR] over units). Main clearance: median d_min "
            f"{nat.loc['F', 'd_min_median_um']:.2f} µm (foci), {nat.loc['P', 'd_min_median_um']:.2f} µm "
            "(pieces). The gap does not depend on R."
        ),
        "",
        md(pd.DataFrame(rows)),
        "",
        "## (g) Figures as logged",
        "",
        f"- Main transplant figure: run {main_run}, `results/context_transplant.pdf` (and .png).",
        (
            f"- Density-profile figure (appendix): run {seams_run}, "
            "`results/context_transplant_seams_density.pdf` (and .png)."
        ),
        "",
        "## (h) Concept readout on the transplants",
        "",
        (
            "Not run: no run in experiment 37 reads concepts out on the transplants, and "
            "prompt_transplant_concepts.md is not on this machine (experiment 97, on the other cluster, "
            "was not checked from here)."
        ),
        "",
    ]
    return "\n".join(L)
