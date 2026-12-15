# ruff: noqa: RUF001  (mathematical symbols in text are intended)
"""Two robustness checks of the small-foci logit-gap decomposition (POST HOC, exploratory).

Follow-up to C1 of ``postprocessing.logit_gap_concepts`` (MLflow run 1d300fde, refit_primary/), whose
data, groups, terms and slide resamples are reused unchanged. C1 is reproduced first; the analysis
stops if a checked number differs.

Task 1: the decomposition on the slides that hold both a small focus (< 0.003 mm²) and a 1-3 mm²
focus, pooled over nuclei as C1 and slide-paired (the mean over slides of the within-slide
differences, every slide weighted equally); all carcinoma nuclei and within Gleason pattern 3 and 4.
Task 2: RMSE and mean absolute error of ẑ against z on small-focus, large-focus and all test nuclei,
and the share of nuclei whose z and ẑ lie on different sides of the validation Youden threshold of ẑ.

Definitions are in ``configs/postprocessing/logit_gap_robustness.yaml``. Aggregates only.
"""

import json
from pathlib import Path

import hydra
import mlflow
import numpy as np
import pandas as pd
from numpy.typing import NDArray
from omegaconf import DictConfig, OmegaConf
from rationai.mlkit import with_cli_args

import postprocessing.disagreement_groups as dg
import postprocessing.logit_gap_concepts as lg
from postprocessing.foci_radboud import preflight
from postprocessing.patient_score_quantiles_mmci import youden_threshold
from postprocessing.tile.bootstrap_pixel_vs_nuclei import git_info


REPO = Path(__file__).parents[1]
CODE = (
    "postprocessing/logit_gap_robustness.py",
    "configs/postprocessing/logit_gap_robustness.yaml",
    "postprocessing/logit_gap_concepts.py",
    "configs/postprocessing/logit_gap_concepts.yaml",
)
GAP = "logit z (gap)"
ALL, SUBSET = "all slides (C1)", "slides with both"
POOLED, PAIRED = "pooled over nuclei", "slide-paired"


def check_c1(config: DictConfig, gap: pd.DataFrame) -> dict:
    """C1 over all carcinoma nuclei: the stated numbers at 3 decimals, the stored table in full."""
    r = config.robustness
    got = gap.set_index("term")
    rows, bad = {}, []
    for term, expected in r.expected_c1.items():
        v = float(got.loc[term, "diff_small_minus_large"])
        rows[term] = {"expected": float(expected), "value": v}
        if abs(round(v, 3) - float(expected)) > 1e-9:
            bad.append(term)
    print("CHECK FIRST", json.dumps(rows, indent=1), flush=True)
    if bad:
        raise SystemExit(f"C1 is not reproduced for {bad}: stopped")
    stored = pd.read_csv(str(r.c1_table)).query("stratum == 'all carcinoma'")
    stored = stored.set_index("term")
    assert list(stored.index) == list(got.index)
    cols = ["mean_small", "mean_large", "diff_small_minus_large", "ci_lo", "ci_hi"]
    diff = float(np.abs(stored[cols].to_numpy() - got[cols].to_numpy()).max())
    assert diff < 1e-9, diff
    return {"numbers": rows, "max_abs_diff_vs_stored_c1_table_incl_intervals": diff}


def per_slide(sums: lg.Sums, d: dict, mask: NDArray) -> tuple[NDArray, NDArray]:
    """Nuclei per slide and the per-slide sums of z, ẑ and every term."""
    vals = np.column_stack([d["z"], d["z_hat"], d["terms"]])
    return sums.count(mask), sums.sum(mask, vals)


def rows_of(
    boot: dg.Bootstrap, names: list[str], pt: NDArray, reps: NDArray, key: dict
) -> list[dict]:
    """Δ and share of the gap per term, each with its interval (same resamples)."""
    out = []
    for j, name in enumerate(names):
        lo, hi = lg.ci(boot, reps[:, j])
        share = reps[:, j] / reps[:, 0] * 100
        slo, shi = lg.ci(boot, share)
        out.append(
            key
            | {
                "term": name,
                "diff_small_minus_large": float(pt[j]),
                "ci_lo": lo,
                "ci_hi": hi,
                "share_of_gap_pct": float(pt[j] / pt[0] * 100),
                "share_ci_lo": slo,
                "share_ci_hi": shi,
            }
        )
    return out


def task1(
    config: DictConfig, d: dict, sums: lg.Sums, boot: dg.Bootstrap
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    small, large = d["groups"]["small"], d["groups"]["large"]
    names = [GAP, "reconstructed logit z_hat", *d["term_names"]]
    gap, act, sizes = [], [], []
    check: dict = {}

    def pooled(s: NDArray, l_: NDArray, stratum: str, slides: str) -> None:
        rows, act_rows, info = lg.gap_rows(d, sums, boot, s, l_, stratum)
        (n_s, v_s), (n_l, v_l) = per_slide(sums, d, s), per_slide(sums, d, l_)
        pt = lg.point(v_s, n_s) - lg.point(v_l, n_l)
        reps = sums.rep(v_s, n_s) - sums.rep(v_l, n_l)
        key = {"stratum": stratum, "slides": slides, "version": POOLED}
        new = rows_of(boot, names, pt, reps, key)
        c1 = {r["term"]: r for r in rows}
        for r in new:  # the same numbers as C1's own function
            o = c1[r["term"]]
            for k in ("diff_small_minus_large", "ci_lo", "ci_hi", "share_of_gap_pct"):
                assert abs(r[k] - o[k]) < 1e-9, (r["term"], k)
            r |= {k: float(o[k]) for k in ("mean_small", "mean_large")}
        gap.extend(new)
        act.extend({"slides": slides, **r} for r in act_rows)
        sizes.append(
            {"stratum": stratum, "slides": slides}
            | {k: v for k, v in info.items() if k.startswith("n_")}
        )
        if not check:
            check.update(check_c1(config, pd.DataFrame(rows)))

    pooled(small, large, "all carcinoma", ALL)
    strata = [("all carcinoma", np.ones(len(d["y"]), bool))] + [
        (f"Gleason pattern {p}", d["pattern"] == p) for p in config.gap.grades
    ]
    for stratum, m in strata:
        s, l_ = small & m, large & m
        both = (sums.count(s) > 0) & (sums.count(l_) > 0)
        n_both = int(both.sum())
        if n_both < int(config.robustness.min_slides):
            sizes.append({"stratum": stratum, "slides": SUBSET, "n_slides": n_both})
            print(f"{stratum}: {n_both} slides, skipped", flush=True)
            continue
        if stratum != "all carcinoma":  # reference: the stratum on all slides (C1)
            pooled(s, l_, stratum, ALL)
        keep = both[d["slide"]]
        s, l_ = s & keep, l_ & keep
        pooled(s, l_, stratum, SUBSET)
        (n_s, v_s), (n_l, v_l) = per_slide(sums, d, s), per_slide(sums, d, l_)
        assert ((n_s > 0) == both).all() and ((n_l > 0) == both).all()

        # slide-paired: within-slide differences of means, slides weighted equally
        within = np.zeros_like(v_s)
        within[both] = v_s[both] / n_s[both, None] - v_l[both] / n_l[both, None]
        assert np.abs(within[:, 0] - within[:, 2:].sum(1)).max() < 1e-9
        one = both.astype(np.float64)
        pt, reps = lg.point(within, one), sums.rep(within, one)
        assert np.isfinite(reps).all()
        assert np.abs(reps[:, 0] - reps[:, 2:].sum(1)).max() < 1e-9
        new = rows_of(
            boot,
            names,
            pt,
            reps,
            {"stratum": stratum, "slides": SUBSET, "version": PAIRED},
        )
        for j, r in enumerate(new):
            r["slides_negative_pct"] = float((within[both, j] < 0).mean() * 100)
        gap.extend(new)
        sizes[-1] |= {
            "n_slides": n_both,
            "median_nuclei_per_slide_small": float(np.median(n_s[both])),
            "median_nuclei_per_slide_large": float(np.median(n_l[both])),
            "slides_with_fewer_than_20_small_nuclei": int((n_s[both] < 20).sum()),
        }
        print(f"Task 1 {stratum}: done", flush=True)
    return pd.DataFrame(gap), pd.DataFrame(act), pd.DataFrame(sizes), check


def threshold(config: DictConfig) -> float:
    """Validation Youden threshold of the refitted ẑ, as the readout ablation (C3)."""
    y = np.load(lg.out_dir(config, "cache") / "validation.npz")["y"]
    z_hat, _ = lg.validation_z_hat_refit(config, len(y))
    t, _ = youden_threshold(y, z_hat)
    assert round(t, 3) == float(config.robustness.expected_threshold), t
    return float(t)


def task2(
    config: DictConfig, d: dict, sums: lg.Sums, boot: dg.Bootstrap
) -> tuple[pd.DataFrame, dict]:
    t = threshold(config)
    z, z_hat = d["z"], d["z_hat"]
    r = z - z_hat
    up, up_hat = z >= t, z_hat >= t
    near = float(config.robustness.near_threshold)
    cols = {  # metric -> (per-nucleus value, transform of its mean)
        "rmse": (r**2, np.sqrt),
        "mean_abs_error": (np.abs(r), None),
        "mean_error": (r, None),
        "sides_differ_pct": (100.0 * (up != up_hat), None),
        "z_above_zhat_below_pct": (100.0 * (up & ~up_hat), None),
        "z_below_zhat_above_pct": (100.0 * (~up & up_hat), None),
        "z_near_threshold_pct": (100.0 * (np.abs(z - t) < near), None),
    }
    vals = np.column_stack([v for v, _ in cols.values()])
    groups = {
        "small foci": d["groups"]["small"],
        "large foci": d["groups"]["large"],
        "all test nuclei": np.ones(len(z), bool),
    }
    stats, rows = {}, []
    for name, m in groups.items():
        n, s = sums.count(m), sums.sum(m, vals)
        pt, reps = lg.point(s, n), sums.rep(s, n)
        for j, (_, fn) in enumerate(cols.values()):
            if fn is not None:
                pt[j], reps[:, j] = fn(pt[j]), fn(reps[:, j])
        stats[name] = (pt, reps)
        size = {"n_nuclei": int(m.sum()), "n_slides": int((n > 0).sum())}
        rows.append((name, size, pt, reps))
    (p_s, r_s), (p_l, r_l) = stats["small foci"], stats["large foci"]
    rows.append(("small − large", {}, p_s - p_l, r_s - r_l))
    out = []
    for name, size, pt, reps in rows:
        for j, metric in enumerate(cols):
            lo, hi = lg.ci(boot, reps[:, j])
            out.append(
                {"group": name, **size, "metric": metric}
                | {"value": float(pt[j]), "ci_lo": lo, "ci_hi": hi}
            )
    # the RMSE over all test nuclei as the refit run reported it (its FE = RMSE(z, ẑ))
    ref = pd.read_csv(str(config.robustness.refit_metrics))
    ref = ref[(ref.variant == "sae_l1_nnls_refit") & (ref.split == "test")]
    fe = float(ref.FE.iloc[0])
    diff = abs(float(stats["all test nuclei"][0][0]) - fe)
    assert diff < 1e-5, (stats["all test nuclei"][0][0], fe)
    return pd.DataFrame(out), {
        "threshold_z_hat_validation_youden": t,
        "rmse_all_vs_refit_run_FE_abs_diff": diff,
        "sd_z": {k: float(z[m].std()) for k, m in groups.items()},
        "mean_z": {k: float(z[m].mean()) for k, m in groups.items()},
    }


# --------------------------------------------------------------------------
# report
# --------------------------------------------------------------------------


def summary(gap: pd.DataFrame, sizes: pd.DataFrame, t2: pd.DataFrame) -> list[str]:
    """The main numbers in two lines, filled from the tables."""
    g = gap[gap.stratum == "all carcinoma"].set_index(["slides", "version", "term"])
    sz = sizes[(sizes.stratum == "all carcinoma") & (sizes.slides == SUBSET)].iloc[0]

    def delta(slides: str, version: str) -> str:
        q = g.loc[(slides, version, GAP)]
        return lg.fi(q.diff_small_minus_large, q.ci_lo, q.ci_hi)

    shares = ", ".join(
        f"{t} {g.loc[(SUBSET, PAIRED, t)].share_of_gap_pct:.0f}% "
        f"({g.loc[(ALL, POOLED, t)].share_of_gap_pct:.0f}%)"
        for t in ("A", "B", "F", lg.UNSTABLE, lg.RESID)
    )
    e = t2.set_index(["group", "metric"]).value
    s, l_ = "small foci", "large foci"
    return [
        (
            f"- Task 1: on the {int(sz.n_slides)} slides with both, the gap is "
            f"{delta(SUBSET, POOLED)} pooled and {delta(SUBSET, PAIRED)} slide-paired; over all slides "
            f"(C1) it is {delta(ALL, POOLED)}. Shares of the gap, slide-paired (C1): {shares}."
        ),
        (
            f"- Task 2: RMSE of ẑ {e[s, 'rmse']:.3f} on small foci, {e[l_, 'rmse']:.3f} on large foci, "
            f"{e['all test nuclei', 'rmse']:.3f} on all test nuclei. z and ẑ lie on different sides of the "
            f"threshold for {e[s, 'sides_differ_pct']:.1f}% of the small-focus and "
            f"{e[l_, 'sides_differ_pct']:.1f}% of the large-focus nuclei; "
            f"{e[s, 'z_near_threshold_pct']:.0f}% and {e[l_, 'z_near_threshold_pct']:.0f}% of them have a "
            "logit z within 1 of the threshold."
        ),
    ]


def report(config: DictConfig, run_id: str, commit: str, res: dict) -> str:
    g, r = config.gap, config.robustness
    gap, act, sizes, t2 = res["gap"], res["act"], res["sizes"], res["t2"]
    c = res["checks"]
    L = [
        "# Two robustness checks of the small-foci logit-gap decomposition — POST HOC, EXPLORATORY",
        "",
        (
            "Not pre-registered. No training, no forward pass, no new autoencoder; intervals are not "
            "adjusted for multiplicity and no test is made. PANDA Radboud test set."
        ),
        "",
        f"- MLflow run: {run_id}. Code commit: {commit}.",
        (
            f"- Follows C1 of run {g.logged_run} (refit_primary/; Table tab:app-foci-concepts), data, "
            f"groups and terms unchanged: model {g.model_run}, SAE training {g.sae_training_run}, "
            f"refitted magnitudes {g.refit_run}; φ_ij = κ̃_ij wᵀu_j, ẑ_i = b_0 + Σ_j φ_ij, r_i = z_i − ẑ_i."
        ),
        "- Small foci: closed area < 0.003 mm²; large foci: 1–3 mm²; both with at least 5 carcinoma nuclei.",
        (
            "- Intervals: 95% percentile, slide bootstrap (the shared stratified resamples, seed 20261108, "
            "B = 2,000), the same resamples for every term and group."
        ),
        "",
        "## Summary",
        "",
        *summary(gap, sizes, t2),
        "",
        "## Check first: C1 over all carcinoma nuclei",
        "",
        lg.md(
            pd.DataFrame(
                [
                    {
                        "term": k,
                        "expected": f"{v['expected']:+.3f}",
                        "reproduced": f"{v['value']:+.3f}",
                    }
                    for k, v in c["c1"]["numbers"].items()
                ]
            )
        ),
        "",
        (
            "All match. Every mean, difference and interval of the stored C1 table is reproduced to "
            f"{c['c1']['max_abs_diff_vs_stored_c1_table_incl_intervals']:.0e}."
        ),
        "",
        "## Task 1. Within-slide decomposition",
        "",
        (
            "Slides with both: the test slides with at least one small focus and at least one 1–3 mm² "
            "focus (within a Gleason pattern: with small-focus nuclei and large-focus nuclei of that "
            "pattern; a focus counts in a pattern if at least one of its nuclei has it). Pooled: means over nuclei, as C1. Slide-paired: per slide, the mean over its "
            "small-focus nuclei minus the mean over its large-focus nuclei; then the mean over slides, "
            "each weighted equally. In the pooled version slides still contribute unequally to the two "
            "sides; the slide-paired version compares each slide only with itself."
        ),
        "",
    ]
    for stratum in sizes.stratum.unique():
        sz = sizes[sizes.stratum == stratum].set_index("slides")
        L += [f"### {stratum}", ""]
        sub = gap[gap.stratum == stratum]
        both = sz.loc[SUBSET]
        if not (sub.slides == SUBSET).any():
            L += [
                f"Only {int(both.n_slides)} slides hold both (fewer than {r.min_slides}): not analysed.",
                "",
            ]
            continue
        L += [
            (
                f"{int(both.n_slides)} slides with both. Small foci: {int(both.n_nuclei_small):,} nuclei / "
                f"{int(both.n_foci_small):,} foci; large foci: {int(both.n_nuclei_large):,} nuclei / "
                f"{int(both.n_foci_large):,} foci. Median nuclei per slide: "
                f"{both.median_nuclei_per_slide_small:,.0f} / {both.median_nuclei_per_slide_large:,.0f}; "
                f"{int(both.slides_with_fewer_than_20_small_nuclei)} slides have fewer than 20 small-focus nuclei. "
                f"(All slides, C1: small {int(sz.loc[ALL].n_nuclei_small):,} nuclei / "
                f"{int(sz.loc[ALL].n_foci_small):,} foci / {int(sz.loc[ALL].n_slides_small)} slides; large "
                f"{int(sz.loc[ALL].n_nuclei_large):,} / {int(sz.loc[ALL].n_foci_large):,} / "
                f"{int(sz.loc[ALL].n_slides_large)}.)"
            ),
            "",
        ]
        tab = {}
        for key, (slides, version) in {
            "all slides (C1)": (ALL, POOLED),
            "slides with both, pooled": (SUBSET, POOLED),
            "slides with both, slide-paired": (SUBSET, PAIRED),
        }.items():
            x = sub[(sub.slides == slides) & (sub.version == version)]
            tab.setdefault("term", x.term.tolist())
            tab[key + ": Δ"] = [
                lg.fi(q.diff_small_minus_large, q.ci_lo, q.ci_hi)
                for q in x.itertuples()
            ]
            tab[key + ": share of gap (%)"] = [
                lg.fi(q.share_of_gap_pct, q.share_ci_lo, q.share_ci_hi, 1, sign=False)
                for q in x.itertuples()
            ]
        paired = sub[(sub.slides == SUBSET) & (sub.version == PAIRED)].set_index("term")
        L += [
            lg.md(pd.DataFrame(tab)),
            "",
            (
                f"The within-slide gap is negative in {paired.slides_negative_pct[GAP]:.1f}% of the "
                f"{int(both.n_slides)} slides."
            ),
            "",
        ]
        a = act[act.stratum == stratum]
        a_all, a_sub = (a[a.slides == s] for s in (ALL, SUBSET))
        L += [
            "Active shares (nuclei with κ̃ > 0), pooled over nuclei:",
            "",
            lg.md(
                pd.DataFrame(
                    {
                        "concept": a_sub.concept.tolist(),
                        "slides with both: small / large (%)": [
                            f"{q.active_small_pct:.1f} [{q.active_small_pct_lo:.1f}, {q.active_small_pct_hi:.1f}] / "
                            f"{q.active_large_pct:.1f} [{q.active_large_pct_lo:.1f}, {q.active_large_pct_hi:.1f}]"
                            for q in a_sub.itertuples()
                        ],
                        "small − large (pp)": [
                            lg.fi(
                                q.active_diff_pp,
                                q.active_diff_pp_lo,
                                q.active_diff_pp_hi,
                                1,
                            )
                            for q in a_sub.itertuples()
                        ],
                        "all slides (C1): small / large (%)": [
                            f"{q.active_small_pct:.1f} / {q.active_large_pct:.1f}"
                            for q in a_all.itertuples()
                        ],
                    }
                )
            ),
            "",
        ]
    k = c["task2"]
    t = k["threshold_z_hat_validation_youden"]
    piv = t2.set_index(["group", "metric"])

    def cell(group: str, metric: str, digits: int, sign: bool) -> str:
        q = piv.loc[(group, metric)]
        return lg.fi(q.value, q.ci_lo, q.ci_hi, digits, sign=sign)

    metrics = (
        ("rmse", "RMSE of ẑ", 3),
        ("mean_abs_error", "mean \\|z − ẑ\\|", 3),
        ("mean_error", "mean z − ẑ", 3),
        ("sides_differ_pct", "z and ẑ on different sides (%)", 1),
        ("z_above_zhat_below_pct", "z ≥ t, ẑ < t (%)", 1),
        ("z_below_zhat_above_pct", "z < t, ẑ ≥ t (%)", 1),
        ("z_near_threshold_pct", f"\\|z − t\\| < {r.near_threshold:g} (%)", 1),
    )
    groups = ("small foci", "large foci", "small − large", "all test nuclei")
    L += [
        "## Task 2. Per-nucleus faithfulness on the foci",
        "",
        "n: "
        + "; ".join(
            f"{x} {int(piv.loc[(x, 'rmse')].n_nuclei):,} nuclei / {int(piv.loc[(x, 'rmse')].n_slides)} slides"
            for x in groups
            if x != "small − large"
        )
        + f". Threshold t = {t:.4f} (validation Youden threshold of ẑ, as tab:app-foci-ablation), applied "
        "to both z and ẑ; positive if ≥ t.",
        "",
        lg.md(
            pd.DataFrame(
                [
                    {"metric": label}
                    | {x: cell(x, m, dig, x.startswith("small −")) for x in groups}
                    for m, label, dig in metrics
                ]
            )
        ),
        "",
        "The last three rows (the two directions and the nuclei near the threshold) and the mean error "
        "are descriptive additions. Mean (SD) of z: "
        + "; ".join(
            f"{x} {k['mean_z'][x]:+.3f} ({k['sd_z'][x]:.3f})" for x in k["sd_z"]
        )
        + ". The RMSE over all test nuclei equals the refit run's (its FE) to "
        f"{k['rmse_all_vs_refit_run_FE_abs_diff']:.0e}.",
        "",
    ]
    return "\n".join(L)


@with_cli_args(["+postprocessing=logit_gap_robustness"])
@hydra.main(config_path="../configs", config_name="postprocessing", version_base=None)
def main(config: DictConfig) -> None:
    OmegaConf.resolve(config)
    mlflow.set_tracking_uri(config.mlflow_tracking_uri)
    g, r = config.gap, config.robustness
    assert str(g.version) == "refit"
    lg.NEG, lg.POS = list(g.negative), list(g.positive)
    out = Path(r.out_dir) / "results"
    out.mkdir(parents=True, exist_ok=True)

    d = lg.load_data(config, "refit")
    boot = dg.Bootstrap(config, d["slide"], d["n_slides"])
    sums = lg.Sums(boot, d["slide"], d["n_slides"])
    gap, act, sizes, c1 = task1(config, d, sums, boot)
    t2, info2 = task2(config, d, sums, boot)
    checks = {"c1": c1, "task2": info2, "data": d["checks"]}
    res = {"gap": gap, "act": act, "sizes": sizes, "t2": t2, "checks": checks}
    for name, df in (
        ("task1_decomposition.csv", gap),
        ("task1_active_shares.csv", act),
        ("task1_groups.csv", sizes),
        ("task2_faithfulness.csv", t2),
    ):
        df.to_csv(out / name, index=False)
    (out / "checks.json").write_text(json.dumps(checks, indent=1, default=float))
    git = git_info(*CODE)
    allowed = {
        str(v) for v in (g.model_run, g.sae_training_run, g.refit_run, g.logged_run)
    } | {str(config.gleason.run)}

    def finish(run_id: str) -> None:
        (out / "report.md").write_text(report(config, run_id, git["code_commit"], res))
        preflight(out, allowed | {run_id})  # no slide ids (32-hex) in any output

    finish("(not logged)")
    if not bool(r.log_mlflow):
        print((out / "report.md").read_text())
        return
    assert "dirty" not in git["code_commit"], "commit the code first"
    with mlflow.start_run(
        experiment_id=config.mlflow_public_experiment_id,
        run_name=str(r.run_name),
        tags={
            "study": "logit_gap_robustness",
            "post_hoc": "true",
            "role": "post_hoc_exploratory",
            "c1_run": str(g.logged_run),
            "model_run": str(g.model_run),
            "sae_training_run": str(g.sae_training_run),
            "refit_run": str(g.refit_run),
            **git,
        },
    ) as run:
        finish(run.info.run_id)
        mlflow.log_params(
            {
                "post_hoc": True,
                "contribution_version": "refit",
                "small_max_mm2": float(g.small_max_mm2),
                "large_bin_mm2": str(g.large_bin),
                "min_slides": int(r.min_slides),
                "bootstrap_seed": 20261108,
                "threshold_z_hat": info2["threshold_z_hat_validation_youden"],
            }
        )
        mlflow.log_artifacts(str(out), "results")
        for f in CODE:
            mlflow.log_artifact(str(REPO / f), "code")
        print(f"MLflow run {run.info.run_id}")


if __name__ == "__main__":
    main()
