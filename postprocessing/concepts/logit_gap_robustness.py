# ruff: noqa: RUF001  (mathematical symbols in text are intended)
"""Two robustness checks of the small-foci logit-gap decomposition (POST HOC, exploratory).

Follow-up to C1 of ``postprocessing.concepts.logit_gap_concepts`` (MLflow run 1d300fde, refit_primary/), whose
data, groups, terms and slide resamples are reused unchanged. C1 is reproduced first; the analysis
stops if a checked number differs.

Task 1: the decomposition on the slides that hold both a small focus (< 0.003 mm²) and a 1-3 mm²
focus, pooled over nuclei as C1 and slide-paired (the mean over slides of the within-slide
differences, every slide weighted equally); all carcinoma nuclei and within Gleason pattern 3 and 4.
Task 2: RMSE and mean absolute error of ẑ against z on small-focus, large-focus and all test nuclei,
and the share of nuclei whose z and ẑ lie on different sides of the validation Youden threshold of ẑ.

Definitions are in ``configs/postprocessing/concepts/logit_gap_robustness.yaml``. Aggregates only.
"""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import hydra
import numpy as np
import pandas as pd
from mlflow.artifacts import download_artifacts
from numpy.typing import NDArray
from omegaconf import DictConfig
from rationai.mlkit import autolog, with_cli_args
from rationai.mlkit.lightning.loggers import MLFlowLogger

import postprocessing.comparisons.disagreement_groups as dg
import postprocessing.concepts.logit_gap_concepts as lg
from postprocessing.common import code_commit
from postprocessing.error_analysis.patient_score_quantiles_mmci import youden_threshold
from postprocessing.foci.foci_radboud import preflight


CODE = (
    "postprocessing/concepts/logit_gap_robustness.py",
    "configs/postprocessing/concepts/logit_gap_robustness.yaml",
    "postprocessing/concepts/logit_gap_concepts.py",
    "configs/postprocessing/concepts/logit_gap_concepts.yaml",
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
    stored = pd.read_csv(download_artifacts(r.c1_table)).query(
        "stratum == 'all carcinoma'"
    )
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


@with_cli_args(["+postprocessing=concepts/logit_gap_robustness"])
@hydra.main(
    config_path="../../configs", config_name="postprocessing", version_base=None
)
@autolog
def main(config: DictConfig, logger: MLFlowLogger) -> None:
    logger.experiment.set_tag(logger.run_id, "code_commit", code_commit(*CODE))
    g = config.gap
    assert g.version == "refit"
    lg.NEG, lg.POS = list(g.negative), list(g.positive)
    d = lg.load_data(config, "refit")
    boot = dg.Bootstrap(config, d["slide"], d["n_slides"])
    sums = lg.Sums(boot, d["slide"], d["n_slides"])
    gap, act, sizes, c1 = task1(config, d, sums, boot)
    t2, info2 = task2(config, d, sums, boot)
    checks = {"c1": c1, "task2": info2, "data": d["checks"]}
    with TemporaryDirectory() as tmp:
        out = Path(tmp)
        for name, df in (
            ("task1_decomposition.csv", gap),
            ("task1_active_shares.csv", act),
            ("task1_groups.csv", sizes),
            ("task2_faithfulness.csv", t2),
        ):
            df.to_csv(out / name, index=False)
        (out / "checks.json").write_text(json.dumps(checks, indent=1, default=float))
        preflight(out, {config.gleason.run})
        logger.log_artifacts(tmp)


if __name__ == "__main__":
    main()
