# ruff: noqa: RUF001, RUF002  (mathematical symbols in text are intended)
"""Two additions to thesis Appendix E (PANDA Radboud test; POST HOC, exploratory).

Task 1, the homophily analysis (``postprocessing.homophily_groups``, MLflow run 090758ee) with two
more groupings, its functions reused unchanged (predictions, thresholds, h and its bins, slide
resamples): Δ = k-NN − self-only by h bin for the carcinoma nuclei of small foci and for all other
carcinoma nuclei, with the paired difference of the two within each resample; and for the benign
nuclei by compartment. The pooled columns are rebuilt from the groups' counts and must equal the
run's.

Task 2, the small-foci interventions: the seed spread of the proposed model on test and every
difference in seed units, difference / (√2 × SD), as ``small_foci_radboud.wide_table`` with the SD
of ``small_foci_radboud.seed_spread``; from the tables logged by the test evaluations.

All definitions are in ``configs/postprocessing/appendix_e_additions.yaml``. Aggregates only.
"""

import json
import math
from pathlib import Path

import hydra
import mlflow
import numpy as np
import pandas as pd
from mlflow.tracking import MlflowClient
from numpy.typing import NDArray
from omegaconf import DictConfig, OmegaConf
from rationai.mlkit import with_cli_args

import postprocessing.disagreement_groups as dg
import postprocessing.homophily_groups as hg
import postprocessing.small_foci_radboud as w1
from postprocessing.foci_radboud import preflight
from postprocessing.tile.bootstrap_pixel_vs_nuclei import git_info


REPO = Path(__file__).parents[1]
CODE = (
    "postprocessing/appendix_e_additions.py",
    "configs/postprocessing/appendix_e_additions.yaml",
    "postprocessing/homophily_groups.py",
    "postprocessing/foci_export.py",
    "configs/postprocessing/homophily_groups.yaml",
    "postprocessing/small_foci_radboud.py",
    "configs/postprocessing/small_foci_radboud.yaml",
    *dg.SOURCES,
)


# --------------------------------------------------------------------------
# Task 1
# --------------------------------------------------------------------------


def group_row(
    boot: dg.Bootstrap, mask: NDArray, cx: NDArray, cy: NDArray
) -> tuple[dict, NDArray, NDArray, NDArray]:
    """Δ (pp) of one group as `dg.tables`, its resamples and its per-slide counts (net, n)."""
    n = boot.counts(mask)
    net = boot.counts(mask & cx & ~cy) - boot.counts(mask & cy & ~cx)
    reps = 100 * boot.ratio(net, n)
    lo, hi = boot.ci(reps)
    total = n.sum()
    row = {
        "n": int(total),
        "n_slides": int((n > 0).sum()),
        "knn_pct": 100 * (mask & cx).sum() / total,
        "self_pct": 100 * (mask & cy).sum() / total,
        "delta_pp": 100 * net.sum() / total,
        "ci_lo": lo,
        "ci_hi": hi,
        "resamples_undefined": int((~np.isfinite(reps)).sum()),
    }
    assert abs(row["delta_pp"] - (row["knn_pct"] - row["self_pct"])) < 1e-9
    return row, reps, net, n


def homophily_tables(config: DictConfig) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    ap = config.appendix_e
    data, ex = hg.test_data(config)
    cache = Path(config.hom.out_dir) / "cache"
    hom = dict(np.load(cache / "homophily_test.npz"))
    th = pd.read_csv(cache / "groups_run" / "thresholds.csv").set_index("configuration")
    t = th["threshold"]
    y = data["y"]
    carc, ben = y == 1, y == 0
    cx = (data["p_mean"]["knn"] >= t["knn"]) == carc
    cy = (data["p_mean"]["self"] >= t["self"]) == carc
    boot = dg.Bootstrap(config, data["slide"], len(data["slides"]))
    _, b = hg.h_bins(config, hom["lab1"], hom["same1"])
    assert (b >= 0).all(), "undefined h"
    labels = hg.bin_labels(config)
    bins = [(lab, b == j) for j, lab in enumerate(labels)]
    bins.append(("all", np.ones(len(y), bool)))

    small = carc & np.isin(ex["bin"], ex["small_bins"])
    groups = {
        "carcinoma": {"small foci": small, "other carcinoma": carc & ~small},
        "benign": {n: ben & (ex["cls"] == int(v)) for n, v in ap.compartments.items()},
    }
    known = np.isin(ex["cls"], [int(v) for v in ap.compartments.values()])
    groups["benign"]["neither"] = ben & ~known

    rows, diffs, checks = [], [], {}
    for cls, parts in groups.items():
        assert np.array_equal(
            np.sum(list(parts.values()), axis=0), (carc if cls == "carcinoma" else ben)
        ), f"{cls}: the groups do not partition the class"
        pooled = []
        for lab, in_bin in bins:
            got, net_sum, n_sum = {}, 0.0, 0.0
            for name, mask in parts.items():
                row, reps, net, n = group_row(boot, mask & in_bin, cx, cy)
                rows.append({"class": cls, "group": name, "h": lab, **row})
                got[name] = (row, reps)
                net_sum, n_sum = net_sum + net, n_sum + n
            reps = 100 * boot.ratio(net_sum, n_sum)
            lo, hi = boot.ci(reps)
            point = 100 * net_sum.sum() / n_sum.sum()
            pooled.append(point)
            rows.append(
                {
                    "class": cls,
                    "group": "pooled",
                    "h": lab,
                    "n": int(n_sum.sum()),
                    "n_slides": int((n_sum > 0).sum()),
                    "delta_pp": point,
                    "ci_lo": lo,
                    "ci_hi": hi,
                    "resamples_undefined": int((~np.isfinite(reps)).sum()),
                }
            )
            if cls == "carcinoma":
                (rs, ps), (ro, po) = got["small foci"], got["other carcinoma"]
                d = ps - po
                lo, hi = boot.ci(d)
                diffs.append(
                    {
                        "h": lab,
                        "difference_pp": rs["delta_pp"] - ro["delta_pp"],
                        "ci_lo": lo,
                        "ci_hi": hi,
                        "resamples_undefined": int((~np.isfinite(d)).sum()),
                    }
                )
        expected = [float(v) for v in ap[f"expected_{cls}"]]
        checks[f"{cls}_pooled_pp"] = pooled
        assert [f"{v:.1f}" for v in pooled] == [f"{v:.1f}" for v in expected], (
            f"{cls}: pooled {pooled}, expected {expected}"
        )
    table = pd.DataFrame(rows)
    # the same against the run's own table, at full precision (points and intervals)
    ref = pd.read_csv(Path(config.hom.out_dir) / "results" / "deltas.csv")
    ref = ref[ref["pair"] == "knn_vs_self"].set_index(["section", "group"])
    worst = 0.0
    for r in table[table["group"] == "pooled"].itertuples():
        cls = r[1]
        key = ("overall", f"all {cls}") if r.h == "all" else (f"h: {cls}", f"h {r.h}")
        g = ref.loc[key]
        assert int(g["n"]) == r.n, key
        for col in ("delta_pp", "ci_lo", "ci_hi"):
            worst = max(worst, abs(float(g[col]) - getattr(r, col)))
    assert worst < 1e-9, worst
    checks["pooled_max_abs_difference_from_run_pp"] = worst
    checks["carcinoma_small_foci"] = int(small.sum())
    checks["carcinoma_in_foci_below_5_nuclei_counted_as_other"] = int(
        (carc & (ex["bin"] < 0)).sum()
    )
    return table, pd.DataFrame(diffs), checks


# --------------------------------------------------------------------------
# Task 2
# --------------------------------------------------------------------------


def logged(config: DictConfig, wave: str, name: str) -> pd.DataFrame:
    """A table of a test evaluation run (downloaded to the work folder)."""
    tmp = Path(config.appendix_e.out_dir) / "cache" / wave
    tmp.mkdir(parents=True, exist_ok=True)
    path = tmp / "results" / name
    if not path.exists():
        run = str(config.appendix_e[f"{wave}_test_run"])
        MlflowClient().download_artifacts(run, f"results/{name}", str(tmp))
    return pd.read_csv(path)


def seed_tables(
    config: DictConfig,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    ap = config.appendix_e
    metrics = list(ap.metrics)
    per_seed = {w: logged(config, w, "per_seed.csv") for w in ("wave1", "wave2")}
    comp = {w: logged(config, w, "bootstrap_vs_control.csv") for w in per_seed}
    main = per_seed["wave1"][per_seed["wave1"]["model"] == ap.spread_model]
    assert len(main) == 3
    sd = w1.seed_spread(per_seed["wave1"]).set_index("model").loc[ap.spread_model]
    stored = logged(config, "wave1", "seed_spread.csv").set_index("model")
    spread = pd.DataFrame(
        [
            {
                "metric": k,
                "description": ap.metrics[k],
                **{f"seed{i}": float(v) for i, v in enumerate(main[k])},
                "sd": float(sd[k]),
                "range": float(np.ptp(main[k])),
                "seed_unit": math.sqrt(2) * float(sd[k]),
            }
            for k in metrics
        ]
    )
    for k in metrics:
        assert abs(float(sd[k]) - float(stored.loc[ap.spread_model, k])) < 1e-9, k
    unit = spread.set_index("metric")["seed_unit"]

    rows = []
    for model, (label, wave) in ap.interventions.items():
        c = comp[wave]
        c = c[(c["model"] == model) & (c["reference"] == "control")].set_index("metric")
        for k in metrics:
            r = c.loc[k]
            d = float(r["difference"])
            rows.append(
                {
                    "model": model,
                    "label": label,
                    "test_run": wave,
                    "metric": k,
                    "difference": d,
                    "ci_lo": float(r["ci_lo"]),
                    "ci_hi": float(r["ci_hi"]),
                    "seed_units": d / unit[k],
                }
            )
    units = pd.DataFrame(rows)
    b1 = units[units["model"] == "b1_self_head"].set_index("metric")
    for k, (d, u) in ap.expected_b1.items():
        got = (f"{b1.loc[k, 'difference']:.3f}", f"{b1.loc[k, 'seed_units']:.1f}")
        assert got == (f"{d:.3f}", f"{u:.1f}"), f"B1 {k}: {got}"

    k = str(ap.epithelium_share)
    shares = []
    for model, wave, label in (
        ("control", "wave1", "Control"),
        *((m, w, lab) for m, (lab, w) in ap.interventions.items()),
    ):
        v = per_seed[wave].set_index("model").loc[model, k]
        shares.append({"model": model, "label": label, "test_run": wave, "share": v})
    shares = pd.DataFrame(shares)
    s = shares.set_index("model")["share"]
    for m, v in ap.expected_epithelium_share.items():
        assert abs(s[m] - v) <= 1e-3, f"epithelium share of {m}: {s[m]}"
    info = {
        "epithelium_share_main_seeds": [float(v) for v in main[k]],
        "epithelium_share_control_wave2": float(
            per_seed["wave2"].set_index("model").loc["control", k]
        ),
    }
    return spread, units, shares, info


# --------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------


def cell(d: float, lo: float, hi: float) -> str:
    return f"{d:+.1f} [{lo:+.1f}, {hi:+.1f}]"


def h_table(table: pd.DataFrame, cls: str, diffs: pd.DataFrame | None) -> str:
    t = table[table["class"] == cls]
    out = {"h": list(dict.fromkeys(t["h"]))}
    for name in dict.fromkeys(t["group"]):
        g = t[t["group"] == name].set_index("h").loc[out["h"]]
        out[f"{name}: n"] = [f"{v:,}" for v in g["n"]]
        out[f"{name}: Δ"] = [
            cell(*v) for v in g[["delta_pp", "ci_lo", "ci_hi"]].to_numpy()
        ]
    if diffs is not None:
        d = diffs.set_index("h").loc[out["h"]]
        out["small − other"] = [
            cell(*v) for v in d[["difference_pp", "ci_lo", "ci_hi"]].to_numpy()
        ]
    return w1.md(pd.DataFrame(out))


def report(config: DictConfig, run_id: str, commit: str, r: dict) -> str:
    ap = config.appendix_e
    spread, units, shares = r["spread"], r["units"], r["shares"]
    sp = spread.assign(
        **{c: spread[c].map("{:.4f}".format) for c in ("seed0", "seed1", "seed2")},
        **{c: spread[c].map("{:.5f}".format) for c in ("sd", "range", "seed_unit")},
    )[["description", "seed0", "seed1", "seed2", "sd", "range", "seed_unit"]]
    sp.columns = ["metric", "seed 0", "seed 1", "seed 2", "SD", "range", "√2 × SD"]
    rows = []
    for m, label in dict.fromkeys(zip(units["model"], units["label"], strict=True)):
        u = units[units["model"] == m].set_index("metric")
        row = {"intervention": label}
        for k, title in ap.metrics.items():
            x = u.loc[k]
            row[title] = f"{x['difference']:+.3f} ({x['seed_units']:+.1f})"
        rows.append(row)
    sh = shares.assign(share=shares["share"].map("{:.3f}".format))[["label", "share"]]
    parts = [
        "# Appendix E additions (POST HOC, exploratory; PANDA Radboud test)",
        f"MLflow run {run_id}; code commit {commit}. No training, no inference; aggregates only.",
        "## Task 1. Homophily bins",
        (
            f"Extends run {ap.homophily_run}. Δ = k-NN − self-only (both without positions in the "
            "attention) in percentage points, each at its own validation Youden threshold of the "
            "seed-mean probability; 95% intervals from the shared slide resamples (seed 20261108, "
            "B = 2,000). All pooled values equal the run's table."
        ),
        "### Carcinoma nuclei, Δ sensitivity",
        (
            "Other = every carcinoma nucleus outside the small foci, including "
            f"{r['checks']['carcinoma_in_foci_below_5_nuclei_counted_as_other']:,} nuclei of foci "
            "with fewer than 5 carcinoma nuclei. Small − other: paired within each resample."
        ),
        h_table(r["table"], "carcinoma", r["diffs"]),
        "### Benign nuclei, Δ specificity",
        "Neither = benign nuclei whose mask class is neither benign epithelium nor stroma.",
        h_table(r["table"], "benign", None),
        "## Task 2. Seed spread and seed units",
        (
            "Spread = sample SD (ddof = 1) of the metric over the three seeds of the proposed model, "
            "on the same split as the differences (here test). Seed units = difference from control "
            "/ (√2 × SD): √2 because the difference of two single-seed runs has √2 times the SD of "
            "one. Code: `postprocessing/small_foci_radboud.py`, `seed_spread` (SD) and `wide_table` "
            "(units)."
        ),
        w1.md(sp),
        "Difference from control (seed units):",
        w1.md(pd.DataFrame(rows)),
        (
            f"Sources: runs {ap.wave1_test_run} (A1, A2, A3, B1, spread) and {ap.wave2_test_run} "
            "(focal loss, against the control re-predicted there). Run bd891ca0 logged no seed "
            "units; those of the focal loss use the same test SDs as the other interventions. Each "
            "intervention is one seed."
        ),
        "### Share of false positives on negative slides in the benign epithelium (Youden)",
        w1.md(sh),
    ]
    return "\n\n".join(p.strip("\n") for p in parts) + "\n"


@with_cli_args(["+postprocessing=appendix_e_additions"])
@hydra.main(config_path="../configs", config_name="postprocessing", version_base=None)
def main(config: DictConfig) -> None:
    OmegaConf.resolve(config)
    mlflow.set_tracking_uri(config.mlflow_tracking_uri)
    ap = config.appendix_e
    out = Path(ap.out_dir) / "results"
    out.mkdir(parents=True, exist_ok=True)
    spread, units, shares, info = seed_tables(config)
    table, diffs, checks = homophily_tables(config)
    res = {
        "spread": spread,
        "units": units,
        "shares": shares,
        "table": table,
        "diffs": diffs,
        "checks": {**checks, **info},
    }
    for name, df in (
        ("homophily_groups.csv", table),
        ("homophily_small_minus_other.csv", diffs),
        ("seed_spread.csv", spread),
        ("seed_units.csv", units),
        ("epithelium_share.csv", shares),
    ):
        df.to_csv(out / name, index=False)
    (out / "checks.json").write_text(json.dumps(res["checks"], indent=1))
    git = git_info(*CODE)
    allowed = {
        str(ap[k]) for k in ("homophily_run", "wave1_test_run", "wave2_test_run")
    }

    def finish(run_id: str) -> None:
        (out / "report.md").write_text(report(config, run_id, git["code_commit"], res))
        # HEX32 does not match inside the 40-digit commit
        preflight(out, allowed | {run_id})
        print((out / "report.md").read_text())

    finish("(not logged)")
    if not bool(ap.log_mlflow):
        return
    assert "dirty" not in git["code_commit"], "commit the code first"
    with mlflow.start_run(
        experiment_id=str(config.metadata.experiment_id),
        run_name=str(ap.run_name),
        tags={
            "study": "appendix_e_additions",
            "post_hoc": "true",
            "role": "post_hoc_exploratory",
            **git,
        },
    ) as run:
        finish(run.info.run_id)
        mlflow.log_params(
            {
                "post_hoc": True,
                "homophily_run": str(ap.homophily_run),
                "wave1_test_run": str(ap.wave1_test_run),
                "wave2_test_run": str(ap.wave2_test_run),
                "bootstrap_seed": 20261108,
            }
        )
        mlflow.log_artifacts(str(out), "results")
        for f in CODE:
            mlflow.log_artifact(str(REPO / f), "code")
        print(f"MLflow run {run.info.run_id}")


if __name__ == "__main__":
    main()
