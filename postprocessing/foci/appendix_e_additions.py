"""Homophily by focus size and compartment, and seed spread of the small-foci results (post hoc).

1. The comparison of `postprocessing.foci.homophily_groups` for the carcinoma nuclei of small foci and
   all others, and for benign nuclei by compartment; the pooled values must equal that run's.
2. The test results of `postprocessing.foci_training.small_foci_radboud` in seed units, Δ / (√2 · SD).

python -m postprocessing.foci.appendix_e_additions
"""

import json
import math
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
import postprocessing.foci.homophily_groups as hg
import postprocessing.foci_training.small_foci_radboud as w1
from postprocessing.common import code_commit
from postprocessing.foci.foci_radboud import preflight


CODE = (
    "postprocessing/foci/appendix_e_additions.py",
    "configs/postprocessing/foci/appendix_e_additions.yaml",
    "postprocessing/foci/homophily_groups.py",
    "postprocessing/foci/foci_export.py",
    "configs/postprocessing/foci/homophily_groups.yaml",
    "postprocessing/foci_training/small_foci_radboud.py",
    "configs/postprocessing/foci_training/small_foci_radboud.yaml",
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
    hom = dict(np.load(Path(config.hom.out_dir) / "cache" / "homophily_test.npz"))
    th = pd.read_csv(hg.groups_table(config, "thresholds.csv"))
    th = th.set_index("configuration")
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
    ref = pd.read_csv(download_artifacts(f"{ap.homophily_uri}/deltas.csv"))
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
    """A table of a test evaluation run."""
    uri = config.appendix_e[f"{wave}_test_uri"]
    return pd.read_csv(download_artifacts(f"{uri}/{name}"))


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


@with_cli_args(["+postprocessing=foci/appendix_e_additions"])
@hydra.main(
    config_path="../../configs", config_name="postprocessing", version_base=None
)
@autolog
def main(config: DictConfig, logger: MLFlowLogger) -> None:
    logger.experiment.set_tag(logger.run_id, "code_commit", code_commit(*CODE))
    spread, units, shares, info = seed_tables(config)
    table, diffs, checks = homophily_tables(config)
    with TemporaryDirectory() as tmp:
        out = Path(tmp)
        for name, df in (
            ("homophily_groups.csv", table),
            ("homophily_small_minus_other.csv", diffs),
            ("seed_spread.csv", spread),
            ("seed_units.csv", units),
            ("epithelium_share.csv", shares),
        ):
            df.to_csv(out / name, index=False)
        (out / "checks.json").write_text(json.dumps({**checks, **info}, indent=1))
        preflight(out, set())
        logger.log_artifacts(tmp)


if __name__ == "__main__":
    main()
