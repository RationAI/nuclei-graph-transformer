# ruff: noqa: N803  (symbols in text; W and R as in the text)
"""Sham diagnosis of the context transplants (POST HOC; stored outputs only, no inference).

Why: S1 (focus + benign donor) was specified as a sham, but the native context of the small foci is
not benign (mean homophily 0.38), so S1 removes carcinoma as well as performing the operation. S2
(piece + carcinoma donor) replaces >= 90 % carcinoma by >= 90 % carcinoma and is the test of the
operation itself. The pooled dose-response (c) is a post hoc replacement for the S1 gate.

(a) S2 per R: Δ median logit and Δ recall against the unmodified crop (the transplant run's numbers
    and slide-resample intervals); within +-0.25 logits including the interval?
(b) Delivered dose per condition x R: carcinoma share among the labelled nuclei removed and
    inserted within R, median and IQR over units (every test nucleus carries a label, y in {0, 1}).
(c) Pooled dose-response per R: per unit (focus or piece) x condition, the unit's Δ median logit
    (median over its target nuclei of the paired Δ of the seed-mean logit) regressed on
    Δ carcinoma share within R (inserted minus removed), T1, S1, T2 and S2 pooled; ordinary least
    squares; intercept = the effect of the operation at zero change in content. Intervals: the
    transplant run's stratified slide resamples (seed 20261108, B = 2000; unit weight = the
    resample count of its host slide). Repeated with the unit's Δ recall (share of its target
    nuclei at or above the threshold, minus the same in the unmodified crop).
"""

import numpy as np
import pandas as pd
from numpy.typing import NDArray

import postprocessing.context_transplant_analysis as an


def unit_table(st: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    """Per unit x condition x R: Δ median logit, Δ recall, removed / inserted carcinoma shares."""
    keys = ["unit", "target", "condition", "R_um"]
    m = meta[meta["condition"] != "none"][
        [
            *keys,
            "n_removed",
            "n_removed_carcinoma",
            "n_inserted",
            "n_inserted_carcinoma",
        ]
    ]
    u = st[st["condition"] != "none"].merge(m, on=keys, validate="1:1")
    with np.errstate(invalid="ignore", divide="ignore"):
        u["share_removed"] = u["n_removed_carcinoma"] / u["n_removed"]
        u["share_inserted"] = u["n_inserted_carcinoma"] / u["n_inserted"]
    u["dshare"] = u["share_inserted"] - u["share_removed"]
    u["dlogit"] = u["med_d"]
    u["drecall"] = (u["hits"] - u["hits0"]) / u["n"]
    return u


def dose_summary(u: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (cond, R), g in u.groupby(["condition", "R_um"]):
        r = {"condition": cond, "R_um": R, "units": len(g)}
        for side in ("removed", "inserted"):
            v = g[f"share_{side}"].to_numpy(float)
            r[f"units_without_{side}"] = int(np.isnan(v).sum())
            q25, q50, q75 = np.nanquantile(v, [0.25, 0.5, 0.75])
            r[f"carcinoma_share_{side}_median"] = q50
            r[f"carcinoma_share_{side}_q25"] = q25
            r[f"carcinoma_share_{side}_q75"] = q75
            n, k = g[f"n_{side}"].sum(), g[f"n_{side}_carcinoma"].sum()
            r[f"carcinoma_share_{side}_pooled"] = float(k / n) if n else np.nan
        q25, q50, q75 = np.nanquantile(g["dshare"].to_numpy(float), [0.25, 0.5, 0.75])
        r |= {"dshare_median": q50, "dshare_q25": q25, "dshare_q75": q75}
        rows.append(r)
    return pd.DataFrame(rows)


def wls_reps(
    x: NDArray, y: NDArray, rows: NDArray, W: NDArray
) -> tuple[NDArray, NDArray]:
    """Intercept and slope of y on x for each resample (unit weight = W[b, its slide row])."""
    n_s = W.shape[1]
    s = np.stack(
        [
            np.bincount(rows, weights=v, minlength=n_s)
            for v in (np.ones_like(x), x, y, x * x, x * y)
        ]
    )  # 5 x slides
    S0, Sx, Sy, Sxx, Sxy = (W @ s.T).T  # each: one value per resample
    with np.errstate(invalid="ignore", divide="ignore"):
        slope = (S0 * Sxy - Sx * Sy) / (S0 * Sxx - Sx * Sx)
        icpt = (Sy - slope * Sx) / S0
    return icpt, slope


def regression_table(
    u: pd.DataFrame, W: NDArray, level: float, by: list[str]
) -> pd.DataFrame:
    rows = []
    for key, g in u.groupby(by):
        g = g[np.isfinite(g["dshare"])]
        x = g["dshare"].to_numpy(np.float64)
        r0 = dict(zip(by, key if isinstance(key, tuple) else (key,), strict=True))
        r0 |= {
            "units": len(g),
            "slides": int(g["row"].nunique()),
            "conditions": ",".join(sorted(g["condition"].unique())),
        }
        for out in ("dlogit", "drecall"):
            y = g[out].to_numpy(np.float64)
            slope, icpt = np.polyfit(x, y, 1)
            ib, sb = wls_reps(x, y, g["row"].to_numpy(), W)
            r = r0 | {"outcome": out, "intercept": float(icpt), "slope": float(slope)}
            r["intercept_lo"], r["intercept_hi"] = an.ci(ib, level)
            r["slope_lo"], r["slope_hi"] = an.ci(sb, level)
            rows.append(r)
    return pd.DataFrame(rows)


def s2_table(scores: pd.DataFrame, bound: float = 0.25) -> pd.DataFrame:
    s = scores[(scores["model"] == "main") & (scores["condition"] == "S2")].copy()
    s = s[
        [
            "R_um",
            "targets",
            "slides",
            "nuclei",
            "dmedian_logit",
            "dmedian_logit_lo",
            "dmedian_logit_hi",
            "drecall",
            "drecall_lo",
            "drecall_hi",
        ]
    ]
    s["within_0.25_incl_interval"] = (s["dmedian_logit_lo"] >= -bound) & (
        s["dmedian_logit_hi"] <= bound
    )
    return s.reset_index(drop=True)
