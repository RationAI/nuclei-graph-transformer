# ruff: noqa: N803  (symbols in text; W and R as in the text)
"""Effect of the transplant operation itself, from stored logits (post hoc).

The context of small foci is not purely benign, so a benign donor (S1) also removes carcinoma;
replacing carcinoma by carcinoma around tumour pieces (S2) tests the operation. Reports S2 per
radius, the carcinoma share removed and inserted per condition, and a least-squares fit of the
change in logit (and recall) on the change in carcinoma share, whose intercept is the effect of the
operation. Intervals use the slide resamples of the transplant run.
"""

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from postprocessing.stats import percentile_interval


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
            r["intercept_lo"], r["intercept_hi"] = percentile_interval(ib, level)
            r["slope_lo"], r["slope_hi"] = percentile_interval(sb, level)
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
