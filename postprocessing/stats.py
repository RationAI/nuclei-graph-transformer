"""Metrics and bootstrap statistics shared by the analyses.

Bootstrap replicates of AUPRC and AUROC are computed from per-slide histograms of the logits;
`y` holds 0 / 1 labels and `weights` has one row per resample and one column per slide.
"""

import math
from collections.abc import Callable, Mapping, Sequence
from typing import NamedTuple

import numpy as np
import torch
from numpy.typing import NDArray
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, roc_auc_score
from torchmetrics.functional.classification import (
    binary_auroc,
    binary_average_precision,
)
from tqdm import tqdm


METRICS = ("AUPRC", "AUROC")
HistogramMetrics = Callable[[NDArray, NDArray], dict[str, NDArray]]


# --- metrics ---


def exact_metrics(y: NDArray, p: NDArray) -> dict[str, float]:
    return {
        "AUPRC": float(average_precision_score(y, p)),
        "AUROC": float(roc_auc_score(y, p)),
    }


def torch_metrics(y: NDArray, p: NDArray) -> dict[str, float]:
    """As the models' evaluation: torchmetrics on float32 scores."""
    preds, target = (
        torch.from_numpy(p.astype(np.float32)),
        torch.from_numpy(y.astype(np.int64)),
    )
    return {
        "AUPRC": float(binary_average_precision(preds, target, thresholds=None)),
        "AUROC": float(binary_auroc(preds, target, thresholds=None)),
    }


def calibration(pi: NDArray | float, pi0: float) -> NDArray | float:
    """Weight of the false positives that moves the precision from prevalence `pi` to `pi0`."""
    return pi * (1 - pi0) / (pi0 * (1 - pi))


def calibrated_ap(y: NDArray, p: NDArray, c: float) -> float:
    """Average precision (Σ ΔR · P over distinct scores) with precision TP / (TP + c·FP)."""
    order = np.argsort(-p, kind="stable")
    ps, ys = p[order], y[order].astype(np.float64)
    last = np.r_[np.flatnonzero(ps[1:] != ps[:-1]), len(ps) - 1]
    tp, fp = np.cumsum(ys)[last], np.cumsum(1 - ys)[last]
    precision = tp / (tp + c * fp)
    recall = tp / tp[-1]
    return float(np.sum(np.diff(recall, prepend=0.0) * precision))


def spearman(x: NDArray, y: NDArray) -> float:
    """Spearman's rho; NaN for fewer than three points."""
    if len(x) < 3:
        return np.nan
    return float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])


# --- thresholds ---


def youden_threshold(y: NDArray, s: NDArray) -> tuple[float, float]:
    """(t, J): the score t maximising J = TPR - FPR of s ≥ t over the distinct scores (highest t on ties)."""
    order = np.argsort(-s, kind="stable")
    ss, ys = s[order], y[order].astype(np.int64)
    last = np.r_[np.flatnonzero(ss[1:] != ss[:-1]), len(ss) - 1]
    tp, fp = np.cumsum(ys)[last], np.cumsum(1 - ys)[last]
    j = tp / tp[-1] - fp / fp[-1]
    i = int(np.argmax(j))
    return float(ss[last[i]]), float(j[i])


def recall_threshold(y: NDArray, s: NDArray, target: float) -> float:
    """The highest score t with recall(s >= t) >= target."""
    pos = np.sort(s[y == 1])[::-1]
    return float(pos[math.ceil(target * len(pos)) - 1])


def operating_point(y: NDArray, s: NDArray, t: float) -> dict:
    pred = s >= t
    tp, fp = int((pred & (y == 1)).sum()), int((pred & (y == 0)).sum())
    fn, tn = int((~pred & (y == 1)).sum()), int((~pred & (y == 0)).sum())
    return {
        "recall": tp / (tp + fn),
        "FPR": fp / (fp + tn),
        "TP": tp,
        "FP": fp,
        "FN": fn,
    }


# --- metrics from histograms ---


def to_logits(p: NDArray[np.float32]) -> NDArray[np.float64]:
    p64 = p.astype(np.float64)
    with np.errstate(divide="ignore"):
        return np.log(p64) - np.log1p(-p64)


def bin_logits(logit: NDArray, lo: float, hi: float, n_bins: int) -> NDArray[np.int64]:
    scaled = (np.clip(logit, lo, hi) - lo) / (hi - lo) * n_bins
    return np.minimum(scaled.astype(np.int64), n_bins - 1)


def slide_histograms(
    slide: NDArray, bins: NDArray, y: NDArray, n_slides: int, n_bins: int
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Per-slide counts of positive and negative nuclei per logit bin, (slides, bins) each."""
    flat = slide.astype(np.int64) * n_bins + bins
    size = n_slides * n_bins
    pos = np.bincount(flat[y == 1], minlength=size).reshape(n_slides, n_bins)
    neg = np.bincount(flat[y == 0], minlength=size).reshape(n_slides, n_bins)
    return pos.astype(np.float64), neg.astype(np.float64)


def hist_metrics(pos: NDArray, neg: NDArray) -> dict[str, NDArray]:
    """AUROC and AUPRC from (..., bins) weighted counts in ascending score order.

    Nuclei in one bin are tied, as in sklearn's ties (AUROC counts half, average precision
    steps once per distinct score).
    """
    n_pos, n_neg = pos.sum(-1), neg.sum(-1)
    neg_below = np.cumsum(neg, axis=-1) - neg
    auroc = (pos * (neg_below + 0.5 * neg)).sum(-1) / (n_pos * n_neg)
    pos_d, neg_d = pos[..., ::-1], neg[..., ::-1]
    tp, fp = np.cumsum(pos_d, axis=-1), np.cumsum(neg_d, axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        precision = np.where(tp + fp > 0, tp / (tp + fp), 0.0)
    auprc = (pos_d * precision).sum(-1) / n_pos
    return {"AUPRC": auprc, "AUROC": auroc}


def hist_calibrated(pos: NDArray, neg: NDArray, pi0: float) -> NDArray:
    """Calibrated AP from (..., bins) counts in ascending score order (steps as hist_metrics)."""
    n_pos, n_neg = pos.sum(-1), neg.sum(-1)
    c = np.asarray(calibration(n_pos / (n_pos + n_neg), pi0))
    tp, fp = np.cumsum(pos[..., ::-1], axis=-1), np.cumsum(neg[..., ::-1], axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        prec = np.where(tp + fp > 0, tp / (tp + c[..., None] * fp), 0.0)
    return (pos[..., ::-1] * prec).sum(-1) / n_pos


def hist_all(pos: NDArray, neg: NDArray, pi0: float) -> dict[str, NDArray]:
    """`hist_metrics` and the calibrated AP (AUPRC_cal)."""
    out = hist_metrics(pos, neg)
    out["AUPRC_cal"] = hist_calibrated(pos, neg, pi0)
    return out


class LogitGrid(NamedTuple):
    """Uniform logit bins and, per run, the histogram metrics minus the exact ones."""

    lo: float
    hi: float
    n_bins: int
    errors: list[dict[str, float]]

    @property
    def max_error(self) -> float:
        return max(abs(error) for run in self.errors for error in run.values())

    def bins(self, p: NDArray) -> NDArray[np.int64]:
        return bin_logits(to_logits(p), self.lo, self.hi, self.n_bins)

    def summary(self) -> dict:
        return {
            "n_bins": self.n_bins,
            "logit_range": [self.lo, self.hi],
            "max_abs_error": self.max_error,
        }

    def histogram(self, p: NDArray, y: NDArray) -> tuple[NDArray, NDArray]:
        """Counts of positive and negative nuclei per bin."""
        bins = self.bins(p)
        pos = np.bincount(bins[y == 1], minlength=self.n_bins)
        neg = np.bincount(bins[y == 0], minlength=self.n_bins)
        return pos.astype(np.float64), neg.astype(np.float64)


def logit_range(probs: NDArray) -> tuple[float, float]:
    """The finite logits' range over all runs."""
    finite = (z[np.isfinite(z)] for z in map(to_logits, probs))
    lows, highs = zip(*((z.min(), z.max()) for z in finite), strict=True)
    return float(min(lows)), float(max(highs))


def logit_grid(
    probs: NDArray,
    y: NDArray,
    exact: Sequence[dict[str, float]],
    limits: tuple[float, float] | None = None,
    *,
    n_bins: int,
    max_bins: int,
    tolerance: float,
    metrics: HistogramMetrics = hist_metrics,
) -> LogitGrid:
    """The grid, doubled until every run's histogram metrics match its `exact` ones.

    It spans `limits`, by default the `logit_range` of the runs.
    """
    lo, hi = limits or logit_range(probs)
    while True:
        grid = LogitGrid(lo, hi, n_bins, [])
        for p, reference in zip(probs, exact, strict=True):
            values = metrics(*grid.histogram(p, y))
            grid.errors.append({m: float(v - reference[m]) for m, v in values.items()})
        print(f"histogram: {n_bins} bins, max |error| {grid.max_error:.2e}", flush=True)
        if grid.max_error <= tolerance:
            return grid
        assert n_bins < max_bins, "histogram grid too coarse at max_bins"
        n_bins *= 2


def replicate_metrics(
    pos: NDArray,
    neg: NDArray,
    weights: NDArray,
    metrics: HistogramMetrics = hist_metrics,
    chunk: int = 250,
) -> dict[str, NDArray]:
    """Each replicate's metrics, nuclei weighted by their slide's multiplicity."""
    parts = [
        metrics(
            weights[start : start + chunk] @ pos, weights[start : start + chunk] @ neg
        )
        for start in range(0, len(weights), chunk)
    ]
    return {m: np.concatenate([part[m] for part in parts]) for m in parts[0]}


def replicate_runs(
    probs: NDArray,
    y: NDArray,
    slide: NDArray,
    weights: NDArray,
    grid: LogitGrid,
    metrics: HistogramMetrics = hist_metrics,
) -> dict[str, NDArray]:
    """(runs, resamples) replicates of every metric."""
    runs = []
    for p in tqdm(probs, desc="bootstrap replicates"):
        pos, neg = slide_histograms(
            slide, grid.bins(p), y, weights.shape[1], grid.n_bins
        )
        runs.append(replicate_metrics(pos, neg, weights, metrics))
    replicates = {m: np.stack([run[m] for run in runs]) for m in runs[0]}
    assert all(np.isfinite(values).all() for values in replicates.values())
    return replicates


# --- bootstrap ---


def stratified_resamples(
    positive: NDArray[np.bool_], n_resamples: int, seed: int
) -> NDArray[np.int16]:
    """(resamples, slides) multiplicities; positives then negatives are drawn per resample."""
    rng = np.random.default_rng(seed)
    multiplicities = np.zeros((n_resamples, len(positive)), np.int16)
    for stratum in (np.flatnonzero(positive), np.flatnonzero(~positive)):
        draws = rng.integers(0, len(stratum), size=(n_resamples, len(stratum)))
        for b in range(n_resamples):
            multiplicities[b, stratum] = np.bincount(draws[b], minlength=len(stratum))
    assert (multiplicities[:, positive].sum(1) == positive.sum()).all()
    assert (multiplicities[:, ~positive].sum(1) == (~positive).sum()).all()
    return multiplicities


def percentile_interval(reps: NDArray, level: float) -> tuple[float, float]:
    """Percentile interval of the finite replicates; NaN if there are none."""
    reps = np.asarray(reps, float)
    reps = reps[np.isfinite(reps)]
    if len(reps) == 0:
        return np.nan, np.nan
    tail = (1 - level) / 2 * 100
    lo, hi = np.percentile(reps, [tail, 100 - tail])
    return float(lo), float(hi)


def bootstrap_p(diff: NDArray) -> float:
    """Two-sided p of a difference from its replicates."""
    return float(min(1.0, 2 * min(np.mean(diff <= 0), np.mean(diff >= 0))))


def log_odds(x: NDArray) -> NDArray:
    with np.errstate(divide="ignore"):
        return np.log(x) - np.log1p(-x)


def interaction_rows(
    cells: Mapping[str, NDArray],
    step: Sequence[str | None],
    against: Sequence[str | None],
    level: float,
) -> list[dict]:
    """How much more a step in the context changes the AUROC of one token than of another.

    `cells` holds per model its AUROC, the point value first and then the paired resamples.
    `step` and `against` name two steps [from, to] of the context; the interaction is the change
    along `step` minus the change along `against`. A step from None starts at 0.5, the AUROC of a
    score that is the same for every nucleus (positions only, no context). An interaction depends
    on the scale, so it is given for the AUROC and for its log odds.
    """
    names = {"step": step, "against": against}
    info = {k: " to ".join(str(m) for m in v) for k, v in names.items()}
    size = len(next(iter(cells.values())))
    rows = []
    for scale, f in (("AUROC", np.asarray), ("log odds of the AUROC", log_odds)):
        change = {}
        for k, (before, after) in names.items():
            start = np.full(size, 0.5) if before is None else cells[before]
            change[k] = f(cells[after]) - f(start)
        values = {
            "change along step": change["step"],
            "change along against": change["against"],
            "interaction": change["step"] - change["against"],
        }
        for quantity, v in values.items():
            lo, hi = percentile_interval(v[1:], level)
            row = {"scale": scale, "quantity": quantity, "value": float(v[0])}
            rows.append({**info, **row, "lo": lo, "hi": hi})
    return rows


def holm(p: NDArray) -> NDArray:
    """Holm-adjusted p-values."""
    p = np.asarray(p, float)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    adjusted[order] = np.maximum.accumulate(
        np.minimum(1.0, (len(p) - np.arange(len(p))) * p[order])
    )
    return adjusted


def fmt_p(p: float, n_resamples: int) -> str:
    """P = 0 is shown below the smallest non-zero two-sided p, 2 / n_resamples."""
    return f"<{2 / n_resamples:.3f}" if p == 0 else f"{p:.4f}"


def weighted_median(values: NDArray, weights: NDArray) -> NDArray:
    """Median of the multiset with integer `weights` (resamples, n); `values` (n,)."""
    order = np.argsort(values, kind="stable")
    v, w = values[order], weights[:, order]
    cum = np.cumsum(w, axis=1)
    total = cum[:, -1]
    lo, hi = (
        np.array(
            [np.searchsorted(c, k, side="right") for c, k in zip(cum, ks, strict=True)]
        )
        for ks in ((total - 1) // 2, total // 2)
    )
    return (v[lo] + v[hi]) / 2
