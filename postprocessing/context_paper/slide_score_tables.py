# ruff: noqa: N803  (W, H, M as in environment_auroc)
"""Tables of the score-level analysis across slides (context paper, slide_score_level).

Part 1: per-slide quantities of every model and their group medians. Part 1b: AUROC of the
carcinoma of one slide group against the benign epithelium of another. Part 2: the richer slide
groups reweighted to the local surroundings of a reference group. Part 3: the same with the
tissue up to 1,600 um matched, on nested strata.

Every function returns rows of group-level tables; the definitions are in the configuration.
"""

import json
from pathlib import Path

import numpy as np
import torch
from numpy.typing import NDArray
from omegaconf import DictConfig
from scipy.stats import rankdata
from sklearn.metrics import auc, roc_auc_score, roc_curve

import postprocessing.context_paper.environment_auroc as em
import postprocessing.context_paper.untouched_concepts as uc
import postprocessing.foci.receptive_field_radboud as rf


CARCINOMA, BENIGN = "carcinoma", "benign epithelium"
BOTH = "mean of both classes"
VALIDATION, COMMON = "validation threshold", "common false-positive rate"
MEDIAN = "median logit, {}"
SEPARATION = "class separation (median carcinoma logit - median benign logit)"
RECALL = "recall at the global threshold ({})"
FPR = "false-positive rate at the global threshold ({})"
AUROC = "AUROC inside the slide"
BEST = "best threshold of the slide (logit)"
BEST_RECALL = "recall at the best threshold of the slide"
BEST_FPR = "false-positive rate at the best threshold of the slide"
AT = "threshold at a false-positive rate of {:g} % inside the slide (logit)"
RECALL_AT = "recall at a false-positive rate of {:g} % inside the slide"
RECALL_POOLED = "recall at the pooled false-positive rate inside the slide ({})"
LOGIT, SEPARATIONS, RATE, SHARE = "logit", "class separations", "rate", "share"
EVERY = "all usable slides"
SAME_SLIDE = "same slide (mean over slides)"
CONTEXT_MINUS_SELF = "{}: with context - without context"
MINUS = "{} - {}"
MEDIAN_LOGIT, CALLED = "median logit", "called carcinoma ({})"
REFERENCE, RICHER, REWEIGHTED = (
    "reference group",
    "richer group",
    "richer group, same local surroundings",
)
REFERENCE_COMMON = "reference group, strata of the richer group"
DIFFERENCE, LEFT, SHARE_LEFT = "difference", "difference left", "share left"
COVERAGE = "coverage of the reference group"
DROP = "high group - same group"
CLASSES = "{}: carcinoma - benign epithelium"
CLASS_MEAN = "difference left: mean of the two classes"
ALL_NUCLEI = "difference left, within {} um, all nuclei"
SAME_NUCLEI = "difference, same nuclei"
LEFT_AT = "difference left, {}"
CHANGE = "change of the difference left, {} against {}"
COVERAGE_OF = "share of the {} in the common strata"


# --------------------------------------------------------------------------
# slides, scores and models
# --------------------------------------------------------------------------


def logit(p: NDArray, clip: float) -> NDArray[np.float64]:
    p = np.clip(np.asarray(p, np.float64), clip, 1 - clip)
    return np.log(p / (1 - p))


def slide_groups(config: DictConfig, nuc: dict) -> dict:
    """The carcinoma share and group of every slide, and the slides with both populations."""
    sl, slide, y = config.sl, nuc["slide"], nuc["y"]
    n = len(nuc["data"]["slides"])
    assert (np.diff(slide) >= 0).all(), "nuclei are not ordered by slide"
    total = np.bincount(slide, minlength=n)
    carcinoma = np.bincount(slide, weights=y == 1, minlength=n)
    share = carcinoma / np.maximum(total, 1)
    names = list(map(str, sl.groups))
    group = np.digitize(share, [float(e) for e in sl.share_edges])
    with_carcinoma = [
        int(((carcinoma > 0) & (group == g)).sum()) for g in range(len(names))
    ]
    assert with_carcinoma == list(sl.thesis_group_slides), with_carcinoma
    pos = nuc["populations"][str(sl.positives)]
    neg = nuc["populations"][str(sl.negatives)]
    k = int(sl.min_nuclei)
    enough = (np.bincount(slide, weights=pos, minlength=n) >= k) & (
        np.bincount(slide, weights=neg, minlength=n) >= k
    )
    usable = np.flatnonzero((carcinoma > 0) & enough)
    row_of = np.full(n, -1, np.int64)
    row_of[usable] = np.arange(len(usable))
    rows = {g: np.flatnonzero(group[usable] == i) for i, g in enumerate(names)}
    return {
        "names": names,
        "share": share[usable],
        "usable": usable,
        "row_of": row_of,
        "rows": rows,
        "starts": np.r_[0, np.cumsum(total)],
        "populations": {CARCINOMA: pos, BENIGN: neg},
        "counts": {
            g: {"slides_with_carcinoma": c, "usable_slides": len(rows[g])}
            for g, c in zip(names, with_carcinoma, strict=True)
        },
    }


def multiplicities(W: NDArray, slides: NDArray) -> NDArray[np.float64]:
    """Row 0: every slide once (the point value); then the slide resamples."""
    return np.vstack([np.ones(len(slides)), W[:, slides]])


def weighted_median(values: NDArray, M: NDArray) -> NDArray[np.float64]:
    """Median of `values` per row of M: of the slides repeated as often as their multiplicity."""
    order = np.argsort(values, kind="stable")
    v, cw = values[order], np.cumsum(M[:, order], axis=1)
    n = cw[:, -1]
    lo = (cw > np.floor((n - 1) / 2)[:, None]).argmax(1)
    hi = (cw > np.ceil((n - 1) / 2)[:, None]).argmax(1)
    return np.where(n > 0, (v[lo] + v[hi]) / 2, np.nan)


def weighted_mean(values: NDArray, M: NDArray) -> NDArray[np.float64]:
    with np.errstate(invalid="ignore", divide="ignore"):
        return (M @ values) / M.sum(1)


def load_models(config: DictConfig, nuc: dict, sg: dict, checks: dict) -> dict:
    """The configurations and the attention variants, each with its global thresholds."""
    sl = config.sl
    loaded = em.load_models(config, nuc, checks)
    models = {}
    for name in map(str, sl.order):
        m = dict(loaded[name])
        models[name] = {**m, "thresholds": {VALIDATION: float(m.pop("threshold"))}}
    for name, v in sl.variants.items():
        runs = [str(r) for r in v.eval_runs]
        seeds = uc.stored_probabilities(config, nuc["data"], runs)
        models[str(name)] = {
            "label": str(v.label),
            "regime": str(sl.variant_regime),
            "context": True,
            "p": np.mean(np.stack(seeds).astype(np.float64), 0),
            "seeds": dict(zip([r[:8] for r in runs], seeds, strict=True)),
            "thresholds": {},
        }
        print(f"{name}: stored predictions loaded", flush=True)
    pos, neg = sg["populations"][CARCINOMA], sg["populations"][BENIGN]
    both = pos | neg
    reference = str(sl.reference_model)
    cut = models[reference]["thresholds"][VALIDATION]
    rate = float((models[reference]["p"][neg] >= cut).mean())
    checks["common_false_positive_rate"] = rate
    checks["operating_points"] = {}
    for name, m in models.items():
        at_rate = float(np.quantile(m["p"][neg], 1 - rate))
        m["thresholds"][COMMON] = cut if name == reference else at_rate
        info = {
            "label": m["label"],
            "seeds": len(m["seeds"]),
            "pooled_auroc": float(roc_auc_score(pos[both], m["p"][both])),
        }
        for point, t in m["thresholds"].items():
            info[point] = {
                "threshold": float(t),
                "pooled_recall": float((m["p"][pos] >= t).mean()),
                "pooled_false_positive_rate": float((m["p"][neg] >= t).mean()),
            }
        checks["operating_points"][name] = info
    checks["common_rate_threshold_of_the_reference_as_a_quantile"] = float(
        np.quantile(models[reference]["p"][neg], 1 - rate)
    )
    return models


def model_contrasts(
    config: DictConfig, models: dict
) -> list[tuple[str, str, str, str]]:
    """(label, regime, model a, model b): with context - without, and variant - reference."""
    sl, reference = config.sl, str(config.sl.reference_model)
    out = [
        (CONTEXT_MINUS_SELF.format(r), str(r), str(pair["context"]), str(pair["self"]))
        for r, pair in sl.regimes.items()
    ]
    out += [
        (
            MINUS.format(models[str(n)]["label"], models[reference]["label"]),
            str(sl.variant_regime),
            str(n),
            reference,
        )
        for n in sl.variants
    ]
    return out


# --------------------------------------------------------------------------
# part 1: per slide
# --------------------------------------------------------------------------


def slide_values(
    z1: NDArray, z0: NDArray, cuts: dict[str, float], rates: dict[str, float]
) -> tuple[dict[str, float], bool]:
    """One slide and model: its carcinoma logits z1 and benign epithelium logits z0.

    Also whether no threshold of the slide is better than chance.
    """
    label = np.r_[np.ones(len(z1)), np.zeros(len(z0))]
    fpr, tpr, threshold = roc_curve(label, np.r_[z1, z0], drop_intermediate=False)
    best = int(np.argmax(tpr - fpr))
    chance = not np.isfinite(threshold[best])
    m1, m0 = float(np.median(z1)), float(np.median(z0))
    out = {
        MEDIAN.format(CARCINOMA): m1,
        MEDIAN.format(BENIGN): m0,
        SEPARATION: m1 - m0,
    }
    for point, cut in cuts.items():
        out[RECALL.format(point)] = float((z1 >= cut).mean())
        out[FPR.format(point)] = float((z0 >= cut).mean())
    out |= {
        AUROC: float(auc(fpr, tpr)),
        BEST: float(max(z1.max(), z0.max())) if chance else float(threshold[best]),
        BEST_RECALL: float(tpr[best]),
        BEST_FPR: float(fpr[best]),
    }
    for name, rate in rates.items():
        t = float(np.quantile(z0, 1 - rate))
        if name == RECALL_AT.format(100 * rate):
            out[AT.format(100 * rate)] = t
        out[name] = float((z1 > t).mean())
    return out, chance


def per_slide(config: DictConfig, sg: dict, models: dict, checks: dict) -> dict:
    """Every per-slide quantity of every model over the usable slides."""
    sl, clip = config.sl, float(config.sl.probability_clip)
    pos, neg = sg["populations"][CARCINOMA], sg["populations"][BENIGN]
    inside = float(sl.fpr_inside_slide)
    values, chance = {}, {}
    for name, m in models.items():
        z = logit(m["p"], clip)
        cuts = {
            point: float(logit(np.array([t]), clip)[0])
            for point, t in m["thresholds"].items()
        }
        rates = {RECALL_AT.format(100 * inside): inside}
        rates |= {
            RECALL_POOLED.format(point): float((z[neg] >= cut).mean())
            for point, cut in cuts.items()
        }
        rows, chance[name] = [], 0
        for s in sg["usable"]:
            part = slice(int(sg["starts"][s]), int(sg["starts"][s + 1]))
            zs = z[part]
            row, no_threshold = slide_values(zs[pos[part]], zs[neg[part]], cuts, rates)
            rows.append(row)
            chance[name] += int(no_threshold)
        values[name] = {q: np.array([r[q] for r in rows]) for q in rows[0]}
        print(f"{m['label']}: per slide done", flush=True)
    checks["slides_without_a_threshold_better_than_chance"] = chance
    return values


def unit_of(quantity: str) -> str:
    if quantity == AUROC:
        return "AUROC"
    return LOGIT if "logit" in quantity else RATE


def group_vectors(sg: dict, values: dict, W: NDArray, groups: list[str]) -> dict:
    """Per model: group medians of every quantity and the class separation over all slides."""
    out = {}
    for name, table in values.items():
        M_all = multiplicities(W, sg["usable"])
        vec = {"separation": weighted_median(table[SEPARATION], M_all)}
        for g in groups:
            rows = sg["rows"][g]
            M = multiplicities(W, sg["usable"][rows])
            for q, v in table.items():
                vec[(g, q)] = weighted_median(v[rows], M)
                assert np.isclose(vec[(g, q)][0], np.median(v[rows])), (name, g, q)
        out[name] = vec
    return out


def slide_rows(
    config: DictConfig, sg: dict, models: dict, vec: dict, level: float
) -> list[dict]:
    sl = config.sl
    groups, low = list(map(str, sl.reported_groups)), str(sl.low_group)
    slides = {**{g: len(r) for g, r in sg["rows"].items()}, EVERY: len(sg["usable"])}
    rows = []

    def add(model: str, regime: str, q: str, group: str, unit: str, v: NDArray) -> None:
        info = {"model": model, "regime": regime, "quantity": q, "group": group}
        info |= {"unit": unit, "slides": slides.get(group, "")}
        rows.append(uc.row(info, v[0], v[1:], level))

    def quantities(name: str) -> list[str]:
        return [k[1] for k in vec[name] if isinstance(k, tuple) and k[0] == low]

    def differences(name: str, q: str) -> dict[tuple[str, str], NDArray]:
        """Every richer group - the low group, in the unit of q and in class separations."""
        out = {}
        for g in groups:
            if g == low:
                continue
            d = vec[name][(g, q)] - vec[name][(low, q)]
            out[(f"{g} - {low}", unit_of(q))] = d
            if unit_of(q) == LOGIT:
                out[(f"{g} - {low}", SEPARATIONS)] = d / vec[name]["separation"]
        return out

    for name, m in models.items():
        for q in quantities(name):
            for g in groups:
                add(m["label"], m["regime"], q, g, unit_of(q), vec[name][(g, q)])
            for (g, unit), d in differences(name, q).items():
                add(m["label"], m["regime"], q, g, unit, d)
        add(m["label"], m["regime"], SEPARATION, EVERY, LOGIT, vec[name]["separation"])
    for label, regime, a, b in model_contrasts(config, models):
        for q in [q for q in quantities(a) if q in quantities(b)]:
            da, db = differences(a, q), differences(b, q)
            for (g, unit), d in da.items():
                if unit != LOGIT:  # logits of two models have no common scale
                    add(label, regime, q, g, unit, d - db[(g, unit)])
            if unit_of(q) != LOGIT:
                for g in groups:
                    add(
                        label, regime, q, g, unit_of(q), vec[a][(g, q)] - vec[b][(g, q)]
                    )
    return rows


def spearman_rows(
    sg: dict, models: dict, values: dict, W: NDArray, level: float
) -> list[dict]:
    """Spearman of every per-slide quantity with the carcinoma share, slides repeated."""
    M = multiplicities(W, sg["usable"]).astype(np.int64)
    x, slides = sg["share"], np.arange(len(sg["usable"]))
    keys = [(n, q) for n, t in values.items() for q in t]
    reps = np.full((len(keys), len(M)), np.nan)
    for b, m in enumerate(M):
        idx = np.repeat(slides, m)
        rx = rankdata(x[idx])
        rx -= rx.mean()
        for j, (n, q) in enumerate(keys):
            rv = rankdata(values[n][q][idx])
            rv -= rv.mean()
            den = np.sqrt((rx**2).sum() * (rv**2).sum())
            reps[j, b] = (rx * rv).sum() / den if den > 0 else np.nan
    return [
        uc.row(
            {"model": models[n]["label"], "quantity": q, "slides": len(slides)},
            reps[j, 0],
            reps[j, 1:],
            level,
        )
        for j, (n, q) in enumerate(keys)
    ]


# --------------------------------------------------------------------------
# part 1b: ranking across slide groups
# --------------------------------------------------------------------------


def population_rows(
    sg: dict, nuc: dict, mask: NDArray
) -> tuple[NDArray, NDArray, NDArray]:
    """Nuclei of `mask` in usable slides, their slide rows and weights (1 per slide)."""
    idx = np.flatnonzero(mask & (sg["row_of"][nuc["slide"]] >= 0))
    rows = sg["row_of"][nuc["slide"][idx]]
    count = np.bincount(rows, minlength=len(sg["usable"]))
    return idx, rows, 1.0 / count[rows]


def exact_weighted_auroc(s1: NDArray, w1: NDArray, s0: NDArray, w0: NDArray) -> float:
    order = np.argsort(s0, kind="stable")
    s0, cw = s0[order], np.r_[0.0, np.cumsum(w0[order])]
    below = cw[np.searchsorted(s0, s1, side="left")]
    upto = cw[np.searchsorted(s0, s1, side="right")]
    return float((w1 * (below + upto) / 2).sum() / (w1.sum() * cw[-1]))


def across_rows(
    config: DictConfig,
    sg: dict,
    nuc: dict,
    models: dict,
    values: dict,
    W: NDArray,
    level: float,
    checks: dict,
) -> list[dict]:
    """AUROC of the carcinoma of one slide group against the benign epithelium of another."""
    sl = config.sl
    groups = list(map(str, sl.reported_groups))
    low, high = str(sl.low_group), str(sl.high_group)
    n, rows, drop = len(sg["usable"]), [], {}
    Ms = {g: multiplicities(W, sg["usable"][sg["rows"][g]]) for g in groups}
    checks["binned_against_exact_auroc_across_groups"] = {}
    for name, m in models.items():
        extra = sorted(set(m["thresholds"].values()))
        sb, edges = em.score_bins(m["p"], int(config.ea.score_bins), extra)
        nq, G, parts = len(edges) + 1, {}, {}
        for population, mask in sg["populations"].items():
            idx, r, w = population_rows(sg, nuc, mask)
            parts[population] = (idx, r, w)
            H = np.bincount(r * nq + sb[idx], weights=w, minlength=n * nq).reshape(
                n, nq
            )
            for g in groups:
                G[(population, g)] = Ms[g] @ H[sg["rows"][g]]
        head = {"model": m["label"], "regime": m["regime"]}
        cells = {}
        for g1 in groups:
            for g0 in groups:
                a, c = G[(CARCINOMA, g1)], G[(BENIGN, g0)]
                below = np.cumsum(c, 1) - c
                with np.errstate(invalid="ignore", divide="ignore"):
                    v = (a * (below + c / 2)).sum(1) / (a.sum(1) * c.sum(1))
                cells[(g1, g0)] = v
                info = {**head, "carcinoma_group": g1, "benign_group": g0}
                rows.append(uc.row(info, v[0], v[1:], level))
            inside = weighted_mean(values[name][AUROC][sg["rows"][g1]], Ms[g1])
            info = {**head, "carcinoma_group": g1, "benign_group": SAME_SLIDE}
            rows.append(uc.row(info, inside[0], inside[1:], level))
        drop[name] = cells[(low, high)] - cells[(low, low)]
        info = {**head, "carcinoma_group": low, "benign_group": DROP}
        rows.append(uc.row(info, drop[name][0], drop[name][1:], level))
        (i1, r1, w1), (i0, r0, w0) = parts[CARCINOMA], parts[BENIGN]
        k1, k0 = np.isin(r1, sg["rows"][low]), np.isin(r0, sg["rows"][high])
        exact = exact_weighted_auroc(m["p"][i1[k1]], w1[k1], m["p"][i0[k0]], w0[k0])
        checks["binned_against_exact_auroc_across_groups"][name] = abs(
            exact - float(cells[(low, high)][0])
        )
    for label, regime, a, b in model_contrasts(config, models):
        d = drop[a] - drop[b]
        info = {"model": label, "regime": regime}
        info |= {"carcinoma_group": low, "benign_group": DROP}
        rows.append(uc.row(info, d[0], d[1:], level))
    return rows


# --------------------------------------------------------------------------
# part 2: the same local surroundings
# --------------------------------------------------------------------------


def strata(nuc: dict, matching: DictConfig) -> tuple[NDArray[np.int64], int, NDArray]:
    """Stratum of every nucleus under a matching, the number of strata, and where defined."""
    code, n = np.zeros(len(nuc["y"]), np.int64), 1
    defined = np.ones(len(code), bool)
    for r, bins in zip(matching.radii_um, matching.bins, strict=True):
        share = nuc["share"][float(r)].astype(np.float64)
        ok = np.isfinite(share)
        defined &= ok
        k = np.minimum(
            (np.where(ok, share, 0.0) * int(bins)).astype(np.int64), int(bins) - 1
        )
        code, n = code * int(bins) + k, n * int(bins)
    if matching.pattern:
        names = list(nuc["patterns"])
        pattern = np.full(len(code), len(names), np.int64)
        for j, name in enumerate(names):
            pattern[nuc["populations"][name]] = j
        code, n = code * (len(names) + 1) + pattern, n * (len(names) + 1)
    return code, n, defined


def grid_of(config: DictConfig) -> tuple[float, float, int]:
    lo, hi = (float(v) for v in config.sl.logit_range)
    step = float(config.sl.logit_step)
    return lo, step, round((hi - lo) / step)


def hist_quantile(
    h: NDArray, grid: tuple[float, float, int], q: float = 0.5
) -> NDArray[np.float64]:
    """Quantile q of logit histograms h (..., K), interpolated inside the bin."""
    lo, step, K = grid
    c = np.cumsum(h, -1)
    with np.errstate(invalid="ignore", divide="ignore"):
        c = c / c[..., -1:]
    j = np.minimum((c < q).sum(-1), K - 1)
    before = np.take_along_axis(c, np.maximum(j - 1, 0)[..., None], -1)[..., 0]
    before = np.where(j > 0, before, 0.0)
    here = np.take_along_axis(c, j[..., None], -1)[..., 0]
    inside = np.where(
        here > before, (q - before) / np.maximum(here - before, 1e-12), 0.5
    )
    return np.where(np.isfinite(here), lo + step * (j + inside), np.nan)


def exact_weighted_median(z: NDArray, w: NDArray) -> float:
    order = np.argsort(z, kind="stable")
    cw = np.cumsum(w[order])
    return float(z[order][np.searchsorted(cw, cw[-1] / 2)])


def over_strata(h: NDArray[np.float32], weight: NDArray) -> NDArray[np.float64]:
    """Histograms h (resamples, strata, K) summed over the strata with a weight per stratum."""
    weight = weight.astype(np.float32)[:, None, :]
    return np.matmul(weight, h)[:, 0, :].astype(np.float64)


def richer_than(groups: list[str], reference: str) -> list[str]:
    return groups[groups.index(reference) + 1 :]


def group_pairs(config: DictConfig) -> list[tuple[str, str]]:
    """(reference group, richer group) for every reference of the configuration."""
    groups = list(map(str, config.sl.reported_groups))
    return [
        (ref, g)
        for ref in map(str, config.sl.references)
        for g in richer_than(groups, ref)
    ]


def reweighting(Pl: NDArray, Pg: NDArray) -> tuple[NDArray, NDArray, NDArray]:
    """Per row: the weights that give the richer group the reference's strata distribution.

    Also the strata the richer group (Pg) holds and the reference's distribution (Pl).
    """
    with np.errstate(invalid="ignore", divide="ignore"):
        pl, pg = Pl / Pl.sum(1, keepdims=True), Pg / Pg.sum(1, keepdims=True)
    common = pg > 0
    return np.where(common, pl / np.where(common, pg, 1.0), 0.0), common, pl


def histograms(
    z: NDArray, cuts: dict[str, float], cell: NDArray, w: NDArray, shape: tuple
) -> tuple[NDArray[np.float32], dict[str, NDArray]]:
    """Per slide and stratum: the logit histogram and the weight called at every cut."""
    n, S, (lo, step, K) = shape
    zbin = np.clip(((z - lo) / step).astype(np.int64), 0, K - 1)
    H = np.bincount(cell * K + zbin, weights=w, minlength=n * S * K)
    Cs = {
        point: np.bincount(cell, weights=w * (z >= cut), minlength=n * S).reshape(n, S)
        for point, cut in cuts.items()
    }
    return H.astype(np.float32).reshape(n, S * K), Cs


def matched_vectors(
    config: DictConfig,
    sg: dict,
    H: NDArray,
    P: NDArray,
    Cs: dict[str, NDArray],
    Ms: dict[str, NDArray],
    S: int,
    quantiles: list[float],
    pairs: list[tuple[str, str]],
) -> dict[tuple[str, str], dict[tuple, NDArray]]:
    """Per (reference, richer group): every statistic of every measure, per resample.

    Keys: (measure, statistic, quantile or None).
    """
    grid = grid_of(config)
    K, chunk = grid[2], int(config.sl.resample_chunk)
    n_rep = len(next(iter(Ms.values())))
    used = [g for g in Ms if any(g in p for p in pairs)]
    out: dict = {p: {} for p in pairs}

    def put(pair: tuple, key: tuple, part: slice, v: NDArray) -> None:
        out[pair].setdefault(key, np.full(n_rep, np.nan))[part] = v

    of_group = {g: H[sg["rows"][g]] for g in used}
    for b0 in range(0, n_rep, chunk):
        part = slice(b0, min(b0 + chunk, n_rep))
        agg, whole = {}, {}
        for g in used:
            rows, M = sg["rows"][g], Ms[g][part]
            Hg = (M.astype(np.float32) @ of_group[g]).reshape(len(M), S, K)
            agg[g] = (Hg, M @ P[rows], {k: M @ C[rows] for k, C in Cs.items()})
            total = Hg.sum(1, dtype=np.float64)
            whole[g] = {q: hist_quantile(total, grid, q) for q in quantiles}
        with np.errstate(invalid="ignore", divide="ignore"):
            for ref, g in pairs:
                (Hl, Pl, Cl), (Hg, Pg, Cg) = agg[ref], agg[g]
                ratio, common, pl = reweighting(Pl, Pg)
                hr, hc = over_strata(Hg, ratio), over_strata(Hl, common)
                for q in quantiles:
                    rq, cq = hist_quantile(hr, grid, q), hist_quantile(hc, grid, q)
                    for statistic, v in (
                        (REFERENCE, whole[ref][q]),
                        (REFERENCE_COMMON, cq),
                        (RICHER, whole[g][q]),
                        (REWEIGHTED, rq),
                        (DIFFERENCE, whole[g][q] - whole[ref][q]),
                        (LEFT, rq - cq),
                    ):
                        put((ref, g), (LOGIT, statistic, q), part, v)
                for point in Cs:
                    c_ref = Cl[point].sum(1) / Pl.sum(1)
                    c_rich = Cg[point].sum(1) / Pg.sum(1)
                    c_rw = (Cg[point] * ratio).sum(1) / (Pg * ratio).sum(1)
                    c_cm = (Cl[point] * common).sum(1) / (Pl * common).sum(1)
                    for statistic, v in (
                        (REFERENCE, c_ref),
                        (REFERENCE_COMMON, c_cm),
                        (RICHER, c_rich),
                        (REWEIGHTED, c_rw),
                        (DIFFERENCE, c_rich - c_ref),
                        (LEFT, c_rw - c_cm),
                    ):
                        put((ref, g), (CALLED.format(point), statistic, None), part, v)
                put((ref, g), (COVERAGE, COVERAGE, None), part, (pl * common).sum(1))
        del agg
    return out


def matched_rows(
    info: dict, vectors: dict, separation: NDArray, level: float
) -> list[dict]:
    rows = []
    for (ref, g), o in vectors.items():
        head = {**info, "reference_group": ref, "richer_group": g}
        for (measure, statistic, q), v in o.items():
            unit = LOGIT if measure == LOGIT else SHARE if measure == COVERAGE else RATE
            row = {**head, "measure": measure, "statistic": statistic}
            row |= {"quantile": np.nan if q is None else q, "unit": unit}
            rows.append(uc.row(row, v[0], v[1:], level))
            if measure == LOGIT and statistic in (DIFFERENCE, LEFT):
                s = v / separation
                rows.append(uc.row({**row, "unit": SEPARATIONS}, s[0], s[1:], level))
            if statistic == LEFT:
                with np.errstate(invalid="ignore", divide="ignore"):
                    s = v / o[(measure, DIFFERENCE, q)]
                row = {**row, "statistic": SHARE_LEFT, "unit": SHARE}
                rows.append(uc.row(row, s[0], s[1:], level))
    return rows


def quality_rows(
    sg: dict, P: NDArray, pairs: list[tuple[str, str]], info: dict
) -> list[dict]:
    """Matching quality of one population and matching (it does not depend on the model)."""
    rows = []
    for ref, g in pairs:
        Pr, Pg = P[sg["rows"][ref]], P[sg["rows"][g]]
        ratio, common, pl = reweighting(Pr.sum(0)[None], Pg.sum(0)[None])
        pg = Pg.sum(0) / Pg.sum()
        weight = Pg @ ratio[0]
        rows.append(
            {
                **info,
                "reference_group": ref,
                "richer_group": g,
                "reference_slides": int((Pr.sum(1) > 0).sum()),
                "richer_slides": int((Pg.sum(1) > 0).sum()),
                "richer_slides_with_weight": int((weight > 0).sum()),
                "effective_richer_slides": float(weight.sum() ** 2 / (weight**2).sum()),
                "largest_weight_share_of_one_slide": float(weight.max() / weight.sum()),
                "weight_share_of_ten_heaviest_slides": float(
                    np.sort(weight)[-10:].sum() / weight.sum()
                ),
                "coverage_of_reference": float((pl[0] * common[0]).sum()),
                "richer_weight_in_strata_of_the_reference": float(
                    (pg * (pl[0] > 0)).sum()
                ),
                "strata_of_reference": int((pl[0] > 0).sum()),
                "strata_of_richer": int(common[0].sum()),
            }
        )
    return rows


def bin_rows(
    config: DictConfig,
    sg: dict,
    info: dict,
    H: NDArray,
    P: NDArray,
    Cs: dict[str, NDArray],
    Ms: dict[str, NDArray],
    counts: dict,
    level: float,
) -> list[dict]:
    """Median logit and share called by local bin and slide group (every slide weight 1)."""
    grid = grid_of(config)
    rows, S, K = [], P.shape[1], grid[2]
    for g in map(str, config.sl.reported_groups):
        r, M = sg["rows"][g], Ms[g]
        Hg = (M.astype(np.float32) @ H[r]).reshape(len(M), S, K).astype(np.float64)
        shown = {MEDIAN_LOGIT: hist_quantile(Hg, grid)}
        with np.errstate(invalid="ignore", divide="ignore"):
            shown |= {
                CALLED.format(point): (M @ C[r]) / (M @ P[r]) for point, C in Cs.items()
            }
        for s in range(S):
            if counts["nuclei"][g][s] == 0:
                continue
            end = "]" if s == S - 1 else ")"
            head = {**info, "slide_group": g}
            head |= {"bin": f"[{s / S:g}, {(s + 1) / S:g}{end}"}
            head |= {"nuclei": int(counts["nuclei"][g][s])}
            head |= {"slides": int(counts["slides"][g][s])}
            for q, v in shown.items():
                rows.append(
                    uc.row({**head, "quantity": q}, v[:, s][0], v[1:, s], level)
                )
    return rows


def median_check(
    config: DictConfig, vectors: dict, z: NDArray, w: NDArray, in_group: dict
) -> float:
    """Largest difference of a group's histogram median to its exact weighted median."""
    sl = config.sl
    ref = str(sl.references[0])
    richer = richer_than(list(map(str, sl.reported_groups)), ref)
    binned = {g: vectors[(ref, g)][(LOGIT, RICHER, 0.5)][0] for g in richer}
    binned[ref] = vectors[(ref, richer[0])][(LOGIT, REFERENCE, 0.5)][0]
    return max(
        abs(exact_weighted_median(z[in_group[g]], w[in_group[g]]) - float(v))
        for g, v in binned.items()
    )


def seed_separation(sg: dict, z: NDArray) -> float:
    """Class separation of one seed: the median over the usable slides (point value)."""
    pos, neg = sg["populations"][CARCINOMA], sg["populations"][BENIGN]
    d = []
    for s in sg["usable"]:
        part = slice(int(sg["starts"][s]), int(sg["starts"][s + 1]))
        d.append(np.median(z[part][pos[part]]) - np.median(z[part][neg[part]]))
    return float(np.median(d))


def class_rows(
    info: dict, a: dict, b: dict, separation: NDArray, level: float
) -> list[dict]:
    """Shift of the carcinoma (a) - shift of the benign epithelium (b), per quantile."""
    rows = []
    for pair, of_a in a.items():
        head = {**info, "reference_group": pair[0], "richer_group": pair[1]}
        for measure, statistic, q in of_a:
            if measure != LOGIT or statistic not in (DIFFERENCE, LEFT):
                continue
            d = of_a[(LOGIT, statistic, q)] - b[pair][(LOGIT, statistic, q)]
            row = {**head, "statistic": CLASSES.format(statistic), "quantile": q}
            rows.append(uc.row({**row, "unit": LOGIT}, d[0], d[1:], level))
            s = d / separation
            rows.append(uc.row({**row, "unit": SEPARATIONS}, s[0], s[1:], level))
        mean = (of_a[(LOGIT, LEFT, 0.5)] + b[pair][(LOGIT, LEFT, 0.5)]) / 2
        row = {**head, "statistic": CLASS_MEAN, "quantile": 0.5}
        rows.append(uc.row({**row, "unit": LOGIT}, mean[0], mean[1:], level))
        s = mean / separation
        rows.append(uc.row({**row, "unit": SEPARATIONS}, s[0], s[1:], level))
    return rows


def contrast_rows(
    config: DictConfig, models: dict, store: dict, vec: dict, level: float
) -> list[dict]:
    """Model a - model b of the difference left: class separations and share called."""
    roles = {str(m.name): str(m.role) for m in config.sl.matchings}
    rows = []
    for label, regime, a, b in model_contrasts(config, models):
        for _, matching, population in [k for k in store if k[0] == a]:
            if (b, matching, population) not in store:
                continue
            va, vb = store[(a, matching, population)], store[(b, matching, population)]
            for pair in va:
                head = {"model": label, "regime": regime, "population": population}
                head |= {"matching": matching, "matching_role": roles[matching]}
                head |= {"reference_group": pair[0], "richer_group": pair[1]}
                for measure, statistic, q in va[pair]:
                    key = (measure, statistic, q)
                    if statistic != LEFT or key not in vb[pair]:
                        continue
                    row = {**head, "measure": measure, "statistic": LEFT}
                    row |= {"quantile": np.nan if q is None else q}
                    if measure == LOGIT:
                        d = (
                            va[pair][key] / vec[a]["separation"]
                            - vb[pair][key] / vec[b]["separation"]
                        )
                        row |= {"unit": SEPARATIONS}
                    else:
                        d = va[pair][key] - vb[pair][key]
                        row |= {"unit": RATE}
                    rows.append(uc.row(row, d[0], d[1:], level))
    return rows


def matched_tables(
    config: DictConfig,
    sg: dict,
    nuc: dict,
    models: dict,
    vec: dict,
    W: NDArray,
    level: float,
    checks: dict,
) -> dict[str, list[dict]]:
    sl, clip, grid = config.sl, float(config.sl.probability_clip), grid_of(config)
    groups, n = list(map(str, sl.reported_groups)), len(sg["usable"])
    low, high = str(sl.low_group), str(sl.high_group)
    pairs, neg = group_pairs(config), sg["populations"][BENIGN]
    rate = float(checks["common_false_positive_rate"])
    Ms = {g: multiplicities(W, sg["usable"][sg["rows"][g]]) for g in groups}
    Ms0 = {g: M[:1] for g, M in Ms.items()}
    z = {name: logit(m["p"], clip) for name, m in models.items()}
    cuts = {
        name: {
            point: float(logit(np.array([t]), clip)[0])
            for point, t in m["thresholds"].items()
        }
        for name, m in models.items()
    }
    out: dict[str, list[dict]] = {
        k: [] for k in ("matched", "bins", "quality", "seeds", "classes", "contrasts")
    }
    store: dict = {}
    seed_left: dict = {}
    checks["histogram_against_exact_median"] = {}
    checks["coverage"], checks["coverage_min"] = {}, {}
    for matching in sl.matchings:
        name_m, primary = str(matching.name), matching.role == "primary"
        code, S, defined = strata(nuc, matching)
        quantiles = [float(q) for q in sl.quantiles] if primary else [0.5]
        for population, mask in sg["populations"].items():
            if matching.pattern and population != CARCINOMA:
                continue
            idx, rows, w = population_rows(sg, nuc, mask & defined)
            cell = rows * S + code[idx]
            P = np.bincount(cell, weights=w, minlength=n * S).reshape(n, S)
            head = {"population": population, "matching": name_m}
            head |= {"matching_role": str(matching.role)}
            out["quality"] += quality_rows(sg, P, pairs, head)
            counts = {"nuclei": {}, "slides": {}}
            in_group = {g: np.isin(rows, sg["rows"][g]) for g in groups}
            for g in groups:
                counts["nuclei"][g] = np.bincount(code[idx][in_group[g]], minlength=S)
                held = np.unique(cell[in_group[g]])
                counts["slides"][g] = np.bincount(held % S, minlength=S)
            for name, m in models.items():
                if not primary and name in sl.variants:
                    continue
                zz = z[name][idx]
                H, Cs = histograms(zz, cuts[name], cell, w, (n, S, grid))
                vectors = matched_vectors(config, sg, H, P, Cs, Ms, S, quantiles, pairs)
                store[(name, name_m, population)] = vectors
                info = {**head, "model": m["label"], "regime": m["regime"]}
                out["matched"] += matched_rows(
                    info, vectors, vec[name]["separation"], level
                )
                for pair, o in vectors.items():
                    label = " | ".join((population, name_m, *pair))
                    c = o[(COVERAGE, COVERAGE, None)]
                    for which, value in (
                        ("coverage", float(c[0])),
                        ("coverage_min", float(np.nanmin(c))),
                    ):
                        checks[which][label] = min(value, checks[which].get(label, 1.0))
                if name_m == str(sl.display_matching):
                    shown = {"population": population, "model": m["label"]}
                    shown |= {"regime": m["regime"]}
                    out["bins"] += bin_rows(
                        config, sg, shown, H, P, Cs, Ms, counts, level
                    )
                if primary:
                    worst = median_check(config, vectors, zz, w, in_group)
                    assert worst <= grid[1], (name, population, worst)
                    key = f"{name}, {population}"
                    checks["histogram_against_exact_median"][key] = worst
                del H
                if primary:  # every seed at its own threshold of the common rate
                    for seed, ps in m["seeds"].items():
                        t = float(np.quantile(ps[neg], 1 - rate))
                        cut = {COMMON: float(logit(np.array([t]), clip)[0])}
                        H, Cs = histograms(
                            logit(ps[idx], clip), cut, cell, w, (n, S, grid)
                        )
                        v = matched_vectors(
                            config, sg, H, P, Cs, Ms0, S, [0.5], [(low, high)]
                        )
                        seed_left[(name, seed, population)] = {
                            k: float(x[0]) for k, x in v[(low, high)].items()
                        }
                        del H
                print(f"{name_m}, {population}, {m['label']}: done", flush=True)
    primary_name = next(str(m.name) for m in sl.matchings if m.role == "primary")
    for name, m in models.items():
        info = {"model": m["label"], "regime": m["regime"], "matching": primary_name}
        out["classes"] += class_rows(
            info,
            store[(name, primary_name, CARCINOMA)],
            store[(name, primary_name, BENIGN)],
            vec[name]["separation"],
            level,
        )
        for seed, ps in m["seeds"].items():
            sep = seed_separation(sg, logit(ps, clip))
            row = {"model": m["label"], "seed_run": seed, "class_separation": sep}
            row |= {"reference_group": low, "richer_group": high}
            for population in (CARCINOMA, BENIGN):
                v = seed_left[(name, seed, population)]
                called = CALLED.format(COMMON)
                row |= {
                    f"{population}: difference (logit)": v[(LOGIT, DIFFERENCE, 0.5)],
                    f"{population}: difference left (logit)": v[(LOGIT, LEFT, 0.5)],
                    f"{population}: difference left (class separations)": v[
                        (LOGIT, LEFT, 0.5)
                    ]
                    / sep,
                    f"{population}: called, difference": v[(called, DIFFERENCE, None)],
                    f"{population}: called, difference left": v[(called, LEFT, None)],
                }
            out["seeds"].append(row)
    out["contrasts"] = contrast_rows(config, models, store, vec, level)
    return out


# --------------------------------------------------------------------------
# part 3: the tissue between the radii (rings)
# --------------------------------------------------------------------------


def ring_counts(config: DictConfig, nuc: dict) -> tuple[NDArray, NDArray]:
    """Per nucleus: the other nuclei and the carcinoma nuclei among them within each radius.

    Exact, on the GPU, as the stored shares (carcinoma_shares of context_transplant); cached.
    """
    r = config.sl.rings
    radii = [float(v) for v in r.radii_um]
    out = Path(str(r.cache_dir))
    out.mkdir(parents=True, exist_ok=True)
    paths = (out / "others_within.npy", out / "carcinoma_within.npy")
    meta = out / "radii.json"
    data, y, slide = nuc["data"], nuc["y"], nuc["slide"]
    if all(p.exists() for p in (*paths, meta)):
        assert json.loads(meta.read_text()) == {"radii_um": radii, "nuclei": len(y)}
        return np.load(paths[0]), np.load(paths[1])
    xy = rf.centroids(config, data)
    starts = np.r_[0, np.cumsum(np.bincount(slide, minlength=len(data["slides"])))]
    edges = torch.as_tensor(radii, dtype=torch.float64, device="cuda")
    n_in = np.zeros((len(y), len(radii)), np.int32)
    c_in = np.zeros((len(y), len(radii)), np.int32)
    chunk = int(r.query_chunk)
    for s in range(len(data["slides"])):
        lo, hi = int(starts[s]), int(starts[s + 1])
        pts = torch.as_tensor(xy[lo:hi], device="cuda")
        lab = torch.as_tensor(y[lo:hi] == 1, device="cuda")
        for q0 in range(0, hi - lo, chunk):
            q = torch.arange(q0, min(q0 + chunk, hi - lo), device="cuda")
            d = torch.cdist(pts[q], pts)
            n = torch.stack([(d <= e).sum(1) for e in edges], 1) - 1
            c = torch.stack([((d <= e) & lab).sum(1) for e in edges], 1)
            c = c - lab[q].long()[:, None]  # itself excluded
            n_in[lo + q0 : lo + q0 + len(q)] = n.int().cpu().numpy()
            c_in[lo + q0 : lo + q0 + len(q)] = c.int().cpu().numpy()
        if s % 100 == 0:
            print(f"ring counts: slide {s} of {len(data['slides'])}", flush=True)
    np.save(paths[0], n_in)
    np.save(paths[1], c_in)
    meta.write_text(json.dumps({"radii_um": radii, "nuclei": len(y)}))
    return n_in, c_in


def ring_strata(config: DictConfig, nuc: dict, n_in: NDArray, c_in: NDArray) -> dict:
    """Nested strata: the share within the first radius, then one ring after the other."""
    r = config.sl.rings
    radii = [float(v) for v in r.radii_um]
    inner_edges = [float(e) for e in r.inner_edges]
    ring_edges = [float(e) for e in r.ring_edges]
    n_in, c_in = n_in.astype(np.int64), c_in.astype(np.int64)
    inner = nuc["share"][radii[0]].astype(np.float64)
    defined = np.isfinite(inner)
    mine = c_in[:, 0] / np.maximum(n_in[:, 0], 1)
    assert np.array_equal(n_in[:, 0] > 0, defined), "nuclei without neighbors"
    assert np.allclose(mine[defined], inner[defined], atol=1e-6), "stored shares"
    b1 = len(ring_edges) + 2  # one more bin for a ring without nuclei
    code = np.digitize(np.nan_to_num(inner), inner_edges)
    shares = {f"within {radii[0]:g} um": inner}
    names = [f"within {radii[0]:g} um"]
    for j in range(1, len(radii)):
        nr, cr = n_in[:, j] - n_in[:, j - 1], c_in[:, j] - c_in[:, j - 1]
        share = np.where(nr > 0, cr / np.maximum(nr, 1), np.nan)
        ring = f"ring {radii[j - 1]:g}-{radii[j]:,.0f} um"
        shares[f"in the {ring}"] = share
        names.append(f"+ {ring}")
        b = np.digitize(np.nan_to_num(share), ring_edges)
        code = code * b1 + np.where(nr > 0, b, len(ring_edges) + 1)
    slide, y = nuc["slide"], nuc["y"]
    total = np.bincount(slide)[slide]
    carcinoma = np.bincount(slide, weights=y == 1).astype(np.int64)[slide]
    nf, cf = total - 1 - n_in[:, -1], carcinoma - (y == 1) - c_in[:, -1]
    assert (nf >= 0).all() and (cf >= 0).all()
    shares[f"beyond {radii[-1]:,.0f} um"] = np.where(
        nf > 0, cf / np.maximum(nf, 1), np.nan
    )
    rings = len(radii) - 1
    return {
        "code": code,
        "strata": (len(inner_edges) + 1) * b1**rings,
        "defined": defined,
        "shares": shares,
        # level: the number of finest strata in one stratum of the level
        "levels": {name: b1 ** (rings - j) for j, name in enumerate(names)},
    }


def level_weights(Pl: NDArray, Pg: NDArray, width: int) -> NDArray:
    """Weights of the finest strata that match the richer group at one level.

    They give the richer group (Pg) the reference's distribution (Pl) over the strata of a
    level, each `width` finest strata wide.
    """
    R = Pl.shape[0]
    a = Pl.reshape(R, -1, width).sum(-1)
    b = Pg.reshape(R, -1, width).sum(-1)
    return np.repeat(reweighting(a, b)[0], width, axis=1)


def ring_vectors(
    config: DictConfig,
    sg: dict,
    H: NDArray,
    P: NDArray,
    C: NDArray,
    Ms: dict[str, NDArray],
    st: dict,
    pairs: list[tuple[str, str]],
) -> dict[tuple[str, str], dict[tuple[str, str], NDArray]]:
    """Per pair of groups: what is left at every level, read on the same nuclei."""
    grid = grid_of(config)
    K, S, chunk = grid[2], int(st["strata"]), int(config.sl.resample_chunk)
    levels = st["levels"]
    first = next(iter(levels))
    n_rep = len(next(iter(Ms.values())))
    used = [g for g in Ms if any(g in p for p in pairs)]
    out: dict = {p: {} for p in pairs}

    def put(pair: tuple, key: tuple, part: slice, v: NDArray) -> None:
        out[pair].setdefault(key, np.full(n_rep, np.nan))[part] = v

    of_group = {g: H[sg["rows"][g]] for g in used}
    for b0 in range(0, n_rep, chunk):
        part = slice(b0, min(b0 + chunk, n_rep))
        agg = {}
        for g in used:
            rows, M = sg["rows"][g], Ms[g][part]
            Hg = (M.astype(np.float32) @ of_group[g]).reshape(len(M), S, K)
            agg[g] = (Hg, M @ P[rows], M @ C[rows])
        with np.errstate(invalid="ignore", divide="ignore"):
            for ref, g in pairs:
                (Hl, Pl, Cl), (Hg, Pg, Cg) = agg[ref], agg[g]
                # the matching within the first radius on all nuclei, on these strata
                w0 = levels[first]
                a = Pl.reshape(len(Pl), -1, w0).sum(-1)
                b = Pg.reshape(len(Pg), -1, w0).sum(-1)
                ratio, common, _ = reweighting(a, b)
                wf, cf = np.repeat(ratio, w0, 1), np.repeat(common, w0, 1)
                key = ALL_NUCLEI.format(first.split()[1])
                left = hist_quantile(over_strata(Hg, wf), grid) - hist_quantile(
                    over_strata(Hl, cf), grid
                )
                put((ref, g), (LOGIT, key), part, left)
                left = (Cg * wf).sum(1) / (Pg * wf).sum(1) - (Cl * cf).sum(1) / (
                    Pl * cf
                ).sum(1)
                put((ref, g), (RATE, key), part, left)
                # the same nuclei at every level: the finest strata that both groups hold
                both = (Pl > 0) & (Pg > 0)
                Pl_r, Pg_r = Pl * both, Pg * both
                m_ref = hist_quantile(over_strata(Hl, both), grid)
                c_ref = (Cl * both).sum(1) / Pl_r.sum(1)
                m_raw = hist_quantile(over_strata(Hg, both), grid)
                c_raw = (Cg * both).sum(1) / Pg_r.sum(1)
                put((ref, g), (LOGIT, SAME_NUCLEI), part, m_raw - m_ref)
                put((ref, g), (RATE, SAME_NUCLEI), part, c_raw - c_ref)
                put(
                    (ref, g),
                    (SHARE, COVERAGE_OF.format(REFERENCE)),
                    part,
                    Pl_r.sum(1) / Pl.sum(1),
                )
                put(
                    (ref, g),
                    (SHARE, COVERAGE_OF.format(RICHER)),
                    part,
                    Pg_r.sum(1) / Pg.sum(1),
                )
                for name, width in levels.items():
                    w2 = level_weights(Pl_r, Pg_r, width) * both
                    m = hist_quantile(over_strata(Hg, w2), grid)
                    c = (Cg * w2).sum(1) / (Pg * w2).sum(1)
                    put((ref, g), (LOGIT, LEFT_AT.format(name)), part, m - m_ref)
                    put((ref, g), (RATE, LEFT_AT.format(name)), part, c - c_ref)
        del agg
    return out


def balance_rows(
    sg: dict, P: NDArray, means: dict, st: dict, pairs: list, population: str
) -> list[dict]:
    """Point values: mean shares of the compared nuclei at every level, and the slide weights."""
    rows = []
    for ref, g in pairs:
        Pl, Pg = P[sg["rows"][ref]].sum(0)[None], P[sg["rows"][g]].sum(0)[None]
        both = (Pl > 0) & (Pg > 0)
        Pl_r, Pg_r = Pl * both, Pg * both
        samples = {REFERENCE: (ref, both[0].astype(float))}
        samples[f"{RICHER}, not matched"] = (g, both[0].astype(float))
        for name, width in st["levels"].items():
            weight = (level_weights(Pl_r, Pg_r, width) * both)[0]
            samples[f"{RICHER}, matched {name}"] = (g, weight)
        for sample, (group, w2) in samples.items():
            r = sg["rows"][group]
            weight = P[r] @ w2
            row = {"population": population, "reference_group": ref}
            row |= {"richer_group": g, "sample": sample}
            row |= {"slides_with_weight": int((weight > 0).sum())}
            row |= {"effective_slides": float(weight.sum() ** 2 / (weight**2).sum())}
            row |= {
                "largest_weight_share_of_one_slide": float(weight.max() / weight.sum())
            }
            row |= {
                "share_of_the_group_in_the_common_strata": float(
                    (Pl_r.sum() / Pl.sum()) if group == ref else (Pg_r.sum() / Pg.sum())
                )
            }
            for key, (num, den) in means.items():
                row[f"mean carcinoma share {key}"] = float(
                    (num[r].sum(0) * w2).sum() / (den[r].sum(0) * w2).sum()
                )
            rows.append(row)
    return rows


def ring_statement(config: DictConfig, balance: list[dict]) -> dict:
    """Per (population, reference, richer group): whether the stated rule allows a statement."""
    r, out = config.sl.rings, {}
    for row in balance:
        key = (row["population"], row["reference_group"], row["richer_group"])
        entry = out.setdefault(key, {})
        if row["sample"] == REFERENCE:
            entry["reference_coverage"] = row["share_of_the_group_in_the_common_strata"]
        elif row["sample"].startswith(f"{RICHER}, matched"):  # the last is the finest
            entry["effective_slides"] = row["effective_slides"]
            entry["richer_share"] = row["share_of_the_group_in_the_common_strata"]
    for entry in out.values():
        entry["statement"] = bool(
            entry["reference_coverage"] >= float(r.min_reference_coverage)
            and entry["effective_slides"] >= float(r.min_effective_slides)
        )
    return out


def ring_tables(
    config: DictConfig,
    sg: dict,
    nuc: dict,
    models: dict,
    vec: dict,
    W: NDArray,
    level: float,
    checks: dict,
) -> dict[str, list[dict]]:
    """Part 3: every model at the common false-positive rate, on the nested ring strata."""
    sl, clip, grid = config.sl, float(config.sl.probability_clip), grid_of(config)
    groups, n = list(map(str, sl.reported_groups)), len(sg["usable"])
    pairs, control = group_pairs(config), str(sl.rings.control)
    st = ring_strata(config, nuc, *ring_counts(config, nuc))
    S, code, names = int(st["strata"]), st["code"], list(st["levels"])
    assert code.max() < S
    Ms = {g: multiplicities(W, sg["usable"][sg["rows"][g]]) for g in groups}
    store, balance = {}, []
    for population, mask in sg["populations"].items():
        idx, rows, w = population_rows(sg, nuc, mask & st["defined"])
        cell = rows * S + code[idx]
        P = np.bincount(cell, weights=w, minlength=n * S).reshape(n, S)
        means = {}
        for key, share in st["shares"].items():
            v = share[idx]
            num = np.bincount(cell, weights=w * np.nan_to_num(v), minlength=n * S)
            den = np.bincount(cell, weights=w * np.isfinite(v), minlength=n * S)
            means[key] = (num.reshape(n, S), den.reshape(n, S))
        balance += balance_rows(sg, P, means, st, pairs, population)
        for name, m in models.items():
            cut = float(logit(np.array([m["thresholds"][COMMON]]), clip)[0])
            H, Cs = histograms(
                logit(m["p"][idx], clip), {COMMON: cut}, cell, w, (n, S, grid)
            )
            store[(name, population)] = ring_vectors(
                config, sg, H, P, Cs[COMMON], Ms, st, pairs
            )
            del H
            print(f"rings, {population}, {m['label']}: done", flush=True)
    statement = ring_statement(config, balance)
    checks["rings"] = {
        "strata": S,
        "levels": names,
        "nuclei_without_nuclei": {
            k: int((~np.isfinite(v)).sum()) for k, v in st["shares"].items()
        },
        "statement": {" | ".join(k): v for k, v in statement.items()},
    }

    def scaled(name: str, population: str, pair: tuple, key: tuple) -> NDArray:
        """A vector in class separations (logits) or as it is (rates)."""
        if population == BOTH:
            return (
                scaled(name, CARCINOMA, pair, key) + scaled(name, BENIGN, pair, key)
            ) / 2
        v = store[(name, population)][pair][key]
        return v / vec[name]["separation"] if key[0] == LOGIT else v

    def allowed(population: str, pair: tuple) -> bool:
        populations = (CARCINOMA, BENIGN) if population == BOTH else (population,)
        return all(statement[(p, *pair)]["statement"] for p in populations)

    table, contrasts = [], []
    keys = list(next(iter(store.values()))[pairs[0]])
    lefts = [LEFT_AT.format(name) for name in names]
    every = ALL_NUCLEI.format(names[0].split()[1])
    for name, m in models.items():
        for pair in pairs:
            for population in (CARCINOMA, BENIGN, BOTH):
                # the two classes are averaged in class separations only
                units = (LOGIT,) if population == BOTH else (LOGIT, RATE)
                head = {"model": m["label"], "regime": m["regime"]}
                head |= {"population": population, "reference_group": pair[0]}
                head |= {"richer_group": pair[1]}
                head |= {"statement": allowed(population, pair)}
                for unit, statistic in keys:
                    if population == BOTH and unit != LOGIT:
                        continue
                    if unit == LOGIT and population != BOTH:
                        v = store[(name, population)][pair][(unit, statistic)]
                        row = {**head, "statistic": statistic, "unit": LOGIT}
                        table.append(uc.row(row, v[0], v[1:], level))
                    v = scaled(name, population, pair, (unit, statistic))
                    row = {**head, "statistic": statistic}
                    row |= {"unit": SEPARATIONS if unit == LOGIT else unit}
                    table.append(uc.row(row, v[0], v[1:], level))
                for unit in units:
                    base = scaled(name, population, pair, (unit, lefts[0]))
                    for other, level_name in zip(lefts[1:], names[1:], strict=True):
                        d = scaled(name, population, pair, (unit, other)) - base
                        row = {**head, "statistic": CHANGE.format(level_name, names[0])}
                        row |= {"unit": SEPARATIONS if unit == LOGIT else unit}
                        table.append(uc.row(row, d[0], d[1:], level))
                with np.errstate(invalid="ignore", divide="ignore"):
                    s = scaled(name, population, pair, (LOGIT, lefts[-1])) / scaled(
                        name, population, pair, (LOGIT, lefts[0])
                    )
                row = {**head, "statistic": f"{SHARE_LEFT} after {names[-1]}"}
                table.append(uc.row({**row, "unit": SHARE}, s[0], s[1:], level))
                if name == control:
                    continue
                label = MINUS.format(m["label"], models[control]["label"])
                head = {**head, "model": label}
                for unit in units:
                    d = {
                        k: scaled(name, population, pair, (unit, k))
                        - scaled(control, population, pair, (unit, k))
                        for k in (every, *lefts)
                    }
                    shown = SEPARATIONS if unit == LOGIT else unit
                    for k, v in d.items():
                        row = {**head, "statistic": k, "unit": shown}
                        contrasts.append(uc.row(row, v[0], v[1:], level))
                    for other, level_name in zip(lefts[1:], names[1:], strict=True):
                        v = d[other] - d[lefts[0]]
                        row = {**head, "statistic": CHANGE.format(level_name, names[0])}
                        row |= {"unit": shown}
                        contrasts.append(uc.row(row, v[0], v[1:], level))
                    if unit == LOGIT:
                        with np.errstate(invalid="ignore", divide="ignore"):
                            s = d[lefts[-1]] / d[lefts[0]]
                        row = {**head, "statistic": f"{SHARE_LEFT} after {names[-1]}"}
                        row |= {"unit": SHARE}
                        contrasts.append(uc.row(row, s[0], s[1:], level))
    return {"rings": table, "ring_balance": balance, "ring_contrasts": contrasts}
