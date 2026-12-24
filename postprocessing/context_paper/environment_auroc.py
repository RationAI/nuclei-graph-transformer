# ruff: noqa: N803  (W, X, U, G as in the formulas they implement)
"""Nuclei or tissue environments: AUROC inside and across surroundings bins (context paper).

Asks what a nucleus-level AUROC rewards. Every test nucleus has an environment, the carcinoma
share among the other nuclei within 450 um in ten bins, and every pair of a carcinoma and a
benign nucleus is sorted by the bins of its two nuclei.

Per configuration (outline and texture tokens, with and without context; stored test
predictions): calls by bin at the validation threshold, the AUROC matrix across bins, the
pooled AUROC as the sum of its cells, recall at a common false-positive rate over the whole
negative population and inside each bin, and the same-bin AUROC with narrower bins. Differences
between the model with and the model without context are paired on nuclei and slide resamples.

    python -m postprocessing.context_paper.environment_auroc
"""

import json
from pathlib import Path

import hydra
import numpy as np
import pandas as pd
from mlflow.artifacts import download_artifacts
from numpy.typing import NDArray
from omegaconf import DictConfig, OmegaConf
from rationai.mlkit import autolog, with_cli_args
from rationai.mlkit.lightning.loggers import MLFlowLogger
from sklearn.metrics import roc_auc_score

import postprocessing.context_paper.untouched_concepts as uc
import postprocessing.transplants.context_transplant as ct_mod
import postprocessing.transplants.context_transplant_analysis as cta
from postprocessing.common import results_folder
from postprocessing.context_paper.transplant_concepts import md_table
from postprocessing.privacy import check_private
from postprocessing.stats import interaction_rows


ALL_CARCINOMA, ALL_OTHER = "all carcinoma", "all other nuclei"
TEN, THREE, ALL = "ten bins", "three groups", "all surroundings"
POOLED = "all pairs (pooled AUROC)"
SAME = "same bin"
HIGHER = "carcinoma nucleus in the higher bin"
LOWER = "carcinoma nucleus in the lower bin"
OFFSET = "benign bin - carcinoma bin = {:+d}"
AUROC, PAIR_SHARE = "AUROC", "share of all pairs"
CONTRIBUTION = "contribution to the pooled AUROC"
RULE, SHARE_SCORE = "rule that knows only the bin", "surroundings share as the score"
DIFF = "with context - without context"
OWN, WHOLE, INSIDE = (
    "each model at its own validation threshold",
    "one threshold for the whole negative population",
    "one threshold inside each group",
)
OWN_POINT = "rate of the model with context at its validation threshold"
RECALL, FPR, YOUDEN = "recall", "false-positive rate", "recall - false-positive rate"
CALLED = "called carcinoma"
SAME_BIN_AUROC = "AUROC of the same-bin pairs"
TABLES = ("calls", "matrix", "parts", "matched")
Stat = tuple[dict, NDArray]  # a row's description; its point value, then the replicates


# --------------------------------------------------------------------------
# inputs
# --------------------------------------------------------------------------


def populations(nuc: dict) -> dict[str, NDArray[np.bool_]]:
    y = nuc["y"]
    assert set(np.unique(y).tolist()) <= {0, 1}
    return {**nuc["populations"], ALL_CARCINOMA: y == 1, ALL_OTHER: y == 0}


def load_models(config: DictConfig, nuc: dict, checks: dict) -> dict:
    """Seed probabilities, their mean and the validation threshold of every configuration."""
    ea, y = config.ea, nuc["y"]
    stored = json.loads(Path(download_artifacts(ea.thresholds)).read_text())
    groups = pd.read_csv(download_artifacts(config.ct.groups_thresholds))
    groups = groups.set_index("configuration")["threshold"]
    ref = pd.read_csv(download_artifacts(config.ut.groups_metrics))
    ref = ref[ref["section"] == "overall"].set_index(["configuration", "metric"])
    out, checks["models"] = {}, {}
    for name, m in ea.models.items():
        entry = stored[m.threshold_key]
        assert [r["eval_run"] for r in entry["runs"]] == list(m.eval_runs), name
        threshold = float(entry["threshold"])
        seeds = uc.stored_probabilities(config, nuc["data"], list(m.eval_runs))
        p = np.mean(np.stack(seeds).astype(np.float64), 0)
        call = p >= threshold
        rates = {
            "recall": 100 * float(call[y == 1].mean()),
            "specificity": 100 * float((~call[y == 0]).mean()),
        }
        info = {
            "threshold_seed_mean_probability": threshold,
            "validation_recall": float(entry["validation"]["recall"]),
            "validation_false_positive_rate": float(entry["validation"]["FPR"]),
            **{f"{k}_pct": v for k, v in rates.items()},
        }
        if name in ea.groups_names:
            g = ea.groups_names[name]
            assert abs(threshold - float(groups[g])) < float(ea.threshold_tolerance)
            diff = max(
                abs(v - float(ref.loc[(g, k), "value_pct"])) for k, v in rates.items()
            )
            assert diff < 1e-6, (name, rates)
            info["max_abs_diff_to_groups_run_pct"] = diff
        checks["models"][name] = info
        out[name] = {
            "label": str(m.label),
            "regime": str(m.regime),
            "context": bool(m.context),
            "p": p,
            "seeds": dict(zip([r[:8] for r in m.eval_runs], seeds, strict=True)),
            "threshold": threshold,
        }
        print(f"{name}: stored predictions loaded", flush=True)
    return out


def score_bins(
    score: NDArray, n_bins: int, extra_edges: list[float]
) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
    """Bin of every score: pooled quantiles of the finite scores, `extra_edges` are edges too.

    bin = number of edges <= score, so `score >= an edge` is `bin > the edge's index`.
    """
    q = np.quantile(score[np.isfinite(score)], np.arange(1, n_bins) / n_bins)
    edges = np.unique(np.r_[q, np.asarray(extra_edges, np.float64)])
    return np.searchsorted(edges, score, side="right").astype(np.int64), edges


# --------------------------------------------------------------------------
# histograms of one population, and what is read from them
# --------------------------------------------------------------------------


class Groups:
    """Score histograms of one population by its surroundings.

    `x[grouping]` has shape (1 + resamples, groups, score bins): the counts of the test set and
    then those of every slide resample.
    """

    def __init__(
        self,
        config: DictConfig,
        nuc: dict,
        W: NDArray,
        r: float,
        sb: NDArray,
        nb: int,
        mask: NDArray,
    ) -> None:
        ea = config.ea
        group, slide = nuc["bin"][r], nuc["slide"]
        n_s, n_g = W.shape[1], len(nuc["bin_labels"])
        idx = np.flatnonzero(mask & (group >= 0))
        cell = (slide[idx] * n_g + group[idx]) * nb + sb[idx]
        H = np.bincount(cell, minlength=n_s * n_g * nb).astype(np.float64)
        H = H.reshape(n_s, n_g * nb)
        X = np.concatenate([H.sum(0, keepdims=True), W @ H]).reshape(-1, n_g, nb)
        per_slide = H.reshape(n_s, n_g, nb).sum(-1)
        members = {
            TEN: [[g] for g in range(n_g)],
            THREE: [list(v) for v in ea.coarse.values()],
            ALL: [list(range(n_g))],
        }
        self.labels = {TEN: list(nuc["bin_labels"]), THREE: list(ea.coarse), ALL: [ALL]}
        self.x, self.nuclei, self.slides, self.sparse = {}, {}, {}, {}
        for grouping, sets in members.items():
            self.x[grouping] = (
                X if grouping == TEN else np.stack([X[:, s].sum(1) for s in sets], 1)
            )
            count = np.stack([per_slide[:, s].sum(1) for s in sets], 1)
            self.nuclei[grouping] = count.sum(0).astype(np.int64)
            self.slides[grouping] = (count > 0).sum(0)
            self.sparse[grouping] = (
                self.nuclei[grouping] < int(ea.min_group_nuclei)
            ) | (self.slides[grouping] < int(ea.min_group_slides))


def called(X: NDArray, cut: int) -> NDArray:
    """Share of each group at or above the threshold (score bins `cut` and higher)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return X[..., cut:].sum(-1) / X.sum(-1)


def pair_counts(X1: NDArray, X0: NDArray) -> NDArray:
    """U[b, i, j]: pairs (carcinoma of group i, benign of group j) the carcinoma nucleus wins.

    Equal score bins count one half.
    """
    C0 = np.cumsum(X0, -1) - 0.5 * X0
    return np.matmul(X1, C0.transpose(0, 2, 1))


def relations(n: int) -> dict[str, NDArray[np.bool_]]:
    i, j = np.indices((n, n))
    return {POOLED: i >= 0, SAME: i == j, HIGHER: i > j, LOWER: i < j}


def matrix_stats(P: Groups, N: Groups, grouping: str) -> tuple[list[Stat], dict]:
    """AUROC, pair share and contribution of every cell (carcinoma group, benign group)."""
    X1, X0 = P.x[grouping], N.x[grouping]
    U = pair_counts(X1, X0)
    pairs = X1.sum(-1)[:, :, None] * X0.sum(-1)[:, None, :]
    total = pairs.sum((1, 2))
    rel = relations(U.shape[1])
    sparse = P.sparse[grouping][:, None] | N.sparse[grouping][None, :]
    stats: list[Stat] = []
    with np.errstate(invalid="ignore", divide="ignore"):
        for i, a in enumerate(P.labels[grouping]):
            for j, b in enumerate(N.labels[grouping]):
                info = {
                    "grouping": grouping,
                    "carcinoma_group": a,
                    "benign_group": b,
                    "relation": next(k for k in (SAME, HIGHER, LOWER) if rel[k][i, j]),
                    "nuclei_carcinoma": int(P.nuclei[grouping][i]),
                    "nuclei_benign": int(N.nuclei[grouping][j]),
                    "slides_carcinoma": int(P.slides[grouping][i]),
                    "slides_benign": int(N.slides[grouping][j]),
                    "sparse": bool(sparse[i, j]),
                }
                stats += [
                    ({**info, "quantity": AUROC}, U[:, i, j] / pairs[:, i, j]),
                    ({**info, "quantity": PAIR_SHARE}, pairs[:, i, j] / total),
                    ({**info, "quantity": CONTRIBUTION}, U[:, i, j] / total),
                ]
    return stats, {"U": U, "pairs": pairs, "total": total, "sparse": sparse}


def part_stats(m: dict) -> list[Stat]:
    """The pooled AUROC and its parts by the relation and by the offset of the two bins."""
    U, pairs, total, sparse = m["U"], m["pairs"], m["total"], m["sparse"]
    n = U.shape[1]
    i, j = np.indices((n, n))
    masks = dict(relations(n))
    for d in range(1 - n, n):
        masks[OFFSET.format(d)] = (j - i) == d
    stats: list[Stat] = []
    with np.errstate(invalid="ignore", divide="ignore"):
        for part, mask in masks.items():
            u, p = U[:, mask].sum(-1), pairs[:, mask].sum(-1)
            in_sparse = float(pairs[0][mask & sparse].sum())
            info = {
                "part": part,
                "sparse_pair_share": in_sparse / float(p[0]) if p[0] > 0 else 0.0,
            }
            stats += [
                ({**info, "quantity": AUROC}, u / p),
                ({**info, "quantity": PAIR_SHARE}, p / total),
                ({**info, "quantity": CONTRIBUTION}, u / total),
            ]
    return stats


def rule_counts(m: dict) -> dict:
    """Pair counts of a rule that knows only the bin: the higher bin wins, the same bin ties."""
    rel = relations(m["U"].shape[1])
    win = rel[HIGHER] + 0.5 * rel[SAME]
    return {**m, "U": m["pairs"] * win[None]}


def top_cumulative(X: NDArray) -> NDArray:
    """G[..., k]: share of each group in its k highest score bins, k = 0 .. score bins."""
    c = np.cumsum(X[..., ::-1], -1)
    with np.errstate(invalid="ignore", divide="ignore"):
        g = c / c[..., -1:]
    return np.concatenate([np.zeros_like(g[..., :1]), g], -1)


def cut_at(G0: NDArray, target: NDArray | float) -> tuple[NDArray, NDArray]:
    """Where on the score axis the share of `G0` above equals `target` (linear inside a bin)."""
    t = np.broadcast_to(np.asarray(target, np.float64), G0.shape[:-1])[..., None]
    k = (t >= G0).sum(-1, keepdims=True) - 1
    ok = (k >= 0) & (k < G0.shape[-1] - 1)
    k = np.clip(k, 0, G0.shape[-1] - 2)
    lo, hi = np.take_along_axis(G0, k, -1), np.take_along_axis(G0, k + 1, -1)
    with np.errstate(invalid="ignore", divide="ignore"):
        frac = np.where(ok, (t - lo) / (hi - lo), np.nan)
    return k, frac


def share_above(G: NDArray, k: NDArray, frac: NDArray) -> NDArray:
    shape = (*G.shape[:-1], 1)
    k, frac = np.broadcast_to(k, shape), np.broadcast_to(frac, shape)
    lo, hi = np.take_along_axis(G, k, -1), np.take_along_axis(G, k + 1, -1)
    return (lo + frac * (hi - lo))[..., 0]


def matched_stats(
    config: DictConfig, P: Groups, N: Groups, cut: int, reference: dict | None
) -> tuple[list[Stat], dict]:
    """Recall and false-positive rate at the own threshold and at common false-positive rates.

    `reference`: the false-positive rates of the regime's model with context at its own
    threshold (None for that model, which then keeps its operating point).
    """
    targets: dict[str, float | None] = {OWN_POINT: None}
    targets |= {f"{float(a):g}": float(a) for a in config.ea.fpr_targets}
    G0_all = top_cumulative(N.x[ALL])
    stats: list[Stat] = []
    own: dict[str, NDArray] = {}
    for grouping in (TEN, THREE, ALL):
        G1, G0 = top_cumulative(P.x[grouping]), top_cumulative(N.x[grouping])
        recall_own, fpr_own = called(P.x[grouping], cut), called(N.x[grouping], cut)
        own[grouping] = fpr_own
        sparse = P.sparse[grouping] | N.sparse[grouping]

        def add(
            matching: str,
            target: str,
            values: dict[str, NDArray],
            grouping: str = grouping,
            sparse: NDArray = sparse,
        ) -> None:
            for g, label in enumerate(P.labels[grouping]):
                info = {
                    "matching": matching,
                    "target": target,
                    "grouping": grouping,
                    "group": label,
                    "nuclei_carcinoma": int(P.nuclei[grouping][g]),
                    "nuclei_benign": int(N.nuclei[grouping][g]),
                    "sparse": bool(sparse[g]),
                }
                stats.extend(
                    ({**info, "quantity": q}, v[:, g]) for q, v in values.items()
                )

        at_own = {RECALL: recall_own, FPR: fpr_own}
        add(OWN, "none", {**at_own, YOUDEN: recall_own - fpr_own})
        for matching in (WHOLE, INSIDE):
            if matching == INSIDE and grouping == ALL:
                continue  # the same as one threshold for the whole population
            G0_cut = G0_all if matching == WHOLE else G0
            for target, value in targets.items():
                if value is None and reference is None:
                    add(matching, target, at_own)
                    continue
                level = value
                if value is None:
                    level = reference[ALL if matching == WHOLE else grouping]
                k, frac = cut_at(G0_cut, level)
                rates = {
                    RECALL: share_above(G1, k, frac),
                    FPR: share_above(G0, k, frac),
                }
                add(matching, target, rates)
    return stats, own


def call_stats(groups: dict[str, Groups], cut: int) -> list[Stat]:
    """Share called carcinoma per population and surroundings group."""
    stats: list[Stat] = []
    for population, g in groups.items():
        for grouping in (TEN, THREE, ALL):
            rate = called(g.x[grouping], cut)
            for k, label in enumerate(g.labels[grouping]):
                info = {
                    "population": population,
                    "grouping": grouping,
                    "group": label,
                    "nuclei": int(g.nuclei[grouping][k]),
                    "n_slides": int(g.slides[grouping][k]),
                    "quantity": CALLED,
                }
                stats.append((info, rate[:, k]))
    return stats


def model_stats(
    config: DictConfig,
    nuc: dict,
    pops: dict,
    W: NDArray,
    r: float,
    sb: NDArray,
    nb: int,
    cut: int | None,
    reference: dict | None = None,
) -> dict:
    """Every quantity of one score at one radius, as (description, vector) lists per table.

    Without `cut` (a score that has no threshold) only the AUROC tables are filled.
    """
    pairs = OmegaConf.to_container(config.ea.pairs, resolve=True)
    names = dict.fromkeys(p[k] for p in pairs for k in ("positives", "negatives"))
    groups = {n: Groups(config, nuc, W, r, sb, nb, pops[n]) for n in names}
    out: dict = {t: [] for t in TABLES} | {"rule": [], "own": {}}
    if cut is not None:
        out["calls"] = call_stats(groups, cut)
    for pair in pairs:
        key = (pair["positives"], pair["negatives"])
        P, N = groups[key[0]], groups[key[1]]

        def tag(stats: list[Stat], pair: dict = pair) -> list[Stat]:
            return [({**pair, **info}, v) for info, v in stats]

        for grouping in (TEN, THREE):
            stats, m = matrix_stats(P, N, grouping)
            out["matrix"] += tag(stats)
            if grouping == TEN:
                out["parts"] += tag(part_stats(m))
                out["rule"] += tag(part_stats(rule_counts(m)))
        if cut is not None:
            ref = None if reference is None else reference[key]
            stats, out["own"][key] = matched_stats(config, P, N, cut, ref)
            out["matched"] += tag(stats)
    return out


def emit(rows: list[dict], stats: list[Stat], info: dict, level: float) -> None:
    rows.extend(uc.row({**info, **d}, v[0], v[1:], level) for d, v in stats)


def emit_difference(
    rows: list[dict], a: list[Stat], b: list[Stat], info: dict, level: float
) -> None:
    """Rows of `a - b`, quantity by quantity (the pair shares are the same for every model)."""
    for (da, va), (db, vb) in zip(a, b, strict=True):
        assert da == db, (da, db)
        if da["quantity"] != PAIR_SHARE:
            d = va - vb
            rows.append(uc.row({**info, **da}, d[0], d[1:], level))


# --------------------------------------------------------------------------
# checks and sensitivities
# --------------------------------------------------------------------------


def exact_matrix(
    score: NDArray, group: NDArray, pos: NDArray, neg: NDArray, n_g: int
) -> NDArray[np.float64]:
    """AUROC of every cell from the sorted scores (no binning)."""
    negs = [np.sort(score[neg & (group == j)]) for j in range(n_g)]
    out = np.full((n_g, n_g), np.nan)
    for i in range(n_g):
        s = np.sort(score[pos & (group == i)])
        for j, n in enumerate(negs):
            if len(s) and len(n):
                wins = np.searchsorted(n, s, "left").sum()
                wins += np.searchsorted(n, s, "right").sum()
                out[i, j] = wins / (2 * len(s) * len(n))
    return out


def point_matrix(stats: list[Stat], pair: dict, n_g: int) -> tuple[NDArray, NDArray]:
    """The ten-bin AUROC matrix of a pair (point values) and its sparse cells."""
    cells = [
        (d["sparse"], v[0])
        for d, v in stats
        if d["grouping"] == TEN
        and d["quantity"] == AUROC
        and (d["positives"], d["negatives"]) == (pair["positives"], pair["negatives"])
    ]
    assert len(cells) == n_g * n_g
    sparse, value = (np.array(c).reshape(n_g, n_g) for c in zip(*cells, strict=True))
    return value, sparse.astype(bool)


def exact_check(
    config: DictConfig,
    nuc: dict,
    pops: dict,
    r: float,
    score: NDArray,
    stats: dict,
) -> dict:
    """The binned AUROCs of the primary pair against the exact ones (largest differences)."""
    pair = OmegaConf.to_container(config.ea.pairs[0], resolve=True)
    group, n_g = nuc["bin"][r], len(nuc["bin_labels"])
    pos, neg = pops[pair["positives"]], pops[pair["negatives"]]
    binned, sparse = point_matrix(stats["matrix"], pair, n_g)
    diff = np.abs(binned - exact_matrix(score, group, pos, neg, n_g))
    keep = (pos | neg) & (group >= 0)
    pooled = float(roc_auc_score(pos[keep], score[keep]))
    summed = next(
        v[0]
        for d, v in stats["parts"]
        if d["part"] == POOLED
        and d["quantity"] == AUROC
        and (d["positives"], d["negatives"]) == (pair["positives"], pair["negatives"])
    )
    out = {
        "max_abs_diff_cells_read": float(np.nanmax(diff[~sparse])),
        "max_abs_diff_all_cells": float(np.nanmax(diff)),
        "pooled_exact": pooled,
        "pooled_from_the_cells": float(summed),
        "pooled_abs_diff": abs(pooled - float(summed)),
    }
    tol = float(config.ea.auroc_tolerance)
    assert out["max_abs_diff_cells_read"] <= tol, out
    assert out["pooled_abs_diff"] <= tol, out
    return out


def reference_check(config: DictConfig, calls: pd.DataFrame, models: dict) -> dict:
    """The calls of the outline models by bin against the logged untouched-tissue run."""
    ref = pd.read_csv(download_artifacts(config.ea.reference_table))
    names = {
        "outline_context": uc.CALLED + uc.MEAN,
        "outline_self": uc.CALLED + uc.SELF,
    }
    out = {}
    for name, quantity in names.items():
        a = ref[ref["quantity"] == quantity]
        b = calls[
            (calls["model"] == models[name]["label"]) & (calls["grouping"] == TEN)
        ]
        b = b.rename(columns={"group": "bin"})
        keys = ["population", "radius_um", "bin"]
        both = a.merge(b, on=keys, suffixes=("_ref", ""))
        assert len(both) >= 80, len(both)
        assert (both["nuclei_ref"] == both["nuclei"]).all()
        out[name] = {
            "rows": len(both),
            **{
                f"max_abs_diff_{c}": float((both[f"{c}_ref"] - both[c]).abs().max())
                for c in ("value", "lo", "hi")
            },
        }
        assert out[name]["max_abs_diff_value"] < 1e-12, out[name]
    return out


def narrow_check(config: DictConfig, t: dict) -> dict:
    """The narrow-bin routine with ten bins against the same-bin part of the main tables."""
    pair = OmegaConf.to_container(config.ea.pairs[0], resolve=True)
    n_g = len(config.ut.bins) - 1
    out = {}
    for r in map(float, config.ut.radii_um):
        a = of_pair(t["narrow"], r, pair)
        a = a[(a["bins"] == n_g) & (a["quantity"] == SAME_BIN_AUROC)]
        b = of_pair(t["parts"], r, pair)
        b = b[(b["part"] == SAME) & (b["quantity"] == AUROC)]
        both = a.merge(b, on="model", suffixes=("", "_main"))
        assert len(both) == len(a) > 0
        diff = float((both["value"] - both["value_main"]).abs().max())
        assert diff <= float(config.ea.auroc_tolerance), diff
        out[f"{r:g}"] = {"scores": len(both), "max_abs_diff": diff}
    return out


def seed_rows(config: DictConfig, nuc: dict, pops: dict, models: dict) -> list[dict]:
    """Each seed alone: the pooled AUROC of the primary pair, its parts and the coarse matrix."""
    ea = config.ea
    pair = OmegaConf.to_container(ea.pairs[0], resolve=True)
    n_g, coarse = len(nuc["bin_labels"]), {k: list(v) for k, v in ea.coarse.items()}
    rows = []
    for r in map(float, config.ut.radii_um):
        group = nuc["bin"][r]
        sides = [
            np.flatnonzero(pops[pair[k]] & (group >= 0))
            for k in ("positives", "negatives")
        ]
        for m in models.values():
            per_seed = []
            for seed, p in m["seeds"].items():
                sb, edges = score_bins(p.astype(np.float64), int(ea.score_bins), [])
                nb = len(edges) + 1
                X1, X0 = (
                    np.bincount(group[idx] * nb + sb[idx], minlength=n_g * nb)
                    .astype(np.float64)
                    .reshape(1, n_g, nb)
                    for idx in sides
                )
                U = pair_counts(X1, X0)[0]
                pairs = X1.sum(-1)[0][:, None] * X0.sum(-1)[0][None, :]
                values = {
                    part: float(U[mask].sum() / pairs[mask].sum())
                    for part, mask in relations(n_g).items()
                }
                for a, ia in coarse.items():
                    for b, ib in coarse.items():
                        cell = np.ix_(ia, ib)
                        name = f"carcinoma {a} against benign {b}"
                        values[name] = float(U[cell].sum() / pairs[cell].sum())
                per_seed.append(values)
                rows += [
                    {"seed": seed, "part": part, "value": v}
                    | {"radius_um": r, "model": m["label"], "regime": m["regime"]}
                    for part, v in values.items()
                ]
            for part in per_seed[0]:
                v = np.array([s[part] for s in per_seed])
                for name, value in (("mean", v.mean()), ("SD", v.std(ddof=1))):
                    rows.append(
                        {"seed": f"{name} of the seeds", "part": part}
                        | {"value": float(value), "radius_um": r}
                        | {"model": m["label"], "regime": m["regime"]}
                    )
        print(f"{r:g} um: seeds done", flush=True)
    return rows


def same_bin_vectors(
    nuc: dict,
    pops: dict,
    W: NDArray,
    r: float,
    n_bins: int,
    pair: dict,
    scores: dict[str, NDArray],
    nq: int,
) -> dict[str, dict[str, NDArray]]:
    """Per score: the AUROC of the pairs in the same surroundings bin and their pair share.

    `n_bins` bins of equal width. Only nuclei of the same bin are compared, so the scores are
    binned at quantiles inside each surroundings bin. Vectors: the test set, then the resamples.
    """
    slide, n_s = nuc["slide"], W.shape[1]
    share = nuc["share"][r].astype(np.float64)
    group = cta.bin_of(share, list(np.linspace(0.0, 1.0, n_bins + 1)))
    sides, totals = [], []
    for name in (pair["positives"], pair["negatives"]):
        idx = np.flatnonzero(pops[name] & (group >= 0))
        idx = idx[np.argsort(group[idx], kind="stable")]
        sides.append((idx, np.searchsorted(group[idx], np.arange(n_bins + 1))))
        count = np.bincount(slide[idx], minlength=n_s).astype(np.float64)
        totals.append(np.r_[count.sum(), W @ count])
    total = totals[0] * totals[1]
    vectors = {}
    for label, score in scores.items():
        U, pairs = np.zeros(len(total)), np.zeros(len(total))
        for g in range(n_bins):
            ids = [idx[b[g] : b[g + 1]] for idx, b in sides]
            if min(map(len, ids)) == 0:
                continue
            both = np.concatenate([score[i] for i in ids])
            edges = np.unique(np.quantile(both, np.arange(1, nq) / nq))
            nb = len(edges) + 1
            X = []
            for i in ids:
                sb = np.searchsorted(edges, score[i], side="right")
                H = np.bincount(slide[i] * nb + sb, minlength=n_s * nb)
                H = H.astype(np.float64).reshape(n_s, nb)
                X.append(np.concatenate([H.sum(0, keepdims=True), W @ H]))
            U += (X[0] * (np.cumsum(X[1], -1) - 0.5 * X[1])).sum(-1)
            pairs += X[0].sum(-1) * X[1].sum(-1)
        with np.errstate(invalid="ignore", divide="ignore"):
            vectors[label] = {
                SAME_BIN_AUROC: U / pairs,
                PAIR_SHARE: pairs / total,
            }
    return vectors


def narrow_rows(
    config: DictConfig, nuc: dict, pops: dict, W: NDArray, models: dict
) -> tuple[list[dict], list[dict]]:
    """ADDED AFTER THE FIRST RESULTS: the same-bin AUROC of the primary pair with narrower bins.

    The second table holds its interactions of token and context (config `ea.interactions`).
    """
    ea, level = config.ea, float(config.rf.ci_level)
    pair = OmegaConf.to_container(ea.pairs[0], resolve=True)
    nq = int(ea.narrow_score_bins)
    rows: list[dict] = []
    crossed: list[dict] = []
    for r in map(float, config.ut.radii_um):
        share = nuc["share"][r].astype(np.float64)
        scores = {m["label"]: m["p"] for m in models.values()} | {SHARE_SCORE: share}
        regime_of = {m["label"]: m["regime"] for m in models.values()}
        regime_of[SHARE_SCORE] = "none"
        for n_bins in map(int, ea.narrow_bins):
            vectors = same_bin_vectors(nuc, pops, W, r, n_bins, pair, scores, nq)
            for regime in ea.regimes:
                ctx, alone, d = regime_labels(config, regime)
                diff = vectors[ctx][SAME_BIN_AUROC] - vectors[alone][SAME_BIN_AUROC]
                vectors[d] = {SAME_BIN_AUROC: diff}
                regime_of[d] = regime
            for label, by_quantity in vectors.items():
                info = {"radius_um": r, **pair, "bins": n_bins, "bin_width": 1 / n_bins}
                info |= {"model": label, "regime": regime_of[label]}
                rows += [
                    uc.row({**info, "quantity": q}, v[0], v[1:], level)
                    for q, v in by_quantity.items()
                ]
            cells = {
                k: vectors[str(m.label)][SAME_BIN_AUROC] for k, m in ea.models.items()
            }
            for c in ea.interactions:
                info = {"radius_um": r, **pair, "bins": n_bins, "bin_width": 1 / n_bins}
                crossed += [
                    {**info, "name": c.name, **row}
                    for row in interaction_rows(cells, c.step, c.against, level)
                ]
            print(f"{r:g} um, {n_bins} bins: same-bin AUROC done", flush=True)
    return rows, crossed


# --------------------------------------------------------------------------
# the predictions and the summary
# --------------------------------------------------------------------------


def one(frame: pd.DataFrame, **where: object) -> pd.Series:
    mask = np.ones(len(frame), bool)
    for k, v in where.items():
        mask &= (frame[k] == v).to_numpy()
    assert mask.sum() == 1, (where, int(mask.sum()))
    return frame[mask].iloc[0]


def of_pair(frame: pd.DataFrame, r: float, pair: dict) -> pd.DataFrame:
    keep = (frame["radius_um"] == r) & (frame["positives"] == pair["positives"])
    return frame[keep & (frame["negatives"] == pair["negatives"])]


def span(r: pd.Series) -> list[float]:
    return [float(r["value"]), float(r["lo"]), float(r["hi"])]


def fmt(r: pd.Series, sign: str = "", digits: int = 3) -> str:
    if not np.isfinite(r["value"]):
        return "n/a"
    v, lo, hi = (float(r[k]) for k in ("value", "lo", "hi"))
    return f"{v:{sign}.{digits}f} [{lo:{sign}.{digits}f}, {hi:{sign}.{digits}f}]"


def regime_labels(config: DictConfig, regime: str) -> tuple[str, str, str]:
    """Labels of the model with context, the model without and their difference."""
    by = {
        bool(m.context): str(m.label)
        for m in config.ea.models.values()
        if m.regime == regime
    }
    return by[True], by[False], f"{regime}, {DIFF}"


def judge(config: DictConfig, t: dict) -> dict:
    """The stated predictions on the primary pair at the primary radius, per regime."""
    ea, r = config.ea, float(config.ut.radius_um)
    pair = OmegaConf.to_container(ea.pairs[0], resolve=True)
    parts, matrix, matched = (
        of_pair(t[k], r, pair) for k in ("parts", "matrix", "matched")
    )
    low, high = next(iter(ea.coarse)), list(ea.coarse)[-1]
    n_g = len(config.ut.bins) - 1
    out = {}
    for regime in ea.regimes:
        ctx, alone, d = regime_labels(config, regime)

        def dp(part: str, quantity: str = AUROC, model: str = d) -> pd.Series:
            return one(parts, model=model, part=part, quantity=quantity)

        def corner(model: str) -> pd.Series:
            where = {"carcinoma_group": low, "benign_group": high, "quantity": AUROC}
            return one(matrix, model=model, grouping=THREE, **where)

        diag = matrix[
            (matrix["model"] == d)
            & (matrix["grouping"] == TEN)
            & (matrix["relation"] == SAME)
            & (matrix["quantity"] == AUROC)
            & ~matrix["sparse"]
        ]
        inside, agree, contra, pooled = dp(SAME), dp(HIGHER), dp(LOWER), dp(POOLED)
        offsets = {k: dp(OFFSET.format(k)) for k in range(1, n_g)}
        by_offset = {
            f"{k:+d}": span(v)
            for k, v in offsets.items()
            if v["sparse_pair_share"] <= 0.5
        }
        from_parts = {
            k: float(dp(k, CONTRIBUTION)["value"]) for k in (SAME, HIGHER, LOWER)
        }
        local = matched[
            (matched["model"] == d)
            & (matched["matching"] == INSIDE)
            & (matched["grouping"] == TEN)
            & (matched["quantity"] == RECALL)
            & ~matched["sparse"]
        ]
        by_target = {
            str(target): {
                "bins_read": len(g),
                "above_zero": int((g["lo"] > 0).sum()),
                "interval_includes_zero": int(((g["lo"] <= 0) & (g["hi"] >= 0)).sum()),
                "below_zero": int((g["hi"] < 0).sum()),
            }
            for target, g in local.groupby("target", sort=False)
        }
        out[regime] = {
            "inside": {
                "difference": span(inside),
                "holds": bool(inside["lo"] > 0),
                "bins_read": len(diag),
                "bins_above_zero": int((diag["lo"] > 0).sum()),
                "bins_below_zero": int((diag["hi"] < 0).sum()),
            },
            "agree": {"difference": span(agree), "holds": bool(agree["lo"] > 0)},
            "contradict": {
                "difference": span(contra),
                "holds": bool(contra["hi"] < 0),
                "low_against_high_with_context": span(corner(ctx)),
                "low_against_high_without_context": span(corner(alone)),
                "low_against_high_difference": span(corner(d)),
                "with_context_below_one_half": bool(corner(ctx)["hi"] < 0.5),
                "same_bin_without_context": span(dp(SAME, model=alone)),
                "difference_by_offset": by_offset,
                "falls_with_the_distance": bool(
                    np.all(np.diff([v[0] for v in by_offset.values()]) < 0)
                ),
                "below_zero_from_offset": next(
                    (k for k, v in by_offset.items() if v[2] < 0), None
                ),
            },
            "weight": {
                "pooled_difference": span(pooled),
                "from": from_parts,
                "share_from_the_higher_bin": from_parts[HIGHER]
                / float(pooled["value"]),
            },
            "matched": {
                "by_target": by_target,
                "holds": all(v["below_zero"] == 0 for v in by_target.values()),
            },
        }
    return out


def parts_table(config: DictConfig, parts: pd.DataFrame, labels: list[str]) -> str:
    """Pooled AUROC and its three parts for every score, and the share of pairs in each part."""
    cols = [POOLED, SAME, HIGHER, LOWER]
    first = labels[0]
    rows = [
        {"score": "share of all pairs (%)"}
        | {
            c: f"{100 * one(parts, model=first, part=c, quantity=PAIR_SHARE)['value']:.2f}"
            for c in cols
        }
    ]
    diffs = [f"{regime}, {DIFF}" for regime in config.ea.regimes]
    for label in [*labels, RULE, SHARE_SCORE, *diffs]:
        sign = "+" if label in diffs else ""
        rows.append(
            {"score": label}
            | {
                c: fmt(one(parts, model=label, part=c, quantity=AUROC), sign)
                for c in cols
            }
        )
    return md_table(pd.DataFrame(rows))


def weight_table(config: DictConfig, parts: pd.DataFrame) -> str:
    """Where the difference between the pooled AUROCs of the two models comes from."""
    rows = []
    for regime in config.ea.regimes:
        d = f"{regime}, {DIFF}"
        pooled = one(parts, model=d, part=POOLED, quantity=AUROC)
        r = {"regime": regime, "difference of the pooled AUROC": fmt(pooled, "+")}
        for part in (SAME, HIGHER, LOWER):
            c = one(parts, model=d, part=part, quantity=CONTRIBUTION)
            r[f"from pairs: {part}"] = fmt(c, "+", 4)
            if part == HIGHER:
                share = 100 * float(c["value"]) / float(pooled["value"])
                r["share from the higher bin (%)"] = f"{share:.1f}"
        rows.append(r)
    return md_table(pd.DataFrame(rows))


def three_table(config: DictConfig, matrix: pd.DataFrame, labels: list[str]) -> str:
    """The coarse matrix: rows carcinoma group, columns benign group."""
    g = matrix[(matrix["grouping"] == THREE) & (matrix["quantity"] == AUROC)]
    names = list(config.ea.coarse)
    diffs = [f"{regime}, {DIFF}" for regime in config.ea.regimes]
    rows = []
    for label in [*labels, *diffs]:
        for a in names:
            r = {"score": label, "carcinoma nuclei in": a}
            for b in names:
                cell = one(g, model=label, carcinoma_group=a, benign_group=b)
                text = fmt(cell, "+" if label in diffs else "")
                r[f"benign nuclei in {b}"] = text + (
                    " (sparse)" if cell["sparse"] else ""
                )
            rows.append(r)
    return md_table(pd.DataFrame(rows))


def inside_table(config: DictConfig, matrix: pd.DataFrame, bins: list[str]) -> str:
    """AUROC of carcinoma against benign nuclei of the same bin, per bin."""
    g = matrix[
        (matrix["grouping"] == TEN)
        & (matrix["relation"] == SAME)
        & (matrix["quantity"] == AUROC)
    ]
    rows = []
    for b in bins:
        r: dict = {"surroundings bin": b}
        for regime in config.ea.regimes:
            ctx, alone, d = regime_labels(config, regime)
            cell = one(g, model=ctx, carcinoma_group=b)
            if "carcinoma / benign nuclei" not in r:
                count = f"{cell['nuclei_carcinoma']:,} / {cell['nuclei_benign']:,}"
                r["carcinoma / benign nuclei"] = count + (
                    " (sparse)" if cell["sparse"] else ""
                )
            r[ctx] = f"{cell['value']:.3f}"
            r[alone] = f"{one(g, model=alone, carcinoma_group=b)['value']:.3f}"
            r[f"{regime}: difference"] = fmt(one(g, model=d, carcinoma_group=b), "+")
        r[SHARE_SCORE] = f"{one(g, model=SHARE_SCORE, carcinoma_group=b)['value']:.3f}"
        rows.append(r)
    return md_table(pd.DataFrame(rows))


def offset_table(config: DictConfig, parts: pd.DataFrame, n_g: int) -> str:
    """AUROC by how many bins the benign nucleus lies above the carcinoma nucleus."""
    rows = []
    first = str(next(iter(config.ea.models.values())).label)
    for k in range(1 - n_g, n_g):
        part = OFFSET.format(k)
        share = one(parts, model=first, part=part, quantity=PAIR_SHARE)
        r: dict = {
            "benign bin - carcinoma bin": f"{k:+d}",
            "share of all pairs (%)": f"{100 * share['value']:.4f}",
            "of these in sparse cells (%)": f"{100 * share['sparse_pair_share']:.0f}",
        }
        for regime in config.ea.regimes:
            ctx, alone, d = regime_labels(config, regime)
            r[ctx] = f"{one(parts, model=ctx, part=part, quantity=AUROC)['value']:.3f}"
            r[alone] = (
                f"{one(parts, model=alone, part=part, quantity=AUROC)['value']:.3f}"
            )
            r[f"{regime}: difference"] = fmt(
                one(parts, model=d, part=part, quantity=AUROC), "+"
            )
        rows.append(r)
    return md_table(pd.DataFrame(rows))


def matched_table(
    config: DictConfig,
    matched: pd.DataFrame,
    regime: str,
    matching: str,
    target: str,
    groups: list[str],
) -> str:
    """Recall of the two models of a regime at one matching, per surroundings group (%)."""
    ctx, alone, d = regime_labels(config, regime)
    g = matched[(matched["matching"] == matching) & (matched["target"] == target)]
    rows = []
    for group in groups:
        where = {"group": group}
        cell = one(g, model=ctx, quantity=RECALL, **where)
        rows.append(
            {
                "surroundings": group + (" (sparse)" if cell["sparse"] else ""),
                "false-positive rate, with context": f"{100 * one(g, model=ctx, quantity=FPR, **where)['value']:.1f}",
                "false-positive rate, without context": f"{100 * one(g, model=alone, quantity=FPR, **where)['value']:.1f}",
                "recall, with context": f"{100 * cell['value']:.1f}",
                "recall, without context": f"{100 * one(g, model=alone, quantity=RECALL, **where)['value']:.1f}",
                "recall, difference (points)": uc.signed(
                    one(g, model=d, quantity=RECALL, **where)
                ),
            }
        )
    return md_table(pd.DataFrame(rows))


def own_table(
    config: DictConfig, matched: pd.DataFrame, regime: str, groups: list[str]
) -> str:
    """Each model at its own validation threshold: recall, false-positive rate, their difference."""
    ctx, alone, d = regime_labels(config, regime)
    g = matched[matched["matching"] == OWN]
    rows = []
    for group in groups:
        r: dict = {"surroundings": group}
        for quantity in (RECALL, FPR, YOUDEN):
            for name, label in (("with context", ctx), ("without context", alone)):
                cell = one(g, model=label, quantity=quantity, group=group)
                r[f"{quantity}, {name}"] = f"{100 * cell['value']:.1f}"
        diff = one(g, model=d, quantity=YOUDEN, group=group)
        r[f"{YOUDEN}, difference (points)"] = uc.signed(diff)
        if one(g, model=ctx, quantity=RECALL, group=group)["sparse"]:
            r["surroundings"] += " (sparse)"
        rows.append(r)
    return md_table(pd.DataFrame(rows))


def narrow_table(config: DictConfig, narrow: pd.DataFrame, labels: list[str]) -> str:
    """The same-bin AUROC of every score by the number of surroundings bins."""
    diffs = [f"{regime}, {DIFF}" for regime in config.ea.regimes]
    rows = []
    for n_bins, g in narrow.groupby("bins", sort=True):
        share = one(g, model=labels[0], quantity=PAIR_SHARE)["value"]
        r = {
            "bins": int(n_bins),
            "same-bin pairs, share of all pairs (%)": f"{100 * share:.3f}",
        }
        for label in [*labels, SHARE_SCORE, *diffs]:
            cell = one(g, model=label, quantity=SAME_BIN_AUROC)
            r[label] = fmt(cell, "+") if label in diffs else f"{cell['value']:.3f}"
        rows.append(r)
    return md_table(pd.DataFrame(rows))


def seed_table(seeds: pd.DataFrame, r: float, low: str, high: str) -> str:
    cols = [POOLED, SAME, HIGHER, LOWER, f"carcinoma {low} against benign {high}"]
    g = seeds[seeds["radius_um"] == r]
    rows = []
    for (model, seed), s in g.groupby(["model", "seed"], sort=False):
        v = s.set_index("part")["value"]
        rows.append({"score": model, "seed": seed} | {c: f"{v[c]:.3f}" for c in cols})
    return md_table(pd.DataFrame(rows))


def judged_lines(config: DictConfig, judged: dict) -> list[str]:
    def f(v: list[float], digits: int = 3) -> str:
        return f"{v[0]:+.{digits}f} [{v[1]:+.{digits}f}, {v[2]:+.{digits}f}]"

    def g(v: list[float]) -> str:
        return f"{v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}]"

    word = {True: "holds", False: "does not hold"}
    lines = []
    for regime, j in judged.items():
        c, m = j["contradict"], j["matched"]
        by_offset = ", ".join(
            f"{k}: {v[0]:+.3f}" for k, v in c["difference_by_offset"].items()
        )
        by_target = "; ".join(
            f"{k}: {v['above_zero']} above zero, {v['interval_includes_zero']} include zero, "
            f"{v['below_zero']} below zero of {v['bins_read']} bins"
            for k, v in m["by_target"].items()
        )
        lines += [
            f"**{regime}** (differences: with context minus without context)",
            "",
            (
                f"- `inside` {word[j['inside']['holds']]}: same-bin pairs {f(j['inside']['difference'])}; "
                f"above zero in {j['inside']['bins_above_zero']} of {j['inside']['bins_read']} bins "
                f"read, below zero in {j['inside']['bins_below_zero']}."
            ),
            (
                f"- `agree` {word[j['agree']['holds']]}: carcinoma nucleus in the higher bin "
                f"{f(j['agree']['difference'])}."
            ),
            (
                f"- `contradict`, all pairs with the carcinoma nucleus in the lower bin: "
                f"{word[c['holds']]}, {f(c['difference'])}."
            ),
            (
                "- `contradict`, the further apart the more so: "
                f"{word[c['falls_with_the_distance']]}. Difference by how many bins the benign "
                f"nucleus lies higher: {by_offset}; the first offset with the interval below "
                f"zero: {c['below_zero_from_offset']}."
            ),
            (
                "- `contradict`, carcinoma in low against benign in high surroundings: with "
                f"context {g(c['low_against_high_with_context'])} "
                f"({'below' if c['with_context_below_one_half'] else 'not below'} 0.5, interval "
                f"included), without context {g(c['low_against_high_without_context'])} (its "
                f"same-bin value {g(c['same_bin_without_context'])}), difference "
                f"{f(c['low_against_high_difference'])}."
            ),
            (
                f"- `weight`: pooled AUROC {f(j['weight']['pooled_difference'])}, of which "
                f"{100 * j['weight']['share_from_the_higher_bin']:.1f} % comes from pairs with the "
                "carcinoma nucleus in the higher bin."
            ),
            (
                f"- `matched` {word[m['holds']]}: recall at a common false-positive rate inside a "
                f"bin, by target ({by_target})."
            ),
            "",
        ]
    return lines


def summary(config: DictConfig, t: dict, checks: dict, nuc: dict) -> str:
    """The tables of the run as markdown (aggregates only)."""
    ea, ut = config.ea, config.ut
    pairs = OmegaConf.to_container(ea.pairs, resolve=True)
    primary, r0 = pairs[0], float(ut.radius_um)
    bins, coarse = list(nuc["bin_labels"]), list(ea.coarse)
    labels = [str(m.label) for m in ea.models.values()]
    parts, matrix, matched = (
        of_pair(t[k], r0, primary) for k in ("parts", "matrix", "matched")
    )
    head = [
        "# Nuclei or tissue environments: AUROC inside and across surroundings (PANDA Radboud test)",
        "",
        " ".join(str(config.metadata.description).split()),
        "",
        "## Stated before the results",
        "",
        *[f"- `{k}`: {' '.join(str(v).split())}" for k, v in ea.predictions.items()],
        *[f"- Reading: {' '.join(str(v).split())}" for v in ea.readings],
        f"- {' '.join(str(ea.decision_rule).split())}",
        "",
        "## The predictions against the results",
        "",
        (
            f"Primary pair ({primary['positives']} against {primary['negatives']}), surroundings "
            f"within {r0:g} um."
        ),
        "",
        *judged_lines(config, checks["predictions"]),
    ]
    c = checks["counts"][f"{r0:g}"]
    body = [
        "## 1. What the pooled AUROC is made of",
        "",
        (
            f"{c[primary['positives']]['with_surroundings']:,} carcinoma nuclei against "
            f"{c[primary['negatives']]['with_surroundings']:,} benign epithelial nuclei. A pair is "
            "sorted by the surroundings bins of its two nuclei. The pooled AUROC is the sum over the "
            "three kinds of pairs of (share of all pairs) x (AUROC of that kind). Intervals: 95 % "
            "over the slide resamples."
        ),
        "",
        parts_table(config, parts, labels),
        "",
        (
            "Where the difference between the pooled AUROCs of the two models comes from (the three "
            "parts add up to the difference):"
        ),
        "",
        weight_table(config, parts),
        "",
        "## 2. Three groups of surroundings",
        "",
        "Low: share below 0.3; medium: 0.3 to 0.7; high: 0.7 and above. Entry = P(a carcinoma "
        "nucleus of the row's group scores above a benign epithelial nucleus of the column's "
        "group). Nuclei per group, carcinoma: "
        + ", ".join(
            f"{g} {int(one(matrix, model=labels[0], grouping=THREE, quantity=AUROC, carcinoma_group=g, benign_group=g)['nuclei_carcinoma']):,}"
            for g in coarse
        )
        + "; benign epithelium: "
        + ", ".join(
            f"{g} {int(one(matrix, model=labels[0], grouping=THREE, quantity=AUROC, carcinoma_group=g, benign_group=g)['nuclei_benign']):,}"
            f" ({int(one(matrix, model=labels[0], grouping=THREE, quantity=AUROC, carcinoma_group=g, benign_group=g)['slides_benign'])} slides)"
            for g in coarse
        )
        + ".",
        "",
        three_table(config, matrix, labels),
        "",
        "## 3. Inside each of the ten bins",
        "",
        (
            "AUROC of carcinoma nuclei against the benign epithelial nuclei of the same bin. Last "
            "column: the surroundings share itself as the score, which shows how much the share "
            "still differs between the classes inside a bin."
        ),
        "",
        inside_table(config, matrix, bins),
        "",
        "### Narrower bins (added after the first results)",
        "",
        " ".join(str(ea.narrow_note).split()),
        "",
        narrow_table(config, of_pair(t["narrow"], r0, primary), labels),
        "",
        "## 4. Across bins, by how far apart the two nuclei lie",
        "",
        (
            "Positive offset: the benign nucleus lies in the higher bin, so the surroundings "
            "contradict the labels. Negative: they agree."
        ),
        "",
        offset_table(config, parts, len(bins)),
        "",
        "## 5. Operating points: each model at its own validation threshold (%)",
        "",
    ]
    groups = [*bins, ALL]
    for regime in ea.regimes:
        body += [f"**{regime}**", "", own_table(config, matched, regime, groups), ""]
    body += [
        "## 6. Recall at a common false-positive rate over all benign epithelium (%)",
        "",
        (
            "One threshold per model for all surroundings. The model with context keeps its "
            "validation threshold; the model without context is set to the same false-positive "
            "rate over all benign epithelium."
        ),
        "",
    ]
    for regime in ea.regimes:
        body += [
            f"**{regime}**",
            "",
            matched_table(config, matched, regime, WHOLE, OWN_POINT, groups),
            "",
        ]
    body += [
        "## 7. Recall at a common false-positive rate inside each bin (%)",
        "",
        (
            "One threshold per model and bin. The model with context keeps its validation "
            "threshold; the model without context is set to the same false-positive rate among the "
            "benign epithelium of that bin."
        ),
        "",
    ]
    for regime in ea.regimes:
        body += [
            f"**{regime}**",
            "",
            matched_table(config, matched, regime, INSIDE, OWN_POINT, bins),
            "",
        ]
    fixed = f"{float(ea.fpr_targets[1]):g}"
    body += [
        f"Both models at a false-positive rate of {fixed} inside each bin:",
        "",
    ]
    for regime in ea.regimes:
        body += [
            f"**{regime}**",
            "",
            matched_table(config, matched, regime, INSIDE, fixed, bins),
            "",
        ]
    tail = [
        "## 8. Each seed alone",
        "",
        "AUROC of the primary pair from one seed's probability (no intervals).",
        "",
        seed_table(t["seeds"], r0, coarse[0], coarse[-1]),
        "",
    ]
    for r in map(float, ut.radii_um):
        if r != r0:
            p = of_pair(t["parts"], r, primary)
            m = of_pair(t["matrix"], r, primary)
            tail += [
                f"## 9. Surroundings within {r:g} um",
                "",
                parts_table(config, p, labels),
                "",
                three_table(config, m, labels),
                "",
                "Same-bin AUROC by the number of bins (added after the first results):",
                "",
                narrow_table(config, of_pair(t["narrow"], r, primary), labels),
                "",
            ]
    tail += ["## 10. Other populations (surroundings within " + f"{r0:g} um)", ""]
    for pair in pairs[1:]:
        tail += [
            f"**{pair['positives']} against {pair['negatives']}** ({pair['role']})",
            "",
            parts_table(config, of_pair(t["parts"], r0, pair), labels),
            "",
        ]
    exact = checks["binned_against_exact_auroc"]
    worst = max(v["max_abs_diff_cells_read"] for v in exact.values())
    worst_all = max(v["max_abs_diff_all_cells"] for v in exact.values())
    ref = checks["calls_against_the_untouched_tissue_run"]
    tail += [
        "## Checks",
        "",
        f"- Test nuclei: {checks['nuclei']:,}. Without another nucleus within the radius "
        "(left out): "
        + ", ".join(
            f"{k} um {v['without_surroundings']:,}" for k, v in checks["counts"].items()
        )
        + ".",
        "- Overall recall and specificity of the seed-mean calls (%): "
        + "; ".join(
            f"{k} {v['recall_pct']:.2f} / {v['specificity_pct']:.2f}"
            for k, v in checks["models"].items()
        )
        + ". The three configurations of the thesis's groups run are reproduced.",
        (
            f"- Binned against exact AUROC of the primary pair, largest absolute difference: "
            f"{worst:.1e} over the cells read, {worst_all:.1e} over all cells; the pooled AUROC "
            "from the cells against the exact pooled AUROC: "
            f"{max(v['pooled_abs_diff'] for v in exact.values()):.1e}."
        ),
        "- Calls of the outline models by bin against the logged untouched-tissue run "
        f"({ea.reference_run[:8]}), largest absolute difference: "
        + ", ".join(f"{k} {v['max_abs_diff_value']:.1e}" for k, v in ref.items())
        + ".",
        "- The narrow-bin routine with ten bins against the main tables, largest absolute "
        "difference of the same-bin AUROC: "
        + ", ".join(
            f"{k} um {v['max_abs_diff']:.1e}"
            for k, v in checks["narrow_bins_against_the_ten_bins"].items()
        )
        + ".",
        (
            "- With the surroundings share as the score, the cells off the diagonal are exactly "
            f"1 or 0: {checks['share_score_off_diagonal_exact']}."
        ),
        "",
        "## Limits",
        "",
        (
            "- Observational. The labels follow the surroundings (region masks), so a model that "
            "follows the surroundings is rewarded by the labels; these tables do not decide whether "
            "that is a bias. The exchange does."
        ),
        (
            "- A bin fixes the carcinoma share within the radius, not the gland a nucleus lies in. "
            "A higher AUROC inside a bin does not show that the gain comes from the nucleus itself. "
            "The row `surroundings share as the score` shows how much the share alone still "
            "separates the classes inside the bins."
        ),
        (
            "- Cells where the surroundings contradict the labels hold few nuclei from few slides, "
            "and their labels are the least reliable. Cells marked sparse are not read."
        ),
        (
            "- A matched threshold is found on the test nuclei. One cohort, one model family, "
            "three seeds per configuration."
        ),
        "",
    ]
    return "\n".join(head + body + tail)


# --------------------------------------------------------------------------
# the run
# --------------------------------------------------------------------------


def stage_analyze(config: DictConfig, out: Path) -> None:
    ea, ut = config.ea, config.ut
    level, n_bins = float(config.rf.ci_level), int(ea.score_bins)
    nuc, W = uc.load_nuclei(config)
    pops = populations(nuc)
    names = dict.fromkeys(p[k] for p in ea.pairs for k in ("positives", "negatives"))
    checks: dict = {
        "nuclei": len(nuc["slide"]),
        "resamples": int(W.shape[0]),
        "counts": {
            f"{r:g}": {
                "without_surroundings": int((b < 0).sum()),
                **{
                    n: {
                        "nuclei": int(pops[n].sum()),
                        "with_surroundings": int((pops[n] & (b >= 0)).sum()),
                    }
                    for n in names
                },
            }
            for r, b in nuc["bin"].items()
        },
        "settings": OmegaConf.to_container(ea, resolve=True),
        "binned_against_exact_auroc": {},
    }
    models = load_models(config, nuc, checks)
    rows: dict[str, list[dict]] = {t: [] for t in TABLES}
    off_diagonal = True
    for r in map(float, ut.radii_um):
        base = {"radius_um": r}
        rule: list[Stat] = []
        for regime in ea.regimes:
            by = {m["context"]: n for n, m in models.items() if m["regime"] == regime}
            stats: dict[bool, dict] = {}
            for context in (True, False):
                m = models[by[context]]
                sb, edges = score_bins(m["p"], n_bins, [m["threshold"]])
                cut = int(np.searchsorted(edges, m["threshold"])) + 1
                assert edges[cut - 1] == m["threshold"]
                reference = None if context else stats[True]["own"]
                s = model_stats(
                    config, nuc, pops, W, r, sb, len(edges) + 1, cut, reference
                )
                info = {**base, "model": m["label"], "regime": regime}
                for table in TABLES:
                    emit(rows[table], s[table], info, level)
                key = f"{by[context]}, {r:g} um"
                checks["binned_against_exact_auroc"][key] = exact_check(
                    config, nuc, pops, r, m["p"], s
                )
                stats[context] = s
                print(f"{r:g} um, {m['label']}: done", flush=True)
            info = {**base, "model": f"{regime}, {DIFF}", "regime": regime}
            for table in TABLES:
                emit_difference(
                    rows[table], stats[True][table], stats[False][table], info, level
                )
            rule = stats[True]["rule"]
            del stats
        # two scores without a model: the bin alone, and the surroundings share itself
        info = {**base, "regime": "none"}
        emit(rows["parts"], rule, {**info, "model": RULE}, level)
        inner = [float(v) for v in ut.bins][1:-1]
        sb, edges = score_bins(nuc["share"][r].astype(np.float64), n_bins, inner)
        s = model_stats(config, nuc, pops, W, r, sb, len(edges) + 1, None)
        for table in ("matrix", "parts"):
            emit(rows[table], s[table], {**info, "model": SHARE_SCORE}, level)
        off_diagonal &= all(
            v[0] == float(d["relation"] == HIGHER)
            for d, v in s["matrix"]
            if d["quantity"] == AUROC and d["relation"] != SAME and np.isfinite(v[0])
        )
        del s
        print(f"{r:g} um: references done", flush=True)
    checks["share_score_off_diagonal_exact"] = bool(off_diagonal)
    assert off_diagonal

    t = {k: pd.DataFrame(v) for k, v in rows.items()}
    t["seeds"] = pd.DataFrame(seed_rows(config, nuc, pops, models))
    narrow, crossed = narrow_rows(config, nuc, pops, W, models)
    t["narrow"], t["interactions"] = pd.DataFrame(narrow), pd.DataFrame(crossed)
    checks["narrow_bins_against_the_ten_bins"] = narrow_check(config, t)
    checks["calls_against_the_untouched_tissue_run"] = reference_check(
        config, t["calls"], models
    )
    checks["predictions"] = judge(config, t)
    files = {
        "calls": "calls_by_surroundings.csv",
        "matrix": "auroc_matrix.csv",
        "parts": "pooled_auroc_parts.csv",
        "matched": "matched_false_positive_rate.csv",
        "seeds": "seeds.csv",
        "narrow": "same_bin_auroc_by_bin_width.csv",
        "interactions": "same_bin_auroc_interactions.csv",
    }
    for key, name in files.items():
        t[key].to_csv(out / name, index=False)
    (out / "checks.json").write_text(json.dumps(checks, indent=1))
    (out / "summary.md").write_text(summary(config, t, checks, nuc))
    print(json.dumps({k: v for k, v in checks.items() if k != "settings"}, indent=1))


def run_ids(config: DictConfig) -> set[str]:
    """The run ids that may appear in the logged files."""
    ids = {str(r) for m in config.ea.models.values() for r in m.eval_runs}
    return ids | {str(r) for r in config.ea.source_runs} | ct_mod.run_ids(config)


@with_cli_args(["+postprocessing=context_paper/environment_auroc"])
@hydra.main(
    config_path="../../configs", config_name="postprocessing", version_base=None
)
@autolog
def main(config: DictConfig, logger: MLFlowLogger) -> None:
    with results_folder(logger) as out:
        stage_analyze(config, out)
        g = config.gap
        runs = {str(g.model_run), str(g.sae_training_run), str(g.refit_run)}
        runs |= {str(r) for r in config.ut.source_runs}
        check_private(out, run_ids=run_ids(config) | runs)


if __name__ == "__main__":
    main()
