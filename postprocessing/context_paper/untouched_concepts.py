# ruff: noqa: N803  (W as in the transplant analysis)
"""Concepts on untouched tissue, by the natural surroundings of each nucleus (context paper).

Asks whether the concepts that switch in the context transplants also follow the surroundings
on untouched test slides. Per test nucleus: whether each concept of the proposed model is
active, the carcinoma share among the other nuclei within 450 um, the score of the models
trained without context and the calls of the models with and without context.

Tables: concept activity and calls by the surroundings; the same within strata of the evidence
from the nucleus itself and standardised over them; how well each of the two tells whether a
concept is active; the nuclei by the calls of the two models; the three seeds. Stored codes,
representations and predictions only; intervals from the canonical slide resamples.

    python -m postprocessing.context_paper.untouched_concepts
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

import postprocessing.concepts.logit_gap_concepts as lg
import postprocessing.context_paper.transplant_concepts as tcn
import postprocessing.foci.receptive_field_radboud as rf
import postprocessing.transplants.context_transplant as ct_mod
import postprocessing.transplants.context_transplant_analysis as cta
from postprocessing.common import results_folder
from postprocessing.context_paper.transplant_heads import KEYS, probe_dir
from postprocessing.predictions import load_run
from postprocessing.privacy import check_private
from postprocessing.stats import percentile_interval


PRIMARY, LARGE = "carcinoma outside small foci", "carcinoma in larger foci"
SMALL, UNBINNED = "carcinoma in small foci", "carcinoma in foci of fewer than 5 nuclei"
EPITHELIUM, STROMA = "benign epithelium", "stroma"
ANALYSED, MEAN, SELF = (
    "context (analysed model)",
    "context (seed mean)",
    "without context",
)
GROUPS = [
    "both call carcinoma",
    "only the model with context calls carcinoma",
    "only the model without context calls carcinoma",
    "neither calls carcinoma",
]
ONLY_WITHOUT_MINUS_BOTH = f"{GROUPS[2]} - {GROUPS[0]}"
STANDARDISED = "standardised"
HIGH_LOW = "high - low surroundings bin"
TOP_BOTTOM = "top - bottom own-evidence stratum"
CALLED = "called carcinoma, "
OWN = "own evidence (probability without context)"
SHARE = "surroundings share"
IN_LOWEST = "in the lowest surroundings bin"
OF_POPULATION = "share of the population"


# --------------------------------------------------------------------------
# inputs
# --------------------------------------------------------------------------


def load_nuclei(config: DictConfig) -> tuple[dict, NDArray]:
    """Every test nucleus in the order of the transplant arrays, and the slide resamples."""
    ut = config.ut
    data, ix = rf.test_data(config)
    W = rf.resample_weights(config, data, ix)
    slide, y, cls = data["slide"].astype(np.int64), data["y"], data["cls"]
    for name in ("slide", "key", "y", "cls"):
        assert np.array_equal(ct_mod.load_array(config, name), data[name]), name
    carc = y == 1
    binned = carc & (ix["bin"] >= 0)
    small = carc & np.isin(ix["bin"], ix["small_bins"])
    area = rf.focus_area(data)
    edge = float(config.evaluation.area_bins_mm2[len(ix["small_bins"])])
    assert area[small].max() < edge <= area[binned & ~small].min(), "small foci"
    gid = slide * 10_000_000 + data["focus"]
    _, inv, count = np.unique(gid[carc], return_inverse=True, return_counts=True)
    size = np.zeros(len(y), np.int64)
    size[carc] = count[inv]
    populations = {
        PRIMARY: binned & ~small,
        LARGE: binned & ~small & (size >= int(ut.large_focus_nuclei)),
        SMALL: small,
        UNBINNED: carc & ~binned,
        EPITHELIUM: ~carc & (cls == int(config.ct.benign_donor_class)),
        STROMA: ~carc & (cls == int(config.rf.probe.stroma_class)),
    }
    patterns = {f"{PRIMARY}, Gleason pattern {int(p)}": int(p) for p in ut.patterns}
    for name, p in patterns.items():
        populations[name] = populations[PRIMARY] & (cls == p)
    edges = [float(v) for v in ut.bins]
    share = {
        float(r): ct_mod.load_array(config, f"share_{float(r):g}", mmap=False)
        for r in ut.radii_um
    }
    nuc = {
        "data": data,
        "slide": slide,
        "y": y,
        "share": share,
        "bin": {r: cta.bin_of(s.astype(np.float64), edges) for r, s in share.items()},
        "bin_labels": cta.bin_labels(edges),
        "populations": populations,
        "patterns": list(patterns),
    }
    return nuc, W


def stored_probabilities(
    config: DictConfig, data: dict, runs: list[str]
) -> list[NDArray[np.float32]]:
    """Stored test probabilities of evaluation runs in the order of `data`."""
    slide_ids = data["slides"]["slide_id"].tolist()
    dirs = [Path(d) for d in config.test_cache_dirs]
    out = []
    for run in runs:
        files = (f"{run}.parquet", f"{run}.json")
        cache = next(
            (d for d in dirs if all((d / f).exists() for f in files)), dirs[-1]
        )
        df = load_run(run, slide_ids, cache, config.predictions_artifact)[0]
        assert np.array_equal(df["slide"].to_numpy(), data["slide"]), run[:8]
        assert np.array_equal(df["key"].to_numpy(), data["key"]), run[:8]
        out.append(df["p"].to_numpy(np.float32))
    return out


def model_calls(config: DictConfig, nuc: dict, checks: dict) -> dict:
    """Seed-mean probabilities and calls with and without context; the overall rates reproduced."""
    data, y = nuc["data"], nuc["y"]
    th = pd.read_csv(download_artifacts(config.ct.groups_thresholds)).set_index(
        "configuration"
    )["threshold"]
    ref = pd.read_csv(download_artifacts(config.ut.groups_metrics))
    ref = ref[ref["section"] == "overall"].set_index(["configuration", "metric"])
    out: dict = {"seed_p": {}}
    checks["calls"] = {}
    for name, key in (("shape_knn", "main"), ("self", "self")):
        seeds = stored_probabilities(
            config, data, list(config.ct.models[key].eval_runs)
        )
        mean = np.mean(np.stack(seeds).astype(np.float64), 0)
        call = mean >= float(th[name])
        rates = {
            "recall": 100 * float(call[y == 1].mean()),
            "specificity": 100 * float((~call[y == 0]).mean()),
        }
        diff = max(
            abs(v - float(ref.loc[(name, k), "value_pct"])) for k, v in rates.items()
        )
        assert diff < 1e-6, (name, rates)
        checks["calls"][name] = {
            "threshold_seed_mean_probability": float(th[name]),
            **{f"{k}_pct": v for k, v in rates.items()},
            "max_abs_diff_to_groups_run_pct": diff,
        }
        out[key] = {"p": mean, "call": call}
        if key == "main":
            out["seed_p"] = dict(
                zip(config.proposed_model.training_runs, seeds, strict=True)
            )
    return out


def reorder(path: Path | str, order: NDArray) -> NDArray:
    """A stored array of the XAI rows in the order of the nuclei."""
    return np.load(str(path))[order]


def call_check(
    config: DictConfig, z: NDArray, p_stored: NDArray, threshold: float
) -> dict:
    """The stored logit of a seed against its evaluation run's stored test prediction."""
    with np.errstate(over="ignore"):
        p = 1 / (1 + np.exp(-z.astype(np.float64)))
    t = 1 / (1 + np.exp(-threshold))
    differ = float(((p >= t) != (p_stored >= t)).mean())
    assert differ <= float(config.ut.call_tolerance), differ
    return {
        "max_abs_probability_diff": float(np.abs(p - p_stored).max()),
        "share_of_calls_that_differ": differ,
        "threshold_logit": threshold,
    }


def analysed_model(
    config: DictConfig, part: dict, order: NDArray, calls: dict, checks: dict
) -> dict:
    """Stored codes (refit, l1) and the stored logit of the analysed model for every nucleus."""
    g = config.gap
    kappa = {
        "refit": reorder(g.refit_codes, order),
        "l1": reorder(g.codes, order),
    }
    assert not ((kappa["refit"] > 0) & (kappa["l1"] == 0)).any(), (
        "refit off the support"
    )
    # the refitted codes are those of the refit run: its shares of |contribution| reproduced
    total = np.abs(kappa["refit"].astype(np.float64) * part["wu"]).sum(0)
    imp = pd.read_csv(download_artifacts(g.importance)).query("split == 'test'")
    ref = imp.set_index("letter")["share_abs_phi_refit"]
    idx = {c: j for j, c in part["letters"].items()}
    diff = max(abs(total[idx[c]] / total.sum() - float(ref[c])) for c in g.concepts)
    assert diff < 1e-6, diff
    checks["refit_shares_vs_refit_run_max_abs_diff"] = float(diff)
    z = reorder(Path(str(g.activations)) / "test" / "logits.npy", order)
    threshold = rf.thresholds(config)[
        [str(r) for r in calls["seed_p"]].index(part["run"])
    ]
    checks["stored_logit_vs_stored_prediction"] = {
        part["name"]: call_check(config, z, calls["seed_p"][part["run"]], threshold)
    }
    return {"kappa": kappa, "z": z.astype(np.float64), "call": z >= threshold}


def other_seed_codes(
    config: DictConfig,
    part: dict,
    order: NDArray,
    rows: NDArray,
    calls: dict,
    checks: dict,
) -> dict[str, NDArray[np.float32]]:
    """Codes (refit, l1) of the nuclei `rows` for another seed, from its stored h; cached."""
    ut, name = config.ut, part["name"]
    cache = Path(str(ut.cache_dir))
    cache.mkdir(parents=True, exist_ok=True)
    root = Path(str(ut.seed_activations)) / part["run"] / "activations" / "test"
    z = reorder(root / "logits.npy", order)
    threshold = rf.thresholds(config)[
        [str(r) for r in calls["seed_p"]].index(part["run"])
    ]
    checks["stored_logit_vs_stored_prediction"][name] = call_check(
        config, z, calls["seed_p"][part["run"]], threshold
    )
    paths = {v: cache / f"codes_{name}_{v}.npy" for v in ("refit", "l1")}
    if all(p.exists() for p in paths.values()):
        out = {v: np.load(p) for v, p in paths.items()}
        assert all(len(k) == len(rows) for k in out.values()), (
            "cached codes: other rows"
        )
        return out
    src = order[rows]
    by_file = np.argsort(src, kind="stable")
    h_mm = np.load(root / "h.npy", mmap_mode="r")
    out = {v: np.zeros((len(rows), len(part["wu"])), np.float32) for v in paths}
    step = int(config.gap.encode_batch)
    for i in range(0, len(src), step):
        pick = by_file[i : i + step]
        h = np.asarray(h_mm[src[pick]], np.float32)
        for v in out:
            out[v][pick] = tcn.codes(config, part, h, v)
        print(f"{name}: encoded {min(i + step, len(src)):,} / {len(src):,}", flush=True)
    for v, p in paths.items():
        np.save(p, out[v])
    return out


def exchange_reference(config: DictConfig, model: str) -> dict:
    """Per set of the exchange: active share of each concept (refit) and recall, analysed model."""
    ex = config.ut.exchange
    tables = {}
    for key in ("levels", "sets"):
        frame = pd.read_csv(download_artifacts(ex[key]))
        tables[key] = frame[(frame["model"] == model) & (frame["version"] == "refit")]
    out = {}
    for name in ("high", "low", "untouched_pieces", "untouched_foci"):
        c = ex[name]

        def rows(frame: pd.DataFrame, c: DictConfig = c) -> pd.DataFrame:
            return frame[
                (frame["target"] == tcn.SET_NAMES[str(c.target)])
                & (frame["condition"] == c.condition)
                & (frame["R_um"] == float(c.R_um))
            ]

        out[name] = (
            rows(tables["levels"]).set_index("concept")["active_share"].to_dict()
        )
        (out[name]["recall"],) = rows(tables["sets"])["recall_model"].tolist()
    return out


def exchange_targets(config: DictConfig) -> dict[str, NDArray[np.int64]]:
    """The target nuclei of the unmodified crops of the exchange, as rows of the test nuclei."""
    ex, d = config.ut.exchange, probe_dir(config)
    t = pd.concat(
        [
            pd.read_parquet(d / f"heads_{j}.parquet", columns=KEYS)
            for j in range(int(config.ct.shards_cpu))
        ],
        ignore_index=True,
    )
    meta = cta.load_crops(config)[["crop_id", "target", "condition", "R_um"]]
    t = t[t["role"] == 1].merge(meta, on="crop_id", validate="m:1")
    out = {}
    for name in ("untouched_pieces", "untouched_foci"):
        c = ex[name]
        m = (
            (t["target"] == c.target)
            & (t["condition"] == c.condition)
            & (t["R_um"] == float(c.R_um))
        )
        out[name] = t.loc[m, "gid"].to_numpy(np.int64)
    return out


# --------------------------------------------------------------------------
# sums per slide and cell
# --------------------------------------------------------------------------


class Cells:
    """Per-slide sums over the cells of some nuclei, and means with their resample replicates.

    `cell` holds the cell of every nucleus, -1 for the nuclei left out.
    """

    def __init__(
        self, W: NDArray, slide: NDArray, cell: NDArray, n_cells: int, level: float
    ) -> None:
        self.W, self.n_cells, self.level = W, n_cells, level
        self.rows = np.flatnonzero(cell >= 0)
        self.index = slide[self.rows] * n_cells + cell[self.rows]
        self.den = self.sums(None)
        self.den_reps = W @ self.den
        self.nuclei = self.den.sum(0).astype(np.int64)
        self.n_slides = (self.den > 0).sum(0)

    def sums(self, values: NDArray | None) -> NDArray:
        w = None if values is None else np.asarray(values[self.rows], np.float64)
        size = self.W.shape[1] * self.n_cells
        return np.bincount(self.index, weights=w, minlength=size).reshape(
            -1, self.n_cells
        )

    def mean(self, values: NDArray) -> tuple[NDArray, NDArray]:
        """Mean of `values` per cell and its replicates (resamples, cells)."""
        num = self.sums(values)
        with np.errstate(invalid="ignore", divide="ignore"):
            return num.sum(0) / self.den.sum(0), (self.W @ num) / self.den_reps


def row(info: dict, value: float, reps: NDArray, level: float) -> dict:
    lo, hi = percentile_interval(reps, level)
    return {**info, "value": float(value), "lo": lo, "hi": hi}


def cell_rows(
    info: dict, point: NDArray, reps: NDArray, level: float, keys: list[dict]
) -> list[dict]:
    """One row per cell; `keys[k]` describes cell k."""
    return [
        row({**info, **key}, point[k], reps[:, k], level) for k, key in enumerate(keys)
    ]


def difference_row(
    info: dict, stat: tuple, level: float, a: int, b: int, nuclei: NDArray
) -> dict:
    """Cell `a` minus cell `b` of a quantity (`stat` = its means and their replicates)."""
    point, reps = stat
    sides = {
        "value_a": float(point[a]),
        "value_b": float(point[b]),
        "nuclei_a": int(nuclei[a]),
        "nuclei_b": int(nuclei[b]),
    }
    return row({**info, **sides}, point[a] - point[b], reps[:, a] - reps[:, b], level)


def cell_keys(name: str, labels: list[str], cells: Cells) -> list[dict]:
    return [
        {name: label, "nuclei": int(n), "n_slides": int(s)}
        for label, n, s in zip(labels, cells.nuclei, cells.n_slides, strict=True)
    ]


def quantities(am: dict, calls: dict, part: dict) -> dict[str, NDArray]:
    """Per-nucleus values of the analysed model whose means per cell are reported."""
    kappa, letters = am["kappa"]["refit"], part["letters"]
    q: dict[str, NDArray] = {}
    for j in range(kappa.shape[1]):
        q[f"active {letters[j]}"] = kappa[:, j] > 0
    for j in range(kappa.shape[1]):
        q[f"contribution {letters[j]}"] = kappa[:, j] * np.float32(part["wu"][j])
    q[CALLED + ANALYSED] = am["call"]
    q[CALLED + MEAN] = calls["main"]["call"]
    q[CALLED + SELF] = calls["self"]["call"]
    q[OWN] = calls["self"]["p"]
    q["logit of the analysed model"] = am["z"]
    return q


# --------------------------------------------------------------------------
# tables
# --------------------------------------------------------------------------


def surroundings_tables(
    config: DictConfig, nuc: dict, q: dict[str, NDArray], W: NDArray, base: dict
) -> tuple[list[dict], list[dict]]:
    """Per population, radius and surroundings bin: the mean of each quantity; high - low."""
    ut, level = config.ut, float(config.rf.ci_level)
    labels, lo_b, hi_b = nuc["bin_labels"], int(ut.low_bin), int(ut.high_bin)
    rows, contrasts = [], []
    for population, mask in nuc["populations"].items():
        for r, b in nuc["bin"].items():
            cells = Cells(W, nuc["slide"], np.where(mask, b, -1), len(labels), level)
            info = {**base, "population": population, "radius_um": r}
            keys = cell_keys("bin", labels, cells)
            stats = {name: cells.mean(v) for name, v in q.items()}
            for with_context in (MEAN, ANALYSED):  # recall with - without context
                (pa, ra), (pb, rb) = stats[CALLED + with_context], stats[CALLED + SELF]
                stats[f"{CALLED}{with_context} - {SELF}"] = (pa - pb, ra - rb)
            for name, stat in stats.items():
                named = {**info, "quantity": name}
                rows += cell_rows(named, *stat, level, keys)
                named |= {"stratum": "all", "contrast": HIGH_LOW}
                contrasts.append(
                    difference_row(named, stat, level, hi_b, lo_b, cells.nuclei)
                )
        print(f"{population}: by surroundings done", flush=True)
    return rows, contrasts


def standardise(
    stat: tuple, weights: NDArray, weight_reps: NDArray, ok: NDArray, axis: int
) -> tuple[NDArray, NDArray]:
    """Weighted mean over `axis` of the (strata, bins) cells; NaN where a cell of it is thin."""
    point, reps = np.moveaxis(stat[0], axis, 0), np.moveaxis(stat[1], axis + 1, 1)
    out = (weights[:, None] * point).sum(0)
    out_reps = (weight_reps[:, :, None] * reps).sum(1)
    thin = ~ok.all(axis)
    out[thin] = np.nan
    out_reps[:, thin] = np.nan
    return out, out_reps


def strata_tables(
    config: DictConfig,
    nuc: dict,
    q: dict[str, NDArray],
    stratum: NDArray,
    W: NDArray,
    base: dict,
) -> tuple[list[dict], list[dict]]:
    """Concept activity and calls by surroundings within own-evidence strata, and standardised.

    Standardised over the strata (per bin) with the strata's shares of the population as
    weights, and over the bins (per stratum) with the bins' shares; a standardised value needs
    `min_cell_nuclei` nuclei in each of its cells.
    """
    ut, level = config.ut, float(config.rf.ci_level)
    labels, S, B = nuc["bin_labels"], int(ut.own_strata), len(nuc["bin_labels"])
    lo_b, hi_b = int(ut.low_bin), int(ut.high_bin)
    names = [str(s + 1) for s in range(S)]
    keep = [*(k for k in q if k.startswith(("active ", CALLED))), OWN]
    rows, contrasts = [], []
    for population in (PRIMARY, LARGE):
        mask = nuc["populations"][population]
        for r, b in nuc["bin"].items():
            cell = np.where(mask & (b >= 0), stratum * B + b, -1)
            cells = Cells(W, nuc["slide"], cell, S * B, level)
            info = {**base, "population": population, "radius_um": r}
            n = cells.den.sum(0).reshape(S, B)
            n_reps = cells.den_reps.reshape(-1, S, B)
            ok = n >= int(ut.min_cell_nuclei)
            total = n_reps.sum((1, 2))[:, None]
            weights = {
                0: (n.sum(1) / n.sum(), n_reps.sum(2) / total)
            }  # strata's shares
            weights[1] = (n.sum(0) / n.sum(), n_reps.sum(1) / total)  # bins' shares
            keys = [
                {"stratum": s, "bin": label, "nuclei": int(n[i, k])}
                for i, s in enumerate(names)
                for k, label in enumerate(labels)
            ]
            per_bin = [
                {"stratum": STANDARDISED, "bin": label, "nuclei": int(v)}
                for label, v in zip(labels, n.sum(0), strict=True)
            ]
            per_stratum = [
                {"stratum": s, "bin": STANDARDISED, "nuclei": int(v)}
                for s, v in zip(names, n.sum(1), strict=True)
            ]
            for name in keep:
                named = {**info, "quantity": name}
                point, reps = cells.mean(q[name])
                rows += cell_rows(named, point, reps, level, keys)
                stat = (point.reshape(S, B), reps.reshape(-1, S, B))
                with np.errstate(invalid="ignore"):
                    over_s = standardise(stat, *weights[0], ok, 0)
                    over_b = standardise(stat, *weights[1], ok, 1)
                rows += cell_rows(named, *over_s, level, per_bin)
                rows += cell_rows(named, *over_b, level, per_stratum)
                high_low = {**named, "contrast": HIGH_LOW}
                for i, s in enumerate(names):
                    within = (stat[0][i], stat[1][:, i])
                    contrasts.append(
                        difference_row(
                            {**high_low, "stratum": s}, within, level, hi_b, lo_b, n[i]
                        )
                    )
                high_low["stratum"] = STANDARDISED
                contrasts.append(
                    difference_row(high_low, over_s, level, hi_b, lo_b, n.sum(0))
                )
                top = {**named, "contrast": TOP_BOTTOM, "stratum": STANDARDISED}
                contrasts.append(difference_row(top, over_b, level, S - 1, 0, n.sum(1)))
        print(f"{population}: strata done", flush=True)
    return rows, contrasts


def auroc_table(
    config: DictConfig,
    nuc: dict,
    q: dict[str, NDArray],
    own: NDArray,
    W: NDArray,
    base: dict,
) -> list[dict]:
    """How well the surroundings and the own evidence tell whether a concept is active."""
    level, nb = float(config.rf.ci_level), int(config.ut.auroc_bins)
    n_s, slide = W.shape[1], nuc["slide"]
    scores = {f"surroundings share within {r:g} um": s for r, s in nuc["share"].items()}
    scores[OWN] = own

    def auc(h1: NDArray, h0: NDArray) -> NDArray:
        below = np.cumsum(h0, -1) - h0
        with np.errstate(invalid="ignore", divide="ignore"):
            return (h1 * (below + 0.5 * h0)).sum(-1) / (h1.sum(-1) * h0.sum(-1))

    def hist(cell: NDArray) -> NDArray:
        return np.bincount(cell, minlength=n_s * nb).reshape(n_s, nb).astype(np.float64)

    rows = []
    for population in (PRIMARY, LARGE):
        mask = nuc["populations"][population]
        for predictor, score in scores.items():
            idx = np.flatnonzero(mask & np.isfinite(score))
            b = (score[idx].astype(np.float64) * nb).astype(np.int64)
            cell = slide[idx] * nb + np.minimum(b, nb - 1)
            for name in [k for k in q if k.startswith("active ")]:
                state = q[name][idx]
                h1, h0 = hist(cell[state]), hist(cell[~state])
                info = {
                    **base,
                    "population": population,
                    "concept": name.removeprefix("active "),
                    "predictor": predictor,
                    "nuclei": len(idx),
                    "active_share": float(state.mean()),
                }
                point = float(auc(h1.sum(0), h0.sum(0)))
                rows.append(row(info, point, auc(W @ h1, W @ h0), level))
        print(f"{population}: AUROC done", flush=True)
    return rows


def disagreement_tables(
    config: DictConfig,
    nuc: dict,
    q: dict[str, NDArray],
    am: dict,
    calls: dict,
    W: NDArray,
    base: dict,
) -> tuple[list[dict], list[dict]]:
    """The carcinoma nuclei by the calls of the two models: where they lie, what is active."""
    ut, level = config.ut, float(config.rf.ci_level)
    half = int(np.searchsorted([float(v) for v in ut.bins], 0.5))  # bins below 0.5
    keep = [k for k in q if k.startswith("active ")]
    keep += [OWN, "logit of the analysed model"]
    without = calls["self"]["call"]
    rows, contrasts = [], []
    for with_context, call in ((ANALYSED, am["call"]), (MEAN, calls["main"]["call"])):
        group = np.where(call, np.where(without, 0, 1), np.where(without, 2, 3))
        for population in (PRIMARY, LARGE, SMALL):
            mask = nuc["populations"][population]
            for r, b in nuc["bin"].items():
                inside = mask & (b >= 0)
                cells = Cells(W, nuc["slide"], np.where(inside, group, -1), 4, level)
                whole = Cells(W, nuc["slide"], np.where(inside, 0, -1), 1, level)
                info = {
                    **base,
                    "population": population,
                    "radius_um": r,
                    "call_with_context": with_context,
                }
                stats = {name: cells.mean(q[name]) for name in keep}
                stats[SHARE] = cells.mean(nuc["share"][r])
                stats[IN_LOWEST] = cells.mean(b == int(ut.low_bin))
                stats["surroundings share below 0.5"] = cells.mean(b < half)
                with np.errstate(invalid="ignore", divide="ignore"):
                    part = (
                        cells.nuclei / whole.nuclei[0],
                        cells.den_reps / whole.den_reps,
                    )
                keys = cell_keys("group", GROUPS, cells)
                rows += cell_rows(
                    {**info, "quantity": OF_POPULATION}, *part, level, keys
                )
                for name, stat in stats.items():
                    named = {**info, "quantity": name}
                    rows += cell_rows(named, *stat, level, keys)
                    named["contrast"] = ONLY_WITHOUT_MINUS_BOTH
                    contrasts.append(
                        difference_row(named, stat, level, 2, 0, cells.nuclei)
                    )
    return rows, contrasts


def seed_tables(
    config: DictConfig, nuc: dict, seeds: list[dict], rows_of: NDArray, W: NDArray
) -> tuple[list[dict], list[dict]]:
    """Per seed and version: the share of nuclei with each concept active by surroundings."""
    ut, level = config.ut, float(config.rf.ci_level)
    labels, lo_b, hi_b = nuc["bin_labels"], int(ut.low_bin), int(ut.high_bin)
    slide = nuc["slide"][rows_of]
    rows, contrasts = [], []
    for seed in seeds:
        part = seed["part"]
        for version, kappa in seed["kappa"].items():
            for population in (PRIMARY, LARGE):
                mask = nuc["populations"][population][rows_of]
                for r, b in nuc["bin"].items():
                    cell = np.where(mask, b[rows_of], -1)
                    cells = Cells(W, slide, cell, len(labels), level)
                    keys = cell_keys("bin", labels, cells)
                    for j in range(kappa.shape[1]):
                        concept = part["letters"][j]
                        info = {
                            "model": part["name"],
                            "role": part["role"],
                            "version": version,
                            "population": population,
                            "radius_um": r,
                            "concept": concept,
                            "stable_or_matched": concept in part["known"],
                            "logit_weight": float(part["wu"][j]),
                        }
                        stat = cells.mean(kappa[:, j] > 0)
                        rows += cell_rows(info, *stat, level, keys)
                        info["contrast"] = HIGH_LOW
                        contrasts.append(
                            difference_row(info, stat, level, hi_b, lo_b, cells.nuclei)
                        )
            print(f"{part['name']} ({version}): seeds table done", flush=True)
    return rows, contrasts


def bridge(config: DictConfig, nuc: dict, am: dict, part: dict, exchange: dict) -> dict:
    """The unmodified target nuclei of the exchange, found among the test nuclei."""
    ut = config.ut
    r, hi_b = float(ut.radius_um), int(ut.high_bin)
    idx = {c: j for j, c in part["letters"].items()}
    out = {}
    for name, gid in exchange_targets(config).items():
        assert (nuc["y"][gid] == 1).all(), name
        share = nuc["share"][r][gid].astype(np.float64)
        active = am["kappa"]["refit"][gid] > 0
        out[name] = {
            "target_nuclei": len(gid),
            "surroundings_share_median": float(np.nanmedian(share)),
            "surroundings_share_quartiles": [
                float(v) for v in np.nanquantile(share, [0.25, 0.75])
            ],
            "share_in_the_highest_bin": float((nuc["bin"][r][gid] == hi_b).mean()),
            "share_in_small_foci": float(nuc["populations"][SMALL][gid].mean()),
            "active_whole_slide_codes": {
                c: float(active[:, idx[c]].mean()) for c in ut.concepts
            },
            "active_crops_of_the_exchange": {
                c: float(exchange[name][c]) for c in ut.concepts
            },
        }
    return out


# --------------------------------------------------------------------------
# criteria
# --------------------------------------------------------------------------


def pick(frame: pd.DataFrame, **where: object) -> pd.Series:
    m = np.ones(len(frame), bool)
    for k, v in where.items():
        m &= (frame[k] == v).to_numpy()
    assert m.sum() == 1, (where, int(m.sum()))
    return frame[m].iloc[0]


def span(r: pd.Series) -> list[float]:
    return [float(r["lo"]), float(r["hi"])]


def one_sided(r: pd.Series, sign: float) -> bool:
    """The whole interval lies on the side of `sign`."""
    return bool(sign * r["lo"] > 0 and sign * r["hi"] > 0)


def concept_criteria(
    config: DictConfig, con: pd.DataFrame, letter: str, ex: float
) -> dict:
    """Direction, size and own-evidence criteria of one concept (`ex`: the exchange's difference)."""
    ut = config.ut
    main = {
        "population": PRIMARY,
        "radius_um": float(ut.radius_um),
        "contrast": HIGH_LOW,
        "quantity": f"active {letter}",
    }
    raw = pick(con, **main, stratum="all")
    std = pick(con, **main, stratum=STANDARDISED)
    within = [pick(con, **main, stratum=str(s + 1)) for s in range(int(ut.own_strata))]
    sign = 1.0 if ex > 0 else -1.0
    res = {
        "difference": float(raw["value"]),
        "interval": span(raw),
        "exchange_difference": ex,
        "ratio_to_exchange": float(raw["value"] / ex),
        "standardised_difference": float(std["value"]),
        "standardised_interval": span(std),
        "standardised_to_unstandardised": float(std["value"] / raw["value"]),
        "within_strata_differences": [float(w["value"]) for w in within],
        "within_strata_intervals": [span(w) for w in within],
        "direction": one_sided(raw, sign),
    }
    res["size"] = bool(res["ratio_to_exchange"] >= float(ut.criteria.size_min_ratio))
    res["own_evidence"] = None  # a stratum cell holds too few nuclei
    if not np.isnan(std["value"]):
        ratio = float(ut.criteria.own_evidence_min_ratio)
        res["own_evidence"] = bool(
            res["standardised_to_unstandardised"] >= ratio
            and one_sided(std, sign)
            and all(one_sided(w, sign) for w in within)
        )
    return res


def criteria(config: DictConfig, t: dict, exchange: dict, nuc: dict) -> dict:
    """The criteria of `ut.criteria` on the primary population at the primary radius."""
    ut = config.ut
    r, labels = float(ut.radius_um), nuc["bin_labels"]
    out = {
        c: concept_criteria(
            config, t["con"], c, float(exchange["high"][c] - exchange["low"][c])
        )
        for c in ut.concepts
    }
    cell = {
        "population": PRIMARY,
        "radius_um": r,
        "quantity": f"{CALLED}{MEAN} - {SELF}",
    }
    low = pick(t["by"], **cell, bin=labels[int(ut.low_bin)])
    high = pick(t["by"], **cell, bin=labels[int(ut.high_bin)])
    out["models"] = {
        "lowest_bin_difference": float(low["value"]),
        "lowest_bin_interval": span(low),
        "highest_bin_difference": float(high["value"]),
        "highest_bin_interval": span(high),
        "holds": bool(low["hi"] < 0 and high["lo"] > 0),
    }
    d = pick(
        t["dis_con"],
        population=PRIMARY,
        radius_um=r,
        call_with_context=ANALYSED,
        quantity=SHARE,
    )
    out["disagreement"] = {
        "only_without_context": float(d["value_a"]),
        "both": float(d["value_b"]),
        "difference": float(d["value"]),
        "interval": span(d),
        "holds": bool(d["hi"] < 0),
    }
    first = out[str(ut.concepts[0])]
    flags = {
        "direction": first["direction"],
        "size": first["size"],
        "own evidence": first["own_evidence"],
        "models": out["models"]["holds"],
        "disagreement": out["disagreement"]["holds"],
    }
    out["flags"] = flags
    if not flags["direction"]:
        out["verdict"] = "the switch of the exchange is not seen on untouched tissue"
    elif all(v is True for v in flags.values()):
        out["verdict"] = "untouched tissue agrees with the exchange on every criterion"
    else:
        failed = [k for k, v in flags.items() if v is not True]
        out["verdict"] = "agrees in direction; not met: " + ", ".join(failed)
    return out


# --------------------------------------------------------------------------
# summary
# --------------------------------------------------------------------------

CRITERIA_TEXT = {
    "size_min_ratio": (
        "(A active, high - low) / the same difference in the exchange (S2 - T2) is at "
        "least this"
    ),
    "own_evidence_min_ratio": (
        "(the difference standardised over the own-evidence strata) / (unstandardised) is "
        "at least this, and the difference is above zero, interval included, standardised "
        "and within every stratum"
    ),
}


def pct(r: pd.Series, sign: str = "") -> str:
    if np.isnan(r["value"]):
        return "n/a"
    v, lo, hi = (100 * float(r[k]) for k in ("value", "lo", "hi"))
    return f"{v:{sign}.1f} [{lo:{sign}.1f}, {hi:{sign}.1f}]"


def signed(r: pd.Series) -> str:
    return pct(r, "+")


def wide(g: pd.DataFrame, index: str, order: list, columns: dict, name: str) -> str:
    """One row per value of `index`; `columns` maps a heading to (quantity, formatter)."""
    first = g[g["quantity"] == next(iter(columns.values()))[0]].set_index(index)
    table = {
        name: order,
        "nuclei": [f"{int(first.loc[k, 'nuclei']):,}" for k in order],
        "slides": [int(first.loc[k, "n_slides"]) for k in order],
    }
    for heading, (quantity, fmt) in columns.items():
        s = g[g["quantity"] == quantity].set_index(index)
        table[heading] = [fmt(s.loc[k]) for k in order]
    return tcn.md_table(pd.DataFrame(table))


def strata_grid(strata: pd.DataFrame, quantity: str, r: float, labels: list) -> str:
    """Bins by strata of one quantity on the primary population (%), with the standardised values."""
    g = strata[
        (strata["population"] == PRIMARY)
        & (strata["radius_um"] == r)
        & (strata["quantity"] == quantity)
    ]
    grid = g.pivot(index="bin", columns="stratum", values="value")
    cols = sorted(c for c in grid.columns if c != STANDARDISED)
    grid = grid.loc[[*labels, STANDARDISED], [*cols, STANDARDISED]]
    grid = (100 * grid).map(lambda v: "" if np.isnan(v) else f"{v:.1f}")
    grid.columns = [*(f"stratum {c}" for c in cols), "standardised over strata"]
    grid.index = [*labels, "standardised over surroundings"]
    return tcn.md_table(grid.rename_axis("surroundings share").reset_index())


def summary_head(config: DictConfig, checks: dict) -> list[str]:
    ut = config.ut
    calls = checks["calls"].items()
    stored = checks["stored_logit_vs_stored_prediction"].items()
    return [
        "# Concepts on untouched tissue by natural surroundings (PANDA Radboud test)",
        "",
        " ".join(str(config.metadata.description).split()),
        "",
        "## Stated before the results",
        "",
        *[f"- {' '.join(str(x).split())}" for x in ut.predictions],
        *[
            f"- Criterion `{k}`: {' '.join(str(v).split())}"
            + (f" ({CRITERIA_TEXT[k]})" if k in CRITERIA_TEXT else "")
            for k, v in OmegaConf.to_container(ut.criteria).items()
        ],
        "",
        "## Checks",
        "",
        (
            f"- Test nuclei: {checks['nuclei']:,}; per population: "
            + ", ".join(f"{k} {v:,}" for k, v in checks["populations"].items())
            + "."
        ),
        (
            "- Overall recall and specificity of the seed-mean calls against the thesis's "
            "groups run, largest absolute difference (points): "
            + ", ".join(
                f"{k} {v['max_abs_diff_to_groups_run_pct']:.1e}" for k, v in calls
            )
            + "."
        ),
        (
            "- Calls from the stored logit against the stored test prediction, share that "
            "differ: "
            + ", ".join(f"{k} {v['share_of_calls_that_differ']:.1e}" for k, v in stored)
            + "."
        ),
        (
            "- Refitted codes against the refit run's shares, largest absolute difference: "
            f"{checks['refit_shares_vs_refit_run_max_abs_diff']:.1e}."
        ),
        "",
    ]


def summary_differences(config: DictConfig, con: pd.DataFrame) -> str:
    ut = config.ut
    main = con[
        (con["population"] == PRIMARY) & (con["radius_um"] == float(ut.radius_um))
    ]
    kinds = {
        "high - low surroundings": ("all", HIGH_LOW),
        "the same, standardised over own evidence": (STANDARDISED, HIGH_LOW),
        "top - bottom own evidence, standardised over surroundings": (
            STANDARDISED,
            TOP_BOTTOM,
        ),
    }
    table = {"difference (points)": list(kinds)}
    for quantity in (*(f"active {c}" for c in ut.concepts), CALLED + MEAN):
        table[quantity] = [
            signed(pick(main, quantity=quantity, stratum=s, contrast=c))
            for s, c in kinds.values()
        ]
    return tcn.md_table(pd.DataFrame(table))


def summary_seeds(config: DictConfig, seed_con: pd.DataFrame) -> str:
    ut = config.ut
    g = seed_con[
        (seed_con["population"] == PRIMARY)
        & (seed_con["radius_um"] == float(ut.radius_um))
        & seed_con["concept"].isin(list(ut.concepts))
    ]
    order = g["concept"].map(list(ut.concepts).index)
    g = g.assign(order=order, row=np.arange(len(g)) // len(ut.concepts))
    g = g.sort_values(["row", "order"], kind="stable")
    table = {
        "model": g["model"],
        "version": g["version"],
        "concept (or its match)": g["concept"],
        "active in the lowest bin (%)": (100 * g["value_b"]).map("{:.1f}".format),
        "active in the highest bin (%)": (100 * g["value_a"]).map("{:.1f}".format),
        "difference (points)": [signed(x) for _, x in g.iterrows()],
    }
    return tcn.md_table(pd.DataFrame(table))


def summary_bridge(config: DictConfig, bridge_checks: dict) -> str:
    rows = []
    for name, v in bridge_checks.items():
        rows.append(
            {
                "set": name.replace("_", " "),
                "target nuclei": f"{v['target_nuclei']:,}",
                "median surroundings share": f"{v['surroundings_share_median']:.3f}",
                "in the highest bin (%)": f"{100 * v['share_in_the_highest_bin']:.1f}",
            }
        )
        for c in config.ut.concepts:
            here, there = (
                100 * v[k][c]
                for k in ("active_whole_slide_codes", "active_crops_of_the_exchange")
            )
            rows[-1][f"{c} active, whole slide / crop (%)"] = (
                f"{here:.1f} / {there:.1f}"
            )
    return tcn.md_table(pd.DataFrame(rows))


def points(value: float, span_: list[float]) -> str:
    return f"{100 * value:+.1f} [{100 * span_[0]:+.1f}, {100 * span_[1]:+.1f}]"


def summary_criteria(config: DictConfig, crit: dict) -> str:
    """The criteria (on the first concept) and the same readings of the second, as a table."""
    yes = {True: "yes", False: "no", None: "cannot be evaluated"}
    rows = []
    for k, c in enumerate(config.ut.concepts):
        x = crit[c]
        mark = (
            (lambda v: yes[v]) if k == 0 else (lambda v: f"{yes[v]} (not a criterion)")
        )
        within = ", ".join(f"{100 * v:+.1f}" for v in x["within_strata_differences"])
        rows += [
            {
                "reading": f"{c} active, high - low (points)",
                "result": points(x["difference"], x["interval"]),
                "holds": mark(x["direction"]),
            },
            {
                "reading": f"{c}: ratio to the exchange's difference "
                f"({100 * x['exchange_difference']:+.1f} points)",
                "result": f"{x['ratio_to_exchange']:.2f}",
                "holds": mark(x["size"]),
            },
            {
                "reading": f"{c}: standardised over own evidence (points); ratio to "
                "unstandardised; within the strata",
                "result": (
                    f"{points(x['standardised_difference'], x['standardised_interval'])}; "
                    f"{x['standardised_to_unstandardised']:.2f}; {within}"
                ),
                "holds": mark(x["own_evidence"]),
            },
        ]
    m, d = crit["models"], crit["disagreement"]
    rows += [
        {
            "reading": "recall with - without context, lowest bin; highest bin (points)",
            "result": (
                f"{points(m['lowest_bin_difference'], m['lowest_bin_interval'])}; "
                f"{points(m['highest_bin_difference'], m['highest_bin_interval'])}"
            ),
            "holds": yes[m["holds"]],
        },
        {
            "reading": "mean surroundings share: only the model without context finds - "
            "both find (points)",
            "result": points(d["difference"], d["interval"]),
            "holds": yes[d["holds"]],
        },
        {"reading": "verdict", "result": crit["verdict"], "holds": ""},
    ]
    return tcn.md_table(pd.DataFrame(rows))


def side_by_side(
    config: DictConfig, by: pd.DataFrame, exchange: dict, labels: list
) -> str:
    """The two conditions of the exchange beside the lowest and highest bin of untouched tissue."""
    ut = config.ut
    g = by[(by["population"] == PRIMARY) & (by["radius_um"] == float(ut.radius_um))]
    names = {c: (f"{c} active", f"active {c}") for c in ut.concepts}
    names["recall"] = ("found by the analysed model", CALLED + ANALYSED)
    donors = {"low": "benign donor tissue", "high": "carcinoma donor tissue"}
    rows = []
    for key, (heading, quantity) in names.items():
        r = {"share of the nuclei (%)": heading}
        for side, donor in donors.items():
            label = labels[int(ut[f"{side}_bin"])]
            r[f"exchange, {donor}"] = f"{100 * float(exchange[side][key]):.1f}"
            r[f"untouched, surroundings share {label}"] = pct(
                pick(g, quantity=quantity, bin=label)
            )
        rows.append(r)
    return tcn.md_table(pd.DataFrame(rows))


def summary(config: DictConfig, t: dict, checks: dict, nuc: dict) -> str:
    """The tables of the run as markdown (aggregates only)."""
    ut, labels = config.ut, nuc["bin_labels"]
    r = float(ut.radius_um)
    a, b = (f"active {c}" for c in ut.concepts[:2])
    concepts = {f"{c} active (%)": (f"active {c}", pct) for c in ut.concepts}
    recall = {
        "with context, analysed model (%)": (CALLED + ANALYSED, pct),
        "with context, seed mean (%)": (CALLED + MEAN, pct),
        "without context (%)": (CALLED + SELF, pct),
        "with - without context (points)": (f"{CALLED}{MEAN} - {SELF}", signed),
    }

    def bins(population: str, columns: dict) -> str:
        g = t["by"]
        g = g[(g["population"] == population) & (g["radius_um"] == r)]
        return wide(g, "bin", labels, columns, "surroundings share")

    lines = [
        *summary_head(config, checks),
        "## The exchange and untouched tissue side by side (analysed model, refit)",
        "",
        (
            "Exchange: the tumour pieces of run 37a916ab with donor tissue within 450 um. "
            f"Untouched: {PRIMARY}, by the natural surroundings within {r:g} um."
        ),
        "",
        side_by_side(config, t["by"], checks["exchange"], labels),
        "",
        f"## {PRIMARY}, surroundings within {r:g} um (analysed model, refit)",
        "",
        bins(PRIMARY, concepts),
        "",
        (
            "Share of the same nuclei called carcinoma (recall), each model at its "
            "validation Youden threshold:"
        ),
        "",
        bins(PRIMARY, recall),
        "",
        f"## At fixed evidence from the nucleus itself: {ut.concepts[0]} active (%)",
        "",
        (
            "Strata: quantiles of the seed-mean probability of the models trained without "
            f"context (1 = lowest). Empty: a cell with fewer than {int(ut.min_cell_nuclei)} "
            "nuclei."
        ),
        "",
        strata_grid(t["strata"], a, r, labels),
        "",
        f"The same for {ut.concepts[1]} active (%):",
        "",
        strata_grid(t["strata"], b, r, labels),
        "",
        "Recall of the model with context (seed mean, %) in the same cells:",
        "",
        strata_grid(t["strata"], CALLED + MEAN, r, labels),
        "",
        "## Differences",
        "",
        summary_differences(config, t["con"]),
        "",
        "## How well one number per nucleus tells whether the concept is active (AUROC)",
        "",
    ]
    g = t["auroc"]
    g = g[(g["population"] == PRIMARY) & g["concept"].isin(list(ut.concepts))]
    auroc = {
        "concept": g["concept"],
        "predictor": g["predictor"],
        "AUROC": [
            f"{x['value']:.3f} [{x['lo']:.3f}, {x['hi']:.3f}]" for _, x in g.iterrows()
        ],
        "nuclei with the concept active (%)": (100 * g["active_share"]).map(
            "{:.1f}".format
        ),
    }
    lines += [
        tcn.md_table(pd.DataFrame(auroc)),
        "",
        f"## {PRIMARY} by the calls of the two models ({r:g} um)",
        "",
    ]
    groups = {
        "share of the nuclei (%)": (OF_POPULATION, pct),
        "mean surroundings share (%)": (SHARE, pct),
        "in the lowest bin (%)": (IN_LOWEST, pct),
        **concepts,
    }
    for with_context in (ANALYSED, MEAN):
        g = t["dis"]
        g = g[
            (g["population"] == PRIMARY)
            & (g["radius_um"] == r)
            & (g["call_with_context"] == with_context)
        ]
        lines += [
            f"Call with context: {with_context}.",
            "",
            wide(g, "group", GROUPS, groups, "calls"),
            "",
        ]
    lines += [
        "## The three seeds",
        "",
        summary_seeds(config, t["seed_con"]),
        "",
        "## Other populations (descriptive)",
        "",
    ]
    called = {
        "called carcinoma, with context, seed mean (%)": (CALLED + MEAN, pct),
        "called carcinoma, without context (%)": (CALLED + SELF, pct),
    }
    for population in nuc["populations"]:
        if population != PRIMARY and population not in nuc["patterns"]:
            lines += [f"{population}:", "", bins(population, concepts | called), ""]
    lines += [
        "## By Gleason pattern (added after the first results, descriptive)",
        "",
        " ".join(str(ut.patterns_note).split()),
        "",
    ]
    for population in nuc["patterns"]:
        lines += [f"{population}:", "", bins(population, concepts | called), ""]
    lines += [
        "## The nuclei of the exchange on the untouched slides",
        "",
        summary_bridge(config, checks["bridge"]),
        "",
        "## Criteria",
        "",
        summary_criteria(config, checks["criteria"]),
        "",
    ]
    return "\n".join(lines)


# --------------------------------------------------------------------------
# analyze
# --------------------------------------------------------------------------


def stage_analyze(config: DictConfig, out: Path) -> None:
    ut = config.ut
    nuc, W = load_nuclei(config)
    data, slide = nuc["data"], nuc["slide"]
    checks: dict = {
        "nuclei": len(slide),
        "populations": {k: int(v.sum()) for k, v in nuc["populations"].items()},
        "nuclei_without_a_neighbour": {
            f"{r:g}": int((b < 0).sum()) for r, b in nuc["bin"].items()
        },
        "settings": OmegaConf.to_container(ut, resolve=True),
    }
    calls = model_calls(config, nuc, checks)
    order = lg.xai_order(
        config, data["slides"]["slide_id"].tolist(), slide, data["key"], nuc["y"]
    )
    parts = tcn.seed_parts(config)
    for part, m in zip(parts, config.tc.models, strict=True):
        part["run"] = str(m.run)
    analysed = next(p for p in parts if p["role"] == "analysed")
    am = analysed_model(config, analysed, order, calls, checks)
    base = {"model": analysed["name"], "version": "refit"}

    # own-evidence strata: quantiles on the primary population
    own = calls["self"]["p"]
    r0 = float(ut.radius_um)
    ref = nuc["populations"][PRIMARY] & (nuc["bin"][r0] >= 0)
    S = int(ut.own_strata)
    edges = np.quantile(own[ref], np.arange(1, S) / S)
    stratum = np.searchsorted(edges, own, side="right")
    checks["own_evidence_stratum_edges"] = [float(v) for v in edges]

    q = quantities(am, calls, analysed)
    by, con = surroundings_tables(config, nuc, q, W, base)
    strata, con_s = strata_tables(config, nuc, q, stratum, W, base)
    auroc = auroc_table(config, nuc, q, own, W, base)
    dis, con_d = disagreement_tables(config, nuc, q, am, calls, W, base)
    exchange = exchange_reference(config, analysed["name"])
    checks["exchange"] = {
        k: {c: float(v[c]) for c in (*ut.concepts, "recall")}
        for k, v in exchange.items()
    }
    checks["bridge"] = bridge(config, nuc, am, analysed, exchange)

    # the three seeds on the carcinoma nuclei
    rows_of = np.flatnonzero(nuc["y"] == 1)
    seeds = []
    for part in parts:
        if part["role"] == "analysed":
            kappa = {v: k[rows_of] for v, k in am["kappa"].items()}
        else:
            kappa = other_seed_codes(config, part, order, rows_of, calls, checks)
        seeds.append({"part": part, "kappa": kappa})
    seed_rows, seed_con = seed_tables(config, nuc, seeds, rows_of, W)

    t = {
        "by": pd.DataFrame(by),
        "con": pd.DataFrame(con + con_s),
        "strata": pd.DataFrame(strata),
        "auroc": pd.DataFrame(auroc),
        "dis": pd.DataFrame(dis),
        "dis_con": pd.DataFrame(con_d),
        "seeds": pd.DataFrame(seed_rows),
        "seed_con": pd.DataFrame(seed_con),
    }
    checks["criteria"] = criteria(config, t, exchange, nuc)
    files = {
        "by": "by_surroundings.csv",
        "con": "contrasts.csv",
        "strata": "own_evidence_strata.csv",
        "auroc": "auroc_of_concept_state.csv",
        "dis": "calls_of_the_two_models.csv",
        "dis_con": "calls_of_the_two_models_contrasts.csv",
        "seeds": "seeds_by_surroundings.csv",
        "seed_con": "seeds_contrasts.csv",
    }
    for key, name in files.items():
        t[key].to_csv(out / name, index=False)
    (out / "checks.json").write_text(json.dumps(checks, indent=1))
    (out / "summary.md").write_text(summary(config, t, checks, nuc))
    print(json.dumps({k: v for k, v in checks.items() if k != "settings"}, indent=1))


@with_cli_args(["+postprocessing=context_paper/untouched_concepts"])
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
        check_private(out, run_ids=ct_mod.run_ids(config) | runs)


if __name__ == "__main__":
    main()
