# ruff: noqa: N803  (W: resamples x slides, M: slides x slides, as in the other analyses)
"""Separation of carcinoma from benign nuclei by where the two nuclei lie (context paper).

The AUROC of a nucleus-level model is the share of the pairs of a carcinoma and a benign nucleus
in which the carcinoma nucleus gets the higher score. Here the pairs are split by where their
nuclei lie: at a given distance within one slide, in two slides that both hold carcinoma, or in
a slide with and a slide without carcinoma. The gain of a model with context over the same
tokens without context, read along this split, shows the scale at which the model decides. A
gain between nearby nuclei means that context helps to judge the single nucleus. A gain only
between distant nuclei, or only between slides, means that it tells regions or slides apart.

The analysis needs stored test predictions with one score per nucleus and no forward pass, so it
applies to any such model. Two cohorts, one config each (definitions and expectations there):

    python -m postprocessing.context_paper.separation_by_distance
    python -m postprocessing.context_paper.separation_by_distance \
        postprocessing=context_paper/separation_by_distance_mmci
    python -m postprocessing.context_paper.separation_by_distance \
        postprocessing=context_paper/separation_by_distance_reach
"""

import json
import multiprocessing as mp
from collections.abc import Sequence
from contextlib import nullcontext
from itertools import pairwise
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NamedTuple

import hydra
import numpy as np
import pandas as pd
from mlflow.artifacts import download_artifacts
from numpy.typing import NDArray
from omegaconf import DictConfig, OmegaConf
from rationai.mlkit import autolog, with_cli_args
from rationai.mlkit.lightning.loggers import MLFlowLogger
from scipy.spatial import cKDTree
from scipy.stats import rankdata
from tqdm import tqdm

import postprocessing.foci.receptive_field_radboud as rf
import postprocessing.transplants.context_transplant as ct_mod
from postprocessing.common import results_folder
from postprocessing.predictions import (
    label_predictions,
    load_ignore,
    load_labels,
    load_patient_resamples,
    load_run,
    nucleus_keys,
)
from postprocessing.privacy import check_private
from postprocessing.stats import interaction_rows, percentile_interval


OTHER, FREE = "other slides with carcinoma", "slides without carcinoma"
SAME = "same slide"
ALL_CARCINOMA = "all carcinoma"
OUTSIDE_SMALL_FOCI = "carcinoma outside small foci"
ALL_SLIDES = "all"
CELLS = 2 * 10**7  # distances held at once per process
DOWNLOAD = mp.get_context("fork").Lock()  # held while a run's predictions are fetched


class Nuclei(NamedTuple):
    """The test nuclei of a cohort, sorted by slide and key.

    `negatives` holds the benign populations (masks), `kept` the evaluated nuclei among those a
    prediction file holds, `weights` the (resamples, slides) multiplicities. `positives` holds
    carcinoma populations beside all carcinoma nuclei (PANDA: those outside small foci).
    """

    slide_ids: list[str]
    slide: NDArray[np.int64]
    key: NDArray[np.uint64]
    kept: NDArray[np.bool_]
    xy: NDArray[np.float64]  # um
    y: NDArray[np.int8]
    negatives: dict[str, NDArray[np.bool_]]
    weights: NDArray[np.float64]
    private: list[str]
    positives: dict[str, NDArray[np.bool_]] | None = None


class Design(NamedTuple):
    """What every model is read on: the pairs within slides and the nuclei between slides.

    `pairs`: per benign population (slide, distance bin, carcinoma nucleus, benign nucleus).
    `carcinoma`: the sampled carcinoma nuclei and their row in `rows` (slides with carcinoma).
    `benign`: per population the sampled benign nuclei and their column in `columns` (slides).
    """

    pairs: dict[str, NDArray[np.int64]]
    rows: NDArray[np.int64]
    carcinoma: tuple[NDArray[np.int64], NDArray[np.int64]]
    columns: dict[str, NDArray[np.int64]]
    benign: dict[str, tuple[NDArray[np.int64], NDArray[np.int64]]]


# --------------------------------------------------------------------------
# Pairs
# --------------------------------------------------------------------------


def partners(
    xy: NDArray,
    chosen: NDArray,
    benign: NDArray,
    edges: NDArray,
    rng: np.random.Generator,
) -> list[NDArray[np.int64]]:
    """(bin, carcinoma, benign): for each chosen nucleus one random benign nucleus per bin."""
    out = []
    step = max(1, CELLS // max(1, len(benign)))
    for part in np.array_split(chosen, max(1, int(np.ceil(len(chosen) / step)))):
        delta = xy[part][:, None] - xy[benign][None]
        which = np.digitize(np.hypot(delta[..., 0], delta[..., 1]), edges) - 1
        for k in range(len(edges) - 1):
            inside = which == k
            n = inside.sum(1)
            has = n > 0
            if not has.any():
                continue
            drawn = (rng.random(int(has.sum())) * n[has]).astype(np.int64) + 1
            order = np.cumsum(inside[has], axis=1, dtype=np.int32)
            j = (order == drawn[:, None]).argmax(1)
            out.append(np.stack([np.full(len(j), k), part[has], benign[j]], 1))
    return out


def slide_pairs(
    xy: NDArray,
    carcinoma: NDArray,
    benign: NDArray,
    edges: NDArray,
    near_um: float,
    per_bin: int,
    rng: np.random.Generator,
) -> NDArray[np.int64]:
    """(bin, carcinoma, benign) of one slide, at most `per_bin` pairs per distance bin.

    In every bin the carcinoma nuclei are a random sample of those with a benign nucleus at that
    distance, each paired with one such benign nucleus drawn at random. Bins below `near_um`
    draw from the nuclei with a benign nucleus within `near_um`, which are rare.
    """
    near = cKDTree(xy[benign]).query(xy[carcinoma])[0] < near_um
    pools = ((carcinoma[near], edges <= near_um), (carcinoma, edges >= near_um))
    out = []
    for pool, used in pools:
        e = edges[used]
        if len(pool) == 0 or len(e) < 2:
            continue
        chosen = rng.choice(pool, min(len(pool), per_bin), replace=False)
        first = int(np.flatnonzero(used)[0])
        for p in partners(xy, np.sort(chosen), benign, e, rng):
            p[:, 0] += first
            out.append(p)
    return np.concatenate(out) if out else np.empty((0, 3), np.int64)


_G: dict = {}


def _slide_job(s: int) -> NDArray[np.int64]:
    n, sp = _G["nuclei"], _G["config"].separation
    lo, hi = _G["starts"][s], _G["starts"][s + 1]
    carcinoma = np.flatnonzero(n.y[lo:hi] == 1)
    benign = np.flatnonzero(_G["negatives"][lo:hi])
    least = int(sp.min_nuclei)
    if min(len(carcinoma), len(benign)) < least:
        return np.empty((0, 4), np.int64)
    edges = np.asarray([float(e) for e in sp.distance_edges_um])
    rng = np.random.default_rng([int(sp.seed), s])
    pairs = slide_pairs(
        n.xy[lo:hi], carcinoma, benign, edges, float(sp.near_um), int(sp.per_bin), rng
    )
    pairs[:, 1:] += lo
    return np.column_stack([np.full(len(pairs), s), pairs])


def sampled(
    mask: NDArray[np.bool_],
    slide: NDArray,
    least: int,
    per_slide: int,
    seed: Sequence[int],
) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.int64]]:
    """The slides with at least `least` nuclei of `mask`, and up to `per_slide` of each.

    Returns the slides, the nuclei and the position of each nucleus's slide among the slides.
    """
    counts = np.bincount(slide[mask])
    slides = np.flatnonzero(counts >= least)
    i = np.flatnonzero(mask & np.isin(slide, slides))
    i = i[np.random.default_rng(list(seed)).permutation(len(i))]
    rank = pd.Series(slide[i]).groupby(slide[i]).cumcount().to_numpy()
    i = np.sort(i[rank < per_slide])
    return slides, i, np.searchsorted(slides, slide[i])


def build_design(config: DictConfig, n: Nuclei) -> Design:
    sp = config.separation
    starts = np.searchsorted(n.slide, np.arange(len(n.slide_ids) + 1))
    pairs: dict[str, NDArray[np.int64]] = {}
    for name, mask in n.negatives.items():
        _G.update(nuclei=n, config=config, starts=starts, negatives=mask)
        with mp.get_context("fork").Pool(int(sp.workers)) as pool:
            jobs = pool.imap(_slide_job, range(len(n.slide_ids)), chunksize=2)
            found = list(tqdm(jobs, total=len(n.slide_ids), desc=f"pairs, {name}"))
        pairs[name] = np.concatenate(found)
    least, seed = int(sp.min_nuclei), int(sp.seed)
    rows, i, row = sampled(
        n.y == 1, n.slide, least, int(sp.between.carcinoma), [seed, 10**6]
    )
    columns, benign = {}, {}
    for k, (name, mask) in enumerate(n.negatives.items()):
        columns[name], j, col = sampled(
            mask, n.slide, least, int(sp.between.benign), [seed, 10**6 + 1 + k]
        )
        benign[name] = (j, col)
    return Design(pairs, rows, (i, row), columns, benign)


# --------------------------------------------------------------------------
# One model on the design
# --------------------------------------------------------------------------


def pair_wins(
    p: NDArray, pairs: NDArray, n_slides: int, n_bins: int
) -> tuple[NDArray, NDArray]:
    """(slides, bins): the pairs, and those in which the carcinoma nucleus scores higher."""
    s, k, i, j = pairs.T
    won = (p[i] > p[j]) + 0.5 * (p[i] == p[j])
    cell, shape = s * n_bins + k, (n_slides, n_bins)
    count = np.bincount(cell, minlength=n_slides * n_bins).reshape(shape)
    wins = np.bincount(cell, weights=won, minlength=n_slides * n_bins).reshape(shape)
    return count, wins


def placements(
    p: NDArray,
    carcinoma: tuple[NDArray, NDArray],
    benign: tuple[NDArray, NDArray],
    shape: tuple[int, int],
) -> NDArray[np.float64]:
    """(slides with carcinoma, slides): share of the sampled pairs the carcinoma nucleus wins."""
    (i, row), (j, col) = carcinoma, benign
    order = np.argsort(p[i], kind="stable")
    high, row = p[i][order], row[order]
    size = np.bincount(row, minlength=shape[0])
    out = np.empty(shape)
    ends = np.searchsorted(col, np.arange(shape[1] + 1))
    for c in range(shape[1]):
        low = np.sort(p[j[ends[c] : ends[c + 1]]])
        below = np.searchsorted(low, high, "left") + np.searchsorted(low, high, "right")
        out[:, c] = np.bincount(row, weights=below / 2 / len(low), minlength=shape[0])
    return out / size[:, None]


def wins_of(p: NDArray, positive: NDArray[np.bool_]) -> float:
    """Pairs of a positive and a negative that the positive wins (ties half)."""
    n = int(positive.sum())
    return float(rankdata(p)[positive].sum()) - n * (n + 1) / 2


def pooled_parts(
    p: NDArray, y: NDArray, negative: NDArray[np.bool_], slide: NDArray, n_slides: int
) -> list[dict]:
    """The pooled AUROC over all pairs of the test set, split by where their nuclei lie."""
    use = (y == 1) | negative
    p, slide, pos = p[use], slide[use], y[use] == 1
    n1 = np.bincount(slide[pos], minlength=n_slides).astype(np.float64)
    n0 = np.bincount(slide[~pos], minlength=n_slides).astype(np.float64)
    free = n1 == 0
    ends = np.searchsorted(slide, np.arange(n_slides + 1))
    both = np.flatnonzero((n1 > 0) & (n0 > 0))
    same = sum(
        wins_of(p[ends[s] : ends[s + 1]], pos[ends[s] : ends[s + 1]]) for s in both
    )
    outside = pos | free[slide]
    wins = {
        ALL_SLIDES: wins_of(p, pos),
        SAME: same,
        FREE: wins_of(p[outside], pos[outside]) if free.any() else 0.0,
    }
    wins[OTHER] = wins[ALL_SLIDES] - wins[SAME] - wins[FREE]
    pairs = {
        ALL_SLIDES: n1.sum() * n0.sum(),
        SAME: float((n1 * n0).sum()),
        FREE: n1.sum() * n0[free].sum(),
    }
    pairs[OTHER] = pairs[ALL_SLIDES] - pairs[SAME] - pairs[FREE]
    return [
        {
            "part": part,
            "share_of_pairs": pairs[part] / pairs[ALL_SLIDES],
            "auroc": wins[part] / pairs[part] if pairs[part] else np.nan,
        }
        for part in (ALL_SLIDES, SAME, OTHER, FREE)
    ]


def stored_predictions(config: DictConfig, n: Nuclei, run: str) -> pd.DataFrame:
    """(slide, key, p) of every nucleus that an evaluation run scored on the test slides.

    From the first of `test_cache_dirs` that holds them, else from MLflow, one run at a time: a
    run holds a file per slide, and several runs at once slow the server down for everyone.
    What is fetched is kept in `kept_test_predictions` if that names a folder (read like one
    of `test_cache_dirs`), so that a run is fetched to a machine once.
    """
    files = (f"{run}.parquet", f"{run}.json")
    kept = config.get("kept_test_predictions")
    dirs = [Path(d) for d in config.test_cache_dirs] + ([Path(kept)] if kept else [])
    cache = next((d for d in dirs if all((d / f).exists() for f in files)), None)
    with TemporaryDirectory() as tmp, nullcontext() if cache else DOWNLOAD:
        df = load_run(
            run,
            n.slide_ids,
            cache or Path(kept or tmp),
            str(config.predictions_artifact),
        )[0]
    same = df["slide"].to_numpy()[n.kept], df["key"].to_numpy()[n.kept]
    assert np.array_equal(same[0], n.slide), f"{run[:8]}: other slides"
    assert np.array_equal(same[1], n.key), f"{run[:8]}: other nuclei"
    return df


def probabilities(config: DictConfig, n: Nuclei, run: str) -> NDArray[np.float32]:
    """The stored predictions of an evaluation run for the evaluated nuclei."""
    p = stored_predictions(config, n, run)["p"].to_numpy(np.float32)[n.kept]
    assert np.isfinite(p).all(), run[:8]
    return p


def _run_job(run: str) -> tuple[str, dict]:
    config, n, d = _G["config"], _G["nuclei"], _G["design"]
    given = _G["scores"].get(run)
    p = probabilities(config, n, run) if given is None else np.load(given)
    n_slides, n_bins = len(n.slide_ids), len(config.separation.distance_edges_um) - 1
    out: dict = {}
    for name, mask in n.negatives.items():
        shape = (len(d.rows), len(d.columns[name]))
        out[name] = {
            "within": pair_wins(p, d.pairs[name], n_slides, n_bins),
            "between": placements(p, d.carcinoma, d.benign[name], shape),
            "pooled": pooled_parts(p, n.y, mask, n.slide, n_slides),
        }
    return run, out


# --------------------------------------------------------------------------
# Values with intervals
# --------------------------------------------------------------------------


class Value(NamedTuple):
    """A separation: the point estimate, its resamples and what it rests on."""

    point: float
    reps: NDArray[np.float64]
    slides: int
    pairs: int


def within_value(
    count: NDArray, wins: NDArray, bins: Sequence[int], W: NDArray, least: int
) -> Value:
    """Mean over the slides with at least `least` pairs in the bins (every slide counts once)."""
    n, w = count[:, bins].sum(1), wins[:, bins].sum(1)
    ok = n >= least
    if not ok.any():
        return Value(np.nan, np.full(len(W), np.nan), 0, 0)
    rate = w[ok] / n[ok]
    with np.errstate(invalid="ignore"):
        reps = (W[:, ok] @ rate) / W[:, ok].sum(1)
    return Value(float(rate.mean()), reps, int(ok.sum()), int(n[ok].sum()))


def between_value(
    M: NDArray, rows: NDArray, columns: NDArray, take: NDArray[np.bool_], W: NDArray
) -> Value:
    """Mean over the pairs of slides in `take`; both slides of a pair are resampled."""
    if not take.any():
        return Value(np.nan, np.full(len(W), np.nan), 0, 0)
    a, b, t = W[:, rows], W[:, columns], take.astype(np.float64)
    with np.errstate(invalid="ignore"):
        reps = ((a @ (M * t)) * b).sum(1) / ((a @ t) * b).sum(1)
    slides = int(take.any(1).sum() + take.any(0).sum())
    return Value(float(M[take].mean()), reps, slides, int(take.sum()))


def seed_average(values: list[Value]) -> Value:
    v = values[0]
    return Value(
        float(np.mean([x.point for x in values])),
        np.mean([x.reps for x in values], axis=0),
        v.slides,
        v.pairs,
    )


def bin_labels(edges: Sequence[float]) -> list[str]:
    out = []
    for lo, hi in pairwise(edges):
        out.append(f"> {lo:g} um" if np.isinf(hi) else f"{lo:g} to {hi:g} um")
    return out


def places(config: DictConfig) -> dict[str, list[int]]:
    """The distance bins and the windows (groups of bins) read within slides."""
    sp = config.separation
    edges = [float(e) for e in sp.distance_edges_um]
    out = {label: [k] for k, label in enumerate(bin_labels(edges))}
    for name, (lo, hi) in sp.windows.items():
        a, b = edges.index(float(lo)), edges.index(float(hi))
        out[str(name)] = list(range(a, b))
    return out


def model_values(
    config: DictConfig, n: Nuclei, d: Design, results: list[dict], name: str
) -> dict[tuple[str, str], list[Value]]:
    """Per (group of slides with carcinoma, place): the value of every seed."""
    sp, W = config.separation, n.weights
    n_slides = len(n.slide_ids)
    carcinoma = np.bincount(n.slide[n.y == 1], minlength=n_slides)
    share = carcinoma / np.maximum(np.bincount(n.slide, minlength=n_slides), 1)
    edges = [float(e) for e in sp.burden_edges]
    group = np.where(carcinoma > 0, np.digitize(share, edges[1:-1]), -1)
    groups = {ALL_SLIDES: carcinoma > 0} | {
        f"carcinoma share {100 * lo:g} to {100 * hi:g} %": group == k
        for k, (lo, hi) in enumerate(pairwise(edges))
    }
    rows, columns = d.rows, d.columns[name]
    apart = rows[:, None] != columns[None]
    free = carcinoma[columns] == 0
    out: dict[tuple[str, str], list[Value]] = {}
    for label, chosen in groups.items():
        r = chosen[rows][:, None]
        for res in results:
            count, wins = res[name]["within"]
            count, wins = count * chosen[:, None], wins * chosen[:, None]
            M = res[name]["between"]
            for place, bins in places(config).items():
                v = within_value(count, wins, bins, W, int(sp.min_pairs))
                out.setdefault((label, place), []).append(v)
            for place, take in ((OTHER, apart & ~free), (FREE, apart & free)):
                v = between_value(M, rows, columns, r & take, W)
                out.setdefault((label, place), []).append(v)
    return out


def tables(
    config: DictConfig, n: Nuclei, d: Design, results: dict[str, dict]
) -> dict[str, pd.DataFrame]:
    sp = config.separation
    level = float(sp.ci_level)
    rows: dict[str, list[dict]] = {
        t: [] for t in ("separation", "by_carcinoma_share", "seeds", "pooled")
    }
    diff: list[dict] = []
    crossed: list[dict] = []
    for name, role in sp.negatives.items():
        base = {"benign_nuclei": name, "role": role}
        means: dict[str, dict[tuple[str, str], Value]] = {}
        for m, spec in sp.models.items():
            of_runs = [results[r] for r in spec.eval_runs]
            values = model_values(config, n, d, of_runs, name)
            means[m] = {k: seed_average(v) for k, v in values.items()}
            for (group, place), v in means[m].items():
                seeds = [x.point for x in values[group, place]]
                lo, hi = percentile_interval(v.reps, level)
                row = {
                    **base,
                    "model": m,
                    "label": spec.label,
                    "slides_with_carcinoma": group,
                    "place": place,
                    "separation": v.point,
                    "lo": lo,
                    "hi": hi,
                    "seed_min": min(seeds),
                    "seed_max": max(seeds),
                    "seeds": len(seeds),
                    "slides": v.slides,
                    "pairs": v.pairs,
                }
                table = "separation" if group == ALL_SLIDES else "by_carcinoma_share"
                rows[table].append(row)
                rows["seeds"] += [
                    {
                        **base,
                        "model": m,
                        "slides_with_carcinoma": group,
                        "place": place,
                        "eval_run": r[:8],
                        "separation": s,
                    }
                    for r, s in zip(spec.eval_runs, seeds, strict=True)
                ]
            rows["pooled"] += [
                {**base, "model": m, "label": spec.label, "eval_run": r[:8], **part}
                for r in spec.eval_runs
                for part in results[r][name]["pooled"]
            ]
        diff += differences(config, means, base, level)
        crossed += interactions(config, means, base, level)
    return {
        "separation": pd.DataFrame(rows["separation"]),
        "separation_by_carcinoma_share": pd.DataFrame(rows["by_carcinoma_share"]),
        "separation_per_seed": pd.DataFrame(rows["seeds"]),
        "differences": pd.DataFrame(diff),
        "interactions": pd.DataFrame(crossed),
        "pooled_auroc_parts": pd.DataFrame(rows["pooled"]),
    }


def differences(
    config: DictConfig,
    means: dict[str, dict[tuple[str, str], Value]],
    base: dict,
    level: float,
) -> list[dict]:
    """Model minus reference at every place, and how much more it changes at one than at another."""
    sp, out = config.separation, []
    for c in sp.comparisons:
        a, b = means[c.model], means[c.reference]
        deltas = {k: (a[k].point - b[k].point, a[k].reps - b[k].reps) for k in a}
        for group in dict.fromkeys(g for g, _ in deltas):
            here = {p: v for (g, p), v in deltas.items() if g == group}
            for far, near in sp.contrasts:
                (x, xr), (z, zr) = here[far], here[near]
                here[f"{far} minus {near}"] = (x - z, xr - zr)
            for place, (point, reps) in here.items():
                lo, hi = percentile_interval(reps, level)
                out.append(
                    {
                        **base,
                        "kind": c.kind,
                        "model": c.model,
                        "reference": c.reference,
                        "slides_with_carcinoma": group,
                        "place": place,
                        "difference": point,
                        "lo": lo,
                        "hi": hi,
                    }
                )
    return out


def interactions(
    config: DictConfig,
    means: dict[str, dict[tuple[str, str], Value]],
    base: dict,
    level: float,
) -> list[dict]:
    """Whether a step in the context changes one token more than another, at every place."""
    out = []
    specs = config.separation.get("interactions") or []
    for at in next(iter(means.values())) if specs else []:
        group, place = at
        if group != ALL_SLIDES:
            continue
        cells = {m: np.r_[v[at].point, v[at].reps] for m, v in means.items()}
        for c in specs:
            rows = interaction_rows(cells, c.step, c.against, level)
            out += [{**base, "name": c.name, "place": place, **row} for row in rows]
    return out


# --------------------------------------------------------------------------
# Cohorts
# --------------------------------------------------------------------------


def radboud_nuclei(config: DictConfig, test: tuple[dict, dict] | None = None) -> Nuclei:
    """The PANDA Radboud test nuclei; benign epithelium from the vertex rule of the masks.

    `test`: what `rf.test_data` returns, if it is loaded already.
    """
    data, ix = rf.test_data(config) if test is None else test
    for name in ("slide", "key", "y", "cls"):
        assert np.array_equal(ct_mod.load_array(config, name), data[name]), name
    y = data["y"].astype(np.int8)
    epithelium = data["cls"] == int(config.ct.benign_donor_class)
    small = np.isin(ix["bin"], ix["small_bins"])
    return Nuclei(
        slide_ids=data["slides"]["slide_id"].tolist(),
        slide=data["slide"].astype(np.int64),
        key=data["key"],
        kept=np.ones(len(y), bool),
        xy=np.asarray(ct_mod.load_array(config, "xy", mmap=False)),
        y=y,
        negatives={
            "benign epithelium": (y == 0) & epithelium,
            "all benign nuclei": y == 0,
        },
        weights=rf.resample_weights(config, data, ix),
        private=[],
        positives={OUTSIDE_SMALL_FOCI: (y == 1) & (ix["bin"] >= 0) & ~small},
    )


def positions(
    slides: pd.DataFrame, slide: NDArray, key: NDArray
) -> NDArray[np.float64]:
    """Nucleus centroids (um) in the order of (slide, key)."""
    xy = np.empty((len(key), 2))
    ends = np.searchsorted(slide, np.arange(len(slides) + 1))
    for s, row in enumerate(tqdm(slides.itertuples(), total=len(slides), desc="xy")):
        nuclei = pd.read_parquet(row.slide_nuclei_path, columns=["id", "centroid"])
        keys = nucleus_keys(nuclei["id"])
        order = np.argsort(keys, kind="stable")
        at = order[np.searchsorted(keys[order], key[ends[s] : ends[s + 1]])]
        assert np.array_equal(keys[at], key[ends[s] : ends[s + 1]]), f"slide row {s}"
        centroid = np.stack(nuclei["centroid"].to_numpy()[at]).astype(np.float64)
        xy[ends[s] : ends[s + 1]] = centroid * [float(row.mpp_x), float(row.mpp_y)]
    return xy


def mmci_slides(config: DictConfig) -> pd.DataFrame:
    """The MMCI test slides in the order of the analyses."""
    meta = pd.read_parquet(download_artifacts(config.metadata_uri))
    meta = meta.sort_values("slide_id", ignore_index=True)
    return meta.assign(patient_id=meta["patient_id"].astype(str))


def mmci_predictions(
    config: DictConfig, slide_ids: list[str], run: str
) -> pd.DataFrame:
    """(slide, key, p) of every nucleus of the MMCI test slides by an evaluation run."""
    cache = Path(config.test_cache_dirs[-1])
    return load_run(run, slide_ids, cache, str(config.predictions_artifact))[0]


def mmci_nuclei(config: DictConfig) -> Nuclei:
    """The labelled MMCI test nuclei under the final rule of the thesis, with patient resamples."""
    meta = mmci_slides(config)
    slide_ids = meta["slide_id"].tolist()
    first = next(iter(config.separation.models.values())).eval_runs[0]
    nuclei = mmci_predictions(config, slide_ids, first)
    labels = load_labels(meta, Path(config.supervision_dir), config.label_column)
    y, _ = label_predictions(nuclei, labels, meta["is_carcinoma"].to_numpy(bool))
    ignored = load_ignore(meta, Path(config.test_ignore_dir))
    merged = nuclei.merge(ignored, on=["slide", "key"], how="left", validate="1:1")
    kept = ~merged["ignore"].eq(True).to_numpy()
    assert int((~kept).sum()) == len(ignored), "ignored nuclei without a prediction"
    assert not (y[~kept] == 1).any(), "an ignored nucleus is labelled 1"
    slide = nuclei["slide"].to_numpy()[kept].astype(np.int64)
    key, y = nuclei["key"].to_numpy()[kept], y[kept].astype(np.int8)
    resamples = load_patient_resamples(
        config.resamples_run, config.resamples_artifact, meta["patient_id"]
    )
    assert resamples.seed == int(config.resamples_seed)
    return Nuclei(
        slide_ids=slide_ids,
        slide=slide,
        key=key,
        kept=kept,
        xy=positions(meta, slide, key),
        y=y,
        negatives={"all benign nuclei": y == 0},
        weights=resamples.weights,
        private=[*slide_ids, *meta["patient_id"].unique()],
    )


COHORTS = {"radboud": radboud_nuclei, "mmci": mmci_nuclei}


def models_read(config: DictConfig) -> DictConfig:
    """The config with the models of `separation.only` alone; all of them if none is named.

    A comparison or an interaction is kept if every model that it names is read.
    """
    only = [str(m) for m in config.separation.get("only") or []]
    if not only:
        return config
    config = config.copy()
    sp = config.separation
    unknown = sorted(set(only) - set(sp.models))
    assert not unknown, f"separation.only names no model: {unknown}"

    def read(names: list[str | None]) -> bool:
        return all(m is None or str(m) in only for m in names)

    sp.models = {m: sp.models[m] for m in only}
    sp.comparisons = [c for c in sp.comparisons if read([c.model, c.reference])]
    crossed = sp.get("interactions") or []
    sp.interactions = [c for c in crossed if read([*c.step, *c.against])]
    return config


# --------------------------------------------------------------------------


def compute(
    config: DictConfig,
    out: Path,
    n: Nuclei | None = None,
    scores: dict[str, Path] | None = None,
) -> Nuclei:
    """The tables of the config's models.

    `scores`: files with a score per nucleus of `n`, by the name listed under `eval_runs`, for
    models that are no evaluation run.
    """
    sp = config.separation
    n = COHORTS[sp.cohort](config) if n is None else n
    assert (np.diff(n.slide) >= 0).all(), "nuclei not sorted by slide"
    assert set(sp.negatives) == set(n.negatives), "benign populations of the config"
    design = build_design(config, n)
    _G.update(nuclei=n, config=config, design=design, scores=scores or {})
    runs = list(dict.fromkeys(r for m in sp.models.values() for r in m.eval_runs))
    with mp.get_context("fork").Pool(min(int(sp.run_workers), len(runs))) as pool:
        jobs = pool.imap_unordered(_run_job, runs)
        results = dict(tqdm(jobs, total=len(runs), desc="models"))
    for name, table in tables(config, n, design, results).items():
        table.to_csv(out / f"{name}.csv", index=False)
    n_slides = len(n.slide_ids)
    carcinoma = np.bincount(n.slide[n.y == 1], minlength=n_slides)
    labels = bin_labels([float(e) for e in sp.distance_edges_um])
    checks = {
        "nuclei": len(n.y),
        "carcinoma_nuclei": int((n.y == 1).sum()),
        "benign_nuclei": {k: int(v.sum()) for k, v in n.negatives.items()},
        "slides": n_slides,
        "slides_with_carcinoma": int((carcinoma > 0).sum()),
        "resamples": len(n.weights),
        "pairs_within_slides": {
            k: dict(
                zip(
                    labels,
                    np.bincount(v[:, 1], minlength=len(labels)).tolist(),
                    strict=True,
                )
            )
            for k, v in design.pairs.items()
        },
        "slides_between": {
            "with carcinoma": len(design.rows),
            **{k: len(v) for k, v in design.columns.items()},
        },
        "settings": OmegaConf.to_container(sp, resolve=True),
    }
    (out / "checks.json").write_text(json.dumps(checks, indent=1))
    return n


@with_cli_args(["+postprocessing=context_paper/separation_by_distance"])
@hydra.main(
    config_path="../../configs", config_name="postprocessing", version_base=None
)
@autolog
def main(config: DictConfig, logger: MLFlowLogger) -> None:
    config = models_read(config)
    with results_folder(logger) as out:
        n = compute(config, out)
        runs = {r for m in config.separation.models.values() for r in m.eval_runs}
        check_private(out, n.private, None if n.private else runs)


if __name__ == "__main__":
    main()
