r"""The surroundings added to a local model after it has judged every nucleus by itself.

A model with a long reach takes the tissue far from a nucleus in before it decides; it gains
on slides without carcinoma and loses inside a slide and on small carcinoma
(`reach_by_token`). Here the same tissue is used afterwards: the model with the short reach
calls every nucleus, and the score of a nucleus is

    its own logit + strength x log odds of the mean called probability around it

with the mean over the OTHER nuclei of the slide within a radius (`surroundings_term`), or the
mean of that term over several radii. One trained model, no training, the radii and the strength
chosen on the validation slides. On request the nuclei around count by how alike their groups
are called (`alike_surroundings`), or the term is `bounded` as a far logit is in one of the
late fusions of Kim et al. (`gated_reaches.smooth_bound`): the calls around then confirm a score freely, and divide
the odds of a score that they contradict by two where it is sure and by three at even odds, at
most. This is one step of auto-context (Tu, CVPR 2008) with a fixed form and no new kind of
method; what is read is whether the cost of the long reach comes from the far tissue or from
where it enters.

Read beside the two reaches, the means of their logits (`reach_combination`) and, if listed,
known remedies that join both reaches nucleus by nucleus (`gated_reaches`) and gates that learn
where the surroundings help (`benefit_gate`), on the untouched slides of either split: the separation without a threshold, the small carcinoma and
the rates at the stated threshold, and two groups of nuclei whose surroundings speak against
their label (`against_their_surroundings`), where such a term can only do harm. On request
(`explicit_surroundings.pieces`) also on the pieces of the exchange test (`crop_terms`).

    python -m postprocessing.context_paper.explicit_surroundings
"""

import json
import multiprocessing as mp
from collections.abc import Callable, Mapping
from functools import partial
from itertools import pairwise
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NamedTuple

import hydra
import numpy as np
import pandas as pd
from mlflow.tracking import MlflowClient
from numpy.typing import NDArray
from omegaconf import DictConfig
from rationai.mlkit import autolog, with_cli_args
from rationai.mlkit.lightning.loggers import MLFlowLogger
from scipy.signal import fftconvolve

import postprocessing.context_paper.alike_surroundings as alike
import postprocessing.context_paper.arm_predictions as arms
import postprocessing.context_paper.coupling_table as ctab
import postprocessing.context_paper.gated_reaches as gated
import postprocessing.context_paper.model_pairs as pairs_mod
import postprocessing.context_paper.natural_foci as nf
import postprocessing.context_paper.neighbor_average as averages
import postprocessing.context_paper.piece_size_sweep as ps
import postprocessing.context_paper.reach_by_token as rbt
import postprocessing.context_paper.separation_by_distance as sbd
import postprocessing.context_paper.transplant_heads as th_mod
import postprocessing.foci.receptive_field_radboud as rf
import postprocessing.transplants.context_transplant as ct_mod
from postprocessing.common import results_folder
from postprocessing.context_paper import benefit_gate
from postprocessing.context_paper.stored_scores import Scores, calibrated
from postprocessing.privacy import check_private


SHORT, LONG = "short reach", "long reach"
SURROUNDED = "rate on benign epithelium surrounded by carcinoma"
ALONE = "recall, carcinoma surrounded by benign tissue"
NO_PIECES = np.empty(0)
# the own logit an added term is put on (`scale`): on the scale of the validation labels, or as stored
FITTED, ORIGINAL = "fitted", "original"
_G: dict = {}

# the term of every nucleus from slide (or crop), position and logit
type Term = Callable[[NDArray, NDArray, NDArray], NDArray[np.float64]]


class Split(NamedTuple):
    """The slides that are read: nuclei, small carcinoma, sides of the separation, resamples.

    `share`: the carcinoma share (labels) among the other nuclei within the stated radius.
    """

    nuclei: sbd.Nuclei
    groups: dict[str, nf.Groups]
    sides: nf.Sides
    weights: NDArray[np.float64]
    share: NDArray[np.float64]


class Crops(NamedTuple):
    """The read nuclei of the crops of the exchange test, and what reads their logits."""

    keys: pd.DataFrame
    inputs: rbt.Inputs


# --------------------------------------------------------------------------
# The surroundings of a nucleus
# --------------------------------------------------------------------------


def sums_around(
    xy: NDArray, values: NDArray, radius_um: float, cell_um: float
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Sum of `values` and number of the OTHER nuclei within the radius, for one slide.

    On a grid: the distance is that between the cells of two nuclei, so it is off by up to a
    cell either way.
    """
    at = np.floor((xy - xy.min(0)) / cell_um).astype(np.int64)
    shape = tuple(at.max(0) + 1)
    cell = np.ravel_multi_index(tuple(at.T), shape)
    m = int(radius_um // cell_um)
    steps = np.arange(-m, m + 1) * cell_um
    disk = (np.hypot(*np.meshgrid(steps, steps)) <= radius_um).astype(np.float64)

    def summed(weights: NDArray) -> NDArray:
        grid = np.bincount(cell, weights, minlength=int(np.prod(shape))).reshape(shape)
        return fftconvolve(grid, disk, mode="same").ravel()[cell] - weights

    n = np.round(summed(np.ones(len(xy)))).clip(min=0)
    return summed(np.asarray(values, np.float64)).clip(min=0), n


def per_slide(
    slide: NDArray, xy: NDArray, values: NDArray, radius_um: float, cell_um: float
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """`sums_around` on every slide; the nuclei are sorted by slide."""
    assert (np.diff(slide) >= 0).all(), "nuclei sorted by slide"
    starts = np.r_[np.flatnonzero(np.r_[True, np.diff(slide) > 0]), len(slide)]
    parts = [
        sums_around(xy[a:b], values[a:b], radius_um, cell_um)
        for a, b in pairwise(starts)
    ]
    total, n = (np.concatenate(x) for x in zip(*parts, strict=True))
    return total, n


def surroundings_term(
    config: DictConfig, slide: NDArray, xy: NDArray, z: NDArray, radius_um: float
) -> NDArray[np.float64]:
    """Log odds of the mean called probability of the other nuclei within the radius.

    `prior_nuclei` nuclei of the probability `prior` are added, which only counts where hardly
    any other nucleus lies within the radius.
    """
    cfg = config.explicit_surroundings
    called = 1 / (1 + np.exp(-z))
    total, n = per_slide(slide, xy, called, radius_um, float(cfg.cell_um))
    extra, prior = float(cfg.prior_nuclei), float(cfg.prior)
    mean = (total + extra * prior) / (n + extra)
    mean = mean.clip(float(cfg.clip), 1 - float(cfg.clip))
    return np.log(mean / (1 - mean))


def terms_of(config: DictConfig) -> dict[float | str, Term]:
    """What is read around a nucleus.

    The `surroundings_term` per radius and a term of alike groups per label, which are added,
    and per label what a gate sees (`benefit_gate.calls_around`).
    """
    cfg = config.explicit_surroundings
    added, gates = cfg.added, [g for g in cfg.gates if g.sees_around]
    radii = sorted({float(r) for a in added if "alike" not in a for r in a.radii_um})
    plain = {r: partial(surroundings_term, config, radius_um=r) for r in radii}
    groups = {
        str(a.label): partial(alike.alike_term, config, a)
        for a in added
        if "alike" in a
    }
    return (
        plain
        | groups
        | {str(g.label): partial(benefit_gate.calls_around, config, g) for g in gates}
    )


def crop_terms[K](
    config: DictConfig,
    n: sbd.Nuclei,
    untouched: NDArray,
    keys: pd.DataFrame,
    pieces: NDArray,
    terms: Mapping[K, Term],
) -> dict[K, NDArray[np.float64]]:
    """Each of the terms for the read nuclei `keys` of the exchange test.

    `pieces` holds their logits in the crops. Any other nucleus of a crop counts with the logit
    of its own slide (`untouched`). That of the short reach holds in the crop as well, save for
    nuclei that border on the exchange and are not read.
    """
    folder = ps.sweep_dir(config, "build")
    known = keys.assign(at=np.arange(len(keys)))
    out = {}
    for j in range(int(config.ct.shards_cpu)):
        table = pd.read_parquet(folder / f"crops_{j}.parquet").sort_values("start")
        with np.load(folder / f"members_{j}.npz") as f:
            gid, src, role = f["gid"], f["src"], f["role"]
        crop = np.repeat(np.arange(len(table)), table["length"])
        assert len(crop) == len(gid), "every nucleus lies in one crop"
        moved = table[["offset_x", "offset_y"]].to_numpy()[crop]
        xy = n.xy[gid] + np.where(src[:, None] > 0, moved, 0.0) * src[:, None]
        read = np.flatnonzero(role > 0)
        here = {"gid": gid[read], "src": src[read], "role": role[read]}
        here["crop_id"] = table["crop_id"].to_numpy()[crop[read]]
        at = pd.DataFrame(here).merge(
            known, on=th_mod.KEYS, how="left", validate="1:1"
        )["at"]
        assert at.notna().all(), "a read nucleus has no logit"
        at = at.to_numpy(np.int64)
        z = untouched[gid].astype(np.float64)
        z[read] = pieces[at]
        for k, term in terms.items():
            found = term(crop, xy, z)[read]
            if k not in out:
                out[k] = np.full((len(keys), *found.shape[1:]), np.nan)
            out[k][at] = found
    assert all(np.isfinite(term).all() for term in out.values())
    return out


def share_around(
    slide: NDArray, xy: NDArray, carcinoma: NDArray, radius_um: float, cell_um: float
) -> NDArray[np.float64]:
    """The share of carcinoma by the labels; NaN without another nucleus in the radius."""
    total, count = per_slide(slide, xy, carcinoma, radius_um, cell_um)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(count > 0, total / count, np.nan)


def carcinoma_share(config: DictConfig, n: sbd.Nuclei) -> NDArray[np.float64]:
    """`share_around` of the nuclei of the split."""
    cfg = config.explicit_surroundings
    radius, cell = float(cfg.groups.radius_um), float(cfg.cell_um)
    return share_around(n.slide, n.xy, n.y == 1, radius, cell)


# --------------------------------------------------------------------------
# The slides and the readings
# --------------------------------------------------------------------------


def split_of(config: DictConfig, val: dict) -> Split:
    """The slides of `explicit_surroundings.split`, as `reach_by_token` reads the test slides."""
    if config.explicit_surroundings.split == "test":
        data, ix = rf.test_data(config)
        n = sbd.radboud_nuclei(config, (data, ix))
    else:
        data, ix = val["data"], val["ix"]
        slide, y = data["slide"].astype(np.int64), data["y"].astype(np.int8)
        n = sbd.Nuclei(
            slide_ids=data["slides"]["slide_id"].tolist(),
            slide=slide,
            key=data["key"],
            kept=np.ones(len(y), bool),
            xy=sbd.positions(data["slides"], slide, data["key"]),
            y=y,
            negatives={nf.EPITHELIUM: val["g"]["benign_epi"]},
            weights=np.empty((0, 0)),
            private=[],
        )
    slides, carcinoma = len(n.slide_ids), n.slide[n.y == 1]
    foci = nf.foci_of(n, data["focus"], float(config.natural.alone_um))
    total = np.bincount(carcinoma, minlength=slides)
    kinds = nf.slide_kinds(config, total)
    weights = (
        rf.resample_weights(config, data, ix)
        if config.explicit_surroundings.split == "test"
        else drawn_weights(config, total > 0)
    )
    return Split(
        nuclei=n,
        groups=nf.natural_groups(*foci, carcinoma, slides),
        sides=nf.sides_of(
            config, kinds, carcinoma, n.slide[n.negatives[nf.EPITHELIUM]]
        ),
        weights=weights,
        share=carcinoma_share(config, n),
    )


def drawn_weights(config: DictConfig, positive: NDArray[np.bool_]) -> NDArray:
    """Resamples of the validation slides, within those with and those without carcinoma."""
    cfg = config.explicit_surroundings
    rng, n = np.random.default_rng(int(cfg.seed)), len(positive)
    W = np.zeros((int(cfg.validation_resamples), n))
    for stratum in (np.flatnonzero(positive), np.flatnonzero(~positive)):
        for w in W:
            w += np.bincount(rng.choice(stratum, len(stratum)), minlength=n)
    return W


def against_their_surroundings(
    config: DictConfig, on: Split, found: NDArray, called: NDArray
) -> rbt.Readings:
    """Nuclei whose surroundings speak against their label, every nucleus counting once.

    The benign epithelium with at least `surrounded` carcinoma around it that is called, and
    the carcinoma with less than `alone` around it that is found.
    """
    cfg, n = config.explicit_surroundings.groups, on.nuclei
    benign, carcinoma = n.negatives[nf.EPITHELIUM], n.y == 1
    out = {}
    for name, hit, of, use in (
        (SURROUNDED, called, benign, on.share[benign] >= float(cfg.surrounded)),
        (ALONE, found, carcinoma, on.share[carcinoma] < float(cfg.alone)),
    ):
        out[name, rbt.UNTOUCHED] = nf.over_slides(
            hit[use], n.slide[of][use], on.weights
        )
    return out


def readings(config: DictConfig, on: Split, z: NDArray, threshold: float) -> dict:
    """What is read of one model on the slides of the split, from its logits."""
    n = on.nuclei
    carcinoma, benign = z[n.y == 1], z[n.negatives[nf.EPITHELIUM]]
    found = (carcinoma >= threshold).astype(np.float64)
    called = (benign >= threshold).astype(np.float64)
    read = rbt.natural_readings(config, on.groups, found, on.weights)
    read |= rbt.rate_readings(config, n, called, on.weights)
    read |= against_their_surroundings(config, on, found, called)
    return read | rbt.separation_readings(on.sides, carcinoma, benign, on.weights)


# --------------------------------------------------------------------------
# The models
# --------------------------------------------------------------------------


def model_name(token: str, label: str) -> str:
    return f"{token}, {label}"


def own_kept(label: str) -> str:
    return f"own score and {label}"


def averaged(
    config: DictConfig,
    val_slides: tuple[NDArray, NDArray],
    on: Split,
    scores: Mapping[tuple[str, int], Scores],
) -> dict[tuple[str, int], dict[str, Scores]]:
    """The logits of several models averaged over the lists that the long reach reads.

    `explicit_surroundings.averaged`, as `neighbor_average` takes them; not in the crops of the
    exchange test, where the logits of most nuclei are unknown.
    """
    cfg, n = config.explicit_surroundings, on.nuclei
    assert not cfg.pieces, "the averages are not read in the crops"

    def means(slide: NDArray, xy: NDArray, z: list[NDArray]) -> NDArray:
        slides = int(slide.max()) + 1
        found = averages.slide_averages(cfg.averaged, xy, np.stack(z, 1), slide, slides)
        return found.astype(np.float64)

    first = means(*val_slides, [s.validation for s in scores.values()])
    read = first
    if cfg.split == "test":
        read = means(n.slide, n.xy, [s.untouched for s in scores.values()])
    return {
        job: {
            f"{averages.passes_name(int(p))}, dilation {d}": Scores(
                first[i, j, :, k], NO_PIECES, read[i, j, :, k]
            )
            for i, d in enumerate(cfg.averaged.dilations)
            for j, p in enumerate(cfg.averaged.passes)
        }
        for k, job in enumerate(scores)
    }


def scores_of(
    config: DictConfig,
    val: dict,
    val_slides: tuple[NDArray, NDArray],
    on: Split,
    short: Scores,
    long: Scores,
    keys: pd.DataFrame | None = None,
    listed: Mapping[str, Scores] | None = None,
    trained: Mapping[str, Scores] | None = None,
) -> dict[str, Scores]:
    """Per label the logits of a model; `keys` name the read nuclei of the crops, if any.

    `listed`: the logits of the short reach averaged over lists of neighbors (`averaged`). They
    are read alone and, with the same weight, beside the own score of the nucleus.
    `trained`: the stored logits of further networks, read as they are (`trained_runs`).
    """
    cfg = config.explicit_surroundings
    near, slope, offset = calibrated(val, short)
    far = calibrated(val, long)[0]
    out = {SHORT: short, LONG: long, **(trained or {})}
    for label, mean in (listed or {}).items():
        mean = Scores(*(slope * z + offset for z in mean))
        out[label] = mean
        out[own_kept(label)] = Scores(*(a + b for a, b in zip(near, mean, strict=True)))
    for m in cfg.means:
        w = float(m.short)
        out[str(m.label)] = Scores(
            *(w * a + (1 - w) * b for a, b in zip(near, far, strict=True))
        )
    if cfg.joined:
        y, benign = val["data"]["y"] == 1, val["g"]["benign_epi"]
        use = y | benign
        for j in cfg.joined:
            rule, member = gated.fitted_rule(
                j, near.validation[use], far.validation[use], y[use].astype(np.float64)
            )
            print(f"{j.label}: {member}", flush=True)
            out[str(j.label)] = Scores(
                *(rule(a, b) for a, b in zip(near, far, strict=True))
            )
    n = on.nuclei
    terms = terms_of(config)
    first = {k: term(*val_slides, short.validation) for k, term in terms.items()}
    read = (
        {k: term(n.slide, n.xy, short.untouched) for k, term in terms.items()}
        if cfg.split == "test"
        else first
    )
    moved = (
        dict.fromkeys(terms, NO_PIECES)
        if keys is None
        else crop_terms(config, n, short.untouched, keys, short.pieces, terms)
    )
    for a in cfg.added:
        assert all(isinstance(k, str) for k in a), (
            f"{a.label}: a key YAML reads as a flag"
        )
        of = [str(a.label)] if "alike" in a else [float(r) for r in a.radii_um]
        around = [
            float(a.strength) * np.mean([term[k] for k in of], axis=0)
            for term in (first, moved, read)
        ]
        bounded = bool(a.get("bounded", False))
        scale = str(a.get("scale", FITTED if bounded else ORIGINAL))
        assert scale in (FITTED, ORIGINAL), scale
        own = near if scale == FITTED else short
        out[str(a.label)] = Scores(
            *(
                gated.smooth_bound(z, t, 1.0) if bounded else z + t
                for z, t in zip(own, around, strict=True)
            )
        )
    for g in cfg.gates:
        label = str(g.label)
        seen = [term[label] if g.sees_around else None for term in (first, moved, read)]
        on_val = labeled(config, val, val_slides)
        share, gate = benefit_gate.fitted_gate(
            g, near.validation, far.validation, seen[0], on_val
        )
        moved_share, read_share = (
            gate(z, f, s if len(z) else None)
            for z, f, s in zip(near[1:], far[1:], seen[1:], strict=True)
        )
        if cfg.split != "test":  # the same nuclei, so by the gate of the other half
            read_share = share
        shares = (share, moved_share, read_share)
        print(f"{label}: mean share of the long reach {share.mean():.2f}", flush=True)
        out[label] = Scores(
            *(z + s * (f - z) for z, f, s in zip(near, far, shares, strict=True))
        )
    return out


def labeled(
    config: DictConfig, val: dict, val_slides: tuple[NDArray, NDArray]
) -> benefit_gate.Labeled:
    """The validation nuclei as the gates are fitted on them."""
    cfg, (slide, xy) = config.explicit_surroundings, val_slides
    carcinoma = val["data"]["y"] == 1
    y = np.where(carcinoma, 1, np.where(val["g"]["benign_epi"], 0, -1))
    radius, cell = float(cfg.groups.radius_um), float(cfg.cell_um)
    return benefit_gate.Labeled(
        slide, y, share_around(slide, xy, carcinoma, radius, cell)
    )


def crops_of(
    config: DictConfig, val: dict, rate: float, on: Split, run: arms.TrainingRun
) -> Crops | None:
    """What the pieces of the exchange test are read on, if they are; `run` names the nuclei."""
    if not config.explicit_surroundings.pieces:
        return None
    assert config.explicit_surroundings.split == "test", "the pieces are of test slides"
    folder = ps.sweep_dir(config, "units")
    inputs = rbt.Inputs(
        val=val,
        rate=rate,
        weights=on.weights,
        crops=ps.load_crops(config),
        units=pd.read_parquet(folder / "units.parquet"),
        members=pd.read_parquet(folder / "members.parquet"),
        nuclei=None,
        groups={},
        same_slide=None,
    )
    return Crops(rbt.piece_logits(config, run)[th_mod.KEYS], inputs)


def read_pair(job: tuple[str, int]) -> tuple[str, int, list[dict], dict]:
    """Every model of one token and seed: thresholds and readings."""
    config, val, on, crops = (_G[k] for k in ("config", "val", "on", "crops"))
    token, seed = job
    listed = scores_of(
        config,
        val,
        _G["val_slides"],
        on,
        *_G["scores"][job],
        None if crops is None else crops.keys,
        _G["averaged"].get(job),
        _G["trained"][job],
    )
    rows, read = [], {}
    for label, z in listed.items():
        name = model_name(token, label)
        t = rbt.thresholds(config, z.validation, val, _G["rate"])[rbt.STATED]
        rows.append({"model": name, "seed": seed, "threshold": t})
        read[name] = readings(config, on, z.untouched, t)
        if crops is not None:
            pieces = rbt.Logits(crops.keys.assign(z_model=z.pieces))
            stated = rbt.read_logits(config, crops.inputs, pieces, {rbt.STATED: t})
            read[name] |= stated[rbt.STATED][1]
    return token, seed, rows, read


def trained_runs(
    config: DictConfig, runs: list[arms.TrainingRun]
) -> dict[tuple[str, str], dict[int, arms.TrainingRun]]:
    """Per token and label of `trained` the runs by seed that have all predictions of `kinds`."""
    found: dict = {}
    for t in config.explicit_surroundings.trained:
        arguments = dict(t.get("arguments", {}))
        of_seed = found.setdefault((str(t.token), str(t.label)), {})
        for r in runs:
            if r.arm != str(t.arm) or any(
                r.arguments[k] != v for k, v in arguments.items()
            ):
                continue
            r = rbt.chosen(config, r)
            if all(rbt.predicted(r, str(kind)) for kind in config.kinds):
                assert r.seed not in of_seed, f"{t.label}: seed {r.seed} twice"
                of_seed[r.seed] = r
    return found


def with_trained(
    config: DictConfig, found: Mapping[tuple[str, str], Mapping[int, arms.TrainingRun]]
) -> DictConfig:
    """The config without the networks of `trained` that lack a seed, their pairs and rules."""
    config = config.copy()
    cfg, seeds = config.explicit_surroundings, set(config.reach_by_token.seeds)
    missing = {label for (_, label), runs in found.items() if seeds - set(runs)}
    for label in sorted(missing):
        print(f"{label}: not predicted yet, not read", flush=True)
    cfg.trained = [t for t in cfg.trained if str(t.label) not in missing]
    cfg.pairs = [p for p in cfg.pairs if not {str(p.model), str(p.reference)} & missing]
    gone = {model_name(t, label) for t in rbt.tokens_of(config) for label in missing}
    config.reach_by_token.rules = [
        r
        for r in config.reach_by_token.rules
        if not gone & set(str(r.of).split(" against "))
    ]
    return config


def analyze(
    config: DictConfig,
    cells: dict[rbt.Cell, dict[int, arms.TrainingRun]],
    networks: Mapping[tuple[str, str], Mapping[int, arms.TrainingRun]],
    out: Path,
) -> None:
    """Writes models.csv, pairs.csv, pairs_by_seed.csv and rules.csv to `out`.

    `networks`: of `trained_runs`, only those that are read (`with_trained`).
    """
    cfg, seeds = config.explicit_surroundings, rbt.seeds_of(config, cells)
    val = ctab.split_inputs(config, "validation")
    on = split_of(config, val)
    data = val["data"]
    slide = data["slide"].astype(np.int64)
    xy = (
        sbd.positions(data["slides"], slide, data["key"])
        if cfg.split == "test"
        else on.nuclei.xy
    )
    short, long = (int(d) for d in config.reach_by_token.dilations)

    jobs = [(token, seed) for token in rbt.tokens_of(config) for seed in seeds]
    rate = ctab.baseline_fpr(config, val)[0]
    crops = crops_of(config, val, rate, on, cells[jobs[0][0], short][jobs[0][1]])

    def stored(run: arms.TrainingRun) -> Scores:
        z = rbt.validation_logits(config, data, run).astype(np.float64)
        if cfg.split != "test":
            return Scores(z, NO_PIECES, z)
        pieces = NO_PIECES
        if crops is not None:
            read = crops.keys.merge(
                rbt.piece_logits(config, run), on=th_mod.KEYS, validate="1:1"
            )
            assert len(read) == len(crops.keys)
            pieces = read["z"].to_numpy(np.float64)
        return Scores(z, pieces, rbt.untouched_logits(config, on.nuclei, run))

    # one after another: a run may have to be fetched from the tracking server
    scores = {
        (token, seed): (
            stored(cells[token, short][seed]),
            stored(cells[token, long][seed]),
        )
        for token, seed in jobs
    }
    trained = {
        (token, seed): {
            label: stored(runs[seed])
            for (of, label), runs in networks.items()
            if of == token
        }
        for token, seed in jobs
    }
    print("all predictions read", flush=True)
    _G.update(config=config, val=val, on=on, val_slides=(slide, xy), scores=scores)
    listed = {}
    if cfg.averaged is not None:
        of_short = {job: short for job, (short, _) in scores.items()}
        listed = averaged(config, (slide, xy), on, of_short)
        print("averages over the lists taken", flush=True)
    _G.update(rate=rate, crops=crops, averaged=listed, trained=trained)
    rows, of_seed = [], {s: {rbt.STATED: {}} for s in seeds}
    with mp.get_context("fork").Pool(int(cfg.workers)) as pool:
        for token, seed, models, read in pool.imap(read_pair, jobs):
            rows += models
            of_seed[seed][rbt.STATED] |= read
            print(f"{token}, seed {seed}: read", flush=True)
    pd.DataFrame(rows).to_csv(out / "models.csv", index=False)
    pairs = [
        (model_name(t, str(p.model)), model_name(t, str(p.reference)))
        for t in rbt.tokens_of(config)
        for p in cfg.pairs
    ]
    table = pairs_mod.pairs_of(config, rbt.mean_of_seeds(of_seed), pairs)
    by_seed = pd.concat(
        [
            pairs_mod.pairs_of(config, r, pairs).assign(seed=s)
            for s, r in of_seed.items()
        ],
        ignore_index=True,
    )
    rules = rbt.rule_table(config, table, by_seed)
    table.to_csv(out / "pairs.csv", index=False)
    by_seed.to_csv(out / "pairs_by_seed.csv", index=False)
    rules.to_csv(out / "rules.csv", index=False)
    checks = {
        "split": str(cfg.split),
        "seeds": seeds,
        "slides": len(on.nuclei.slide_ids),
        "nuclei": len(on.nuclei.y),
        "nuclei_surrounded": int((on.share >= float(cfg.groups.surrounded)).sum()),
        "rate_on_benign_epithelium": _G["rate"],
    }
    (out / "checks.json").write_text(json.dumps(checks, indent=1))
    pd.set_option("display.width", 250)
    print(rules.round(4).to_string(index=False))


@with_cli_args(["+postprocessing=context_paper/explicit_surroundings"])
@hydra.main(
    config_path="../../configs", config_name="postprocessing", version_base=None
)
@autolog
def main(config: DictConfig, logger: MLFlowLogger) -> None:
    with results_folder(logger) as out:
        client, of_tokens = MlflowClient(), list(rbt.tokens_of(config).values())
        further = {str(t.arm) for t in config.explicit_surroundings.trained}
        listed = of_tokens + sorted(further - set(of_tokens))
        with TemporaryDirectory() as tmp:
            runs = [
                arms.read_run(client, config, str(arm), str(run), Path(tmp))
                for arm in listed
                for run in config.arms[arm].runs
            ]
        print(arms.table(runs), flush=True)
        networks = trained_runs(config, runs)
        read = with_trained(config, networks)
        kept = {
            (str(t.token), str(t.label)) for t in read.explicit_surroundings.trained
        }
        cells = rbt.cells_of(config, [r for r in runs if r.arm in of_tokens])
        analyze(read, cells, {k: v for k, v in networks.items() if k in kept}, out)
        known = {r.run_id for r in runs} | ps.comparison_run_ids(config)
        known |= {i for r in runs for made in r.predictions.values() for i in made}
        check_private(out, run_ids=known | ct_mod.run_ids(config))


if __name__ == "__main__":
    main()
