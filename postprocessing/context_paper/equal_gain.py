# ruff: noqa: N803  (W: resamples x slides, as in the other analyses)
"""The rules that let the surroundings in, read at an equal gain and on pairs of close nuclei.

`explicit_surroundings` reads every rule at one strength. A rule that changes little then loses
little, so what a rule costs can only be compared where it gains as much as another. Here every
rule is read at rising strengths, and its readings are taken where it has gained a stated share
of what the long reach gains against the benign epithelium of slides without carcinoma
(`at_gain`): linearly between the two strengths around that point, in every resample of slides
anew. A rule that never gains as much has no reading there: resamples that do reach the gain do
not stand for it, so an expectation at that point counts as not read (`NOT_REACHED`).

With the logits of the short reach (`near`) and of the long reach (`far`) on the scale of the
validation labels, the calls of the short reach around a nucleus (`around`, the mean over the
radii of `explicit_surroundings.surroundings_term`) and a strength s:

    weighted average        near + s (far - near)
    bound on the long reach gated_reaches.smooth_bound(near, far, s)
    surroundings            near + s around
    bounded surroundings    gated_reaches.smooth_bound(near, around, s)
    gate                    near + s g (far - near), g of benefit_gate
    slide shift             near + s slide, slide the log odds of the mean probability that the
                            short reach calls on the whole slide: one number per slide, so the
                            order inside a slide stays

A rule may name its `recipients` (`RECIPIENTS`); every other nucleus keeps the logit of the
short reach. They are taken from the labels, so this says where a rule pays and is no model.

The second question is what a rule does to the order of two nuclei that lie close to each
other, a carcinoma nucleus and a benign one within `close_um`. Against the short reach a rule
puts some pairs right and others wrong; the difference is its net benefit. Another seed of the
short reach shows how many pairs move without any change of the rule. Every slide counts once.

    python -m postprocessing.context_paper.equal_gain
"""

import json
import multiprocessing as mp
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
from scipy.spatial import cKDTree

import postprocessing.context_paper.arm_predictions as arms
import postprocessing.context_paper.coupling_table as ctab
import postprocessing.context_paper.explicit_surroundings as explicit
import postprocessing.context_paper.gated_reaches as gated
import postprocessing.context_paper.local_prior_posthoc as lp
import postprocessing.context_paper.model_pairs as pairs_mod
import postprocessing.context_paper.natural_foci as nf
import postprocessing.context_paper.piece_size_sweep as ps
import postprocessing.context_paper.reach_by_token as rbt
import postprocessing.context_paper.separation_by_distance as sbd
import postprocessing.transplants.context_transplant as ct_mod
from postprocessing.common import results_folder
from postprocessing.context_paper import benefit_gate
from postprocessing.context_paper.stored_scores import Scores, calibrated
from postprocessing.privacy import check_private


SHORT, LONG = explicit.SHORT, explicit.LONG
OTHER_SEED = "another seed of the short reach"
AVERAGE, FAR_BOUND = "weighted average", "bound on the long reach"
AROUND, AROUND_BOUND = "surroundings", "bounded surroundings"
GATE, SLIDE = "gate", "slide shift"
RULES = (AVERAGE, FAR_BOUND, AROUND, AROUND_BOUND, GATE, SLIDE)
EVERYONE, ON_EPITHELIUM, ON_OTHERS = "every nucleus", "epithelium", "other nuclei"
NOT_NEAR = "all but the other nuclei near carcinoma"
RECIPIENTS = (EVERYONE, ON_EPITHELIUM, ON_OTHERS, NOT_NEAR)

ALL_BENIGN = "all benign nuclei"
GAIN = rbt.separation_name(nf.MORE, nf.NONE)
FOCI_ALL = f"recall, isolated foci, at an equal rate on {ALL_BENIGN}"
LITTLE_ALL = f"recall, little carcinoma, at an equal rate on {ALL_BENIGN}"
STRENGTH = "strength"
NOT_REACHED = "gain not reached"  # in place of what a rule reads there
CHUNK = 2000  # carcinoma nuclei whose neighbors are looked up at once
_G: dict = {}


class Parts(NamedTuple):
    """What the rules join, one value per nucleus; `gate` the learned share of the long reach.

    `slide`: the log odds of the mean called probability of the slide, its mean over slides zero.
    """

    near: NDArray[np.float64]
    far: NDArray[np.float64]
    around: NDArray[np.float64]
    gate: NDArray[np.float64]
    slide: NDArray[np.float64]


class Model(NamedTuple):
    """What is read under one label; `recipients`: the nuclei whose logit the rule changes."""

    label: str
    rule: str
    strength: float
    recipients: str = EVERYONE


class Pairs(NamedTuple):
    """Close nuclei: the carcinoma nucleus, the benign one, and their slide."""

    carcinoma: NDArray[np.int64]
    benign: NDArray[np.int64]
    slide: NDArray[np.int64]


def joined(rule: str, x: Parts, strength: float) -> NDArray[np.float64]:
    """The logits under the rule; at strength zero those of the short reach."""
    assert rule in RULES, rule
    if rule == FAR_BOUND:
        return gated.smooth_bound(x.near, x.far, strength)
    if rule == AROUND_BOUND:
        return gated.smooth_bound(x.near, x.around, strength)
    if rule == AROUND:
        return x.near + strength * x.around
    if rule == SLIDE:
        return x.near + strength * x.slide
    share = x.gate if rule == GATE else 1.0
    return x.near + strength * share * (x.far - x.near)


def slide_term(slide: NDArray, z: NDArray, clip: float) -> NDArray[np.float64]:
    """The log odds of the mean called probability of the slide, per nucleus; mean zero over slides."""
    _, at = np.unique(slide, return_inverse=True)
    mean = np.bincount(at, 1 / (1 + np.exp(-z))) / np.bincount(at)
    mean = mean.clip(clip, 1 - clip)
    term = np.log(mean / (1 - mean))
    return (term - term.mean())[at]


def near_carcinoma(
    slide: NDArray, xy: NDArray, y: NDArray, within_um: float
) -> NDArray[np.bool_]:
    """Whether a carcinoma nucleus lies within the distance; the nuclei are sorted by slide."""
    out = np.zeros(len(y), bool)
    starts = np.r_[np.flatnonzero(np.r_[True, np.diff(slide) > 0]), len(slide)]
    for a, b in pairwise(starts):
        of = xy[a:b][y[a:b] == 1]
        if len(of):
            d, _ = cKDTree(of).query(xy[a:b], distance_upper_bound=within_um)
            out[a:b] = np.isfinite(d)
    return out


def recipients_of(
    y: NDArray, epithelium: NDArray, near: NDArray
) -> dict[str, NDArray[np.bool_]]:
    """The nuclei that a rule changes, per name; `epithelium`: the benign one."""
    of_epithelium = (y == 1) | epithelium
    return {
        EVERYONE: np.ones(len(y), bool),
        ON_EPITHELIUM: of_epithelium,
        ON_OTHERS: ~of_epithelium,
        NOT_NEAR: of_epithelium | ~near,
    }


def at_strength(label: str, strength: float) -> str:
    return f"{label}, strength {strength:g}"


def at_share(label: str, share: float) -> str:
    return f"{label} at {100 * share:g} % of the gain"


# --------------------------------------------------------------------------
# Close nuclei
# --------------------------------------------------------------------------


def slide_pairs(
    xy: NDArray,
    carcinoma: NDArray,
    benign: NDArray,
    close_um: float,
    most: int,
    rng: np.random.Generator,
) -> NDArray[np.int64]:
    """(pairs, 2): carcinoma nuclei of one slide drawn at random, each with a benign one close by.

    `carcinoma` and `benign` are indices into `xy`. A carcinoma nucleus without a benign one
    within `close_um` forms no pair; of several one is drawn.
    """
    out: list[tuple[int, int]] = []
    if not len(carcinoma) or not len(benign):
        return np.empty((0, 2), np.int64)
    tree, order = cKDTree(xy[benign]), rng.permutation(carcinoma)
    for start in range(0, len(order), CHUNK):
        some = order[start : start + CHUNK]
        for i, near in zip(
            some, tree.query_ball_point(xy[some], close_um), strict=True
        ):
            if near:
                out.append((int(i), int(benign[rng.choice(near)])))
        if len(out) >= most:
            break
    return np.array(out[:most], np.int64).reshape(-1, 2)


def _pairs_of_slide(
    config: DictConfig, job: tuple[int, int, int]
) -> dict[str, NDArray[np.int64]]:
    cfg, n, (s, a, b) = config.equal_gain, _G["on"].nuclei, job
    carcinoma = a + np.flatnonzero(n.y[a:b] == 1)
    return {
        name: slide_pairs(
            n.xy,
            carcinoma,
            a + np.flatnonzero(of[a:b]),
            float(cfg.close_um),
            int(cfg.pairs_per_slide),
            np.random.default_rng([int(cfg.seed), s]),
        )
        for name, of in populations(n).items()
    }


def populations(n: sbd.Nuclei) -> dict[str, NDArray[np.bool_]]:
    """The benign nuclei that form pairs: the epithelium, and all of them."""
    return {nf.EPITHELIUM: n.negatives[nf.EPITHELIUM], ALL_BENIGN: n.y == 0}


def close_pairs(config: DictConfig, on: explicit.Split) -> dict[str, Pairs]:
    """The pairs of every slide, per benign population."""
    n = on.nuclei
    assert (np.diff(n.slide) >= 0).all(), "nuclei sorted by slide"
    ends = np.searchsorted(n.slide, np.arange(len(n.slide_ids) + 1))
    jobs = [(s, int(a), int(b)) for s, (a, b) in enumerate(pairwise(ends))]
    _G["on"] = on
    with mp.get_context("fork").Pool(int(config.equal_gain.workers)) as pool:
        found = pool.map(partial(_pairs_of_slide, config), jobs, chunksize=4)
    out = {}
    for name in populations(n):
        pairs = np.concatenate([of[name] for of in found])
        out[name] = Pairs(pairs[:, 0], pairs[:, 1], n.slide[pairs[:, 0]])
    return out


def pair_readings(
    pairs: dict[str, Pairs], own: NDArray, z: NDArray, W: NDArray
) -> rbt.Readings:
    """The share of the close pairs that `z` puts right and wrong against `own`, and the rest."""
    out = {}
    for name, p in pairs.items():
        before = own[p.carcinoma] > own[p.benign]
        after = z[p.carcinoma] > z[p.benign]
        at = np.unique(p.slide)

        def share(
            of: NDArray, slide: NDArray = p.slide, at: NDArray = at
        ) -> NDArray[np.float64]:
            mean = nf.per_group(of.astype(np.float64), slide, W.shape[1])
            return nf.over_slides(mean[at], at, W)

        right, wrong = share(after & ~before), share(before & ~after)
        out |= {
            (f"close pairs in the right order, {name}", rbt.UNTOUCHED): share(after),
            (f"close pairs put right, {name}", rbt.UNTOUCHED): right,
            (f"close pairs put wrong, {name}", rbt.UNTOUCHED): wrong,
            (f"close pairs, net benefit, {name}", rbt.UNTOUCHED): right - wrong,
        }
    return out


# --------------------------------------------------------------------------
# An equal gain
# --------------------------------------------------------------------------


def at_gain(reads: list[rbt.Readings], target: NDArray) -> rbt.Readings:
    """The readings where a rule has gained `target`, the value and every resample by itself.

    `reads`: of the rule at rising strengths, the first at strength zero. Between the first
    strength that gains as much and the one before it every reading is taken linearly.
    """
    gain = np.stack([r[GAIN, rbt.UNTOUCHED] for r in reads])
    gain = gain - gain[0]
    target = np.maximum(target, 0)
    enough = gain >= target
    above = enough.argmax(0)
    below = np.maximum(above - 1, 0)
    at = np.arange(gain.shape[1])
    step = gain[above, at] - gain[below, at]
    share = np.divide(
        target - gain[below, at], step, out=np.zeros(len(at)), where=above > 0
    )
    share = np.where(enough.any(0), share, np.nan)
    out = {}
    for key in reads[0]:
        x = np.stack([r[key] for r in reads])
        out[key] = x[below, at] * (1 - share) + x[above, at] * share
    return out


def with_equal_gains(
    config: DictConfig, token: str, read: dict[str, rbt.Readings]
) -> dict[str, rbt.Readings]:
    """`read` of one token with every rule at the stated shares of the long reach's gain added."""
    name = partial(explicit.model_name, token)
    short, long = (read[name(k)][GAIN, rbt.UNTOUCHED] for k in (SHORT, LONG))
    out = dict(read)
    for r in config.equal_gain.rules:
        label = str(r.label)
        rising = [read[name(SHORT)]] + [
            read[name(at_strength(label, float(s)))] for s in r.strengths
        ]
        for share in config.equal_gain.shares:
            target = float(share) * (long - short)
            out[name(at_share(label, float(share)))] = at_gain(rising, target)
    return out


def without_unreached(rules: pd.DataFrame) -> pd.DataFrame:
    """The rules, with none decided where a model never gains as much."""
    verdicts = ["read", "over_seeds"]
    return rules.assign(
        **{k: rules[k].where(rules["value"].notna(), NOT_REACHED) for k in verdicts}
    )


# --------------------------------------------------------------------------
# The models
# --------------------------------------------------------------------------


def parts_of(job: tuple[str, int]) -> tuple[Parts, Parts]:
    """What the rules join, of one token and seed: on the validation slides and on those read."""
    config, val, on, slides = (_G[k] for k in ("config", "val", "on", "val_slides"))
    cfg, n = config.equal_gain, on.nuclei
    short, long = _G["scores"][job]
    near, far = (calibrated(val, s)[0] for s in (short, long))
    places = {"validation": slides, "untouched": (n.slide, n.xy)}
    same = config.explicit_surroundings.split != "test"

    def around(where: str) -> NDArray[np.float64]:
        z = getattr(short, where)
        terms = [
            explicit.surroundings_term(config, *places[where], z, float(r))
            for r in cfg.radii_um
        ]
        return np.mean(terms, axis=0)

    def level(where: str) -> NDArray[np.float64]:
        z, clip = getattr(near, where), float(config.explicit_surroundings.clip)
        return slide_term(places[where][0], z, clip)

    def seen(where: str) -> NDArray[np.float64]:
        z = getattr(short, where)
        return benefit_gate.calls_around(config, cfg.gate, *places[where], z)

    share, read = np.zeros(len(near.validation)), np.zeros(len(near.untouched))
    if GATE in {str(r.rule) for r in cfg.rules}:
        share, gate = benefit_gate.fitted_gate(
            cfg.gate,
            near.validation,
            far.validation,
            seen("validation"),
            explicit.labeled(config, val, slides),
        )
        # the same nuclei: each by the gate of the other half
        read = share if same else gate(near.untouched, far.untouched, seen("untouched"))

    def parts(where: str, gate: NDArray) -> Parts:
        z = getattr(near, where), getattr(far, where)
        return Parts(*z, around(where), gate, level(where))

    first = parts("validation", share)
    return first, first if same else parts("untouched", read)


def read_model(
    job: tuple[str, int, Model],
) -> tuple[str, int, str, float, rbt.Readings]:
    """One token and seed under one rule at one strength."""
    token, seed, (label, rule, strength, recipients) = job
    config, on, W = _G["config"], _G["on"], _G["on"].weights
    first, read = _G["parts"][token, seed]
    if rule == OTHER_SEED:
        seeds = sorted(s for t, s in _G["parts"] if t == token)
        other = seeds[(seeds.index(seed) + 1) % len(seeds)]
        first_z, z = (p.near for p in _G["parts"][token, other])
    elif rule in (SHORT, LONG):
        first_z, z = (p.near if rule == SHORT else p.far for p in (first, read))
    else:
        first_z, z = (
            np.where(of[recipients], joined(rule, p, strength), p.near)
            for p, of in zip((first, read), _G["recipients"], strict=True)
        )
    t = float(rbt.thresholds(config, first_z, _G["val"], _G["rate"])[rbt.STATED])
    out = explicit.readings(config, on, z, t)
    n = on.nuclei
    of_all = lp.threshold_at_fpr(z[n.y == 0], float(config.equal_gain.benign_rate))
    found = (z[n.y == 1] >= of_all).astype(np.float64)
    small = rbt.natural_readings(config, on.groups, found, W)
    for name, kind in ((FOCI_ALL, nf.ISOLATED), (LITTLE_ALL, nf.LITTLE)):
        out[name, rbt.UNTOUCHED] = small[f"recall, {kind}", rbt.UNTOUCHED]
    out |= pair_readings(_G["pairs"], read.near, z, W)
    out[STRENGTH, rbt.UNTOUCHED] = np.full(len(W) + 1, strength)
    return token, seed, label, t, out


def models_of(config: DictConfig) -> list[Model]:
    """Every model read from logits; another seed of the short reach if there is one."""
    fixed = [Model(SHORT, SHORT, 0.0), Model(LONG, LONG, np.nan)]
    if len(config.reach_by_token.seeds) > 1:
        fixed.append(Model(OTHER_SEED, OTHER_SEED, 0.0))
    return fixed + [
        Model(
            at_strength(str(r.label), float(s)),
            str(r.rule),
            float(s),
            str(r.get("recipients", EVERYONE)),
        )
        for r in config.equal_gain.rules
        for s in r.strengths
    ]


def pairs_of(config: DictConfig) -> list[tuple[str, str]]:
    """Every model against the short reach, and the stated pairs; per token."""
    shares = [
        at_share(str(r.label), float(s))
        for r in config.equal_gain.rules
        for s in config.equal_gain.shares
    ]
    against = [m.label for m in models_of(config)[1:]] + shares
    named = [(label, SHORT) for label in against]
    named += [(str(p.model), str(p.reference)) for p in config.equal_gain.pairs]
    return [
        (explicit.model_name(t, a), explicit.model_name(t, b))
        for t in rbt.tokens_of(config)
        for a, b in named
    ]


# --------------------------------------------------------------------------


def analyze(
    config: DictConfig, cells: dict[rbt.Cell, dict[int, arms.TrainingRun]], out: Path
) -> None:
    """Writes models.csv, pairs.csv, pairs_by_seed.csv, rules.csv and checks.json to `out`."""
    cfg, seeds = config.equal_gain, rbt.seeds_of(config, cells)
    val = ctab.split_inputs(config, "validation")
    on = explicit.split_of(config, val)
    data, test = val["data"], config.explicit_surroundings.split == "test"
    slide = data["slide"].astype(np.int64)
    xy = sbd.positions(data["slides"], slide, data["key"]) if test else on.nuclei.xy
    dilations = [int(d) for d in config.reach_by_token.dilations]
    jobs = [(token, seed) for token in rbt.tokens_of(config) for seed in seeds]

    def stored(run: arms.TrainingRun) -> Scores:
        z = rbt.validation_logits(config, data, run).astype(np.float64)
        read = rbt.untouched_logits(config, on.nuclei, run) if test else z
        return Scores(z, explicit.NO_PIECES, read)

    # one after another: a run may have to be fetched from the tracking server
    scores = {
        (token, seed): [stored(cells[token, d][seed]) for d in dilations]
        for token, seed in jobs
    }
    print("all predictions read", flush=True)
    pairs = close_pairs(config, on)
    _G.update(config=config, val=val, on=on, val_slides=(slide, xy), scores=scores)
    _G.update(rate=ctab.baseline_fpr(config, val)[0], pairs=pairs)
    within, n = float(cfg.near_um), on.nuclei
    _G["recipients"] = [
        recipients_of(y, benign, near_carcinoma(of, at, y, within))
        for of, at, y, benign in (
            (slide, xy, data["y"], val["g"]["benign_epi"]),
            (n.slide, n.xy, n.y, n.negatives[nf.EPITHELIUM]),
        )
    ]
    with mp.get_context("fork").Pool(int(cfg.fits)) as pool:
        _G["parts"] = dict(
            zip(jobs, pool.map(parts_of, jobs, chunksize=1), strict=True)
        )
    print("surroundings and gates taken", flush=True)

    of_seed: dict = {seed: {} for seed in seeds}
    rows = []
    todo = [(*job, model) for model in models_of(config) for job in jobs]
    with mp.get_context("fork").Pool(int(cfg.workers)) as pool:
        for token, seed, label, t, read in pool.imap_unordered(read_model, todo):
            name = explicit.model_name(token, label)
            of_seed[seed][name] = read
            rows.append({"model": name, "seed": seed, "threshold": t})
    print(f"{len(todo)} models read", flush=True)

    def all_of(read: dict[str, rbt.Readings]) -> dict[str, dict[str, rbt.Readings]]:
        for token in rbt.tokens_of(config):
            read = with_equal_gains(config, token, read)
        return {rbt.STATED: read}

    named = pairs_of(config)
    mean = rbt.mean_of_seeds({s: {rbt.STATED: read} for s, read in of_seed.items()})
    table = pairs_mod.pairs_of(config, all_of(mean[rbt.STATED]), named)
    by_seed = pd.concat(
        [
            pairs_mod.pairs_of(config, all_of(read), named).assign(seed=s)
            for s, read in of_seed.items()
        ],
        ignore_index=True,
    )
    rules = without_unreached(rbt.rule_table(config, table, by_seed))
    pd.DataFrame(rows).sort_values(["model", "seed"]).to_csv(
        out / "models.csv", index=False
    )
    table.to_csv(out / "pairs.csv", index=False)
    by_seed.to_csv(out / "pairs_by_seed.csv", index=False)
    rules.to_csv(out / "rules.csv", index=False)
    checks = {
        "split": str(config.explicit_surroundings.split),
        "seeds": seeds,
        "slides": len(on.nuclei.slide_ids),
        "nuclei": len(on.nuclei.y),
        "rate_on_benign_epithelium": _G["rate"],
        "close_pairs": {name: len(p.slide) for name, p in pairs.items()},
        "slides_with_close_pairs": {
            name: len(np.unique(p.slide)) for name, p in pairs.items()
        },
    }
    (out / "checks.json").write_text(json.dumps(checks, indent=1))
    shown = ["rule", "value", "lo", "hi", "inside", "read", "over_seeds"]
    print(rules[shown].round(4).to_string(index=False))


@with_cli_args(["+postprocessing=context_paper/equal_gain"])
@hydra.main(
    config_path="../../configs", config_name="postprocessing", version_base=None
)
@autolog
def main(config: DictConfig, logger: MLFlowLogger) -> None:
    with results_folder(logger) as out:
        client = MlflowClient()
        with TemporaryDirectory() as tmp:
            runs = [
                arms.read_run(client, config, str(arm), str(run), Path(tmp))
                for arm in rbt.tokens_of(config).values()
                for run in config.arms[arm].runs
            ]
        analyze(config, rbt.cells_of(config, runs), out)
        known = {r.run_id for r in runs} | ps.comparison_run_ids(config)
        known |= {i for r in runs for made in r.predictions.values() for i in made}
        check_private(out, run_ids=known | ct_mod.run_ids(config))


if __name__ == "__main__":
    main()
