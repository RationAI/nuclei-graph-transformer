# ruff: noqa: N803  (W: resamples x slides, as in the other analyses)
r"""The regions of a slide beside a random placement of the same calls.

Spatial measures of tissue are taken from the classes that a classifier gives to nuclei: the
share of carcinoma in a region, what surrounds what. A classifier that reads the surroundings
of a nucleus may place its errors by these surroundings. Whether it does is read on the
untouched test slides, each cut into square regions (`regions.side_um`).

The control is a random placement of the same calls: in every slide the calls of a model are
placed at random among the nuclei of the same class of the annotation (stroma, benign
epithelium, every Gleason pattern). It keeps how many nuclei of every class of every slide are
called, so every score of the slide stays as it is, and it removes where the calls lie. Its
expectation for a region is known without drawing it: of every class the region holds, the
share that is called in the slide. What a model calls in a region is read as the difference
from that, in three quantities: the called share of the region, the carcinoma that is found and
the benign nuclei that are called.

- The pull: how the difference moves with the annotated carcinoma share of the region itself
  and of the rings of regions around it (`regions.rings`), all at once and inside slides (least
  squares with the slide's own mean removed, a region weighing as many nuclei as it holds).
  The coefficient of a ring is what that ring adds at an equal share of the region and of the
  other rings.
- The same difference for the carcinoma nuclei by the share of the last ring, and for the benign
  nuclei of the regions away from carcinoma (none in the region and in the rings before the
  last) by that share. Beside it the share of these nuclei that is called, which is not set
  against the slide's own rates: models that differ in how much they find (one without context
  beside one with it) are set beside each other at the thresholds with an equal rate on benign
  epithelium. For the carcinoma also the ratio: the carcinoma found over what the random
  placement finds there, one under the random placement. A model that finds little can lie
  only a little below the random placement as a difference; the ratio does not depend on how
  much a model finds.
- The same carcinoma beside the slide's other carcinoma. The random placement sets a group of
  regions beside the called share of the slide's whole class, the group's own nuclei among
  them: one classifier with the same two shares in two slides reads differently by how much
  of each slide's carcinoma lies in the group. Here the reference is the called share of the
  class in the slide outside the group, so the reading is the share found in the group minus
  the share found of the same slide's other carcinoma (and their ratio), with that share
  written beside it. Carcinoma of a class that a slide holds in the group alone has no such
  reference and is left out; `regions.csv` counts what remains.
- The dispersion: the squared difference of a region's called nuclei from the random placement,
  summed over the regions, over its expectation under the random placement. It is one if the
  calls lie at random and grows with the size of the clusters they come in.

Under the random placement every pull and difference is zero in expectation and the dispersion
is one; one placement is drawn and written beside the models as a check (`control.csv`).

The classes of the placement (`regions.classes`). `annotation`: the classes of the annotation, as
above. `binary`: carcinoma and everything else, which is what a table of positions, labels of
carcinoma and calls gives without any other annotation; stroma and benign epithelium are then
placed together, and so are the Gleason patterns.

The models are named and read as in `model_pairs`: the arms' trainings by their arguments, the
same named seeds for every model, a model the mean of its seeds' readings, and every stated pair
as the model minus its reference over the same resamples of slides (also per seed). A model is
read at the two thresholds of `reach_by_token` from its validation slides and at its own call, a
probability above one half. The expectations stated beforehand are read as rules
(`regions.rules`).

An operating point from the table alone (`regions.table_rate`). The two thresholds of
`reach_by_token` need labels of benign epithelium. With a rate stated here every model is also
read at the threshold at which it calls that share of the benign nuclei of the test slides,
all of them pooled: an equal rate of false alarms that needs the labels of carcinoma only. The
threshold is set once on the slides that are read and kept in every resample.

A trend (`regions.trends`): the slope of the readings of the stated models along the base-two
logarithm of a position that the config gives each of them (the distance of a nucleus to its
listed neighbors), by least squares. It is what a doubling of the position adds, and it is
taken in every resample of slides as the difference of a pair is.

Stored predictions (`arm_predictions`); no GPU. Only tables of groups of regions are written.

    python -m postprocessing.context_paper.regions_by_reach
    python -m postprocessing.context_paper.regions_by_reach \
        postprocessing=context_paper/regions_by_reach_seeds
    python -m postprocessing.context_paper.regions_by_reach \
        postprocessing=context_paper/regions_by_reach_none
"""

import json
from itertools import pairwise
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NamedTuple

import hydra
import numpy as np
import pandas as pd
from mlflow.tracking import MlflowClient
from numpy.typing import NDArray
from omegaconf import DictConfig, OmegaConf
from rationai.mlkit import autolog, with_cli_args
from rationai.mlkit.lightning.loggers import MLFlowLogger

import postprocessing.context_paper.arm_predictions as arms
import postprocessing.context_paper.burden_by_reach as bb
import postprocessing.context_paper.local_prior_posthoc as lp
import postprocessing.context_paper.model_pairs as mp
import postprocessing.context_paper.piece_size_sweep as ps
import postprocessing.context_paper.reach_by_token as rbt
import postprocessing.context_paper.separation_by_distance as sbd
import postprocessing.transplants.context_transplant as ct_mod
from postprocessing.common import results_folder
from postprocessing.privacy import check_private


HALF = bb.HALF  # the model's own call, in place of a rate's slides
TABLE = (
    "benign nuclei of the test slides"  # an equal rate from labels of carcinoma alone
)
TREND, DOUBLING = (
    "trend",
    "per doubling",
)  # beside a model and a pair: a slope over models
OWN = "own region"  # beside the rings: the region itself
SHARE = (
    "the called share"  # the three quantities that are read beside the random placement
)
FOUND = "the carcinoma found"
FALSE = "the benign nuclei called"
BESIDE_FOUND = "carcinoma found beside random placement"
BESIDE_FALSE = "benign nuclei called beside random placement"
OVER_RANDOM = "carcinoma found over random placement"
BESIDE_REST = "carcinoma found beside the slide's other carcinoma"
OVER_REST = "carcinoma found over the slide's other carcinoma"
RATE_REST = "share of the slide's other carcinoma found"
RATE_FOUND = "share of the carcinoma found"
RATE_FALSE = "share of the benign nuclei called"
DISPERSION = "dispersion of the regional counts"
ALL = "all regions"
AWAY = "away from carcinoma"
NO_SHARE = "far share none"
ANNOTATION, BINARY = "annotation", "binary"  # regions.classes


def pull_on(quantity: str) -> str:
    return f"pull on {quantity}"


def share_labels(edges: list[float]) -> list[str]:
    """The groups by the share of the last ring; a share equal to an edge belongs above it."""
    inner = [f"far share {lo:g} to {hi:g}" for lo, hi in pairwise(edges)]
    return [f"far share below {edges[0]:g}", *inner, f"far share {edges[-1]:g} or more"]


class Regions(NamedTuple):
    """The regions of the test slides, from the annotation alone.

    Per nucleus its region (`of`) and its class of the annotation in its slide (`group`: one
    number per slide and class); per class whether it is carcinoma; per region its slide, its
    nuclei by class, whether it is read, and its carcinoma shares (`names`: the region itself,
    then every ring; not a number for a ring without nuclei).
    """

    of: NDArray[np.int64]
    group: NDArray[np.int64]
    carcinoma: NDArray[np.bool_]
    slide: NDArray[np.int64]
    counts: NDArray[np.float64]
    read: NDArray[np.bool_]
    shares: NDArray[np.float64]
    names: list[str]

    @property
    def nuclei(self) -> NDArray[np.float64]:
        return self.counts.sum(1)

    @property
    def cancer(self) -> NDArray[np.float64]:
        """The carcinoma nuclei of every region."""
        return self.counts[:, self.carcinoma].sum(1)

    @property
    def away(self) -> NDArray[np.bool_]:
        """Regions without annotated carcinoma in themselves and in the rings before the last."""
        return self.read & (self.shares[:, :-1] == 0).all(1)


def classes_of(config: DictConfig, n: sbd.Nuclei) -> NDArray[np.int64]:
    """Per nucleus the class among whose nuclei of the slide the calls are placed at random.

    `regions.classes`: `annotation` (the stored classes of the annotation) or `binary`
    (carcinoma against every other nucleus, from the labels alone).
    """
    kind = str(config.regions.get("classes", ANNOTATION))
    if kind == BINARY:
        return (n.y == 1).astype(np.int64)
    assert kind == ANNOTATION, f"regions.classes: {kind}"
    cls = np.asarray(ct_mod.load_array(config, "cls"))
    assert len(cls) == len(n.y), "the classes are not those of the test nuclei"
    assert np.issubdtype(cls.dtype, np.integer), cls.dtype
    return cls.astype(np.int64)


def rings_of(config: DictConfig) -> dict[str, tuple[int, int]]:
    """Name: the nearest and the farthest step of a ring, in regions; nearest ring first."""
    rings = {str(k): (int(v[0]), int(v[1])) for k, v in config.regions.rings.items()}
    assert rings, "no ring is named"
    assert OWN not in rings, "a ring is named like the region itself"
    assert all(1 <= lo <= hi for lo, hi in rings.values()), rings
    return rings


def regions_of(config: DictConfig, n: sbd.Nuclei, cls: NDArray) -> Regions:
    """The slides cut into squares of the slide's own grid, with the rings around each.

    `cls`: the class of the annotation of every nucleus. A class is carcinoma or benign as a
    whole. A ring is every region between so many steps away, in either direction of the grid;
    a region is read if it and each of its rings hold `regions.min_nuclei` nuclei.
    """
    cfg, rings = config.regions, rings_of(config)
    classes, k = np.unique(cls, return_inverse=True)
    in_class = np.bincount(k, minlength=len(classes))
    cancer_of = np.bincount(k, n.y == 1, minlength=len(classes))
    assert ((cancer_of == 0) | (cancer_of == in_class)).all(), "a class of both labels"
    carcinoma = cancer_of > 0
    reach = max(hi for _, hi in rings.values())
    grid = np.floor(n.xy / float(cfg.side_um)).astype(np.int64)
    grid = (
        grid - grid.min(0) + reach
    )  # a margin, so that no step leaves the slide's numbers
    width, height = (int(m) + reach + 1 for m in grid.max(0))
    keys, of = np.unique(
        (n.slide * width + grid[:, 0]) * height + grid[:, 1], return_inverse=True
    )
    size = len(keys) * len(classes)
    by_class = np.bincount(of * len(classes) + k, minlength=size)
    counts = by_class.reshape(len(keys), len(classes)).astype(np.float64)
    nuclei, cancer = counts.sum(1), counts[:, carcinoma].sum(1)
    least = int(cfg.min_nuclei)
    assert least >= 1, "a region that is read holds nuclei"
    shares, read = [cancer / nuclei], nuclei >= least
    for lo, hi in rings.values():
        held, of_them = np.zeros(len(keys)), np.zeros(len(keys))
        steps = range(-hi, hi + 1)
        for dx, dy in ((x, y) for x in steps for y in steps):
            if max(abs(dx), abs(dy)) < lo:
                continue
            other = keys + dx * height + dy
            at = np.minimum(np.searchsorted(keys, other), len(keys) - 1)
            there = keys[at] == other
            held[there] += nuclei[at[there]]
            of_them[there] += cancer[at[there]]
        with np.errstate(invalid="ignore"):
            shares.append(of_them / held)
        read &= held >= least
    return Regions(
        of=of,
        group=n.slide * len(classes) + k,
        carcinoma=carcinoma,
        slide=keys // (width * height),
        counts=counts,
        read=read,
        shares=np.stack(shares, 1),
        names=[OWN, *rings],
    )


def share_groups(config: DictConfig, on: Regions) -> dict[tuple[str, str], NDArray]:
    """(quantity, group): its regions, by the carcinoma share of the last ring.

    The carcinoma nuclei of every region that is read, and the benign nuclei of the regions away
    from carcinoma; there the regions with none in the last ring are a group of their own.
    """
    cfg, far = config.regions, on.shares[:, -1]
    out = {}
    edges = [float(e) for e in cfg.found_edges]
    at = np.digitize(far, edges)
    for i, label in enumerate(share_labels(edges)):
        out[BESIDE_FOUND, label] = np.flatnonzero(on.read & (on.cancer > 0) & (at == i))
    edges = [float(e) for e in cfg.called_edges]
    at = np.digitize(far, edges)
    out[BESIDE_FALSE, f"{AWAY}, {NO_SHARE}"] = np.flatnonzero(on.away & (far == 0))
    for i, label in enumerate(share_labels(edges)):
        chosen = on.away & (far > 0) & (at == i)
        out[BESIDE_FALSE, f"{AWAY}, {label}"] = np.flatnonzero(chosen)
    return out


def group_table(config: DictConfig, on: Regions) -> pd.DataFrame:
    """What the annotation holds in the regions that are read, and in every group of them."""
    groups = {("", ALL): np.flatnonzero(on.read)} | share_groups(config, on)
    held = held_of(on)
    rows = []
    for (quantity, group), chosen in groups.items():
        others = (other_carcinoma(on, chosen, held) > 0)[on.slide[chosen]]
        with_others = (on.counts[chosen][:, on.carcinoma] * others).sum(1)
        rows.append(
            {
                "read for": quantity,
                "regions": group,
                "number of regions": len(chosen),
                "slides": len(np.unique(on.slide[chosen])),
                "nuclei": int(on.nuclei[chosen].sum()),
                "carcinoma nuclei": int(on.cancer[chosen].sum()),
                "carcinoma nuclei with other carcinoma in the slide": int(
                    with_others.sum()
                ),
                "slides with them": len(np.unique(on.slide[chosen][with_others > 0])),
            }
            | {
                f"carcinoma share, {name}": float(
                    np.average(on.shares[chosen, i], weights=on.nuclei[chosen])
                )
                for i, name in enumerate(on.names)
                if len(chosen)
            }
        )
    return pd.DataFrame(rows)


class Beside(NamedTuple):
    """Per region what a model calls beside a random placement of its calls.

    `found` and `false`: the carcinoma and the benign nuclei that are called, minus what the
    random placement gives in expectation; `spread`: the variance of the region's called nuclei
    under the random placement; `cancer_called` and `benign_called`: the called nuclei
    themselves; `called`: the called nuclei of every class of the region; `held` and `hit`:
    per slide and class its nuclei and how many of them are called.
    """

    found: NDArray[np.float64]
    false: NDArray[np.float64]
    spread: NDArray[np.float64]
    cancer_called: NDArray[np.float64]
    benign_called: NDArray[np.float64]
    called: NDArray[np.float64]
    held: NDArray[np.float64]
    hit: NDArray[np.float64]


def held_of(on: Regions) -> NDArray[np.float64]:
    """(slides, classes): the nuclei of every class that a slide holds, read or not."""
    classes = len(on.carcinoma)
    size = (int(on.slide.max()) + 1) * classes
    held = np.bincount(on.group, minlength=size).astype(np.float64)
    return held.reshape(-1, classes)


def other_carcinoma(on: Regions, chosen: NDArray, held: NDArray) -> NDArray[np.float64]:
    """(slides, carcinoma classes): the carcinoma of a slide outside these regions."""
    inside = np.zeros((len(held), int(on.carcinoma.sum())))
    np.add.at(inside, on.slide[chosen], on.counts[chosen][:, on.carcinoma])
    return held[:, on.carcinoma] - inside


def beside_rest(
    on: Regions, beside: Beside, chosen: NDArray
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Per region of a group its carcinoma beside the slide's carcinoma outside the group.

    Returns the carcinoma that is called, what the called share of the same class in the
    slide outside the group gives for as many nuclei, and these nuclei. Carcinoma of a class
    that the slide holds in the group alone enters none of the three.
    """
    slide, others = on.slide[chosen], other_carcinoma(on, chosen, beside.held)
    called = beside.called[chosen][:, on.carcinoma]
    inside = np.zeros(others.shape)
    np.add.at(inside, slide, called)
    rate = (beside.hit[:, on.carcinoma] - inside) / np.maximum(others, 1)
    counts = on.counts[chosen][:, on.carcinoma] * (others > 0)[slide]
    called = called * (others > 0)[slide]
    return called.sum(1), (counts * rate[slide]).sum(1), counts.sum(1)


def beside_random(n: sbd.Nuclei, on: Regions, called: NDArray) -> Beside:
    """`called`: per nucleus 1 if the model calls it carcinoma, else 0.

    Of the nuclei of a class that a slide holds, so many are called. Placed at random among
    them, a region that holds some of them gets a number of calls with the mean and the
    variance of drawing without replacement; the classes are placed apart from one another.
    """
    slides, classes = len(n.slide_ids), len(on.carcinoma)
    in_slide = np.bincount(on.group, minlength=slides * classes).astype(np.float64)
    in_slide = in_slide.reshape(slides, classes)
    hit = np.bincount(on.group, called, minlength=slides * classes)
    hit = hit.reshape(slides, classes)
    rate = (hit / np.maximum(in_slide, 1))[on.slide]
    held = in_slide[on.slide]
    expected = on.counts * rate
    left = (held - on.counts) / np.maximum(held - 1, 1)
    spread = (on.counts * rate * (1 - rate) * left).sum(1)
    by_class = np.bincount(
        on.of * classes + on.group % classes, called, minlength=on.counts.size
    ).reshape(on.counts.shape)
    found, false = by_class[:, on.carcinoma].sum(1), by_class[:, ~on.carcinoma].sum(1)
    return Beside(
        found=found - expected[:, on.carcinoma].sum(1),
        false=false - expected[:, ~on.carcinoma].sum(1),
        spread=spread,
        cancer_called=found,
        benign_called=false,
        called=by_class,
        held=in_slide,
        hit=hit,
    )


def random_ranks(on: Regions, seed: int) -> NDArray[np.int64]:
    """Per nucleus its place in a random order of the nuclei of its class in its slide."""
    order = np.lexsort((np.random.default_rng(seed).random(len(on.group)), on.group))
    first = np.r_[0, np.cumsum(np.bincount(on.group))]
    ranks = np.empty(len(order), np.int64)
    ranks[order] = np.arange(len(order)) - first[on.group[order]]
    return ranks


def placed_at_random(on: Regions, ranks: NDArray, called: NDArray) -> NDArray:
    """The same number of calls per slide and class, on the nuclei that a random order puts first."""
    hit = np.rint(np.bincount(on.group, called)).astype(np.int64)
    return (ranks < hit[on.group]).astype(np.float64)


def over_regions(
    above: NDArray, below: NDArray, slide: NDArray, W: NDArray
) -> NDArray[np.float64]:
    """The sum of one over the sum of the other over regions, then in every resample of slides."""
    top = np.bincount(slide, above, minlength=W.shape[1])
    bottom = np.bincount(slide, below, minlength=W.shape[1])
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.r_[top.sum() / bottom.sum(), (W @ top) / (W @ bottom)]


def pulls(
    x: NDArray, difference: NDArray, weight: NDArray, slide: NDArray, W: NDArray
) -> NDArray[np.float64]:
    """The least-squares coefficients of a difference on the shares, inside slides.

    `x`: (regions, shares); `difference`: called nuclei minus the random placement, per region;
    `weight`: the nuclei that it is a share of. The difference per nucleus is set on the shares
    with the slide's own weighted means removed, a region weighing its nuclei. Returns
    (1 + resamples, shares); not a number where the shares do not tell each other apart.
    """
    slides, p = W.shape[1], x.shape[1]
    total = np.maximum(np.bincount(slide, weight, minlength=slides), 1e-300)
    means = [np.bincount(slide, weight * x[:, i], minlength=slides) for i in range(p)]
    x = x - (np.stack(means, 1) / total[:, None])[slide]
    squares = np.empty((slides, p, p))
    for i in range(p):
        for j in range(i, p):
            both = np.bincount(slide, weight * x[:, i] * x[:, j], minlength=slides)
            squares[:, i, j] = squares[:, j, i] = both
    with_it = [
        np.bincount(slide, difference * x[:, i], minlength=slides) for i in range(p)
    ]
    w = np.concatenate([np.ones((1, slides)), W])
    left = np.einsum("rs,sij->rij", w, squares)
    right = w @ np.stack(with_it, 1)
    out = np.full(right.shape, np.nan)
    told = np.linalg.cond(left) < 1e10
    out[told] = np.linalg.solve(left[told], right[told][..., None])[..., 0]
    return out


def region_readings(
    config: DictConfig, on: Regions, beside: Beside, W: NDArray
) -> rbt.Readings:
    """Every quantity of the module for one model at one threshold.

    The second name of a reading is the region or ring (a pull), the group of regions (a
    difference from the random placement, and the share that is called) or `ALL` (the
    dispersion).
    """
    out: rbt.Readings = {}
    benign = on.nuclei - on.cancer
    parts = {
        SHARE: (beside.found + beside.false, on.nuclei),
        FOUND: (beside.found, on.cancer),
        FALSE: (beside.false, benign),
    }
    for quantity, (difference, weight) in parts.items():
        use = on.read & (weight > 0)
        slopes = pulls(on.shares[use], difference[use], weight[use], on.slide[use], W)
        for i, name in enumerate(on.names):
            out[pull_on(quantity), name] = slopes[:, i]
    of = {
        BESIDE_FOUND: (beside.found, RATE_FOUND, beside.cancer_called, on.cancer),
        BESIDE_FALSE: (beside.false, RATE_FALSE, beside.benign_called, benign),
    }
    for (quantity, group), chosen in share_groups(config, on).items():
        difference, rate, called, weight = of[quantity]
        for name, above in ((quantity, difference), (rate, called)):
            out[name, group] = over_regions(
                above[chosen], weight[chosen], on.slide[chosen], W
            )
        if quantity == BESIDE_FOUND:
            placed = (called - difference)[chosen]
            out[OVER_RANDOM, group] = over_regions(
                called[chosen], placed, on.slide[chosen], W
            )
            found, given, nuclei = beside_rest(on, beside, chosen)
            for name, above, below in (
                (BESIDE_REST, found - given, nuclei),
                (OVER_REST, found, given),
                (RATE_REST, given, nuclei),
            ):
                out[name, group] = over_regions(above, below, on.slide[chosen], W)
    read, both = on.read, beside.found + beside.false
    out[DISPERSION, ALL] = over_regions(
        both[read] ** 2, beside.spread[read], on.slide[read], W
    )
    return out


def table_threshold(n: sbd.Nuclei, z: NDArray, rate: float) -> float:
    """The logit at which the share `rate` of the benign nuclei of the slides is called."""
    return float(lp.threshold_at_fpr(z[n.y == 0], rate))


def read_scores(
    config: DictConfig,
    n: sbd.Nuclei,
    W: NDArray,
    regions: Regions,
    ranks: NDArray,
    z: NDArray,
    threshold: dict[str, float],
) -> tuple[dict[str, rbt.Readings], dict[str, rbt.Readings], dict[str, float]]:
    """Per threshold the readings of one model from its scores, and of its calls placed at random.

    `z`: a score per nucleus, `threshold` on its scale. With `regions.table_rate` also at the
    threshold of `TABLE`; the thresholds that were read are returned.
    """
    rate = config.regions.get("table_rate")
    if rate is not None:
        threshold = threshold | {TABLE: table_threshold(n, z, float(rate))}
    model: dict[str, rbt.Readings] = {}
    control: dict[str, rbt.Readings] = {}
    for where, t in threshold.items():
        called = (z >= t).astype(np.float64)
        for into, calls in (
            (model, called),
            (control, placed_at_random(regions, ranks, called)),
        ):
            beside = beside_random(n, regions, calls)
            into[where] = region_readings(config, regions, beside, W)
    return model, control, threshold


def read_model(
    config: DictConfig,
    on: rbt.Inputs,
    regions: Regions,
    ranks: NDArray,
    run: arms.TrainingRun,
    threshold: dict[str, float],
) -> tuple[dict[str, rbt.Readings], dict[str, rbt.Readings], dict[str, float]]:
    """`read_scores` for one training run: its logits on the test slides, thresholds as logits."""
    assert on.nuclei is not None
    z = rbt.untouched_logits(config, on.nuclei, run)
    return read_scores(config, on.nuclei, on.weights, regions, ranks, z, threshold)


def trend_table(config: DictConfig, of_model: dict[str, rbt.Readings]) -> pd.DataFrame:
    """Every reading's slope over the models of a stated trend, as the rows of a pair.

    The slope of least squares is a sum of the models' readings with fixed weights, so it is
    taken on the value and on every resample of slides alike.
    """
    level, rows = float(config.rf.ci_level), []
    for trend in config.regions.get("trends") or []:
        x = np.log2([float(position) for position in trend.along.values()])
        weights = (x - x.mean()) / ((x - x.mean()) ** 2).sum()
        for quantity, replaced in next(iter(of_model.values())):
            along = zip(weights, trend.along, strict=True)
            v = sum(w * of_model[str(m)][quantity, replaced] for w, m in along)
            row = {"quantity": quantity, "replaced": replaced, "contrast": TREND}
            row |= {"of": str(trend.label), "scale": DOUBLING}
            rows.append(row | rbt.interval_row(np.asarray(v), level) | {"bound": ""})
    return pd.DataFrame(rows)


def pairs_and_trends(
    config: DictConfig,
    of_model: dict[str, dict[str, rbt.Readings]],
    pairs: list[tuple[str, str]] | None = None,
) -> pd.DataFrame:
    """`model_pairs.pairs_of`, and at every threshold the stated trends."""
    tables = [mp.pairs_of(config, of_model, pairs)]
    for where, read in of_model.items():
        trends = trend_table(config, read)
        if len(trends):
            tables.append(trends.assign(same_rate_on=where))
    return pd.concat(tables, ignore_index=True)


def kinds_of(config: DictConfig) -> dict[str, str | None]:
    """The kind that the config gives a model or a pair, by the name of its rows."""
    cfg = config.model_pairs
    kinds = {str(m.label): m.get("kind") for m in cfg.models}
    kinds |= {str(t.label): t.get("kind") for t in config.regions.get("trends") or []}
    return kinds | {
        mp.pair_name(str(p.model), str(p.reference)): p.get("kind") for p in cfg.pairs
    }


def rules_of(config: DictConfig) -> list[DictConfig]:
    """The rules of the config, and those that a config adds to the rules of its parent."""
    return [*config.regions.rules, *(config.regions.get("added_rules") or [])]


def rules_read(
    config: DictConfig, pairs: pd.DataFrame, by_seed: pd.DataFrame | None = None
) -> pd.DataFrame:
    """The stated expectations with what was read, as `reach_by_token.rule_table` reads them.

    A rule names its ring or group (`regions`). It is read on every model, pair or trend of its
    contrast, on those of one kind (`among`) or on one (`of`), and at every threshold unless it
    names some (`at`). A rule of a model or pair that is not read here is left out.
    """
    kinds, tables = kinds_of(config), []
    for rule in rules_of(config):
        named = OmegaConf.to_container(rule, resolve=True)
        assert isinstance(named, dict)
        at = [str(a) for a in named.pop("at", [])]
        among = named.pop("among", None)
        named["replaced"] = named.pop("regions")
        if named.get("of") is not None and named["of"] not in kinds:
            continue
        read = []
        for table in (pairs, by_seed) if by_seed is not None else (pairs,):
            kept = table[table["same_rate_on"].isin(at)] if at else table
            if among is not None:
                assert among in kinds.values(), f"no model or pair of kind {among}"
                kept = kept[kept["of"].map(kinds) == among]
            read.append(kept)
        tables.append(rbt.rule_table(config, *read, rules=[OmegaConf.create(named)]))
    return pd.concat(tables, ignore_index=True)


def named_by_regions(table: pd.DataFrame) -> pd.DataFrame:
    """A table of `model_pairs` with the ring or group of regions under its own name."""
    return table.drop(columns="bound", errors="ignore").rename(
        columns={"replaced": "regions"}
    )


def analyze(config: DictConfig, models: mp.Models, out: Path) -> None:
    """Writes the tables of all models to `out`: models, regions, readings, control and rules."""
    seeds = mp.seeds_of(config, models)
    print(f"weights: {arms.weights_name(config)}; seeds: {seeds}", flush=True)
    on = rbt.inputs_of(config, [of[seed] for of in models.values() for seed in seeds])
    assert on.nuclei is not None, "the test slides are not read (kinds)"
    regions = regions_of(config, on.nuclei, classes_of(config, on.nuclei))
    ranks = random_ranks(regions, int(config.regions.control_seed))
    groups = group_table(config, regions)
    print(f"regions: {len(regions.slide)}, read: {int(regions.read.sum())}", flush=True)
    tables = []
    wheres = [rbt.STATED, rbt.NEGATIVE]
    of_seed: dict[int, dict[str, dict[str, rbt.Readings]]] = {s: {} for s in seeds}
    at_random: dict[int, dict[str, dict[str, rbt.Readings]]] = {s: {} for s in seeds}
    for label, runs in models.items():
        model = rbt.models_of_cell(config, on, [runs[seed] for seed in seeds])
        at_rate = []
        for seed, threshold in zip(
            seeds, model[wheres].to_dict("records"), strict=True
        ):
            at = threshold | {HALF: 0.0}
            *read, used = read_model(config, on, regions, ranks, runs[seed], at)
            at_rate.append(used.get(TABLE, np.nan))
            for into, readings in zip((of_seed, at_random), read, strict=True):
                for where, values in readings.items():
                    into[seed].setdefault(where, {})[label] = values
        if config.regions.get("table_rate") is not None:
            model = model.assign(**{TABLE: at_rate})
        tables.append(model.assign(model=label))
        print(f"{label}: read", flush=True)

    pairs = pairs_and_trends(config, rbt.mean_of_seeds(of_seed))  # type: ignore[arg-type]
    by_seed = pd.concat(
        [
            pairs_and_trends(config, read).assign(seed=seed)
            for seed, read in of_seed.items()
        ],
        ignore_index=True,
    )
    control = mp.pairs_of(config, rbt.mean_of_seeds(at_random), pairs=[])  # type: ignore[arg-type]
    rules = rules_read(config, pairs, by_seed)
    named_thresholds = {where: f"threshold, {where}" for where in (*wheres, TABLE)}
    table = pd.concat(tables).rename(columns=named_thresholds)
    table.to_csv(out / "models.csv", index=False)
    groups.to_csv(out / "regions.csv", index=False)
    named_by_regions(pairs).to_csv(out / "regions_by_reach.csv", index=False)
    named_by_regions(by_seed).to_csv(out / "regions_by_reach_by_seed.csv", index=False)
    named_by_regions(control).to_csv(out / "control.csv", index=False)
    named_by_regions(rules).to_csv(out / "rules.csv", index=False)
    read = mp.predictions_read(config, models, seeds)
    read.to_csv(out / "predictions_read.csv", index=False)
    checks = {
        "weights": arms.weights_name(config),
        "seeds": seeds,
        "rate_on_benign_epithelium": on.rate,
        "test_slides": len(on.nuclei.slide_ids),
        "test_nuclei": len(on.nuclei.y),
        "regions": len(regions.slide),
        "regions_read": int(regions.read.sum()),
        "nuclei_of_regions_read": int(regions.nuclei[regions.read].sum()),
        "classes": str(config.regions.get("classes", ANNOTATION)),
        "classes_of_the_placement": len(regions.carcinoma),
        "table_rate": config.regions.get("table_rate"),
    }
    (out / "checks.json").write_text(json.dumps(checks, indent=1))
    print(f"{len(rules)} readings of {len(rules_of(config))} rules written")


@with_cli_args(["+postprocessing=context_paper/regions_by_reach"])
@hydra.main(
    config_path="../../configs", config_name="postprocessing", version_base=None
)
@autolog
def main(config: DictConfig, logger: MLFlowLogger) -> None:
    with results_folder(logger) as out:
        client = MlflowClient()
        listed = dict.fromkeys(arm for arm, _ in mp.models_named(config).values())
        mp.pairs_named(config)  # stops here if a pair names a model that is not read
        with TemporaryDirectory() as tmp:
            runs = [
                arms.read_run(client, config, str(arm), str(run), Path(tmp))
                for arm in listed
                for run in config.arms[arm].runs
            ]
        print(arms.table(runs), flush=True)
        analyze(config, mp.models_of(config, runs), out)
        known = {r.run_id for r in runs} | ps.comparison_run_ids(config)
        known |= {i for r in runs for made in r.predictions.values() for i in made}
        check_private(out, run_ids=known | ct_mod.run_ids(config))


if __name__ == "__main__":
    main()
