r"""A gate that learns where the surroundings help: two stored models joined per nucleus.

    near + g (far - near)

with the logits of the short reach (`near`) and of the long reach (`far`), both fitted to the
labels of the validation nuclei (`stored_scores.calibrated`), and g in [0, 1]. A gate that is
trained on the loss of the mixture (`gated_reaches`) follows the surroundings wherever that
helps on average. This one is trained on the question itself: does the change from `near` to
`far` lower the loss of this nucleus? Every nucleus weighs by how much the change would help or
harm it, so an undecided gate costs little where little is at stake.

Most nuclei lie among their own kind, where the surroundings help. So both classes weigh alike,
and within a class the nuclei weigh alike in every `situation`: how much of the tissue around
them is carcinoma, by the labels. Only the weights of the training use these labels.

The gate reads both logits and, if listed, the calls of the short reach around the nucleus: of
its immediate group, of rings that do not overlap, and how dense the nuclei lie. It is a set of
boosted trees, fitted on each half of the validation slides. The nuclei of a half are joined by
the gate of the other half, those of the test slides by the mean of both gates.

The parts are known: a cost that depends on the single case (Elkan, IJCAI 2001), models trained
not to break what was right (Yan et al., CVPR 2021, arXiv:2011.09161), and stacking on
held-out scores.
"""

from collections.abc import Callable
from itertools import pairwise
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray
from omegaconf import DictConfig
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from postprocessing.context_paper.alike_surroundings import Sums, log_odds


class Labeled(NamedTuple):
    """The validation nuclei a gate is fitted on.

    `y`: 1 carcinoma, 0 benign epithelium, -1 any other, which is joined and not fitted on;
    `share`: of carcinoma among the nuclei around, by the labels, NaN without any.
    """

    slide: NDArray
    y: NDArray
    share: NDArray


def calls_around(
    config: DictConfig, rule: DictConfig, slide: NDArray, xy: NDArray, z: NDArray
) -> NDArray[np.float64]:
    """(nuclei, features): what the gate reads around each nucleus; sorted by slide.

    The log odds of the mean call of the group (the nucleus included) and of each ring, and the
    number of other nuclei within each radius of `counts_um`.
    """
    assert (np.diff(slide) >= 0).all(), "nuclei sorted by slide"
    cfg = config.explicit_surroundings
    extra, prior = float(cfg.prior_nuclei), float(cfg.prior)
    groups, rings, counts = (
        [float(r) for r in rule[k]] for k in ("groups_um", "rings_um", "counts_um")
    )
    radii = sorted({*groups, *rings, *counts})
    called = 1 / (1 + np.exp(-z.astype(np.float64)))

    def mean_call(total: NDArray, n: NDArray) -> NDArray:
        mean = (total.clip(min=0) + extra * prior) / (n.clip(min=0) + extra)
        return log_odds(mean, float(cfg.clip))

    parts = []
    starts = np.r_[np.flatnonzero(np.r_[True, np.diff(slide) > 0]), len(slide)]
    for a, b in pairwise(starts):
        p = called[a:b]
        found = Sums(xy[a:b], radii, float(cfg.cell_um))(p, np.ones(b - a))
        found = {r: (total, np.round(n)) for r, (total, n) in found.items()}
        others = {r: (total - p, n - 1) for r, (total, n) in found.items()}
        inner = {0.0: (np.zeros(b - a), np.zeros(b - a))} | others
        columns = [mean_call(*found[r]) for r in groups]
        for r, s in pairwise([0.0, *rings]):
            columns.append(
                mean_call(*(x - y for x, y in zip(inner[s], inner[r], strict=True)))
            )
        columns += [mean_call(*others[rings[-1]]), *(others[r][1] for r in counts)]
        parts.append(np.column_stack(columns))
    return np.concatenate(parts)


def features(
    near: NDArray, far: NDArray, around: NDArray | None
) -> NDArray[np.float32]:
    own = np.column_stack([near, np.abs(near), far - near])
    return np.hstack([own] if around is None else [own, around]).astype(np.float32)


def benefit(near: NDArray, far: NDArray, y: NDArray) -> NDArray[np.float64]:
    """How much the loss of each nucleus falls from `near` to `far`."""
    return np.logaddexp(0, near) - np.logaddexp(0, far) + y * (far - near)


def situation_weights(
    rule: DictConfig, y: NDArray, share: NDArray
) -> NDArray[np.float64]:
    """Both classes alike, and within a class every situation alike; `y` is 0 or 1."""
    around = np.digitize(np.nan_to_num(share, nan=0.0), list(rule.situations))
    w = np.zeros(len(y))
    for label in (0, 1):
        for k in np.unique(around):
            of = (y == label) & (around == k)
            if of.any():
                w[of] = 1 / of.sum()
    return w


Gate = Callable[[NDArray, NDArray, NDArray | None], NDArray[np.float64]]


def fitted_gate(
    rule: DictConfig,
    near: NDArray,
    far: NDArray,
    around: NDArray | None,
    on: Labeled,
) -> tuple[NDArray[np.float64], Gate]:
    """The gate of every validation nucleus from the other half, and that of any nucleus."""
    rng = np.random.default_rng(int(rule.seed))
    half = (rng.permutation(int(on.slide.max()) + 1) % 2)[on.slide]
    gained = benefit(near, far, on.y)
    x, out, fitted = features(near, far, around), np.zeros(len(near)), []
    for h in (0, 1):
        use = np.flatnonzero((on.y >= 0) & (half == h))
        use = rng.permutation(use)[: int(rule.per_half)]
        weight = situation_weights(rule, on.y[use], on.share[use]) * np.abs(gained[use])
        trees = HistGradientBoostingClassifier(
            early_stopping=False, random_state=int(rule.seed), **rule.trees
        )
        with threadpool_limits(1):
            trees.fit(x[use], gained[use] > 0, weight / weight.mean())
            out[half != h] = trees.predict_proba(x[half != h])[:, 1]
        fitted.append(trees)

    def gate(near: NDArray, far: NDArray, around: NDArray | None) -> NDArray:
        if not len(near):
            return np.empty(0)
        x = features(near, far, around)
        with threadpool_limits(1):
            return np.mean([trees.predict_proba(x)[:, 1] for trees in fitted], axis=0)

    return out, gate
