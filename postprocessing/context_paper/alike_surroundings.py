r"""The surroundings of a nucleus, read from the nuclei whose group is called like its own.

`explicit_surroundings` adds the mean call around a nucleus to its own score. A benign gland
inside carcinoma is then pulled by the carcinoma, and a small focus by the benign tissue. Here
another nucleus counts by how alike the immediate groups of the two are called:

    weight = exp(-(g_i - g_j)^2 / (2 width^2))

with g the log odds of the mean called probability within `group_um`, the nucleus included.
The term is the log odds of the weighted mean called probability within a radius, and `nuclei`
nuclei of the probability `prior` are added to that mean: few nuclei that are called alike do
not raise a score, a large group does.

A known idea from elsewhere, adapted to calls of nuclei: smoothing that spreads over what looks
alike and stops at a border (Polzehl and Spokoiny, Probab. Theory Relat. Fields 2006), and a
random field over patches whose links depend on their likeness (Li and Ping, arXiv:1806.07064).
"""

from itertools import pairwise

import numpy as np
from numpy.typing import NDArray
from omegaconf import DictConfig
from scipy import fft


REACH = 6.0  # the log odds of a group are cut here; beyond it all groups are alike


def log_odds(mean: NDArray, clip: float) -> NDArray[np.float64]:
    mean = mean.clip(clip, 1 - clip)
    return np.log(mean / (1 - mean))


def disk(radius_um: float, cell_um: float) -> NDArray[np.float64]:
    m = int(radius_um // cell_um)
    steps = np.arange(-m, m + 1) * cell_um
    return (np.hypot(*np.meshgrid(steps, steps)) <= radius_um).astype(np.float64)


class Sums:
    """Sums over the nuclei of one slide within radii of each, on a grid of cells."""

    def __init__(self, xy: NDArray, radii_um: list[float], cell_um: float) -> None:
        at = np.floor((xy - xy.min(0)) / cell_um).astype(np.int64)
        self.shape = tuple(at.max(0) + 1)
        self.cell = np.ravel_multi_index(tuple(at.T), self.shape)
        disks = {r: disk(r, cell_um) for r in radii_um}
        half = max(len(d) for d in disks.values()) // 2
        self.padded = [fft.next_fast_len(s + 2 * half) for s in self.shape]
        self.disks = {r: self._disk(d) for r, d in disks.items()}

    def _disk(self, d: NDArray) -> NDArray[np.complex128]:
        """The transform of a disk around the first cell of the padded grid."""
        full, m = np.zeros(self.padded), len(d) // 2
        full[: len(d), : len(d)] = d
        return fft.fft2(np.roll(full, (-m, -m), (0, 1)))

    def __call__(
        self, a: NDArray, b: NDArray
    ) -> dict[float, tuple[NDArray[np.float64], NDArray[np.float64]]]:
        """Per radius the sums of `a` and of `b`, the nucleus itself included."""
        size = int(np.prod(self.shape))
        grid = np.bincount(self.cell, a, size) + 1j * np.bincount(self.cell, b, size)
        spread = fft.fft2(grid.reshape(self.shape), self.padded)
        rows, columns = np.unravel_index(self.cell, self.shape)
        out = {}
        for r, d in self.disks.items():
            summed = fft.ifft2(spread * d)[rows, columns]
            out[r] = summed.real, summed.imag
        return out


def alike_on_slide(
    config: DictConfig, rule: DictConfig, xy: NDArray, called: NDArray
) -> NDArray[np.float64]:
    """The term of one slide, the mean over the radii of `rule`."""
    cfg, alike = config.explicit_surroundings, rule.alike
    cell_um, clip = float(cfg.cell_um), float(cfg.clip)
    radii, group_um = [float(r) for r in rule.radii_um], float(alike.group_um)
    sums = Sums(xy, [group_um, *radii], cell_um)

    total, n = sums(called, np.ones(len(xy)))[group_um]
    extra = float(cfg.prior_nuclei)
    group = log_odds((total + extra * float(cfg.prior)) / (n + extra), clip)

    # the weights for a group of any log odds lie between those for two of these
    of = np.arange(-REACH, REACH + 1e-9, float(alike.step))
    place = (group.clip(-REACH, REACH) + REACH) / float(alike.step)
    low = np.minimum(place.astype(np.int64), len(of) - 2)
    up = place - low
    hits = {r: np.zeros(len(xy)) for r in radii}
    weight = {r: np.zeros(len(xy)) for r in radii}
    for k, g in enumerate(of):
        share = np.where(low == k, 1 - up, 0.0) + np.where(low + 1 == k, up, 0.0)
        if not share.any():
            continue
        w = np.exp(-((group - g) ** 2) / (2 * float(alike.width) ** 2))
        for r, (a, b) in sums(w * called, w).items():
            if r in hits:
                hits[r] += share * (a - w * called)
                weight[r] += share * (b - w)
    extra, prior = float(alike.nuclei), float(alike.prior)
    terms = [
        log_odds(
            (hits[r].clip(min=0) + extra * prior) / (weight[r].clip(min=0) + extra),
            clip,
        )
        for r in radii
    ]
    return np.mean(terms, axis=0)


def alike_term(
    config: DictConfig, rule: DictConfig, slide: NDArray, xy: NDArray, z: NDArray
) -> NDArray[np.float64]:
    """`alike_on_slide` on every slide; the nuclei are sorted by slide."""
    assert (np.diff(slide) >= 0).all(), "nuclei sorted by slide"
    starts = np.r_[np.flatnonzero(np.r_[True, np.diff(slide) > 0]), len(slide)]
    called = 1 / (1 + np.exp(-z))
    return np.concatenate(
        [
            alike_on_slide(config, rule, xy[a:b], called[a:b])
            for a, b in pairwise(starts)
        ]
    )
