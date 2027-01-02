"""Known remedies that let a second view in by rule: two stored models joined per nucleus.

Every function joins the logits of the short reach (`near`) and of the long reach (`far`), both
fitted to the labels of the validation nuclei (`stored_scores.calibrated`), and returns logits.
The rules are those of the literature, put on two stored models; the networks they come from
are not rebuilt. The first three are simple late fusions that Kim et al. compare in Table S5 of
their supplement. They are not the method of that paper, PathBox, which scores boxes.

    hard gate        near + a max(far, 0) where near > t            Kim et al., arXiv 2612.45223
    soft gate        near + a sigmoid(4 (near - t)) far             the same
    smooth bound     p + tanh(a far) p (1 - p), p of near           the same
    confidence gate  c p + (1 - c) q, c = 1 - entropy(p) / log 2    Zeng et al., arXiv 2311.05185
    learned gate     (1 - g) p + g q, g a small network             Xu et al., arXiv 2511.13586

with p and q the called probabilities of the short and of the long reach. `a` and `t` are the
members of the stated grids with the lowest loss on the validation nuclei. The learned gate
reads the statistics of both probabilities that its paper lists, and both logits in place of
the features of the two networks; it is trained on the validation nuclei with the loss of the
mixture, as is done on held-out nodes for graphs (arXiv 2409.06998).
"""

from collections.abc import Callable
from itertools import product

import numpy as np
import torch
from numpy.typing import NDArray
from omegaconf import DictConfig
from scipy.special import expit, logit


Rule = Callable[[NDArray, NDArray], NDArray[np.float64]]
EPS = 1e-9


def entropy(p: NDArray) -> NDArray[np.float64]:
    """Of a call with two outcomes, between 0 (certain) and 1 (even)."""
    p = np.clip(p, EPS, 1 - EPS)
    return -(p * np.log(p) + (1 - p) * np.log(1 - p)) / np.log(2)


def to_logit(p: NDArray) -> NDArray[np.float64]:
    return logit(np.clip(p, EPS, 1 - EPS))


def hard_gate(near: NDArray, far: NDArray, a: float, t: float) -> NDArray:
    return near + a * np.maximum(far, 0) * (near > t)


def soft_gate(near: NDArray, far: NDArray, a: float, t: float) -> NDArray:
    return near + a * expit(4 * (near - t)) * far


def smooth_bound(near: NDArray, far: NDArray, a: float) -> NDArray:
    p = expit(near)
    return to_logit(p + np.tanh(a * far) * p * (1 - p))


def confidence_gate(near: NDArray, far: NDArray) -> NDArray:
    p = expit(near)
    c = 1 - entropy(p)
    return to_logit(c * p + (1 - c) * expit(far))


def balanced_loss(z: NDArray, y: NDArray) -> float:
    """Mean loss of the logits `z`, carcinoma and benign epithelium weighing alike."""
    loss = np.logaddexp(0, z) - y * z
    return float(0.5 * loss[y == 1].mean() + 0.5 * loss[y == 0].mean())


def chosen(
    rule: Callable[..., NDArray],
    grid: DictConfig,
    near: NDArray,
    far: NDArray,
    y: NDArray,
) -> dict[str, float]:
    """The member of the grid with the lowest loss."""
    members = [
        dict(zip(grid, map(float, values), strict=True))
        for values in product(*grid.values())
    ]
    return min(members, key=lambda m: balanced_loss(rule(near, far, **m), y))


# --------------------------------------------------------------------------
# The learned gate
# --------------------------------------------------------------------------


def statistics(near: NDArray, far: NDArray) -> NDArray[np.float64]:
    """What the gate reads of every nucleus."""
    p, q = expit(near), expit(far)
    top = [np.maximum(x, 1 - x) for x in (p, q)]
    more = top[1] - top[0]
    columns = [*top, entropy(p), entropy(q), *(2 * x - 1 for x in top)]
    return np.column_stack([*columns, more, np.abs(more), near, far])


def learned_gate(
    near: NDArray, far: NDArray, y: NDArray, config: DictConfig
) -> tuple[Rule, dict[str, float]]:
    """The gate trained on these nuclei, `per_class` of each class at most; its mean share."""
    rng = np.random.default_rng(int(config.seed))
    use = np.concatenate(
        [
            rng.permutation(np.flatnonzero(y == c))[: int(config.per_class)]
            for c in (0, 1)
        ]
    )
    x = statistics(near[use], far[use])
    mu, sd = x.mean(0), x.std(0) + EPS
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    generator = torch.Generator().manual_seed(int(config.seed))
    width, hidden = x.shape[1], int(config.hidden)
    first = torch.randn(width, hidden, dtype=torch.float64, generator=generator)
    weights = [
        first / width**0.5,
        torch.zeros(hidden, dtype=torch.float64),
        torch.zeros(hidden, dtype=torch.float64),  # starts as the even mixture
        torch.zeros(1, dtype=torch.float64),
    ]
    for w in weights:
        w.requires_grad_()

    def share(features: torch.Tensor) -> torch.Tensor:
        a, b, c, d = weights
        return torch.sigmoid(torch.tanh(features @ a + b) @ c + d)

    features = torch.from_numpy((x - mu) / sd)
    p, q = (torch.from_numpy(expit(z[use])) for z in (near, far))
    target = torch.from_numpy(y[use].astype(np.float64))
    of_class = torch.where(target == 1, 0.5 / target.sum(), 0.5 / (1 - target).sum())
    optimizer = torch.optim.LBFGS(
        weights, max_iter=int(config.steps), line_search_fn="strong_wolfe"
    )

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        g = share(features)
        called = ((1 - g) * p + g * q).clamp(EPS, 1 - EPS)
        loss = torch.nn.functional.binary_cross_entropy(
            called, target, weight=of_class, reduction="sum"
        )
        loss.backward()
        return loss

    optimizer.step(closure)
    torch.set_num_threads(threads)

    def rule(near: NDArray, far: NDArray) -> NDArray[np.float64]:
        if not len(near):
            return np.empty(0)
        with torch.no_grad():
            z = torch.from_numpy((statistics(near, far) - mu) / sd)
            g = share(z).numpy()
        return to_logit((1 - g) * expit(near) + g * expit(far))

    with torch.no_grad():
        return rule, {"mean_share_of_the_long_reach": float(share(features).mean())}


# --------------------------------------------------------------------------


def fitted_rule(
    config: DictConfig, near: NDArray, far: NDArray, y: NDArray
) -> tuple[Rule, dict[str, float]]:
    """The rule `config.rule` with what it takes from the validation nuclei (1 is carcinoma)."""
    kind = str(config.rule)
    if kind == "confidence gate":
        return confidence_gate, {}
    if kind == "learned gate":
        return learned_gate(near, far, y, config)
    rules = {
        "hard gate": hard_gate,
        "soft gate": soft_gate,
        "smooth bound": smooth_bound,
    }
    of, member = rules[kind], chosen(rules[kind], config.grid, near, far, y)
    return lambda a, b: of(a, b, **member), member
