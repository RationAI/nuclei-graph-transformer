r"""The surroundings added to a local model after it has judged every nucleus by itself.

A model with a long reach takes the tissue far from a nucleus in before it decides; it gains
on slides without carcinoma and loses inside a slide and on small carcinoma
(`reach_by_token`). Here the same tissue is used afterwards: the model with the short reach
calls every nucleus, and the score of a nucleus is

    its own logit + strength x log odds of the mean called probability around it

with the mean over the OTHER nuclei of the slide within a radius (`surroundings_term`). One
trained model, no training, two numbers, both chosen on the validation slides. This is one
step of auto-context (Tu, CVPR 2008) with a fixed form and no new kind of method; what is read
is whether the cost of the long reach comes from the far tissue or from where it enters.

Read beside the two reaches and the means of their logits (`reach_combination`), on the
untouched slides of either split: the separation without a threshold, the small carcinoma and
the rates at the stated threshold, and two groups of nuclei whose surroundings speak against
their label (`against_their_surroundings`), where such a term can only do harm.

    python -m postprocessing.context_paper.explicit_surroundings
"""

import json
import multiprocessing as mp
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

import postprocessing.context_paper.arm_predictions as arms
import postprocessing.context_paper.coupling_table as ctab
import postprocessing.context_paper.model_pairs as pairs_mod
import postprocessing.context_paper.natural_foci as nf
import postprocessing.context_paper.piece_size_sweep as ps
import postprocessing.context_paper.reach_by_token as rbt
import postprocessing.context_paper.separation_by_distance as sbd
import postprocessing.foci.receptive_field_radboud as rf
import postprocessing.transplants.context_transplant as ct_mod
from postprocessing.common import results_folder
from postprocessing.context_paper.stored_scores import Scores, calibrated
from postprocessing.privacy import check_private


SHORT, LONG = "short reach", "long reach"
SURROUNDED = "rate on benign epithelium surrounded by carcinoma"
ALONE = "recall, carcinoma surrounded by benign tissue"
NO_PIECES = np.empty(0)
_G: dict = {}


class Split(NamedTuple):
    """The slides that are read: nuclei, small carcinoma, sides of the separation, resamples.

    `share`: the carcinoma share (labels) among the other nuclei within the stated radius.
    """

    nuclei: sbd.Nuclei
    groups: dict[str, nf.Groups]
    sides: nf.Sides
    weights: NDArray[np.float64]
    share: NDArray[np.float64]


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


def carcinoma_share(config: DictConfig, n: sbd.Nuclei) -> NDArray[np.float64]:
    """The share of carcinoma by the labels; NaN without another nucleus in the radius."""
    cfg = config.explicit_surroundings.groups
    cell = float(config.explicit_surroundings.cell_um)
    total, count = per_slide(n.slide, n.xy, n.y == 1, float(cfg.radius_um), cell)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(count > 0, total / count, np.nan)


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


def scores_of(
    config: DictConfig,
    val: dict,
    val_slides: tuple[NDArray, NDArray],
    on: Split,
    short: Scores,
    long: Scores,
) -> dict[str, tuple[NDArray, NDArray]]:
    """Per label the logits on the validation slides and on the slides that are read."""
    cfg = config.explicit_surroundings
    test = cfg.split == "test"
    near, far = (calibrated(val, s)[0] for s in (short, long))
    out = {
        SHORT: (short.validation, short.untouched),
        LONG: (long.validation, long.untouched),
    }
    for m in cfg.means:
        w = float(m.short)
        out[str(m.label)] = tuple(
            w * a + (1 - w) * b
            for a, b in zip(near[::2], far[::2], strict=True)  # without the pieces
        )
    terms: dict[float, tuple[NDArray, NDArray]] = {}
    for a in cfg.added:
        radius, strength = float(a.radius_um), float(a.strength)
        if radius not in terms:
            first = surroundings_term(config, *val_slides, short.validation, radius)
            n = on.nuclei
            second = (
                surroundings_term(config, n.slide, n.xy, short.untouched, radius)
                if test
                else first
            )
            terms[radius] = first, second
        out[str(a.label)] = (
            short.validation + strength * terms[radius][0],
            short.untouched + strength * terms[radius][1],
        )
    return out


def read_pair(job: tuple[str, int]) -> tuple[str, int, list[dict], dict]:
    """Every model of one token and seed: thresholds and readings."""
    config, val, on = _G["config"], _G["val"], _G["on"]
    token, seed = job
    listed = scores_of(config, val, _G["val_slides"], on, *_G["scores"][job])
    rows, read = [], {}
    for label, (z_val, z) in listed.items():
        name = model_name(token, label)
        t = rbt.thresholds(config, z_val, val, _G["rate"])[rbt.STATED]
        rows.append({"model": name, "seed": seed, "threshold": t})
        read[name] = readings(config, on, z, t)
    return token, seed, rows, read


def analyze(
    config: DictConfig, cells: dict[rbt.Cell, dict[int, arms.TrainingRun]], out: Path
) -> None:
    """Writes models.csv, pairs.csv, pairs_by_seed.csv and rules.csv to `out`."""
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

    def stored(token: str, dilation: int, seed: int) -> Scores:
        run = cells[token, dilation][seed]
        z = rbt.validation_logits(config, data, run).astype(np.float64)
        if cfg.split != "test":
            return Scores(z, NO_PIECES, z)
        return Scores(z, NO_PIECES, rbt.untouched_logits(config, on.nuclei, run))

    jobs = [(token, seed) for token in rbt.tokens_of(config) for seed in seeds]
    # one after another: a run may have to be fetched from the tracking server
    scores = {j: (stored(j[0], short, j[1]), stored(j[0], long, j[1])) for j in jobs}
    print("all predictions read", flush=True)
    _G.update(config=config, val=val, on=on, val_slides=(slide, xy), scores=scores)
    _G["rate"] = ctab.baseline_fpr(config, val)[0]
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
        client, listed = MlflowClient(), list(rbt.tokens_of(config).values())
        with TemporaryDirectory() as tmp:
            runs = [
                arms.read_run(client, config, str(arm), str(run), Path(tmp))
                for arm in listed
                for run in config.arms[arm].runs
            ]
        print(arms.table(runs), flush=True)
        analyze(config, rbt.cells_of(config, runs), out)
        known = {r.run_id for r in runs} | ps.comparison_run_ids(config)
        known |= {i for r in runs for made in r.predictions.values() for i in made}
        check_private(out, run_ids=known | ct_mod.run_ids(config))


if __name__ == "__main__":
    main()
