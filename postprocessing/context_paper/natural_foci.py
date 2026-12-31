# ruff: noqa: N803  (W: resamples x slides, as in the other analyses)
r"""The readings of the exchange test held against untouched slides (context paper).

The exchange test (`piece_size_sweep`) takes a piece of a tumour, replaces the tissue around it by
benign tissue and asks how many nuclei the piece needs before a model finds them. Here nothing is
moved. Two kinds of natural carcinoma resemble its pieces:

    little carcinoma   slides whose whole carcinoma is as small as the pieces: the counterpart of
                       a piece with everything else replaced
    isolated foci      foci as small as the pieces, without other carcinoma within 450 um but
                       nearly all on slides with carcinoma elsewhere: the counterpart of a piece
                       with the tissue within 450 um replaced

The recall there (stored test predictions at the thresholds of the exchange test) stands beside
what the model's curves of the exchange test give for the same numbers of nuclei. Foci of these
sizes are also read by the share of carcinoma around them. The models are those of the config: a
new training is added there once the exchange test has read it.

Added after the first reading: the recall when all models call the same share of benign epithelium
on the same slides (`same_rate_table`), the recovery sizes of the exchange test at such thresholds
(`recovery_table`), the isolated foci by the carcinoma elsewhere on the slide (`elsewhere_table`),
and the agreement among the models that differ in reach or token only. Without a threshold: how
well carcinoma is told from benign epithelium inside a slide and between slides
(`separation_table`), how that changes with the share of the benign side that lies on slides
without carcinoma (`share_table`, `crossing_table`), and the pooled score over nuclei by the slide
of the benign nucleus (`pooled_table`).

    python -m postprocessing.context_paper.natural_foci
"""

import json
from itertools import pairwise, product
from typing import NamedTuple

import hydra
import numpy as np
import pandas as pd
from mlflow.artifacts import download_artifacts
from numpy.typing import NDArray
from omegaconf import DictConfig
from rationai.mlkit import autolog, with_cli_args
from rationai.mlkit.lightning.loggers import MLFlowLogger
from scipy.spatial import cKDTree
from scipy.stats import rankdata

import postprocessing.context_paper.piece_size_sweep as ps
import postprocessing.context_paper.separation_by_distance as sbd
import postprocessing.foci.foci_radboud as fr
import postprocessing.foci.receptive_field_radboud as rf
from postprocessing.common import results_folder
from postprocessing.privacy import check_private
from postprocessing.stats import percentile_interval


LITTLE, ISOLATED = "little carcinoma", "isolated foci"
MORE, NONE = "more carcinoma", "no carcinoma"  # the other slides
EPITHELIUM = "benign epithelium"
EVERYTHING, NEARBY = "all", "450 um"  # tissue replaced in the exchange test
STATED = "stated thresholds"
PROPOSED = "proposed"
RANGE = ("exchange_from", "exchange_to")
SAME_SLIDE = "the same slide"
RECALL_BY_SIZE = "recall_by_size_at_same_rate"  # tables of the exchange test
RECOVERY_SIZE = "recovery_size_at_same_rate"
OTHER_MORE = "other slides with more carcinoma"  # these slides, each against the others
# carcinoma of the slides with ..., against the benign epithelium of ...
SEPARATIONS = (
    (MORE, SAME_SLIDE),
    (MORE, OTHER_MORE),
    (MORE, NONE),
    (LITTLE, SAME_SLIDE),
    (LITTLE, NONE),
    (LITTLE, MORE),
)
# what the benign epithelium of the first adds to that of the second, for the same carcinoma:
# from one pairing of the same slides to the other, and to the slides without carcinoma
BETWEEN_POPULATIONS = (
    (MORE, NONE, SAME_SLIDE),
    (MORE, OTHER_MORE, SAME_SLIDE),
    (MORE, NONE, OTHER_MORE),
)
# the benign epithelium of the pooled score, by the slide that the nucleus lies on
POOLED_ALL, POOLED_OTHER = "all slides", "other slides with carcinoma"
POOLED_WITH, POOLED_WITHOUT = "slides with carcinoma", f"slides with {NONE}"
ONCE, POOLED = "every slide once", "nuclei pooled"  # how the pairs are weighted


class Groups(NamedTuple):
    """Carcinoma nuclei that count once together, as a piece of the exchange test does.

    `member` holds the group of every carcinoma nucleus (-1: none). `sizes` holds, for the two
    ends of the exchange test's range, the tissue replaced and the number of nuclei at which its
    curve is read for every carcinoma nucleus.
    """

    slide: NDArray[np.int64]
    nuclei: NDArray[np.int64]
    member: NDArray[np.int64]
    sizes: tuple[tuple[str, NDArray[np.int64]], tuple[str, NDArray[np.int64]]]


class Reading(NamedTuple):
    """A model's scores of the carcinoma and the benign epithelial nuclei, its threshold and AUROC."""

    carcinoma: NDArray[np.float64]
    benign: NDArray[np.float64]
    threshold: float
    auroc: float

    def found(self) -> NDArray[np.float64]:
        return (self.carcinoma >= self.threshold).astype(np.float64)

    def called(self) -> NDArray[np.float64]:
        return (self.benign >= self.threshold).astype(np.float64)


# --------------------------------------------------------------------------
# Natural carcinoma
# --------------------------------------------------------------------------


def foci_of(
    n: sbd.Nuclei, focus: NDArray, radius_um: float
) -> tuple[pd.DataFrame, NDArray[np.int64]]:
    """The carcinoma foci and the row of every carcinoma nucleus in their table.

    `others`: the other nuclei within the radius of a nucleus of the focus; `carcinoma`: those of
    them that are carcinoma.
    """
    rows, row_of = [], np.full(len(n.y), -1, np.int64)
    ends = np.searchsorted(n.slide, np.arange(int(n.slide.max()) + 2))
    for s, (lo, hi) in enumerate(pairwise(ends)):
        xy, carcinoma, f = n.xy[lo:hi], n.y[lo:hi] == 1, focus[lo:hi]
        for i in np.unique(f[carcinoma]):
            own = carcinoma & (f == i)
            p = xy[own]
            box = (xy >= p.min(0) - radius_um) & (xy <= p.max(0) + radius_um)
            near = np.flatnonzero(box.all(1) & ~own)
            near = near[cKDTree(p).query(xy[near])[0] <= radius_um]
            row_of[lo:hi][own] = len(rows)
            rows.append((s, len(p), len(near), int(carcinoma[near].sum())))
    table = pd.DataFrame(rows, columns=["slide", "nuclei", "others", "carcinoma"])
    return table, row_of[n.y == 1]


def natural_groups(
    foci: pd.DataFrame, focus_of: NDArray, slide: NDArray, n_slides: int
) -> dict[str, Groups]:
    """The slides with carcinoma and the foci without other carcinoma near them, of any size.

    A slide is read between two pieces of the exchange test: each focus alone and all of its
    carcinoma in one piece. An isolated focus is read between everything else replaced and the
    tissue within 450 um replaced. `slide`: the slide of every carcinoma nucleus.
    """
    total = np.bincount(slide, minlength=n_slides)
    slides = np.flatnonzero(total)
    own = foci["nuclei"].to_numpy()[focus_of]
    alone = np.flatnonzero(foci["carcinoma"] == 0)
    row = np.full(len(foci), -1)
    row[alone] = np.arange(len(alone))
    return {
        LITTLE: Groups(
            slides,
            total[slides],
            np.searchsorted(slides, slide),
            ((EVERYTHING, own), (EVERYTHING, total[slide])),
        ),
        ISOLATED: Groups(
            foci["slide"].to_numpy()[alone],
            foci["nuclei"].to_numpy()[alone],
            row[focus_of],
            ((EVERYTHING, own), (NEARBY, own)),
        ),
    }


# --------------------------------------------------------------------------
# The exchange test
# --------------------------------------------------------------------------


def exchange_curves(uri: str) -> pd.DataFrame:
    """Recall by piece size of every model of the exchange test, tumour pieces in benign tissue.

    A model without context finds the same nuclei in any surroundings.
    """

    def read(name: str) -> pd.DataFrame:
        return pd.read_csv(download_artifacts(f"{uri}/{name}.csv"))

    main = read("recall_by_size")
    main = main[main["head"] == "model"].assign(curve=PROPOSED)
    others = read("comparison_recall_by_size").rename(columns={"model": "curve"})
    pieces = pd.concat([main, others], ignore_index=True)
    pieces = pieces[(pieces["condition"] == "T2") & (pieces["nuclei_set"] == "piece")]
    alone = pd.concat(
        [read("reference_by_size"), read("comparison_reference_by_size")],
        ignore_index=True,
    )
    alone = alone.assign(curve=alone["reference"])
    parts = [
        pieces,
        *(alone.assign(surroundings_replaced=r) for r in (EVERYTHING, NEARBY)),
    ]
    columns = ["curve", "surroundings_replaced", "piece_nuclei", "recall", "threshold"]
    return pd.concat(parts, ignore_index=True)[columns]


def recall_of_pieces(
    curves: pd.DataFrame, curve: str, replaced: str, nuclei: NDArray
) -> NDArray[np.float64]:
    """The exchange test's recall for pieces of these numbers of nuclei (linear in the logarithm)."""
    c = curves[
        (curves["curve"] == curve) & (curves["surroundings_replaced"] == replaced)
    ]
    c = c.sort_values("piece_nuclei")
    assert len(c) and c["piece_nuclei"].is_unique, (curve, replaced)
    return np.interp(np.log2(nuclei), np.log2(c["piece_nuclei"]), c["recall"])


# --------------------------------------------------------------------------
# Means over groups, with slide resamples
# --------------------------------------------------------------------------


def per_group(values: NDArray, member: NDArray, n_groups: int) -> NDArray[np.float64]:
    """The mean of the values of each group's nuclei."""
    used = member >= 0
    count = np.bincount(member[used], minlength=n_groups)
    total = np.bincount(member[used], values[used], minlength=n_groups)
    return total / np.maximum(count, 1)


def over_slides(values: NDArray, slide: NDArray, W: NDArray) -> NDArray[np.float64]:
    """The mean over groups (each counts once), then the same mean in every resample of slides."""
    count = np.bincount(slide, minlength=W.shape[1]).astype(np.float64)
    total = np.bincount(slide, values, minlength=W.shape[1])
    with np.errstate(invalid="ignore"):
        return np.r_[total.sum() / count.sum(), (W @ total) / (W @ count)]


def summary(x: NDArray, level: float) -> dict[str, float]:
    lo, hi = percentile_interval(x[1:], level)
    return {"value": float(x[0]), "lo": lo, "hi": hi}


def size_label(lo: float, hi: float) -> str:
    return f"{lo:g} or more" if np.isinf(hi) else f"{lo:g} to {hi - 1:g}"


def rate_threshold(
    z: NDArray, slide: NDArray, chosen: NDArray[np.bool_], rate: float
) -> float:
    """The threshold at which this share of the nuclei is called, each chosen slide counting once."""
    count = np.bincount(slide, minlength=len(chosen))
    use = chosen[slide]
    order = np.argsort(-z[use])
    share = np.cumsum(1 / count[slide[use][order]]) / chosen.sum()
    return float(z[use][order[np.searchsorted(share, rate)]])


def with_differences(
    config: DictConfig, of_model: dict[str, NDArray]
) -> dict[tuple[str, str], NDArray]:
    """The vectors of the models, then of their comparisons: (model, reference subtracted)."""
    out = {(name, ""): x for name, x in of_model.items()}
    for c in config.natural.comparisons:
        if {c.model, c.reference} <= of_model.keys():
            out[c.model, c.reference] = of_model[c.model] - of_model[c.reference]
    return out


# --------------------------------------------------------------------------
# Tables
# --------------------------------------------------------------------------


def group_values(
    config: DictConfig,
    groups: dict[str, Groups],
    readings: dict[str, Reading],
    curves: pd.DataFrame,
) -> dict[tuple[str, str], dict[str, NDArray]]:
    """Per kind of groups and model: the recall of every group and the exchange test's range."""
    out = {}
    for kind, g in groups.items():
        for name, m in config.natural.models.items():
            values = {"recall": readings[name].found()}
            for end, (replaced, nuclei) in zip(RANGE, g.sizes, strict=True):
                values[end] = recall_of_pieces(curves, m.curve, replaced, nuclei)
            out[kind, name] = {
                k: per_group(v, g.member, len(g.slide)) for k, v in values.items()
            }
    return out


def recall_tables(
    config: DictConfig,
    groups: dict[str, Groups],
    values: dict[tuple[str, str], dict[str, NDArray]],
    W: NDArray,
) -> tuple[pd.DataFrame, dict[tuple[str, str], dict[str, NDArray]]]:
    """Recall by the size of the groups, and the vectors of the primary range of sizes."""
    nf, level = config.natural, float(config.rf.ci_level)
    primary = (float(nf.nuclei[0]), float(nf.nuclei[1]))
    bins = [primary, *pairwise(float(e) for e in nf.size_bins)]
    rows, vectors = [], {}
    for (kind, name), v in values.items():
        g = groups[kind]
        for lo, hi in bins:
            use = (g.nuclei >= lo) & (g.nuclei < hi)
            if use.sum() < int(nf.min_groups):
                continue
            x = {k: over_slides(a[use], g.slide[use], W) for k, a in v.items()}
            if (lo, hi) == primary:
                vectors[kind, name] = x
            row = {
                "carcinoma": kind,
                "primary": (lo, hi) == primary,
                "carcinoma_nuclei": size_label(lo, hi),
                "groups": int(use.sum()),
                "slides": len(np.unique(g.slide[use])),
                "nuclei": int(g.nuclei[use].sum()),
                "model": name,
                "label": str(nf.models[name].label),
                **summary(x["recall"], level),
            }
            # the pieces of the exchange test end below this size
            of_pieces = {
                k: float(x[k][0]) if hi <= primary[1] else np.nan for k in RANGE
            }
            rows.append({**row, **of_pieces})
    table = pd.DataFrame(rows).rename(columns={"value": "recall"})
    return table, vectors


def difference_table(
    config: DictConfig, vectors: dict[tuple[str, str], dict[str, NDArray]]
) -> pd.DataFrame:
    """Model minus reference in the primary range, with what the exchange test gives for it."""
    level, rows = float(config.rf.ci_level), []
    for kind in (LITTLE, ISOLATED):
        for c in config.natural.comparisons:
            a, b = vectors[kind, c.model], vectors[kind, c.reference]
            d = {k: a[k] - b[k] for k in a}
            row = {"carcinoma": kind, "kind": c.kind, "model": c.model}
            row |= {"reference": c.reference, **summary(d["recall"], level)}
            rows.append({**row, **{k: float(d[k][0]) for k in RANGE}})
    return pd.DataFrame(rows).rename(columns={"value": "difference"})


def rank_correlation(x: NDArray, y: NDArray) -> NDArray[np.float64]:
    """Spearman's rho between the models (rows) in every column."""
    a, b = (rankdata(v, axis=0) - (len(v) + 1) / 2 for v in (x, y))
    return (a * b).sum(0) / np.sqrt((a**2).sum(0) * (b**2).sum(0))


def agreement_table(
    config: DictConfig,
    vectors: dict[tuple[str, str], dict[str, NDArray]],
    predictors: dict[str, dict[str, NDArray]],
) -> pd.DataFrame:
    """How the recall of the models with context follows the exchange test and other measures.

    Spearman's rho between the models, and their mean distance from the exchange test's range
    (zero inside it); also among the models that differ in their reach or in their token only.
    `predictors`: further measures of the models, one vector each.
    """
    nf, level, rows = config.natural, float(config.rf.ci_level), []
    arms = {"all": [name for name, m in nf.models.items() if m.context], **nf.arms}
    for kind, (arm, models) in product((LITTLE, ISOLATED), arms.items()):
        x = {
            k: np.stack([vectors[kind, m][k] for m in models])
            for k in ("recall", *RANGE)
        }
        measures = {f"exchange test, {k}": x[k] for k in RANGE}
        for name, of_model in predictors.items():
            measures[name] = np.stack([of_model[m] for m in models])
        base = {"carcinoma": kind, "models_that_differ_in": arm, "models": len(models)}
        for name, y in measures.items():
            rho = summary(rank_correlation(x["recall"], y), level)
            rows.append({**base, "quantity": "spearman", "with": name, **rho})
        low, high = (x[k] for k in RANGE)
        outside = np.maximum(low - x["recall"], 0) + np.maximum(x["recall"] - high, 0)
        for name, d in (
            ("mean distance from the range", outside),
            ("mean recall minus the middle", x["recall"] - (low + high) / 2),
        ):
            rows.append({**base, "quantity": name, **summary(d.mean(0), level)})
    return pd.DataFrame(rows)


def surroundings_table(
    config: DictConfig,
    foci: pd.DataFrame,
    focus_of: NDArray,
    readings: dict[str, Reading],
    W: NDArray,
) -> pd.DataFrame:
    """Recall of the foci by the share of carcinoma among the other nuclei within 450 um.

    Every group of foci is weighted to the sizes of the isolated foci. The effect of the
    surroundings is the last group minus the first, also after subtracting the effect in the
    model without context that reads the same tokens.
    """
    nf, level = config.natural, float(config.rf.ci_level)
    n, slide = foci["nuclei"].to_numpy(), foci["slide"].to_numpy()
    share = foci["carcinoma"].to_numpy() / np.maximum(foci["others"].to_numpy(), 1)
    edges = [float(e) for e in nf.share_edges]
    group = np.searchsorted(
        edges, share, side="left"
    )  # 0: no carcinoma, k: up to edges[k]
    labels = ["none", *(f"{100 * a:g} to {100 * b:g} %" for a, b in pairwise(edges))]
    size = np.digitize(n, [float(e) for e in nf.focus_size_bins]) - 1
    n_sizes = len(nf.focus_size_bins) - 1
    use = (size >= 0) & (size < n_sizes)
    weight = np.bincount(size[use & (group == 0)], minlength=n_sizes).astype(float)
    weight /= weight.sum()

    def standardised(values: NDArray, k: int) -> NDArray[np.float64]:
        cells = [use & (group == k) & (size == b) for b in range(n_sizes)]
        means = [over_slides(values[c], slide[c], W) for c in cells]
        return np.sum([w * x for w, x in zip(weight, means, strict=True)], axis=0)

    rows, effect = [], {}
    for name, m in nf.models.items():
        values = per_group(readings[name].found(), focus_of, len(foci))
        x = [standardised(values, k) for k in range(len(labels))]
        base = {"model": name, "label": str(m.label)}
        for k, label in enumerate(labels):
            row = {
                **base,
                "carcinoma_around": label,
                "foci": int((use & (group == k)).sum()),
            }
            rows.append({**row, **summary(x[k], level)})
        effect[name] = x[-1] - x[0]
        contrast = f"{labels[-1]} minus none"
        rows.append(
            {**base, "carcinoma_around": contrast, **summary(effect[name], level)}
        )
        if m.get("tokens_alone"):
            beyond = effect[name] - effect[m.tokens_alone]
            contrast += ", beyond the tokens alone"
            rows.append(
                {**base, "carcinoma_around": contrast, **summary(beyond, level)}
            )
    return pd.DataFrame(rows).rename(columns={"value": "recall"})


def benign_table(
    config: DictConfig,
    kinds: dict[str, NDArray[np.bool_]],
    slide: NDArray,
    readings: dict[str, Reading],
    W: NDArray,
) -> pd.DataFrame:
    """Benign epithelium called carcinoma, by the carcinoma of the slide (each slide once)."""
    nf, level, rows = config.natural, float(config.rf.ci_level), []
    count = np.bincount(slide, minlength=W.shape[1])
    for name in nf.models:
        rate = per_group(readings[name].called(), slide, W.shape[1])
        for kind, chosen in kinds.items():
            s = np.flatnonzero(chosen & (count >= int(nf.min_benign)))
            x = summary(over_slides(rate[s], s, W), level)
            rows.append({"model": name, "slides_with": kind, "slides": len(s), **x})
    return pd.DataFrame(rows).rename(columns={"value": "called_carcinoma"})


def same_rate_table(
    config: DictConfig,
    kinds: dict[str, NDArray[np.bool_]],
    slide: NDArray,
    benign_slide: NDArray,
    readings: dict[str, Reading],
    W: NDArray,
) -> pd.DataFrame:
    """Recall on the slides with little carcinoma at one rate of benign epithelium for all models.

    The stated thresholds give all models the same rate over all slides, but not on these. Here
    the rate is the same on the slides with little carcinoma themselves, or on those without any.
    """
    nf, level, rows = config.natural, float(config.rf.ci_level), []
    enough = np.bincount(benign_slide, minlength=W.shape[1]) >= int(nf.min_benign)
    read = np.flatnonzero(kinds[LITTLE] & enough)
    for where in (STATED, LITTLE, NONE):
        of_model = {}
        for name, r in readings.items():
            t = r.threshold
            if where in kinds:
                chosen = kinds[where] & enough
                t = rate_threshold(r.benign, benign_slide, chosen, float(nf.same_rate))
            found = per_group(r._replace(threshold=t).found(), slide, W.shape[1])
            of_model[name] = over_slides(found[read], read, W)
        for (name, minus), x in with_differences(config, of_model).items():
            base = {"same_rate_on": where, "slides": len(read)}
            rows.append({**base, "model": name, "minus": minus, **summary(x, level)})
    return pd.DataFrame(rows).rename(columns={"value": "recall"})


class Sides(NamedTuple):
    """The nuclei on which the separation without a threshold is read.

    Per kind of slides: its slides with enough benign epithelium, the carcinoma nuclei drawn from
    them (indices into the carcinoma nuclei, slide after slide) and the place of each one's slide
    among these slides. `benign` orders the benign epithelial nuclei by slide, `start` is where
    every slide begins in it.
    """

    slides: dict[str, NDArray[np.int64]]
    carcinoma: dict[str, NDArray[np.int64]]
    place: dict[str, NDArray[np.int64]]
    benign: NDArray[np.int64]
    start: NDArray[np.int64]


def sides_of(
    config: DictConfig,
    kinds: dict[str, NDArray[np.bool_]],
    slide: NDArray,
    benign_slide: NDArray,
) -> Sides:
    """Of every slide all carcinoma nuclei, or `carcinoma_per_slide` drawn at random."""
    nf = config.natural
    n_slides = len(next(iter(kinds.values())))
    count = np.bincount(benign_slide, minlength=n_slides)
    cap = int(nf.separation.carcinoma_per_slide)
    rng = np.random.default_rng(int(nf.separation.seed))
    order = np.argsort(slide, kind="stable")
    first = np.r_[0, np.cumsum(np.bincount(slide, minlength=n_slides))]
    slides, carcinoma, place = {}, {}, {}
    for kind, chosen in kinds.items():
        slides[kind] = np.flatnonzero(chosen & (count >= int(nf.min_benign)))
        drawn = [order[first[s] : first[s + 1]] for s in slides[kind]]
        drawn = [
            d if len(d) <= cap else rng.choice(d, cap, replace=False) for d in drawn
        ]
        carcinoma[kind] = np.concatenate([np.zeros(0, np.int64), *drawn])
        place[kind] = np.repeat(np.arange(len(drawn)), [len(d) for d in drawn])
    start = np.r_[0, np.cumsum(count)]
    return Sides(
        slides, carcinoma, place, np.argsort(benign_slide, kind="stable"), start
    )


def share_below(ordered: NDArray, z: NDArray) -> NDArray[np.float64]:
    """The share of the ordered scores that lie below each of `z`, ties counting half."""
    left = np.searchsorted(ordered, z, "left")
    right = np.searchsorted(ordered, z, "right")
    return (left + right) / (2.0 * len(ordered))


def shares_below(ordered: NDArray, ranked: NDArray) -> NDArray[np.float64]:
    """`share_below` of scores `ranked` in rising order: the same values, found faster.

    The few ordered scores are placed among the many ranked ones, and not each of the many
    among the few: with r ranked scores at or below an ordered one, that one lies below every
    ranked score from place r on.
    """
    n = len(ranked)
    left = np.bincount(np.searchsorted(ranked, ordered, "right"), minlength=n + 1)
    right = np.bincount(np.searchsorted(ranked, ordered, "left"), minlength=n + 1)
    return (np.cumsum(left)[:n] + np.cumsum(right)[:n]) / (2.0 * len(ordered))


def population(against: str) -> str:
    """The benign epithelium that carcinoma is told from, in words."""
    return against if against in (SAME_SLIDE, OTHER_MORE) else f"slides with {against}"


def between_populations(of_pair: dict[tuple[str, str], NDArray]) -> dict:
    """Per entry of `BETWEEN_POPULATIONS` the separation from the first minus that from the second."""
    return {
        (of, f"{population(a)} minus {population(b)}"): of_pair[of, a] - of_pair[of, b]
        for of, a, b in BETWEEN_POPULATIONS
    }


def separation(
    sides: Sides, r: Reading, W: NDArray
) -> dict[tuple[str, str], NDArray[np.float64]]:
    """AUROC of carcinoma against benign epithelium, every slide counting once on either side.

    Per pair of `SEPARATIONS` the value, then the same in every resample of slides. Inside a slide
    a shift of all of its scores changes nothing; between slides it does. So a model that ties the
    score of a nucleus to the carcinoma of its slide gains between the slides and can lose inside
    them, which a pooled AUROC does not tell apart. Against the other slides of its own kind
    (`OTHER_MORE`) every ordered pair of two different slides counts once: the nuclei and the
    slides are those of the reading inside a slide and only the pairing differs. A slide drawn
    twice in a resample is not paired with itself. Missing with a single slide.
    """

    def benign_of(s: int) -> NDArray:
        return np.sort(r.benign[sides.benign[sides.start[s] : sides.start[s + 1]]])

    out = {}
    for of, against in SEPARATIONS:
        rows, place = sides.slides[of], sides.place[of]
        z = r.carcinoma[sides.carcinoma[of]]
        count = np.bincount(place, minlength=len(rows))
        w = W[:, rows]
        with np.errstate(invalid="ignore", divide="ignore"):
            if against == SAME_SLIDE:
                end = np.cumsum(count)
                inside = np.array(
                    [
                        share_below(benign_of(s), z[e - c : e]).mean()
                        for s, c, e in zip(rows, count, end, strict=True)
                    ]
                )
                out[of, against] = np.r_[inside.mean(), (w @ inside) / w.sum(1)]
                continue
            columns = rows if against == OTHER_MORE else sides.slides[against]
            pairs = np.empty((len(rows), len(columns)))
            order = np.argsort(z, kind="stable")
            ranked, back = z[order], np.argsort(order, kind="stable")
            for j, s in enumerate(columns):
                below = shares_below(benign_of(s), ranked)[back]
                pairs[:, j] = np.bincount(place, below, minlength=len(rows)) / count
            v = W[:, columns]
            if against == OTHER_MORE:
                own = np.diag(pairs)
                others = pairs.size - len(own)
                value = (pairs.sum() - own.sum()) / others if others else np.nan
                resampled = (((w @ pairs) * w).sum(1) - (w**2) @ own) / (
                    w.sum(1) ** 2 - (w**2).sum(1)
                )
                out[of, against] = np.r_[value, resampled]
                continue
            resampled = ((w @ pairs) * v).sum(1) / (w.sum(1) * v.sum(1))
            out[of, against] = np.r_[pairs.mean(), resampled]
    return out


def separation_table(
    config: DictConfig, sides: Sides, of_model: dict[str, dict]
) -> pd.DataFrame:
    """The separation of every model inside a slide and between slides, and the comparisons."""
    level, rows = float(config.rf.ci_level), []
    of_model = {name: v | between_populations(v) for name, v in of_model.items()}
    for of, against in next(iter(of_model.values())):
        vectors = {name: v[of, against] for name, v in of_model.items()}
        base = {
            "carcinoma_of_slides_with": of,
            "benign_epithelium_of": against,
            "slides_with_carcinoma": len(sides.slides[of]),
        }
        for (name, minus), x in with_differences(config, vectors).items():
            rows.append({**base, "model": name, "minus": minus, **summary(x, level)})
    return pd.DataFrame(rows).rename(columns={"value": "auroc"})


def slide_wins(
    r: Reading, slide: NDArray, benign_slide: NDArray, n_slides: int
) -> NDArray[np.float64]:
    """Per slide (row) and slide (column) the pairs that the carcinoma of the first wins.

    A pair is a carcinoma nucleus of the row's slide and a benign epithelial nucleus of the
    column's slide; the carcinoma nucleus wins it with the higher score, a tie counts half.
    Every pair of the pooled AUROC lies in one cell, so the pooled score, its parts by the slide
    of the benign nucleus and their values in a resample of slides are sums over cells.
    """
    order = np.argsort(r.benign, kind="stable")
    z, column = r.benign[order], benign_slide[order]
    by_slide = np.argsort(slide, kind="stable")
    first = np.r_[0, np.cumsum(np.bincount(slide, minlength=n_slides))]
    wins = np.zeros((n_slides, n_slides))
    for s in np.flatnonzero(np.diff(first)):
        own = np.sort(r.carcinoma[by_slide[first[s] : first[s + 1]]])
        below = np.searchsorted(own, z, "left") + np.searchsorted(own, z, "right")
        wins[s] = np.bincount(column, len(own) - below / 2, minlength=n_slides)
    return wins


def pooled_parts(
    wins: NDArray, slide: NDArray, benign_slide: NDArray, W: NDArray
) -> dict[str, tuple[NDArray[np.float64], NDArray[np.float64]]]:
    """Wins and pairs of the pooled score by the slide of the benign nucleus.

    For the test set, then for every resample of slides. A slide drawn several times counts as
    so many slides that are not paired with one another, as in `separation`, so the parts add up
    to the whole in every resample. Slides with carcinoma: the same slide and the other ones.
    """
    n_slides = wins.shape[0]
    n1 = np.bincount(slide, minlength=n_slides).astype(np.float64)
    n0 = np.bincount(benign_slide, minlength=n_slides).astype(np.float64)
    free = n1 == 0
    w = np.vstack([np.ones(n_slides), W])
    own, own_pairs = np.diag(wins), n1 * n0
    against = w @ wins  # of the weighted carcinoma, per slide of the benign nucleus
    carcinoma = w @ n1
    same = (w @ own, w @ own_pairs)
    other = (
        (against[:, ~free] * w[:, ~free]).sum(1) - (w**2) @ own,
        carcinoma * (w[:, ~free] @ n0[~free]) - (w**2) @ own_pairs,
    )
    without = (
        (against[:, free] * w[:, free]).sum(1),
        carcinoma * (w[:, free] @ n0[free]),
    )
    parts = {SAME_SLIDE: same, POOLED_OTHER: other, POOLED_WITHOUT: without}
    parts[POOLED_WITH] = (same[0] + other[0], same[1] + other[1])
    parts[POOLED_ALL] = (
        parts[POOLED_WITH][0] + without[0],
        parts[POOLED_WITH][1] + without[1],
    )
    return parts


def pooled_table(
    config: DictConfig,
    slide: NDArray,
    benign_slide: NDArray,
    readings: dict[str, Reading],
    W: NDArray,
) -> tuple[pd.DataFrame, dict[str, dict[str, NDArray]]]:
    """The pooled AUROC of every model by the slide of the benign nucleus, and the comparisons.

    All carcinoma nuclei of the test slides against all benign epithelial nuclei, the score that
    models are usually compared by, and the same against the benign nuclei of one kind of slides.
    `share_of_pairs` is the part of the pairs of the test set that the population holds. Returned
    with the table: per model the AUROC against every population (test set, then resamples).
    """
    level, rows = float(config.rf.ci_level), []
    of_model, pairs = {}, {}
    for name, r in readings.items():
        wins = slide_wins(r, slide, benign_slide, W.shape[1])
        parts = pooled_parts(wins, slide, benign_slide, W)
        with np.errstate(invalid="ignore", divide="ignore"):
            of_model[name] = {k: won / of for k, (won, of) in parts.items()}
        pairs = {k: of[0] for k, (_, of) in parts.items()}
        print(f"{name}: pooled", flush=True)
    for population in (
        POOLED_ALL,
        SAME_SLIDE,
        POOLED_OTHER,
        POOLED_WITH,
        POOLED_WITHOUT,
    ):
        vectors = {name: v[population] for name, v in of_model.items()}
        base = {
            "benign_epithelium_of": population,
            "share_of_pairs": pairs[population] / pairs[POOLED_ALL],
        }
        for (name, minus), x in with_differences(config, vectors).items():
            rows.append({**base, "model": name, "minus": minus, **summary(x, level)})
    return pd.DataFrame(rows).rename(columns={"value": "auroc"}), of_model


def share_ends(
    once: dict[str, dict], pooled: dict[str, dict]
) -> dict[str, dict[str, tuple[NDArray, NDArray]]]:
    """Per weighting and model the separation from the slides with carcinoma and from those without.

    Every slide once: the carcinoma of the slides with more carcinoma against the benign
    epithelium of the other such slides and of the slides without carcinoma. Nuclei pooled: all
    carcinoma nuclei against the benign epithelial nuclei of the slides with carcinoma and of
    those without.
    """
    return {
        ONCE: {k: (v[MORE, OTHER_MORE], v[MORE, NONE]) for k, v in once.items()},
        POOLED: {k: (v[POOLED_WITH], v[POOLED_WITHOUT]) for k, v in pooled.items()},
    }


def share_table(
    config: DictConfig, ends: dict[str, dict[str, tuple[NDArray, NDArray]]]
) -> pd.DataFrame:
    """The separation by the share of the benign side that lies on slides without carcinoma.

    The AUROC against a mix of two populations is the mean of the two, weighted by their shares
    of the pairs. So with a share w from the slides without carcinoma it is (1 - w) times the
    separation from the slides with carcinoma plus w times that from the slides without: the
    carcinoma nuclei and the scores stay, only the make-up of the benign side changes.
    """
    level, rows = float(config.rf.ci_level), []
    steps = int(config.natural.separation.share_steps)
    for weighting, of_model in ends.items():
        for w in np.arange(steps + 1) / steps:
            vectors = {k: (1 - w) * a + w * b for k, (a, b) in of_model.items()}
            base = {"weighting": weighting, "share_without_carcinoma": float(w)}
            for (name, minus), x in with_differences(config, vectors).items():
                rows.append(
                    {**base, "model": name, "minus": minus, **summary(x, level)}
                )
    return pd.DataFrame(rows).rename(columns={"value": "auroc"})


def crossing_table(
    config: DictConfig,
    ends: dict[str, dict[str, tuple[NDArray, NDArray]]],
    in_test_set: dict[str, float],
) -> pd.DataFrame:
    """Per comparison the share of slides without carcinoma at which both models score the same.

    `at_share_0` and `at_share_1` are the model minus its reference with the benign side taken
    from the slides with carcinoma only and from those without only. With opposite signs the
    two lines cross between them, at `share`; its interval is over the resamples with a
    crossing, whose part of all resamples is given. `share_in_test_set`: the share that the
    test set itself has with this weighting, where it has one.
    """
    level, rows = float(config.rf.ci_level), []
    for weighting, of_model in ends.items():
        for c in config.natural.comparisons:
            if not {c.model, c.reference} <= of_model.keys():
                continue
            (a, b), (ra, rb) = of_model[c.model], of_model[c.reference]
            at_0, at_1 = a - ra, b - rb
            crosses = at_0 * at_1 < 0
            with np.errstate(invalid="ignore", divide="ignore"):
                share = np.where(crosses, at_0 / (at_0 - at_1), np.nan)
            rows.append(
                {
                    "weighting": weighting,
                    "model": c.model,
                    "minus": c.reference,
                    "at_share_0": float(at_0[0]),
                    "at_share_1": float(at_1[0]),
                    **summary(share, level),
                    "resamples_with_a_crossing": float(crosses[1:].mean()),
                    "share_in_test_set": in_test_set.get(weighting, np.nan),
                }
            )
    return pd.DataFrame(rows).rename(columns={"value": "share"})


def sweep_names(config: DictConfig) -> dict[str, str]:
    """The names in the exchange test's config of the models with context."""
    of_title = {str(c.title): str(k) for k, c in config.sweep.comparisons.items()}
    of_title[PROPOSED] = PROPOSED
    models = config.natural.models.items()
    return {str(k): of_title[str(m.curve)] for k, m in models if m.context}


def exchange_at_same_rate(
    config: DictConfig,
    kinds: dict[str, NDArray[np.bool_]],
    benign_slide: NDArray,
    readings: dict[str, Reading],
    W: NDArray,
) -> dict[str, pd.DataFrame]:
    """The exchange test at the stated thresholds and at one rate on the slides without carcinoma.

    The recall by piece size and the recovery sizes, read from the logits that the exchange
    test stored: the pieces with everything replaced by benign tissue, for the recall also in
    their own surroundings.
    """
    units_dir = ps.sweep_dir(config, "units")
    units = pd.read_parquet(units_dir / "units.parquet")
    members = pd.read_parquet(units_dir / "members.parquet")
    crops, proposed = ps.load_sweep(config)
    enough = np.bincount(benign_slide, minlength=W.shape[1]) >= int(
        config.natural.min_benign
    )
    rate = float(config.natural.same_rate)
    tables: dict[str, list[pd.DataFrame]] = {RECALL_BY_SIZE: [], RECOVERY_SIZE: []}
    for name, of_sweep in sweep_names(config).items():
        z, seeds, _ = ps.model_logits(config, of_sweep, proposed)
        logits = ps.seed_mean(z, seeds)
        pieces, _ = ps.piece_table(config, logits, crops, units, members)
        everything = pieces["R_um"] >= float(config.sweep.all_radius_um)
        benign = (pieces["condition"] == "T2") & everything
        pieces = pieces[benign | (pieces["condition"] == "none")]
        r = readings[name]
        same = rate_threshold(r.benign, benign_slide, kinds[NONE] & enough, rate)
        for where, threshold in ((STATED, r.threshold), (NONE, same)):
            recall, sizes, _ = ps.recall_tables(
                config, pieces, units, W, {"model": threshold}
            )
            recall = recall[recall["nuclei_set"] == "piece"]
            recall = recall.drop(columns=["head", "nuclei_set", "threshold"])
            of_pieces = sizes["nuclei_set"] == "piece"
            sizes = sizes[of_pieces & (sizes["condition"] == "T2")]
            sizes = sizes.drop(columns=["head", "nuclei_set", "condition"])
            for key, table in ((RECALL_BY_SIZE, recall), (RECOVERY_SIZE, sizes)):
                table.insert(0, "threshold", threshold)
                table.insert(0, "same_rate_on", where)
                table.insert(0, "model", name)
                tables[key].append(table)
        print(f"{name}: recall by size and recovery sizes", flush=True)
    return {k: pd.concat(v, ignore_index=True) for k, v in tables.items()}


def elsewhere_table(
    config: DictConfig,
    groups: Groups,
    total: NDArray,
    values: dict[tuple[str, str], dict[str, NDArray]],
    W: NDArray,
) -> pd.DataFrame:
    """Recall of the isolated foci by the number of carcinoma nuclei elsewhere on their slide."""
    nf, level, rows = config.natural, float(config.rf.ci_level), []
    use = (groups.nuclei >= int(nf.nuclei[0])) & (groups.nuclei < int(nf.nuclei[1]))
    slide = groups.slide[use]
    edges = [float(e) for e in nf.elsewhere_bins]
    group = np.digitize(total[slide] - groups.nuclei[use], edges) - 1
    labels = [size_label(lo, hi) for lo, hi in pairwise(edges)]
    of_model = {}
    for name in nf.models:
        v = values[ISOLATED, name]["recall"][use]
        x = [
            over_slides(v[group == k], slide[group == k], W) for k in range(len(labels))
        ]
        of_model[name] = np.stack([*x, x[-1] - x[0]])
    for (name, minus), x in with_differences(config, of_model).items():
        for k, label in enumerate([*labels, f"{labels[-1]} minus {labels[0]}"]):
            row = {"model": name, "minus": minus, "carcinoma_elsewhere": label}
            if k < len(labels):
                row |= {"foci": int((group == k).sum())}
                row |= {"slides": len(np.unique(slide[group == k]))}
            rows.append({**row, **summary(x[k], level)})
    return pd.DataFrame(rows).rename(columns={"value": "recall"})


# --------------------------------------------------------------------------


def slide_kinds(config: DictConfig, total: NDArray) -> dict[str, NDArray[np.bool_]]:
    """The slides by their number of carcinoma nuclei `total`: little, more and none."""
    lo, hi = (float(e) for e in config.natural.nuclei)
    return {LITTLE: (total >= lo) & (total < hi), MORE: total >= hi, NONE: total == 0}


def read_model(
    config: DictConfig, n: sbd.Nuclei, m: DictConfig, curves: pd.DataFrame
) -> Reading:
    """The seed-mean logit at the seed-mean threshold, as the exchange test reads a model."""
    threshold = float(np.mean([float(t) for t in m.thresholds]))
    of_curve = curves.loc[curves["curve"] == m.curve, "threshold"].dropna().unique()
    assert m.context == (len(of_curve) == 1), m.curve
    assert np.allclose(of_curve, threshold), f"{m.curve}: not the exchange threshold"
    clip = float(config.logit_clip)
    z = np.mean(
        [
            fr.to_logit(sbd.probabilities(config, n, run), clip).astype(np.float64)
            for run in m.eval_runs
        ],
        axis=0,
    )
    carcinoma, benign = n.y == 1, n.negatives[EPITHELIUM]
    use = carcinoma | benign
    pairs = float(carcinoma.sum()) * float(benign.sum())
    auroc = sbd.wins_of(z[use], carcinoma[use]) / pairs
    return Reading(z[carcinoma], z[benign], threshold, auroc)


def compute(config: DictConfig) -> tuple[dict[str, pd.DataFrame], dict]:
    nf = config.natural
    test = rf.test_data(config)
    n = sbd.radboud_nuclei(config, test)
    curves = exchange_curves(str(nf.exchange_uri))
    foci, focus_of = foci_of(n, test[0]["focus"], float(nf.alone_um))
    slide, n_slides, W = n.slide[n.y == 1], len(n.slide_ids), n.weights
    groups = natural_groups(foci, focus_of, slide, n_slides)
    readings = {}
    for name, m in nf.models.items():
        readings[name] = read_model(config, n, m, curves)
        print(f"{name}: read", flush=True)
    values = group_values(config, groups, readings, curves)
    recall, vectors = recall_tables(config, groups, values, W)

    total = np.bincount(slide, minlength=n_slides)
    kinds = slide_kinds(config, total)
    many = groups[LITTLE].nuclei >= float(nf.nuclei[1])
    elsewhere = {
        name: over_slides(
            values[LITTLE, name]["recall"][many], groups[LITTLE].slide[many], W
        )
        for name in nf.models
    }
    same = np.ones(len(W) + 1)
    predictors = {
        "pooled AUROC against benign epithelium": {
            k: r.auroc * same for k, r in readings.items()
        },
        f"recall on the slides with {MORE}": elsewhere,
    }
    benign = n.slide[n.negatives[EPITHELIUM]]
    sides = sides_of(config, kinds, slide, benign)
    once = {name: separation(sides, r, W) for name, r in readings.items()}
    pooled, of_pooled = pooled_table(config, slide, benign, readings, W)
    ends = share_ends(once, of_pooled)
    without = float(kinds[NONE][benign].mean())
    tables = {
        "recall": recall,
        "differences": difference_table(config, vectors),
        "agreement": agreement_table(config, vectors, predictors),
        "recall_by_surroundings": surroundings_table(
            config, foci, focus_of, readings, W
        ),
        "benign_epithelium_called": benign_table(config, kinds, benign, readings, W),
        "recall_at_same_rate": same_rate_table(
            config, kinds, slide, benign, readings, W
        ),
        **exchange_at_same_rate(config, kinds, benign, readings, W),
        "separation_by_slide": separation_table(config, sides, once),
        "pooled_separation": pooled,
        "separation_by_share": share_table(config, ends),
        "crossing_share": crossing_table(config, ends, {POOLED: without}),
        "isolated_by_carcinoma_elsewhere": elsewhere_table(
            config, groups[ISOLATED], total, values, W
        ),
    }
    checks = {
        "slides": {k: int(v.sum()) for k, v in kinds.items()},
        "foci": len(foci),
        "foci_without_carcinoma_nearby": int((foci["carcinoma"] == 0).sum()),
        "resamples": len(W),
        "benign_epithelial_nuclei": len(benign),
        "of_them_on_slides_without_carcinoma": int(kinds[NONE][benign].sum()),
        "models": {
            k: {
                "seeds": len(m.eval_runs),
                "pooled_auroc": readings[k].auroc,
                "recall_on_slides_with_more_carcinoma": float(elsewhere[k][0]),
            }
            for k, m in nf.models.items()
        },
    }
    return tables, checks


@with_cli_args(["+postprocessing=context_paper/natural_foci"])
@hydra.main(
    config_path="../../configs", config_name="postprocessing", version_base=None
)
@autolog
def main(config: DictConfig, logger: MLFlowLogger) -> None:
    with results_folder(logger) as out:
        tables, checks = compute(config)
        for name, table in tables.items():
            table.to_csv(out / f"{name}.csv", index=False)
        (out / "checks.json").write_text(json.dumps(checks, indent=1))
        runs = {r for m in config.natural.models.values() for r in m.eval_runs}
        check_private(out, run_ids=runs)


if __name__ == "__main__":
    main()
