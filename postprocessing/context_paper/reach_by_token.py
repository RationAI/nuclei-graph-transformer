# ruff: noqa: N803  (W: resamples x slides, as in the other analyses)
r"""Token and reach crossed: the exchange test on models that differ in nothing else.

Two arms of the paper that differ in their token, each with a short and a long distance of its
far neighbors (`data.dilation`), read the pieces of the exchange test (`piece_size_sweep`). Per
model the recovery size, the number of tumour nuclei from which on half of a piece is found, and
the recall by size; over the same resamples of slides what the reach changes for every token,
what the token changes at every reach, and whether the one depends on the other (interaction).
A model family of which one token is trained is read with that token alone: what the reach
changes, and the rules that need no second token (`reach_by_token_sage`, `reach_by_token_mpnn`).
With the test slides predicted, too, the same for the recall of small carcinoma on untouched
slides and for the separation without a threshold inside a slide and between slides (as
`natural_foci`), and with the kind same_slide for the pieces in benign tissue of their own slide
and of another one (`same_slide_exchange`): what the stain of the other slide costs a token at
either reach. With the kind same_slide_alone beside it the same pieces are read as the only
tumour of their crop, where the two reaches can be compared in tissue of the own slide, and
with same_slide_controls beside both the controls of these crops: an intact field of the other
slide, and tissue of another slide that holds carcinoma. The expectations stated beforehand are
read as rules (`reach_by_token.rules`).

The predictions are those of `arm_predictions`, found on MLflow as the child runs of the arms'
training runs. Every seed is read by itself, at two thresholds from its validation slides: the
proposed model's rate on benign epithelium, as the exchange test reads all models, and one rate
on the slides without carcinoma. A cell is the mean of its seeds' readings, the same named seeds
in every cell, and a contrast is that of these means over the same resamples of slides; every
contrast is also given per seed. The intervals hold the variation between slides for the models
at hand, the seeds' values that between trainings.

The recovery size mixes how well a model knows the nuclei with its reaction to the surroundings,
and it does not exist where half is found of every piece or of none (then its bound is given in
words). Beside it the recall that the same pieces lose with a benign donor in place of a tumour
donor, with the shares of their nuclei found with one of the two donors only, and the rates of
benign epithelium that both thresholds reach on the test slides.

    python -m postprocessing.context_paper.reach_by_token
    python -m postprocessing.context_paper.reach_by_token epoch=199 'kinds=[pieces,validation]'
"""

import json
from itertools import product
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

import postprocessing.context_paper.arm_predictions as arms
import postprocessing.context_paper.coupling_table as ctab
import postprocessing.context_paper.local_prior_posthoc as lp
import postprocessing.context_paper.natural_foci as nf
import postprocessing.context_paper.natural_foci_exchange as nx
import postprocessing.context_paper.piece_size_sweep as ps
import postprocessing.context_paper.same_slide_exchange as sse
import postprocessing.context_paper.separation_by_distance as sbd
import postprocessing.context_paper.transplant_heads as th_mod
import postprocessing.foci.foci_radboud as fr
import postprocessing.foci.receptive_field_radboud as rf
import postprocessing.transplants.context_transplant as ct_mod
from postprocessing.common import results_folder
from postprocessing.privacy import check_private


Cell = tuple[str, int]  # token, dilation
Readings = dict[tuple[str, str], NDArray[np.float64]]  # (quantity, replaced): resamples
STATED, NEGATIVE = "benign epithelium", "benign epithelium of slides without carcinoma"
POSITIVE = "benign epithelium of slides with carcinoma"
SIZE, RELATIVE = sse.SIZE, sse.RELATIVE
REACH, TOKEN, BOTH = "reach", "token", "interaction"
UNTOUCHED = "nothing"  # replaced on the untouched slides
FREE = "no threshold"  # in place of the slides that a threshold's rate is read on
OWN = "own surroundings"  # the pieces of the exchange test with nothing replaced
TUMOUR = "tumour donor"  # in place of the benign donor: the control of the operation
LOSS = "recall lost to a benign donor"  # with a tumour donor minus with a benign donor
ONLY_TUMOUR = (
    "found with a tumour donor only"  # nuclei of a piece, read with both donors
)
ONLY_BENIGN = "found with a benign donor only"


# --------------------------------------------------------------------------
# Predictions
# --------------------------------------------------------------------------


def finished(run: arms.TrainingRun, kind: str) -> list[str]:
    return [i for i, s in run.predictions[kind].items() if s == "FINISHED"]


def predicted(run: arms.TrainingRun, kind: str) -> str | None:
    """The finished run that holds these predictions of a training run, if there is one."""
    made = finished(run, kind)
    assert len(made) <= 1, (
        f"{run.run_id}: several finished runs hold its {kind} predictions ({made}); "
        "name the one to read in reach_by_token.read"
    )
    return made[0] if made else None


def chosen(config: DictConfig, run: arms.TrainingRun) -> arms.TrainingRun:
    """The run with one finished run per kind of predictions.

    Where several are finished, the one named in `reach_by_token.read`; none or more than one
    named stops the reading.
    """
    named = {str(i) for i in config.reach_by_token.read}
    predictions = {}
    for kind, made in run.predictions.items():
        done = finished(run, kind)
        keep = [i for i in done if i in named] if len(done) > 1 else done
        assert len(keep) == len(done[:1]), (
            f"{run.run_id}: of the finished runs with its {kind} predictions ({done}) "
            f"reach_by_token.read names {keep}; it has to name one"
        )
        predictions[kind] = {
            i: s for i, s in made.items() if i in keep or i not in done
        }
    return run._replace(predictions=predictions)


def tokens_of(config: DictConfig) -> dict[str, str]:
    """Label: arm of the tokens that are read; of two the poorer one first."""
    tokens = {str(t.label): str(t.arm) for t in config.reach_by_token.tokens}
    assert len(tokens) == len(config.reach_by_token.tokens), "a label is named twice"
    assert len(tokens) in (1, 2), "one token, or a poorer and a richer one"
    return tokens


def cells_of(
    config: DictConfig, runs: list[arms.TrainingRun]
) -> dict[Cell, dict[int, arms.TrainingRun]]:
    """Per token and dilation the runs by seed that have all predictions of `kinds`."""
    cfg = config.reach_by_token
    token_of = {arm: token for token, arm in tokens_of(config).items()}
    cells: dict = {c: {} for c in product(token_of.values(), map(int, cfg.dilations))}
    for r in runs:
        cell = token_of[r.arm], int(r.arguments["data.dilation"])
        if cell not in cells:
            continue
        r = chosen(config, r)
        if all(predicted(r, str(kind)) for kind in config.kinds):
            cells[cell][r.seed] = r
    return cells


def predictions_read(
    config: DictConfig, cells: dict[Cell, dict[int, arms.TrainingRun]], seeds: list[int]
) -> pd.DataFrame:
    """The run that holds each kind of predictions of every model that is read."""
    rows = [
        {
            "token": token,
            "dilation": dilation,
            "seed": seed,
            "training_run": runs[seed].run_id,
            "predictions": str(kind),
            "run": predicted(runs[seed], str(kind)),
        }
        for (token, dilation), runs in cells.items()
        for seed in seeds
        for kind in config.kinds
    ]
    return pd.DataFrame(rows)


def seeds_of(
    config: DictConfig, cells: dict[Cell, dict[int, arms.TrainingRun]]
) -> list[int]:
    """The seeds that are read (`reach_by_token.seeds`); every cell has to hold each of them.

    So a cell that lacks a seed stops the reading and does not shorten it to the seeds left.
    """
    seeds = sorted(int(seed) for seed in config.reach_by_token.seeds)
    assert seeds, "no seed is named"
    have = {f"{t}, dilation {d}": sorted(of) for (t, d), of in cells.items()}
    lacking = {
        cell: [seed for seed in seeds if seed not in of] for cell, of in have.items()
    }
    lacking = {cell: seeds for cell, seeds in lacking.items() if seeds}
    assert not lacking, f"seeds without all predictions: {lacking}; predicted: {have}"
    return seeds


def piece_logits(config: DictConfig, run: arms.TrainingRun) -> pd.DataFrame:
    """The logits of one training run in every crop of the exchange test (column z)."""
    name, logged = arms.model_name(run), predicted(run, "pieces")
    folder = ps.downloaded(logged, ps.comparison_artifact(name, run.commit[:8]))
    parts = [folder / f"heads_{j}.parquet" for j in range(int(config.ct.shards_cpu))]
    z = pd.concat([pd.read_parquet(f) for f in parts], ignore_index=True)
    assert not z.duplicated(th_mod.KEYS).any()
    return z[[*th_mod.KEYS, f"{name}_1"]].rename(columns={f"{name}_1": "z"})


def same_slide_kinds(config: DictConfig) -> list[str]:
    """The kinds of crops of `same_slide_exchange` that are read.

    Those without the slide's other carcinoma only beside those with it, and their controls
    only beside both: each kind is compared with the ones before it.
    """
    kinds = [k for k in arms.SAME_SLIDE if k in config.kinds]
    assert kinds == list(arms.SAME_SLIDE[: len(kinds)]), kinds
    return kinds


def same_slide_logits(run: arms.TrainingRun, kinds: list[str]) -> pd.DataFrame:
    """The logits of one training run in the crops of `same_slide_exchange` (column z)."""
    file = f"logits_{arms.model_name(run)}.parquet"
    parts = [pd.read_parquet(ps.downloaded(predicted(run, k), file)) for k in kinds]
    z = pd.concat(parts, ignore_index=True)
    assert not z.duplicated(["crop_id", "gid"]).any()
    return z.rename(columns={"z_model": "z"})


def same_slide_tables(
    runs: list[arms.TrainingRun], kinds: list[str]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The pieces and the crops of `same_slide_exchange`, which all these runs were read on.

    The crops of every kind in `kinds`, of the same pieces.
    """

    def table(run: arms.TrainingRun, kind: str, name: str) -> pd.DataFrame:
        logged = predicted(run, kind)
        return pd.read_parquet(ps.downloaded(logged, f"{name}.parquet"))

    first, *others = runs
    units, crops = table(first, kinds[0], "units"), []
    for kind in kinds:
        of_kind = table(first, kind, "crops")
        pd.testing.assert_frame_equal(units, table(first, kind, "units"))
        for run in others:
            pd.testing.assert_frame_equal(units, table(run, kind, "units"))
            pd.testing.assert_frame_equal(of_kind, table(run, kind, "crops"))
        crops.append(of_kind)
    crops = pd.concat(crops, ignore_index=True)
    assert not crops["crop_id"].duplicated().any()
    return units, crops


def validation_logits(
    config: DictConfig, data: dict, run: arms.TrainingRun
) -> NDArray[np.float32]:
    """The logits of one training run on the validation slides."""
    reference = arms.weights_reference(run, config)
    own = config.copy()
    own.coupling.validation_runs = {predicted(run, "validation"): [reference]}
    z = ctab.validation_logits(own, data, reference)
    assert z is not None
    return z


def untouched_logits(
    config: DictConfig, n: sbd.Nuclei, run: arms.TrainingRun
) -> NDArray[np.float64]:
    """The logits of one training run on the nuclei of the test slides."""
    p = sbd.probabilities(config, n, predicted(run, "test"))
    return fr.to_logit(p, float(config.logit_clip)).astype(np.float64)


# --------------------------------------------------------------------------
# Thresholds
# --------------------------------------------------------------------------


def negative_slides(val: dict, min_benign: int) -> NDArray[np.bool_]:
    """The slides without carcinoma nuclei that hold enough benign epithelium to read a rate."""
    y, slide, epithelium = (
        val["data"]["y"],
        val["data"]["slide"],
        val["g"]["benign_epi"],
    )
    n = len(val["data"]["slides"])
    carcinoma = np.bincount(slide[y == 1], minlength=n)
    return (carcinoma == 0) & (
        np.bincount(slide[epithelium], minlength=n) >= min_benign
    )


def thresholds(config: DictConfig, z: NDArray, val: dict, rate: float) -> pd.Series:
    """The thresholds of one training run (logits): see `STATED` and `NEGATIVE`.

    `rate`: the proposed model's false-positive rate on benign epithelium. On the slides without
    carcinoma `same_rate` of the benign epithelium is called, every slide counting once.
    """
    cfg, epithelium = config.reach_by_token, val["g"]["benign_epi"]
    slide = val["data"]["slide"][epithelium].astype(np.int64)
    negative = negative_slides(val, int(cfg.min_benign))
    return pd.Series(
        {
            STATED: lp.threshold_at_fpr(z[epithelium], rate),
            NEGATIVE: nf.rate_threshold(
                z[epithelium], slide, negative, float(cfg.same_rate)
            ),
        }
    )


# --------------------------------------------------------------------------
# Readings
# --------------------------------------------------------------------------


def recovery_sizes(
    config: DictConfig, ms: list[int], recall: NDArray
) -> NDArray[np.float64]:
    """Per resample (row) the size at which half is found, from the recall at the sizes `ms`.

    Missing where half is found at every size or at none.
    """
    half = float(config.sweep.recall_levels[0])
    found = np.array([ps.crossing_size(ms, r, half) for r in recall])
    return np.where(np.isfinite(found) & (recall[:, 0] < half), found, np.nan)


def mean_sizes(config: DictConfig, ms: list[int]) -> tuple[list[int], str]:
    """Where the sizes of `same_slide.mean_sizes` lie among `ms`, and their span in words."""
    of_mean = [ms.index(int(m)) for m in config.same_slide.mean_sizes]
    return of_mean, f"{ms[of_mean[0]]} to {ms[of_mean[-1]]}"


def readings(config: DictConfig, curves: dict) -> Readings:
    """What is read of one model, with everything replaced and per radius: value, resamples.

    From the recall curves of `piece_size_sweep.recall_tables` in benign tissue. Beside the
    recovery size, which mixes how well a model knows the nuclei with its reaction to the
    surroundings, the recall in the own surroundings and, where the crops with a tumour donor
    were predicted, the recall that the same pieces lose with a benign donor in its place
    (`LOSS`).
    """
    ms = ps.sizes(config)
    of_mean, span = mean_sizes(config, ms)

    def curve(condition: str, radius: float) -> NDArray:
        recall, resampled = curves["model", "piece", condition, radius]
        return np.vstack([recall, resampled])

    own, out = curve("none", 0.0), {}
    out |= {(f"recall at {m}", OWN): own[:, i] for i, m in enumerate(ms)}
    at = {ps.radius_label(config, R): curve("T2", R) for R in ps.radii(config)}
    for label, recall in at.items():
        out[SIZE, label] = recovery_sizes(config, ms, recall)
        out[RELATIVE, label] = recovery_sizes(config, ms, recall / own)
        out |= {(f"recall at {m}", label): recall[:, i] for i, m in enumerate(ms)}
    for R in ps.radii(
        config
    ):  # the same pieces with tumour of another slide around them
        if ("model", "piece", "S2", R) not in curves:
            continue
        label, around = ps.radius_label(config, R), curve("S2", R)
        loss = around - at[label]
        for i, m in enumerate(ms):
            out[f"recall at {m}", f"{label}, {TUMOUR}"] = around[:, i]
            out[f"{LOSS} at {m}", label] = loss[:, i]
        out[f"{LOSS}, mean of {span}", label] = loss[:, of_mean].mean(1)
    near, far = list(at)[-2:]
    for i, m in enumerate(ms):
        change = at[far][:, i] - at[near][:, i]
        out[f"recall at {m}", f"{far} minus {near}"] = change
    return out


def flip_readings(
    config: DictConfig, pieces: pd.DataFrame, units: pd.DataFrame, W: NDArray, t: float
) -> Readings:
    """The shares of a piece's nuclei that are found with one of the two donors only.

    `pieces`: the piece nuclei of every crop (`piece_size_sweep.piece_table`), of which those
    read with both donors count. The recall lost to a benign donor (`LOSS`) is the share found
    with a tumour donor only minus the share found with a benign donor only; the two tell a loss
    of some nuclei from an exchange of many. Nothing without crops with a tumour donor.
    """
    ms = ps.sizes(config)
    of_mean, span = mean_sizes(config, ms)
    keys = ["unit", "row", "R_um"]
    read = pieces["condition"].isin(ps.CONDITIONS) & pieces["z_model"].notna()
    found = pieces.loc[read, [*keys, "gid", "condition"]]
    found = found.assign(found=pieces.loc[read, "z_model"] >= t)
    wide = found.pivot(index=[*keys, "gid"], columns="condition", values="found")
    if "S2" not in wide:
        return {}
    wide = wide.dropna().astype(bool)
    only = {
        ONLY_TUMOUR: wide["S2"] & ~wide["T2"],
        ONLY_BENIGN: wide["T2"] & ~wide["S2"],
    }
    crops = pd.DataFrame(only).assign(n=1).groupby(level=keys).sum().reset_index()
    crops = crops.merge(units[["unit", "m"]], on="unit", validate="m:1")
    out = {}
    for R, around in crops.groupby("R_um"):
        label = ps.radius_label(config, float(R))
        for name in only:
            by_size = []
            for m in ms:
                of_size = around[around["m"] == m]
                w = W[:, of_size["row"].to_numpy()]
                hits, n = (of_size[c].to_numpy(float) for c in (name, "n"))
                by_size.append(np.r_[hits.sum() / n.sum(), (w @ hits) / (w @ n)])
            share = np.stack(by_size, 1)
            out |= {(f"{name} at {m}", label): share[:, i] for i, m in enumerate(ms)}
            out[f"{name}, mean of {span}", label] = share[:, of_mean].mean(1)
    return out


def control_pairs(tissues: list[str]) -> list[tuple[str, str]]:
    """The comparisons that the control crops allow, all of a piece alone in its crop.

    The other slide's tissue within a radius minus that slide's tissue everywhere, an intact
    field: what the gaps beyond the radius and the rest of the own slide change. The own
    slide's tissue minus that of another slide with carcinoma, and that minus the tissue of a
    slide without carcinoma: what another slide costs, and what the lack of carcinoma on it.
    """
    alone, field = f", {nx.ALONE}", f"{nx.OTHER}, all, {nx.ALONE}"
    pairs = []
    for t in tissues:
        if t.startswith(f"{nx.OTHER}, ") and t.endswith(alone) and t != field:
            pairs.append((t, field))
        if t.startswith(f"{nx.MIXED}, ") and t.endswith(alone):
            pairs.append((t.replace(nx.MIXED, nx.OWN, 1), t))
            pairs.append((t, t.replace(nx.MIXED, nx.OTHER, 1)))
    return [(a, b) for a, b in pairs if a in tissues and b in tissues]


def same_slide_readings(
    config: DictConfig, ms: list[int], curves: dict[str, NDArray]
) -> Readings:
    """As `readings`, of the pieces in tissue of their own slide and of another slide.

    `curves`: per tissue the recall at the sizes `ms`. The own slide's tissue minus the other's
    is what the other slide costs, also as a mean over `mean_sizes`; a tissue without the
    slide's other carcinoma minus the same tissue with it is what that tumour in view adds;
    with the control crops also their comparisons (`control_pairs`).
    """
    of_mean, span = mean_sizes(config, ms)
    mean = f"mean recall of {span}"
    out = {(SIZE, t): recovery_sizes(config, ms, r) for t, r in curves.items()}
    pairs = nx.tissue_pairs(list(curves))
    pairs += [(f"{t}, {nx.ALONE}", t) for t in curves if f"{t}, {nx.ALONE}" in curves]
    pairs += control_pairs(list(curves))
    costs = {f"{a} minus {b}": curves[a] - curves[b] for a, b in pairs}
    for tissue, recall in (curves | costs).items():
        out |= {(f"recall at {m}", tissue): recall[:, i] for i, m in enumerate(ms)}
        out[mean, tissue] = recall[:, of_mean].mean(1)
    return out


def natural_readings(
    config: DictConfig, groups: dict[str, nf.Groups], found: NDArray, W: NDArray
) -> Readings:
    """The recall of small carcinoma on untouched slides, every slide or focus counting once.

    `found`: whether each carcinoma nucleus is found. The slides whose whole carcinoma has the size
    of the pieces, and the foci of that size without other carcinoma around them.
    """
    lo, hi = (float(e) for e in config.natural.nuclei)
    out = {}
    for kind, g in groups.items():
        use = (g.nuclei >= lo) & (g.nuclei < hi)
        recall = nf.per_group(found, g.member, len(g.nuclei))[use]
        out[f"recall, {kind}", UNTOUCHED] = nf.over_slides(recall, g.slide[use], W)
    return out


def benign_slides(
    config: DictConfig, n: sbd.Nuclei, slides: int
) -> dict[str, NDArray[np.int64]]:
    """The slides with enough benign epithelium to read a rate: without carcinoma, with it."""
    carcinoma = np.bincount(n.slide[n.y == 1], minlength=slides)
    benign = np.bincount(n.slide[n.negatives[nf.EPITHELIUM]], minlength=slides)
    enough = benign >= int(config.reach_by_token.min_benign)
    return {
        NEGATIVE: np.flatnonzero((carcinoma == 0) & enough),
        POSITIVE: np.flatnonzero((carcinoma > 0) & enough),
    }


def rate_readings(
    config: DictConfig, n: sbd.Nuclei, called: NDArray, W: NDArray
) -> Readings:
    """The share of the benign epithelium of the untouched test slides that is called carcinoma.

    `called`: whether each benign epithelial nucleus is. Over all of these nuclei, as the
    threshold `STATED` is set on the validation slides, and on the slides without carcinoma,
    every slide counting once, as `NEGATIVE` is: the rates that the thresholds reach here.
    """
    slide, slides = n.slide[n.negatives[nf.EPITHELIUM]], W.shape[1]
    rate = nf.per_group(called, slide, slides)
    out = {(f"rate on {STATED}", UNTOUCHED): nf.over_slides(called, slide, W)}
    for where, chosen in benign_slides(config, n, slides).items():
        out[f"rate on {where}", UNTOUCHED] = nf.over_slides(rate[chosen], chosen, W)
    return out


def matched_name(recall: float, where: str) -> str:
    return f"rate at recall {recall:g} on {where}"


def matched_readings(
    config: DictConfig, n: sbd.Nuclei, carcinoma: NDArray, benign: NDArray, W: NDArray
) -> Readings:
    """The benign epithelium called carcinoma when a stated share of the carcinoma is found.

    `carcinoma`, `benign`: the logits of the carcinoma nuclei and of the benign epithelial
    nuclei of the untouched test slides. Per recall of `reach_by_token.matched_recalls` the
    threshold at which that share of all carcinoma nuclei is found, set anew in every resample
    of slides, and at it the rate on the benign epithelium of the slides with and of those
    without carcinoma (every slide with enough of it counting once, as for `NEGATIVE`), and
    the first minus the second. So two models are compared at the same recall and not at
    thresholds from their validation slides. Logits are read in `matched_bins` equal bins.
    """
    cfg, slides = config.reach_by_token, W.shape[1]
    clip, bins = float(config.logit_clip), int(cfg.matched_bins)
    edges = np.linspace(-clip, clip, bins + 1)[1:-1]
    of_carcinoma, of_benign = n.slide[n.y == 1], n.slide[n.negatives[nf.EPITHELIUM]]

    def counts(z: NDArray, slide: NDArray) -> NDArray[np.float64]:
        """(slides, bins): the nuclei of a slide at or above the lower edge of each bin."""
        flat = slide * bins + np.digitize(z, edges)
        found = np.bincount(flat, minlength=slides * bins).reshape(slides, bins)
        return found[:, ::-1].cumsum(1)[:, ::-1].astype(np.float64)

    found, called = counts(carcinoma, of_carcinoma), counts(benign, of_benign)
    total = called[:, 0]
    with np.errstate(invalid="ignore", divide="ignore"):
        rate = called / total[:, None]
    enough = total >= int(cfg.min_benign)
    kinds = {POSITIVE: found[:, 0] > 0, NEGATIVE: found[:, 0] == 0}
    weights = np.concatenate([np.ones((1, slides)), W])
    recall = weights @ found
    with np.errstate(invalid="ignore", divide="ignore"):
        recall /= recall[:, :1]
    out: Readings = {}
    for level in map(float, cfg.matched_recalls):
        # the highest threshold at which the share is found
        at = (recall >= level).sum(1) - 1
        of_kind = {}
        for where, kind in kinds.items():
            chosen = np.flatnonzero(kind & enough)
            w = weights[:, chosen]
            with np.errstate(invalid="ignore", divide="ignore"):
                x = (w * rate[chosen][:, at].T).sum(1) / w.sum(1)
            of_kind[where] = np.where(at >= 0, x, np.nan)
            out[matched_name(level, where), UNTOUCHED] = of_kind[where]
        between = f"{POSITIVE} minus slides without carcinoma"
        out[matched_name(level, between), UNTOUCHED] = (
            of_kind[POSITIVE] - of_kind[NEGATIVE]
        )
    return out


def separation_name(of: str, against: str) -> str:
    """`against`: a population of `natural_foci.SEPARATIONS`, or one minus another in words."""
    where = against if " minus " in against else nf.population(against)
    return f"AUROC, slides with {of}, against benign epithelium of {where}"


def separation_readings(
    sides: nf.Sides, carcinoma: NDArray, benign: NDArray, W: NDArray
) -> Readings:
    """How well carcinoma is told from benign epithelium on untouched slides without a threshold.

    Inside a slide and between slides, every slide counting once (`natural_foci.separation`),
    and what one population of benign epithelium adds to another (`BETWEEN_POPULATIONS`).
    """
    reading = nf.Reading(carcinoma, benign, np.nan, np.nan)
    of_pair = nf.separation(sides, reading, W)
    of_pair |= nf.between_populations(of_pair)
    return {(separation_name(*pair), UNTOUCHED): x for pair, x in of_pair.items()}


def interval_row(x: NDArray, level: float) -> dict[str, float]:
    """The value and its interval over the resamples in which it exists."""
    exists = x[1:][np.isfinite(x[1:])]
    lo, hi = ps.crossing_interval(exists, level) if len(exists) else (np.nan, np.nan)
    resolved = len(exists) / (len(x) - 1)
    return {"value": float(x[0]), "lo": lo, "hi": hi, "resolved": resolved}


def bound(config: DictConfig, read: Readings, quantity: str, replaced: str) -> str:
    """Where a recovery size lies that the sizes of the pieces do not hold, in words.

    From the recall at these sizes: half is found of the smallest pieces already, or of none.
    """
    if quantity not in (SIZE, RELATIVE) or np.isfinite(read[quantity, replaced][0]):
        return ""
    half = float(config.sweep.recall_levels[0])
    recall = {
        int(q.removeprefix("recall at ")): x[0]
        for (q, r), x in read.items()
        if r == replaced and q.startswith("recall at ")
    }
    if quantity == RELATIVE:
        recall = {m: v / read[f"recall at {m}", OWN][0] for m, v in recall.items()}
    ms = sorted(recall)
    if recall[ms[0]] >= half:
        return f"at most {ms[0]}"
    return f"above {ms[-1]}" if max(recall.values()) < half else "not in every seed"


def contrast_table(config: DictConfig, of_cell: dict[Cell, Readings]) -> pd.DataFrame:
    """Every reading per cell, and what the reach, the token and both together change.

    The second token against the first, the last dilation against the first; `scale` tells a
    difference from a ratio (recovery sizes only). With one token: what the reach changes.
    A recovery size that does not exist has its `bound` in words.
    """
    level, cfg = float(config.rf.ci_level), config.reach_by_token
    tokens = list(tokens_of(config))
    short, long = (int(d) for d in cfg.dilations)
    rows = []
    for quantity, replaced in next(iter(of_cell.values())):
        x = {cell: r[quantity, replaced] for cell, r in of_cell.items()}
        base = {"quantity": quantity, "replaced": replaced}
        for (token, dilation), v in x.items():
            of = f"{token}, dilation {dilation}"
            row = {**base, "contrast": "", "of": of, "scale": ""} | interval_row(
                v, level
            )
            where = bound(config, of_cell[token, dilation], quantity, replaced)
            rows.append(row | {"bound": where})
        scales = {"difference": np.subtract}
        if quantity in (SIZE, RELATIVE):
            scales["ratio"] = np.divide
        for scale, minus in scales.items():
            reach = {t: minus(x[t, long], x[t, short]) for t in tokens}
            named = [(REACH, t, v) for t, v in reach.items()]
            if len(tokens) == 2:
                poor, rich = tokens
                token = {d: minus(x[rich, d], x[poor, d]) for d in (short, long)}
                named += [(TOKEN, f"dilation {d}", v) for d, v in token.items()]
                named += [(BOTH, "", minus(reach[rich], reach[poor]))]
            for contrast, of, v in named:
                row = {**base, "contrast": contrast, "of": of, "scale": scale}
                rows.append(row | interval_row(v, level) | {"bound": ""})
    return pd.DataFrame(rows)


def outcome(lo: float, hi: float, inside: tuple[float, float]) -> str:
    """Whether an expectation holds: the whole interval lies inside its bounds, or outside."""
    low, high = inside
    if lo > low and hi < high:
        return "holds"
    return "fails" if hi < low or lo > high else "undecided"


def rule_table(
    config: DictConfig,
    contrasts: pd.DataFrame,
    by_seed: pd.DataFrame | None = None,
    rules: list | None = None,
) -> pd.DataFrame:
    """The stated expectations with what was read, for every threshold and every contrast.

    `rules`: those that are read on these contrasts, if not all of `reach_by_token.rules`.

    A rule with a `kind` is left out if these predictions are not read (`kinds`); one with
    `of` is read for that row of its contrast only (a token, or a dilation). `contrasts` are
    those of the cells; with the same contrasts `by_seed` also every seed's value and whether
    all of them lie inside the bounds. Over the seeds a rule holds if it holds for the cells
    and every seed lies inside.
    """
    rows = []
    row_keys = ["quantity", "replaced", "contrast", "scale", "of", "same_rate_on"]
    for rule in config.reach_by_token.rules if rules is None else rules:
        if rule.get("kind") not in (None, *config.kinds):
            continue
        keys = ("quantity", "replaced", "contrast", "scale")
        chosen = contrasts[
            (contrasts[list(keys)] == [rule[k] for k in keys]).all(axis=1)
        ]
        if rule.get("of") is not None:
            chosen = chosen[chosen["of"] == rule.of]
        assert len(chosen), rule
        low, high = inside = tuple(float(b) for b in rule.inside)
        for r in chosen.to_dict("records"):
            read = outcome(r["lo"], r["hi"], inside)
            row = {"rule": rule.rule, **r, "inside": list(inside), "read": read}
            if by_seed is not None:
                same = (by_seed[row_keys] == [r[k] for k in row_keys]).all(axis=1)
                values = by_seed[same].sort_values("seed")["value"].to_numpy()
                assert len(values) == by_seed["seed"].nunique(), rule
                every = bool(((values >= low) & (values <= high)).all())
                row |= {"values_of_seeds": values.tolist(), "every_seed_inside": every}
                row["over_seeds"] = read if every or read != "holds" else "undecided"
            rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------


class Inputs(NamedTuple):
    """What every cell is read on.

    `rate`: the proposed model's false-positive rate on benign epithelium of the validation
    slides `val`. `weights` holds the (resamples, test slides) multiplicities; `crops`, `units`
    and `members` are the tables of the exchange test. `nuclei` and `groups` are the untouched
    test slides with their small carcinoma, `same_slide` the pieces and crops of
    `same_slide_exchange`, if they are read; `sides` the nuclei of the untouched slides on which
    the separation without a threshold is read.
    """

    val: dict
    rate: float
    weights: NDArray[np.float64]
    crops: pd.DataFrame
    units: pd.DataFrame
    members: pd.DataFrame
    nuclei: sbd.Nuclei | None
    groups: dict[str, nf.Groups]
    same_slide: tuple[pd.DataFrame, pd.DataFrame] | None
    sides: nf.Sides | None = None


def inputs_of(config: DictConfig, runs: list[arms.TrainingRun]) -> Inputs:
    val = ctab.split_inputs(config, "validation")
    test, n, groups, sides = rf.test_data(config), None, {}, None
    if "test" in config.kinds:
        n = sbd.radboud_nuclei(config, test)
        foci = nf.foci_of(n, test[0]["focus"], float(config.natural.alone_um))
        slide, n_slides = n.slide[n.y == 1], len(n.slide_ids)
        groups = nf.natural_groups(*foci, slide, n_slides)
        kinds = nf.slide_kinds(config, np.bincount(slide, minlength=n_slides))
        benign_slide = n.slide[n.negatives[nf.EPITHELIUM]]
        sides = nf.sides_of(config, kinds, slide, benign_slide)
    folder = ps.sweep_dir(config, "units")
    kinds = same_slide_kinds(config)
    same_slide = same_slide_tables(runs, kinds) if kinds else None
    return Inputs(
        val=val,
        rate=ctab.baseline_fpr(config, val)[0],
        weights=rf.resample_weights(config, *test),
        crops=ps.load_crops(config),
        units=pd.read_parquet(folder / "units.parquet"),
        members=pd.read_parquet(folder / "members.parquet"),
        nuclei=n,
        groups=groups,
        same_slide=same_slide,
        sides=sides,
    )


def models_of_cell(
    config: DictConfig, on: Inputs, runs: list[arms.TrainingRun]
) -> pd.DataFrame:
    """Per seed the thresholds and the separation on the validation slides."""
    rows = [
        model_row(config, on, validation_logits(config, on.val["data"], run), run.seed)
        for run in runs
    ]
    return pd.DataFrame(rows)


def model_row(config: DictConfig, on: Inputs, z: NDArray, seed: int) -> dict:
    """The thresholds and the separation of one model from its logits on the validation slides."""
    carcinoma = on.val["data"]["y"] == 1
    auroc = lp.auroc(z[carcinoma], z[on.val["g"]["benign_epi"]])
    row = {"seed": seed, "validation AUROC against benign epithelium": auroc}
    return row | dict(thresholds(config, z, on.val, on.rate))


class Logits(NamedTuple):
    """The logits of one model on what it is read on beside the validation slides.

    `pieces`: every crop of the exchange test (`transplant_heads.KEYS` and z_model).
    `same_slide`: the crops of `same_slide_exchange` (crop_id, gid, z_model), `untouched`: the
    nuclei of the test slides; each only if it is read (`Inputs`).
    """

    pieces: pd.DataFrame
    same_slide: pd.DataFrame | None = None
    untouched: NDArray[np.float64] | None = None


def logits_of(config: DictConfig, on: Inputs, run: arms.TrainingRun) -> Logits:
    """The stored predictions of one training run."""
    near, natural = None, None
    if on.same_slide is not None:
        near = same_slide_logits(run, same_slide_kinds(config))
        near = near.rename(columns={"z": "z_model"})
    if on.nuclei is not None:
        natural = untouched_logits(config, on.nuclei, run)
    pieces = piece_logits(config, run).rename(columns={"z": "z_model"})
    return Logits(pieces, near, natural)


def read_model(
    config: DictConfig,
    on: Inputs,
    run: arms.TrainingRun,
    threshold: dict[str, float],
) -> dict[str, tuple[pd.DataFrame | None, Readings]]:
    """Per threshold the recall by size and the readings of one training run (`read_logits`)."""
    return read_logits(config, on, logits_of(config, on, run), threshold)


def read_logits(
    config: DictConfig,
    on: Inputs,
    logits: Logits,
    threshold: dict[str, float],
    free: bool = True,
) -> dict[str, tuple[pd.DataFrame | None, Readings]]:
    """Per threshold the recall by size and the readings of one model.

    With the untouched slides also what is read without a threshold (`FREE`, no recall by size),
    unless the logits are calls that hold at their threshold only (`free`).
    """
    pieces, _ = ps.piece_table(config, logits.pieces, on.crops, on.units, on.members)
    if on.same_slide is not None:
        assert logits.same_slide is not None
        near = logits.same_slide
    if on.nuclei is not None:
        assert logits.untouched is not None
        natural = logits.untouched
        benign = natural[on.nuclei.negatives[nf.EPITHELIUM]]
        natural = natural[on.nuclei.y == 1]
    out = {}
    for where, t in threshold.items():
        recall, _, curves = ps.recall_tables(
            config, pieces, on.units, on.weights, {"model": t}
        )
        recall = recall[recall["nuclei_set"] == "piece"]
        read = readings(config, curves)
        read |= flip_readings(config, pieces, on.units, on.weights, t)
        if on.nuclei is not None:
            found = (natural >= t).astype(np.float64)
            read |= natural_readings(config, on.groups, found, on.weights)
            called = (benign >= t).astype(np.float64)
            read |= rate_readings(config, on.nuclei, called, on.weights)
        if on.same_slide is not None:
            units, crops = on.same_slide
            ms = sorted(int(m) for m in units["m"].unique())
            of_piece = nx.focus_recall(near, crops, t).drop(columns="nuclei")
            assert of_piece.notna().all(axis=None) and len(of_piece) == len(units)
            by_tissue = sse.size_curves(ms, of_piece, units, on.weights)
            read |= same_slide_readings(config, ms, by_tissue)
        out[where] = recall.drop(columns=["head", "nuclei_set"]), read
    if on.nuclei is not None and free:
        assert on.sides is not None
        apart = separation_readings(on.sides, natural, benign, on.weights)
        apart |= matched_readings(config, on.nuclei, natural, benign, on.weights)
        out[FREE] = None, apart
    return out


def mean_of_seeds(
    by_seed: dict[int, dict[str, dict[Cell, Readings]]],
) -> dict[str, dict[Cell, Readings]]:
    """Per threshold and cell the mean of the seeds' readings, value and resamples alike.

    A resample in which one seed has no recovery size has none in the mean.
    """
    seeds = list(by_seed.values())
    return {
        where: {
            cell: {
                key: np.mean([s[where][cell][key] for s in seeds], 0) for key in read
            }
            for cell, read in of_cell.items()
        }
        for where, of_cell in seeds[0].items()
    }


def contrasts_of(
    config: DictConfig, of_cell: dict[str, dict[Cell, Readings]]
) -> pd.DataFrame:
    """`contrast_table` at every threshold (and without one)."""
    tables = [
        contrast_table(config, read).assign(same_rate_on=where)
        for where, read in of_cell.items()
    ]
    return pd.concat(tables, ignore_index=True)


def analyze(
    config: DictConfig, cells: dict[Cell, dict[int, arms.TrainingRun]], out: Path
) -> None:
    """Writes the tables of all cells to `out`: models, recall, contrasts and rules.

    The contrasts of the cells (the means of their seeds) and those of every seed by itself.
    """
    seeds = seeds_of(config, cells)
    print(f"weights: {arms.weights_name(config)}; seeds: {seeds}", flush=True)
    on = inputs_of(config, [of[seed] for of in cells.values() for seed in seeds])
    models, recalls = [], []
    wheres = [STATED, NEGATIVE]
    of_seed: dict[int, dict[str, dict[Cell, Readings]]] = {seed: {} for seed in seeds}
    for (token, dilation), runs in cells.items():
        named = {"token": token, "dilation": dilation}
        model = models_of_cell(config, on, [runs[seed] for seed in seeds])
        models.append(model.assign(**named))
        for seed, threshold in zip(
            seeds, model[wheres].to_dict("records"), strict=True
        ):
            read = read_model(config, on, runs[seed], threshold)
            for where, (recall, readings_) in read.items():
                if recall is not None:
                    named_ = {**named, "seed": seed, "same_rate_on": where}
                    recalls.append(recall.assign(**named_))
                of_seed[seed].setdefault(where, {})[token, dilation] = readings_
        print(f"{token}, dilation {dilation}: read", flush=True)

    contrasts = contrasts_of(config, mean_of_seeds(of_seed))
    by_seed = pd.concat(
        [
            contrasts_of(config, read).assign(seed=seed)
            for seed, read in of_seed.items()
        ],
        ignore_index=True,
    )
    rules = rule_table(config, contrasts, by_seed)
    named_thresholds = {where: f"threshold, {where}" for where in wheres}
    table = pd.concat(models).rename(columns=named_thresholds)
    table.to_csv(out / "models.csv", index=False)
    pd.concat(recalls).to_csv(out / "recall_by_size.csv", index=False)
    contrasts.to_csv(out / "contrasts.csv", index=False)
    by_seed.to_csv(out / "contrasts_by_seed.csv", index=False)
    rules.to_csv(out / "rules.csv", index=False)
    read = predictions_read(config, cells, seeds)
    read.to_csv(out / "predictions_read.csv", index=False)
    negative = negative_slides(on.val, int(config.reach_by_token.min_benign))
    checks = {
        "weights": arms.weights_name(config),
        "seeds": seeds,
        "rate_on_benign_epithelium": on.rate,
        "validation_slides_without_carcinoma": int(negative.sum()),
    }
    (out / "checks.json").write_text(json.dumps(checks, indent=1))
    pd.set_option("display.width", 250)
    main = contrasts["quantity"].eq(SIZE) | contrasts["replaced"].eq(UNTOUCHED)
    print(contrasts[main].round(2).to_string(index=False))
    print(rules.round(2).to_string(index=False))


@with_cli_args(["+postprocessing=context_paper/reach_by_token"])
@hydra.main(
    config_path="../../configs", config_name="postprocessing", version_base=None
)
@autolog
def main(config: DictConfig, logger: MLFlowLogger) -> None:
    with results_folder(logger) as out:
        client, listed = MlflowClient(), list(tokens_of(config).values())
        with TemporaryDirectory() as tmp:
            runs = [
                arms.read_run(client, config, str(arm), str(run), Path(tmp))
                for arm in listed
                for run in config.arms[arm].runs
            ]
        print(arms.table(runs), flush=True)
        analyze(config, cells_of(config, runs), out)
        known = {r.run_id for r in runs} | ps.comparison_run_ids(config)
        known |= {i for r in runs for made in r.predictions.values() for i in made}
        check_private(out, run_ids=known | ct_mod.run_ids(config))


if __name__ == "__main__":
    main()
