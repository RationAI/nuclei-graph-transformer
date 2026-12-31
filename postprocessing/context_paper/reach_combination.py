r"""The models of both reaches of one token read together: what could a second view gain?

A model with the long reach separates carcinoma better from the benign epithelium of slides
without carcinoma and loses inside a slide and on small carcinoma (`reach_by_token`). A model
with a near and a far view is the common design against such a cost. Before one is trained, the
stored models of the short and of the long reach of one token are read together in three ways:

- Combined per nucleus (`reach_combination.combinations`): a weighted mean of the logits, the
  higher or the lower of the two, and the long reach kept within a bound of the short reach
  (short + clip(long - short, -bound, bound)). A combination is read as `model_pairs` reads a
  model, with its own thresholds from the validation slides. Of the weighted means and of the
  bounds one member each is chosen on the validation slides (`chosen_member`), and the stated
  rules are read for that member only.
- A perfect choice between the calls of the two models at their own thresholds (`choice`): a
  carcinoma nucleus is found if either model finds it, benign epithelium is called only if
  both call it. No rule that takes one of the two calls per nucleus does better at these
  thresholds. Against one of its two models it shows what the other alone gets right.
- What the calls of the long reach change in place of those of the short reach, by how far the
  score of the short reach lies from its threshold (`by_confidence`).

The stored logits of two trainings need not lie on one scale, and a mean, a bound and a
margin in logits presume that they do. So the logits of every training are first fitted to
the labels of its validation nuclei (`calibrated`); a training by itself is read from its
stored logits, which the fit does not reorder.

The control of all three is a second training of the SAME reach in place of the other reach:
two trainings together are better than one whatever their reach, and by how much depends on
the rule that joins them. So every combination is read against its own rule applied to two
trainings of the short reach (`reference_name`), the choice between both reaches against the
choice between two trainings, and the long reach in place of the short reach against another
training of the short reach in its place.

A combination, a choice and a control join the seed with the next of the named seeds, so each
joins two different trainings. A pair against the second of the two models is therefore exact
in the mean over the seeds and not seed by seed.

None of this is a model whose two views are trained together. Such a model can form what
neither stored model holds, and no outcome here speaks about it.

    python -m postprocessing.context_paper.reach_combination
"""

import json
import time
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
from omegaconf import DictConfig, OmegaConf
from rationai.mlkit import autolog, with_cli_args
from rationai.mlkit.lightning.loggers import MLFlowLogger

import postprocessing.context_paper.arm_predictions as arms
import postprocessing.context_paper.late_fusion as lf
import postprocessing.context_paper.model_pairs as pairs_mod
import postprocessing.context_paper.natural_foci as nf
import postprocessing.context_paper.piece_size_sweep as ps
import postprocessing.context_paper.reach_by_token as rbt
import postprocessing.context_paper.transplant_heads as th_mod
import postprocessing.transplants.context_transplant as ct_mod
from postprocessing.common import results_folder
from postprocessing.privacy import check_private


WEIGHT, BOUND = "the weighted mean", "the bounded correction"  # one member is chosen
SAME_REACH = "with another training in place of the long reach"  # the control of a rule
BOTH = "both reaches"
FAR, AGAIN = "the long reach", "another training"  # in place of the short reach
CHANGE, BACK, ADDED = "change by the other model", "calls taken back", "calls added"
SHARE = "share of all taken back"
OfSeed = dict[int, dict[str, dict[str, rbt.Readings]]]  # seed, threshold, model


class Scores(NamedTuple):
    """The logits of one model: validation nuclei, the read nuclei of the crops, test nuclei."""

    validation: NDArray[np.float64]
    pieces: NDArray[np.float64]  # in the order of the keys of the first model
    untouched: NDArray[np.float64]


def trained_name(token: str, dilation: int) -> str:
    return f"{token}, dilation {dilation}"


def control_name(token: str, dilation: int) -> str:
    return f"{token}, dilation {dilation}, two trainings"


def combination_name(token: str, label: str) -> str:
    return f"{token}, {label}"


def reference_name(config: DictConfig, token: str, combination: DictConfig) -> str:
    """The control of a combination: its rule applied to two trainings of the short reach.

    The mean of two trainings is the control of the reach itself (`control_name`).
    """
    short = int(config.reach_by_token.dilations[0])
    if family(combination) == WEIGHT and float(combination.short) == 0.5:
        return control_name(token, short)
    return f"{combination_name(token, str(combination.label))}, {SAME_REACH}"


def references(config: DictConfig) -> dict[str, str]:
    """Every combination of every token: its control."""
    return {
        combination_name(token, str(c.label)): reference_name(config, token, c)
        for token in rbt.tokens_of(config)
        for c in config.reach_combination.combinations
    }


def two_trainings(dilation: int) -> str:
    return f"two trainings, dilation {dilation}"


def choice_name(token: str, of: str) -> str:
    """`of`: `BOTH`, or `two_trainings` of one reach."""
    return f"{token}, a perfect choice between {of}"


def in_place_name(token: str, other: str) -> str:
    """`other`: `FAR` or `AGAIN`."""
    return f"{token}, {other} in place of the short reach"


def family(combination: DictConfig) -> str | None:
    """The family of which one member is chosen on the validation slides; none for a rule."""
    given = [k for k in ("short", "rule", "bound") if combination.get(k) is not None]
    assert len(given) == 1, combination
    return {"short": WEIGHT, "bound": BOUND, "rule": None}[given[0]]


def families(config: DictConfig) -> dict[str, list[str]]:
    """Per family the labels of its members, from the least to the most of the long reach."""
    members: dict[str, list[tuple[float, str]]] = {WEIGHT: [], BOUND: []}
    for c in config.reach_combination.combinations:
        if family(c) == WEIGHT:
            members[WEIGHT].append((-float(c.short), str(c.label)))
        elif family(c) == BOUND:
            members[BOUND].append((float(c.bound), str(c.label)))
    return {kind: [label for _, label in sorted(of)] for kind, of in members.items()}


def combined(short: NDArray, long: NDArray, combination: DictConfig) -> NDArray:
    """The logits of a combination.

    `short`: the weight of the short reach in the mean; `rule`: the higher or the lower of
    the two; `bound`: the short reach plus what the long reach differs from it, by no more than
    the bound either way.
    """
    kind = family(combination)
    if kind is None:
        rule = {"higher": np.maximum, "lower": np.minimum}[str(combination.rule)]
        return rule(short, long)
    if kind == BOUND:
        bound = float(combination.bound)
        assert bound > 0, combination
        return short + np.clip(long - short, -bound, bound)
    weight = float(combination.short)
    assert 0 < weight < 1, combination
    return weight * short + (1 - weight) * long


def calibrated(val: dict, scores: Scores) -> tuple[Scores, float, float]:
    """The logits of one model on the scale of its validation labels: scores, slope, offset.

    A logistic fit of carcinoma against benign epithelium on the validation nuclei, both
    weighing alike (`late_fusion.fit`), applied to all of its logits.
    """
    carcinoma, benign = val["data"]["y"] == 1, val["g"]["benign_epi"]
    use = carcinoma | benign
    z, y = scores.validation[use, None], carcinoma[use].astype(np.float64)
    slope, offset = (float(b) for b in lf.fit(z, y))
    assert slope > 0, "the logits do not rise with the label"
    return Scores(*(slope * x + offset for x in scores)), slope, offset


def join(a: Scores, b: Scores, combination: DictConfig) -> Scores:
    return Scores(*(combined(x, y, combination) for x, y in zip(a, b, strict=True)))


def choice(
    a: NDArray[np.bool_], b: NDArray[np.bool_], carcinoma: NDArray[np.bool_]
) -> NDArray[np.float64]:
    """A perfect choice between the calls of two models, as logits that are read at 0.

    A carcinoma nucleus is found if either model finds it; any other nucleus is called only if
    both call it.
    """
    return np.where(carcinoma, a | b, a & b) - 0.5


# --------------------------------------------------------------------------
# The member of a family that is chosen on the validation slides
# --------------------------------------------------------------------------


def validation_sides(config: DictConfig, val: dict) -> nf.Sides:
    """The validation slides on which the separation inside a slide is read."""
    y, slide = val["data"]["y"], val["data"]["slide"].astype(np.int64)
    total = np.bincount(slide[y == 1], minlength=len(val["data"]["slides"]))
    kinds = nf.slide_kinds(config, total)
    return nf.sides_of(config, kinds, slide[y == 1], slide[val["g"]["benign_epi"]])


def inside_a_slide(
    sides: nf.Sides, kind: str, carcinoma: NDArray, benign: NDArray
) -> float:
    """AUROC of carcinoma against the benign epithelium of its own slide, every slide once.

    As `natural_foci.separation` reads it on the test slides, without resamples.
    """
    z, place = carcinoma[sides.carcinoma[kind]], sides.place[kind]
    ends = np.r_[0, np.cumsum(np.bincount(place, minlength=len(sides.slides[kind])))]
    values = []
    for s, (lo, hi) in zip(sides.slides[kind], pairwise(ends), strict=True):
        own = np.sort(benign[sides.benign[sides.start[s] : sides.start[s + 1]]])
        values.append(nf.share_below(own, z[lo:hi]).mean())
    return float(np.mean(values))


def chosen_member(members: list[str], loss: dict[str, float], allowed: float) -> str:
    """The member with the most of the long reach whose loss and that of all before it is allowed.

    `members` from the least to the most of the long reach; the first if its own loss is not
    allowed.
    """
    kept = members[0]
    for label in members:
        if loss[label] > allowed:
            break
        kept = label
    return kept


def chosen_table(
    config: DictConfig, token: str, inside: dict[str, list[float]]
) -> pd.DataFrame:
    """Per family and member the loss inside the validation slides and which member is chosen.

    `inside`: per model the validation AUROC inside a slide of every seed. The loss of a member
    is that against its control (`reference_name`); allowed is the stated part of the loss of
    two trainings of the long reach against two of the short reach, and no loss where the long
    reach has none.
    """
    cfg, control = config.reach_combination, references(config)
    short, long = (int(d) for d in config.reach_by_token.dilations)
    near = float(np.mean(inside[control_name(token, short)]))
    far = float(np.mean(inside[control_name(token, long)]))
    allowed = float(cfg.chosen.part_of_loss) * max(near - far, 0.0)
    rows = []
    for kind, members in families(config).items():
        labels = [combination_name(token, m) for m in members]
        own = {label: float(np.mean(inside[label])) for label in labels}
        loss = {
            label: float(np.mean(inside[control[label]])) - own[label]
            for label in labels
        }
        kept = chosen_member(labels, loss, allowed)
        rows += [
            {
                "token": token,
                "family": kind,
                "model": label,
                "validation_auroc_inside_a_slide": own[label],
                "loss": loss[label],
                "allowed": allowed,
                "loss_of_the_long_reach": near - far,
                "chosen": label == kept,
            }
            for label in labels
        ]
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# The calls of another model by the confidence of the short reach
# --------------------------------------------------------------------------


def margin_bins(config: DictConfig) -> tuple[NDArray[np.float64], list[str]]:
    """The edges of the local margin (logits above the local threshold) and its bins in words."""
    ends = sorted(float(m) for m in config.reach_combination.margins)
    assert ends and ends[0] > 0, ends
    edges = np.array([-e for e in reversed(ends)] + [0.0] + ends)
    names = [f"below {edges[0]:g}"]
    names += [f"{lo:g} to {hi:g}" for lo, hi in pairwise(edges)]
    return edges, [*names, f"{edges[-1]:g} or more"]


def back_name(end: float) -> str:
    return f"{BACK}, local margin below {end:g}"


def once(
    x: NDArray,
    member: NDArray,
    groups: int,
    use: NDArray,
    slide: NDArray,
    weights: NDArray,
) -> NDArray[np.float64]:
    """The mean of `x` in every group of nuclei, then over the groups in use, each once."""
    return nf.over_slides(nf.per_group(x, member, groups)[use], slide, weights)


def by_confidence(
    config: DictConfig,
    on: rbt.Inputs,
    local: NDArray,
    other: NDArray,
    t_local: float,
    t_other: float,
) -> rbt.Readings:
    """What the calls of another model change, by how sure the local model is of a nucleus.

    `local`, `other`: the logits of the two models on the untouched test nuclei, each called at
    its own threshold. The margin of a nucleus is its local logit minus the local threshold.
    Per population (the small carcinoma of `natural_readings`, the benign epithelium of the
    slides without and with carcinoma) and per bin of the margin: the share of the population
    in the bin, and what the bin adds to the recall or to the rate of the population when the
    other model's calls replace the local ones; the bins add up to the whole change. The calls
    that the other model takes back (margin of 0 or more) and those that it adds are also
    summed, the former also below each stated margin: a bound on what the other model may
    change keeps a call whose margin exceeds it. Every slide or focus counts once.
    """
    n, W = on.nuclei, on.weights
    assert n is not None
    edges, names = margin_bins(config)
    margin = local - t_local
    change = (other >= t_other).astype(np.float64) - (margin >= 0)
    place = np.digitize(margin, edges)
    lo, hi = (float(e) for e in config.natural.nuclei)
    carcinoma, benign = n.y == 1, n.negatives[nf.EPITHELIUM]
    slides = W.shape[1]
    # per population: its nuclei, their groups, the groups in use and the slide of each of those
    populations: dict[str, tuple[NDArray, NDArray, int, NDArray, NDArray]] = {}
    for kind, g in on.groups.items():
        use = (g.nuclei >= lo) & (g.nuclei < hi)
        of_kind = carcinoma, g.member, len(g.nuclei), use, g.slide[use]
        populations[f"carcinoma, {kind}"] = of_kind
    for where, chosen in rbt.benign_slides(config, n, slides).items():
        populations[where] = benign, n.slide[benign], slides, chosen, chosen
    out: rbt.Readings = {}
    for population, (mask, member, groups, use, slide) in populations.items():
        mean = partial(
            once, member=member, groups=groups, use=use, slide=slide, weights=W
        )
        c, m, p = change[mask], margin[mask], place[mask]
        for i, name in enumerate(names):
            inside = (p == i).astype(np.float64)
            out[f"share with a local margin {name}", population] = mean(inside)
            out[f"{CHANGE}, local margin {name}", population] = mean(c * inside)
        out[CHANGE, population] = mean(c)
        out[ADDED, population] = mean(np.maximum(c, 0))
        back = np.minimum(c, 0)
        out[BACK, population] = mean(back)
        for end in edges[edges > 0]:
            out[back_name(end), population] = mean(back * (m < end))
    return out


def confidence_table(
    config: DictConfig, of_model: dict[str, dict[str, rbt.Readings]]
) -> pd.DataFrame:
    """`by_confidence` per model, and the long reach against another training per token.

    Beside the differences the share of all calls that the long reach takes back beyond
    another training whose local margin lies below each stated margin (`SHARE`).
    """
    level, tables = float(config.rf.ci_level), []
    edges, _ = margin_bins(config)
    pairs = [
        (in_place_name(token, FAR), in_place_name(token, AGAIN))
        for token in rbt.tokens_of(config)
    ]
    for where, read in of_model.items():
        rows = []
        for far, again in pairs:
            for quantity, population in read[far]:
                if quantity != BACK:
                    continue
                total = read[far][BACK, population] - read[again][BACK, population]
                for end in edges[edges > 0]:
                    name = back_name(end)
                    within = read[far][name, population] - read[again][name, population]
                    with np.errstate(invalid="ignore", divide="ignore"):
                        share = np.where(total != 0, within / total, np.nan)
                    row = {
                        "quantity": name,
                        "replaced": population,
                        "contrast": pairs_mod.PAIR,
                        "of": pairs_mod.pair_name(far, again),
                        "scale": SHARE,
                    }
                    rows.append(row | rbt.interval_row(share, level) | {"bound": ""})
        table = pairs_mod.pair_table(config, read, pairs)
        table = pd.concat([table, pd.DataFrame(rows)], ignore_index=True)
        tables.append(table.assign(same_rate_on=where))
    table = pd.concat(tables, ignore_index=True).drop(columns="bound")
    return table.rename(columns={"replaced": "population"})


# --------------------------------------------------------------------------
# Pairs and rules
# --------------------------------------------------------------------------


def pairs_named(
    config: DictConfig, chosen: dict[tuple[str, str], str] | None = None
) -> list[tuple[str, str]]:
    """(model, reference): what a combination, a choice and a control are read against.

    A combination against its control and against two trainings of the long reach, two
    trainings of the long reach against two of the short reach, every control against one
    training; the choice between both reaches against the choice between two trainings of
    either reach and against one training of each reach (what the other reach alone gets
    right), a choice between two trainings against one of them; and the chosen bound against
    the chosen weight (`chosen`: (token, family) to the model).
    """
    cfg, pairs, control = config.reach_combination, [], references(config)
    short, long = (int(d) for d in config.reach_by_token.dilations)
    for token in rbt.tokens_of(config):
        near, far = control_name(token, short), control_name(token, long)
        pairs += [(far, near)]
        pairs += [
            (control_name(token, d), trained_name(token, d)) for d in (short, long)
        ]
        for combination in cfg.combinations:
            label = combination_name(token, str(combination.label))
            pairs += [(label, control[label]), (label, far)]
            if control[label] != near:
                pairs += [(control[label], trained_name(token, short))]
        both = choice_name(token, BOTH)
        pairs += [(both, trained_name(token, d)) for d in (short, long)]
        for d in (short, long):
            again = choice_name(token, two_trainings(d))
            pairs += [(both, again), (again, trained_name(token, d))]
        if chosen is not None:
            pairs += [(chosen[token, BOUND], chosen[token, WEIGHT])]
    assert len(set(pairs)) == len(pairs), "a combination is named twice"
    return pairs


def pairs_at(
    config: DictConfig,
    of_model: dict[str, dict[str, rbt.Readings]],
    listed: list[tuple[str, str]],
) -> pd.DataFrame:
    """`model_pairs.pair_table` at every threshold, for the pairs whose models are read at it.

    A choice exists at a threshold only, so its pairs are not read without one.
    """
    tables = []
    for where, read in of_model.items():
        known = [(m, r) for m, r in listed if m in read and r in read]
        table = pairs_mod.pair_table(config, read, known)
        tables.append(table.assign(same_rate_on=where))
    return pd.concat(tables, ignore_index=True)


def room_rules(
    config: DictConfig, chosen: dict[tuple[str, str], str]
) -> list[tuple[str, DictConfig]]:
    """(threshold, rule) of `reach_combination.room` for every token and candidate.

    The candidates are the chosen member of each family and the combinations by a rule, each
    against its control (`reference_name`) within the token's bounds. Two trainings of the
    long reach are read against two of the short reach: above 0 for a gain, below for a loss.
    """
    cfg, out, control = config.reach_combination, [], references(config)
    short, long = (int(d) for d in config.reach_by_token.dilations)
    for token in rbt.tokens_of(config):
        near, far = control_name(token, short), control_name(token, long)
        candidates = [
            (f"{kind} chosen on the validation slides", chosen[token, kind])
            for kind in (WEIGHT, BOUND)
        ]
        candidates += [
            (str(c.label), combination_name(token, str(c.label)))
            for c in cfg.combinations
            if family(c) is None
        ]
        for spec in cfg.room:
            base = {
                "quantity": str(spec.quantity),
                "replaced": rbt.UNTOUCHED,
                "contrast": pairs_mod.PAIR,
                "scale": "difference",
            }
            gain = bool(spec.gain)
            rule = {
                "rule": f"{token}, two trainings of the long reach: "
                + ("a gain" if gain else "a loss"),
                "of": pairs_mod.pair_name(far, near),
                "inside": [0.0, np.inf] if gain else [-np.inf, 0.0],
            }
            out.append((str(spec.same_rate_on), OmegaConf.create(base | rule)))
            for name, model in candidates:
                rule = {
                    "rule": f"{token}, {name}: {spec.rule}",
                    "of": pairs_mod.pair_name(model, control[model]),
                    "inside": [float(b) for b in spec.inside[token]],
                }
                out.append((str(spec.same_rate_on), OmegaConf.create(base | rule)))
    return out


def rule_tables(
    config: DictConfig,
    pairs: pd.DataFrame,
    by_seed: pd.DataFrame,
    chosen: dict[tuple[str, str], str],
) -> pd.DataFrame:
    """The stated rules of the choices at every threshold, and those of `room_rules`."""
    tables = [rbt.rule_table(config, pairs, by_seed)]
    for where, rule in room_rules(config, chosen):
        at, at_seed = pairs["same_rate_on"] == where, by_seed["same_rate_on"] == where
        tables.append(rbt.rule_table(config, pairs[at], by_seed[at_seed], [rule]))
    return pd.concat(tables, ignore_index=True)


# --------------------------------------------------------------------------


class Stored:
    """The stored logits of the arms' runs, the pieces of every run in the order of the first.

    `keys`: the read nuclei of the crops of the exchange test, known after the first run.
    """

    def __init__(
        self,
        config: DictConfig,
        on: rbt.Inputs,
        cells: dict[rbt.Cell, dict[int, arms.TrainingRun]],
    ) -> None:
        self.config, self.on, self.cells = config, on, cells
        self.keys: pd.DataFrame | None = None

    def __call__(self, token: str, dilation: int, seed: int) -> Scores:
        run = self.cells[token, dilation][seed]
        logits = rbt.logits_of(self.config, self.on, run)
        assert logits.untouched is not None, "the untouched slides are read"
        if self.keys is None:
            self.keys = logits.pieces[th_mod.KEYS].reset_index(drop=True)
        z = self.keys.merge(logits.pieces, on=th_mod.KEYS, how="left", validate="1:1")
        assert z["z_model"].notna().all() and len(logits.pieces) == len(self.keys)
        validation = rbt.validation_logits(self.config, self.on.val["data"], run)
        return Scores(
            validation.astype(np.float64),
            z["z_model"].to_numpy(np.float64),
            logits.untouched,
        )


def tables(
    config: DictConfig, on: rbt.Inputs, seeds: list[int], source: Stored
) -> tuple[pairs_mod.ModelsRead, dict[str, pd.DataFrame], dict[str, str]]:
    """Every model read from the logits of `source`: the models, the tables by name, the chosen.

    Token by token: the trainings from their stored logits, then per seed from the calibrated
    logits the controls, the combinations with their controls, the choices and the calls by
    the local margin, each of the seed with the next one.
    """
    cfg, control = config.reach_combination, references(config)
    assert on.nuclei is not None, "the untouched slides are read"
    read = pairs_mod.ModelsRead(config, on, seeds)
    short, long = (int(d) for d in config.reach_by_token.dilations)
    half = OmegaConf.create({"short": 0.5})
    wheres = (rbt.STATED, rbt.NEGATIVE)
    sides, kind = validation_sides(config, on.val), str(cfg.chosen.kind)
    y_val, benign_val = on.val["data"]["y"] == 1, on.val["g"]["benign_epi"]
    carcinoma = on.nuclei.y == 1
    confidence: OfSeed = {seed: {where: {} for where in wheres} for seed in seeds}
    inside: dict[str, list[float]] = {}
    chosen: dict[tuple[str, str], str] = {}
    chosen_rows, scales, started = [], [], time.monotonic()

    def add(label: str, seed: int, scores: Scores) -> None:
        assert source.keys is not None
        pieces = source.keys.assign(z_model=scores.pieces)
        logits = rbt.Logits(pieces, None, scores.untouched)
        read.add(label, seed, scores.validation, logits)
        z = scores.validation
        auroc = inside_a_slide(sides, kind, z[y_val], z[benign_val])
        inside.setdefault(label, []).append(auroc)

    for token in rbt.tokens_of(config):
        raw: dict[tuple[int, int], Scores] = {}
        of: dict[tuple[int, int], Scores] = {}
        at: dict[tuple[int, int], dict[str, float]] = {}  # calibrated thresholds
        for dilation in (short, long):
            for seed in seeds:
                label = trained_name(token, dilation)
                raw[dilation, seed] = source(token, dilation, seed)
                add(label, seed, raw[dilation, seed])
                fit = calibrated(on.val, raw[dilation, seed])
                of[dilation, seed], slope, offset = fit
                stored = read.thresholds[label, seed]
                at[dilation, seed] = {w: slope * stored[w] + offset for w in wheres}
                row = {"model": label, "seed": seed, "slope": slope, "offset": offset}
                scales.append(row)
        assert source.keys is not None
        keys, of_piece = source.keys, source.keys["role"].to_numpy() == 1
        for i, seed in enumerate(seeds):
            other = seeds[(i + 1) % len(seeds)]
            for dilation in (short, long):
                both = join(of[dilation, seed], of[dilation, other], half)
                add(control_name(token, dilation), seed, both)
            for combination in cfg.combinations:
                label = combination_name(token, str(combination.label))
                add(label, seed, join(of[short, seed], of[long, other], combination))
                if control[label] != control_name(token, short):
                    again = join(of[short, seed], of[short, other], combination)
                    add(control[label], seed, again)
            joined = {
                BOTH: ((short, seed), (long, other)),
                two_trainings(short): ((short, seed), (short, other)),
                two_trainings(long): ((long, seed), (long, other)),
            }
            for name, (a, b) in joined.items():
                calls = {}
                for where in wheres:  # the calls of a training, from its stored logits
                    t_a = read.thresholds[trained_name(token, a[0]), a[1]][where]
                    t_b = read.thresholds[trained_name(token, b[0]), b[1]][where]
                    pieces = choice(
                        raw[a].pieces >= t_a, raw[b].pieces >= t_b, of_piece
                    )
                    untouched = choice(
                        raw[a].untouched >= t_a, raw[b].untouched >= t_b, carcinoma
                    )
                    calls[where] = rbt.Logits(
                        keys.assign(z_model=pieces), None, untouched
                    )
                read.add_calls(choice_name(token, name), seed, calls)
            local = of[short, seed].untouched
            for where in wheres:
                for name, b in ((FAR, (long, other)), (AGAIN, (short, other))):
                    confidence[seed][where][in_place_name(token, name)] = by_confidence(
                        config,
                        on,
                        local,
                        of[b].untouched,
                        at[short, seed][where],
                        at[b][where],
                    )
            minutes = (time.monotonic() - started) / 60
            print(f"{token}, seed {seed}: read after {minutes:.0f} min", flush=True)
        table = chosen_table(config, token, inside)
        chosen_rows.append(table)
        for row in table[table["chosen"]].to_dict("records"):
            chosen[token, row["family"]] = row["model"]

    listed = pairs_named(config, chosen)
    pairs = pairs_at(config, read.mean(), listed)
    by_seed = pd.concat(
        [
            pairs_at(config, of, listed).assign(seed=seed)
            for seed, of in read.of_seed.items()
        ],
        ignore_index=True,
    )
    by_margin = confidence_table(config, rbt.mean_of_seeds(confidence))  # type: ignore[arg-type]
    named = {
        "pairs": pairs,
        "pairs_by_seed": by_seed,
        "rules": rule_tables(config, pairs, by_seed, chosen),
        "chosen": pd.concat(chosen_rows, ignore_index=True),
        "calibration": pd.DataFrame(scales),
        "by_confidence": by_margin,
    }
    kept = {f"{token}, {family}": model for (token, family), model in chosen.items()}
    return read, named, kept


def analyze(
    config: DictConfig, cells: dict[rbt.Cell, dict[int, arms.TrainingRun]], out: Path
) -> None:
    """Writes the tables of all models to `out`: models, recall, pairs, rules, confidence."""
    assert not rbt.same_slide_kinds(config), "the crops of the own slide are not read"
    seeds = rbt.seeds_of(config, cells)
    assert len(seeds) >= 2, "a combination joins two trainings"
    print(f"weights: {arms.weights_name(config)}; seeds: {seeds}", flush=True)
    on = rbt.inputs_of(config, [of[seed] for of in cells.values() for seed in seeds])
    read, named, kept = tables(config, on, seeds, Stored(config, on, cells))
    read.write(out)
    for name, table in named.items():
        table.to_csv(out / f"{name}.csv", index=False)
    rbt.predictions_read(config, cells, seeds).to_csv(
        out / "predictions_read.csv", index=False
    )
    checks = {
        "weights": arms.weights_name(config),
        "seeds": seeds,
        "rate_on_benign_epithelium": on.rate,
        "chosen": kept,
    }
    (out / "checks.json").write_text(json.dumps(checks, indent=1))
    pd.set_option("display.width", 250)
    print(named["chosen"].round(4).to_string(index=False))
    shown = ["rule", "same_rate_on", "value", "lo", "hi", "inside", "over_seeds"]
    print(named["rules"][shown].round(3).to_string(index=False))


@with_cli_args(["+postprocessing=context_paper/reach_combination"])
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
