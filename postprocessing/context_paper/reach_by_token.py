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
tumour of their crop, where the two reaches can be compared in tissue of the own slide. The
expectations stated beforehand are read as rules (`reach_by_token.rules`).

The predictions are those of `arm_predictions`, found on MLflow as the child runs of the arms'
training runs. A cell is the mean logit of its seeds, the same seeds in every cell. It is read at
two thresholds from its validation slides: the proposed model's rate on benign epithelium, as
the exchange test reads all models, and one rate on the slides without carcinoma.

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
SIZE, RELATIVE = sse.SIZE, sse.RELATIVE
REACH, TOKEN, BOTH = "reach", "token", "interaction"
UNTOUCHED = "nothing"  # replaced on the untouched slides
FREE = "no threshold"  # in place of the slides that a threshold's rate is read on


# --------------------------------------------------------------------------
# Predictions
# --------------------------------------------------------------------------


def predicted(run: arms.TrainingRun, kind: str) -> str | None:
    """The finished run that holds these predictions of a training run, if there is one."""
    return next((i for i, s in run.predictions[kind].items() if s == "FINISHED"), None)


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
        if cell in cells and all(predicted(r, str(kind)) for kind in config.kinds):
            cells[cell][r.seed] = r
    return cells


def seeds_of(cells: dict[Cell, dict[int, arms.TrainingRun]]) -> list[int]:
    """The seeds that every cell has: a mean over more seeds is a better model."""
    seeds = sorted(set.intersection(*(set(of) for of in cells.values())))
    have = {f"{t}, dilation {d}": sorted(of) for (t, d), of in cells.items()}
    assert seeds, f"no seed is predicted in every cell: {have}"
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

    Those without the slide's other carcinoma only beside those with it, which they are
    compared with.
    """
    kinds = [k for k in arms.SAME_SLIDE if k in config.kinds]
    assert kinds in ([], ["same_slide"], list(arms.SAME_SLIDE)), kinds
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


def mean_logit(of_seed: list[pd.DataFrame], keys: list[str]) -> pd.DataFrame:
    """The keys of the seeds' tables with the mean of their column z (z_model)."""
    out = of_seed[0]
    for i, z in enumerate(of_seed[1:], 1):
        out = out.merge(z.rename(columns={"z": f"z{i}"}), on=keys, validate="1:1")
        assert len(out) == len(z)
    z = out.drop(columns=keys).to_numpy(np.float64)
    return out[keys].assign(z_model=z.mean(1))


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


def readings(config: DictConfig, curves: dict) -> Readings:
    """What is read of one model, with everything replaced and per radius: value, resamples.

    From the recall curves of `piece_size_sweep.recall_tables` in benign tissue.
    """
    ms = ps.sizes(config)

    def curve(condition: str, radius: float) -> NDArray:
        recall, resampled = curves["model", "piece", condition, radius]
        return np.vstack([recall, resampled])

    own, out = curve("none", 0.0), {}
    at = {ps.radius_label(config, R): curve("T2", R) for R in ps.radii(config)}
    for label, recall in at.items():
        out[SIZE, label] = recovery_sizes(config, ms, recall)
        out[RELATIVE, label] = recovery_sizes(config, ms, recall / own)
        out |= {(f"recall at {m}", label): recall[:, i] for i, m in enumerate(ms)}
    near, far = list(at)[-2:]
    for i, m in enumerate(ms):
        change = at[far][:, i] - at[near][:, i]
        out[f"recall at {m}", f"{far} minus {near}"] = change
    return out


def same_slide_readings(
    config: DictConfig, ms: list[int], curves: dict[str, NDArray]
) -> Readings:
    """As `readings`, of the pieces in tissue of their own slide and of another slide.

    `curves`: per tissue the recall at the sizes `ms`. The own slide's tissue minus the other's
    is what the other slide costs, also as a mean over `mean_sizes`; a tissue without the
    slide's other carcinoma minus the same tissue with it is what that tumour in view adds.
    """
    of_mean = [ms.index(int(m)) for m in config.same_slide.mean_sizes]
    mean = f"mean recall of {ms[of_mean[0]]} to {ms[of_mean[-1]]}"
    out = {(SIZE, t): recovery_sizes(config, ms, r) for t, r in curves.items()}
    pairs = nx.tissue_pairs(list(curves))
    pairs += [(f"{t}, {nx.ALONE}", t) for t in curves if f"{t}, {nx.ALONE}" in curves]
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


def separation_name(of: str, against: str) -> str:
    where = against if against == nf.SAME_SLIDE else f"slides with {against}"
    return f"AUROC, slides with {of}, against benign epithelium of {where}"


def separation_readings(
    sides: nf.Sides, carcinoma: NDArray, benign: NDArray, W: NDArray
) -> Readings:
    """How well carcinoma is told from benign epithelium on untouched slides without a threshold.

    Inside a slide and between slides, every slide counting once (`natural_foci.separation`).
    """
    reading = nf.Reading(carcinoma, benign, np.nan, np.nan)
    of_pair = nf.separation(sides, reading, W)
    return {(separation_name(*pair), UNTOUCHED): x for pair, x in of_pair.items()}


def interval_row(x: NDArray, level: float) -> dict[str, float]:
    """The value and its interval over the resamples in which it exists."""
    exists = x[1:][np.isfinite(x[1:])]
    lo, hi = ps.crossing_interval(exists, level) if len(exists) else (np.nan, np.nan)
    resolved = len(exists) / (len(x) - 1)
    return {"value": float(x[0]), "lo": lo, "hi": hi, "resolved": resolved}


def contrast_table(config: DictConfig, of_cell: dict[Cell, Readings]) -> pd.DataFrame:
    """Every reading per cell, and what the reach, the token and both together change.

    The second token against the first, the last dilation against the first; `scale` tells a
    difference from a ratio (recovery sizes only). With one token: what the reach changes.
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
            row = {**base, "contrast": "", "of": of, "scale": ""}
            rows.append(row | interval_row(v, level))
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
                rows.append(row | interval_row(v, level))
    return pd.DataFrame(rows)


def outcome(lo: float, hi: float, inside: tuple[float, float]) -> str:
    """Whether an expectation holds: the whole interval lies inside its bounds, or outside."""
    low, high = inside
    if lo > low and hi < high:
        return "holds"
    return "fails" if hi < low or lo > high else "undecided"


def rule_table(config: DictConfig, contrasts: pd.DataFrame) -> pd.DataFrame:
    """The stated expectations with what was read, for every threshold and every contrast.

    A rule with a `kind` is left out if these predictions are not read (`kinds`); one with
    `of` is read for that row of its contrast only (a token, or a dilation).
    """
    rows = []
    for rule in config.reach_by_token.rules:
        if rule.get("kind") not in (None, *config.kinds):
            continue
        keys = ("quantity", "replaced", "contrast", "scale")
        chosen = contrasts[
            (contrasts[list(keys)] == [rule[k] for k in keys]).all(axis=1)
        ]
        if rule.get("of") is not None:
            chosen = chosen[chosen["of"] == rule.of]
        assert len(chosen), rule
        inside = tuple(float(b) for b in rule.inside)
        for r in chosen.to_dict("records"):
            read = outcome(r["lo"], r["hi"], inside)
            rows.append({"rule": rule.rule, **r, "inside": list(inside), "read": read})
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
    rows = []
    for run in runs:
        z = validation_logits(config, on.val["data"], run)
        carcinoma = on.val["data"]["y"] == 1
        auroc = lp.auroc(z[carcinoma], z[on.val["g"]["benign_epi"]])
        row = {"seed": run.seed, "validation AUROC against benign epithelium": auroc}
        rows.append(row | dict(thresholds(config, z, on.val, on.rate)))
    return pd.DataFrame(rows)


def read_cell(
    config: DictConfig,
    on: Inputs,
    runs: list[arms.TrainingRun],
    threshold: dict[str, float],
) -> dict[str, tuple[pd.DataFrame | None, Readings]]:
    """Per threshold the recall by size and the readings of the mean logit of the runs.

    With the untouched slides also what is read without a threshold (`FREE`, no recall by size).
    """
    mean = mean_logit([piece_logits(config, run) for run in runs], th_mod.KEYS)
    pieces, _ = ps.piece_table(config, mean, on.crops, on.units, on.members)
    if on.same_slide is not None:
        kinds = same_slide_kinds(config)
        near = [same_slide_logits(run, kinds) for run in runs]
        near = mean_logit(near, ["crop_id", "gid"])
    if on.nuclei is not None:
        natural = [untouched_logits(config, on.nuclei, run) for run in runs]
        natural = np.mean(natural, axis=0)
        benign = natural[on.nuclei.negatives[nf.EPITHELIUM]]
        natural = natural[on.nuclei.y == 1]
    out = {}
    for where, t in threshold.items():
        recall, _, curves = ps.recall_tables(
            config, pieces, on.units, on.weights, {"model": t}
        )
        recall = recall[recall["nuclei_set"] == "piece"]
        read = readings(config, curves)
        if on.nuclei is not None:
            found = (natural >= t).astype(np.float64)
            read |= natural_readings(config, on.groups, found, on.weights)
        if on.same_slide is not None:
            units, crops = on.same_slide
            ms = sorted(int(m) for m in units["m"].unique())
            of_piece = nx.focus_recall(near, crops, t).drop(columns="nuclei")
            assert of_piece.notna().all(axis=None) and len(of_piece) == len(units)
            by_tissue = sse.size_curves(ms, of_piece, units, on.weights)
            read |= same_slide_readings(config, ms, by_tissue)
        out[where] = recall.drop(columns=["head", "nuclei_set"]), read
    if on.nuclei is not None:
        assert on.sides is not None
        out[FREE] = None, separation_readings(on.sides, natural, benign, on.weights)
    return out


def analyze(
    config: DictConfig, cells: dict[Cell, dict[int, arms.TrainingRun]], out: Path
) -> None:
    """Writes the tables of all cells to `out`: models, recall, contrasts and rules."""
    seeds = seeds_of(cells)
    print(f"weights: {arms.weights_name(config)}; seeds: {seeds}", flush=True)
    on = inputs_of(config, [of[seed] for of in cells.values() for seed in seeds])
    models, recalls = [], []
    wheres = [STATED, NEGATIVE]
    of_cell: dict[str, dict[Cell, Readings]] = {where: {} for where in wheres}
    for (token, dilation), of_seed in cells.items():
        named = {"token": token, "dilation": dilation}
        runs = [of_seed[seed] for seed in seeds]
        model = models_of_cell(config, on, runs)
        models.append(model.assign(**named))
        threshold = model[wheres].mean().to_dict()
        for where, (recall, read) in read_cell(config, on, runs, threshold).items():
            if recall is not None:
                recalls.append(recall.assign(**named, same_rate_on=where))
            of_cell.setdefault(where, {})[token, dilation] = read
        print(f"{token}, dilation {dilation}: read", flush=True)

    tables = [
        contrast_table(config, read).assign(same_rate_on=where)
        for where, read in of_cell.items()
    ]
    contrasts = pd.concat(tables, ignore_index=True)
    rules = rule_table(config, contrasts)
    named_thresholds = {where: f"threshold, {where}" for where in wheres}
    table = pd.concat(models).rename(columns=named_thresholds)
    table.to_csv(out / "models.csv", index=False)
    pd.concat(recalls).to_csv(out / "recall_by_size.csv", index=False)
    contrasts.to_csv(out / "contrasts.csv", index=False)
    rules.to_csv(out / "rules.csv", index=False)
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
        check_private(out, run_ids=known | ct_mod.run_ids(config))


if __name__ == "__main__":
    main()
