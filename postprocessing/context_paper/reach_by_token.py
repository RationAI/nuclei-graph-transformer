# ruff: noqa: N803  (W: resamples x slides, as in the other analyses)
r"""Token and reach crossed: the exchange test on models that differ in nothing else.

Two arms of the paper that differ in their token, each with a short and a long distance of its
far neighbors (`data.dilation`), read the pieces of the exchange test (`piece_size_sweep`). Per
model the recovery size, the number of tumour nuclei from which on half of a piece is found, and
the recall by size; over the same resamples of slides what the reach changes for every token,
what the token changes at every reach, and whether the one depends on the other (interaction).
With the test slides predicted, too, the same for the recall of small carcinoma on untouched
slides (as `natural_foci`). The expectations stated beforehand are read as rules
(`reach_by_token.rules`).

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
import postprocessing.context_paper.piece_size_sweep as ps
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
SIZE, RELATIVE = "recovery size", "recovery size, relative to the own surroundings"
REACH, TOKEN, BOTH = "reach", "token", "interaction"
UNTOUCHED = "nothing"  # replaced on the untouched slides


# --------------------------------------------------------------------------
# Predictions
# --------------------------------------------------------------------------


def predicted(run: arms.TrainingRun, kind: str) -> str | None:
    """The finished run that holds these predictions of a training run, if there is one."""
    return next((i for i, s in run.predictions[kind].items() if s == "FINISHED"), None)


def cells_of(
    config: DictConfig, runs: list[arms.TrainingRun]
) -> dict[Cell, dict[int, arms.TrainingRun]]:
    """Per token and dilation the runs by seed that have all predictions of `kinds`."""
    cfg = config.reach_by_token
    token_of = {str(arm): str(token) for token, arm in cfg.tokens.items()}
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
    """The logits of one training run on the carcinoma nuclei of the test slides."""
    p = sbd.probabilities(config, n, predicted(run, "test"))[n.y == 1]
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


def readings(config: DictConfig, curves: dict) -> Readings:
    """What is read of one model, with everything replaced and per radius: value, resamples.

    From the recall curves of `piece_size_sweep.recall_tables` in benign tissue. A recovery size
    is missing where half of the piece is found at every size or at none.
    """
    ms, half = ps.sizes(config), float(config.sweep.recall_levels[0])

    def curve(condition: str, radius: float) -> NDArray:
        recall, resampled = curves["model", "piece", condition, radius]
        return np.vstack([recall, resampled])

    def size(recall: NDArray) -> NDArray:
        found = np.array([ps.crossing_size(ms, r, half) for r in recall])
        inside = np.isfinite(found) & (recall[:, 0] < half)
        return np.where(inside, found, np.nan)

    own, out = curve("none", 0.0), {}
    at = {ps.radius_label(config, R): curve("T2", R) for R in ps.radii(config)}
    for label, recall in at.items():
        out[SIZE, label] = size(recall)
        out[RELATIVE, label] = size(recall / own)
        out |= {(f"recall at {m}", label): recall[:, i] for i, m in enumerate(ms)}
    near, far = list(at)[-2:]
    for i, m in enumerate(ms):
        change = at[far][:, i] - at[near][:, i]
        out[f"recall at {m}", f"{far} minus {near}"] = change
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


def interval_row(x: NDArray, level: float) -> dict[str, float]:
    """The value and its interval over the resamples in which it exists."""
    exists = x[1:][np.isfinite(x[1:])]
    lo, hi = ps.crossing_interval(exists, level) if len(exists) else (np.nan, np.nan)
    resolved = len(exists) / (len(x) - 1)
    return {"value": float(x[0]), "lo": lo, "hi": hi, "resolved": resolved}


def contrast_table(config: DictConfig, of_cell: dict[Cell, Readings]) -> pd.DataFrame:
    """Every reading per cell, and what the reach, the token and both together change.

    The second token against the first, the last dilation against the first; `scale` tells a
    difference from a ratio (recovery sizes only).
    """
    level, cfg = float(config.rf.ci_level), config.reach_by_token
    poor, rich = map(str, cfg.tokens)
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
            reach = {t: minus(x[t, long], x[t, short]) for t in (poor, rich)}
            token = {d: minus(x[rich, d], x[poor, d]) for d in (short, long)}
            named = [(REACH, t, v) for t, v in reach.items()]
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

    Without the test slides (`kinds`) their rules are left out.
    """
    rows = []
    for rule in config.reach_by_token.rules:
        if rule.replaced == UNTOUCHED and "test" not in config.kinds:
            continue
        keys = ("quantity", "replaced", "contrast", "scale")
        chosen = contrasts[
            (contrasts[list(keys)] == [rule[k] for k in keys]).all(axis=1)
        ]
        assert len(chosen), rule
        inside = tuple(float(b) for b in rule.inside)
        for r in chosen.to_dict("records"):
            read = outcome(r["lo"], r["hi"], inside)
            rows.append({"rule": rule.rule, **r, "inside": list(inside), "read": read})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------


def analyze(
    config: DictConfig, cells: dict[Cell, dict[int, arms.TrainingRun]], out: Path
) -> None:
    """Writes the tables of all cells to `out`: models, recall, contrasts and rules."""
    seeds = seeds_of(cells)
    print(f"weights: {arms.weights_name(config)}; seeds: {seeds}", flush=True)
    val = ctab.split_inputs(config, "validation")
    rate, _ = ctab.baseline_fpr(config, val)
    epithelium, carcinoma = val["g"]["benign_epi"], val["data"]["y"] == 1
    test = rf.test_data(config)
    W = rf.resample_weights(config, *test)
    on_slides = "test" in config.kinds
    if on_slides:
        n = sbd.radboud_nuclei(config, test)
        foci = nf.foci_of(n, test[0]["focus"], float(config.natural.alone_um))
        groups = nf.natural_groups(*foci, n.slide[n.y == 1], len(n.slide_ids))
    units, members = (
        pd.read_parquet(ps.sweep_dir(config, "units") / f"{t}.parquet")
        for t in ("units", "members")
    )
    crops = ps.load_crops(config)

    models, recalls = [], []
    read: dict[str, dict[Cell, Readings]] = {STATED: {}, NEGATIVE: {}}
    for (token, dilation), of_seed in cells.items():
        t, z = [], None
        for seed in seeds:
            on_val = validation_logits(config, val["data"], of_seed[seed])
            t.append(thresholds(config, on_val, val, rate))
            model = {"token": token, "dilation": dilation, "seed": seed}
            auroc = lp.auroc(on_val[carcinoma], on_val[epithelium])
            model |= {"validation AUROC against benign epithelium": auroc}
            models.append(model | t[-1].add_prefix("threshold, ").to_dict())
            part = piece_logits(config, of_seed[seed])
            part = part.rename(columns={"z": f"z{seed}"})
            z = part if z is None else z.merge(part, on=th_mod.KEYS, validate="1:1")
        logits = ps.seed_mean(z, [f"z{seed}" for seed in seeds])
        pieces, _ = ps.piece_table(config, logits, crops, units, members)
        if on_slides:
            natural = [untouched_logits(config, n, of_seed[s]) for s in seeds]
            natural = np.mean(natural, axis=0)
        for where, threshold in pd.concat(t, axis=1).mean(axis=1).items():
            recall, _, curves = ps.recall_tables(
                config, pieces, units, W, {"model": float(threshold)}
            )
            of_cell = readings(config, curves)
            if on_slides:
                found = (natural >= threshold).astype(np.float64)
                of_cell |= natural_readings(config, groups, found, W)
            read[str(where)][token, dilation] = of_cell
            recall = recall[recall["nuclei_set"] == "piece"]
            recall = recall.drop(columns=["head", "nuclei_set"])
            for name, value in (
                ("same_rate_on", where),
                ("dilation", dilation),
                ("token", token),
            ):
                recall.insert(0, name, value)
            recalls.append(recall)
        print(f"{token}, dilation {dilation}: read", flush=True)

    tables = []
    for where, cells_read in read.items():
        table = contrast_table(config, cells_read)
        table.insert(0, "same_rate_on", where)
        tables.append(table)
    contrasts = pd.concat(tables, ignore_index=True)
    rules = rule_table(config, contrasts)
    pd.DataFrame(models).to_csv(out / "models.csv", index=False)
    pd.concat(recalls).to_csv(out / "recall_by_size.csv", index=False)
    contrasts.to_csv(out / "contrasts.csv", index=False)
    rules.to_csv(out / "rules.csv", index=False)
    negative = negative_slides(val, int(config.reach_by_token.min_benign))
    checks = {
        "weights": arms.weights_name(config),
        "seeds": seeds,
        "rate_on_benign_epithelium": rate,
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
        client, listed = MlflowClient(), list(config.reach_by_token.tokens.values())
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
