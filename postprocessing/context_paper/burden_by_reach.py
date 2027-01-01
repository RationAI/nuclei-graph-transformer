# ruff: noqa: N803  (W: resamples x slides, as in the other analyses)
r"""The tumour burden of a slide as models of either reach estimate it.

A classifier of nuclei gives the tumour burden of a slide as the share of its nuclei that it
calls carcinoma. Per untouched test slide that share is set against the share of the annotation,
and its error is split in two: the carcinoma that is missed and the benign nuclei that are
called, each as a share of the slide's nuclei. Beside them the two rates inside the slide: how
much of its annotated carcinoma is found, and how much of its benign nuclei is called. The
slides are grouped by their annotated share as in the thesis (`burden.share_edges`), with the
slides without carcinoma as a group of their own; every slide counts once. Over all slides and
over those with carcinoma also the slope of the called share on the annotated share: a model
that pushes every slide towards what it mostly holds has the steeper slope.

The models are named and read as in `model_pairs`: the arms' trainings by their arguments, the
same named seeds for every model, a model the mean of its seeds' readings, and every stated pair
as the model minus its reference over the same resamples of slides (also per seed). A model is
read at the two thresholds of `reach_by_token` from its validation slides and at its own call, a
probability above one half. The expectations stated beforehand are read as rules
(`burden.rules`: `slides` names the group, `at` the thresholds if a rule is not stated at all).

Stored predictions (`arm_predictions`); no GPU. Only tables of groups of slides are written.

    python -m postprocessing.context_paper.burden_by_reach
    python -m postprocessing.context_paper.burden_by_reach \
        postprocessing=context_paper/burden_by_reach_seeds
"""

import json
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
import postprocessing.context_paper.model_pairs as mp
import postprocessing.context_paper.natural_foci as nf
import postprocessing.context_paper.piece_size_sweep as ps
import postprocessing.context_paper.reach_by_token as rbt
import postprocessing.context_paper.separation_by_distance as sbd
import postprocessing.transplants.context_transplant as ct_mod
from postprocessing.common import results_folder
from postprocessing.privacy import check_private


HALF = "probability of one half"  # the model's own call, in place of a rate's slides
NONE, WITH, ALL = (
    "no carcinoma",
    "any carcinoma",
    "all slides",
)  # groups beside the shares'
CALLED = "called share"  # the estimate of the burden
MISSED = "carcinoma missed, share of the slide's nuclei"
FALSE = "benign nuclei called, share of the slide's nuclei"
ERROR = "error of the burden"  # called minus annotated share
ABSOLUTE = "absolute error of the burden"
FOUND = "annotated carcinoma found"  # of the slide's carcinoma
RATE = "benign nuclei called"  # of the slide's benign nuclei
SLOPE = "slope of the called share on the annotated share"


class Slides(NamedTuple):
    """The test slides: their nuclei, those annotated as carcinoma, and the groups of slides."""

    nuclei: NDArray[np.float64]
    carcinoma: NDArray[np.float64]
    groups: dict[str, NDArray[np.int64]]  # name: its slides

    @property
    def share(self) -> NDArray[np.float64]:
        """The annotated burden of every slide."""
        return self.carcinoma / self.nuclei


def slides_of(config: DictConfig, n: sbd.Nuclei) -> Slides:
    """The slides grouped by their annotated share; a share on an edge belongs above it."""
    cfg, slides = config.burden, len(n.slide_ids)
    assert np.isin(n.y, (0, 1)).all(), "nuclei that are neither carcinoma nor benign"
    nuclei = np.bincount(n.slide, minlength=slides).astype(np.float64)
    carcinoma = np.bincount(n.slide[n.y == 1], minlength=slides).astype(np.float64)
    assert (nuclei > carcinoma).all(), "a slide without benign nuclei"
    names, edges = [str(g) for g in cfg.groups], [float(e) for e in cfg.share_edges]
    assert len(names) == len(edges) + 1, "one group more than edges"
    assert not {NONE, WITH, ALL} & set(names), "a group is named like one of the module"
    at, some = np.digitize(carcinoma / nuclei, edges), carcinoma > 0
    groups = {NONE: np.flatnonzero(~some)}
    groups |= {g: np.flatnonzero(some & (at == i)) for i, g in enumerate(names)}
    groups |= {WITH: np.flatnonzero(some), ALL: np.arange(slides)}
    return Slides(nuclei, carcinoma, groups)


def group_table(on: Slides) -> pd.DataFrame:
    """Per group its slides and what the annotation holds in them."""
    rows = [
        {
            "slides": group,
            "number of slides": len(chosen),
            "annotated share": on.share[chosen].mean(),
            "median nuclei of a slide": np.median(on.nuclei[chosen]),
        }
        for group, chosen in on.groups.items()
    ]
    return pd.DataFrame(rows)


def parts_of(
    n: sbd.Nuclei, on: Slides, called: NDArray
) -> dict[str, NDArray[np.float64]]:
    """Per slide what a model calls, in the quantities of the module.

    `called`: per nucleus 1 if the model calls it carcinoma, else 0. A slide without carcinoma
    has none to find (`FOUND` is not a number there).
    """
    slides, carcinoma = len(on.nuclei), n.y == 1
    found = np.bincount(n.slide[carcinoma], called[carcinoma], minlength=slides)
    false = np.bincount(n.slide[~carcinoma], called[~carcinoma], minlength=slides)
    missed = on.carcinoma - found
    error = (false - missed) / on.nuclei
    with np.errstate(invalid="ignore"):
        of_carcinoma = found / on.carcinoma
    return {
        CALLED: (found + false) / on.nuclei,
        MISSED: missed / on.nuclei,
        FALSE: false / on.nuclei,
        ERROR: error,
        ABSOLUTE: np.abs(error),
        FOUND: of_carcinoma,
        RATE: false / (on.nuclei - on.carcinoma),
    }


def slope(x: NDArray, y: NDArray, chosen: NDArray, W: NDArray) -> NDArray[np.float64]:
    """The least-squares slope of y on x over the chosen slides, then in every resample."""
    w = np.concatenate([np.ones((1, W.shape[1])), W])[:, chosen]
    x, y = x[chosen], y[chosen]
    with np.errstate(invalid="ignore", divide="ignore"):
        total = w.sum(1)
        mean_x, mean_y = (w @ x) / total, (w @ y) / total
        together = (w @ (x * y)) / total - mean_x * mean_y
        return together / ((w @ (x * x)) / total - mean_x**2)


def burden_readings(on: Slides, parts: dict[str, NDArray], W: NDArray) -> rbt.Readings:
    """Every quantity per group of slides, each slide counting once, and the slopes.

    The second name of a reading is its group of slides.
    """
    out: rbt.Readings = {}
    for group, chosen in on.groups.items():
        for quantity, x in parts.items():
            if quantity == FOUND and group in (NONE, ALL):
                continue  # a slide without carcinoma has none to find
            out[quantity, group] = nf.over_slides(x[chosen], chosen, W)
    for group in (WITH, ALL):
        out[SLOPE, group] = slope(on.share, parts[CALLED], on.groups[group], W)
    return out


def read_model(
    config: DictConfig,
    on: rbt.Inputs,
    slides: Slides,
    run: arms.TrainingRun,
    threshold: dict[str, float],
) -> dict[str, rbt.Readings]:
    """Per threshold (a logit) the readings of one training run on the untouched test slides."""
    assert on.nuclei is not None
    z = rbt.untouched_logits(config, on.nuclei, run)
    return {
        where: burden_readings(
            slides,
            parts_of(on.nuclei, slides, (z >= t).astype(np.float64)),
            on.weights,
        )
        for where, t in threshold.items()
    }


def rules_read(
    config: DictConfig, pairs: pd.DataFrame, by_seed: pd.DataFrame
) -> pd.DataFrame:
    """The stated expectations with what was read, as `reach_by_token.rule_table` reads them.

    A rule names its group of slides (`slides`) and, unless it is stated at every threshold,
    the thresholds at which it is (`at`).
    """
    tables = []
    for rule in config.burden.rules:
        named = OmegaConf.to_container(rule, resolve=True)
        assert isinstance(named, dict)
        at = [str(a) for a in named.pop("at", [])]
        named["replaced"] = named.pop("slides")
        read = [t[t["same_rate_on"].isin(at)] if at else t for t in (pairs, by_seed)]
        tables.append(rbt.rule_table(config, *read, rules=[OmegaConf.create(named)]))
    return pd.concat(tables, ignore_index=True)


def named_by_slides(table: pd.DataFrame) -> pd.DataFrame:
    """A table of `model_pairs` with the group of slides under its own name."""
    return table.drop(columns="bound", errors="ignore").rename(
        columns={"replaced": "slides"}
    )


def analyze(config: DictConfig, models: mp.Models, out: Path) -> None:
    """Writes the tables of all models to `out`: models, groups of slides, burden and rules."""
    seeds = mp.seeds_of(config, models)
    print(f"weights: {arms.weights_name(config)}; seeds: {seeds}", flush=True)
    on = rbt.inputs_of(config, [of[seed] for of in models.values() for seed in seeds])
    assert on.nuclei is not None, "the test slides are not read (kinds)"
    slides = slides_of(config, on.nuclei)
    groups = group_table(slides)
    expected = [int(k) for k in config.burden.group_slides]
    counted = groups.set_index("slides")["number of slides"]
    assert counted[list(config.burden.groups)].tolist() == expected, counted.to_dict()
    tables = []
    wheres = [rbt.STATED, rbt.NEGATIVE]
    of_seed: dict[int, dict[str, dict[str, rbt.Readings]]] = {s: {} for s in seeds}
    for label, runs in models.items():
        model = rbt.models_of_cell(config, on, [runs[seed] for seed in seeds])
        tables.append(model.assign(model=label))
        for seed, threshold in zip(
            seeds, model[wheres].to_dict("records"), strict=True
        ):
            at = threshold | {HALF: 0.0}
            read = read_model(config, on, slides, runs[seed], at)
            for where, readings in read.items():
                of_seed[seed].setdefault(where, {})[label] = readings
        print(f"{label}: read", flush=True)

    pairs = mp.pairs_of(config, rbt.mean_of_seeds(of_seed))  # type: ignore[arg-type]
    by_seed = pd.concat(
        [mp.pairs_of(config, read).assign(seed=seed) for seed, read in of_seed.items()],
        ignore_index=True,
    )
    rules = rules_read(config, pairs, by_seed)
    named_thresholds = {where: f"threshold, {where}" for where in wheres}
    table = pd.concat(tables).rename(columns=named_thresholds)
    table.to_csv(out / "models.csv", index=False)
    groups.to_csv(out / "slides.csv", index=False)
    named_by_slides(pairs).to_csv(out / "burden.csv", index=False)
    named_by_slides(by_seed).to_csv(out / "burden_by_seed.csv", index=False)
    named_by_slides(rules).to_csv(out / "rules.csv", index=False)
    read = mp.predictions_read(config, models, seeds)
    read.to_csv(out / "predictions_read.csv", index=False)
    checks = {
        "weights": arms.weights_name(config),
        "seeds": seeds,
        "rate_on_benign_epithelium": on.rate,
        "test_slides": len(slides.nuclei),
        "test_nuclei": int(slides.nuclei.sum()),
    }
    (out / "checks.json").write_text(json.dumps(checks, indent=1))
    print(f"{len(rules)} readings of {len(config.burden.rules)} rules written")


@with_cli_args(["+postprocessing=context_paper/burden_by_reach"])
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
