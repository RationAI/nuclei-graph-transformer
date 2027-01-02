r"""Models of the arms set against one another in stated pairs, in the exchange test.

A control of the paper is one more model beside those that `reach_by_token` reads: the own
texture of a nucleus with the outlines of its neighbors beside outlines and texture, or the 12
nearest nuclei alone beside the 24 nearest and the 12 nearest with 12 far ones. Each model is
named by its arm and the values of its training that tell it from the other models of the arm
(`model_pairs.models`), and is read as `reach_by_token` reads a cell: the same two thresholds
from its validation slides, the same pieces, readings and resamples of slides. A model is the
mean of its seeds' readings, the same named seeds for every model. Every stated pair
(`model_pairs.pairs`) is compared over the same resamples: the model minus its reference, and
for the recovery sizes also their ratio, each also per seed. The expectations stated beforehand
are read as rules (`reach_by_token.rules`, with `contrast: pair` and
`of: <model> against <reference>`).

Pairs may be set beside one another (`model_pairs.combined`): models that count for and models
that count against, as many of each, under a label. Over the same resamples the sum of the
first minus that of the second, and for the recovery sizes also the product of the first over
that of the second. Two models for and two against make the ratio of one pair over the ratio
of another: whether a token lowers the recovery size as much in one family of models as in
another (`contrast: combination` and `of: <label>` in a rule).

Two models may also be averaged (`model_pairs.averaged`): the mean of their logits, each first
on the scale of its validation labels (`stored_scores.calibrated`), seed by seed. Such a mean
is read as any other model and may stand in a pair or a combination: the plain use of two
trained models that a single one has to beat.

The predictions are those of `arm_predictions`, found on MLflow as the child runs of the arms'
training runs.

    python -m postprocessing.context_paper.model_pairs
    python -m postprocessing.context_paper.model_pairs \
        postprocessing=context_paper/model_pairs_nearest_12
"""

import json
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
import postprocessing.context_paper.piece_size_sweep as ps
import postprocessing.context_paper.reach_by_token as rbt
import postprocessing.transplants.context_transplant as ct_mod
from postprocessing.common import results_folder
from postprocessing.context_paper.stored_scores import (
    StoredScores,
    calibrated,
    mean_of,
)
from postprocessing.privacy import check_private


PAIR = "pair"  # the contrast of a model with its reference
COMBINATION = "combination"  # the contrast of several models with as many others
Models = dict[str, dict[int, arms.TrainingRun]]  # label: the runs by seed


def models_named(config: DictConfig) -> dict[str, tuple[str, dict[str, object]]]:
    """Label: the arm and the arguments that name the model among the runs of the arm."""
    listed = config.model_pairs.models
    named = {str(m.label): (str(m.arm), dict(m.arguments)) for m in listed}
    assert len(named) == len(listed), "a label is named twice"
    assert len(named) >= 2, "a pair needs two models"
    return named


def averaged_named(config: DictConfig) -> dict[str, list[str]]:
    """Label: the models whose logits are averaged, each of them a model that is read."""
    listed = config.model_pairs.get("averaged") or []
    named = {str(a.label): [str(m) for m in a.of] for a in listed}
    assert len(named) == len(listed), "an average is named twice"
    trained = set(models_named(config))
    assert not trained & set(named), "an average bears the label of a model"
    for label, of in named.items():
        unknown = set(of) - trained
        assert not unknown, f"{label}: models that are not read: {sorted(unknown)}"
        assert len(set(of)) == len(of) >= 2, f"{label}: two different models or more"
    return named


def read_named(config: DictConfig) -> set[str]:
    """Every label that a pair or a combination may name: the models and their averages."""
    return {*models_named(config), *averaged_named(config)}


def pair_name(model: str, reference: str) -> str:
    return f"{model} against {reference}"


def pairs_named(config: DictConfig) -> list[tuple[str, str]]:
    """(model, reference) of every pair; both are models that are read."""
    pairs = [(str(p.model), str(p.reference)) for p in config.model_pairs.pairs]
    unknown = {m for pair in pairs for m in pair} - read_named(config)
    assert not unknown, f"pairs of models that are not read: {sorted(unknown)}"
    assert len(set(pairs)) == len(pairs), "a pair is named twice"
    return pairs


def combined_named(config: DictConfig) -> dict[str, tuple[list[str], list[str]]]:
    """Label: the models that count for and those that count against, as many of each."""
    listed = config.model_pairs.get("combined") or []
    named = {
        str(c.label): ([str(m) for m in c.plus], [str(m) for m in c.minus])
        for c in listed
    }
    assert len(named) == len(listed), "a combination is named twice"
    known = read_named(config)
    for label, (plus, minus) in named.items():
        unknown = set(plus + minus) - known
        assert not unknown, f"{label}: models that are not read: {sorted(unknown)}"
        assert plus and len(plus) == len(minus), f"{label}: as many for as against"
    return named


def models_of(config: DictConfig, runs: list[arms.TrainingRun]) -> Models:
    """Per model the runs by seed that have all predictions of `kinds`.

    A run belongs to the model whose arm it is listed under and whose arguments it was
    trained with.
    """
    models: Models = {label: {} for label in models_named(config)}
    for label, (arm, arguments) in models_named(config).items():
        for r in runs:
            same = all(r.arguments.get(k) == v for k, v in arguments.items())
            if r.arm != arm or not same:
                continue
            r = rbt.chosen(config, r)
            if all(rbt.predicted(r, str(kind)) for kind in config.kinds):
                assert r.seed not in models[label], (
                    f"{label}: two runs of seed {r.seed}"
                )
                models[label][r.seed] = r
    return models


def seeds_of(config: DictConfig, models: Models) -> list[int]:
    """The seeds that are read (`reach_by_token.seeds`); every model has to hold each of them."""
    seeds = sorted(int(seed) for seed in config.reach_by_token.seeds)
    assert seeds, "no seed is named"
    have = {label: sorted(of) for label, of in models.items()}
    lacking = {
        label: [seed for seed in seeds if seed not in of] for label, of in have.items()
    }
    lacking = {label: seeds for label, seeds in lacking.items() if seeds}
    assert not lacking, f"seeds without all predictions: {lacking}; predicted: {have}"
    return seeds


def predictions_read(
    config: DictConfig, models: Models, seeds: list[int]
) -> pd.DataFrame:
    """The run that holds each kind of predictions of every model that is read."""
    rows = [
        {
            "model": label,
            "seed": seed,
            "training_run": runs[seed].run_id,
            "predictions": str(kind),
            "run": rbt.predicted(runs[seed], str(kind)),
        }
        for label, runs in models.items()
        for seed in seeds
        for kind in config.kinds
    ]
    return pd.DataFrame(rows)


def pair_table(
    config: DictConfig,
    of_model: dict[str, rbt.Readings],
    pairs: list[tuple[str, str]] | None = None,
) -> pd.DataFrame:
    """Every reading per model, and the model against its reference for every pair.

    `scale` tells a difference from a ratio (recovery sizes only). A recovery size that does
    not exist has its `bound` in words. `pairs`: (model, reference), if not `pairs_named`;
    the combinations of the config (`combined_named`) are read beside the config's own pairs.
    """
    level, rows = float(config.rf.ci_level), []
    combined = combined_named(config) if pairs is None else {}
    pairs = pairs_named(config) if pairs is None else pairs
    for quantity, replaced in next(iter(of_model.values())):
        x = {model: r[quantity, replaced] for model, r in of_model.items()}
        base = {"quantity": quantity, "replaced": replaced}
        for model, v in x.items():
            row = {**base, "contrast": "", "of": model, "scale": ""}
            where = rbt.bound(config, of_model[model], quantity, replaced)
            rows.append(row | rbt.interval_row(v, level) | {"bound": where})
        scales: dict[str, np.ufunc] = {"difference": np.subtract}
        if quantity in (rbt.SIZE, rbt.RELATIVE):
            scales["ratio"] = np.divide
        for scale, minus in scales.items():
            for model, reference in pairs:
                of = pair_name(model, reference)
                row = {**base, "contrast": PAIR, "of": of, "scale": scale}
                v = minus(x[model], x[reference])
                rows.append(row | rbt.interval_row(v, level) | {"bound": ""})
            whole = np.add if scale == "difference" else np.multiply
            for label, (plus, against) in combined.items():
                row = {**base, "contrast": COMBINATION, "of": label, "scale": scale}
                v = minus(
                    whole.reduce([x[m] for m in plus]),
                    whole.reduce([x[m] for m in against]),
                )
                rows.append(row | rbt.interval_row(v, level) | {"bound": ""})
    return pd.DataFrame(rows)


def pairs_of(
    config: DictConfig,
    of_model: dict[str, dict[str, rbt.Readings]],
    pairs: list[tuple[str, str]] | None = None,
) -> pd.DataFrame:
    """`pair_table` at every threshold (and without one)."""
    tables = [
        pair_table(config, read, pairs).assign(same_rate_on=where)
        for where, read in of_model.items()
    ]
    return pd.concat(tables, ignore_index=True)


class ModelsRead:
    """Models read one by one from their logits, whatever made the logits.

    `add` reads a model of one seed as `reach_by_token` reads a training run: its two
    thresholds from its logits on the validation slides (kept in `thresholds`), then every
    reading at each of them. `add_calls` reads a model that exists as calls only.
    """

    def __init__(self, config: DictConfig, on: rbt.Inputs, seeds: list[int]) -> None:
        self.config, self.on = config, on
        self.tables: list[dict] = []
        self.recalls: list[pd.DataFrame] = []
        self.thresholds: dict[tuple[str, int], dict[str, float]] = {}
        self.of_seed: dict[int, dict[str, dict[str, rbt.Readings]]] = {
            seed: {} for seed in seeds
        }

    def keep(
        self,
        label: str,
        seed: int,
        read: dict[str, tuple[pd.DataFrame | None, rbt.Readings]],
    ) -> None:
        for where, (recall, readings) in read.items():
            if recall is not None:
                named = {"model": label, "seed": seed, "same_rate_on": where}
                self.recalls.append(recall.assign(**named))
            assert label not in self.of_seed[seed].setdefault(where, {}), label
            self.of_seed[seed][where][label] = readings

    def add(self, label: str, seed: int, z_val: NDArray, logits: rbt.Logits) -> None:
        row = rbt.model_row(self.config, self.on, z_val, seed)
        self.tables.append(row | {"model": label})
        threshold = {where: row[where] for where in (rbt.STATED, rbt.NEGATIVE)}
        self.thresholds[label, seed] = threshold
        self.keep(label, seed, rbt.read_logits(self.config, self.on, logits, threshold))

    def add_calls(self, label: str, seed: int, calls: dict[str, rbt.Logits]) -> None:
        """A model given by its calls at each threshold: above 0 where it calls carcinoma.

        Such calls hold at their threshold only, so nothing is read without a threshold.
        """
        for where, logits in calls.items():
            at = {where: 0.0}
            read = rbt.read_logits(self.config, self.on, logits, at, free=False)
            self.keep(label, seed, read)

    def mean(self) -> dict[str, dict[str, rbt.Readings]]:
        """Per threshold and model the mean of the seeds' readings."""
        return rbt.mean_of_seeds(self.of_seed)  # type: ignore[arg-type,return-value]

    def write(self, out: Path) -> None:
        """models.csv (thresholds and validation separation) and recall_by_size.csv."""
        named = {w: f"threshold, {w}" for w in (rbt.STATED, rbt.NEGATIVE)}
        models = pd.DataFrame(self.tables).rename(columns=named)
        models.to_csv(out / "models.csv", index=False)
        pd.concat(self.recalls).to_csv(out / "recall_by_size.csv", index=False)


def averages(
    config: DictConfig, on: rbt.Inputs, models: Models, seeds: list[int]
) -> ModelsRead:
    """The averages of the config, each read from the mean of its models' logits."""
    read, stored = ModelsRead(config, on, seeds), StoredScores(config, on)
    for label, of in averaged_named(config).items():
        for seed in seeds:
            fitted = [calibrated(on.val, stored.of(models[m][seed]))[0] for m in of]
            mean = mean_of(fitted)
            read.add(label, seed, mean.validation, stored.logits(mean))
        print(f"{label}: read", flush=True)
    return read


def analyze(config: DictConfig, models: Models, out: Path) -> None:
    """Writes the tables of all models to `out`: models, recall, pairs and rules.

    The pairs of the models (the means of their seeds) and those of every seed by itself.
    """
    assert not rbt.same_slide_kinds(config), "the crops of the own slide are not read"
    seeds = seeds_of(config, models)
    print(f"weights: {arms.weights_name(config)}; seeds: {seeds}", flush=True)
    on = rbt.inputs_of(config, [of[seed] for of in models.values() for seed in seeds])
    tables, recalls = [], []
    wheres = [rbt.STATED, rbt.NEGATIVE]
    of_seed: dict[int, dict[str, dict[str, rbt.Readings]]] = {s: {} for s in seeds}
    for label, runs in models.items():
        model = rbt.models_of_cell(config, on, [runs[seed] for seed in seeds])
        tables.append(model.assign(model=label))
        for seed, threshold in zip(
            seeds, model[wheres].to_dict("records"), strict=True
        ):
            read = rbt.read_model(config, on, runs[seed], threshold)
            for where, (recall, readings) in read.items():
                if recall is not None:
                    named = {"model": label, "seed": seed, "same_rate_on": where}
                    recalls.append(recall.assign(**named))
                of_seed[seed].setdefault(where, {})[label] = readings
        print(f"{label}: read", flush=True)
    if averaged_named(config):
        means = averages(config, on, models, seeds)
        tables.append(pd.DataFrame(means.tables))
        recalls += means.recalls
        for seed, read_at in means.of_seed.items():
            for where, readings in read_at.items():
                of_seed[seed][where] |= readings

    pairs = pairs_of(config, rbt.mean_of_seeds(of_seed))  # type: ignore[arg-type]
    by_seed = pd.concat(
        [pairs_of(config, read).assign(seed=seed) for seed, read in of_seed.items()],
        ignore_index=True,
    )
    rules = rbt.rule_table(config, pairs, by_seed)
    named_thresholds = {where: f"threshold, {where}" for where in wheres}
    table = pd.concat(tables).rename(columns=named_thresholds)
    table.to_csv(out / "models.csv", index=False)
    pd.concat(recalls).to_csv(out / "recall_by_size.csv", index=False)
    pairs.to_csv(out / "pairs.csv", index=False)
    by_seed.to_csv(out / "pairs_by_seed.csv", index=False)
    rules.to_csv(out / "rules.csv", index=False)
    read = predictions_read(config, models, seeds)
    read.to_csv(out / "predictions_read.csv", index=False)
    negative = rbt.negative_slides(on.val, int(config.reach_by_token.min_benign))
    checks = {
        "weights": arms.weights_name(config),
        "seeds": seeds,
        "rate_on_benign_epithelium": on.rate,
        "validation_slides_without_carcinoma": int(negative.sum()),
    }
    (out / "checks.json").write_text(json.dumps(checks, indent=1))
    pd.set_option("display.width", 250)
    main = pairs["quantity"].eq(rbt.SIZE) | pairs["replaced"].eq(rbt.UNTOUCHED)
    print(pairs[main].round(2).to_string(index=False))
    print(rules.round(2).to_string(index=False))


@with_cli_args(["+postprocessing=context_paper/model_pairs"])
@hydra.main(
    config_path="../../configs", config_name="postprocessing", version_base=None
)
@autolog
def main(config: DictConfig, logger: MLFlowLogger) -> None:
    with results_folder(logger) as out:
        client = MlflowClient()
        listed = dict.fromkeys(arm for arm, _ in models_named(config).values())
        pairs_named(config)  # stops here if a pair names a model that is not read
        combined_named(config)
        with TemporaryDirectory() as tmp:
            runs = [
                arms.read_run(client, config, str(arm), str(run), Path(tmp))
                for arm in listed
                for run in config.arms[arm].runs
            ]
        print(arms.table(runs), flush=True)
        analyze(config, models_of(config, runs), out)
        known = {r.run_id for r in runs} | ps.comparison_run_ids(config)
        known |= {i for r in runs for made in r.predictions.values() for i in made}
        check_private(out, run_ids=known | ct_mod.run_ids(config))


if __name__ == "__main__":
    main()
