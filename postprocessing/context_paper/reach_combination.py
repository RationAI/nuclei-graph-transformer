r"""The models of both reaches of one token combined: is there room for a model with two views?

A model with the long reach separates carcinoma better from the benign epithelium of slides
without carcinoma and needs a larger tumour piece (`reach_by_token`). A model with two views,
one near and one far, is the common design against such a cost. Before one is trained, the
stored models answer whether its simplest form has any room: the logits of a model with the
short reach and of one with the long reach, of the same token, are combined per nucleus
(`reach_combination.combinations`: a weighted mean, the higher or the lower of the two), and
the combination is read as `model_pairs` reads a model, with its own thresholds from the
validation slides.

Two trainings together are better than one whatever their reach. The control is therefore the
mean of two trainings of the same reach (`controls`), and a combination is compared with the
controls: it has room if it keeps a stated part of what the long reach gains at a stated part
of what it costs. A combination and a control are made of the seed and the next of the named
seeds, so both join two different trainings.

    python -m postprocessing.context_paper.reach_combination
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
import postprocessing.context_paper.model_pairs as pairs_mod
import postprocessing.context_paper.piece_size_sweep as ps
import postprocessing.context_paper.reach_by_token as rbt
import postprocessing.context_paper.transplant_heads as th_mod
import postprocessing.transplants.context_transplant as ct_mod
from postprocessing.common import results_folder
from postprocessing.privacy import check_private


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


def combined(short: NDArray, long: NDArray, combination: DictConfig) -> NDArray:
    """The logits of a combination: `short` is the weight of the short reach, or a `rule`."""
    if combination.get("rule") is not None:
        assert combination.get("short") is None, combination
        rule = {"higher": np.maximum, "lower": np.minimum}[str(combination.rule)]
        return rule(short, long)
    weight = float(combination.short)
    assert 0 < weight < 1, combination
    return weight * short + (1 - weight) * long


def join(a: Scores, b: Scores, combination: DictConfig) -> Scores:
    return Scores(*(combined(x, y, combination) for x, y in zip(a, b, strict=True)))


def pairs_named(config: DictConfig) -> list[tuple[str, str]]:
    """(model, reference): what a combination and a control are read against.

    A combination and the control of the long reach against the control of the short reach,
    a combination against the control of the long reach, and a control against one training.
    """
    cfg, pairs = config.reach_combination, []
    short, long = (int(d) for d in config.reach_by_token.dilations)
    for token in rbt.tokens_of(config):
        near, far = control_name(token, short), control_name(token, long)
        pairs += [(far, near)]
        pairs += [
            (control_name(token, d), trained_name(token, d)) for d in (short, long)
        ]
        for combination in cfg.combinations:
            label = combination_name(token, str(combination.label))
            pairs += [(label, near), (label, far)]
    assert len(set(pairs)) == len(pairs), "a combination is named twice"
    return pairs


def analyze(
    config: DictConfig, cells: dict[rbt.Cell, dict[int, arms.TrainingRun]], out: Path
) -> None:
    """Writes the tables of all models to `out`: models, recall, pairs and rules."""
    assert not rbt.same_slide_kinds(config), "the crops of the own slide are not read"
    cfg, seeds = config.reach_combination, rbt.seeds_of(config, cells)
    assert len(seeds) >= 2, "a combination joins two trainings"
    print(f"weights: {arms.weights_name(config)}; seeds: {seeds}", flush=True)
    on = rbt.inputs_of(config, [of[seed] for of in cells.values() for seed in seeds])
    read, keys = pairs_mod.ModelsRead(config, on, seeds), None
    short, long = (int(d) for d in config.reach_by_token.dilations)
    half = OmegaConf.create({"short": 0.5})

    def add(label: str, seed: int, scores: Scores) -> None:
        assert keys is not None
        pieces = keys.assign(z_model=scores.pieces)
        logits = rbt.Logits(pieces, None, scores.untouched)
        read.add(label, seed, scores.validation, logits)

    for token in rbt.tokens_of(config):
        of: dict[tuple[int, int], Scores] = {}
        for dilation in (short, long):
            for seed in seeds:
                run = cells[token, dilation][seed]
                logits = rbt.logits_of(config, on, run)
                assert logits.untouched is not None, "the untouched slides are read"
                if keys is None:
                    keys = logits.pieces[th_mod.KEYS].reset_index(drop=True)
                z = keys.merge(
                    logits.pieces, on=th_mod.KEYS, how="left", validate="1:1"
                )
                assert z["z_model"].notna().all() and len(logits.pieces) == len(keys)
                validation = rbt.validation_logits(config, on.val["data"], run)
                of[dilation, seed] = Scores(
                    validation.astype(np.float64),
                    z["z_model"].to_numpy(np.float64),
                    logits.untouched,
                )
                add(trained_name(token, dilation), seed, of[dilation, seed])
        for i, seed in enumerate(seeds):
            other = seeds[(i + 1) % len(seeds)]
            for dilation in (short, long):
                both = join(of[dilation, seed], of[dilation, other], half)
                add(control_name(token, dilation), seed, both)
            for combination in cfg.combinations:
                both = join(of[short, seed], of[long, other], combination)
                add(combination_name(token, str(combination.label)), seed, both)
        print(f"{token}: read", flush=True)

    listed = pairs_named(config)
    pairs = pairs_mod.pairs_of(config, read.mean(), listed)
    by_seed = pd.concat(
        [
            pairs_mod.pairs_of(config, of, listed).assign(seed=seed)
            for seed, of in read.of_seed.items()
        ],
        ignore_index=True,
    )
    rules = rbt.rule_table(config, pairs, by_seed)
    read.write(out)
    pairs.to_csv(out / "pairs.csv", index=False)
    by_seed.to_csv(out / "pairs_by_seed.csv", index=False)
    rules.to_csv(out / "rules.csv", index=False)
    rbt.predictions_read(config, cells, seeds).to_csv(
        out / "predictions_read.csv", index=False
    )
    checks = {
        "weights": arms.weights_name(config),
        "seeds": seeds,
        "rate_on_benign_epithelium": on.rate,
    }
    (out / "checks.json").write_text(json.dumps(checks, indent=1))
    pd.set_option("display.width", 250)
    print(rules.round(3).to_string(index=False))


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
