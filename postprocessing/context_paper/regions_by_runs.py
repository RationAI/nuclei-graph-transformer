r"""The regions of a slide beside a random placement, for models named by their evaluation runs.

`regions_by_reach` reads the trainings of the arms on PANDA, each at thresholds from its
validation slides, which need labels of benign epithelium. This module reads the same
quantities from what a table gives alone: the positions of the nuclei, their labels of
carcinoma and the scores of a model. So it reads either cohort of `separation_by_distance`
(`separation.cohort`; MMCI has no labels of benign epithelium) and any model that exists as
an evaluation run, whoever trained it.

- The calls of a slide are placed at random among its carcinoma nuclei and among all its other
  nuclei (`regions.classes: binary`, the only choice here).
- A model is read at its own call, a probability of one half, and at the threshold at which it
  calls a stated share of the benign nuclei of the test slides (`regions.table_rate`).
- A model (`model_pairs.models`: a label, and under `of` its name among `separation.models`)
  is the mean of the readings of its evaluation runs; a pair is the model minus its reference
  over the same resamples, which are those of the cohort (patients for MMCI). Models may hold
  different numbers of runs, so nothing is written per seed.
- A model may be an average instead (`average`: a `dilation` and a number of `passes`): the
  scores of the runs named under `of`, averaged over the list of neighbors that a model of
  that reach reads, as `neighbor_average` takes it. It needs no training, only the positions
  of the table, and shows what the lists alone do to the scores of a model.
- The regions, rings, groups, quantities, trends and rules are those of `regions_by_reach`.

Stored predictions; no GPU. Only tables of groups of regions are written.

    python -m postprocessing.context_paper.regions_by_runs \
        postprocessing=context_paper/regions_by_runs_mmci
"""

import json
from pathlib import Path

import hydra
import numpy as np
import pandas as pd
from numpy.typing import NDArray
from omegaconf import DictConfig, OmegaConf
from rationai.mlkit import autolog, with_cli_args
from rationai.mlkit.lightning.loggers import MLFlowLogger
from scipy.special import expit

import postprocessing.context_paper.model_pairs as mp
import postprocessing.context_paper.neighbor_average as na
import postprocessing.context_paper.reach_by_token as rbt
import postprocessing.context_paper.regions_by_reach as rr
import postprocessing.context_paper.separation_by_distance as sbd
import postprocessing.foci.foci_radboud as fr
from postprocessing.common import results_folder
from postprocessing.privacy import check_private


OWN_CALL = 0.5  # a probability


def models_of(config: DictConfig) -> dict[str, list[str]]:
    """Label: the evaluation runs of a model, by its name among `separation.models`."""
    listed = config.model_pairs.models
    named = {
        str(m.label): [str(run) for run in config.separation.models[m.of].eval_runs]
        for m in listed
    }
    assert len(named) == len(listed), "a label is named twice"
    assert all(named.values()), "a model without an evaluation run"
    return named


def pairs_of(config: DictConfig) -> list[tuple[str, str]]:
    """(model, reference) of every pair; both are models that are read."""
    named = models_of(config)
    pairs = [(str(p.model), str(p.reference)) for p in config.model_pairs.pairs]
    unknown = {m for pair in pairs for m in pair} - set(named)
    assert not unknown, f"pairs of models that are not read: {sorted(unknown)}"
    return pairs


def average_scores(
    config: DictConfig, n: sbd.Nuclei
) -> dict[str, list[NDArray[np.float32]]]:
    """Label of every model that is an average: per run its score of every nucleus.

    The scores of the runs named under `of`, averaged over the list of neighbors of every
    nucleus (`average.dilation`), once or repeatedly (`average.passes`), as `neighbor_average`
    takes it: the probability or the logit (`neighbor_average.averaged`) over lists of
    `neighbor_average.k` nuclei among the evaluated nuclei of the slide, the nucleus itself
    among them. The lists are taken once for all these models. An average of logits is
    returned as its probability, so the own call stays a probability of one half.
    """
    listed = [m for m in config.model_pairs.models if m.get("average") is not None]
    found: dict[str, list[NDArray[np.float32]]] = {}
    if not listed:
        return found
    cfg, clip = config.neighbor_average, float(config.logit_clip)
    scale = str(cfg.averaged)
    runs = {
        of: [str(run) for run in config.separation.models[of].eval_runs]
        for of in dict.fromkeys(str(m.of) for m in listed)
    }
    over = {
        "k": int(cfg.k),
        "workers": int(cfg.workers),
        "dilations": sorted({int(m.average.dilation) for m in listed}),
        "passes": sorted({int(m.average.passes) for m in listed}),
    }
    p = [sbd.probabilities(config, n, run) for of in runs for run in runs[of]]
    v = na.on_scale(fr.to_logit(np.stack(p, 1), clip), scale)
    taken = na.slide_averages(
        OmegaConf.create(over), n.xy, v, n.slide, len(n.slide_ids)
    )
    first = dict(zip(runs, np.cumsum([0, *map(len, runs.values())]), strict=False))
    for m in listed:
        d = over["dilations"].index(int(m.average.dilation))
        q = over["passes"].index(int(m.average.passes))
        lo = int(first[str(m.of)])
        a = taken[d, q, :, lo : lo + len(runs[str(m.of)])]
        found[str(m.label)] = list((a if scale == na.PROBABILITY else expit(a)).T)
    print(f"averaged over the lists: {len(found)} models, the {scale}", flush=True)
    return found


def mean_of_runs(read: list[dict[str, rbt.Readings]]) -> dict[str, rbt.Readings]:
    """Per threshold the mean of the runs' readings, value and resamples alike."""
    return {
        where: {
            key: np.mean([r[where][key] for r in read], 0) for key in read[0][where]
        }
        for where in read[0]
    }


def by_threshold(
    of_model: dict[str, dict[str, rbt.Readings]],
) -> dict[str, dict[str, rbt.Readings]]:
    """Model: threshold: readings, turned into threshold: model: readings."""
    wheres = next(iter(of_model.values()))
    return {w: {label: read[w] for label, read in of_model.items()} for w in wheres}


def analyze(config: DictConfig, n: sbd.Nuclei, out: Path) -> None:
    """Writes the tables of all models to `out`: models, regions, readings, control and rules."""
    assert str(config.regions.classes) == rr.BINARY, "the classes of a table are binary"
    regions = rr.regions_of(config, n, rr.classes_of(config, n))
    ranks = rr.random_ranks(regions, int(config.regions.control_seed))
    print(f"regions: {len(regions.slide)}, read: {int(regions.read.sum())}", flush=True)
    of_model: dict[str, dict[str, rbt.Readings]] = {}
    at_random: dict[str, dict[str, rbt.Readings]] = {}
    rows = []
    averaged = average_scores(config, n)
    for label, runs in models_of(config).items():
        read = []
        scores = averaged.pop(label, None) or (
            sbd.probabilities(config, n, run) for run in runs
        )
        for i, score in enumerate(scores):
            p = score.astype(np.float64)
            at = {rr.HALF: OWN_CALL}
            *both, used = rr.read_scores(config, n, n.weights, regions, ranks, p, at)
            read.append(both)
            called = {
                f"called at {where}": float((p >= t).mean())
                for where, t in used.items()
            }
            thresholds = {f"threshold, {where}": t for where, t in used.items()}
            rows.append({"model": label, "run": i, **thresholds, **called})
        of_model[label] = mean_of_runs([model for model, _ in read])
        at_random[label] = mean_of_runs([control for _, control in read])
        print(f"{label}: read ({len(runs)} runs)", flush=True)

    pairs = rr.pairs_and_trends(config, by_threshold(of_model), pairs_of(config))
    control = mp.pairs_of(config, by_threshold(at_random), pairs=[])
    rules = rr.rules_read(config, pairs)
    pd.DataFrame(rows).to_csv(out / "models.csv", index=False)
    rr.group_table(config, regions).to_csv(out / "regions.csv", index=False)
    rr.named_by_regions(pairs).to_csv(out / "regions_by_runs.csv", index=False)
    rr.named_by_regions(control).to_csv(out / "control.csv", index=False)
    rr.named_by_regions(rules).to_csv(out / "rules.csv", index=False)
    checks = {
        "cohort": str(config.separation.cohort),
        "slides": len(n.slide_ids),
        "nuclei": len(n.y),
        "carcinoma_nuclei": int((n.y == 1).sum()),
        "resamples": len(n.weights),
        "regions": len(regions.slide),
        "regions_read": int(regions.read.sum()),
        "nuclei_of_regions_read": int(regions.nuclei[regions.read].sum()),
        "classes_of_the_placement": len(regions.carcinoma),
        "table_rate": config.regions.get("table_rate"),
    }
    if any(m.get("average") is not None for m in config.model_pairs.models):
        cfg = config.neighbor_average
        checks |= {"averaged": str(cfg.averaged), "list_length": int(cfg.k)}
    (out / "checks.json").write_text(json.dumps(checks, indent=1))
    print(f"{len(rules)} readings of {len(rr.rules_of(config))} rules written")


@with_cli_args(["+postprocessing=context_paper/regions_by_runs_mmci"])
@hydra.main(
    config_path="../../configs", config_name="postprocessing", version_base=None
)
@autolog
def main(config: DictConfig, logger: MLFlowLogger) -> None:
    pairs_of(config)  # stops here if a pair names a model that is not read
    with results_folder(logger) as out:
        n = sbd.COHORTS[str(config.separation.cohort)](config)
        analyze(config, n, out)
        runs = {run for of in models_of(config).values() for run in of}
        check_private(out, n.private, None if n.private else runs)


if __name__ == "__main__":
    main()
