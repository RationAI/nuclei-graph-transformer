r"""AUROC inside the same surroundings, for any models of either cohort (context paper, H1).

A carcinoma nucleus is compared only with benign nuclei whose surroundings hold the same share of
carcinoma (`environment_auroc.same_bin_vectors`, 100 bins). On PANDA the primary carcinoma nuclei
are those outside small foci, as in `environment_auroc`; all carcinoma nuclei are a second row. Models, comparisons and interactions
are those listed in the config, so new trainings only have to be added there. On the scale of the
AUROC and of d' = sqrt(2) probit(AUROC). On MMCI also for every patient alone.

A model with several trainings is read by the mean of their scores. For the models of
`same_surroundings.per_seed` every training is also read by itself, and the model as the mean
of the AUROC of its trainings, as `reach_by_token` reads a cell (per_seed_auroc.csv): the mean
score is an ensemble and separates better than a single training does.

    python -m postprocessing.context_paper.same_surroundings
    python -m postprocessing.context_paper.same_surroundings \
        postprocessing=context_paper/same_surroundings_mmci
"""

import json
from itertools import product

import hydra
import numpy as np
import pandas as pd
from numpy.typing import NDArray
from omegaconf import DictConfig
from rationai.mlkit import autolog, with_cli_args
from rationai.mlkit.lightning.loggers import MLFlowLogger

import postprocessing.context_paper.environment_auroc as em
import postprocessing.context_paper.mmci_pieces as mp
import postprocessing.context_paper.separation_by_distance as sbd
import postprocessing.transplants.context_transplant as ct_mod
from postprocessing.common import results_folder
from postprocessing.context_paper.environment_sources import D_PRIME, on_scale
from postprocessing.privacy import check_private
from postprocessing.stats import percentile_interval


SCALES = (em.AUROC, D_PRIME)


SEED = "{model}, training {k}"  # a single training of a model of `per_seed`
MEAN_OF_SEEDS = "per_seed_auroc.csv"


def quantities(
    config: DictConfig, auroc: dict[str, NDArray], among: bool = False
) -> list[tuple]:
    """(kind, name, scale, vector) of every model, comparison and interaction.

    Every vector holds the value of the test set, then those of the resamples. An interaction
    is the change along `step` minus the change along `against`; a step from null starts at 0.5.
    `among`: only the comparisons and interactions between the models of `auroc`.
    """
    sp, out = config.separation, []
    half = np.full(len(next(iter(auroc.values()))), 0.5)

    def known(*names: str | None) -> bool:
        return not among or all(name is None or name in auroc for name in names)

    for scale in SCALES:
        v = {name: on_scale(x, scale) for name, x in auroc.items()}
        start = on_scale(half, scale)
        out += [("model", name, scale, x) for name, x in v.items()]
        for c in sp.comparisons:
            if not known(c.model, c.reference):
                continue
            name = f"{c.model} - {c.reference}"
            out.append((str(c.kind), name, scale, v[c.model] - v[c.reference]))
        for c in sp.get("interactions") or []:
            if not known(*c.step, *c.against):
                continue
            change = [
                v[after] - (start if before is None else v[before])
                for before, after in (c.step, c.against)
            ]
            out.append(("interaction", str(c.name), scale, change[0] - change[1]))
    return out


def tables(
    config: DictConfig,
    n: sbd.Nuclei,
    share: dict[float, NDArray],
    scores: dict[str, NDArray],
    patients: tuple[list[str], NDArray] | None,
    seeds: dict[str, list[NDArray]] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """The quantities with their intervals, the values of the single patients, and per seed.

    The patients are read as further rows of the resampling weights: one patient, its slides once.
    `seeds`: per model of `per_seed` the scores of its trainings; the third table holds every
    training, and the models as the means of the AUROC of their trainings with the comparisons
    and interactions between them.
    """
    seeds = seeds or {}
    alone = {
        SEED.format(model=model, k=k): score
        for model, of in seeds.items()
        for k, score in enumerate(of)
    }
    assert not set(alone) & set(scores)
    ss, level = config.same_surroundings, float(config.separation.ci_level)
    B = len(n.weights)
    labels, one_hot = patients or ([], n.weights[:0])
    W = np.concatenate([n.weights, one_hot])
    nuc = {"slide": n.slide, "share": share}
    carcinoma = {**(n.positives or {}), sbd.ALL_CARCINOMA: n.y == 1}
    pops = {**carcinoma, **n.negatives}
    rows, single, of_seeds = [], [], []
    for positives, negatives in product(carcinoma, n.negatives):
        pair = {"positives": positives, "negatives": negatives}
        for r, of_nuclei in share.items():
            by_score = scores | {em.SHARE_SCORE: of_nuclei.astype(np.float64)} | alone
            vectors = em.same_bin_vectors(
                nuc, pops, W, r, int(ss.bins), pair, by_score, int(ss.score_bins)
            )
            info = {"positives": positives, "negatives": negatives}
            info |= {"radius_um": r, "bins": int(ss.bins)}
            auroc = {k: v[em.SAME_BIN_AUROC] for k, v in vectors.items()}
            single_trainings = {k: auroc.pop(k) for k in alone}
            mean = {
                model: np.mean(
                    [
                        single_trainings[SEED.format(model=model, k=k)]
                        for k in range(len(of))
                    ],
                    axis=0,
                )
                for model, of in seeds.items()
            }
            read = [("training", k, em.AUROC, x) for k, x in single_trainings.items()]
            for kind, name, scale, x in read + (
                quantities(config, mean, True) if mean else []
            ):
                key = {**info, "kind": kind, "name": name, "scale": scale}
                lo, hi = percentile_interval(x[1 : B + 1], level)
                of_seeds.append({**key, "value": float(x[0]), "lo": lo, "hi": hi})
            for kind, name, scale, x in quantities(config, auroc):
                key = {**info, "kind": kind, "name": name, "scale": scale}
                lo, hi = percentile_interval(x[1 : B + 1], level)
                rows.append({**key, "value": float(x[0]), "lo": lo, "hi": hi})
                single += [
                    {**key, "patient": patient, "value": float(value)}
                    for patient, value in zip(labels, x[B + 1 :], strict=True)
                ]
            print(f"{positives}, {negatives}, {r:g} um", flush=True)
    return pd.DataFrame(rows), pd.DataFrame(single), pd.DataFrame(of_seeds)


@with_cli_args(["+postprocessing=context_paper/same_surroundings"])
@hydra.main(
    config_path="../../configs", config_name="postprocessing", version_base=None
)
@autolog
def main(config: DictConfig, logger: MLFlowLogger) -> None:
    ss, sp = config.same_surroundings, config.separation
    with results_folder(logger) as out:
        n = sbd.COHORTS[sp.cohort](config)
        radii = [float(r) for r in ss.radii_um]
        found, _ = ct_mod.shares_within(n.xy, n.y, n.slide, radii)
        share = {r: found[:, j] for j, r in enumerate(radii)}
        per_seed = [str(name) for name in ss.get("per_seed") or []]
        assert set(per_seed) <= set(sp.models), (
            "per_seed names a model that is not read"
        )
        scores, seeds = {}, {}
        for name, m in sp.models.items():
            of_runs = [sbd.probabilities(config, n, r) for r in m.eval_runs]
            scores[name] = np.mean(of_runs, axis=0, dtype=np.float64)
            if name in per_seed:
                seeds[name] = of_runs
        patients = None
        if sp.cohort == "mmci":
            patients = mp.patient_rows(config, sbd.mmci_slides(config))
        table, single, of_seeds = tables(config, n, share, scores, patients, seeds)
        table.to_csv(out / "same_surroundings_auroc.csv", index=False)
        if len(of_seeds):
            of_seeds.to_csv(out / MEAN_OF_SEEDS, index=False)
        if len(single):
            single.to_csv(out / "per_patient.csv", index=False)
        checks = {
            "carcinoma_nuclei": {
                sbd.ALL_CARCINOMA: int((n.y == 1).sum()),
                **{k: int(v.sum()) for k, v in (n.positives or {}).items()},
            },
            "benign_nuclei": {k: int(v.sum()) for k, v in n.negatives.items()},
            "nuclei_without_neighbours": {
                f"{r:g}": int(np.isnan(v).sum()) for r, v in share.items()
            },
            "models": {k: str(m.label) for k, m in sp.models.items()},
        }
        (out / "checks.json").write_text(json.dumps(checks, indent=1))
        runs = {r for m in sp.models.values() for r in m.eval_runs}
        check_private(out, n.private, None if n.private else runs)


if __name__ == "__main__":
    main()
