r"""AUROC inside the same surroundings, for any models of either cohort (context paper, H1).

A carcinoma nucleus is compared only with benign nuclei whose surroundings hold the same share of
carcinoma (`environment_auroc.same_bin_vectors`, 100 bins). On PANDA the primary carcinoma nuclei
are those outside small foci, as in `environment_auroc`; all carcinoma nuclei are a second row. Models, comparisons and interactions
are those listed in the config, so new trainings only have to be added there. On the scale of the
AUROC and of d' = sqrt(2) probit(AUROC). On MMCI also for every patient alone.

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


def quantities(config: DictConfig, auroc: dict[str, NDArray]) -> list[tuple]:
    """(kind, name, scale, vector) of every model, comparison and interaction.

    Every vector holds the value of the test set, then those of the resamples. An interaction
    is the change along `step` minus the change along `against`; a step from null starts at 0.5.
    """
    sp, out = config.separation, []
    half = np.full(len(next(iter(auroc.values()))), 0.5)
    for scale in SCALES:
        v = {name: on_scale(x, scale) for name, x in auroc.items()}
        start = on_scale(half, scale)
        out += [("model", name, scale, x) for name, x in v.items()]
        for c in sp.comparisons:
            name = f"{c.model} - {c.reference}"
            out.append((str(c.kind), name, scale, v[c.model] - v[c.reference]))
        for c in sp.get("interactions") or []:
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
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The quantities with their intervals, and the values of the single patients.

    The patients are read as further rows of the resampling weights: one patient, its slides once.
    """
    ss, level = config.same_surroundings, float(config.separation.ci_level)
    B = len(n.weights)
    labels, one_hot = patients or ([], n.weights[:0])
    W = np.concatenate([n.weights, one_hot])
    nuc = {"slide": n.slide, "share": share}
    carcinoma = {**(n.positives or {}), sbd.ALL_CARCINOMA: n.y == 1}
    pops = {**carcinoma, **n.negatives}
    rows, single = [], []
    for positives, negatives in product(carcinoma, n.negatives):
        pair = {"positives": positives, "negatives": negatives}
        for r, of_nuclei in share.items():
            by_score = scores | {em.SHARE_SCORE: of_nuclei.astype(np.float64)}
            vectors = em.same_bin_vectors(
                nuc, pops, W, r, int(ss.bins), pair, by_score, int(ss.score_bins)
            )
            info = {"positives": positives, "negatives": negatives}
            info |= {"radius_um": r, "bins": int(ss.bins)}
            auroc = {k: v[em.SAME_BIN_AUROC] for k, v in vectors.items()}
            for kind, name, scale, x in quantities(config, auroc):
                key = {**info, "kind": kind, "name": name, "scale": scale}
                lo, hi = percentile_interval(x[1 : B + 1], level)
                rows.append({**key, "value": float(x[0]), "lo": lo, "hi": hi})
                single += [
                    {**key, "patient": patient, "value": float(value)}
                    for patient, value in zip(labels, x[B + 1 :], strict=True)
                ]
            print(f"{positives}, {negatives}, {r:g} um", flush=True)
    return pd.DataFrame(rows), pd.DataFrame(single)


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
        scores = {
            name: np.mean(
                [
                    sbd.probabilities(config, n, r).astype(np.float64)
                    for r in m.eval_runs
                ],
                axis=0,
            )
            for name, m in sp.models.items()
        }
        patients = None
        if sp.cohort == "mmci":
            patients = mp.patient_rows(config, sbd.mmci_slides(config))
        table, single = tables(config, n, share, scores, patients)
        table.to_csv(out / "same_surroundings_auroc.csv", index=False)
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
