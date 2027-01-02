"""The surroundings added to a local model, for models named by their evaluation runs.

`explicit_surroundings` reads this on PANDA with what that cohort offers: labels of benign
epithelium, and validation slides on which scores are fitted and thresholds set. This module
reads the fixed form from what a table gives alone, as `regions_by_runs` does: the positions of
the nuclei, their labels of carcinoma and the stored scores. So it reads either cohort of
`separation_by_distance` (`separation.cohort`). Nothing is chosen or fitted here.

- A model (`model_pairs.models`: a label, and under `of` its name among `separation.models`) is
  the mean of the readings of its evaluation runs. With `surroundings` the term of
  `explicit_surroundings.surroundings_term`, the mean over the stated radii, is added to the
  stored logit of every nucleus, on request under the bound of `gated_reaches.smooth_bound`.
  With `joined` the stored logits of a second model come in by rule, run by run: their mean,
  an average in which the second has the weight `share`, or the second under the same bound
  after it is multiplied by `a`. A model without an
  evaluation run is left out with its pairs, so a config can name trainings that still run.
- The surroundings of a nucleus hold every nucleus that the model scored, also those that are
  left out of the evaluation (`Nuclei.kept`). What is read holds the evaluated nuclei only.
- The benign side is every evaluated nucleus that is no carcinoma, stroma included. Values are
  not comparable with those on benign epithelium.
- A model is read at its own call, a probability of one half, and at the threshold at which it
  calls `regions.table_rate` of the benign nuclei of the slides, all of them pooled.
- On request (`surroundings_by_runs.benign`) a model is read again with a part of the benign
  nuclei alone on the benign side, both for its threshold and for the separation: a population
  of the cohort (`Nuclei.negatives`), or the benign nuclei `APART`, with less than
  `groups.alone` carcinoma around them.
- A carcinoma focus is a set of carcinoma nuclei linked by steps of at most `link_um`.

Read are the separation without a threshold inside a slide and against slides without
carcinoma, the recall of isolated foci and of slides with little carcinoma, the recall of
carcinoma with hardly any carcinoma around it, and the share of benign nuclei called: of all,
on slides without carcinoma, and of those that lie among carcinoma. The resamples are those of
the cohort (patients on MMCI).

    python -m postprocessing.context_paper.surroundings_by_runs \
        postprocessing=context_paper/surroundings_by_runs_mmci
"""

import json
import multiprocessing as mp
from itertools import pairwise
from pathlib import Path
from typing import NamedTuple

import hydra
import numpy as np
import pandas as pd
from numpy.typing import NDArray
from omegaconf import DictConfig, OmegaConf
from rationai.mlkit import autolog, with_cli_args
from rationai.mlkit.lightning.loggers import MLFlowLogger
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

import postprocessing.context_paper.explicit_surroundings as explicit
import postprocessing.context_paper.gated_reaches as gated
import postprocessing.context_paper.local_prior_posthoc as lp
import postprocessing.context_paper.model_pairs as pairs_mod
import postprocessing.context_paper.natural_foci as nf
import postprocessing.context_paper.reach_by_token as rbt
import postprocessing.context_paper.regions_by_reach as rr
import postprocessing.context_paper.regions_by_runs as by_runs
import postprocessing.context_paper.separation_by_distance as sbd
import postprocessing.foci.foci_radboud as fr
from postprocessing.common import results_folder
from postprocessing.privacy import check_private


BENIGN = "benign nuclei"  # in place of `natural_foci.EPITHELIUM`
ALL_BENIGN = f"rate on all {BENIGN}"
NEGATIVE = f"rate on {BENIGN} of slides with {nf.NONE}"
SURROUNDED = f"rate on {BENIGN} surrounded by carcinoma"
ALONE = explicit.ALONE
APART = "benign nuclei with hardly any carcinoma around them"
MEAN, WEIGHTED, BOUND = "mean", "weighted average", "smooth bound"  # rules of `joined`
_G: dict = {}


class Tissue(NamedTuple):
    """Every nucleus that the models scored: its slide and position."""

    slide: NDArray[np.int64]
    xy: NDArray[np.float64]


class Reads(NamedTuple):
    """What the scores are read on.

    `benign`: per threshold the nuclei that it is set on and carcinoma is told from, and `sides`
    their slides. `share`: the carcinoma share (labels) among the other evaluated nuclei around a
    nucleus.
    """

    nuclei: sbd.Nuclei
    groups: dict[str, nf.Groups]
    benign: dict[str, NDArray[np.bool_]]
    sides: dict[str, nf.Sides]
    share: NDArray[np.float64]


# --------------------------------------------------------------------------
# The slides
# --------------------------------------------------------------------------


def linked_foci(n: sbd.Nuclei, link_um: float) -> NDArray[np.int64]:
    """The focus of every carcinoma nucleus, numbered within its slide; -1 for the others."""
    focus = np.full(len(n.y), -1, np.int64)
    ends = np.searchsorted(n.slide, np.arange(len(n.slide_ids) + 1))
    for lo, hi in pairwise(ends):
        own = lo + np.flatnonzero(n.y[lo:hi] == 1)
        if not len(own):
            continue
        near = cKDTree(n.xy[own]).query_pairs(link_um, output_type="ndarray")
        links = coo_matrix(
            (np.ones(len(near), bool), (near[:, 0], near[:, 1])), (len(own), len(own))
        )
        focus[own] = connected_components(links, directed=False)[1]
    return focus


def reads_of(config: DictConfig, n: sbd.Nuclei) -> Reads:
    """The groups and sides of `natural_foci`, with every other nucleus on the benign side."""
    cfg, slides = config.explicit_surroundings, len(n.slide_ids)
    carcinoma = n.slide[n.y == 1]
    foci = nf.foci_of(
        n,
        linked_foci(n, float(config.natural.link_um)),
        float(config.natural.alone_um),
    )
    kinds = nf.slide_kinds(config, np.bincount(carcinoma, minlength=slides))
    radius, cell = float(cfg.groups.radius_um), float(cfg.cell_um)
    share = explicit.share_around(n.slide, n.xy, n.y == 1, radius, cell)
    known = n.negatives | {APART: (n.y == 0) & (share < float(cfg.groups.alone))}
    benign = {rr.TABLE: n.y == 0}
    for name in config.surroundings_by_runs.benign:
        assert not (known[name] & (n.y == 1)).any(), name
        benign[str(name)] = known[name]
    return Reads(
        nuclei=n,
        groups=nf.natural_groups(*foci, carcinoma, slides),
        benign=benign,
        sides={
            where: nf.sides_of(config, kinds, carcinoma, n.slide[of])
            for where, of in benign.items()
        },
        share=share,
    )


def tissue_of(config: DictConfig, n: sbd.Nuclei, run: str) -> Tissue:
    """All nuclei that `run` scored; they are those of every run."""
    if n.kept.all():
        return Tissue(n.slide, n.xy)
    stored = sbd.stored_predictions(config, n, run)
    slide = stored["slide"].to_numpy().astype(np.int64)
    key = stored["key"].to_numpy()
    return Tissue(slide, sbd.positions(sbd.mmci_slides(config), slide, key))


# --------------------------------------------------------------------------
# The models
# --------------------------------------------------------------------------


def models_with_runs(config: DictConfig) -> DictConfig:
    """The config without the models whose trainings have no evaluation run yet, and their pairs."""
    config = config.copy()

    def exists(m: DictConfig) -> bool:
        of = [str(m.of)]
        of += [str(m.joined.far)] if m.get("joined") is not None else []
        return all(len(config.separation.models[name].eval_runs) for name in of)

    missing = [str(m.label) for m in config.model_pairs.models if not exists(m)]
    for label in missing:
        print(f"{label}: no evaluation run yet, not read", flush=True)
    config.model_pairs.models = [m for m in config.model_pairs.models if exists(m)]
    config.model_pairs.pairs = [
        p
        for p in config.model_pairs.pairs
        if not {str(p.model), str(p.reference)} & set(missing)
    ]
    return config


def with_surroundings(
    config: DictConfig, m: DictConfig, on: Tissue, z: NDArray
) -> NDArray[np.float64]:
    """The stored logits with what the model calls around every nucleus added."""
    terms = [
        explicit.surroundings_term(config, on.slide, on.xy, z, float(r))
        for r in m.radii_um
    ]
    term = float(m.strength) * np.mean(terms, axis=0)
    return gated.smooth_bound(z, term, 1.0) if m.bounded else z + term


def joined(m: DictConfig, near: NDArray, far: NDArray) -> NDArray[np.float64]:
    """Two stored logits per nucleus by a rule without anything fitted."""
    rule = str(m.rule)
    assert rule in (MEAN, WEIGHTED, BOUND), rule
    if rule != BOUND:
        share = 0.5 if rule == MEAN else float(m.share)
        return near + share * (far - near)
    return gated.smooth_bound(near, far, float(m.a))


def logits_of(
    config: DictConfig, n: sbd.Nuclei, on: Tissue, m: DictConfig, i: int
) -> NDArray[np.float64]:
    """The logits of the model's run `i` for the evaluated nuclei."""

    def stored(name: str) -> NDArray[np.float64]:
        run = str(config.separation.models[name].eval_runs[i])
        p = sbd.stored_predictions(config, n, run)["p"].to_numpy()
        assert np.isfinite(p).all() and len(p) == len(on.slide), run[:8]
        return fr.to_logit(p, float(config.explicit_surroundings.logit_clip)).astype(
            np.float64
        )

    z = stored(str(m.of))
    assert m.get("surroundings") is None or m.get("joined") is None, str(m.label)
    if m.get("surroundings") is not None:
        z = with_surroundings(config, m.surroundings, on, z)
    if m.get("joined") is not None:
        z = joined(m.joined, z, stored(str(m.joined.far)))
    return z[n.kept]


# --------------------------------------------------------------------------
# The readings
# --------------------------------------------------------------------------


def readings(
    config: DictConfig, on: Reads, z: NDArray, threshold: float, against: str = rr.TABLE
) -> rbt.Readings:
    """What is read of one run of a model at one threshold.

    The rates are those of all benign nuclei; `against` names the ones that the separation is
    read on.
    """
    cfg, n, W = config.explicit_surroundings.groups, on.nuclei, on.nuclei.weights
    carcinoma, benign = n.y == 1, n.y == 0
    found = (z[carcinoma] >= threshold).astype(np.float64)
    called = (z[benign] >= threshold).astype(np.float64)
    at = n.slide[benign]
    of_slide = nf.per_group(called, at, len(n.slide_ids))
    negative = np.flatnonzero(
        np.bincount(n.slide[carcinoma], minlength=len(n.slide_ids)) == 0
    )
    among = on.share[benign] >= float(cfg.surrounded)
    alone = on.share[carcinoma] < float(cfg.alone)
    read = rbt.natural_readings(config, on.groups, found, W)
    rates = {
        ALL_BENIGN: nf.over_slides(called, at, W),
        NEGATIVE: nf.over_slides(of_slide[negative], negative, W),
        SURROUNDED: nf.over_slides(called[among], at[among], W),
        ALONE: nf.over_slides(found[alone], n.slide[carcinoma][alone], W),
    }
    read |= {(name, rbt.UNTOUCHED): x for name, x in rates.items()}
    side = on.benign[against]
    parts = rbt.separation_readings(on.sides[against], z[carcinoma], z[side], W)
    return read | {
        (q.replace(nf.EPITHELIUM, BENIGN), replaced): x
        for (q, replaced), x in parts.items()
    }


def read_run(job: tuple[int, int]) -> tuple[dict, dict[str, rbt.Readings]]:
    """One run of one model: its thresholds and its readings at each of them."""
    config, on, tissue = (_G[k] for k in ("config", "on", "tissue"))
    m, n = config.model_pairs.models[job[0]], on.nuclei
    z = logits_of(config, n, tissue, m, job[1])
    rate = float(config.regions.table_rate)
    at = {rr.HALF: 0.0} | {
        where: float(lp.threshold_at_fpr(z[of], rate))
        for where, of in on.benign.items()
    }
    row = {"model": str(m.label), "run": job[1]}
    row |= {f"threshold, {where}": t for where, t in at.items()}
    return row, {
        where: readings(config, on, z, t, rr.TABLE if where == rr.HALF else where)
        for where, t in at.items()
    }


def units_table(on: Reads, config: DictConfig) -> pd.DataFrame:
    """How many slides, foci and nuclei each reading rests on."""
    n, cfg = on.nuclei, config.explicit_surroundings.groups
    lo, hi = (float(e) for e in config.natural.nuclei)
    rows = []
    for kind, g in on.groups.items():
        use = (g.nuclei >= lo) & (g.nuclei < hi)
        rows.append((kind, int(use.sum()), len(np.unique(g.slide[use]))))
    for name, use in (
        (ALONE, (n.y == 1) & (on.share < float(cfg.alone))),
        (SURROUNDED, (n.y == 0) & (on.share >= float(cfg.surrounded))),
    ):
        rows.append((name, int(use.sum()), len(np.unique(n.slide[use]))))
    for where, of in on.benign.items():
        rows.append((where, int(of.sum()), len(np.unique(n.slide[of]))))
        for kind, slides in on.sides[where].slides.items():
            name = f"slides with {kind}, separation, {where}"
            rows.append((name, len(slides), len(slides)))
    return pd.DataFrame(rows, columns=["of", "units", "slides"])


def rules_read(config: DictConfig, pairs: pd.DataFrame) -> pd.DataFrame:
    """The stated expectations with what was read (`reach_by_token.rule_table`).

    A rule may name the thresholds at which it is read (`at`). One whose models are not read
    here is listed as not read.
    """
    tables = []
    for rule in config.surroundings_by_runs.rules:
        named = OmegaConf.to_container(rule, resolve=True)
        assert isinstance(named, dict)
        at = [str(a) for a in named.pop("at", [])]
        if not (pairs["of"] == named["of"]).any():
            tables.append(pd.DataFrame([named | {"read": "not read"}]))
            continue
        kept = pairs[pairs["same_rate_on"].isin(at)] if at else pairs
        tables.append(rbt.rule_table(config, kept, rules=[OmegaConf.create(named)]))
    return pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()


def analyze(config: DictConfig, n: sbd.Nuclei, out: Path) -> None:
    """Writes models.csv, units.csv, pairs.csv, rules.csv and checks.json to `out`."""
    models = config.model_pairs.models
    runs = by_runs.models_of(config)
    for m in models:
        if m.get("joined") is not None:
            far = config.separation.models[m.joined.far].eval_runs
            assert len(far) == len(runs[str(m.label)]), "as many runs of both models"
    on = reads_of(config, n)
    units = units_table(on, config)
    print(units.to_string(index=False), flush=True)
    tissue = tissue_of(config, n, next(iter(runs.values()))[0])
    _G.update(config=config, on=on, tissue=tissue)
    jobs = [
        (k, i) for k, m in enumerate(models) for i in range(len(runs[str(m.label)]))
    ]
    rows, of_run = [], {label: [] for label in runs}
    with mp.get_context("fork").Pool(int(config.surroundings_by_runs.workers)) as pool:
        for row, read in pool.imap(read_run, jobs):
            rows.append(row)
            of_run[row["model"]].append(read)
            print(f"{row['model']}, run {row['run']}: read", flush=True)
    of_model = {label: by_runs.mean_of_runs(read) for label, read in of_run.items()}
    pairs = pairs_mod.pairs_of(
        config, by_runs.by_threshold(of_model), by_runs.pairs_of(config)
    ).drop(columns="bound")
    rules = rules_read(config, pairs.assign(bound=""))
    pd.DataFrame(rows).to_csv(out / "models.csv", index=False)
    units.to_csv(out / "units.csv", index=False)
    pairs.to_csv(out / "pairs.csv", index=False)
    if len(rules):
        rules.to_csv(out / "rules.csv", index=False)
    checks = {
        "cohort": str(config.separation.cohort),
        "slides": len(n.slide_ids),
        "nuclei_scored": len(tissue.slide),
        "nuclei_evaluated": len(n.y),
        "carcinoma_nuclei": int((n.y == 1).sum()),
        "resamples": len(n.weights),
        "table_rate": float(config.regions.table_rate),
    }
    (out / "checks.json").write_text(json.dumps(checks, indent=1))
    print(f"{len(rules)} readings of {len(config.surroundings_by_runs.rules)} rules")


@with_cli_args(["+postprocessing=context_paper/surroundings_by_runs_mmci"])
@hydra.main(
    config_path="../../configs", config_name="postprocessing", version_base=None
)
@autolog
def main(config: DictConfig, logger: MLFlowLogger) -> None:
    config = models_with_runs(config)
    by_runs.pairs_of(config)  # stops here if a pair names a model that is not listed
    with results_folder(logger) as out:
        n = sbd.COHORTS[str(config.separation.cohort)](config)
        analyze(config, n, out)
        runs = {run for of in by_runs.models_of(config).values() for run in of}
        check_private(out, n.private, None if n.private else runs)


if __name__ == "__main__":
    main()
