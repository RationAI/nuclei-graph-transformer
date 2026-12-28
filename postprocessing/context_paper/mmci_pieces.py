"""Tumour pieces in exchanged surroundings on the MMCI test set (context paper).

The second cohort of `postprocessing.context_paper.piece_size_sweep`, with its pieces, donors,
workers and tables. Labels follow the final MMCI rule of the thesis, donors come from other
patients, and the intervals resample patients. Definitions and expectations: the config.

Stages: prepare (features, labels and carcinoma shares of every test nucleus, on disk), units,
build and predict_comparisons as in the size sweep (the logits are logged to the run, which the
config then names), analyze (tables, and the stated expectations of `sweep.rules` with what
was read for each).

    python -m postprocessing.context_paper.mmci_pieces
"""

import json
from pathlib import Path
from typing import NamedTuple

import hydra
import numpy as np
import pandas as pd
from numpy.typing import NDArray
from omegaconf import DictConfig, open_dict
from rationai.mlkit import autolog, with_cli_args
from rationai.mlkit.lightning.loggers import MLFlowLogger
from scipy.special import logit

import postprocessing.context_paper.piece_size_sweep as ps
import postprocessing.context_paper.separation_by_distance as sbd
import postprocessing.transplants.context_transplant as ct_mod
from postprocessing.common import results_folder
from postprocessing.context_paper.reach_by_token import outcome
from postprocessing.privacy import check_private


PIECE, BENIGN_DONOR = (
    "piece",
    "T2",
)  # a rule reads all nuclei of the piece with a benign donor
NOT_READ = "not read"  # a rule whose models are not both among the comparisons


class Test(NamedTuple):
    """Every nucleus of the test slides in the order of the arrays (y = -1: not evaluated)."""

    cohort: ps.Cohort
    slide_ids: list[str]
    y: NDArray[np.int8]
    weights: NDArray[np.float64]  # patient resamples x slides
    private: list[str]


def load_test(config: DictConfig) -> Test:
    n = sbd.mmci_nuclei(config)
    slides = sbd.mmci_slides(config)
    first = next(iter(config.sweep.comparisons.values())).test_runs[0]
    every = sbd.mmci_predictions(config, n.slide_ids, first)
    assert every.groupby("slide")["key"].is_monotonic_increasing.all()
    y = np.full(len(every), -1, np.int8)
    y[n.kept] = n.y
    data = {
        "slides": slides,
        "slide": every["slide"].to_numpy(np.int64),
        "key": every["key"].to_numpy(),
        "y": y,
    }
    params = {
        "embedding_mode": "efd",
        "efd_order": int(config.ct.efd_order),
        "alpha": float(config.ct.alpha),
        "device": str(config.inference.device),
    }
    patient = pd.factorize(slides["patient_id"])[0]
    cohort = ps.Cohort(data, patient, params)
    return Test(cohort, n.slide_ids, y, n.weights, n.private)


def stage_prepare(config: DictConfig, test: Test) -> None:
    done = ct_mod.arrays_dir(config) / "done.json"
    if done.exists():
        return
    data = test.cohort.data
    features = ct_mod.base_dir(config, "cache", "features")
    job = {
        "mode": "features",
        "slides": ct_mod.slides_table(config, data),
        "out_dir": str(features),
        **test.cohort.params,
    }
    shards = int(config.ct.shards_cpu)
    secs = ct_mod.run_shards(config, str(config.ct.commit), job, "features", shards)
    info = ct_mod.write_arrays(config, data, features)
    xy = ct_mod.load_array(config, "xy", mmap=False)
    ct_mod.write_shares(config, xy, data["y"], data["slide"])
    done.write_text(json.dumps(info | {"features_s": secs}, indent=1))


def operating_points(config: DictConfig, test: Test) -> pd.DataFrame:
    """The threshold (logit) of every seed of every model, also set in the config.

    All seeds are read at the same false-positive rate over the evaluated benign test nuclei:
    the one of the thesis model's seed-mean score at its validation threshold.
    """

    def scores(run: str) -> NDArray:
        p = sbd.mmci_predictions(config, test.slide_ids, run)["p"].to_numpy(np.float64)
        return p[test.y == 0]

    thesis = np.mean([scores(r) for r in config.thesis.eval_runs], axis=0)
    rate = float((thesis >= float(config.thesis.validation_threshold)).mean())
    clip = float(config.probability_clip)
    rows = []
    for name, c in config.sweep.comparisons.items():
        at = [np.quantile(scores(r), 1 - rate) for r in c.test_runs]
        thresholds = [float(logit(np.clip(t, clip, 1 - clip))) for t in at]
        with open_dict(config):
            c.thresholds = thresholds
        for seed, (run, t) in enumerate(zip(c.test_runs, thresholds, strict=True), 1):
            rows.append(
                {
                    "model": name,
                    "seed": seed,
                    "evaluation_run": run,
                    "false_positive_rate": rate,
                    "threshold_logit": t,
                }
            )
    return pd.DataFrame(rows)


def whole_slide_check(
    config: DictConfig, test: Test, meta: pd.DataFrame
) -> dict[str, dict[str, float]]:
    """Per model the logits of the pieces in their own surroundings against the stored ones.

    A crop of the original tissue gives almost the score of the whole slide, so a low
    correlation would mean a wrong checkpoint, feature or code version.
    """
    own = meta.loc[meta["condition"] == "none", "crop_id"]
    clip = float(config.probability_clip)
    out = {}
    for name, c in config.sweep.comparisons.items():
        z, cols, _ = ps.comparison_logits(config, name)
        z = z[z["crop_id"].isin(own) & (z["role"] == ps.TARGET)]
        z = z.drop_duplicates("gid", keep="last")  # the largest piece of the seed
        for col, run in zip(cols, c.test_runs, strict=True):
            p = sbd.mmci_predictions(config, test.slide_ids, run)["p"].to_numpy(float)
            stored = logit(np.clip(p[z["gid"].to_numpy()], clip, 1 - clip))
            crop = z[col].to_numpy(np.float64)
            out[col] = {
                "nuclei": len(z),
                "pearson_r": float(np.corrcoef(crop, stored)[0, 1]),
                "median_abs_difference": float(np.median(np.abs(crop - stored))),
            }
    return out


def patient_rows(config: DictConfig, slides: pd.DataFrame) -> tuple[list[str], NDArray]:
    """The thesis label of every patient and its slides as a row of weights (one of each)."""
    mapping = pd.read_csv(config.patient_label_mapping, dtype=str)
    label_of = dict(zip(mapping["patient_id"], mapping["thesis_label"], strict=True))
    label = slides["patient_id"].map(label_of)
    assert label.notna().all(), "a patient without a thesis label"
    labels = sorted(label.unique(), key=lambda x: int(x[1:]))
    return labels, np.stack([(label == x).to_numpy(np.float64) for x in labels])


def per_patient(config: DictConfig, patients: dict) -> pd.DataFrame:
    """Every patient's recall by size and critical size, of each model and against the others.

    `patients`: model -> patient labels and the curves of `ps.recall_tables` whose resamples are
    the single patients. The effects to show beside the patient-bootstrap intervals.
    """
    ms, level = ps.sizes(config), float(config.sweep.recall_levels[0])
    parts = []
    for name, (labels, curves) in patients.items():
        for (_, nuclei, condition, R), (_, reps) in curves.items():
            for patient, r in zip(labels, reps, strict=True):
                size = ps.crossing_size(ms, r, level)
                parts.append(
                    pd.DataFrame(
                        {
                            "model": name,
                            "patient": patient,
                            "nuclei_set": nuclei,
                            "condition": condition,
                            "surroundings_replaced": ps.radius_label(config, R),
                            "quantity": ["critical size", *["recall"] * len(ms)],
                            "piece_nuclei": [np.nan, *ms],
                            "value": [size, *r],
                        }
                    )
                )
    table = pd.concat(parts, ignore_index=True)
    keys = [c for c in table if c not in ("model", "value")]
    pairs = []
    for a, b in ps.model_pairs(config):
        x, y = (table[table["model"] == m].drop(columns="model") for m in (a, b))
        both = x.merge(y, on=keys, suffixes=("", "_reference"), validate="1:1")
        with np.errstate(invalid="ignore"):
            both["difference"] = both["value"] - both["value_reference"]
            both["ratio"] = (both["value"] / both["value_reference"]).where(
                both["quantity"] == "critical size"
            )
        pairs.append(both.assign(model=a, reference=b))
    single = table.assign(reference="")
    return pd.concat([single, *pairs], ignore_index=True)


def rule_table(config: DictConfig, paired: pd.DataFrame) -> pd.DataFrame:
    """The stated expectations (`sweep.rules`) with what was read for each.

    A rule names a model and its reference, a quantity of `paired` (the paired differences of
    every pair of models), the surroundings that benign tissue replaces, and the bounds of the
    difference or of the ratio. It is read on all nuclei of the piece. The interval is the one
    of the patient resamples in which both models cross; a rule holds if it lies inside the
    bounds, fails if it lies outside, and is undecided otherwise. A rule whose pair of models is
    not compared (a model that is not trained yet) is listed as not read.
    """
    pairs = set(ps.model_pairs(config))
    rows = []
    for rule in config.sweep.get("rules") or []:
        inside = tuple(float(b) for b in rule.inside)
        scale = str(rule.scale)
        assert scale in ("difference", "ratio"), rule
        row = {
            "rule": str(rule.rule),
            "model": str(rule.model),
            "reference": str(rule.reference),
            "quantity": str(rule.quantity),
            "replaced": str(rule.replaced),
            "scale": scale,
            "inside": list(inside),
        }
        if (row["model"], row["reference"]) not in pairs:
            rows.append(row | {"read": NOT_READ})
            continue
        chosen = paired[
            (paired["model"] == row["model"])
            & (paired["reference"] == row["reference"])
            & (paired["nuclei_set"] == PIECE)
            & (paired["condition"] == BENIGN_DONOR)
            & (paired["quantity"] == row["quantity"])
            & (paired["surroundings_replaced"] == row["replaced"])
        ]
        assert len(chosen) == 1, (dict(rule), len(chosen))
        r = chosen.iloc[0]
        lo, hi = (float(r.get(f"{scale}_{end}", np.nan)) for end in ("lo", "hi"))
        rows.append(
            row
            | {
                "value": float(r.get(scale, np.nan)),
                "lo": lo,
                "hi": hi,
                "resamples_compared": float(r["resamples_compared"]),
                "read": outcome(lo, hi, inside),
            }
        )
    columns = [
        *("rule", "model", "reference", "quantity", "replaced", "scale"),
        *("value", "lo", "hi", "resamples_compared", "inside", "read"),
    ]
    return pd.DataFrame(rows, columns=columns)


def stage_analyze(config: DictConfig, test: Test, out: Path) -> None:
    units_dir = ps.sweep_dir(config, "units")
    units = pd.read_parquet(units_dir / "units.parquet")
    members = pd.read_parquet(units_dir / "members.parquet")
    meta, W = ps.load_crops(config), test.weights
    recall, critical, curves, patients = [], [], {}, {}
    label, one_hot = patient_rows(config, test.cohort.data["slides"])
    for name in ps.model_names(config):
        z, cols, thr = ps.model_logits(config, name, None)
        pt, _ = ps.piece_table(config, ps.seed_mean(z, cols), meta, units, members)
        at = {"model": float(np.mean(thr))}
        scores, crit, curves[name] = ps.recall_tables(config, pt, units, W, at)
        recall.append(scores.drop(columns="head").assign(model=name))
        critical.append(crit.drop(columns="head").assign(model=name))
        seen = one_hot[:, pt["row"].unique()].any(1)
        by_patient = ps.recall_tables(config, pt, units, one_hot[seen], at)[2]
        patients[name] = [x for x, s in zip(label, seen, strict=True) if s], by_patient
    per_seed, gap = ps.per_seed_tables(config, None, meta, units, members, W)
    composition = ps.composition(config, meta)
    tables = {
        "recall_by_size": pd.concat(recall),
        "critical_size": pd.concat(critical),
        "paired_differences": pd.concat(
            [
                ps.paired_differences(config, curves[a], curves[b]).assign(
                    model=a, reference=b
                )
                for a, b in ps.model_pairs(config)
            ]
        ),
        "per_patient": per_patient(config, patients),
        "recall_per_seed": per_seed,
        "donor_gap_per_seed": gap,
        "piece_auroc_near_benign": ps.piece_auroc(config, None, meta, units, W),
        "piece_and_neighbours": ps.neighbour_table(
            config, None, meta, units, members, W
        ),
        "crop_composition": ps.composition_table(config, composition, units),
    }
    tables["rules"] = rule_table(config, tables["paired_differences"])
    for name, table in tables.items():
        table.to_csv(out / f"{name}.csv", index=False)
    slide = units.drop_duplicates("seed_index")["row"].to_numpy()
    seeds = np.bincount(np.unique(test.cohort.patient[slide], return_inverse=True)[1])
    checks = {
        "units": json.loads((units_dir / "units.json").read_text()),
        "seeds_per_patient": sorted(seeds.tolist(), reverse=True),
        "own_surroundings_against_stored_predictions": whole_slide_check(
            config, test, meta
        ),
    }
    (out / "checks.json").write_text(json.dumps(checks, indent=1))


@with_cli_args(["+postprocessing=context_paper/mmci_pieces"])
@hydra.main(
    config_path="../../configs", config_name="postprocessing", version_base=None
)
@autolog
def main(config: DictConfig, logger: MLFlowLogger) -> None:
    with results_folder(logger) as out:
        test = load_test(config)
        operating_points(config, test).to_csv(out / "thresholds.csv", index=False)
        for stage in config.stages:
            print(f"== {stage}", flush=True)
            if stage == "prepare":
                stage_prepare(config, test)
            elif stage == "units":
                ps.stage_units(config, test.cohort)
            elif stage == "build":
                ps.stage_build(config, test.cohort)
            elif stage == "predict_comparisons":
                ps.stage_predict_comparisons(config, test.cohort, out)
            else:
                stage_analyze(config, test, out)
        check_private(out, test.private)


if __name__ == "__main__":
    main()
