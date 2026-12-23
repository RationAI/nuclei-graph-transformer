"""Per-patient comparison of two attention designs on the MMCI test set.

Reads the stored test predictions of two models with three seeds each: the reference with the
proposed attention (RoVE) and the compared model with the exact-neighbor attention (RPV). Both
are read at the same pooled false-positive rate, that of the thesis model at its validation
threshold. Per patient (P1-P10 as in the thesis): recall, false-positive rate, AUROC inside the
patient and median logits. Over the patients with little and with extensive carcinoma: the means
of both models and their differences, with patient bootstrap intervals. Also the pooled AUPRC
and AUROC and how the scores follow the carcinoma share of a patient. The run first reproduces
the per-patient table of the thesis from the thesis runs, then judges the decision rule of the
config, which was fixed before the compared models were evaluated.

No training and no forward pass. The outputs name patients by the thesis labels only and are
checked for slide, patient and case ids before logging.

    python -m postprocessing.context_paper.mmci_attention_patients 'models.compared.eval_runs=[...]'
"""

import json
import re
from collections.abc import Callable, Iterable
from math import comb
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NamedTuple

import hydra
import numpy as np
import pandas as pd
from mlflow.artifacts import download_artifacts
from mlflow.entities import Run
from mlflow.tracking import MlflowClient
from numpy.typing import NDArray
from omegaconf import DictConfig, OmegaConf
from rationai.mlkit import autolog, with_cli_args
from rationai.mlkit.lightning.loggers import MLFlowLogger
from scipy.stats import binomtest

from postprocessing.common import logged_commit, results_folder
from postprocessing.predictions import (
    label_predictions,
    load_ignore,
    load_labels,
    load_patient_resamples,
    load_runs,
    model_config,
    run_config,
)
from postprocessing.privacy import FORBIDDEN, check_private
from postprocessing.stats import (
    METRICS,
    logit_grid,
    percentile_interval,
    replicate_runs,
    spearman,
    torch_metrics,
)
from postprocessing.test_results.common import load_evaluated_run


MODELS = ("reference", "compared")
# the thesis runs: they set the common rate and must reproduce the thesis
THESIS = "thesis"
CALLS = ("recall", "false_positive_rate")
# quantities whose difference between the models is given; median logits are given per model
# only, because the logits of separately trained models have no common scale
COMPARED = (*CALLS, "auroc_inside")
LEVELS = ("median_logit_carcinoma", "median_logit_benign")
NAMES = {
    "recall": "recall",
    "false_positive_rate": "false-positive rate",
    "auroc_inside": "AUROC inside the patient",
}
SPEARMAN = "Spearman of the carcinoma share with {}"
LEVEL_GAP = "median logit of {} nuclei, extensive minus little (class separations)"
SEPARATION = "class separation (logits; mean over the patients)"
CHECKPOINT = re.compile(r"/([0-9a-f]{32})/artifacts/checkpoints/epoch=(\d+)-step=\d+/")
RESUMED = re.compile(r"/([0-9a-f]{32})/artifacts/checkpoints/")
HOLDS, FAILS, OPEN = "holds", "does not hold", "no decision"
FILES = {
    "operating_points": "operating_points.csv",
    "per_patient": "per_patient.csv",
    "groups": "patient_groups.csv",
    "burden": "scores_and_carcinoma_share.csv",
    "pooled": "pooled.csv",
    "seeds": "seeds.csv",
    "other_rates": "patient_groups_at_other_rates.csv",
}


class Inputs(NamedTuple):
    """The evaluated nuclei and the patient resamples.

    `patient` holds each nucleus' row in `patients` (P1, P2, ...), `probs` the (seeds, nuclei)
    probabilities of the two MODELS and of the THESIS runs, `weights` the (resamples, patients)
    multiplicities.
    """

    y: NDArray[np.int8]
    patient: NDArray[np.int64]
    patients: list[str]
    probs: dict[str, NDArray[np.float32]]
    weights: NDArray[np.float64]


# --------------------------------------------------------------------------
# Scores and operating points
# --------------------------------------------------------------------------


def seed_mean(probs: NDArray) -> NDArray[np.float64]:
    """The score of a model: the mean of its seeds' probabilities (as the thesis thresholds)."""
    return probs.astype(np.float64).mean(0)


def to_logit(p: NDArray, clip: float) -> NDArray[np.float64]:
    p = np.clip(p.astype(np.float64), clip, 1.0 - clip)
    return np.log(p) - np.log1p(-p)


def rate_threshold(benign: NDArray, rate: float) -> float:
    """The (1 - rate) quantile of the benign scores; a nucleus at or above it is called."""
    assert 0.0 < rate < 1.0, f"pooled false-positive rate {rate} outside (0, 1)"
    return float(np.quantile(benign.astype(np.float64), 1.0 - rate))


def called(score: NDArray, threshold: float) -> NDArray[np.bool_]:
    return score.astype(np.float64) >= threshold


def common_rate(config: DictConfig, inputs: Inputs) -> tuple[float, str]:
    """The pooled false-positive rate at which both models are read, and where it comes from."""
    given = config.operating_point.common_rate
    if given is not None:
        return float(given), "given (operating_point.common_rate)"
    threshold = float(config.thesis.validation_threshold)
    benign = seed_mean(inputs.probs[THESIS])[inputs.y == 0]
    rate = float(called(benign, threshold).mean())
    return rate, f"the thesis model at its validation threshold {threshold:.4f}"


def operating_points(
    inputs: Inputs, scores: dict, rates: dict[str, float]
) -> pd.DataFrame:
    """Each model's threshold, pooled false-positive rate and pooled recall per target rate."""
    rows = []
    for name, rate in rates.items():
        for model in MODELS:
            score = scores[model]
            threshold = rate_threshold(score[inputs.y == 0], rate)
            calls = called(score, threshold)
            rows.append(
                {
                    "rate": name,
                    "target_rate": rate,
                    "model": model,
                    "threshold": threshold,
                    "pooled_false_positive_rate": float(calls[inputs.y == 0].mean()),
                    "pooled_recall": float(calls[inputs.y == 1].mean()),
                }
            )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Patients
# --------------------------------------------------------------------------


def patient_counts(inputs: Inputs) -> pd.DataFrame:
    n = len(inputs.patients)
    labeled = np.bincount(inputs.patient, minlength=n)
    carcinoma = np.bincount(inputs.patient[inputs.y == 1], minlength=n)
    return pd.DataFrame(
        {
            "patient": inputs.patients,
            "labeled_nuclei": labeled,
            "carcinoma_nuclei": carcinoma,
            "prevalence": carcinoma / labeled,
        }
    )


def patient_calls(inputs: Inputs, score: NDArray, threshold: float) -> pd.DataFrame:
    """Recall and false-positive rate of every patient at `threshold`."""
    calls, n = called(score, threshold), len(inputs.patients)
    out = {}
    for name, label in zip(CALLS, (1, 0), strict=True):
        of_class = inputs.y == label
        total = np.bincount(inputs.patient[of_class], minlength=n)
        hits = np.bincount(inputs.patient[of_class & calls], minlength=n)
        with np.errstate(invalid="ignore", divide="ignore"):
            out[name] = hits / total
    return pd.DataFrame(out)


def patient_ranking(inputs: Inputs, probs: NDArray, clip: float) -> pd.DataFrame:
    """Per patient: AUROC inside (mean of the seeds) and median logits of the seed-mean score."""
    logit, rows = to_logit(seed_mean(probs), clip), []
    for i in range(len(inputs.patients)):
        of_patient = inputs.patient == i
        y, z = inputs.y[of_patient], logit[of_patient]
        inside = np.nan
        if 0 < int((y == 1).sum()) < len(y):
            seeds = [torch_metrics(y, p[of_patient])["AUROC"] for p in probs]
            inside = float(np.mean(seeds))
        rows.append(
            {
                "auroc_inside": inside,
                LEVELS[0]: float(np.median(z[y == 1])) if (y == 1).any() else np.nan,
                LEVELS[1]: float(np.median(z[y == 0])) if (y == 0).any() else np.nan,
            }
        )
    return pd.DataFrame(rows)


def per_patient(
    inputs: Inputs, scores: dict, thresholds: dict[str, float], clip: float
) -> pd.DataFrame:
    """One row per patient: counts, both models' quantities and compared minus reference."""
    table = patient_counts(inputs)
    for model in MODELS:
        values = pd.concat(
            [
                patient_calls(inputs, scores[model], thresholds[model]),
                patient_ranking(inputs, inputs.probs[model], clip),
            ],
            axis=1,
        )
        table = table.join(values.add_suffix(f"_{model}"))
    for quantity in COMPARED:
        table[f"{quantity}_difference"] = (
            table[f"{quantity}_compared"] - table[f"{quantity}_reference"]
        )
    return table


# --------------------------------------------------------------------------
# Groups of patients
# --------------------------------------------------------------------------


def weighted_mean(values: NDArray, weights: NDArray) -> NDArray[np.float64]:
    """Each resample's mean of `values` with its multiplicities; NaN without any patient."""
    total = weights.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(total > 0, weights @ values / total, np.nan)


def sign_p(differences: NDArray) -> float:
    """Two-sided exact sign test of the non-zero differences; 1 without any."""
    higher, lower = int((differences > 0).sum()), int((differences < 0).sum())
    if higher + lower == 0:
        return 1.0
    return float(binomtest(higher, higher + lower, 0.5).pvalue)


def group_rows(
    table: pd.DataFrame,
    groups: dict[str, list[str]],
    weights: NDArray,
    level: float,
    quantities: tuple[str, ...] = COMPARED,
) -> pd.DataFrame:
    """Per group and quantity: the mean over its patients of both models and of the difference.

    The interval resamples the patients of the group (with the multiplicities of the patient
    resamples); the thresholds stay those of the whole test set.
    """
    patients, rows = table["patient"].tolist(), []
    for group, members in groups.items():
        index = [patients.index(p) for p in members]
        for quantity in quantities:
            ref = table[f"{quantity}_reference"].to_numpy(float)[index]
            cmp = table[f"{quantity}_compared"].to_numpy(float)[index]
            replicates = weighted_mean(cmp - ref, weights[:, index])
            lo, hi = percentile_interval(replicates, level)
            rows.append(
                {
                    "group": group,
                    "group_size": len(index),
                    "quantity": quantity,
                    "reference": float(ref.mean()),
                    "compared": float(cmp.mean()),
                    "difference": float((cmp - ref).mean()),
                    "ci_lo": lo,
                    "ci_hi": hi,
                    "resamples_with_the_group": int(np.isfinite(replicates).sum()),
                    "patients_higher": int((cmp > ref).sum()),
                    "patients_lower": int((cmp < ref).sum()),
                    "sign_p": sign_p(cmp - ref),
                }
            )
    return pd.DataFrame(rows)


def burden_values(
    table: pd.DataFrame, model: str, rows: NDArray, groups: dict[str, list[int]]
) -> dict[str, float]:
    """How one model's scores follow the carcinoma share, over the patients `rows`.

    `rows` may repeat patients (a resample). Rank correlations of the share with recall,
    false-positive rate and the AUROC inside; and the gap between the patient groups in the
    median logit of each class, in units of the model's class separation (the mean over the
    patients of median carcinoma logit - median benign logit).
    """

    def column(name: str) -> NDArray:
        return table[f"{name}_{model}"].to_numpy(float)[rows]

    share = table["prevalence"].to_numpy(float)[rows]
    out = {SPEARMAN.format(NAMES[q]): spearman(share, column(q)) for q in COMPARED}
    separation = float(np.mean(column(LEVELS[0]) - column(LEVELS[1])))
    high, low = (np.isin(rows, groups[g]) for g in ("extensive", "little"))
    for name, level in zip(("carcinoma", "benign"), LEVELS, strict=True):
        gap = np.nan
        if high.any() and low.any():
            gap = column(level)[high].mean() - column(level)[low].mean()
        out[LEVEL_GAP.format(name)] = float(gap / separation)
    return out | {SEPARATION: separation}


def burden_rows(
    table: pd.DataFrame, groups: dict[str, list[str]], weights: NDArray, level: float
) -> pd.DataFrame:
    """`burden_values` of both models and compared minus reference, with patient intervals."""
    patients = table["patient"].tolist()
    index = {g: [patients.index(p) for p in members] for g, members in groups.items()}
    everyone = np.arange(len(patients))
    samples = [np.repeat(everyone, c) for c in weights.astype(np.int64)]
    with np.errstate(invalid="ignore", divide="ignore"):
        point = {m: burden_values(table, m, everyone, index) for m in MODELS}
        reps = {
            m: pd.DataFrame([burden_values(table, m, s, index) for s in samples])
            for m in MODELS
        }
    rows = []
    for statistic in point["reference"]:
        values = {
            m: (point[m][statistic], reps[m][statistic].to_numpy()) for m in MODELS
        }
        if statistic != SEPARATION:  # a model's own scale: no difference between models
            values["difference"] = tuple(
                c - r
                for c, r in zip(values["compared"], values["reference"], strict=True)
            )
        for model, (value, replicates) in values.items():
            lo, hi = percentile_interval(replicates, level)
            rows.append(
                {
                    "statistic": statistic,
                    "model": model,
                    "value": float(value),
                    "ci_lo": lo,
                    "ci_hi": hi,
                }
            )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Pooled accuracy and seeds
# --------------------------------------------------------------------------


def pooled_rows(
    inputs: Inputs, exact: dict[str, list[dict]], histogram: dict, level: float
) -> tuple[pd.DataFrame, dict]:
    """Pooled AUPRC and AUROC: seed means, their difference and its patient bootstrap interval."""
    runs = np.concatenate([inputs.probs[m] for m in MODELS])
    of_runs = [*exact["reference"], *exact["compared"]]
    n_ref = len(exact["reference"])
    grid = logit_grid(runs, inputs.y, of_runs, **histogram)
    replicates = replicate_runs(runs, inputs.y, inputs.patient, inputs.weights, grid)
    rows = []
    for metric in METRICS:
        seeds = np.array([run[metric] for run in of_runs])
        reps = replicates[metric]
        lo, hi = percentile_interval(reps[n_ref:].mean(0) - reps[:n_ref].mean(0), level)
        rows.append(
            {
                "metric": metric,
                "reference": float(seeds[:n_ref].mean()),
                "compared": float(seeds[n_ref:].mean()),
                "difference": float(seeds[n_ref:].mean() - seeds[:n_ref].mean()),
                "ci_lo": lo,
                "ci_hi": hi,
                "reference_seeds": " ".join(f"{v:.4f}" for v in seeds[:n_ref]),
                "compared_seeds": " ".join(f"{v:.4f}" for v in seeds[n_ref:]),
            }
        )
    return pd.DataFrame(rows), grid.summary()


def seed_rows(
    inputs: Inputs, exact: dict[str, list[dict]], rate: float, members: list[str]
) -> pd.DataFrame:
    """Every seed alone at its own threshold for `rate`: the mean recall of `members`."""
    index = [inputs.patients.index(p) for p in members]
    rows = []
    for model in MODELS:
        for seed, p in enumerate(inputs.probs[model], start=1):
            threshold = rate_threshold(p[inputs.y == 0], rate)
            recall = patient_calls(inputs, p, threshold)["recall"].to_numpy()
            rows.append(
                {
                    "model": model,
                    "seed": seed,
                    "threshold": threshold,
                    "mean_recall": float(recall[index].mean()),
                    **exact[model][seed - 1],
                }
            )
    return pd.DataFrame(rows)


def seed_pairs(seeds: pd.DataFrame) -> dict:
    """The group's mean recall of single seeds: all pairs of one seed per model.

    Also how far the seeds of one model lie apart, and how often all compared seeds would lie
    above all reference seeds if the designs did not differ (every order of the seeds is then
    equally likely).
    """
    ref = seeds.loc[seeds["model"] == "reference", "mean_recall"].to_numpy()
    cmp = seeds.loc[seeds["model"] == "compared", "mean_recall"].to_numpy()
    pairs = cmp[:, None] - ref[None, :]
    return {
        "pairs": int(pairs.size),
        "pairs_higher": int((pairs > 0).sum()),
        "orders_of_the_seeds": comb(len(ref) + len(cmp), len(cmp)),
        "smallest_difference": float(pairs.min()),
        "largest_difference": float(pairs.max()),
        "range_within_reference": float(np.ptp(ref)),
        "range_within_compared": float(np.ptp(cmp)),
    }


# --------------------------------------------------------------------------
# Decision
# --------------------------------------------------------------------------


def judge(
    pooled: pd.DataFrame, groups: pd.DataFrame, pairs: dict, rule: DictConfig
) -> dict:
    """The decision rule of the config.

    Same pooled accuracy: the pooled AUROC of the two models (mean of the seeds) differs by at
    most `auroc_margin`. Clearly higher recall in the rule's group at the common rate: the mean
    gain over its patients is at least `min_recall_gain`, the patient interval of that gain
    lies above zero and every compared seed lies above every reference seed.
    """
    auroc = pooled.set_index("metric").loc["AUROC"]
    row = groups[(groups["group"] == rule.group) & (groups["quantity"] == "recall")]
    assert len(row) == 1
    recall = row.iloc[0]
    same = bool(abs(auroc["difference"]) <= float(rule.auroc_margin))
    conditions = {
        "gain_large_enough": bool(recall["difference"] >= float(rule.min_recall_gain)),
        "interval_above_zero": bool(recall["ci_lo"] > 0),
        "every_seed_pair_higher": pairs["pairs_higher"] == pairs["pairs"],
    }
    higher = all(conditions.values())
    return {
        "outcome": OPEN if not same else HOLDS if higher else FAILS,
        "fixed_on": str(rule.fixed_on),
        "same_accuracy": same,
        "clearly_higher_recall": higher,
        **conditions,
        "patients_higher": int(recall["patients_higher"]),
        "group_size": int(recall["group_size"]),
        "seed_pairs_higher": int(pairs["pairs_higher"]),
        "seed_pairs": int(pairs["pairs"]),
        "auroc_margin": float(rule.auroc_margin),
        "min_recall_gain": float(rule.min_recall_gain),
        "auroc_difference": float(auroc["difference"]),
        "recall_difference": float(recall["difference"]),
        "recall_ci_lo": float(recall["ci_lo"]),
        "recall_ci_hi": float(recall["ci_hi"]),
    }


# --------------------------------------------------------------------------
# Tables
# --------------------------------------------------------------------------


def tables(config: DictConfig, inputs: Inputs) -> tuple[dict[str, pd.DataFrame], dict]:
    """Every table of the comparison and the checks made on the way."""
    groups = OmegaConf.to_container(config.groups)
    assert set(groups) == {"little", "extensive"}
    listed = [p for members in groups.values() for p in members]
    assert sorted(listed) == sorted(inputs.patients), "groups: every patient once"
    level, clip = float(config.ci_level), float(config.probability_clip)
    scores = {m: seed_mean(inputs.probs[m]) for m in MODELS}

    rate, source = common_rate(config, inputs)
    rates = {"common": rate} | {
        f"{float(r):g}": float(r) for r in config.operating_point.rates
    }
    points = operating_points(inputs, scores, rates)
    thresholds = {
        name: dict(zip(part["model"], part["threshold"], strict=True))
        for name, part in points.groupby("rate", sort=False)
    }

    patients = per_patient(inputs, scores, thresholds["common"], clip)
    by_group = group_rows(patients, groups, inputs.weights, level)
    exact = {m: [torch_metrics(inputs.y, p) for p in inputs.probs[m]] for m in MODELS}
    pooled, grid = pooled_rows(
        inputs, exact, OmegaConf.to_container(config.histogram), level
    )
    seeds = seed_rows(inputs, exact, rate, groups[config.rule.group])
    pairs = seed_pairs(seeds)

    other_rates = []
    for name, target in rates.items():
        calls = patient_counts(inputs)[["patient"]]
        for model in MODELS:
            values = patient_calls(inputs, scores[model], thresholds[name][model])
            calls = calls.join(values.add_suffix(f"_{model}"))
        part = group_rows(calls, groups, inputs.weights, level, CALLS)
        other_rates.append(part.assign(rate=name, target_rate=target))

    out = {
        "operating_points": points,
        "per_patient": patients,
        "groups": by_group,
        "burden": burden_rows(patients, groups, inputs.weights, level),
        "pooled": pooled,
        "seeds": seeds,
        "other_rates": pd.concat(other_rates, ignore_index=True),
    }
    assert set(out) == set(FILES)
    checks = {
        "decision": judge(pooled, by_group, pairs, config.rule),
        "common_rate": rate,
        "common_rate_source": source,
        **{f"seeds_{m}": len(inputs.probs[m]) for m in MODELS},
        "seed_pairs": pairs,
        "resamples": len(inputs.weights),
        "histogram": grid,
    }
    return out, checks


def check_against_thesis(config: DictConfig, inputs: Inputs) -> dict:
    """The thesis runs must give the per-patient table and the pooled metrics of the thesis.

    Nucleus counts must be equal; recall and false-positive rate at the validation threshold
    and the AUROC inside each patient must equal the printed values within their rounding.
    This checks the predictions, the labels, the ignored nuclei, the patient labels and the
    threshold convention before the models are compared.
    """
    thesis = config.thesis
    expected = pd.DataFrame(OmegaConf.to_container(thesis.patients)).T
    table = patient_counts(inputs).set_index("patient")
    assert list(expected.index) == list(table.index), "thesis table: other patients"
    for column in ("labeled_nuclei", "carcinoma_nuclei"):
        found, printed = table[column], expected[column].astype(int)
        assert (found == printed).all(), (
            f"{column} differ from the thesis for "
            f"{', '.join(found.index[found != printed])}"
        )
    probs = inputs.probs[THESIS]
    calls = patient_calls(inputs, seed_mean(probs), float(thesis.validation_threshold))
    ranking = patient_ranking(inputs, probs, float(config.probability_clip))
    found = pd.concat([calls, ranking], axis=1).set_index(table.index)
    out: dict = {"patient_counts_equal_the_thesis": True}
    for column in COMPARED:
        error = float((found[column] - expected[column].astype(float)).abs().max())
        assert error <= float(thesis.patient_tolerance), (
            f"{column} per patient is {error:.4f} off the thesis table"
        )
        out[f"{column}_max_abs_difference_to_the_thesis"] = error
    seeds = [torch_metrics(inputs.y, p) for p in probs]
    for metric in METRICS:
        value = float(np.mean([s[metric] for s in seeds]))
        error = value - float(thesis.pooled[metric])
        assert abs(error) <= float(thesis.pooled_tolerance), (
            f"pooled {metric} of the thesis runs is {value:.4f}, the thesis has "
            f"{thesis.pooled[metric]}"
        )
        out[f"pooled_{metric}_minus_the_thesis"] = error
    return out


# --------------------------------------------------------------------------
# Stored inputs
# --------------------------------------------------------------------------


def earlier_runs(client: MlflowClient, train_config: dict, tmp: Path) -> list[Run]:
    """The runs a resumed training continues, latest first (named by `checkpoint`)."""
    out: list[Run] = []
    for _ in range(20):
        match = RESUMED.search(str(train_config.get("checkpoint")))
        if not match:
            break
        out.append(client.get_run(match[1]))
        train_config = run_config(client, match[1], tmp)
    return out


def run_rows(config: DictConfig, client: MlflowClient, tmp: Path) -> pd.DataFrame:
    """The settings of every evaluation run and its training run, checked against the config.

    Every training run must have the expected settings, and so must every evaluation run
    that kept its config. A retrained model must be evaluated at the checkpoint of the best
    validation epoch of its own training run, and no run that this training continues may
    have a lower validation loss.
    """
    fix = pd.Timestamp(config.block_mask_fix_date, tz="UTC")
    rows = []
    for model in MODELS:
        spec = config.models[model]
        expected = {k: str(v) for k, v in spec.expected.items()}
        assert len(spec.eval_runs) >= 1, f"{model}: no evaluation runs"
        for seed, eval_id in enumerate(spec.eval_runs, start=1):
            who = f"{model} seed {seed}"
            run = load_evaluated_run(client, eval_id, tmp)
            trained = model_config(run.train_config)
            kept = "model" in run.eval_config  # some thesis runs lost their config
            evaluated = model_config(run.eval_config) if kept else {}
            supervision = run.train_config["data"]["supervision"]
            match = CHECKPOINT.search(str(run.eval_config.get("checkpoint")))
            metrics = run.training.data.metrics
            earlier = earlier_runs(client, run.train_config, tmp)
            earlier_loss = [
                r.data.metrics["best/validation/loss"]
                for r in earlier
                if "best/validation/loss" in r.data.metrics
            ]
            started = pd.Timestamp(run.training.info.start_time, unit="ms", tz="UTC")
            row = {
                "model": model,
                "seed": seed,
                "eval_run": eval_id,
                "training_run": run.training.info.run_id,
                **{f"trained_{k}": trained[k] for k in expected},
                **{f"evaluated_{k}": evaluated.get(k) for k in expected},
                "train_supervision": supervision["train_strategy"]["mode"],
                "validation_supervision": supervision["eval_strategy"]["mode"],
                "training_commit": logged_commit(run.training.data.tags),
                "training_started_before_block_mask_fix": bool(started < fix),
                "training_status": run.training.info.status,
                "last_logged_epoch": metrics.get("epoch"),
                "max_epochs": run.train_config["trainer"]["max_epochs"],
                "best_validation_epoch": metrics.get("best/epoch"),
                "best_validation_loss": metrics.get("best/validation/loss"),
                "checkpoint_run": match[1] if match else None,
                "checkpoint_epoch": int(match[2]) if match else None,
                "continues_runs": " ".join(r.info.run_id for r in earlier),
                "lowest_validation_loss_of_those": min(earlier_loss, default=None),
            }
            for key, value in expected.items():
                assert trained[key] == value, (
                    f"{who}: trained with {key} = {trained[key]}, not {value}"
                )
                assert not kept or evaluated[key] == value, (
                    f"{who}: evaluated with {key} = {evaluated[key]}, not {value}"
                )
            for split in ("train_supervision", "validation_supervision"):
                assert row[split] == config.expected_supervision, f"{who}: {split}"
            if spec.retrained:
                assert kept and match, f"{who}: the evaluation names no best checkpoint"
                assert row["checkpoint_run"] == row["training_run"], (
                    f"{who}: the checkpoint of another training run"
                )
                assert row["best_validation_epoch"] is not None, f"{who}: no best epoch"
                assert row["checkpoint_epoch"] == int(row["best_validation_epoch"]), (
                    f"{who}: not the checkpoint of the best validation epoch"
                )
                assert all(
                    row["best_validation_loss"] <= loss for loss in earlier_loss
                ), (
                    f"{who}: a run this training continues has the lower validation "
                    "loss; evaluate its checkpoint"
                )
            rows.append(row)
    runs = pd.DataFrame(rows)
    assert runs["training_run"].is_unique, "a training run is evaluated twice"
    assert runs["eval_run"].is_unique, "an evaluation run is listed twice"
    return runs


def load_inputs(config: DictConfig) -> tuple[Inputs, dict, list[str]]:
    """The labeled test nuclei of every run, their patients and the patient resamples.

    Labels and ignored nuclei as `test_results/mmci.py` (final rule of the thesis). Also
    returns counts for the checks and the private ids that no output may hold.
    """
    meta = pd.read_parquet(download_artifacts(config.metadata_uri)).sort_values(
        "slide_id", ignore_index=True
    )
    meta["patient_id"] = meta["patient_id"].astype(str)
    assert meta["slide_id"].is_unique
    slide_ids = meta["slide_id"].tolist()
    carcinoma = meta["is_carcinoma"].to_numpy(bool)

    of_model = {m: list(config.models[m].eval_runs) for m in MODELS}
    of_model[THESIS] = list(config.thesis.eval_runs)
    run_ids = list(dict.fromkeys(r for runs in of_model.values() for r in runs))
    nuclei, probs, infos = load_runs(
        run_ids, slide_ids, Path(config.cache_dir), config.predictions_artifact
    )
    for info in infos:
        assert info["test_slides_without_predictions"] == 0
        assert info["files_outside_test_metadata"] == 0
    labels = load_labels(meta, Path(config.supervision_dir), config.label_column)
    y, unmatched = label_predictions(nuclei, labels, carcinoma)

    files = load_ignore(meta, Path(config.test_ignore_dir))
    merged = nuclei.merge(files, on=["slide", "key"], how="left", validate="1:1")
    ignore = merged["ignore"].eq(True).to_numpy()
    assert int(ignore.sum()) == len(files), "ignored nuclei without a prediction"
    assert not (y[ignore] == 1).any(), "an ignored nucleus is labelled 1"
    y, probs = y[~ignore], probs[:, ~ignore]
    slide = nuclei["slide"].to_numpy()[~ignore]
    assert np.isfinite(probs).all() and probs.min() >= 0 and probs.max() <= 1

    mapping = pd.read_csv(config.patient_label_mapping, dtype=str)
    label_of = dict(zip(mapping["patient_id"], mapping["thesis_label"], strict=True))
    resamples = load_patient_resamples(
        config.resamples_run, config.resamples_artifact, meta["patient_id"]
    )
    assert resamples.seed == int(config.resamples_seed)
    assert set(label_of) == set(resamples.patients), "patient labels: other patients"
    patients = sorted(label_of.values(), key=lambda label: int(label[1:]))
    row_of = {
        patient_id: patients.index(label) for patient_id, label in label_of.items()
    }
    slide_patient = meta["patient_id"].map(row_of).to_numpy()
    # the multiplicity of a patient is that of any of its slides
    a_slide = [int(np.flatnonzero(slide_patient == i)[0]) for i in range(len(patients))]
    inputs = Inputs(
        y=y,
        patient=slide_patient[slide].astype(np.int64),
        patients=patients,
        probs={
            name: probs[[run_ids.index(r) for r in runs]]
            for name, runs in of_model.items()
        },
        weights=resamples.weights[:, a_slide],
    )
    assert (inputs.weights.sum(1) == len(patients)).all()
    counts = {
        "test_slides": len(meta),
        "carcinoma_slides": int(carcinoma.sum()),
        "patients": len(patients),
        "labeled_nuclei": len(y),
        "carcinoma_nuclei": int((y == 1).sum()),
        "ignored_nuclei": int(ignore.sum()),
        "prevalence": float(np.mean(y == 1)),
        "carcinoma_slide_nuclei_without_supervision_row": unmatched,
        "resamples_sha256": resamples.sha256,
    }
    private = [*mapping["patient_id"], *slide_ids]
    if "case_id" in mapping:
        private += list(mapping["case_id"])
    return inputs, counts, private


# --------------------------------------------------------------------------
# Summary
# --------------------------------------------------------------------------


def md_table(frame: pd.DataFrame) -> str:
    cells = [list(map(str, frame.columns)), *frame.astype(str).to_numpy().tolist()]
    lines = ["| " + " | ".join(row) + " |" for row in cells]
    return "\n".join([lines[0], "|" + " --- |" * frame.shape[1], *lines[1:]])


def pct(value: float, sign: str = "") -> str:
    return "n/a" if not np.isfinite(value) else f"{100 * value:{sign}.1f}"


def num(value: float, sign: str = "") -> str:
    return "n/a" if not np.isfinite(value) else f"{value:{sign}.3f}"


def num2(value: float, sign: str = "") -> str:
    return "n/a" if not np.isfinite(value) else f"{value:{sign}.2f}"


def span(row: pd.Series, fmt: Callable = num, key: str = "difference") -> str:
    """A difference with its interval."""
    return f"{fmt(row[key], '+')} [{fmt(row['ci_lo'], '+')}, {fmt(row['ci_hi'], '+')}]"


def decision_lines(d: dict) -> list[str]:
    yes = {True: "yes", False: "no"}
    lines = [
        f"**Decision rule (fixed on {d['fixed_on']}): {d['outcome']}.**",
        "",
        (
            f"- Same pooled accuracy: {yes[d['same_accuracy']]}. Pooled AUROC, compared "
            f"minus reference: {d['auroc_difference']:+.4f} (the rule allows "
            f"{d['auroc_margin']:g} in either direction)."
        ),
        (
            "- Clearly higher recall in the patients with little carcinoma: "
            f"{yes[d['clearly_higher_recall']]}. The rule asks for all three:"
        ),
        (
            f"  - a mean gain over the {d['group_size']} patients of at least "
            f"{100 * d['min_recall_gain']:g} points: {yes[d['gain_large_enough']]} "
            f"({100 * d['recall_difference']:+.1f} points);"
        ),
        (
            "  - the patient interval of that gain above zero: "
            f"{yes[d['interval_above_zero']]} ([{pct(d['recall_ci_lo'], '+')}, "
            f"{pct(d['recall_ci_hi'], '+')}]);"
        ),
        (
            "  - every compared seed above every reference seed: "
            f"{yes[d['every_seed_pair_higher']]} ({d['seed_pairs_higher']} of "
            f"{d['seed_pairs']} pairs)."
        ),
        (
            f"- Not part of the rule: the gain is positive in {d['patients_higher']} of "
            f"the {d['group_size']} patients."
        ),
    ]
    if not d["same_accuracy"]:
        lines.append(
            "- The pooled accuracy differs, so the recall at an equal pooled false-positive "
            "rate also reflects the overall accuracy and the rule gives no decision."
        )
    return lines


def run_table(config: DictConfig, runs: pd.DataFrame) -> str:
    def epoch(value: object) -> str:
        return "n/a" if pd.isna(value) else str(int(value))

    def yes(values: pd.Series) -> NDArray:
        return np.where(values, "yes", "no")

    return md_table(
        pd.DataFrame(
            {
                "model": runs["model"].map(lambda m: str(config.models[m].label)),
                "seed": runs["seed"],
                "attention, k": runs["trained_attention_variant"]
                + ", "
                + runs["trained_k"],
                "best epoch": runs["best_validation_epoch"].map(epoch),
                "last epoch / planned": runs["last_logged_epoch"].map(epoch)
                + " / "
                + runs["max_epochs"].astype(str),
                "status": runs["training_status"],
                "continues another run": yes(runs["continues_runs"] != ""),
                "trained before the block-mask fix": yes(
                    runs["training_started_before_block_mask_fix"]
                ),
                "code": runs["training_commit"].str.slice(0, 8),
            }
        )
    )


def summary(
    config: DictConfig, t: dict[str, pd.DataFrame], checks: dict, runs: pd.DataFrame
) -> str:
    labels = {m: str(config.models[m].label) for m in MODELS}
    point = t["operating_points"]
    point = point[point["rate"] == "common"].set_index("model")
    retrained = "retrained" if config.models.reference.retrained else "the thesis runs"
    title = (
        "# MMCI test set per patient: two attention designs at the same pooled "
        "false-positive rate"
    )
    intro = (
        f"Reference: {labels['reference']} ({retrained}). Compared: {labels['compared']}. "
        "The score of a model is the mean of its seeds' probabilities. Another pathology "
        "and Exclude nuclei are left out. Differences are compared minus reference; "
        "intervals are percentile intervals over patient resamples."
    )
    lines = [
        title,
        "",
        intro,
        "",
        *decision_lines(checks["decision"]),
        "",
        "## Operating point",
        "",
        f"Pooled false-positive rate {100 * checks['common_rate']:.2f} % "
        f"({checks['common_rate_source']}). Thresholds: "
        + ", ".join(f"{labels[m]} {point.loc[m, 'threshold']:.4f}" for m in MODELS)
        + ". Pooled recall: "
        + ", ".join(
            f"{labels[m]} {pct(point.loc[m, 'pooled_recall'])} %" for m in MODELS
        )
        + ".",
        "",
        "## Pooled accuracy (mean of the seeds)",
        "",
        md_table(
            pd.DataFrame(
                {
                    "metric": t["pooled"]["metric"],
                    "reference": t["pooled"]["reference"].map(num),
                    "compared": t["pooled"]["compared"].map(num),
                    "difference": [span(r) for _, r in t["pooled"].iterrows()],
                    "reference seeds": t["pooled"]["reference_seeds"],
                    "compared seeds": t["pooled"]["compared_seeds"],
                }
            )
        ),
        "",
        "## Per patient at the common rate",
        "",
    ]
    p = t["per_patient"]
    lines += [
        md_table(
            pd.DataFrame(
                {
                    "patient": p["patient"],
                    "carcinoma share (%)": p["prevalence"].map(pct),
                    "recall ref. (%)": p["recall_reference"].map(pct),
                    "recall comp. (%)": p["recall_compared"].map(pct),
                    "recall diff. (points)": p["recall_difference"].map(
                        lambda v: pct(v, "+")
                    ),
                    "false positives ref. (%)": p["false_positive_rate_reference"].map(
                        pct
                    ),
                    "false positives comp. (%)": p["false_positive_rate_compared"].map(
                        pct
                    ),
                    "AUROC inside ref.": p["auroc_inside_reference"].map(num),
                    "AUROC inside comp.": p["auroc_inside_compared"].map(num),
                }
            )
        ),
        "",
        "## Groups of patients (mean over the patients of the group)",
        "",
    ]
    g = t["groups"]
    fmt = [pct if q in CALLS else num for q in g["quantity"]]
    unit = g["quantity"].map(
        lambda q: " (%, difference in points)" if q in CALLS else ""
    )
    names = g["quantity"].map(NAMES)
    lines += [
        md_table(
            pd.DataFrame(
                {
                    "group": g["group"],
                    "quantity": names + unit,
                    "reference": [
                        f(v) for f, v in zip(fmt, g["reference"], strict=True)
                    ],
                    "compared": [f(v) for f, v in zip(fmt, g["compared"], strict=True)],
                    "difference": [
                        span(r, f) for f, (_, r) in zip(fmt, g.iterrows(), strict=True)
                    ],
                    "patients higher / lower": g["patients_higher"].astype(str)
                    + " / "
                    + g["patients_lower"].astype(str),
                    "sign test p": g["sign_p"].map(num),
                }
            )
        ),
        "",
        "## Scores and the carcinoma share of a patient",
        "",
        (
            "Rank correlations over the patients, and how much higher the median logit of "
            "a class lies in the patients with extensive carcinoma, in units of the "
            "model's own class separation. Logits of two models are not compared directly."
        ),
        "",
    ]
    b = t["burden"].set_index(["statistic", "model"])
    statistics = list(dict.fromkeys(s for s, _ in b.index))
    lines += [
        md_table(
            pd.DataFrame(
                {
                    "statistic": statistics,
                    "reference": [
                        num2(b.loc[(s, "reference"), "value"]) for s in statistics
                    ],
                    "compared": [
                        num2(b.loc[(s, "compared"), "value"]) for s in statistics
                    ],
                    "difference": [
                        span(b.loc[(s, "difference")], num2, "value")
                        if (s, "difference") in b.index
                        else "n/a"
                        for s in statistics
                    ],
                }
            )
        ),
        "",
        "## Seeds alone, each at its own threshold for the common rate",
        "",
    ]
    s, pairs = t["seeds"], checks["seed_pairs"]
    lines += [
        md_table(
            pd.DataFrame(
                {
                    "model": s["model"].map(labels),
                    "seed": s["seed"],
                    "mean recall, little carcinoma (%)": s["mean_recall"].map(pct),
                    "pooled AUROC": s["AUROC"].map(num),
                    "pooled AUPRC": s["AUPRC"].map(num),
                }
            )
        ),
        "",
        (
            f"Over the {pairs['pairs']} pairs of one compared and one reference seed, the "
            "difference in that mean recall lies between "
            f"{100 * pairs['smallest_difference']:+.1f} and "
            f"{100 * pairs['largest_difference']:+.1f} points and is positive in "
            f"{pairs['pairs_higher']} pairs. Between the seeds of one model it varies by "
            f"{100 * pairs['range_within_reference']:.1f} points (reference) and "
            f"{100 * pairs['range_within_compared']:.1f} points (compared). If the designs "
            "did not differ, every compared seed would lie above every reference seed in "
            f"1 of {pairs['orders_of_the_seeds']} orders of the seeds."
        ),
        "",
        "## Other pooled false-positive rates (not part of the rule)",
        "",
    ]
    o = t["other_rates"]
    o = o[o["quantity"] == "recall"]
    lines += [
        md_table(
            pd.DataFrame(
                {
                    "pooled false-positive rate (%)": o["target_rate"].map(
                        lambda v: f"{100 * v:.2f}"
                    ),
                    "group": o["group"],
                    "recall ref. (%)": o["reference"].map(pct),
                    "recall comp. (%)": o["compared"].map(pct),
                    "difference (points)": [span(r, pct) for _, r in o.iterrows()],
                    "patients higher / lower": o["patients_higher"].astype(str)
                    + " / "
                    + o["patients_lower"].astype(str),
                }
            )
        ),
        "",
        "## Runs",
        "",
        run_table(config, runs),
        "",
        "## Checks",
        "",
    ]
    counts = checks.get("counts")
    if counts:
        lines.append(
            f"- Labeled nuclei {counts['labeled_nuclei']:,}, carcinoma "
            f"{counts['carcinoma_nuclei']:,}, ignored {counts['ignored_nuclei']:,}; "
            f"{counts['patients']} patients, {counts['test_slides']} slides."
        )
    if checks.get("thesis"):
        lines.append(
            "- The thesis runs reproduce the per-patient table of the thesis (nucleus "
            "counts equal; recall, false-positive rate and AUROC inside within rounding) "
            "and its pooled AUPRC and AUROC."
        )
    lines += [
        (
            f"- Patient resamples: {checks['resamples']}. In every resample the thresholds "
            "are those of the whole test set, so the intervals hold the choice of patients "
            "only. With so few patients a percentile interval tends to be too narrow, so "
            "the rule also asks for a minimum gain and for every pair of seeds."
        ),
        (
            "- Histogram behind the pooled intervals: "
            f"{checks['histogram']['n_bins']} bins, largest error "
            f"{checks['histogram']['max_abs_error']:.1e}."
        ),
        (
            "- When the reference is the thesis model, the two models differ in the "
            "attention and also in the training code and labels (block mask, Exclude "
            "nuclei); the retrained reference removes these differences."
        ),
    ]
    return "\n".join(lines) + "\n"


def check_text(text: str, private: Iterable[str]) -> None:
    """Fails if the summary holds a forbidden pattern or a private id that is not a number.

    Numeric ids cannot be told from the numbers of running text. The summary is built from
    the tables and checks only, which `check_private` has passed before.
    """
    for name, pattern in FORBIDDEN.items():
        assert not pattern.search(text), f"{name} in the summary"
    ids = {i for i in map(str, private) if not i.isdigit()}
    assert not any(i in text for i in ids), "private id in the summary"


# --------------------------------------------------------------------------
# Entry
# --------------------------------------------------------------------------


def compute(config: DictConfig, client: MlflowClient, out: Path, tmp: Path) -> dict:
    """Checks the runs and the thesis table, then writes every table and the summary to `out`."""
    runs = run_rows(config, client, tmp)
    inputs, counts, private = load_inputs(config)
    thesis = check_against_thesis(config, inputs)
    t, checks = tables(config, inputs)
    checks |= {"counts": counts, "thesis": thesis}
    runs.to_csv(out / "runs.csv", index=False)
    for key, name in FILES.items():
        t[key].to_csv(out / name, index=False)
    (out / "checks.json").write_text(json.dumps(checks, indent=1, default=str))
    check_private(out, private)
    text = summary(config, t, checks, runs)
    check_text(text, private)
    (out / "summary.md").write_text(text)
    print(text, flush=True)
    return checks


@with_cli_args(["+postprocessing=context_paper/mmci_attention_patients"])
@hydra.main(
    config_path="../../configs", config_name="postprocessing", version_base=None
)
@autolog
def main(config: DictConfig, logger: MLFlowLogger) -> None:
    with results_folder(logger) as out, TemporaryDirectory() as downloads:
        checks = compute(config, logger.experiment, out, Path(downloads))
    decision, group = checks["decision"], str(config.rule.group)
    logger.log_hyperparams(
        {
            "outcome": decision["outcome"],
            **{f"{m}_eval_runs": ",".join(config.models[m].eval_runs) for m in MODELS},
        }
    )
    logger.log_metrics(
        {
            "common_rate": checks["common_rate"],
            "decision/auroc_difference": decision["auroc_difference"],
            f"decision/recall_difference_{group}": decision["recall_difference"],
            f"decision/recall_difference_{group}_ci_lo": decision["recall_ci_lo"],
            "decision/seed_pairs_higher": decision["seed_pairs_higher"],
            "decision/patients_higher": decision["patients_higher"],
        }
    )


if __name__ == "__main__":
    main()
