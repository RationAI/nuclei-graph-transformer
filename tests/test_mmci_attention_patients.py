"""The per-patient comparison of two attention designs on MMCI: tables, rule and stored inputs."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from omegaconf import DictConfig, OmegaConf
from sklearn.metrics import roc_auc_score

import postprocessing.context_paper.mmci_attention_patients as mp
from postprocessing import predictions
from postprocessing.privacy import check_private
from postprocessing.test_results.common import EvaluatedRun


SHARE = np.array([0.62, 0.55, 0.44, 0.10, 0.08, 0.07, 0.011, 0.007, 0.005, 0.005])
PATIENTS = [f"P{i + 1}" for i in range(10)]
REFERENCE, COMPARED = ["r1", "r2", "r3"], ["c1", "c2", "c3"]
# the training run of every evaluation run (run ids are 32 hex digits)
TRAINING = {
    e: (("a" if e in REFERENCE else "c") + e[1]) * 16 for e in REFERENCE + COMPARED
}
FAST = ["histogram.n_bins=4096", "histogram.tolerance=1e-3"]


def composed(*overrides: str) -> DictConfig:
    from hydra import compose, initialize_config_dir

    configs = Path(__file__).parents[1] / "configs"
    with initialize_config_dir(str(configs), version_base=None):
        return compose(
            "postprocessing",
            overrides=[
                "+postprocessing=context_paper/mmci_attention_patients",
                f"thesis.eval_runs=[{','.join(REFERENCE)}]",
                f"models.compared.eval_runs=[{','.join(COMPARED)}]",
                *overrides,
            ],
        )


def nuclei(n: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray, dict]:
    """Ten patients with the carcinoma shares of MMCI and two models with three seeds.

    The scores of the reference follow the carcinoma share of the patient by 0.5 class
    separations between the patient groups, those of the compared model by 0.15.
    """
    rng = np.random.default_rng(seed)
    patient = np.repeat(np.arange(10), n)
    y = (rng.random(10 * n) < SHARE[patient]).astype(np.int8)

    def model(level: float) -> np.ndarray:
        z = 3.0 * (2 * y - 1) + 6 * level * (SHARE[patient] - 0.2)
        z = z + rng.normal(0, 2.0, len(y)) + rng.normal(0, 0.5, (3, len(y)))
        return (1 / (1 + np.exp(-z))).astype(np.float32)

    return patient, y, {"reference": model(1.0), "compared": model(0.3)}


def resamples(n: int, seed: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, 10, (n, 10))
    return np.stack([np.bincount(d, minlength=10) for d in draws]).astype(float)


@pytest.fixture(scope="module")
def inputs() -> mp.Inputs:
    patient, y, probs = nuclei(20_000)
    probs["thesis"] = probs["reference"]
    return mp.Inputs(y, patient, PATIENTS, probs, resamples(200))


@pytest.fixture(scope="module")
def config() -> DictConfig:
    return composed(*FAST)


def thesis_table(inputs: mp.Inputs, threshold: float) -> dict:
    """What a thesis would print for the thesis runs of `inputs`: three decimals."""
    probs = inputs.probs["thesis"]
    found = pd.concat(
        [
            mp.patient_counts(inputs),
            mp.patient_calls(inputs, mp.seed_mean(probs), threshold),
            mp.patient_ranking(inputs, probs, 1e-6),
        ],
        axis=1,
    )
    seeds = [mp.torch_metrics(inputs.y, p) for p in probs]
    return {
        "validation_threshold": threshold,
        "pooled": {
            m: round(float(np.mean([s[m] for s in seeds])), 3) for m in mp.METRICS
        },
        "patients": {
            r.patient: {
                "labeled_nuclei": int(r.labeled_nuclei),
                "carcinoma_nuclei": int(r.carcinoma_nuclei),
                **{c: round(float(getattr(r, c)), 3) for c in mp.COMPARED},
            }
            for r in found.itertuples()
        },
    }


# --------------------------------------------------------------------------
# the config
# --------------------------------------------------------------------------


def test_config_holds_the_thesis_table_and_the_rule(config: DictConfig) -> None:
    patients = pd.DataFrame(OmegaConf.to_container(config.thesis.patients)).T
    assert list(patients.index) == PATIENTS
    share = patients["carcinoma_nuclei"] / patients["labeled_nuclei"]
    # the thesis labels rank the patients by their share of carcinoma nuclei
    assert share.is_monotonic_decreasing
    pooled = patients["carcinoma_nuclei"].sum() / patients["labeled_nuclei"].sum()
    assert round(float(pooled), 3) == 0.276
    groups = OmegaConf.to_container(config.groups)
    assert groups["extensive"] + groups["little"] == PATIENTS
    assert share[groups["extensive"]].min() > 0.4
    assert share[groups["little"]].max() < 0.11
    assert OmegaConf.to_container(config.rule) == {
        "fixed_on": "2026-12-23",
        "group": "little",
        "auroc_margin": 0.01,
        "min_recall_gain": 0.03,
    }
    compared = config.models.compared
    assert (compared.expected.k, compared.expected.attention_variant) == (
        "24",
        "rel_value",
    )
    assert compared.retrained and not config.models.reference.retrained
    assert list(config.models.reference.eval_runs) == REFERENCE


# --------------------------------------------------------------------------
# operating point and patients
# --------------------------------------------------------------------------


def test_both_models_are_read_at_the_same_pooled_rate(inputs: mp.Inputs) -> None:
    scores = {m: mp.seed_mean(inputs.probs[m]) for m in mp.MODELS}
    points = mp.operating_points(inputs, scores, {"a": 0.05, "b": 0.2})
    one_nucleus = 1 / int((inputs.y == 0).sum())
    off = (points["pooled_false_positive_rate"] - points["target_rate"]).abs()
    assert off.max() <= one_nucleus
    for _, part in points.groupby("rate"):
        assert part["threshold"].nunique() == 2
    # a nucleus exactly at the threshold is called
    assert mp.called(np.array([0.2, 0.3]), 0.3).tolist() == [False, True]
    with pytest.raises(AssertionError, match="outside"):
        mp.rate_threshold(scores["reference"], 1.0)


def test_common_rate_is_that_of_the_thesis_model(
    inputs: mp.Inputs, config: DictConfig
) -> None:
    benign = mp.seed_mean(inputs.probs["thesis"])[inputs.y == 0]
    threshold = float(config.thesis.validation_threshold)
    rate, source = mp.common_rate(config, inputs)
    assert rate == pytest.approx(np.mean(benign >= threshold))
    assert "thesis" in source
    given = OmegaConf.merge(config, {"operating_point": {"common_rate": 0.07}})
    assert mp.common_rate(given, inputs)[0] == 0.07


def test_per_patient_values_equal_a_direct_computation(inputs: mp.Inputs) -> None:
    scores = {m: mp.seed_mean(inputs.probs[m]) for m in mp.MODELS}
    thresholds = {"reference": 0.4, "compared": 0.6}
    table = mp.per_patient(inputs, scores, thresholds, 1e-6).set_index("patient")
    of = inputs.patient == 4
    y, row = inputs.y[of], table.loc["P5"]
    assert (row["labeled_nuclei"], row["carcinoma_nuclei"]) == (of.sum(), y.sum())
    for model in mp.MODELS:
        s, t = scores[model][of], thresholds[model]
        z = np.log(s) - np.log1p(-s)
        inside = [roc_auc_score(y, p[of]) for p in inputs.probs[model]]
        expected = {
            "recall": np.mean(s[y == 1] >= t),
            "false_positive_rate": np.mean(s[y == 0] >= t),
            "auroc_inside": np.mean(inside),
            "median_logit_carcinoma": np.median(z[y == 1]),
            "median_logit_benign": np.median(z[y == 0]),
        }
        for name, value in expected.items():
            assert row[f"{name}_{model}"] == pytest.approx(value, abs=1e-6), name
    for name in mp.COMPARED:
        difference = row[f"{name}_compared"] - row[f"{name}_reference"]
        assert row[f"{name}_difference"] == pytest.approx(difference)
    # logits of two models have no common scale: no difference between the models
    assert not [c for c in table if "logit" in c and c.endswith("difference")]


# --------------------------------------------------------------------------
# groups, rule
# --------------------------------------------------------------------------


def test_group_means_resamples_and_sign_test() -> None:
    table = pd.DataFrame(
        {
            "patient": ["P1", "P2", "P3", "P4"],
            "recall_reference": [0.9, 0.5, 0.4, 0.2],
            "recall_compared": [0.8, 0.7, 0.5, 0.5],
        }
    )
    groups = {"little": ["P2", "P3", "P4"], "extensive": ["P1"]}
    weights = np.array([[1, 1, 1, 1], [4, 0, 0, 0], [0, 2, 0, 2], [1, 3, 0, 0]], float)
    rows = mp.group_rows(table, groups, weights, 0.95, ("recall",)).set_index("group")
    little = rows.loc["little"]
    assert little["difference"] == pytest.approx(0.2)
    assert (little["reference"], little["compared"]) == pytest.approx(
        (1.1 / 3, 1.7 / 3)
    )
    assert tuple(little[["group_size", "patients_higher", "patients_lower"]]) == (
        3,
        3,
        0,
    )
    # the group's mean per resample: 0.2, no patient of the group, 0.25, 0.2
    assert little["resamples_with_the_group"] == 3
    interval = np.percentile([0.2, 0.25, 0.2], [2.5, 97.5])
    assert (little["ci_lo"], little["ci_hi"]) == pytest.approx(tuple(interval))
    assert rows.loc["extensive", "difference"] == pytest.approx(-0.1)
    assert rows.loc["extensive", "patients_lower"] == 1

    assert mp.sign_p(np.full(7, 0.1)) == pytest.approx(2 * 0.5**7)
    assert mp.sign_p(np.array([1, 1, 1, 1, 1, 1, -1.0])) == pytest.approx(0.125)
    assert mp.sign_p(np.zeros(3)) == 1.0


def test_scores_following_the_carcinoma_share() -> None:
    table = pd.DataFrame(
        {
            "patient": ["P1", "P2", "P3", "P4"],
            "prevalence": [0.6, 0.5, 0.1, 0.05],
            "recall_m": [0.9, 0.8, 0.5, 0.4],
            "false_positive_rate_m": [0.1, 0.4, 0.2, 0.3],
            "auroc_inside_m": [0.7, 0.8, 0.85, 0.9],
            "median_logit_carcinoma_m": [4.0, 3.0, 1.0, 0.0],
            "median_logit_benign_m": [-1.0, -2.0, -3.0, -4.0],
        }
    )
    groups = {"extensive": [0, 1], "little": [2, 3]}
    values = mp.burden_values(table, "m", np.arange(4), groups)
    assert values[mp.SPEARMAN.format("recall")] == pytest.approx(1.0)
    assert values[mp.SPEARMAN.format("false-positive rate")] == pytest.approx(-0.4)
    assert values[mp.SPEARMAN.format("AUROC inside the patient")] == pytest.approx(-1)
    assert values[mp.SEPARATION] == pytest.approx(4.5)
    assert values[mp.LEVEL_GAP.format("carcinoma")] == pytest.approx(3.0 / 4.5)
    assert values[mp.LEVEL_GAP.format("benign")] == pytest.approx(2.0 / 4.5)
    # a resample repeats patients; without one of the groups there is no gap
    again = mp.burden_values(table, "m", np.array([0, 0, 2, 3]), groups)
    assert again[mp.LEVEL_GAP.format("carcinoma")] == pytest.approx(3.5 / 4.5)
    alone = mp.burden_values(table, "m", np.array([2, 3, 3, 2]), groups)
    assert np.isnan(alone[mp.LEVEL_GAP.format("benign")])


def test_seeds_alone() -> None:
    seeds = pd.DataFrame(
        {
            "model": ["reference"] * 3 + ["compared"] * 2,
            "mean_recall": [0.50, 0.52, 0.55, 0.54, 0.60],
        }
    )
    pairs = mp.seed_pairs(seeds)
    assert (pairs["pairs"], pairs["pairs_higher"]) == (6, 5)
    assert pairs["smallest_difference"] == pytest.approx(-0.01)
    assert pairs["largest_difference"] == pytest.approx(0.10)
    assert pairs["range_within_reference"] == pytest.approx(0.05)
    assert pairs["range_within_compared"] == pytest.approx(0.06)
    # two of five seeds can be the compared ones in ten ways
    assert pairs["orders_of_the_seeds"] == 10


def test_decision_rule() -> None:
    rule = OmegaConf.create(
        {
            "fixed_on": "2026-12-23",
            "group": "little",
            "auroc_margin": 0.01,
            "min_recall_gain": 0.03,
        }
    )

    def decision(
        auroc: float = 0.0, gain: float = 0.05, lo: float = 0.01, pairs_higher: int = 9
    ) -> dict:
        pooled = pd.DataFrame({"metric": ["AUPRC", "AUROC"], "difference": [0, auroc]})
        groups = pd.DataFrame(
            {
                "group": ["little", "extensive"],
                "quantity": ["recall", "recall"],
                "difference": [gain, 0.5],
                "ci_lo": [lo, 0.4],
                "ci_hi": [gain + 0.02, 0.6],
                "patients_higher": [4, 3],
                "group_size": [7, 3],
            }
        )
        pairs = {"pairs": 9, "pairs_higher": pairs_higher}
        return mp.judge(pooled, groups, pairs, rule)

    held = decision()
    assert held["outcome"] == mp.HOLDS
    assert held["same_accuracy"] and held["clearly_higher_recall"]
    # the number of patients with a gain is reported and not part of the rule
    assert (held["patients_higher"], held["group_size"]) == (4, 7)
    # the bounds belong to the rule
    assert decision(auroc=-0.01, gain=0.03)["outcome"] == mp.HOLDS
    assert decision(auroc=0.01)["outcome"] == mp.HOLDS
    # each of the three conditions alone fails it
    small = decision(gain=0.029)
    assert small["outcome"] == mp.FAILS and not small["gain_large_enough"]
    assert small["interval_above_zero"] and small["every_seed_pair_higher"]
    unsure = decision(lo=0.0)
    assert unsure["outcome"] == mp.FAILS and not unsure["interval_above_zero"]
    seeds = decision(pairs_higher=8)
    assert seeds["outcome"] == mp.FAILS and not seeds["every_seed_pair_higher"]
    # a pooled accuracy that differs in either direction gives no decision
    for auroc in (-0.011, 0.011):
        differs = decision(auroc=auroc)
        assert differs["outcome"] == mp.OPEN and differs["clearly_higher_recall"]
        assert "gives no decision" in "\n".join(mp.decision_lines(differs))
    assert "gives no decision" not in "\n".join(mp.decision_lines(held))


RUNS = pd.DataFrame(
    {
        "model": ["reference"] * 3 + ["compared"] * 3,
        "seed": [1, 2, 3] * 2,
        "trained_attention_variant": ["vrope"] * 3 + ["rel_value"] * 3,
        "trained_k": ["44"] * 3 + ["24"] * 3,
        "best_validation_epoch": [281.0, 294.0, None, 300.0, 310.0, 320.0],
        "last_logged_epoch": [999.0] * 6,
        "max_epochs": [1000] * 6,
        "training_status": ["FINISHED"] * 6,
        "continues_runs": ["", "", "", "f" * 32, "", ""],
        "training_started_before_block_mask_fix": [True] * 3 + [False] * 3,
        "training_commit": ["0123456789abcdef"] * 6,
    }
)


def test_tables_summary_and_privacy(
    inputs: mp.Inputs, config: DictConfig, tmp_path: Path
) -> None:
    t, checks = mp.tables(config, inputs)
    assert set(t) == set(mp.FILES)
    decision = checks["decision"]
    # the scores of the reference follow the carcinoma share more, so at the same pooled
    # rate the compared model finds more in every patient with little carcinoma
    assert decision["patients_higher"] == 7 and decision["recall_difference"] > 0.02
    assert decision["same_accuracy"]
    assert decision["interval_above_zero"] and decision["every_seed_pair_higher"]
    assert decision["clearly_higher_recall"] == decision["gain_large_enough"]
    groups = t["groups"].set_index(["group", "quantity"])
    assert groups.loc[("extensive", "false_positive_rate"), "difference"] < -0.1
    burden = t["burden"].set_index(["statistic", "model"])["value"]
    gap = mp.LEVEL_GAP.format("carcinoma")
    assert burden[(gap, "reference")] == pytest.approx(0.5, abs=0.05)
    assert burden[(gap, "compared")] == pytest.approx(0.15, abs=0.05)
    assert burden[(gap, "difference")] == pytest.approx(-0.35, abs=0.05)
    assert (mp.SEPARATION, "difference") not in burden.index
    pooled = t["pooled"].set_index("metric")
    exact = [mp.torch_metrics(inputs.y, p)["AUROC"] for p in inputs.probs["compared"]]
    assert pooled.loc["AUROC", "compared"] == pytest.approx(np.mean(exact))
    assert pooled.loc["AUROC", "ci_lo"] <= pooled.loc["AUROC", "ci_hi"]
    common = t["other_rates"][t["other_rates"]["rate"] == "common"]
    recall = common[common["quantity"] == "recall"].set_index("group")["difference"]
    assert recall["little"] == pytest.approx(decision["recall_difference"])
    row = groups.loc[("little", "recall")]
    assert (decision["recall_ci_lo"], decision["recall_ci_hi"]) == pytest.approx(
        (row["ci_lo"], row["ci_hi"])
    )
    pairs = checks["seed_pairs"]
    assert (pairs["pairs"], pairs["orders_of_the_seeds"]) == (9, 20)
    assert decision["seed_pairs_higher"] == pairs["pairs_higher"] == 9
    # the seeds of one model lie closer together than the two models
    within = max(pairs["range_within_reference"], pairs["range_within_compared"])
    assert within < pairs["smallest_difference"]

    text = mp.summary(config, t, checks, RUNS)
    assert f"**Decision rule (fixed on 2026-12-23): {decision['outcome']}.**" in text
    assert "every compared seed above every reference seed: yes (9 of 9 pairs)" in text
    assert "in 1 of 20 orders of the seeds" in text
    assert all(f"| {p} |" in text for p in PATIENTS)
    assert "nan" not in text.lower()
    # counts and rates are not ids, also when an id is a small number
    for key, name in mp.FILES.items():
        t[key].to_csv(tmp_path / name, index=False)
    (tmp_path / "checks.json").write_text(json.dumps(checks, indent=1, default=str))
    check_private(tmp_path, ["3", "6", "7", "9", "10", "200", "4096"])


def test_summary_text_is_checked() -> None:
    mp.check_text("10 patients, P3", ["10", "x9"])
    with pytest.raises(AssertionError, match="private id"):
        mp.check_text("patient x9", ["x9"])
    with pytest.raises(AssertionError, match="MMCI slide id"):
        mp.check_text("TP-0000_1", [])


def test_thesis_table_must_be_reproduced(inputs: mp.Inputs, config: DictConfig) -> None:
    printed = thesis_table(inputs, 0.3)
    stated = OmegaConf.merge(config, {"thesis": printed})
    out = mp.check_against_thesis(stated, inputs)
    assert out["patient_counts_equal_the_thesis"]
    assert out["recall_max_abs_difference_to_the_thesis"] <= 0.0005

    def changed(**thesis: object) -> DictConfig:
        return OmegaConf.merge(stated, {"thesis": thesis})

    more = printed["patients"]["P4"]["carcinoma_nuclei"] + 1
    wrong = changed(patients={"P4": {"carcinoma_nuclei": more}})
    with pytest.raises(AssertionError, match=r"carcinoma_nuclei differ .* for P4"):
        mp.check_against_thesis(wrong, inputs)
    with pytest.raises(AssertionError, match="off the thesis table"):
        mp.check_against_thesis(changed(validation_threshold=0.5), inputs)
    lower = printed["pooled"]["AUROC"] - 0.01
    with pytest.raises(AssertionError, match="pooled AUROC"):
        mp.check_against_thesis(changed(pooled={"AUROC": lower}), inputs)


# --------------------------------------------------------------------------
# stored runs
# --------------------------------------------------------------------------

BEFORE_FIX = int(pd.Timestamp("2026-10-01", tz="UTC").timestamp() * 1000)
AFTER_FIX = int(pd.Timestamp("2026-12-23", tz="UTC").timestamp() * 1000)


def run(run_id: str, start: int = AFTER_FIX, **metrics: float) -> SimpleNamespace:
    return SimpleNamespace(
        info=SimpleNamespace(run_id=run_id, status="FINISHED", start_time=start),
        data=SimpleNamespace(
            metrics=dict(metrics), tags={"code_commit": "abc123"}, params={}
        ),
    )


def run_config(k: int, variant: str, checkpoint: str | None = None) -> dict:
    strategy = {"mode": "agreement"}
    return {
        "checkpoint": checkpoint,
        "trainer": {"max_epochs": 1000},
        "data": {
            "k": k,
            "context": "knn",
            "dataset": {"embedding_mode": "efd"},
            "supervision": {"train_strategy": strategy, "eval_strategy": strategy},
        },
        "model": {"net": {"config": {"attention_variant": variant}}},
    }


def checkpoint(training: str, name: str = "epoch=300-step=13545") -> str:
    return (
        f"mlflow-artifacts:/97/{training}/artifacts/checkpoints/{name}/checkpoint.ckpt"
    )


class Store:
    """Evaluation and training runs as an MLflow server would return them."""

    def __init__(self) -> None:
        self.evaluated: dict[str, EvaluatedRun] = {}
        self.runs: dict[str, SimpleNamespace] = {}
        self.configs: dict[str, dict] = {}

    def add(
        self,
        eval_id: str,
        k: int,
        variant: str,
        *,
        eval_k: int | None = None,
        evaluated_checkpoint: str | None = None,
        resumed_from: str | None = None,
        thesis: bool = False,
    ) -> None:
        training = TRAINING[eval_id]
        metrics = {"epoch": 999.0, "best/epoch": 300.0, "best/validation/loss": 0.2}
        train_run = run(training, BEFORE_FIX if thesis else AFTER_FIX, **metrics)
        train = run_config(k, variant, resumed_from)
        # the thesis evaluations lost their config
        evaluation = {"checkpoint": None}
        if not thesis:
            used = evaluated_checkpoint or checkpoint(training)
            evaluation = run_config(eval_k or k, variant, used)
        self.runs[training], self.configs[training] = train_run, train
        self.evaluated[eval_id] = EvaluatedRun(
            run(eval_id), train_run, evaluation, train, []
        )

    def get_run(self, run_id: str) -> SimpleNamespace:
        return self.runs[run_id]

    def patch(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(
            mp, "load_evaluated_run", lambda _, i, __: self.evaluated[i]
        )
        monkeypatch.setattr(mp, "run_config", lambda _, i, __: self.configs[i])


def stored(**compared: object) -> Store:
    """The thesis runs and three RPV runs; `compared` changes the first RPV evaluation."""
    store = Store()
    for eval_id in REFERENCE:
        store.add(eval_id, 44, "vrope", thesis=True)
    for n, eval_id in enumerate(COMPARED):
        store.add(eval_id, 24, "rel_value", **(compared if n == 0 else {}))
    return store


def test_runs_are_recorded_with_their_settings(
    config: DictConfig, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    store = stored()
    store.patch(monkeypatch)
    runs = mp.run_rows(config, store, tmp_path)
    assert runs["eval_run"].tolist() == REFERENCE + COMPARED
    assert runs["trained_k"].tolist() == ["44"] * 3 + ["24"] * 3
    assert runs["evaluated_k"].tolist() == [None] * 3 + ["24"] * 3
    assert (
        runs["training_started_before_block_mask_fix"].tolist()
        == [True] * 3 + [False] * 3
    )
    assert runs["checkpoint_epoch"].tolist()[3:] == [300] * 3
    assert (runs["continues_runs"] == "").all()
    assert "| RPV (exact 24 neighbors) | 1 | rel_value, 24 | 300 |" in mp.run_table(
        config, runs
    )


@pytest.mark.parametrize(
    "compared, message",
    [
        ({"eval_k": 44}, "compared seed 1: evaluated with k = 44, not 24"),
        (
            {"evaluated_checkpoint": checkpoint(TRAINING["c1"], "last")},
            "names no best checkpoint",
        ),
        (
            {"evaluated_checkpoint": checkpoint(TRAINING["c2"])},
            "checkpoint of another training run",
        ),
        (
            {
                "evaluated_checkpoint": checkpoint(
                    TRAINING["c1"], "epoch=299-step=13500"
                )
            },
            "not the checkpoint of the best validation epoch",
        ),
    ],
)
def test_wrong_evaluations_are_refused(
    config: DictConfig,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    compared: dict,
    message: str,
) -> None:
    store = stored(**compared)
    store.patch(monkeypatch)
    with pytest.raises(AssertionError, match=message):
        mp.run_rows(config, store, tmp_path)


def test_wrong_trainings_are_refused(
    config: DictConfig, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    store = stored()
    store.patch(monkeypatch)
    first = store.evaluated[COMPARED[0]]
    first.train_config["data"]["k"] = 44
    with pytest.raises(AssertionError, match="compared seed 1: trained with k = 44"):
        mp.run_rows(config, store, tmp_path)
    first.train_config["data"]["k"] = 24
    store.evaluated[COMPARED[1]] = first
    with pytest.raises(AssertionError, match="evaluated twice"):
        mp.run_rows(config, store, tmp_path)


def test_resumed_training_must_be_evaluated_at_its_best_run(
    config: DictConfig, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    earlier, first = "e0" * 16, "e1" * 16
    store = stored(resumed_from=checkpoint(earlier, "last"))
    store.patch(monkeypatch)
    # the training continues `earlier`, which continues `first`
    store.configs[earlier] = run_config(24, "rel_value", checkpoint(first, "last"))
    store.configs[first] = run_config(24, "rel_value")
    store.runs[earlier] = run(earlier, **{"best/validation/loss": 0.25})
    store.runs[first] = run(first)
    runs = mp.run_rows(config, store, tmp_path)
    row = runs.set_index("eval_run").loc[COMPARED[0]]
    assert row["continues_runs"] == f"{earlier} {first}"
    assert row["lowest_validation_loss_of_those"] == 0.25
    store.runs[first] = run(first, **{"best/validation/loss": 0.15})
    with pytest.raises(AssertionError, match="has the lower validation loss"):
        mp.run_rows(config, store, tmp_path)


# --------------------------------------------------------------------------
# stored files
# --------------------------------------------------------------------------

REAL = [f"7{i:04d}" for i in range(1, 11)]  # patient ids of P1-P10, numbers as on MMCI


def nucleus_ids(first: int, n: int) -> list[str]:
    """Ids whose first 64 bits differ (the key of a nucleus)."""
    return [f"{i:016x}" + "0" * 48 for i in range(first, first + n)]


def write_cohort(root: Path, n: int = 1500) -> dict:
    """The files of a small cohort: two slides per patient, six prediction runs.

    Slide ids are in no patient order, the second slide of every patient holds no carcinoma,
    and five nuclei of one slide are ignored.
    """
    patient, y, probs = nuclei(2 * n, seed=3)
    order = np.random.default_rng(5).permutation(20)
    slide_of = {
        (p, half): f"TP-0000_{order[2 * p + half]:02d}"
        for p in range(10)
        for half in (0, 1)
    }
    half = (np.arange(len(y)) // n) % 2
    y = np.where(half == 1, 0, y).astype(np.int8)
    ids = np.array(nucleus_ids(1, len(y)))
    for name in ("sup", "ign", "runs"):
        (root / name).mkdir()
    ignored = None
    for (p, h), slide_id in slide_of.items():
        of = (patient == p) & (half == h)
        if h == 0:
            labelled = pd.DataFrame({"id": ids[of], "annot_label": y[of]})
            # a nucleus without a supervision row is benign
            labelled[labelled["annot_label"] == 1].to_parquet(
                root / "sup" / f"{slide_id}.parquet"
            )
        if (p, h) == (3, 0):
            benign = np.flatnonzero(of & (y == 0))[:5]
            ignored = benign
            pd.DataFrame(
                {
                    "id": ids[np.r_[benign, np.flatnonzero(of)[-1]]],
                    "ignore_label": [1] * 5 + [0],
                }
            ).to_parquet(root / "ign" / f"{slide_id}.parquet")
        for model, runs in (("reference", REFERENCE), ("compared", COMPARED)):
            for seed, run_id in enumerate(runs):
                folder = root / "runs" / run_id
                folder.mkdir(exist_ok=True)
                pd.DataFrame(
                    {"id": ids[of], "nuclei_prediction": probs[model][seed][of]}
                ).sample(frac=1, random_state=0).to_parquet(
                    folder / f"{slide_id}.parquet"
                )
    meta = pd.DataFrame(
        {
            "slide_id": list(slide_of.values()),
            "patient_id": [int(REAL[p]) for p, _ in slide_of],
            "is_carcinoma": [h == 0 for _, h in slide_of],
        }
    ).sample(frac=1, random_state=1)
    meta.to_parquet(root / "meta.parquet")
    pd.DataFrame(
        {
            "patient_id": REAL[::-1],
            "thesis_label": PATIENTS[::-1],
            "case_id": [f"8{i:04d}" for i in range(10)],
        }
    ).to_csv(root / "mapping.csv", index=False)
    shuffled = np.random.default_rng(7).permutation(10)
    np.savez(
        root / "resamples.npz",
        patients=np.array(REAL)[shuffled],
        multiplicities=resamples(150)[:, shuffled].astype(np.int16),
        seed=20261114,
    )
    keep = np.ones(len(y), bool)
    keep[ignored] = False
    return {
        "y": y[keep],
        "patient": patient[keep],
        "probs": {m: p[:, keep] for m, p in probs.items()},
        "slides": list(slide_of.values()),
    }


def files_config(root: Path, *overrides: str) -> DictConfig:
    return composed(
        *FAST,
        "metadata_uri=test-slides",
        f"supervision_dir={root}/sup",
        f"test_ignore_dir={root}/ign",
        f"cache_dir={root}/cache",
        f"patient_label_mapping={root}/mapping.csv",
        *overrides,
    )


def patch_downloads(monkeypatch: pytest.MonkeyPatch, root: Path) -> None:
    def stored_artifact(run_id: str, artifact_path: str, dst_path: str = "") -> str:
        if artifact_path == "predictions":
            return str(root / "runs" / run_id)
        assert artifact_path == "bootstrap_resamples.npz"
        return str(root / "resamples.npz")

    monkeypatch.setattr(mp, "download_artifacts", lambda _: str(root / "meta.parquet"))
    monkeypatch.setattr(predictions, "download_artifacts", stored_artifact)


def test_inputs_are_read_from_the_stored_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cohort = write_cohort(tmp_path)
    patch_downloads(monkeypatch, tmp_path)
    inputs, counts, private = mp.load_inputs(files_config(tmp_path))
    assert inputs.patients == PATIENTS
    # nuclei come sorted by slide id and key; per patient they are the written ones
    for i in range(10):
        of, written = inputs.patient == i, cohort["patient"] == i
        assert of.sum() == written.sum()
        assert inputs.y[of].sum() == cohort["y"][written].sum()
        for model in mp.MODELS:
            assert np.sort(inputs.probs[model][1][of]) == pytest.approx(
                np.sort(cohort["probs"][model][1][written])
            )
    assert inputs.probs["thesis"] is not inputs.probs["compared"]
    assert np.array_equal(inputs.probs["thesis"], inputs.probs["reference"])
    assert {m: p.shape[0] for m, p in inputs.probs.items()} == {
        "reference": 3,
        "compared": 3,
        "thesis": 3,
    }
    # the resamples name patients by their real ids in another order
    assert np.array_equal(inputs.weights, resamples(150))
    assert counts["ignored_nuclei"] == 5 and counts["labeled_nuclei"] == len(inputs.y)
    assert counts["test_slides"] == 20 and counts["carcinoma_slides"] == 10
    assert set(private) >= {*REAL, *cohort["slides"], "80003"}


def test_comparison_from_stored_files_to_logged_tables(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cohort = write_cohort(tmp_path)
    patch_downloads(monkeypatch, tmp_path)
    store = stored()
    store.patch(monkeypatch)
    probs = cohort["probs"] | {"thesis": cohort["probs"]["reference"]}
    written = mp.Inputs(cohort["y"], cohort["patient"], PATIENTS, probs, resamples(150))
    printed = {"thesis": thesis_table(written, 0.3)}
    config = OmegaConf.merge(files_config(tmp_path), printed)
    out = tmp_path / "out"
    out.mkdir()
    checks = mp.compute(config, store, out, tmp_path)
    assert {f.name for f in out.iterdir()} == {
        *mp.FILES.values(),
        "runs.csv",
        "checks.json",
        "summary.md",
    }
    assert checks["decision"]["outcome"] in (mp.HOLDS, mp.FAILS, mp.OPEN)
    assert checks["decision"]["patients_higher"] >= 6
    assert checks["thesis"]["patient_counts_equal_the_thesis"]
    assert json.loads((out / "checks.json").read_text())["counts"]["patients"] == 10
    per_patient = pd.read_csv(out / mp.FILES["per_patient"])
    assert per_patient["patient"].tolist() == PATIENTS
    assert per_patient["labeled_nuclei"].sum() == len(cohort["y"])
    text = (out / "summary.md").read_text()
    assert "The thesis runs reproduce the per-patient table" in text
    assert not any(slide in text for slide in cohort["slides"])
    # a table of another cohort is refused before anything is compared
    other = OmegaConf.merge(config, {"thesis": {"validation_threshold": 0.6}})
    with pytest.raises(AssertionError, match="off the thesis table"):
        mp.compute(other, store, out, tmp_path)
