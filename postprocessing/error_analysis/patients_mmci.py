"""Per-patient results and errors of the nucleus-level shape model on the MMCI test set.

From the stored test predictions of `results_run` (`test_results/mmci.py`), per patient and pooled:
AUPRC, calibrated AUPRC and AUROC, recall and false positive rate at two validation thresholds
(recall 0.90 and Youden), score quantiles, and whether the carcinoma (benign) scores of a patient
are unusually low (high) next to the other patients. Another pathology and Exclude nuclei are
ignored, as at the tile level; the config also allows counting them as benign.

No run stores validation predictions, so they are made here and cached in `inference_cache_dir`. The
stored test predictions predate a fix of the block mask (`inference.block_mask_fix_commit`), so the
mask from before the fix is used; re-predicting the test set measures the agreement.

Patients are named P1-P10. The run is a child of `results_run`, whose tables must be reproduced.

    python -m postprocessing.error_analysis.patients_mmci
"""

import json
import re
import subprocess
import types
from pathlib import Path
from tempfile import TemporaryDirectory

import hydra
import numpy as np
import pandas as pd
import torch
from hydra.utils import instantiate
from lightning.fabric.utilities.apply_func import move_data_to_device
from mlflow.artifacts import download_artifacts
from mlflow.tracking import MlflowClient
from numpy.typing import NDArray
from omegaconf import DictConfig
from rationai.mlkit import autolog, with_cli_args
from rationai.mlkit.lightning.loggers import MLFlowLogger
from tqdm import tqdm

import nuclei_graph.data.datamodules.collator as collator_module
from nuclei_graph.data.datasets.crop.prediction import PredictionDataset
from nuclei_graph.mlflow_utils import tag_parent_run
from postprocessing.common import REPO, code_commit, sha256
from postprocessing.predictions import (
    label_predictions,
    load_ignore,
    load_labels,
    load_run,
    nucleus_keys,
    run_config,
    validation_slides,
)
from postprocessing.privacy import check_private
from postprocessing.stats import (
    bin_logits,
    calibrated_ap,
    calibration,
    operating_point,
    percentile_interval,
    recall_threshold,
    replicate_metrics,
    slide_histograms,
    to_logits,
    torch_metrics,
    youden_threshold,
)
from postprocessing.test_results.mmci import (
    IGNORE_RULES,
    ignore_directory,
    ignore_rule,
)


METRICS = ("AUPRC", "AUROC")
OPS = ("recall", "FPR", "TP", "FP", "FN")
CKPT_EPOCH = re.compile(r"epoch=(\d+)")
DATA_KEYS = ("block_size", "k", "context")
DATASET_KEYS = ("embedding_mode", "alpha", "efd_order", "patch_size")

Groups = list[tuple[str, NDArray[np.bool_]]]  # the patients, then "pooled"


def reference(config: DictConfig, client: MlflowClient, tmp: Path) -> dict:
    """The results run: its evaluation and training runs, checks, tables and replicates."""
    files = {
        name: client.download_artifacts(config.results_run, name, str(tmp))
        for name in (
            "checks.json",
            "runs.csv",
            "nucleus_results_mmci.csv",
            "nucleus_per_patient_mmci.csv",
            "replicates.npz",
        )
    }
    params = client.get_run(config.results_run).data.params
    run_rule = tuple(
        params.get(k, "False") == "True"
        for k in ("ignore_another_pathology", "ignore_exclude")
    )
    rule = ignore_rule(config)
    assert run_rule == rule, f"results run rule {run_rule} != {rule}"
    checks = json.loads(Path(files["checks.json"]).read_text())
    assert checks["resamples"]["run"] == config.resamples_run

    runs = pd.read_csv(files["runs.csv"])
    eval_runs, training_runs = list(runs["eval_run"]), list(runs["training_run"])
    for e, t in zip(eval_runs, training_runs, strict=True):
        assert client.get_run(e).data.tags["mlflow.parentRunId"] == t
    replicates = np.load(files["replicates.npz"])
    assert [str(r) for r in replicates["eval_runs"]] == eval_runs
    return {
        "checks": checks,
        "eval_runs": eval_runs,
        "training_runs": training_runs,
        "checkpoint_epochs": [int(v) for v in runs["checkpoint_epoch"]],
        "pooled": pd.read_csv(files["nucleus_results_mmci.csv"]).iloc[0],
        "per_patient": pd.read_csv(files["nucleus_per_patient_mmci.csv"]),
        "replicates": {m: replicates[m] for m in METRICS},
    }


# --- predictions made here (block mask from before the fix) ---


def use_prefix_block_mask(fix_commit: str) -> None:
    """Points the collator at the block mask of the commit before `fix_commit`.

    The evaluated models were trained, and their test predictions made, before the fix.
    """
    src = subprocess.run(
        ["git", "show", f"{fix_commit}^:nuclei_graph/data/block_mask.py"],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    legacy = types.ModuleType("block_mask_prefix")
    exec(compile(src, "block_mask_prefix.py", "exec"), legacy.__dict__)  # noqa: S102
    collator_module.create_ragged_block_quantized_knn_mask = (
        legacy.create_ragged_block_quantized_knn_mask
    )


def load_model(
    client: MlflowClient, train_cfg: dict, train_run: str, epoch: int, tmp: Path
) -> torch.nn.Module:
    ckpts = [f.path for f in client.list_artifacts(train_run, "checkpoints")]
    assert len(ckpts) == 1, f"{train_run}: {len(ckpts)} checkpoints"
    assert int(CKPT_EPOCH.search(ckpts[0]).group(1)) == epoch, (
        "checkpoint != results run's"
    )
    local = Path(client.download_artifacts(train_run, ckpts[0], str(tmp / train_run)))
    if local.is_dir():
        (local,) = list(local.rglob("*.ckpt"))
    model = instantiate(train_cfg["model"])
    state = torch.load(local, map_location="cpu", weights_only=False)["state_dict"]
    model.load_state_dict(state)
    return model.eval()


def predict(
    client: MlflowClient,
    runs: list[tuple[str, int, dict]],
    slides: pd.DataFrame,
    paths: list[Path],
    tmp: Path,
    device: str,
) -> list[pd.DataFrame]:
    """(slide, key, p) of every nucleus of `slides` (index = row in `slides`) per run; cached.

    The inputs do not depend on the seed, so each slide's batch is built once (in process:
    no DataLoader workers, /dev/shm is small) and passed through all the models.
    """
    if all(p.exists() for p in paths):
        return [pd.read_parquet(p) for p in paths]
    cfgs = [cfg["data"] for _, _, cfg in runs]
    for d in cfgs[1:]:
        assert {k: d[k] for k in DATA_KEYS} == {k: cfgs[0][k] for k in DATA_KEYS}
        assert {k: d["dataset"].get(k) for k in DATASET_KEYS} == {
            k: cfgs[0]["dataset"].get(k) for k in DATASET_KEYS
        }
    d = cfgs[0]
    models = [
        load_model(client, cfg, run, epoch, tmp).to(device) for run, epoch, cfg in runs
    ]
    ds = PredictionDataset(
        slides.reset_index(drop=True),
        embedding_mode=d["dataset"]["embedding_mode"],
        alpha=d["dataset"]["alpha"],
        efd_order=d["dataset"]["efd_order"],
        patch_size=d["dataset"].get("patch_size"),
    )
    collate = collator_module.GraphCollator(
        block_size=d["block_size"], k=d["k"], predict=True, context=d["context"]
    )
    frames: list[list[pd.DataFrame]] = [[] for _ in models]
    for s in tqdm(range(len(ds)), desc=paths[0].stem.split("_")[-1]):
        batch = collate([ds[s]])
        inputs = move_data_to_device(
            {k: v for k, v in batch.items() if k != "metadata"}, device
        )
        ids = pd.Series(np.asarray(batch["metadata"]["nuclei_ids"][0]))
        keys = nucleus_keys(ids)
        for m, model in enumerate(models):
            with torch.inference_mode():
                logits = model(inputs)["nuclei"].squeeze(-1)
            p = torch.sigmoid(logits).float().cpu().numpy().ravel()
            assert len(p) == len(ids)
            frames[m].append(
                pd.DataFrame(
                    {"slide": np.full(len(p), s, np.int16), "key": keys, "p": p}
                )
            )
    out = []
    for f, path in zip(frames, paths, strict=True):
        df = pd.concat(f, ignore_index=True).sort_values(
            ["slide", "key"], ignore_index=True
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(path, index=False)
        out.append(df)
    return out


def predictions_made_here(
    config: DictConfig,
    client: MlflowClient,
    ref: dict,
    train_cfgs: list[dict],
    splits: dict[str, pd.DataFrame],
    tmp: Path,
) -> list[list[pd.DataFrame]]:
    """Each split's predictions per training run, with the settings of the stored ones."""
    torch.set_num_threads(config.inference.threads)
    # as nuclei_graph/__main__.py (TF32 matmuls on GPU, as the stored test predictions)
    torch.set_float32_matmul_precision("high")
    use_prefix_block_mask(config.inference.block_mask_fix_commit)
    device = str(config.inference.device)
    cache = Path(config.inference_cache_dir) / device
    trained = ref["training_runs"]
    runs = list(zip(trained, ref["checkpoint_epochs"], train_cfgs, strict=True))
    return [
        predict(
            client,
            runs,
            slides,
            [cache / f"{t}_{split}.parquet" for t in trained],
            tmp,
            device,
        )
        for split, slides in splits.items()
    ]


# --- labels ---


def stack_seeds(frames: list[pd.DataFrame]) -> tuple[pd.DataFrame, NDArray]:
    """The (slide, key) shared by the seeds, and the probabilities (seeds, nuclei)."""
    keys = frames[0][["slide", "key"]]
    assert all(f[["slide", "key"]].equals(keys) for f in frames[1:]), "seeds differ"
    return keys, np.stack([f["p"].to_numpy() for f in frames])


def ignore_masks(
    slides: pd.DataFrame, ignore_dir: Path | None, keys: pd.DataFrame
) -> dict[str, NDArray[np.bool_]]:
    """Nuclei in the ignore files, and the Another pathology / Exclude parts of them."""
    parts = ("another_pathology", "exclude")
    if ignore_dir is None:
        return {k: np.zeros(len(keys), bool) for k in ("ignore", *parts)}
    ign = load_ignore(slides, ignore_dir)
    merged = keys.merge(ign, on=["slide", "key"], how="left", validate="1:1")
    ignore = merged["ignore"].eq(True).to_numpy()
    assert int(ignore.sum()) == len(ign), "ignore rows without a nucleus"
    if "exclude" not in merged:  # Another pathology files only
        none = np.zeros(len(keys), bool)
        return {"ignore": ignore, "another_pathology": ignore, "exclude": none}
    return {"ignore": ignore, **{k: merged[k].eq(1).to_numpy() for k in parts}}


def label(
    config: DictConfig, slides: pd.DataFrame, keys: pd.DataFrame
) -> tuple[NDArray, int]:
    """Labels of the nuclei `keys`, and how many of carcinoma slides have no supervision row."""
    labels = load_labels(slides, Path(config.supervision_dir), config.label_column)
    return label_predictions(keys, labels, slides["is_carcinoma"].to_numpy(bool))


def seed_mean(probs: NDArray) -> NDArray[np.float64]:
    return probs.astype(np.float64).mean(0)


def choose_thresholds(
    config: DictConfig, val: pd.DataFrame, predictions: list[pd.DataFrame]
) -> tuple[dict, dict]:
    """The recall and Youden thresholds of the validation nuclei, and the counts.

    Another pathology is ignored and Exclude is benign, as in the training supervision,
    whatever the test rule.
    """
    keys, probs = stack_seeds(predictions)
    y, unmatched = label(config, val, keys)
    ignore = ignore_masks(val, Path(config.another_pathology_dir), keys)["ignore"]
    y, score = y[~ignore], seed_mean(probs[:, ~ignore])

    target = float(config.target_recall)
    youden, j = youden_threshold(y, score)
    thresholds = {
        "recall90": {
            "threshold": recall_threshold(y, score, target),
            "rule": f"highest score with validation recall >= {target}",
        },
        "youden": {
            "threshold": youden,
            "rule": "argmax over distinct validation scores t of TPR - FPR (s >= t); highest t on ties",
            "J": j,
        },
    }
    for name, t in thresholds.items():
        t["validation"] = operating_point(y, score, t["threshold"])
        expected = (config.expected_thresholds or {}).get(name)
        assert expected in (None, t["threshold"]), (
            f"{name} threshold {t['threshold']} != {expected}"
        )
    counts = {
        "slides": len(val),
        "carcinoma_slides": int(val["is_carcinoma"].sum()),
        "patients": int(val["patient_id"].nunique()),
        "labelled_nuclei": len(y),
        "carcinoma_nuclei": int(y.sum()),
        "ignored_nuclei": int(ignore.sum()),
        "prevalence": float(y.mean()),
        "carcinoma_slide_nuclei_without_supervision_row": unmatched,
    }
    return thresholds, counts


def check_ignored(
    config: DictConfig,
    ref: dict,
    masks: dict[str, NDArray],
    another: NDArray,
    y: NDArray,
    slide: NDArray,
) -> dict:
    """Counts of the ignored test nuclei, checked against the regions of the results run."""
    ignore_ap, ignore_ex = ignore_rule(config)
    regions = ref["checks"]["regions"]
    assert int(another.sum()) == regions["another_ignore_files"]
    assert int(y[another].sum()) == 0, "an Another pathology nucleus is labelled 1"
    counts: dict[str, object] = {"rule": IGNORE_RULES[(ignore_ap, ignore_ex)]}
    for name, key in (
        ("ignored", "ignore"),
        ("another_pathology_ignored", "another_pathology"),
        ("exclude_ignored", "exclude"),
    ):
        counts[name] = int(masks[key].sum())
        counts[f"{name}_slides"] = int(np.unique(slide[masks[key]]).size)
        counts[f"{name}_labelled_1"] = int(y[masks[key]].sum())
    counts["exclude_nuclei_in_polygons"] = regions["exclude"]
    counts["exclude_polygon_slides"] = regions["slides_with_exclude"]
    assert counts["ignored_labelled_1"] == 0, "an ignored nucleus was positive"
    if ignore_ex:
        assert counts["exclude_ignored"] == regions["exclude"]
    if ignore_ap:
        assert counts["another_pathology_ignored"] == int(another.sum())
    return counts


# --- tables ---


def patient_tables(
    config: DictConfig,
    y: NDArray,
    probs: NDArray,
    groups: Groups,
    thresholds: dict[str, float],
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Metrics (mean over the seeds) and operating points (seed-mean score) per patient."""
    pooled = float(y.mean())
    pi0 = {str(v): pooled if str(v) == "pooled" else float(v) for v in config.pi0}
    score = seed_mean(probs)
    rows, ops, per_seed, max_check = [], [], [], 0.0
    for name, sel in groups:
        ys, pi = y[sel], float(y[sel].mean())
        seeds = []
        for p in probs:
            ps = p[sel]
            e = torch_metrics(ys, ps)
            max_check = max(max_check, abs(calibrated_ap(ys, ps, 1.0) - e["AUPRC"]))
            calibrated = {
                f"calibrated_AUPRC_pi0_{n}": calibrated_ap(ys, ps, calibration(pi, q))
                for n, q in pi0.items()
            }
            seeds.append({"AUPRC": e["AUPRC"], **calibrated, "AUROC": e["AUROC"]})
        per_seed.append({"patient": name, "seeds": seeds})
        op = {k: operating_point(ys, score[sel], t) for k, t in thresholds.items()}
        rows.append(
            {
                "patient": name,
                "labelled_nuclei": int(sel.sum()),
                "carcinoma_nuclei": int(ys.sum()),
                "prevalence": pi,
                **pd.DataFrame(seeds).mean().to_dict(),
                **{f"{k}_youden": op["youden"][k] for k in OPS},
            }
        )
        ops.append(
            {"patient": name} | {f"{k}_{t}": o[k] for t, o in op.items() for k in OPS}
        )
    assert max_check <= float(config.calibration_check_tolerance), (
        f"calibrated AP with c = 1 != torchmetrics AUPRC ({max_check:.2e})"
    )
    checks = {
        "pi0": pi0,
        "calibration_check": {"c": 1.0, "max_abs_diff_vs_torchmetrics": max_check},
        "per_seed": per_seed,
    }
    return pd.DataFrame(rows), pd.DataFrame(ops), checks


def agreement(
    config: DictConfig, ref: dict, table: pd.DataFrame, per_seed: list[dict]
) -> dict:
    """Differences from the results run's tables."""
    t = table.set_index("patient")
    pooled, t = t.loc["pooled"], t.drop("pooled")
    stored = ref["per_patient"]
    if "patient_labels" not in ref["checks"]:  # logged before the thesis labels
        thesis = stored["patient"].map(dict(config.thesis_from_old))
        stored = stored.assign(patient=thesis)
    stored = stored.set_index("patient").loc[t.index]
    counts = {
        "labelled_nuclei_equal": bool(
            (stored["labeled_nuclei"] == t["labelled_nuclei"]).all()
        ),
        "carcinoma_nuclei_equal": bool(
            (stored["positive_nuclei"] == t["carcinoma_nuclei"]).all()
        ),
    }
    prevalence = {
        "prevalence_max_abs_diff": float(
            (stored["prevalence"] - t["prevalence"]).abs().max()
        ),
        "pooled_prevalence_abs_diff": abs(
            float(ref["pooled"]["prevalence"]) - pooled["prevalence"]
        ),
    }
    metrics = {
        f"{m}_max_abs_diff": float((stored[m] - t[m]).abs().max()) for m in METRICS
    } | {
        f"pooled_{m}_seed_{k}_abs_diff": abs(
            float(ref["pooled"][f"{m}_seed_{k}"]) - seed[m]
        )
        for m in METRICS
        for k, seed in enumerate(per_seed[-1]["seeds"], start=1)
    }
    out = counts | prevalence | metrics
    assert all(counts.values()), out
    assert max(prevalence.values()) < 1e-12, out
    # torchmetrics computes in float32: recomputations agree to a few float32 ulps (~1e-7)
    assert max(metrics.values()) <= float(config.agreement_tolerance), out
    return out


def score_quantiles(
    config: DictConfig, y: NDArray, score: NDArray, groups: Groups
) -> pd.DataFrame:
    qs = [float(q) for q in config.quantiles]
    rows = []
    for name, sel in groups[:-1]:
        for cls, value in (("carcinoma", 1), ("benign", 0)):
            s = score[sel & (y == value)]
            rows.append(
                {
                    "patient": name,
                    "class": cls,
                    "n": len(s),
                    "prevalence": float(y[sel].mean()),
                    **{
                        f"p{round(q * 100)}": float(v)
                        for q, v in zip(qs, np.quantile(s, qs), strict=True)
                    },
                }
            )
    out = pd.DataFrame(rows)
    assert out["n"].sum() == len(y)
    return out


def diagnostics(
    config: DictConfig,
    y: NDArray,
    probs: NDArray,
    groups: Groups,
    table: pd.DataFrame,
    ops: pd.DataFrame,
) -> pd.DataFrame:
    """Each patient's ranking and scores against those of the other patients."""
    c = config.diagnostics
    column = f"calibrated_AUPRC_pi0_{config.pi0[0]}"
    calibrated = table.set_index("patient")[column].drop("pooled")
    recall = ops.set_index("patient")["recall_recall90"]
    rows = []
    for name, sel in groups[:-1]:
        own, others, share = [], [], []
        for p in probs:
            own.append(float(np.median(p[sel & (y == 1)])))
            others.append(float(np.median(p[~sel & (y == 1)])))
            p99 = float(np.quantile(p[~sel & (y == 0)], 0.99))
            share.append(float(np.mean(p[sel & (y == 0)] > p99)))
        ap, ap_others = float(calibrated[name]), float(calibrated.drop(name).median())
        median, median_others = float(np.mean(own)), float(np.mean(others))
        rows.append(
            {
                "patient": name,
                "calibrated_AUPRC": ap,
                "others_median_calibrated_AUPRC": ap_others,
                "clearly_below": ap < ap_others - c.clearly_below_margin,
                "carcinoma_median": median,
                "others_carcinoma_median": median_others,
                "benign_share_above_others_p99": float(np.mean(share)),
                "fn_tendency": median < median_others - c.fn_median_margin,
                "fp_tendency": float(np.mean(share)) > c.fp_share_factor * 0.01,
                "recall_at_operating_point": float(recall[name]),
            }
        )
    out = pd.DataFrame(rows)
    out["verdict"] = [verdict(r) for r in out.itertuples()]
    return out


def verdict(r: object) -> str:
    """One line: ranking (calibrated AUPRC) vs the others, then what the diagnostics show."""
    gap = f"calibrated AUPRC {r.calibrated_AUPRC:.3f} vs {r.others_median_calibrated_AUPRC:.3f} for the others"
    fn = (
        f"carcinoma median {r.carcinoma_median:.3f} vs {r.others_carcinoma_median:.3f}, "
        f"recall {r.recall_at_operating_point:.2f} at the operating point"
    )
    fp = f"{r.benign_share_above_others_p99:.1%} of benign above the others' p99 vs 1%"
    causes = []
    if r.fn_tendency:
        causes.append(f"false negatives ({fn})")
    if r.fp_tendency:
        causes.append(f"false positives ({fp})")
    if r.clearly_below:
        if not causes:
            return (
                f"Clearly below ({gap}); neither diagnostic explains it ({fn}; {fp})."
            )
        return f"Clearly below ({gap}), explained by " + " and ".join(causes) + "."
    if not causes:
        return f"On par ({gap}); no false-negative or false-positive tendency."
    return (
        f"On par in ranking ({gap}), but with a tendency to "
        + " and ".join(causes)
        + " (scores shifted against the other patients, not ranked worse within the patient)."
    )


def hard_negatives(
    y: NDArray,
    probs: NDArray,
    slide: NDArray,
    another: NDArray,
    patient_of_slide: NDArray,
    threshold: float,
) -> pd.DataFrame:
    """False positives among Another pathology and other benign nuclei of the slides with it."""
    score = seed_mean(probs)
    slides = np.unique(slide[another])
    names = []
    for s in slides:
        mine = [o for o in slides if patient_of_slide[o] == patient_of_slide[s]]
        names.append(f"{patient_of_slide[s]} slide {mine.index(s) + 1}/{len(mine)}")
    rows = []
    for name, members in [
        *sorted(zip(names, slides[:, None], strict=True), key=lambda x: x[0]),
        ("pooled", slides),
    ]:
        on = np.isin(slide, members)
        for group, mask in (
            ("another_pathology", on & another),
            ("other_benign", on & ~another & (y == 0)),
        ):
            s = score[mask]
            fp = int((s >= threshold).sum())
            rows.append(
                {
                    "slide": name,
                    "group": group,
                    "n": len(s),
                    "FP_youden": fp,
                    "FPR_youden": fp / len(s),
                    "median_score": float(np.median(s)),
                    "FPR_youden_seed_mean": float(
                        np.mean([(p[mask] >= threshold).mean() for p in probs])
                    ),
                }
            )
    return pd.DataFrame(rows)


def prevalence_order(table: pd.DataFrame) -> pd.DataFrame:
    """Whether P1-P10 are still ordered by their share of carcinoma nuclei."""
    out = table[["patient", "prevalence"]].iloc[:-1].copy()
    rank = out["prevalence"].rank(ascending=False, method="first").astype(int)
    out["rank_by_prevalence"] = rank
    out["order_holds"] = rank == np.arange(1, len(out) + 1)
    return out


# --- checks ---


def rerun_check(
    y: NDArray, probs: NDArray, rerun: NDArray, groups: Groups, threshold: float
) -> dict:
    """How closely the test predictions made here reproduce the stored ones."""
    diffs = [np.abs(a - b) for a, b in zip(rerun, probs, strict=True)]
    auprc = [[torch_metrics(y, p)["AUPRC"] for p in ps] for ps in (probs, rerun)]
    ops = [
        [operating_point(y[sel], score[sel], threshold) for _, sel in groups]
        for score in (seed_mean(probs), seed_mean(rerun))
    ]
    return {
        "per_seed_abs_diff": [
            {
                "max": float(d.max()),
                "mean": float(d.mean()),
                "q99": float(np.quantile(d, 0.99)),
            }
            for d in diffs
        ],
        "pooled_AUPRC_stored_seed_mean": float(np.mean(auprc[0])),
        "pooled_AUPRC_rerun_seed_mean": float(np.mean(auprc[1])),
        **{
            f"max_abs_diff_{k}": max(
                abs(a[k] - b[k]) for a, b in zip(*ops, strict=True)
            )
            for k in ("recall", "FPR")
        },
    }


def bootstrap(
    config: DictConfig,
    ref: dict,
    test: pd.DataFrame,
    slide: NDArray,
    y: NDArray,
    probs: NDArray,
) -> dict:
    """Intervals over the results run's patient resamples; its replicates must be reproduced."""
    path = Path(
        download_artifacts(
            run_id=config.resamples_run, artifact_path=config.resamples_artifact
        )
    )
    checksum = sha256(path)
    assert checksum == ref["checks"]["resamples"]["sha256"]
    r = np.load(path)
    assert int(r["seed"]) == int(config.resamples_seed)
    patients = [str(p) for p in r["patients"]]
    assert sorted(patients) == sorted(test["patient_id"].unique())
    column = {p: i for i, p in enumerate(patients)}
    weights = r["multiplicities"][:, test["patient_id"].map(column).to_numpy()]
    weights = weights.astype(np.float64)

    hist = ref["checks"]["histogram"]
    n_bins = int(hist["n_bins"])
    logits = [to_logits(p) for p in probs]
    finite = np.concatenate([lg[np.isfinite(lg)] for lg in logits])
    lo, hi = float(finite.min()), float(finite.max())
    del finite
    assert [lo, hi] == hist["logit_range"], "logit range != results run's"

    reps = []
    for lg in logits:
        bins = bin_logits(lg, lo, hi, n_bins)
        pos, neg = slide_histograms(slide, bins, y, len(test), n_bins)
        reps.append(replicate_metrics(pos, neg, weights))
    out = {
        "resamples_run": config.resamples_run,
        "resamples_sha256": checksum,
        "n_resamples": len(weights),
        "unit": "patient (all slides and nuclei of a drawn patient, with multiplicity)",
        "histogram_bins": n_bins,
        "logit_range": [lo, hi],
    }
    for m in METRICS:
        rep = np.stack([r[m] for r in reps])
        diff = float(np.abs(rep - ref["replicates"][m]).max())
        assert diff <= float(config.replicate_tolerance), (
            f"{m} replicates differ: {diff}"
        )
        ci_lo, ci_hi = percentile_interval(rep.mean(0), float(config.ci_level))
        out[m] = {
            "ci_lo": ci_lo,
            "ci_hi": ci_hi,
            "max_abs_diff_replicates_vs_results_run": diff,
            "ci_lo_results_run": float(ref["pooled"][f"{m}_ci_lo"]),
            "ci_hi_results_run": float(ref["pooled"][f"{m}_ci_hi"]),
        }
    return out


# --- analysis ---


def compute(
    config: DictConfig, client: MlflowClient, out: Path, tmp: Path
) -> tuple[dict, list[str]]:
    ref = reference(config, client, tmp)
    train_cfgs = [run_config(client, t, tmp) for t in ref["training_runs"]]
    test = pd.read_parquet(download_artifacts(config.metadata_uri)).sort_values(
        "slide_id", ignore_index=True
    )
    val = validation_slides(config, train_cfgs)
    for slides in (test, val):
        slides["patient_id"] = slides["patient_id"].astype(str)
    assert not set(val["patient_id"]) & set(test["patient_id"]), (
        "validation patient in test"
    )
    val_made, test_made = predictions_made_here(
        config, client, ref, train_cfgs, {"validation": val, "test": test}, tmp
    )
    chosen, val_counts = choose_thresholds(config, val, val_made)
    thresholds = {k: t["threshold"] for k, t in chosen.items()}

    # test: stored predictions, labels under the rule
    stored = [
        load_run(
            e,
            test["slide_id"].tolist(),
            Path(config.test_cache_dir),
            config.predictions_artifact,
        )[0]
        for e in ref["eval_runs"]
    ]
    keys, probs = stack_seeds(stored)
    made_keys, made = stack_seeds(test_made)
    assert made_keys.equals(keys), "the predictions made here cover other nuclei"
    y, unmatched = label(config, test, keys)
    slide = keys["slide"].to_numpy()
    another = ignore_masks(test, Path(config.another_pathology_dir), keys)["ignore"]
    masks = ignore_masks(test, ignore_directory(config), keys)
    ignore_counts = check_ignored(config, ref, masks, another, y, slide)
    keep = ~masks["ignore"]
    y, slide, another = y[keep], slide[keep], another[keep]
    probs, made = probs[:, keep], made[:, keep]
    counts = ref["checks"]["counts"]
    assert len(y) == counts["labeled_nuclei"]
    assert int(y.sum()) == counts["positive_nuclei"]
    assert ignore_counts["ignored"] == counts["ignored_nuclei"]
    assert unmatched == counts["carcinoma_slide_nuclei_without_supervision_row"]

    # patients by thesis label
    mapping = pd.read_csv(config.patient_label_mapping, dtype=str)
    old_labels = dict(zip(mapping["patient"], mapping["thesis_label"], strict=True))
    assert old_labels == dict(config.thesis_from_old)
    label_of = dict(zip(mapping["patient_id"], mapping["thesis_label"], strict=True))
    assert set(label_of) == set(test["patient_id"])
    patient_of_slide = test["patient_id"].map(label_of).to_numpy()
    patient = patient_of_slide[slide]
    order = sorted(label_of.values(), key=lambda p: int(p[1:]))
    groups = [(p, patient == p) for p in order] + [("pooled", np.ones(len(y), bool))]

    table, ops, table_checks = patient_tables(config, y, probs, groups, thresholds)
    agree = agreement(config, ref, table, table_checks["per_seed"])
    ranks = prevalence_order(table)
    tables = {
        "patient_analysis_mmci": table,
        "patient_operating_points_mmci": ops,
        "patient_score_quantiles_mmci": score_quantiles(
            config, y, seed_mean(probs), groups
        ),
        "patient_diagnostics_mmci": diagnostics(config, y, probs, groups, table, ops),
        "thesis_order_mmci": ranks,
    }
    if not config.ignore_another_pathology:
        tables["hard_negatives_mmci"] = hard_negatives(
            y, probs, slide, another, patient_of_slide, thresholds["youden"]
        )
    for name, t in tables.items():
        t.to_csv(out / f"{name}.csv", index=False)

    checks = {
        "results_run": config.results_run,
        "eval_runs": ref["eval_runs"],
        "training_runs": ref["training_runs"],
        "checkpoint_epochs": ref["checkpoint_epochs"],
        "labels": "annot_label left-joined on (slide_id, id), missing -> 0, is_carcinoma = False -> 0; "
        "Another pathology and Exclude nuclei labelled 0, then the ignore rule",
        "ignore": ignore_counts,
        "test": {
            "slides": len(test),
            "carcinoma_slides": int(test["is_carcinoma"].sum()),
            "patients": len(order),
            "labelled_nuclei": len(y),
            "carcinoma_nuclei": int(y.sum()),
            "pooled_prevalence": float(y.mean()),
        },
        "validation": val_counts,
        "thresholds": chosen,
        "inference": {
            "device": str(config.inference.device),
            "block_mask": f"pre-fix ({config.inference.block_mask_fix_commit[:8]}^)",
            "rerun_of_test_vs_stored": rerun_check(
                y, probs, made, groups, thresholds["recall90"]
            ),
        },
        "agreement_with_results_run": agree,
        "bootstrap": bootstrap(config, ref, test, slide, y, probs),
        "thesis_order_holds": bool(ranks["order_holds"].all()),
        **table_checks,
    }
    (out / "checks.json").write_text(json.dumps(checks, indent=1, default=str))
    private = [
        *mapping["patient_id"],
        *mapping["case_id"],
        *(i for s in (test, val) for c in ("slide_id", "patient_id") for i in s[c]),
    ]
    return checks, private


@with_cli_args(["+postprocessing=error_analysis/patients_mmci"])
@hydra.main(
    config_path="../../configs", config_name="postprocessing", version_base=None
)
@autolog
def main(config: DictConfig, logger: MLFlowLogger) -> None:
    tag_parent_run(logger.run_id, config.results_run)
    logger.experiment.set_tag(logger.run_id, "code_commit", code_commit())
    with TemporaryDirectory() as tmp, TemporaryDirectory() as downloads:
        out = Path(tmp)
        checks, private = compute(config, logger.experiment, out, Path(downloads))
        check_private(out, private)
        logger.log_artifacts(tmp)
        table, ops = (
            pd.read_csv(out / f"{name}.csv").set_index("patient").loc["pooled"]
            for name in ("patient_analysis_mmci", "patient_operating_points_mmci")
        )
    boot, thresholds = checks["bootstrap"], checks["thresholds"]
    logger.log_metrics(
        {f"pooled/{k}": float(v) for k, v in (ops.to_dict() | table.to_dict()).items()}
        | {
            f"pooled/{m}_{ci}": boot[m][ci]
            for m in METRICS
            for ci in ("ci_lo", "ci_hi")
        }
        | {f"threshold/{k}": t["threshold"] for k, t in thresholds.items()}
        | {"validation/youden_J": thresholds["youden"]["J"]}
        | {
            f"validation/{m}_{k}": t["validation"][m]
            for k, t in thresholds.items()
            for m in ("recall", "FPR")
        }
    )


if __name__ == "__main__":
    main()
