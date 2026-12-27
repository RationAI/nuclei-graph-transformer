"""Coupling table of the compared configurations (context paper, analysis A1).

For the nine configurations of the sources, context and positions comparisons (three seeds each),
from their stored PANDA Radboud test predictions: the fixed metrics M1-M5 of the plan, and the
radius curve of the receptive-field analysis (Spearman of the logit with the carcinoma share
within r, and the partial correlation given log focus area), with intervals and paired
differences between configurations from the canonical slide resamples.

M1 and M5 take their thresholds from validation predictions and stay empty for the runs that
have none stored. Next to M1, the same detection rates are given at the threshold matched on all
benign nuclei, with isolated small foci apart.

    python -m postprocessing.context_paper.coupling_table

Stage `thresholds` gives only the validation thresholds, at the baseline's false-positive rate
over all benign nuclei, of the runs in `coupling.thresholds_only`: models that are not in the
table but are read at that rate elsewhere (the outline ladder in context_paper.piece_size_sweep).
These are training runs; stage `validation` (GPU) predicts the validation slides with them and
logs the predictions to its run, from which `thresholds` reads them (`coupling.validation_runs`).

    python -m postprocessing.context_paper.coupling_table 'stages=[validation,thresholds]'
    python -m postprocessing.context_paper.coupling_table 'stages=[thresholds]'
"""

import json
from collections import defaultdict
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp

import hydra
import numpy as np
import pandas as pd
import yaml
from mlflow.artifacts import download_artifacts
from mlflow.tracking import MlflowClient
from numpy.typing import NDArray
from omegaconf import DictConfig, OmegaConf
from rationai.mlkit import autolog, with_cli_args
from rationai.mlkit.lightning.loggers import MLFlowLogger
from scipy.stats import rankdata

import postprocessing.context_paper.local_prior_posthoc as lp
import postprocessing.foci.receptive_field_radboud as rf
import postprocessing.foci_training.small_foci_radboud as w1
from postprocessing.common import results_folder
from postprocessing.foci.foci_radboud import to_logit
from postprocessing.predictions import load_resamples, load_run, remap
from postprocessing.privacy import check_private
from postprocessing.run_at_commit import run_worker
from postprocessing.stats import percentile_interval, youden_threshold


STATS = ("spearman", "partial_log_area")
VALIDATION_ARTIFACT = "validation"  # folder of stage validation in its run
# validation predictions made by this process: training run -> file
PREDICTED: dict[str, Path] = {}
# what the models of one inference job share
JOB_KEYS = {
    "data": ("block_size", "k", "context", "dilation"),
    "dataset": ("embedding_mode", "alpha", "efd_order", "patch_size"),
}


# --------------------------------------------------------------------------
# Inputs
# --------------------------------------------------------------------------


def split_inputs(config: DictConfig, split: str) -> dict:
    data = w1.load_split(config, split)
    ix = w1.eval_index(config, data)
    g = lp.groups(data, ix, lp.read_prior(config, data))
    return {"data": data, "ix": ix, "g": g}


def test_logits(config: DictConfig, data: dict, eval_run: str) -> NDArray[np.float32]:
    """The stored test predictions of the evaluation run, as logits in split order."""
    dirs = [Path(d) for d in config.test_cache_dirs]
    cache = next((d for d in dirs if (d / f"{eval_run}.json").exists()), dirs[-1])
    slide_ids = data["slides"]["slide_id"].tolist()
    df = load_run(eval_run, slide_ids, cache, config.predictions_artifact)[0]
    df = w1.aligned(data, df, eval_run[:8])
    return to_logit(df["p"].to_numpy(), float(config.fusion.logit_clip))


@cache
def downloaded(run: str, artifact: str) -> Path:
    """An artifact of an MLflow run, downloaded once per process."""
    path = download_artifacts(
        run_id=run, artifact_path=artifact, dst_path=mkdtemp(prefix="coupling_")
    )
    return Path(path)


def stage_validation_file(config: DictConfig, run: str) -> Path | None:
    """Validation predictions of a training run made by stage validation, if there are any.

    Those of this process, else those logged by the run that `coupling.validation_runs` lists
    the training run under.
    """
    if run in PREDICTED:
        return PREDICTED[run]
    for logged, runs in (config.coupling.get("validation_runs") or {}).items():
        if run in runs:
            return downloaded(str(logged), f"{VALIDATION_ARTIFACT}/{run}.parquet")
    return None


def validation_logits(
    config: DictConfig, data: dict, eval_run: str
) -> NDArray[np.float32] | None:
    """Validation predictions of the run's checkpoint (stage validation or context_probes_extract).

    None if they are not stored, or if the run is listed as not reproducing its stored test
    predictions (`coupling.unverified_validation`).
    """
    stored = stage_validation_file(config, eval_run)
    if stored is not None:  # slides in the order of the split
        df = pd.read_parquet(stored, columns=["slide", "key", "p"])
        df = w1.aligned(data, df, f"{eval_run[:8]} validation")
        return to_logit(df["p"].to_numpy(), float(config.fusion.logit_clip))
    probes = Path(config.probes_dir)
    path = probes / "outputs" / f"{eval_run}_validation.parquet"
    if eval_run in config.coupling.get("unverified_validation", []):
        return None
    if not (path.exists() and path.with_name(f"{path.stem}_h.json").exists()):
        return None
    df = pd.read_parquet(path, columns=["slide", "key", "p"])
    probe_slides = pd.read_parquet(probes / "slides_validation.parquet")
    row = {sid: i for i, sid in enumerate(data["slides"]["slide_id"])}
    to_split = np.array([row[s] for s in probe_slides["slide_id"]], np.int16)
    df["slide"] = to_split[df["slide"].to_numpy()]
    df = w1.aligned(data, df, f"{eval_run[:8]} validation")
    return to_logit(df["p"].to_numpy(), float(config.fusion.logit_clip))


# --------------------------------------------------------------------------
# M1-M5
# --------------------------------------------------------------------------


def baseline_fpr(config: DictConfig, val: dict) -> tuple[float, float]:
    """FPR of the baseline at its validation Youden thresholds, seed mean.

    Over benign epithelium (the target of M1) and over all benign nuclei.
    """
    y, be = val["data"]["y"], val["g"]["benign_epi"]
    rates = []
    for run in config.coupling.configurations[config.coupling.baseline].eval_runs:
        z = validation_logits(config, val["data"], run)
        assert z is not None, f"baseline {run[:8]}: no validation predictions"
        hit = z >= youden_threshold(y, z)[0]
        rates.append((float(hit[be].mean()), float(hit[y == 0].mean())))
    epi, benign = np.mean(rates, axis=0)
    return float(epi), float(benign)


def matched_on_all_benign(config: DictConfig, z: NDArray, test: dict, t: float) -> dict:
    """Detection at the threshold `t` matched on all benign nuclei, and the isolated small foci.

    Isolated = small-focus nuclei with a carcinoma share of the other nuclei within the prior
    radius below `coupling.isolated_share`. The AUROCs need no threshold.
    """
    y, g = test["data"]["y"], test["g"]
    small, be = g["small"], g["benign_epi"]
    share = np.nan_to_num(g["share"], nan=0.0)
    isolated = small & (share < float(config.coupling.isolated_share))
    hit = z >= t
    return {
        "sens_small_at_benign": float(hit[small].mean()),
        "sens_isolated_at_benign": float(hit[isolated].mean()),
        "sens_other_carcinoma_at_benign": float(hit[(y == 1) & ~small].mean()),
        "benign_fpr_at_benign": float(hit[y == 0].mean()),
        "benign_epi_fpr_at_benign": float(hit[be].mean()),
        "auroc_small_vs_all_benign": lp.auroc(z[small], z[y == 0]),
        "auroc_isolated_vs_all_benign": lp.auroc(z[isolated], z[y == 0]),
        "auroc_isolated_vs_benign_epi": lp.auroc(z[isolated], z[be]),
        "isolated_nuclei": int(isolated.sum()),
    }


THRESHOLDED = (
    "sens_small_at_benign",
    "sens_isolated_at_benign",
    "sens_other_carcinoma_at_benign",
    "benign_fpr_at_benign",
    "benign_epi_fpr_at_benign",
)
EXTRA = (
    *THRESHOLDED,
    "auroc_small_vs_all_benign",
    "auroc_isolated_vs_all_benign",
    "auroc_isolated_vs_benign_epi",
)


def metric_rows(
    config: DictConfig,
    val: dict,
    test: dict,
    logits: dict,
    targets: tuple[float, float],
) -> pd.DataFrame:
    y, be = val["data"]["y"], val["g"]["benign_epi"]
    target, target_all = targets
    rows = []
    for name, c in config.coupling.configurations.items():
        for seed, run in enumerate(c.eval_runs, start=1):
            zv = validation_logits(config, val["data"], run)
            t_m1 = t_y = t_all = np.nan
            if zv is not None:
                t_y = youden_threshold(y, zv)[0]
                t_m1 = lp.threshold_at_fpr(zv[be], target)
                t_all = lp.threshold_at_fpr(zv[y == 0], target_all)
            z = logits[name][seed - 1]
            m = lp.metrics(z, test["data"], test["g"], t_m1, t_y)
            m |= matched_on_all_benign(config, z, test, t_all)
            if zv is None:
                m |= dict.fromkeys(("M1", "M5", *THRESHOLDED), np.nan)
            rows.append(
                {
                    "configuration": name,
                    "seed": seed,
                    "eval_run": run,
                    "validation_predictions": zv is not None,
                    "threshold_at_benign": t_all,
                    **m,
                }
            )
            print(f"  {name} {seed}", flush=True)
    return pd.DataFrame(rows)


def thresholds_only(
    config: DictConfig, val: dict, target: float, target_all: float
) -> pd.DataFrame:
    """Validation thresholds of every run of `coupling.thresholds_only` at the baseline's rates.

    `target_all` is the baseline's false-positive rate over all benign nuclei, `target` the one
    over benign epithelium; the thresholds are logits. Also the run's validation sensitivity at
    them and its validation AUROC.
    """
    y, epithelium = val["data"]["y"], val["g"]["benign_epi"]
    rows = []
    for name, runs in (config.coupling.get("thresholds_only") or {}).items():
        for seed, run in enumerate(runs, start=1):
            z = validation_logits(config, val["data"], run)
            assert z is not None, f"{name} {run[:8]}: no validation predictions"
            t = lp.threshold_at_fpr(z[y == 0], target_all)
            t_epi = lp.threshold_at_fpr(z[epithelium], target)
            rows.append(
                {
                    "configuration": name,
                    "seed": seed,
                    "eval_run": run,
                    "threshold_at_benign": t,
                    "benign_fpr_validation": float((z[y == 0] >= t).mean()),
                    "benign_epithelium_fpr_validation": float(
                        (z[epithelium] >= t).mean()
                    ),
                    "sensitivity_validation": float((z[y == 1] >= t).mean()),
                    "threshold_at_benign_epithelium": t_epi,
                    "sensitivity_at_benign_epithelium": float(
                        (z[y == 1] >= t_epi).mean()
                    ),
                    "auroc_validation": lp.auroc(z[y == 1], z[y == 0]),
                }
            )
            print(f"  {name} {seed}", flush=True)
    return pd.DataFrame(rows)


def stage_validation(config: DictConfig, out: Path) -> None:
    """Validation predictions of the training runs of `coupling.thresholds_only` (GPU).

    Every run is predicted with the code of its training commit, its training config and the
    checkpoint it stored, as in the small-foci study's stage predict; runs that share commit
    and data settings share an inference job. The predictions (slide, key, p; slides in the
    order of the split) go to `out`, so they are logged to the run. Runs listed in
    `coupling.validation_runs` have theirs and are skipped. The work files are temporary.
    """
    client = MlflowClient()
    slides = w1.split_slides(config, "validation")
    split = config.validation_split
    split = (float(split.size), split.stratify_col, split.group_col)
    have = {
        r for v in (config.coupling.get("validation_runs") or {}).values() for r in v
    }
    todo = [r for v in config.coupling.thresholds_only.values() for r in v]
    assert out.name == VALIDATION_ARTIFACT, out
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        slides_path = work / "slides_validation.parquet"
        slides.to_parquet(slides_path, index=False)
        jobs = defaultdict(list)
        for run in todo:
            if run in have:
                continue
            info = w1.training_info(client, run, work)
            assert info["final"], f"{run}: {info['status']}"
            d = info["train_cfg"]["data"]
            assert (d["split_size"], d["split_stratify_col"], d["split_group_col"]) == (
                split
            ), f"{run}: another validation split"
            folder = work / run  # of `<run>@epoch=<E>` too: weights of one epoch
            folder.mkdir(parents=True, exist_ok=True)
            ckpt = w1.download_checkpoint(
                client, info["training_run"], info["checkpoint"], folder
            )
            cfg = folder / "config-remapped.yaml"
            cfg.write_text(yaml.safe_dump(remap(info["train_cfg"], config)))
            shared = {k: d.get(k) for k in JOB_KEYS["data"]}
            shared |= {k: d["dataset"].get(k) for k in JOB_KEYS["dataset"]}
            job = info["commit"], json.dumps(shared, sort_keys=True)
            jobs[job].append((run, {"checkpoint": str(ckpt), "config": str(cfg)}))
        for i, ((commit, _), models) in enumerate(jobs.items()):
            outputs = [out / f"{run}.parquet" for run, _ in models]
            run_worker(
                "nucleus_inference_at_commit",
                commit,
                {
                    "slides": str(slides_path),
                    "runs": [m for _, m in models],
                    "outputs": [str(o) for o in outputs],
                    "device": str(config.inference.device),
                    "loader_workers": int(config.coupling.loader_workers),
                },
                work,
                f"validation_{i}",
            )
            for (run, _), output in zip(models, outputs, strict=True):
                PREDICTED[run] = output
                print(f"  validation predictions of {run[:8]}", flush=True)


def stage_thresholds(config: DictConfig, out: Path) -> None:
    val = split_inputs(config, "validation")
    target, target_all = baseline_fpr(config, val)
    print(
        f"== thresholds (baseline FPR: all benign {target_all:.6f})",
        flush=True,
    )
    t = thresholds_only(config, val, target, target_all)
    t.to_csv(out / "thresholds_only.csv", index=False)
    (out / "settings.json").write_text(
        json.dumps(
            {
                "baseline": str(config.coupling.baseline),
                "baseline_benign_epithelium_fpr_validation": target,
                "baseline_all_benign_fpr_validation": target_all,
                "thresholds_only": OmegaConf.to_container(
                    config.coupling.thresholds_only, resolve=True
                ),
            },
            indent=1,
        )
    )
    pd.set_option("display.width", 250)
    print(t.to_string())


# --------------------------------------------------------------------------
# Coupling: rank correlations of the logit with the carcinoma share
# --------------------------------------------------------------------------


def subsets(config: DictConfig, test: dict) -> tuple[list[dict], dict]:
    """Nuclei, shares and control of every (subset, radius); the check of the two share sources."""
    data, g = test["data"], test["g"]
    car = np.flatnonzero(data["y"] == 1)
    share = np.load(config.coupling.radius_share)
    radii = [float(r) for r in config.coupling.radii_um]
    assert share.shape == (len(car), len(radii) + 1), "radius shares: other nuclei"
    # the receptive-field shares against the neighbour sums of P1, at its radius
    j = radii.index(float(config.prior.radius_um))
    both = np.isfinite(share[:, j]) & np.isfinite(g["share"][car])
    gap = np.abs(share[both, j] - g["share"][car][both])
    check = {
        "share_max_abs_difference": float(gap.max()),
        "share_mean_abs_difference": float(gap.mean()),
        "nuclei_with_one_share_only": int(
            (np.isfinite(share[:, j]) != np.isfinite(g["share"][car])).sum()
        ),
    }
    assert check["share_mean_abs_difference"] < 1e-4, check
    log_area = np.log10(rf.focus_area(data)[car])
    labels = [f"{r:g} um" for r in radii] + ["slide"]
    out = []
    for name, sel in (
        ("carcinoma", np.ones(len(car), bool)),
        ("small foci", g["small"][car]),
    ):
        for k, label in enumerate(labels):
            ok = sel & np.isfinite(share[:, k])
            out.append(
                {
                    "subset": name,
                    "radius": label,
                    "idx": car[ok],
                    "share": share[ok, k],
                    "control": log_area[ok],
                }
            )
    benign = (data["y"] == 0) & np.isfinite(g["share"])
    for name, sel in (
        ("benign", benign),
        ("benign epithelium", benign & g["benign_epi"]),
    ):
        out.append(
            {
                "subset": name,
                "radius": labels[j],
                "idx": np.flatnonzero(sel),
                "share": g["share"][sel],
                "control": None,
            }
        )
    return out, check


def rank_correlations(
    zs: list[NDArray],
    share: NDArray,
    control: NDArray | None,
    slide: NDArray,
    weights: NDArray,
) -> dict[str, tuple[NDArray, NDArray]]:
    """Per stat: (the value of each seed, the seed mean in each resample).

    Spearman of logit and share, and its partial given `control` (NaN without one). The ranks
    are those of the whole subset: a resample reweights the per-slide sums of `rf.suff_stats`.
    """
    ry = rankdata(share)
    rz = np.zeros(len(share)) if control is None else rankdata(control)
    point, reps = [], []
    for z in zs:
        s = rf.suff_stats(slide, rankdata(z), ry, rz, weights.shape[1])
        with np.errstate(invalid="ignore", divide="ignore"):
            point.append(rf.corr_from_stats(s.sum(0)))
            reps.append(rf.corr_from_stats(weights @ s))
    return {
        stat: (
            np.array([float(p[k]) for p in point]),
            np.mean([r[k] for r in reps], 0),
        )
        for k, stat in enumerate(STATS)
    }


def coupling_tables(
    config: DictConfig, test: dict, logits: dict, subs: list[dict]
) -> dict[str, pd.DataFrame]:
    data = test["data"]
    b = config.bootstrap
    weights = load_resamples(
        b.resamples,
        data["slides"]["slide_id"].tolist(),
        test["ix"]["positive_slides"],
        int(b.resamples_seed),
    )
    level = float(b.ci_level)
    curve, seeds, diffs = [], [], []
    for sub in subs:
        tag = {"subset": sub["subset"], "radius": sub["radius"]}
        print(f"  {sub['subset']}, {sub['radius']}", flush=True)
        slide = data["slide"][sub["idx"]].astype(np.int64)
        res = {
            name: rank_correlations(
                [z[sub["idx"]] for z in zs],
                sub["share"],
                sub["control"],
                slide,
                weights,
            )
            for name, zs in logits.items()
        }
        for name, r in res.items():
            row = {**tag, "configuration": name, "nuclei": len(sub["idx"])}
            for stat in STATS:
                point, reps = r[stat]
                lo, hi = percentile_interval(reps, level)
                row |= {
                    stat: point.mean(),
                    f"{stat}_sd": point.std(ddof=1),
                    f"{stat}_lo": lo,
                    f"{stat}_hi": hi,
                }
                seeds += [
                    {**tag, "configuration": name, "stat": stat, "seed": i, "value": v}
                    for i, v in enumerate(point, start=1)
                ]
            curve.append(row)
        for c in config.coupling.comparisons:
            row = {**tag, "comparison": c.name, "label": c.label}
            for stat in STATS:
                point = sum(w * res[n][stat][0].mean() for n, w in c.weights.items())
                reps = sum(w * res[n][stat][1] for n, w in c.weights.items())
                lo, hi = percentile_interval(reps, level)
                row |= {stat: point, f"{stat}_lo": lo, f"{stat}_hi": hi}
            diffs.append(row)
    return {
        "coupling_radius_curve": pd.DataFrame(curve),
        "coupling_radius_curve_per_seed": pd.DataFrame(seeds),
        "coupling_differences": pd.DataFrame(diffs),
    }


# --------------------------------------------------------------------------
# analyze
# --------------------------------------------------------------------------


def summarize(
    config: DictConfig, per_seed: pd.DataFrame, curve: pd.DataFrame
) -> pd.DataFrame:
    """Per configuration: seed mean and SD of M1-M5, and the partial coupling of carcinoma nuclei."""
    cols = [*lp.METRICS, *EXTRA]
    stats = per_seed.groupby("configuration", sort=False)[cols].agg(["mean", "std"])
    stats.columns = ["_".join(c) for c in stats.columns]
    stats["seeds_with_thresholds"] = per_seed.groupby("configuration", sort=False)[
        "validation_predictions"
    ].sum()
    at = (curve["subset"] == "carcinoma") & (
        curve["radius"] == f"{float(config.prior.radius_um):g} um"
    )
    partial = curve[at].set_index("configuration")[
        ["partial_log_area", "partial_log_area_sd"]
    ]
    partial.columns = ["M3_carcinoma_partial_mean", "M3_carcinoma_partial_std"]
    labels = {n: c.label for n, c in config.coupling.configurations.items()}
    out = stats.join(partial).reset_index()
    out.insert(1, "label", out["configuration"].map(labels))
    return out


def stage_analyze(config: DictConfig, out: Path) -> None:
    val = split_inputs(config, "validation")
    test = split_inputs(config, "test")
    logits = {
        name: [test_logits(config, test["data"], run) for run in c.eval_runs]
        for name, c in config.coupling.configurations.items()
    }
    target, target_all = baseline_fpr(config, val)
    print(
        f"== M1-M5 (baseline FPR: benign epithelium {target:.4f}, all benign {target_all:.4f})",
        flush=True,
    )
    per_seed = metric_rows(config, val, test, logits, (target, target_all))
    per_seed.to_csv(out / "metrics_per_seed.csv", index=False)
    print("== coupling", flush=True)
    subs, check = subsets(config, test)
    tables = coupling_tables(config, test, logits, subs)
    for name, table in tables.items():
        table.to_csv(out / f"{name}.csv", index=False)
    summary = summarize(config, per_seed, tables["coupling_radius_curve"])
    summary.to_csv(out / "metrics_summary.csv", index=False)
    (out / "settings.json").write_text(
        json.dumps(
            {
                "coupling": OmegaConf.to_container(config.coupling, resolve=True),
                "baseline_benign_epithelium_fpr_validation": target,
                "baseline_all_benign_fpr_validation": target_all,
                "at_benign": "sensitivities and FPRs on test at the validation threshold giving the baseline's FPR over all benign nuclei; isolated = small-focus nuclei with a carcinoma share of the other nuclei within the prior radius below coupling.isolated_share",
                "M1": "small-focus sensitivity on test at the validation threshold giving the baseline's benign-epithelium FPR (the baseline at its validation Youden thresholds, seed mean)",
                "M3": "Spearman of the logit with the carcinoma share of the other nuclei within 200 um, within class; partial given log10 focus area for carcinoma nuclei",
                "M5": "benign-epithelium FPR on test at the run's validation Youden threshold",
                "intervals": "seed mean over the canonical slide resamples, ranks of the whole subset kept",
                "share_check": check,
                "runs_without_validation_predictions": per_seed.loc[
                    ~per_seed["validation_predictions"], "eval_run"
                ].tolist(),
            },
            indent=1,
        )
    )
    pd.set_option("display.width", 250)
    first = [
        "configuration",
        *(f"{c}_{k}" for c in lp.METRICS for k in ("mean", "std")),
    ]
    print(summary[[*first, "seeds_with_thresholds"]].round(3).to_string())
    print(
        summary[["configuration", *(f"{c}_mean" for c in EXTRA)]].round(3).to_string()
    )
    at = (
        tables["coupling_differences"]["radius"]
        == f"{float(config.prior.radius_um):g} um"
    )
    print(tables["coupling_differences"][at].round(3).to_string())


@with_cli_args(["+postprocessing=context_paper/coupling_table"])
@hydra.main(
    config_path="../../configs", config_name="postprocessing", version_base=None
)
@autolog
def main(config: DictConfig, logger: MLFlowLogger) -> None:
    stages = {
        "analyze": stage_analyze,
        "validation": stage_validation,
        "thresholds": stage_thresholds,
    }
    assert set(config.stages) <= set(stages), config.stages
    with results_folder(logger, config.mlflow_parent_run_id) as out:
        for stage in config.stages:
            (out / stage).mkdir()
            stages[stage](config, out / stage)
        runs = {r for c in config.coupling.configurations.values() for r in c.eval_runs}
        extra = config.coupling.get("thresholds_only") or {}
        extra = {r.partition("@")[0] for v in extra.values() for r in v}
        check_private(out, run_ids=runs | extra)


if __name__ == "__main__":
    main()
