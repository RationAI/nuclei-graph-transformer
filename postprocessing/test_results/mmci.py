# ruff: noqa: RUF001  (Greek letters / minus signs in report text are intended)
"""Nucleus-level test results on MMCI (tab:res-nucleus, MMCI row).

Same method as the Radboud row (`radboud.py`), on the stored test predictions of three
seeds, with two differences: the bootstrap resamples patients (those of the tile-level
comparison), and the predictions are checked against the pooled tile scores of that comparison.
Also reports the metrics per patient (P1-P10 as in the thesis).

The outputs are checked for slide, patient and case ids before logging; the resamples contain patient
ids and are only referenced.
"""

import json
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import hydra
import numpy as np
import pandas as pd
import shapely
import torch
from mlflow.artifacts import download_artifacts
from mlflow.tracking import MlflowClient
from numpy.typing import NDArray
from omegaconf import DictConfig
from rationai.mlkit import autolog, with_cli_args
from rationai.mlkit.lightning.loggers import MLFlowLogger
from ratiopath.openslide import OpenSlide
from ratiopath.parsers import ASAPParser
from shapely import MultiPolygon
from shapely.ops import unary_union

from nuclei_graph.data.datasets.tile.base import BaseTileDataset, get_slide_data
from postprocessing.common import results_folder
from postprocessing.predictions import (
    label_predictions,
    load_ignore,
    load_labels,
    load_patient_resamples,
    load_runs,
    model_config,
)
from postprocessing.privacy import check_private
from postprocessing.stats import METRICS, logit_grid, replicate_runs, torch_metrics
from postprocessing.test_results.common import (
    RESULT_COUNTS,
    EvaluatedRun,
    check_training_runs,
    load_evaluated_run,
    result_columns,
    run_metric_columns,
    training_columns,
)


CHECKPOINT = re.compile(r"/([0-9a-f]{32})/artifacts/checkpoints/epoch=(\d+)-step=\d+/")


# --------------------------------------------------------------------------
# 0. Runs
# --------------------------------------------------------------------------


def closest_epochs(
    client: MlflowClient, train_id: str, eval_metrics: dict, keys: list[str]
) -> list:
    """Training epochs ordered by max |training validation metric - evaluation re-validation|."""
    hist = {
        k: {m.step: m.value for m in client.get_metric_history(train_id, k)}
        for k in keys
    }
    epoch = {m.step: int(m.value) for m in client.get_metric_history(train_id, "epoch")}
    steps = sorted(set.intersection(*(set(h) for h in hist.values())))
    dist = [
        (max(abs(hist[k][s] - eval_metrics[k]) for k in keys), epoch.get(s, -1))
        for s in steps
    ]
    return sorted(dist)[:3]


def checkpoint_columns(
    client: MlflowClient, run: EvaluatedRun, keys: list[str]
) -> dict:
    """The evaluated checkpoint, and the training epochs closest to the re-validation.

    Where the saved evaluation config lost the checkpoint, it is the training run's only one, if
    that epoch is also the closest.
    """
    train_id = run.training.info.run_id
    closest = closest_epochs(client, train_id, run.evaluation.data.metrics, keys)
    match = CHECKPOINT.search(str(run.eval_config.get("checkpoint")))
    if match:
        checkpoint_run, epoch = match[1], int(match[2])
        source = "saved evaluation config"
    else:
        checkpoint_run = train_id
        epoch = int(re.search(r"epoch=(\d+)", run.checkpoints[0])[1])
        source = "inferred: single checkpoint; re-validation closest to its epoch"
        assert len(run.checkpoints) == 1 and closest[0][1] == epoch, (
            f"{run.evaluation.info.run_id}: checkpoint not recorded and not inferable"
        )
    return {
        "checkpoint_run": checkpoint_run,
        "checkpoint_epoch": epoch,
        "checkpoint_source": source,
        "revalidation_closest_epoch": closest[0][1],
        "revalidation_max_abs_diff": closest[0][0],
        "revalidation_runner_up": f"epoch {closest[1][1]} ({closest[1][0]:.4f})",
    }


def check_runs(config: DictConfig, client: MlflowClient, tmp: Path) -> pd.DataFrame:
    """The settings and checkpoint of every evaluation run, as expected by the config."""
    rows = []
    for seed, eval_id in enumerate(config.eval_runs, start=1):
        run = load_evaluated_run(client, eval_id, tmp)
        params = run.evaluation.data.params
        if "model" in run.eval_config:
            settings, source = model_config(run.eval_config), "saved config"
        else:
            settings = {
                k: params.get(k) for k in ("embedding_mode", "attention_variant")
            }
            source = "MLflow params (config overwritten)"
        supervision = run.train_config["data"]["supervision"]
        rows.append(
            {
                "seed": seed,
                **training_columns(client, run, config),
                **{f"eval_{k}": v for k, v in settings.items()},
                "eval_config_source": source,
                "train_supervision": supervision["train_strategy"]["mode"],
                "validation_supervision": supervision["eval_strategy"]["mode"],
                "test_label_source": params.get("prediction_supervision_mode"),
                **checkpoint_columns(client, run, list(config.revalidation_metrics)),
            }
        )
    runs = pd.DataFrame(rows)
    check_training_runs(runs, config)
    assert list(runs["training_run"]) == list(config.expected_training_runs)
    assert (runs["train_supervision"] == config.expected_supervision).all()
    assert (runs["validation_supervision"] == config.expected_supervision).all()
    assert (runs["revalidation_closest_epoch"] == runs["checkpoint_epoch"]).all()
    return runs


def _pool_slide(args: tuple) -> tuple[str, NDArray, int]:
    stem, xy, slide_path, nuclei_path, pred_paths, ks, tile_size, margin = args
    with OpenSlide(slide_path) as s:
        base, level = s.level_dimensions[0], s.level_dimensions[1]
    sx, sy = level[0] / base[0], level[1] / base[1]
    props = {
        "scale_x": sx,
        "scale_y": sy,
        "scaled_extent_x": tile_size / sx,
        "scaled_extent_y": tile_size / sy,
    }
    ns = SimpleNamespace(slide_props={stem: props}, tile_size=tile_size, margin=margin)
    _, cent, tree, ids = get_slide_data(nuclei_path)
    preds = [
        pd.read_parquet(p).set_index("id")["nuclei_prediction"].reindex(ids).to_numpy()
        for p in pred_paths
    ]
    missing = int(sum(np.isnan(p).sum() for p in preds))
    out = np.zeros((len(xy), len(ks)))
    for i, (x, y) in enumerate(xy):
        sp = BaseTileDataset.get_scaled_props(ns, {"stem": stem, "x": x, "y": y})
        idx = BaseTileDataset.get_tile_indices(ns, sp, cent, tree)
        if len(idx) == 0:
            continue
        roi = idx[BaseTileDataset.get_roi_mask(ns, sp, cent[idx])]
        for s, k in enumerate(
            ks
        ):  # top_k mean as pooling_utils.pool_predictions (float32)
            if len(roi):
                top = torch.topk(
                    torch.as_tensor(preds[s][roi], dtype=torch.float32),
                    min(k, len(roi)),
                )[0]
                out[i, s] = top.mean().item()
    return stem, out, missing


def tile_check(
    config: DictConfig, client: MlflowClient, meta: pd.DataFrame, pred_dirs: list[Path]
) -> dict:
    """NB-A-64 tile scores vs the NB-A-65 predictions pooled with each NB-A-64 seed's pooling."""
    tc = config.tile_check
    ks, modes = [], []
    for run in tc.eval_runs:
        p = client.get_run(run).data.params
        assert (
            client.get_run(run).data.tags["mlflow.parentRunId"]
            in config.expected_training_runs
        )
        modes.append(p["pooling_mode"])
        ks.append(int(p["pooling_k"]))
    assert set(modes) == {"top_k"}, "tile check implemented for top_k pooling"
    tiles = pd.read_parquet(
        download_artifacts(
            run_id=tc.aligned_tiles_run, artifact_path="aligned_tiles.parquet"
        )
    )
    m = meta.set_index("slide_id")
    jobs = [
        (
            stem,
            g[["x", "y"]].to_numpy(),
            m.loc[stem, "slide_path"],
            m.loc[stem, "slide_nuclei_path"],
            [d / f"{stem}.parquet" for d in pred_dirs],
            ks,
            tc.tile_size,
            tc.margin,
        )
        for stem, g in tiles.groupby("slide_id", sort=False)
    ]
    pooled, missing = np.zeros((len(tiles), len(ks))), 0
    with ProcessPoolExecutor(tc.workers) as ex:
        for stem, out, miss in ex.map(_pool_slide, jobs):
            pooled[(tiles["slide_id"] == stem).to_numpy()] = out
            missing += miss
    res = {"nuclei_without_prediction": missing, "n_tiles": len(tiles), "seeds": []}
    for s, (run, k) in enumerate(zip(tc.eval_runs, ks, strict=True)):
        d = np.abs(pooled[:, s] - tiles[f"shape_seed{s + 1}"].to_numpy())
        res["seeds"].append(
            {
                "nb_a_64_run": run,
                "pooling": f"top_k, k={k}",
                "max_abs_diff": float(d.max()),
                "tiles_above_tolerance": int((d > tc.tolerance).sum()),
                "mean_abs_diff": float(d.mean()),
            }
        )
    assert missing == 0 and all(
        r["tiles_above_tolerance"] == 0 for r in res["seeds"]
    ), res
    return res


# --------------------------------------------------------------------------
# 1. Labels and region counts
# --------------------------------------------------------------------------


def tile_filter_check(config: DictConfig, client: MlflowClient) -> dict:
    """The tile-level run drops every tile touching Exclude or Another pathology.

    Its aligned tiles must equal the filtered tile set it names (`tiles_uri`), which holds no
    tile with any Exclude / Another pathology overlap, and no tile of the unfiltered set that
    touches either may be among them.
    """
    run = config.tile_check.aligned_tiles_run
    filtered_uri = client.get_run(run).data.params["tiles_uri"]
    unfiltered_uri = config.tile_filter_check.unfiltered_tiles_uri

    def tiles(uri: str) -> pd.DataFrame:
        d = Path(download_artifacts(uri))
        t = pd.read_parquet(d / "tiles.parquet")
        s = pd.read_parquet(d / "slides.parquet")
        t["slide"] = t["slide_id"].map(dict(zip(s["id"], s["stem"], strict=True)))
        assert t["slide"].notna().all()
        return t

    def keys(df: pd.DataFrame, col: str) -> set:
        return set(zip(df[col], df["x"], df["y"], strict=True))

    aligned = pd.read_parquet(
        download_artifacts(run_id=run, artifact_path="aligned_tiles.parquet"),
        columns=["slide_id", "x", "y"],
    )
    filtered, unfiltered = tiles(filtered_uri), tiles(unfiltered_uri)
    cols = ("another_pathology_percentage", "exclude_percentage")
    touching = unfiltered[(unfiltered[list(cols)] > 0).any(axis=1)]
    a = keys(aligned, "slide_id")
    out = {
        "run": run,
        "filtered_tiles_uri": filtered_uri.split("/artifacts/")[-1],
        "unfiltered_tiles_uri": unfiltered_uri.split("/artifacts/")[-1],
        "aligned_tiles": len(a),
        "aligned_equals_filtered": a == keys(filtered, "slide"),
        "filtered_max_overlap": {c: float(filtered[c].max()) for c in cols},
        "unfiltered_tiles": len(unfiltered),
        "unfiltered_touching": {c: int((unfiltered[c] > 0).sum()) for c in cols},
        "unfiltered_touching_either": len(touching),
        "touching_tiles_in_run": len(keys(touching, "slide") & a),
    }
    assert out["aligned_equals_filtered"], out
    assert all(v == 0 for v in out["filtered_max_overlap"].values()), out
    assert out["touching_tiles_in_run"] == 0, out
    return out


def region_counts(config: DictConfig, meta: pd.DataFrame) -> dict:
    """Test nuclei in Exclude / Another pathology regions and their labels.

    Membership: centroid inside the annotation polygons; Another pathology also from the
    pipeline's ignore files.
    """
    rows = []
    for r in meta.itertuples():
        xml = Path(r.slide_path).with_suffix(config.annotation_suffix)
        if not xml.exists():
            continue
        parser = ASAPParser(xml)
        geoms = {}
        for group in ("Carcinoma", "Exclude", "Another pathology"):
            g = MultiPolygon(list(parser.get_polygons(part_of_group=group)))
            geoms[group] = unary_union(shapely.make_valid(g)) if not g.is_empty else g
        _, cent, _, ids = get_slide_data(str(r.slide_nuclei_path))
        inside = {
            k: shapely.contains_xy(g, cent[:, 0], cent[:, 1])
            if not g.is_empty
            else np.zeros(len(cent), bool)
            for k, g in geoms.items()
        }
        label = np.zeros(len(ids), np.int8)
        sup = Path(config.supervision_dir) / f"{r.slide_id}.parquet"
        if r.is_carcinoma and sup.exists():
            d = pd.read_parquet(sup, columns=["id", config.label_column]).set_index(
                "id"
            )[config.label_column]
            label = d.reindex(ids).fillna(0).to_numpy(np.int8)
        ign = Path(config.another_pathology_dir) / f"{r.slide_id}.parquet"
        ignore = (
            pd.read_parquet(ign)
            .set_index("id")["ignore_label"]
            .reindex(ids)
            .fillna(0)
            .to_numpy()
            == 1
            if ign.exists()
            else np.zeros(len(ids), bool)
        )
        rows.append(
            {
                "slide": r.slide_id,
                "annotated": True,
                "exclude": int(inside["Exclude"].sum()),
                "exclude_in_carcinoma": int(
                    (inside["Exclude"] & inside["Carcinoma"]).sum()
                ),
                "exclude_labelled_1": int((inside["Exclude"] & (label == 1)).sum()),
                "another": int(inside["Another pathology"].sum()),
                "another_in_carcinoma": int(
                    (inside["Another pathology"] & inside["Carcinoma"]).sum()
                ),
                "another_labelled_1": int(
                    (inside["Another pathology"] & (label == 1)).sum()
                ),
                "another_ignore_files": int(ignore.sum()),
                "another_ignore_files_labelled_1": int((ignore & (label == 1)).sum()),
                "has_exclude": not geoms["Exclude"].is_empty,
                "has_another": not geoms["Another pathology"].is_empty,
            }
        )
    df = pd.DataFrame(rows)
    out = {
        k: int(df[k].sum())
        for k in df.columns
        if k not in ("slide", "annotated", "has_exclude", "has_another")
    }
    out |= {
        "annotated_slides": len(df),
        "slides_with_exclude": int(df["has_exclude"].sum()),
        "slides_with_another_pathology": int(df["has_another"].sum()),
        "ignore_files_for_test_slides": int(
            sum(
                (Path(config.another_pathology_dir) / f"{s}.parquet").exists()
                for s in meta["slide_id"]
            )
        ),
    }
    return out


# --------------------------------------------------------------------------
# 2-4. Metrics, bootstrap, per patient
# --------------------------------------------------------------------------


IGNORE_RULES = {
    (
        True,
        True,
    ): "Another pathology and Exclude nuclei ignored (removed from the test labels; "
    "ignore files of preprocessing/labels/ignore_mmci.py: the pipeline's Another pathology ignore "
    "files and centroids in the Exclude "
    "polygons), matching the tile level, which drops every tile touching either (final rule)",
    (
        True,
        False,
    ): "Another pathology nuclei (ignore_label = 1 in the pipeline's ignore files) "
    "removed from the test labels; Exclude nuclei stay labelled 0",
    (False, False): "none: Another pathology and Exclude nuclei labelled 0",
}


def ignore_rule(config: DictConfig) -> tuple[bool, bool]:
    rule = (bool(config.ignore_another_pathology), bool(config.ignore_exclude))
    assert rule in IGNORE_RULES, (
        f"unsupported rule {rule} (Exclude ignored, Another pathology not)"
    )
    return rule


def ignore_directory(config: DictConfig) -> Path | None:
    """The ignore files of the rule: test_ignore (both), another_pathology (AP only) or none."""
    return {
        (True, True): Path(config.test_ignore_dir),
        (True, False): Path(config.another_pathology_dir),
        (False, False): None,
    }[ignore_rule(config)]


def ignored_nuclei(
    config: DictConfig,
    slides: pd.DataFrame,
    nuclei: pd.DataFrame,
    y: NDArray,
    regions: dict,
) -> tuple[NDArray[np.bool_], dict]:
    """Mask of the nuclei the rule ignores, all labelled 0, and their counts."""
    info = {"rule": IGNORE_RULES[ignore_rule(config)]}
    ignore_dir = ignore_directory(config)
    if ignore_dir is None:
        return np.zeros(len(y), bool), info
    files = load_ignore(slides, ignore_dir)
    merged = nuclei.merge(files, on=["slide", "key"], how="left", validate="1:1")
    ignore = merged["ignore"].eq(True).to_numpy()
    slide = nuclei["slide"].to_numpy()
    assert int(ignore.sum()) == len(files), "ignored nuclei without a prediction"
    assert not (y[ignore] == 1).any(), "an ignored nucleus is labelled 1"
    info |= {
        "ignore_files": int(files["slide"].nunique()),
        "ignored": int(ignore.sum()),
        "ignored_labelled_1_before": 0,
        "ignored_per_slide_max": int(np.bincount(slide[ignore]).max()),
    }
    for part in ("another_pathology", "exclude"):
        if part in files:
            mask = merged[part].eq(1).to_numpy()
            info[f"ignored_{part}"] = int(mask.sum())
            info[f"ignored_{part}_slides"] = int(np.unique(slide[mask]).size)
            info[f"ignored_{part}_labelled_1"] = int((y[mask] == 1).sum())
    if config.ignore_exclude:
        assert info["ignored_exclude"] == regions["exclude"], (
            "Exclude nuclei in the ignore files != centroids in the Exclude polygons"
        )
        assert info["ignored_another_pathology"] == regions["another_ignore_files"], (
            "Another pathology nuclei in the ignore files != the pipeline's ignore files"
        )
    return ignore, info


def patient_table(
    y: NDArray, probs: NDArray, patient: NDArray, labels: list[str]
) -> pd.DataFrame:
    """Metrics per patient; `patient` holds each nucleus' row in `labels` (P1, P2, ...)."""
    rows = []
    for label in sorted(labels, key=lambda label: int(label[1:])):
        sel = patient == labels.index(label)
        seeds = [torch_metrics(y[sel], p[sel]) for p in probs]
        rows.append(
            {
                "patient": label,
                "labeled_nuclei": int(sel.sum()),
                "positive_nuclei": int((y[sel] == 1).sum()),
                "prevalence": float(y[sel].mean()),
                **{m: float(np.mean([s[m] for s in seeds])) for m in METRICS},
                **{
                    f"{m}_seed_{k}": s[m]
                    for m in METRICS
                    for k, s in enumerate(seeds, start=1)
                },
            }
        )
    return pd.DataFrame(rows)


def compute(
    config: DictConfig, client: MlflowClient, out: Path, tmp: Path
) -> tuple[dict, list[str]]:
    runs = check_runs(config, client, tmp)
    meta = pd.read_parquet(download_artifacts(config.metadata_uri)).sort_values(
        "slide_id", ignore_index=True
    )
    meta["patient_id"] = meta["patient_id"].astype(str)
    assert meta["slide_id"].is_unique
    slide_ids = meta["slide_id"].tolist()
    carcinoma = meta["is_carcinoma"].to_numpy(bool)

    nuclei, probs, infos = load_runs(
        config.eval_runs, slide_ids, Path(config.cache_dir), config.predictions_artifact
    )
    for info in infos:
        assert info["test_slides_without_predictions"] == 0
        assert info["files_outside_test_metadata"] == 0
    labels = load_labels(meta, Path(config.supervision_dir), config.label_column)
    y, unmatched = label_predictions(nuclei, labels, carcinoma)

    pred_dirs = [
        Path(download_artifacts(run_id=r, artifact_path=config.predictions_artifact))
        for r in config.eval_runs
    ]
    tiles = tile_check(config, client, meta, pred_dirs)
    tile_filter = tile_filter_check(config, client)
    regions = region_counts(config, meta)
    ignore, ignore_info = ignored_nuclei(config, meta, nuclei, y, regions)
    y, probs = y[~ignore], probs[:, ~ignore]
    slide = nuclei["slide"].to_numpy()[~ignore]

    assert np.bincount(slide, minlength=len(meta)).min() > 0, "a slide has no nuclei"
    positive = np.bincount(slide, weights=(y == 1), minlength=len(meta)) > 0
    counts = {
        "test_slides": len(meta),
        "carcinoma_slides": int(carcinoma.sum()),
        "positive_slides": int(positive.sum()),
        "negative_slides": int((~positive).sum()),
        "patients": int(meta["patient_id"].nunique()),
        "labeled_nuclei": len(y),
        "positive_nuclei": int((y == 1).sum()),
        "negative_nuclei": int((y == 0).sum()),
        "ignored_nuclei": int(ignore.sum()),
        "prevalence": float(np.mean(y == 1)),
        "carcinoma_slide_nuclei_without_supervision_row": unmatched,
    }

    # metrics, with the patient resamples of the tile-level bootstrap
    exact = [torch_metrics(y, p) for p in probs]
    grid = logit_grid(probs, y, exact, **config.histogram)
    resamples = load_patient_resamples(
        config.resamples_run, config.resamples_artifact, meta["patient_id"]
    )
    assert resamples.seed == int(config.resamples_seed)
    replicates = replicate_runs(probs, y, slide, resamples.weights, grid)
    np.savez_compressed(
        out / "replicates.npz", eval_runs=np.array(list(config.eval_runs)), **replicates
    )
    row = {
        "dataset": config.dataset_label,
        **{k: counts[k] for k in RESULT_COUNTS},
        **result_columns(exact, replicates, config.ci_level),
    }
    pd.DataFrame([row]).to_csv(out / "nucleus_results_mmci.csv", index=False)
    runs = runs.assign(**run_metric_columns(exact, grid))
    logged = [client.get_run(run).data.metrics for run in config.eval_runs]
    for m in METRICS:  # the existing evaluation's values, where any
        runs[f"{m}_logged_by_evaluation"] = [
            metrics.get(f"test_thresholded/nuclei_{m}") for metrics in logged
        ]
    runs.to_csv(out / "runs.csv", index=False)

    # per patient (thesis labels, no ids)
    mapping = pd.read_csv(config.patient_label_mapping, dtype=str)
    label_of = dict(zip(mapping["patient_id"], mapping["thesis_label"], strict=True))
    assert set(label_of) == set(resamples.patients)
    ids = sorted(label_of)
    patient = meta["patient_id"].map(ids.index).to_numpy()[slide]
    table = patient_table(y, probs, patient, [label_of[i] for i in ids])
    table.to_csv(out / "nucleus_per_patient_mmci.csv", index=False)

    checks = {
        "counts": counts,
        "patient_labels": "thesis",  # runs without this entry have the older labels
        "labels": "annot_label left-joined on (slide_id, id), missing -> 0, is_carcinoma = False -> 0 "
        "(postprocessing/crop/metrics); carcinoma annotation = Carcinoma minus (Exclude ∪ Another "
        "pathology), so their nuclei are 0",
        "ignore": ignore_info,
        "regions": regions,
        "metrics": "torchmetrics binary_average_precision / binary_auroc (thresholds=None), exact, "
        "per seed over all labelled test nuclei pooled; seed mean and SD (ddof=1)",
        "resamples": {
            "run": config.resamples_run,
            "artifact": config.resamples_artifact,
            "sha256": resamples.sha256,
            "seed": resamples.seed,
            "n_resamples": len(resamples.weights),
            "unit": "patient (all slides and nuclei of a drawn patient, with multiplicity)",
            "patients_match_test_patients": True,
            "relogged": False,
        },
        "histogram": {
            **grid.summary(),
            "tolerance": float(config.histogram.tolerance),
            "errors": dict(zip(config.eval_runs, grid.errors, strict=True)),
        },
        "tile_check": tiles,
        "tile_filter_check": tile_filter,
    }
    (out / "checks.json").write_text(json.dumps(checks, indent=1, default=str))
    return checks, [*mapping["patient_id"], *mapping["case_id"], *slide_ids]


@with_cli_args(["+postprocessing=test_results/mmci"])
@hydra.main(
    config_path="../../configs", config_name="postprocessing", version_base=None
)
@autolog
def main(config: DictConfig, logger: MLFlowLogger) -> None:
    with results_folder(logger) as out, TemporaryDirectory() as downloads:
        checks, private_ids = compute(config, logger.experiment, out, Path(downloads))
        check_private(out, private_ids)
        runs = pd.read_csv(out / "runs.csv")
        res = pd.read_csv(out / "nucleus_results_mmci.csv").iloc[0]
    # read by the per-patient analyses of this run
    logger.log_hyperparams(
        {
            "ignore_another_pathology": bool(config.ignore_another_pathology),
            "ignore_exclude": bool(config.ignore_exclude),
            **{f"eval_run_{r.seed}": r.eval_run for r in runs.itertuples()},
            **{f"training_run_{r.seed}": r.training_run for r in runs.itertuples()},
        }
    )
    logger.log_metrics(
        {
            f"test/{k}": float(v)
            for k, v in res.items()
            if k != "dataset" and pd.notna(v)
        }
        | {"histogram/max_abs_error": checks["histogram"]["max_abs_error"]}
    )


if __name__ == "__main__":
    main()
