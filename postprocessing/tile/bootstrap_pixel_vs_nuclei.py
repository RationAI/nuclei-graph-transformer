"""Pixel-based against nuclei-based tile classification on MMCI: paired patient-level bootstrap.

Aligns the stored test predictions of the pixel models with the pooled tile predictions of the
nucleus models (`nuclei_to_tile_pooling.py`), checks the tiles, labels, quality-control exclusions
and empty tiles of every source, and compares AUPRC and AUROC over resampled patients. Nucleus
models are averaged over the metrics of three seeds, never over their scores.
"""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import hydra
import numpy as np
import pandas as pd
import torch
from mlflow.artifacts import download_artifacts
from mlflow.tracking import MlflowClient
from numpy.typing import NDArray
from omegaconf import DictConfig
from rationai.mlkit import autolog, with_cli_args
from rationai.mlkit.lightning.loggers import MLFlowLogger
from ratiopath.openslide import OpenSlide
from torchmetrics.classification import BinaryAUROC, BinaryAveragePrecision
from tqdm import tqdm

from nuclei_graph.data.datasets.tile.base import (
    CARCINOMA_P,
    PERCENTAGES,
    BaseTileDataset,
    get_slide_data,
)
from postprocessing.common import results_folder
from postprocessing.stats import bootstrap_p, holm, percentile_interval


METRICS = ("AUPRC", "AUROC")
KEYS = ["slide_id", "x", "y"]
TILING = {
    "tile_extent_x": 224,
    "tile_extent_y": 224,
    "stride_x": 112,
    "stride_y": 112,
    "level": 1,
}


# ----------------------------------------------------------------------------- metrics
def tm_metrics(y: NDArray, s: NDArray) -> dict[str, float]:
    """AUPRC/AUROC exactly as postprocessing/tile/metrics.py (torchmetrics, float64 scores)."""
    preds = torch.as_tensor(np.asarray(s, dtype=np.float64))
    target = torch.as_tensor(np.asarray(y)).long()
    return {
        "AUPRC": float(BinaryAveragePrecision()(preds, target)),
        "AUROC": float(BinaryAUROC()(preds, target)),
    }


class WeightedRanking:
    """Exact AUPRC/AUROC of one score column under integer per-patient tile weights.

    Tiles are grouped by distinct score (ties form one threshold, as in torchmetrics'
    `_binary_clf_curve`); per group the positive and negative tiles are counted per patient,
    so a resample's weighted counts are a matrix-vector product with the patient multiplicities.
    """

    def __init__(self, score: NDArray, y: NDArray, patient: NDArray, n_patients: int):
        order = np.argsort(-score, kind="stable")
        s = score[order]
        starts = np.flatnonzero(np.r_[True, s[1:] != s[:-1]])
        group = np.repeat(np.arange(len(starts)), np.diff(np.r_[starts, len(s)]))
        yo, po = y[order].astype(bool), patient[order]
        self.pos = np.zeros((len(starts), n_patients))
        self.neg = np.zeros((len(starts), n_patients))
        np.add.at(self.pos, (group[yo], po[yo]), 1.0)
        np.add.at(self.neg, (group[~yo], po[~yo]), 1.0)

    def metrics(self, mult: NDArray) -> dict[str, float]:
        tp, fp = self.pos @ mult, self.neg @ mult
        keep = (tp + fp) > 0
        tps, fps = np.cumsum(tp[keep]), np.cumsum(fp[keep])
        n_pos, n_neg = tps[-1], fps[-1]
        tpr, fpr = np.r_[0.0, tps / n_pos], np.r_[0.0, fps / n_neg]
        recall = tps / n_pos
        precision = tps / (tps + fps)
        return {
            "AUPRC": float(np.sum(np.diff(np.r_[0.0, recall]) * precision)),
            "AUROC": float(np.trapezoid(tpr, fpr)),
        }


# ----------------------------------------------------------------------------- loading
def load_tiling(uri: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    path = Path(download_artifacts(artifact_uri=uri))
    tiles = pd.read_parquet(path / "tiles.parquet")
    slides = pd.read_parquet(path / "slides.parquet")
    tiles["slide_id"] = tiles["slide_id"].map(
        dict(zip(slides["id"], slides["stem"], strict=True))
    )
    assert tiles["slide_id"].notna().all()
    return tiles, slides


def qc_mask(tiles: pd.DataFrame, thresholds: DictConfig) -> dict[str, pd.Series]:
    """Per-criterion keep masks of BaseTileDataset.filter_tiles_by_thresholds (same order)."""
    masks = {}
    for percentage in PERCENTAGES:
        key = percentage.replace("percentage", "t")
        masks[key.removesuffix("_t")] = (
            tiles[percentage] > thresholds[key]
            if "tissue" in percentage
            else tiles[percentage] <= thresholds[key]
        )
    return masks


def exclusion_table(
    raw: pd.DataFrame, masks: dict[str, pd.Series], kept_by_join: pd.Series
) -> pd.DataFrame:
    """Tiles removed by each sequential exclusion and by the join, per patient and class."""
    df = raw[["patient_id", "label"]].copy()
    alive = pd.Series(True, index=raw.index)
    cols = []
    for name, keep in masks.items():
        df[f"fails_{name}"] = ~keep
        df[f"removed_{name}"] = alive & ~keep
        cols += [f"fails_{name}", f"removed_{name}"]
        alive &= keep
    df["removed_join"] = alive & ~kept_by_join
    df["n_final"] = alive & kept_by_join
    df["n_unfiltered"] = True
    cols = ["n_unfiltered", *cols, "removed_join", "n_final"]
    out = df.groupby(["patient_id", "label"])[cols].sum().reset_index()
    total = out[cols].sum().to_frame().T
    total["patient_id"], total["label"] = "all", "all"
    by_class = out.groupby("label")[cols].sum().reset_index()
    by_class["patient_id"] = "all"
    return pd.concat([out, by_class, total], ignore_index=True)[
        ["patient_id", "label", *cols]
    ]


def load_pixel(run: str, artifact: str) -> pd.DataFrame:
    table = json.loads(
        Path(download_artifacts(run_id=run, artifact_path=artifact)).read_text()
    )
    df = pd.DataFrame(table["data"], columns=table["columns"])
    return df.rename(columns={"slide": "slide_id"})


def load_nucleus(run: str, artifact: str) -> pd.DataFrame:
    path = Path(download_artifacts(run_id=run, artifact_path=artifact))
    parts = [
        pd.read_parquet(p).assign(slide_id=p.stem)
        for p in sorted(path.glob("*.parquet"))
    ]
    return pd.concat(parts, ignore_index=True)


def pooling_selection(client: MlflowClient, run: str, artifact: str) -> dict:
    stats = pd.read_csv(download_artifacts(run_id=run, artifact_path=artifact))
    ranked = stats.sort_values("roc_auc", ascending=False).reset_index(drop=True)
    best = stats.loc[stats["roc_auc"].idxmax()]
    k = None if pd.isna(best["k"]) else int(best["k"])
    params = client.get_run(run).data.params
    logged_k = params.get("pooling_k")
    logged_k = None if logged_k in (None, "None", "null") else int(logged_k)
    if params.get("pooling_mode") != best["pooling_mode"] or logged_k != k:
        raise ValueError(
            f"{run}: logged pooling {params.get('pooling_mode')}/{logged_k} is not the "
            f"validation argmax {best['pooling_mode']}/{k}"
        )
    return {
        "pooling_mode": best["pooling_mode"],
        "k": k,
        "val_roc_auc": float(best["roc_auc"]),
        "runner_up": f"{ranked.loc[1, 'pooling_mode']}"
        + ("" if pd.isna(ranked.loc[1, "k"]) else f"/k={int(ranked.loc[1, 'k'])}"),
        "margin_to_runner_up": float(
            ranked.loc[0, "roc_auc"] - ranked.loc[1, "roc_auc"]
        ),
        "n_configurations": len(stats),
    }


# ----------------------------------------------------------------------------- empty ROIs
def _slide_roi_counts(args: tuple) -> tuple[str, NDArray]:
    stem, xy, props, tile_size, margin = args
    ns = SimpleNamespace(slide_props={stem: props}, tile_size=tile_size, margin=margin)
    _, centroids, tree, _ = get_slide_data(props["slide_nuclei_path"])
    counts = np.zeros(len(xy), dtype=np.int64)
    for i, (x, y) in enumerate(xy):
        sp = BaseTileDataset.get_scaled_props(ns, {"stem": stem, "x": x, "y": y})
        idx = BaseTileDataset.get_tile_indices(ns, sp, centroids, tree)
        if len(idx):
            counts[i] = int(BaseTileDataset.get_roi_mask(ns, sp, centroids[idx]).sum())
    return stem, counts


def roi_nuclei_counts(
    tiles: pd.DataFrame, slides: pd.DataFrame, meta: pd.DataFrame, config: DictConfig
) -> NDArray:
    """Number of nucleus centroids in each tile's ROI (BaseTileDataset geometry)."""
    meta = meta.set_index("slide_id")
    jobs = []
    for stem, group in tiles.groupby("slide_id", sort=False):
        srow = slides[slides["stem"] == stem].iloc[0]
        with OpenSlide(meta.loc[stem, "slide_path"]) as slide:
            base = slide.level_dimensions[0]
            level = slide.level_dimensions[int(srow["level"])]
        sx, sy = level[0] / base[0], level[1] / base[1]
        props = {
            "scale_x": sx,
            "scale_y": sy,
            "scaled_extent_x": srow["tile_extent_x"] / sx,
            "scaled_extent_y": srow["tile_extent_y"] / sy,
            "slide_nuclei_path": str(meta.loc[stem, "slide_nuclei_path"]),
        }
        jobs.append(
            (stem, group[["x", "y"]].to_numpy(), props, config.tile_size, config.margin)
        )
    counts = pd.Series(0, index=tiles.index, dtype=np.int64)
    with ProcessPoolExecutor(config.empty_roi_workers) as pool:
        for stem, c in tqdm(
            pool.map(_slide_roi_counts, jobs), total=len(jobs), desc="ROI nuclei"
        ):
            counts[tiles.index[tiles["slide_id"] == stem]] = c
    return counts.to_numpy()


# ----------------------------------------------------------------------------- inputs
def load_tiles(
    config: DictConfig,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """The filtered and unfiltered tiles with patient and label, the slides and their metadata.

    The quality-control filter of the unfiltered tiling must give the filtered tiling.
    """
    tiles, slides = load_tiling(config.tiles_uri)
    raw, _ = load_tiling(config.unfiltered_tiles_uri)
    meta = pd.read_parquet(download_artifacts(artifact_uri=config.metadata_uri))
    meta["patient_id"] = meta["patient_id"].astype(str)
    from_stem = meta["slide_id"].str.extract(r"TP-\d{4}_(\d+)-")[0]
    assert (from_stem == meta["patient_id"]).all(), "patient_id != the slide stem's"
    assert slides[list(TILING)].drop_duplicates().to_dict("records") == [TILING]

    patient_of = dict(zip(meta["slide_id"], meta["patient_id"], strict=True))
    threshold = config.thresholds.carcinoma_roi_t
    for df in (tiles, raw):
        assert not df.duplicated(KEYS).any()
        df["patient_id"] = df["slide_id"].map(patient_of)
        assert df["patient_id"].notna().all()
        df["label"] = (df[CARCINOMA_P] > threshold).astype(int)

    keep = np.logical_and.reduce(list(qc_mask(raw, config.thresholds).values()))
    kept = raw.loc[keep, KEYS].sort_values(KEYS).reset_index(drop=True)
    assert kept.equals(tiles[KEYS].sort_values(KEYS).reset_index(drop=True)), (
        "QC filter of the unfiltered tiling does not reproduce the filtered tiling"
    )
    checks = {
        "tiling": {
            "tile_extent": TILING["tile_extent_x"],
            "stride": TILING["stride_x"],
            "level": TILING["level"],
            "mpp_level": sorted({round(float(v), 4) for v in slides["mpp_x"]}),
            "roi": f"central {config.tile_size - 2 * config.margin} px (margin {config.margin})",
            "coordinates": "level-1 pixels, top-left tile corner",
        },
        "qc_filter_reproduced": True,
    }
    return tiles, raw, slides, meta, checks


def pixel_scores(
    config: DictConfig, client: MlflowClient
) -> tuple[dict[str, pd.DataFrame], dict]:
    """The stored tile predictions of the pixel models, in a column named as the model."""
    sources, schema = {}, {}
    for name, m in config.pixel_models.items():
        run = client.get_run(m.run)
        run_name = run.info.run_name.strip()
        assert run_name == m.expected_run_name, (name, run_name)
        df = load_pixel(m.run, config.pixel_predictions_artifact)
        assert not df.duplicated(KEYS).any()
        score = df["prediction"]
        schema[name] = {
            "run": m.run,
            "run_name": run_name,
            "columns": {c: str(t) for c, t in df.dtypes.items()},
            "n_rows": len(df),
            "score_column": "prediction",
            "score_range": [float(score.min()), float(score.max())],
            "score_type": "probability (sigmoid output in [0, 1])"
            if score.between(0, 1).all()
            else "logit / unbounded",
            "label_column": "target (bool)",
            "label_threshold": run.data.params.get(
                "carcinoma_roi_t", "carcinoma_roi_t = 0.5 (config)"
            ),
            "keys": "slide (stem), x, y: level-1 top-left, 224 px tiles, stride 112",
        }
        sources[name] = df.rename(columns={"prediction": name})
    return sources, schema


def nucleus_scores(
    config: DictConfig, client: MlflowClient
) -> tuple[dict[str, pd.DataFrame], dict, pd.DataFrame]:
    """The pooled tile predictions of the nucleus models' seeds, and each seed's pooling."""
    sources, schema, pooling = {}, {}, []
    for name, m in config.nucleus_models.items():
        for i, run in enumerate(m.eval_runs, start=1):
            selected = pooling_selection(
                client, run, config.pooling_statistics_artifact
            )
            pooling.append({"model": name, "seed": i, "run": run, **selected})
            df = load_nucleus(run, config.tile_predictions_artifact)
            assert not df.duplicated(KEYS).any()
            column = f"{name}_seed{i}"
            schema[column] = {
                "run": run,
                "n_rows": len(df),
                "n_slides": df["slide_id"].nunique(),
            }
            sources[column] = df.rename(columns={"tile_prediction": column})
    return sources, schema, pd.DataFrame(pooling)


def score_columns(config: DictConfig) -> dict[str, list[str]]:
    """The score columns of each model: one for a pixel model, its seeds for a nucleus model."""
    return {name: [name] for name in config.pixel_models} | {
        name: [f"{name}_seed{i}" for i in range(1, len(m.eval_runs) + 1)]
        for name, m in config.nucleus_models.items()
    }


def align(
    tiles: pd.DataFrame, sources: dict[str, pd.DataFrame]
) -> tuple[pd.DataFrame, dict]:
    """The tiles that every source predicts, with all scores; the labels must agree."""
    base = tiles[[*KEYS, "patient_id", "label", CARCINOMA_P]]
    aligned = base
    joins = {"filtered_tiling": {"n": len(base), "pos": int(base["label"].sum())}}
    labels = {}
    for name, df in sources.items():
        sides = base[KEYS].merge(df[KEYS], on=KEYS, how="outer", indicator=True)
        ours = df.merge(base[[*KEYS, "label"]], on=KEYS, how="left")
        target = ours["target"] if "target" in df else ours["label"]
        joins[name] = {
            "n": len(df),
            "pos": int(target.sum()),
            "neg": len(df) - int(target.sum()),
            "only_in_source": int((sides["_merge"] == "right_only").sum()),
            "only_in_tiling": int((sides["_merge"] == "left_only").sum()),
        }
        if "target" in df:
            both = ours.dropna(subset=["label"])
            disagree = int((both["target"].astype(int) != both["label"]).sum())
            labels[name] = {"joined": len(both), "disagree": disagree}
            assert not disagree, f"{name}: {disagree} tiles where target != our label"
        aligned = aligned.merge(df[[*KEYS, name]], on=KEYS, how="inner")
    aligned = aligned.sort_values(KEYS).reset_index(drop=True)
    return aligned, {"label_agreement": labels, "join": joins}


def empty_roi_check(aligned: pd.DataFrame, seeds: list[str]) -> dict:
    """Tiles without a nucleus in the ROI: every seed of the nucleus models scores them 0."""
    empty, positive = aligned["empty_roi"], aligned["label"] == 1
    zero = aligned[seeds] == 0.0
    check = {
        "n": int(empty.sum()),
        "pos": int((empty & positive).sum()),
        "neg": int((empty & ~positive).sum()),
        "matches_all_seeds_zero": bool((zero.all(axis=1) == empty).all()),
        "zero_score_but_nonempty": int((zero.any(axis=1) & ~empty).sum()),
    }
    assert check["matches_all_seeds_zero"], f"empty ROIs != the 0.0 scores: {check}"
    return check


def patient_counts(aligned: pd.DataFrame, patients: list[str]) -> pd.DataFrame:
    counts = aligned.groupby("patient_id").agg(
        n_slides=("slide_id", "nunique"),
        n_tiles=("label", "size"),
        n_pos=("label", "sum"),
        n_empty_roi=("empty_roi", "sum"),
    )
    counts["n_neg"] = counts["n_tiles"] - counts["n_pos"]
    return counts.reindex(patients).reset_index()


def reproduction(
    config: DictConfig,
    client: MlflowClient,
    sources: dict[str, pd.DataFrame],
    point: dict[str, dict[str, float]],
) -> dict:
    """Recomputed against logged metrics; the pixel models' must be those of NB-A-64."""
    checks = {}
    for name, m in config.pixel_models.items():
        logged = client.get_run(m.run).data.metrics
        own = sources[name]  # the model's own tile set
        full = tm_metrics(own["target"].astype(int).to_numpy(), own[name].to_numpy())
        checks[name] = {
            "own_tile_set_n": len(own),
            "recomputed": full,
            "logged": {
                "AUPRC": logged.get("test/AUPRC"),
                "AUROC": logged.get("test/AUC"),
            },
            "nb_a_64": dict(m.nb_a_64),
            "on_intersection": point[name],
        }
        rounded = {metric: round(value, 3) for metric, value in full.items()}
        assert rounded == dict(m.nb_a_64), f"{name}: {full} does not reproduce NB-A-64"
    columns = score_columns(config)
    for name, m in config.nucleus_models.items():
        for column, run in zip(columns[name], m.eval_runs, strict=True):
            logged = client.get_run(run).data.metrics
            checks[column] = {
                "recomputed": point[column],
                "logged": {k: logged.get(f"test_thresholded/{k}") for k in METRICS},
            }
    return checks


# ----------------------------------------------------------------------------- bootstrap
def draw_patients(
    b: DictConfig, y: NDArray, patient: NDArray, patients: list[str], out: Path
) -> tuple[NDArray, NDArray, dict]:
    """(resamples, patients) draws and multiplicities, each with both classes; saved for reuse.

    `patient` holds the row of each tile's patient in `patients`.
    """
    n = len(patients)
    rng = np.random.default_rng(b.seed)
    positive = np.bincount(patient, weights=y, minlength=n)
    negative = np.bincount(patient, weights=1 - y, minlength=n)
    kept, redraws = [], 0
    while len(kept) < b.n_resamples:
        draw = rng.integers(0, n, size=n)
        multiplicity = np.bincount(draw, minlength=n)
        if positive @ multiplicity == 0 or negative @ multiplicity == 0:
            redraws += 1
            continue
        kept.append(draw)
    draws = np.stack(kept)
    multiplicities = np.stack([np.bincount(d, minlength=n) for d in draws])
    names = np.asarray(patients)
    np.savez_compressed(
        out / "bootstrap_resamples.npz",
        patient_ids=names[draws],  # (n_resamples, n_patients): drawn patient ids
        patients=names,
        multiplicities=multiplicities,  # (n_resamples, n_patients), columns in `patients` order
        seed=b.seed,
        redraws=redraws,
    )
    table = pd.DataFrame(names[draws], columns=[f"draw_{i + 1}" for i in range(n)])
    table.rename_axis("resample").to_csv(out / "bootstrap_resamples.csv")
    check = {
        "n_resamples": int(b.n_resamples),
        "seed": int(b.seed),
        "redraws": redraws,
        "n_patients": n,
        "patients_without_positive_tiles": names[positive == 0].tolist(),
        "patients_without_negative_tiles": names[negative == 0].tolist(),
    }
    return draws, multiplicities, check


def replicate_scores(
    b: DictConfig,
    aligned: pd.DataFrame,
    patient: NDArray,
    point: dict[str, dict[str, float]],
    draws: NDArray,
    multiplicities: NDArray,
) -> tuple[dict[str, dict[str, NDArray]], dict]:
    """Every score column's replicates; the weighted metrics must equal torchmetrics'."""
    y, n = aligned["label"].to_numpy(), multiplicities.shape[1]
    resampled = [
        np.concatenate([np.flatnonzero(patient == p) for p in draws[i]])
        for i in range(b.n_torchmetrics_checks)
    ]
    replicates, error_full, error_resampled = {}, 0.0, 0.0
    for column in tqdm(point, desc="bootstrap"):
        score = aligned[column].to_numpy()
        ranking = WeightedRanking(score, y, patient, n)
        rows = [ranking.metrics(m.astype(float)) for m in multiplicities]
        replicates[column] = {m: np.array([row[m] for row in rows]) for m in METRICS}
        full = ranking.metrics(np.ones(n))
        for m in METRICS:
            error_full = max(error_full, abs(full[m] - point[column][m]))
        for i, idx in enumerate(resampled):
            exact = tm_metrics(y[idx], score[idx])
            for m in METRICS:
                error_resampled = max(error_resampled, abs(exact[m] - rows[i][m]))
    assert error_full < 1e-6 and error_resampled < 1e-6, (error_full, error_resampled)
    return replicates, {
        "max_abs_error_full_set": error_full,
        "max_abs_error_replicated_resamples": error_resampled,
        "n_resamples_checked": int(b.n_torchmetrics_checks),
    }


# ----------------------------------------------------------------------------- tables
def model_table(
    config: DictConfig,
    point: dict[str, dict[str, float]],
    point_nonempty: dict[str, dict[str, float]],
    replicates: dict[str, dict[str, NDArray]],
) -> pd.DataFrame:
    """Metrics of every model, for nucleus models the mean over the seeds' metrics."""
    rows = []
    for name, columns in score_columns(config).items():
        nucleus = name in config.nucleus_models
        m = config.nucleus_models[name] if nucleus else config.pixel_models[name]
        row = {
            "model": name,
            "label": m.label,
            "kind": "nucleus (mean of 3 seeds)" if nucleus else "pixel",
            "runs": ",".join(m.eval_runs) if nucleus else m.run,
        }
        for metric in METRICS:
            seeds = [point[c][metric] for c in columns]
            values = np.mean([replicates[c][metric] for c in columns], axis=0)
            lo, hi = percentile_interval(values, config.bootstrap.ci_level)
            row[metric] = float(np.mean(seeds))
            row[f"{metric}_ci_lo"], row[f"{metric}_ci_hi"] = lo, hi
            row[f"{metric}_no_empty_roi"] = float(
                np.mean([point_nonempty[c][metric] for c in columns])
            )
            if nucleus:
                for i, seed in enumerate(seeds, start=1):
                    row[f"{metric}_seed{i}"] = seed
                row[f"{metric}_seed_min"] = min(seeds)
                row[f"{metric}_seed_max"] = max(seeds)
        rows.append(row)
    return pd.DataFrame(rows)


def comparison_table(
    config: DictConfig,
    models: pd.DataFrame,
    replicates: dict[str, dict[str, NDArray]],
) -> pd.DataFrame:
    """Paired differences of models; Holm over the comparisons for `holm_metric`."""
    models, columns = models.set_index("model"), score_columns(config)
    pairs = [tuple(pair) for pair in config.comparisons]
    table = pd.DataFrame(
        {
            "comparison": [f"{a} - {b}" for a, b in pairs],
            "a": [a for a, _ in pairs],
            "b": [b for _, b in pairs],
        }
    )

    def difference(column: str) -> list[float]:
        return [models.loc[a, column] - models.loc[b, column] for a, b in pairs]

    for m in METRICS:
        means = {
            name: np.mean([replicates[c][m] for c in columns[name]], axis=0)
            for pair in pairs
            for name in pair
        }
        diffs = [means[a] - means[b] for a, b in pairs]
        intervals = [percentile_interval(d, config.bootstrap.ci_level) for d in diffs]
        p_values = np.array([bootstrap_p(d) for d in diffs])
        table[f"d{m}"] = difference(m)
        table[f"d{m}_ci_lo"] = [lo for lo, _ in intervals]
        table[f"d{m}_ci_hi"] = [hi for _, hi in intervals]
        table[f"d{m}_p_raw"] = p_values
        if m == config.holm_metric:
            table[f"d{m}_p_holm"] = holm(p_values)
        table[f"d{m}_no_empty_roi"] = difference(f"{m}_no_empty_roi")
    return table


def aligned_table(config: DictConfig, aligned: pd.DataFrame) -> pd.DataFrame:
    """The aligned tiles with all scores; every metric uses the per-seed columns."""
    table = aligned[
        [
            "slide_id",
            "patient_id",
            "x",
            "y",
            "label",
            "empty_roi",
            "roi_nuclei",
            CARCINOMA_P,
        ]
    ].copy()
    for name, columns in score_columns(config).items():
        if name in config.nucleus_models:  # descriptive only
            table[f"{name}_mean_of_seeds"] = aligned[columns].mean(axis=1)
        table[columns] = aligned[columns]
    return table


# ----------------------------------------------------------------------------- main computation
def compute(config: DictConfig, client: MlflowClient, out: Path) -> dict:
    tiles, raw, slides, meta, checks = load_tiles(config)
    pixel, pixel_schema = pixel_scores(config, client)
    nucleus, nucleus_schema, pooling = nucleus_scores(config, client)
    pooling.to_csv(out / "pooling_selection.csv", index=False)
    aligned, join_checks = align(tiles, pixel | nucleus)
    threshold = config.thresholds.carcinoma_roi_t
    checks |= {
        "schema": pixel_schema | nucleus_schema,
        **join_checks,
        "label_rule": {
            "ours": f"carcinoma_roi_percentage > {threshold}",
            "pixel_target": f"identical on all joined tiles (carcinoma_roi_t = {threshold}, strict >)",
            "tiles_exactly_at_threshold": int(
                (aligned[CARCINOMA_P] == threshold).sum()
            ),
        },
    }
    joined = raw.set_index(KEYS).index.isin(aligned.set_index(KEYS).index)
    exclusions = exclusion_table(
        raw, qc_mask(raw, config.thresholds), pd.Series(joined, index=raw.index)
    )
    exclusions.to_csv(out / "exclusions.csv", index=False)

    aligned["roi_nuclei"] = roi_nuclei_counts(aligned, slides, meta, config)
    aligned["empty_roi"] = aligned["roi_nuclei"] == 0
    checks["empty_roi"] = empty_roi_check(aligned, list(nucleus))
    patients = sorted(aligned["patient_id"].unique(), key=int)
    patient_counts(aligned, patients).to_csv(out / "patients.csv", index=False)

    # exact metrics, on all tiles and without the empty ROIs
    y, nonempty = aligned["label"].to_numpy(), ~aligned["empty_roi"].to_numpy()
    scores = {c: aligned[c].to_numpy() for c in (*pixel, *nucleus)}
    point = {c: tm_metrics(y, s) for c, s in scores.items()}
    point_nonempty = {
        c: tm_metrics(y[nonempty], s[nonempty]) for c, s in scores.items()
    }
    checks["reproduction"] = reproduction(config, client, pixel, point)

    patient = aligned["patient_id"].map(patients.index).to_numpy()
    draws, multiplicities, checks["bootstrap"] = draw_patients(
        config.bootstrap, y, patient, patients, out
    )
    replicates, checks["weighted_vs_torchmetrics"] = replicate_scores(
        config.bootstrap, aligned, patient, point, draws, multiplicities
    )
    np.savez_compressed(
        out / "replicates.npz",
        **{f"{c}__{m}": values[m] for c, values in replicates.items() for m in METRICS},
    )

    models = model_table(config, point, point_nonempty, replicates)
    models["n_tiles"], models["n_pos"] = len(aligned), int(y.sum())
    models.to_csv(out / "models.csv", index=False)
    comparison_table(config, models, replicates).to_csv(
        out / "comparisons.csv", index=False
    )
    sensitivity = pd.DataFrame(
        {
            "score": c,
            **{f"{m}_all": point[c][m] for m in METRICS},
            **{f"{m}_no_empty_roi": point_nonempty[c][m] for m in METRICS},
            "n_tiles_no_empty_roi": int(nonempty.sum()),
            "n_pos_no_empty_roi": int(y[nonempty].sum()),
        }
        for c in scores
    )
    sensitivity.to_csv(out / "sensitivity_no_empty_roi.csv", index=False)
    aligned_table(config, aligned).to_parquet(
        out / "aligned_tiles.parquet", index=False
    )

    checks["counts"] = {
        "n_tiles": len(aligned),
        "n_pos": int(y.sum()),
        "n_neg": int((1 - y).sum()),
        "n_slides": int(aligned["slide_id"].nunique()),
        "n_patients": len(patients),
        "n_unfiltered_tiles": len(raw),
    }
    (out / "checks.json").write_text(json.dumps(checks, indent=1, default=float))
    return checks


@with_cli_args(["+postprocessing=tile/bootstrap_pixel_vs_nuclei"])
@hydra.main(
    config_path="../../configs", config_name="postprocessing", version_base=None
)
@autolog
def main(config: DictConfig, logger: MLFlowLogger) -> None:
    with results_folder(logger) as out:
        checks = compute(config, logger.experiment, out)
        models = pd.read_csv(out / "models.csv")
        comps = pd.read_csv(out / "comparisons.csv")
    metrics = {f"counts/{k}": float(v) for k, v in checks["counts"].items()}
    metrics["counts/empty_roi"] = checks["empty_roi"]["n"]
    metrics["bootstrap/redraws"] = checks["bootstrap"]["redraws"]
    for r in models.to_dict("records"):
        for m in METRICS:
            for suffix in ("", "_ci_lo", "_ci_hi", "_no_empty_roi"):
                metrics[f"test/{r['model']}/{m}{suffix}"] = r[f"{m}{suffix}"]
    for r in comps.to_dict("records"):
        name = f"{r['a']}_minus_{r['b']}"
        for k, v in r.items():
            if k.startswith("d"):
                metrics[f"diff/{name}/{k[1:]}"] = v
    logger.log_metrics({k: float(v) for k, v in metrics.items()})


if __name__ == "__main__":
    main()
