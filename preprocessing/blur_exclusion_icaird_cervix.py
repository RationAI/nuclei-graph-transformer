"""iCAIRD cervix slides to exclude for blur, by the rule used for PANDA Radboud.

A slide is excluded when the median blurred fraction of its tissue tiles is at least 20%. The
fraction comes from the metrics of the quality control run; for slides without metrics it is
recomputed from the blur masks, on the tiles that hold nuclei. The script stops if a slide
re-annotated by the pathologist would be excluded.

Writes and logs to_exclude_based_on_qc.csv (an input of the metadata mapping),
blur_by_slide.csv and blur_exclusion.json.

    python -m preprocessing.blur_exclusion_icaird_cervix
"""

import json
import time
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import hydra
import numpy as np
import pandas as pd
import tifffile
from mlflow.artifacts import download_artifacts
from omegaconf import DictConfig, OmegaConf
from rationai.mlkit import autolog, with_cli_args
from rationai.mlkit.lightning.loggers import MLFlowLogger


def tile_coverage(slide_id: str, config: DictConfig) -> dict:
    """Mean and median blur coverage of the tissue tiles, from blur_per_tile."""
    tiles = tifffile.imread(Path(config.qc_dir) / "blur_per_tile" / f"{slide_id}.tiff")
    tiles = tiles[..., 0] if tiles.ndim == 3 else tiles
    centroids = np.load(Path(config.features_dir) / f"{slide_id}.npz")["centroid"]
    step = config.tiles.size_px // config.tiles.mask_downsample
    grid = (-(-tiles.shape[0] // step), -(-tiles.shape[1] // step))
    ij = np.clip(
        np.floor(centroids / config.tiles.size_px).astype(int),
        0,
        [grid[1] - 1, grid[0] - 1],
    )
    counts = np.zeros(grid, int)
    np.add.at(counts, (ij[:, 1], ij[:, 0]), 1)
    yy, xx = np.meshgrid(
        np.minimum(np.arange(grid[0]) * step + step // 2, tiles.shape[0] - 1),
        np.minimum(np.arange(grid[1]) * step + step // 2, tiles.shape[1] - 1),
        indexing="ij",
    )
    values = tiles[yy, xx][counts >= config.tiles.min_objects] / 255
    return {
        "slide_id": slide_id,
        "mean_coverage_piqe": float(values.mean()) if len(values) else np.nan,
        "median_coverage_piqe": float(np.median(values)) if len(values) else np.nan,
    }


@with_cli_args(["+preprocessing=blur_exclusion_icaird_cervix"])
@hydra.main(config_path="../configs", config_name="preprocessing", version_base=None)
@autolog
def main(config: DictConfig, logger: MLFlowLogger) -> None:
    OmegaConf.resolve(config)
    qc_dir, out_dir = Path(config.qc_dir), Path(config.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    slides = pd.read_csv(download_artifacts(config.metadata_uri))
    reannotated = set(
        pd.read_csv(download_artifacts(config.reannotated_slides_uri)).slide_id
    )
    metrics = pd.read_csv(qc_dir / "qc_metrics.csv").rename(
        columns={"slide_name": "slide_id"}
    )
    metrics = metrics.rename(
        columns={
            "mean_coverage(Piqe)": "mean_coverage_piqe",
            "median_coverage(Piqe)": "median_coverage_piqe",
        }
    )[["slide_id", "mean_coverage_piqe", "median_coverage_piqe"]]
    metrics["coverage_from"] = "qc_metrics"
    masks = {p.stem for p in (qc_dir / "blur_per_tile").glob("*.tiff")}
    missing = sorted(masks - set(metrics.slide_id))
    with Pool(config.num_workers) as pool:
        rows = pool.map(partial(tile_coverage, config=config), missing)
    recomputed = pd.DataFrame(rows)
    recomputed["coverage_from"] = "blur_per_tile"

    table = slides.merge(pd.concat([metrics, recomputed]), on="slide_id", how="left")
    table["coverage_from"] = table.coverage_from.fillna("no_qc")
    table["reannotated_test_slide"] = table.slide_id.isin(reannotated)
    table["has_nuclei"] = table.slide_id.map(
        lambda s: (Path(config.nuclei_dir) / f"slide_id={s}").exists()
    )
    table["excluded"] = table.median_coverage_piqe >= config.max_median_blur
    table = table.sort_values(["excluded", "median_coverage_piqe"], ascending=False)
    table.to_csv(out_dir / "blur_by_slide.csv", index=False)

    excluded = table[table.excluded]
    if excluded.reannotated_test_slide.any():
        raise SystemExit(
            f"re-annotated slides meet the rule: {excluded[excluded.reannotated_test_slide].slide_id.tolist()}"
        )
    excluded.drop(columns=["excluded"]).to_csv(
        out_dir / "to_exclude_based_on_qc.csv", index=False
    )
    no_qc = table[table.coverage_from == "no_qc"]
    summary = {
        "date": time.strftime("%Y-%m-%d %H:%M:%S"),
        "rule": f"median_coverage(Piqe) >= {config.max_median_blur}: the median blurred fraction of the tissue tiles",
        "rule_source": (
            "RationAI/prostate-cancer notebooks/preprocessing/slide_level_qc_aggregation.ipynb, which made "
            "PANDA - Radboud/to_exclude_based_on_qc.csv; its residual (>= 0.3), folding (>= 0.3) and "
            "missing-QC exclusions are not applied"
        ),
        "level": "slides only; no objects removed",
        "qc_run": config.qc_run_id,
        "slides": len(table),
        "coverage_from": table.coverage_from.value_counts().to_dict(),
        "excluded": len(excluded),
        "excluded_slides": excluded.slide_id.tolist(),
        "excluded_by_split": excluded.split.value_counts().to_dict(),
        "excluded_by_category": excluded.category.value_counts().to_dict(),
        "reannotated_test_slides_excluded": int(excluded.reannotated_test_slide.sum()),
        "mean_coverage_over_0.2": int(
            (table.mean_coverage_piqe > config.max_median_blur).sum()
        ),
        "slides_without_qc_not_excluded": no_qc.slide_id.tolist(),
        "slides_without_qc_reannotated": no_qc[
            no_qc.reannotated_test_slide
        ].slide_id.tolist(),
        "script": "preprocessing.blur_exclusion_icaird_cervix",
    }
    (out_dir / "blur_exclusion.json").write_text(json.dumps(summary, indent=1))
    print(
        excluded[
            [
                "slide_id",
                "split",
                "category",
                "subcategory",
                "mean_coverage_piqe",
                "median_coverage_piqe",
                "coverage_from",
                "reannotated_test_slide",
            ]
        ]
        .round(3)
        .to_string(index=False)
    )
    print(json.dumps(summary, indent=1))
    for name in (
        "to_exclude_based_on_qc.csv",
        "blur_by_slide.csv",
        "blur_exclusion.json",
    ):
        logger.log_artifact(str(out_dir / name), "qc_exclusion")


if __name__ == "__main__":
    main()
