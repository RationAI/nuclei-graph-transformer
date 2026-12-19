"""Colour of every object of the iCAIRD cervix Cellpose segmentation.

Measures the mean RGB, hematoxylin and eosin under each polygon at level 1 and writes them
per slide to `features.original`/<slide_id>.npz, in the order of the parquet files and their
rows, and logs a summary per slide (slides.csv).

    python -m preprocessing.nuclei.icaird_cervix_cellpose.stain_features
"""

from functools import partial
from multiprocessing import Pool
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import hydra
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from omegaconf import DictConfig, OmegaConf
from openslide import OpenSlide
from rationai.mlkit import autolog, with_cli_args
from rationai.mlkit.lightning.loggers import MLFlowLogger
from skimage.color import rgb2hed

from preprocessing.nuclei.icaird_cervix_cellpose.common import (
    NUM_VERTICES,
    column,
    open_slide,
    slide_files,
    slide_ids,
)


def areas_um2(polys: np.ndarray, mpp: float) -> np.ndarray:
    local = polys.astype(np.float64) - polys.mean(axis=1, keepdims=True)
    x, y = local[..., 0], local[..., 1]
    cross = (x * np.roll(y, -1, 1)).sum(1) - (np.roll(x, -1, 1) * y).sum(1)
    return 0.5 * np.abs(cross) * mpp**2


def object_features(
    slide: OpenSlide, slide_id: str, mpp: float, config: DictConfig
) -> dict[str, np.ndarray]:
    polys, ids, file_idx, rows = [], [], [], []
    for i, file in enumerate(slide_files(config.batches.original, slide_id)):
        table = pq.ParquetFile(file).read(columns=["id", "polygon"])
        p = column(table, "polygon", (NUM_VERTICES, 2))
        polys.append(p)
        ids.append(np.asarray(table.column("id").to_pylist(), str))
        file_idx.append(np.full(len(p), i, np.int32))
        rows.append(np.arange(len(p), dtype=np.int64))
    polys = (
        np.concatenate(polys) if polys else np.zeros((0, NUM_VERTICES, 2), np.float32)
    )
    return {
        "id": np.concatenate(ids) if ids else np.zeros(0, str),
        "file_index": np.concatenate(file_idx) if file_idx else np.zeros(0, np.int32),
        "row": np.concatenate(rows) if rows else np.zeros(0, np.int64),
        **polygon_features(slide, polys, mpp, config.stain),
    }


def polygon_features(
    slide: OpenSlide, polys: np.ndarray, mpp: float, settings: DictConfig
) -> dict[str, np.ndarray]:
    """Colour features of `polys` (n, 64, 2), level-0 px; the keys of `object_features` but the id, file and row."""
    level = settings.level
    n = len(polys)
    sums = np.zeros((n, 5), np.float64)  # h, e, r, g, b
    npx = np.zeros(n, np.int64)

    scale = 1 / slide.level_downsamples[level]
    centroids = polys.mean(axis=1)
    cells = np.floor((centroids - settings.tile_margin) / settings.tile_stride)
    cells = cells.astype(np.int64)
    order = np.lexsort((cells[:, 1], cells[:, 0]))
    bounds = np.flatnonzero(np.any(np.diff(cells[order], axis=0) != 0, axis=1)) + 1
    for group in np.split(order, bounds):
        if len(group) == 0:
            continue
        p = polys[group]
        x0, y0 = np.floor(p.min(axis=(0, 1))).astype(int) - 2
        x1, y1 = np.ceil(p.max(axis=(0, 1))).astype(int) + 2
        w, h = int((x1 - x0) * scale) + 1, int((y1 - y0) * scale) + 1
        img = np.asarray(
            slide.read_region((int(x0), int(y0)), level, (w, h)).convert("RGB")
        )
        labels = np.zeros((h, w), np.int32)
        local = [np.round((q - [x0, y0]) * scale).astype(np.int32) for q in p]
        for k, q in enumerate(local, 1):
            cv2.fillPoly(labels, [q], k)
        inside = labels > 0
        lab = labels[inside] - 1
        rgb = img[inside]
        hed = rgb2hed(rgb[:, None, :])[:, 0, :2]
        counts = np.bincount(lab, minlength=len(group))
        npx[group] = counts
        for c, values in enumerate((hed[:, 0], hed[:, 1], *rgb.T.astype(np.float64))):
            sums[group, c] = np.bincount(lab, weights=values, minlength=len(group))
    means = sums / np.maximum(npx, 1)[:, None]
    means[npx == 0] = np.nan
    return {
        "area_um2": areas_um2(polys, mpp).astype(np.float32),
        "h": means[:, 0].astype(np.float32),
        "e": means[:, 1].astype(np.float32),
        "r": means[:, 2].astype(np.float32),
        "g": means[:, 3].astype(np.float32),
        "b": means[:, 4].astype(np.float32),
        "npx": npx.astype(np.int32),
        "centroid": polys.mean(axis=1).astype(np.float32),
    }


def process(slide_id: str, config: DictConfig) -> dict:
    with open_slide(config, slide_id) as slide:
        mpp = (
            float(slide.properties["openslide.mpp-x"])
            + float(slide.properties["openslide.mpp-y"])
        ) / 2
        feats = object_features(slide, slide_id, mpp, config)
    np.savez(Path(config.features.original) / f"{slide_id}.npz", **feats)
    return {
        "slide_id": slide_id,
        "objects": len(feats["h"]),
        "h_med": float(np.nanmedian(feats["h"])) if len(feats["h"]) else np.nan,
        "unmeasured": int((feats["npx"] == 0).sum()),
    }


@with_cli_args(["+preprocessing=nuclei/icaird_cervix_cellpose", "step=stain_features"])
@hydra.main(
    config_path="../../../configs", config_name="preprocessing", version_base=None
)
@autolog
def main(config: DictConfig, logger: MLFlowLogger) -> None:
    OmegaConf.resolve(config)
    Path(config.features.original).mkdir(parents=True, exist_ok=True)
    slides = config.slides or slide_ids(config.batches.original)
    rows = []
    with Pool(config.num_workers, maxtasksperchild=20) as pool:
        results = pool.imap_unordered(partial(process, config=config), slides)
        for i, row in enumerate(results, 1):
            rows.append(row)
            if i % 100 == 0 or config.slides:
                print(f"{i}/{len(slides)} {row}", flush=True)
    table = pd.DataFrame(rows).sort_values("slide_id")
    with TemporaryDirectory() as tmp:
        table.to_csv(Path(tmp) / "slides.csv", index=False)
        logger.log_artifacts(tmp)


if __name__ == "__main__":
    main()
