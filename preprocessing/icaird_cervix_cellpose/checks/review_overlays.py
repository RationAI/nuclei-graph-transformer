"""Overlay masks and review regions of the iCAIRD cervix slides with a segmentation problem.

For every slide of `overlays.slides_csv` writes masks/<slide_id>.tiff (128 = nucleus, 255 =
object over `large_um2`, 0 between touching objects) and, in regions.json, the level-0 box of
2 x 2 tiles that shows its problem best:
    red_blood_cells_as_nuclei    most objects without hematoxylin, on a sample;
    whole_cells_as_nuclei, muscle_fibres_as_nuclei    most large objects;
    out_of_focus                 the largest group of tissue tiles without nuclei;
    others                       a tissue tile of median nucleus density.

    python -m preprocessing.icaird_cervix_cellpose.checks.review_overlays \
        overlays.slides_csv=<csv> overlays.grids_dir=<folder>
"""

import json
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import cv2
import hydra
import numpy as np
import pandas as pd
import pyvips
from omegaconf import DictConfig, OmegaConf
from rationai.masks import write_big_tiff
from rationai.mlkit import with_cli_args
from skimage.color import rgb2hed

from preprocessing.icaird_cervix_cellpose.checks.common import (
    batch_polygons,
    polygons_by_file,
)
from preprocessing.icaird_cervix_cellpose.common import open_slide
from preprocessing.icaird_cervix_cellpose.stain_features import areas_um2


def write_mask(slide_id: str, config: DictConfig) -> str:
    with open_slide(config, slide_id) as slide:
        width, height = slide.level_dimensions[config.overlays.level]
        scale = width / slide.level_dimensions[0][0]
        mpp = float(slide.properties["openslide.mpp-x"])
    mask = np.zeros((height, width), np.uint8)
    # file by file: one fillPoly call leaves out the overlaps of its polygons
    for polygons in polygons_by_file(slide_id, config):
        large = areas_um2(polygons, mpp) > config.overlays.large_um2
        scaled = np.round(polygons * scale).astype(np.int32)
        for value, chosen in ((128, ~large), (255, large)):
            if chosen.any():
                cv2.fillPoly(mask, list(scaled[chosen]), value)
                cv2.polylines(mask, list(scaled[chosen]), True, 0, 1)
    write_big_tiff(
        pyvips.Image.new_from_array(mask),
        path=Path(config.overlays.output_dir) / "masks" / f"{slide_id}.tiff",
        mpp_x=mpp / scale,
        mpp_y=mpp / scale,
    )
    return slide_id


def tile_box(column: int, row: int, config: DictConfig) -> list[int]:
    """Level-0 box of the 2 x 2 tiles from tile (column, row)."""
    stride, margin = config.stain.tile_stride, config.stain.tile_margin
    x0, y0 = int(column) * stride + margin, int(row) * stride + margin
    return [x0, y0, x0 + 2 * stride, y0 + 2 * stride]


def densest_box(points: np.ndarray, config: DictConfig) -> list[int] | None:
    """The 2 x 2 tiles with the most points."""
    if not len(points):
        return None
    stride, margin = config.stain.tile_stride, config.stain.tile_margin
    tiles = np.floor((points - margin) / stride).astype(int)
    ids, counts = np.unique(tiles, axis=0, return_counts=True)
    score = {tuple(i): n for i, n in zip(ids, counts, strict=True)}
    block = [(dx, dy) for dx in (0, 1) for dy in (0, 1)]
    best = max(
        score,
        key=lambda t: sum(score.get((t[0] + dx, t[1] + dy), 0) for dx, dy in block),
    )
    return tile_box(*best, config)


def large_objects(slide_id: str, config: DictConfig) -> np.ndarray:
    """Centroids of the objects over `large_um2`."""
    with open_slide(config, slide_id) as slide:
        mpp = float(slide.properties["openslide.mpp-x"])
    polygons = batch_polygons(slide_id, config)
    return polygons[areas_um2(polygons, mpp) > config.overlays.large_um2].mean(1)


def objects_without_hematoxylin(slide_id: str, config: DictConfig) -> np.ndarray:
    """Centroids of the objects without hematoxylin, on a random sample."""
    rule = config.overlays.hematoxylin
    polygons = batch_polygons(slide_id, config)
    rng = np.random.default_rng(config.gallery.seed)
    n = min(rule.sample, len(polygons))
    out = []
    with open_slide(config, slide_id) as slide:
        for p in polygons[rng.choice(len(polygons), n, replace=False)]:
            corner = np.floor(p.min(0)).astype(int) - 1
            size = np.ceil(p.max(0)).astype(int) + 1 - corner
            region = slide.read_region(tuple(corner.tolist()), 0, tuple(size.tolist()))
            inside = np.zeros(size[::-1], np.uint8)
            cv2.fillPoly(inside, [(p - corner).astype(np.int32)], 1)
            if inside.any():
                hed = rgb2hed(np.asarray(region.convert("RGB")))
                h, e, _ = hed[inside > 0].mean(0)
                if h < rule.min_h and h < rule.min_h_to_e * e:
                    out.append(p.mean(0))
    return np.array(out).reshape(-1, 2)


def grid_box(slide_id: str, category: str, config: DictConfig) -> list[int]:
    """The box of the problems that show on the tile grid rather than on single objects."""
    grid = np.load(Path(config.overlays.grids_dir) / f"{slide_id}.npz")
    tissue, nuclei = grid["tissue"], grid["nuclei"]
    if category == "out_of_focus":
        empty = ((tissue >= 0.5) & (nuclei == 0)).astype(np.uint8)
        _, _, stats, _ = cv2.connectedComponentsWithStats(empty, connectivity=4)
        x, y, width, height = stats[1 + np.argmax(stats[1:, 4]), :4]
        return tile_box(x + width // 2 - 1, y + height // 2, config)
    full = tissue >= 0.9
    rows, columns = np.nonzero(full)
    k = np.argsort(nuclei[full] / tissue[full])[len(rows) // 2]
    return tile_box(columns[k], rows[k], config)


def review_box(slide_id: str, category: str, config: DictConfig) -> list[int] | None:
    if category == "red_blood_cells_as_nuclei":
        return densest_box(objects_without_hematoxylin(slide_id, config), config)
    if category in ("whole_cells_as_nuclei", "muscle_fibres_as_nuclei"):
        return densest_box(large_objects(slide_id, config), config)
    return grid_box(slide_id, category, config)


@with_cli_args(["+preprocessing=icaird_cervix_cellpose_checks"])
@hydra.main(
    config_path="../../../configs", config_name="preprocessing", version_base=None
)
def main(config: DictConfig) -> None:
    OmegaConf.resolve(config)
    out_dir = Path(config.overlays.output_dir)
    (out_dir / "masks").mkdir(parents=True, exist_ok=True)
    review = pd.read_csv(config.overlays.slides_csv)
    review = review[~review.category.isin(list(config.overlays.skip_categories))]
    if config.slides:
        review = review[review.slide_id.isin(config.slides)]
    todo = [
        s for s in review.slide_id if not (out_dir / "masks" / f"{s}.tiff").exists()
    ]
    with Pool(config.num_workers, maxtasksperchild=1) as pool:
        for slide_id in pool.imap_unordered(partial(write_mask, config=config), todo):
            print("mask", slide_id, flush=True)

    regions_path = out_dir / "regions.json"
    regions = json.loads(regions_path.read_text()) if regions_path.exists() else {}
    for slide_id, category in zip(review.slide_id, review.category, strict=True):
        if slide_id not in regions:
            regions[slide_id] = review_box(slide_id, category, config)
            print("region", slide_id, regions[slide_id], flush=True)
    regions_path.write_text(json.dumps(regions, indent=1))


if __name__ == "__main__":
    main()
