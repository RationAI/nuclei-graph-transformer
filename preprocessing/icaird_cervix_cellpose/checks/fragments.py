"""Fragments in the iCAIRD cervix Cellpose batch: objects under `max_area_um2`.

Counts them per slide and lesion class, and compares those in the tile sample with the
LSP-DETR nuclei (a reference only): `lsp_match` when an LSP-DETR nucleus overlaps the fragment
by centroid, `lsp_covered` when that nucleus also lies in a larger Cellpose object.

Writes the tables, every fragment (fragments.parquet), the compared ones
(sample_lsp_detr.parquet) and two galleries of random fragments (raw | outlines).

    python -m preprocessing.icaird_cervix_cellpose.checks.fragments
"""

from functools import partial
from multiprocessing import Pool
from pathlib import Path

import cv2
import hydra
import numpy as np
import pandas as pd
from matplotlib.path import Path as Outline
from omegaconf import DictConfig, OmegaConf
from rationai.mlkit import with_cli_args
from scipy.spatial import cKDTree

from preprocessing.icaird_cervix_cellpose.checks.common import (
    LESIONS,
    batch_polygons,
    caption,
    in_boxes,
    lesion_codes,
    lesion_counts,
    lesion_polygons,
    lsp_detr_nuclei,
    tile_cores,
    write_gallery,
    write_shares,
)
from preprocessing.icaird_cervix_cellpose.common import open_slide


LSP_DETR_MARGIN = 100  # level-0 px around the tile cores


def count(slide_id: str, config: DictConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Counts per lesion class and the fragments of a slide."""
    f = np.load(Path(config.features.cleaned) / f"{slide_id}.npz")
    codes = lesion_codes(f["centroid"].astype(float), lesion_polygons(slide_id, config))
    small = f["area_um2"] < config.fragments.max_area_um2
    fragments = pd.DataFrame(
        {
            "slide_id": slide_id,
            "id": f["id"][small],
            "cx": f["centroid"][small, 0],
            "cy": f["centroid"][small, 1],
            "area_um2": f["area_um2"][small],
            "lesion": np.asarray(LESIONS, object)[codes[small]],
        }
    )
    return lesion_counts(slide_id, codes, small, "fragments"), fragments


def objects(
    slide_id: str, config: DictConfig
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Ids, polygons and areas of the slide's objects, in batch order."""
    polygons = batch_polygons(slide_id, config)
    f = np.load(Path(config.features.cleaned) / f"{slide_id}.npz")
    if len(polygons) != len(f["id"]) or not np.allclose(
        polygons.mean(1), f["centroid"], atol=0.5
    ):
        raise RuntimeError(f"{slide_id}: batch and features differ")
    return f["id"], polygons, f["area_um2"]


def radii(polygons: np.ndarray, centres: np.ndarray) -> np.ndarray:
    return np.linalg.norm(polygons - centres[:, None], axis=2).max(1)


def compare_slide(sample: tuple[str, pd.DataFrame], config: DictConfig) -> pd.DataFrame:
    """The fragments in the slide's tiles, with their LSP-DETR reference."""
    slide_id, tiles = sample
    ids, polygons, area = objects(slide_id, config)
    centres = polygons.mean(1)
    boxes = tile_cores(tiles, config)
    core = in_boxes(centres, boxes)
    small = area < config.fragments.max_area_um2
    lsp_centres, lsp_polygons = lsp_detr_nuclei(
        slide_id, boxes, LSP_DETR_MARGIN, config
    )
    lsp_tree, tree = cKDTree(lsp_centres), cKDTree(centres)
    lsp_reach = radii(lsp_polygons, lsp_centres).max()
    reach = radii(polygons, centres).max()

    rows = []
    for k in np.flatnonzero(core & small):
        match = next(
            (
                j
                for j in lsp_tree.query_ball_point(centres[k], lsp_reach)
                if Outline(lsp_polygons[j]).contains_point(centres[k])
                or Outline(polygons[k]).contains_point(lsp_centres[j])
            ),
            None,
        )
        covered = match is not None and any(
            not small[o] and Outline(polygons[o]).contains_point(lsp_centres[match])
            for o in tree.query_ball_point(lsp_centres[match], reach)
        )
        rows.append(
            {
                "slide_id": slide_id,
                "id": ids[k],
                "area_um2": area[k],
                "lsp_match": match is not None,
                "lsp_covered": covered,
            }
        )
    # a slide without fragments keeps one row with its number of objects
    rows = rows or [{"slide_id": slide_id, "id": None}]
    return pd.DataFrame(rows).assign(core_objects=int(core.sum()))


def gallery_tile(fragment: pd.Series, config: DictConfig) -> np.ndarray:
    """Raw crop | outlines (red = the fragment, green = other objects)."""
    tile_px = config.fragments.tile_px
    ids, polygons, _ = objects(fragment.slide_id, config)
    k = int(np.flatnonzero(ids == fragment.id)[0])
    with open_slide(config, fragment.slide_id) as slide:
        mpp = float(slide.properties["openslide.mpp-x"])
        size = int(config.fragments.crop_um / mpp)
        corner = (int(fragment.cx - size / 2), int(fragment.cy - size / 2))
        crop = np.asarray(slide.read_region(corner, 0, (size, size)).convert("RGB"))
    raw = cv2.resize(crop, (tile_px, tile_px), interpolation=cv2.INTER_CUBIC)
    outlines = raw.copy()
    near = (np.abs(polygons.mean(1) - [fragment.cx, fragment.cy]) < size).all(1)
    near[k] = False
    scaled = np.round((polygons - np.array(corner)) * tile_px / size).astype(np.int32)
    cv2.polylines(outlines, list(scaled[near]), True, (0, 170, 70), 1)
    cv2.polylines(outlines, [scaled[k]], True, (255, 0, 0), 2)
    caption(outlines, f"{fragment.slide_id[6:11]} {fragment.area_um2:.1f}um2")
    return np.hstack([raw, outlines])


def gallery(fragments: pd.DataFrame, path: Path, config: DictConfig) -> None:
    size, seed = config.gallery.size, config.gallery.seed
    chosen = fragments.sample(min(size, len(fragments)), random_state=seed)
    chosen = chosen.sort_values("slide_id")
    if len(chosen):
        tiles = [gallery_tile(row, config) for _, row in chosen.iterrows()]
        write_gallery(tiles, path)


@with_cli_args(["+preprocessing=icaird_cervix_cellpose_checks"])
@hydra.main(
    config_path="../../../configs", config_name="preprocessing", version_base=None
)
def main(config: DictConfig) -> None:
    OmegaConf.resolve(config)
    out_dir = Path(config.fragments.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    slides = config.slides or sorted(
        p.stem for p in Path(config.features.cleaned).glob("*.npz")
    )
    with Pool(config.num_workers, maxtasksperchild=50) as pool:
        results = pool.map(partial(count, config=config), slides, chunksize=4)
    fragments = pd.concat([r[1] for r in results], ignore_index=True)
    fragments.to_parquet(out_dir / "fragments.parquet")
    counts = pd.concat([r[0] for r in results], ignore_index=True)
    write_shares(counts, "fragments", out_dir, config)

    tiles = pd.read_csv(config.tile_sample.tiles_csv)
    tiles = tiles[tiles.slide_id.isin(slides)]
    if len(tiles):
        samples = list(tiles.groupby("slide_id"))
        with Pool(config.num_workers) as pool:
            compared = pd.concat(
                pool.map(partial(compare_slide, config=config), samples, chunksize=2),
                ignore_index=True,
            )
        compared.to_parquet(out_dir / "sample_lsp_detr.parquet")
        found = compared.dropna(subset=["id"])
        core = compared.groupby("slide_id").core_objects.first().sum()
        print(
            f"sample: {len(found)} fragments of {core} objects, LSP-DETR match "
            f"{found.lsp_match.sum()}, of which covered {found.lsp_covered.sum()}"
        )

    gallery(fragments, out_dir / "gallery_random.jpg", config)
    malignant = fragments[fragments.lesion == "malignant"]
    gallery(malignant, out_dir / "gallery_malignant.jpg", config)


if __name__ == "__main__":
    main()
