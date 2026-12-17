"""Objects of the iCAIRD cervix Cellpose batch in regions that the quality control marked blurred.

An object counts as blurred when its centroid falls on a blurred pixel of the PIQE mask
(`qc_dir`/blur_per_pixel). Writes the counts per slide and lesion class, the shares, and two
galleries of random blurred objects (blurred region in yellow) next to a sharp object of the
same slide. Whole slides are excluded for blur by preprocessing/blur_exclusion_icaird_cervix.py.

    python -m preprocessing.icaird_cervix_cellpose.checks.blur
"""

from functools import partial
from multiprocessing import Pool
from pathlib import Path

import cv2
import hydra
import numpy as np
import pandas as pd
import tifffile
from omegaconf import DictConfig, OmegaConf
from rationai.mlkit import with_cli_args

from preprocessing.icaird_cervix_cellpose.checks.common import (
    LESIONS,
    caption,
    lesion_codes,
    lesion_counts,
    lesion_polygons,
    write_gallery,
    write_shares,
)
from preprocessing.icaird_cervix_cellpose.common import open_slide


CANDIDATES = 5  # per slide and gallery


def mask_path(slide_id: str, config: DictConfig) -> Path:
    return Path(config.qc_dir) / "blur_per_pixel" / f"{slide_id}.tiff"


def blurred_objects(
    centroids: np.ndarray, mask: np.ndarray, downsample: int
) -> np.ndarray:
    ij = np.floor(centroids / downsample).astype(int)
    ij = np.clip(ij, 0, np.array(mask.shape[::-1]) - 1)
    return mask[ij[:, 1], ij[:, 0]]


def count(slide_id: str, config: DictConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Counts per lesion class and the gallery candidates of a slide."""
    mask = tifffile.imread(mask_path(slide_id, config)) > 0
    f = np.load(Path(config.features.cleaned) / f"{slide_id}.npz")
    centroids = f["centroid"].astype(float)
    codes = lesion_codes(centroids, lesion_polygons(slide_id, config))
    blurred = blurred_objects(centroids, mask, config.blur.mask_downsample)
    counts = lesion_counts(slide_id, codes, blurred, "blurred")

    rng = np.random.default_rng(config.gallery.seed)
    sharp = np.flatnonzero(~blurred)
    malignant = blurred & (codes == LESIONS.index("malignant"))
    rows = []
    for kind, objects in (("random", blurred), ("malignant", malignant)):
        objects = np.flatnonzero(objects)
        if len(objects) and len(sharp):
            n = min(CANDIDATES, len(objects))
            for k in rng.choice(objects, n, replace=False):
                (cx, cy), (sx, sy) = centroids[k], centroids[rng.choice(sharp)]
                rows.append((slide_id, kind, cx, cy, sx, sy))
    picks = pd.DataFrame(rows, columns=["slide_id", "kind", "cx", "cy", "sx", "sy"])
    return counts, picks


def crop(
    slide_id: str, x: float, y: float, mask: np.ndarray, config: DictConfig
) -> np.ndarray:
    """The slide around (x, y), with the blurred region outlined."""
    tile_px, ds = config.blur.tile_px, config.blur.mask_downsample
    with open_slide(config, slide_id) as slide:
        size = int(config.blur.crop_um / float(slide.properties["openslide.mpp-x"]))
        x0, y0 = int(x - size / 2), int(y - size / 2)
        image = np.asarray(slide.read_region((x0, y0), 0, (size, size)).convert("RGB"))
    image = cv2.resize(image, (tile_px, tile_px), interpolation=cv2.INTER_AREA)
    n, i0, j0 = size // ds + 1, max(y0 // ds, 0), max(x0 // ds, 0)
    part = mask[i0 : i0 + n, j0 : j0 + n]
    region = np.zeros((n, n), np.uint8)
    region[: part.shape[0], : part.shape[1]] = part
    region = cv2.resize(region, (tile_px, tile_px), interpolation=cv2.INTER_NEAREST)
    contours, _ = cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(image, contours, -1, (255, 220, 0), 2)
    return image


def gallery(picks: pd.DataFrame, path: Path, config: DictConfig) -> None:
    size, seed = config.gallery.size, config.gallery.seed
    chosen = picks.sample(min(size, len(picks)), random_state=seed)
    tiles = []
    for _, r in chosen.sort_values("slide_id").iterrows():
        mask = tifffile.imread(mask_path(r.slide_id, config)) > 0
        blurred = crop(r.slide_id, r.cx, r.cy, mask, config)
        sharp = crop(r.slide_id, r.sx, r.sy, mask, config)
        caption(blurred, f"{r.slide_id[6:11]} blurred")
        caption(sharp, "same slide, sharp")
        tiles.append(np.hstack([blurred, sharp]))
    if tiles:
        write_gallery(tiles, path)


@with_cli_args(["+preprocessing=icaird_cervix_cellpose_checks"])
@hydra.main(
    config_path="../../../configs", config_name="preprocessing", version_base=None
)
def main(config: DictConfig) -> None:
    OmegaConf.resolve(config)
    out_dir = Path(config.blur.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    slides = config.slides or sorted(
        p.stem for p in Path(config.features.cleaned).glob("*.npz")
    )
    slides = [s for s in slides if mask_path(s, config).exists()]
    with Pool(config.num_workers, maxtasksperchild=50) as pool:
        results = pool.map(partial(count, config=config), slides, chunksize=4)
    counts = pd.concat([r[0] for r in results], ignore_index=True)
    write_shares(counts, "blurred", out_dir, config)
    picks = pd.concat([r[1] for r in results], ignore_index=True)
    for kind in ("random", "malignant"):
        path = out_dir / f"gallery_{kind}.jpg"
        gallery(picks[picks.kind == kind], path, config)


if __name__ == "__main__":
    main()
