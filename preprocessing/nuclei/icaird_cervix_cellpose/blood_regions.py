"""Blood regions of the iCAIRD cervix slides, from the red blood cells outlined by Cellpose.

Red blood cells are the objects with a red mean colour and almost no hematoxylin. A blood
region is where they dominate the other objects on a smoothed 25 µm grid. clean.py removes
every object inside these regions; this module writes the regions as masks for viewing
(`masks/<slide_id>.tiff`) and logs the counts per slide (`slides.csv`).

    python -m preprocessing.nuclei.icaird_cervix_cellpose.blood_regions
"""

from functools import partial
from multiprocessing import Pool
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import hydra
import numpy as np
import pandas as pd
import pyvips
from omegaconf import DictConfig, OmegaConf
from openslide import OpenSlide
from rationai.masks import write_big_tiff
from rationai.mlkit import autolog, with_cli_args
from rationai.mlkit.lightning.loggers import MLFlowLogger
from scipy.ndimage import binary_dilation, gaussian_filter, label

from preprocessing.nuclei.icaird_cervix_cellpose.common import open_slide, slide_ids


def hue(r: np.ndarray, g: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Hue in degrees of the mean RGB, centred on red: 0 = red, negative towards magenta."""
    rgb = np.stack([r, g, b], -1).clip(0, 255).astype(np.uint8)[None]
    h = (
        cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV_FULL)[0, :, 0].astype(np.float32)
        * 360
        / 256
    )
    return (h + 180) % 360 - 180


def red_blood_cells(f: dict[str, np.ndarray], rule: DictConfig) -> np.ndarray:
    """Objects whose colour is that of a red blood cell (see the module docstring)."""
    is_red = hue(f["r"], f["g"], f["b"]) > rule.min_hue
    return (f["npx"] > 0) & is_red & (f["h"] < rule.max_h)


def blood_regions(
    centroids: np.ndarray,
    rbc: np.ndarray,
    slide_size: tuple[int, int],
    rule: DictConfig,
) -> np.ndarray:
    """The blood regions of a slide of `slide_size` (width, height) on the grid."""
    width, height = slide_size
    grid_shape = (-(-height // rule.cell_px), -(-width // rule.cell_px))
    ij = np.floor(centroids / rule.cell_px).astype(int)
    ij = np.clip(ij, 0, np.array(grid_shape[::-1]) - 1)
    counts = np.zeros((2, *grid_shape))
    np.add.at(counts[0], (ij[rbc, 1], ij[rbc, 0]), 1)
    np.add.at(counts[1], (ij[~rbc, 1], ij[~rbc, 0]), 1)
    red, other = (gaussian_filter(c, rule.sigma) for c in counts)
    regions = (red >= rule.min_rbc) & (red >= rule.min_ratio * other)
    labels, _ = label(regions)
    big = np.bincount(labels.ravel()) >= rule.min_cells
    big[0] = False
    regions = big[labels]
    if not regions.any():
        return regions
    return binary_dilation(regions, iterations=rule.grow)


def in_regions(
    centroids: np.ndarray, regions: np.ndarray, rule: DictConfig
) -> np.ndarray:
    ij = np.floor(centroids / rule.cell_px).astype(int)
    ij = np.clip(ij, 0, np.array(regions.shape[::-1]) - 1)
    return regions[ij[:, 1], ij[:, 0]]


def write_mask(regions: np.ndarray, path: Path, mpp: float, rule: DictConfig) -> None:
    k = rule.cell_px // rule.mask_px
    mask = np.repeat(np.repeat(regions.astype(np.uint8) * 255, k, axis=0), k, axis=1)
    write_big_tiff(
        pyvips.Image.new_from_array(mask),
        path=path,
        mpp_x=mpp * rule.mask_px,
        mpp_y=mpp * rule.mask_px,
    )
    with OpenSlide(str(path)) as check:
        read = np.asarray(check.read_region((0, 0), 0, check.level_dimensions[0]))[
            ..., 0
        ]
    if not np.array_equal(read, mask):
        raise RuntimeError(f"{path}: OpenSlide reads the mask back wrong")


def process(slide_id: str, config: DictConfig) -> dict:
    rule = config.blood_regions
    with open_slide(config, slide_id) as slide:
        size = slide.level_dimensions[0]
        mpp = float(slide.properties["openslide.mpp-x"])
    features = np.load(Path(config.features.original) / f"{slide_id}.npz")
    rbc = red_blood_cells(features, config.red_blood_cells)
    regions = blood_regions(features["centroid"], rbc, size, rule)
    inside = in_regions(features["centroid"], regions, rule)
    if regions.any():
        path = Path(rule.output_dir) / "masks" / f"{slide_id}.tiff"
        write_mask(regions, path, mpp, rule)
    return {
        "slide_id": slide_id,
        "objects": len(rbc),
        "rbc": int(rbc.sum()),
        "rbc_in_regions": int((rbc & inside).sum()),
        "other_in_regions": int((~rbc & inside).sum()),
        "region_mm2": float(regions.sum() * (rule.cell_px * mpp / 1000) ** 2),
    }


@with_cli_args(["+preprocessing=nuclei/icaird_cervix_cellpose", "step=blood_regions"])
@hydra.main(
    config_path="../../../configs", config_name="preprocessing", version_base=None
)
@autolog
def main(config: DictConfig, logger: MLFlowLogger) -> None:
    OmegaConf.resolve(config)
    out_dir = Path(config.blood_regions.output_dir)
    (out_dir / "masks").mkdir(parents=True, exist_ok=True)
    slides = config.slides or slide_ids(config.batches.cleaned)
    with Pool(config.num_workers, maxtasksperchild=50) as pool:
        rows = pool.map(partial(process, config=config), slides, chunksize=4)
    table = pd.DataFrame(rows).sort_values("slide_id")
    with TemporaryDirectory() as tmp:
        table.to_csv(Path(tmp) / "slides.csv", index=False)
        logger.log_artifacts(tmp)
    print(
        f"{(table.region_mm2 > 0).sum()} of {len(table)} slides have blood regions, "
        f"{table.region_mm2.sum():.1f} mm² in all; RBC objects {table.rbc.sum():,}, "
        f"of which in regions {table.rbc_in_regions.sum():,}"
    )


if __name__ == "__main__":
    main()
