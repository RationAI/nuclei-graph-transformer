"""Masks of the iCAIRD test labels: the nuclei inside the pathologist's regions.

Drawn as the prediction masks of the evaluation (nucleus polygons scaled to the level, tiled
BigTIFF), with 255 for every nucleus labelled 1 in the re-annotation labels. Writes one TIFF per
positive test slide to `region_masks.out_dir`.

    python -m reports.icaird_predictions.render_region_masks
"""

from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import hydra
import numpy as np
import pandas as pd
import pyvips
from einops import rearrange
from omegaconf import DictConfig
from openslide import OpenSlide
from PIL import Image, ImageDraw
from rationai.masks import slide_resolution, write_big_tiff
from rationai.mlkit import with_cli_args


def render(
    slide: tuple[str, str, str], labels_dir: Path, out_dir: Path, level: int, tile: int
) -> int:
    """Write the mask of one slide (id, slide path, nuclei path); returns its labelled nuclei."""
    slide_id, slide_path, nuclei_path = slide
    with OpenSlide(slide_path) as wsi:
        size = wsi.level_dimensions[level]
        base_x, base_y = slide_resolution(wsi, 0)
        mpp_x, mpp_y = slide_resolution(wsi, level)
    scale = np.array([base_x / mpp_x, base_y / mpp_y])
    labels = pd.read_parquet(
        labels_dir / f"{slide_id}.parquet", columns=["id", "annot_label"]
    )
    positive = set(labels.loc[labels["annot_label"] == 1, "id"])
    nuclei = pd.read_parquet(nuclei_path, columns=["id", "polygon"])
    nuclei = nuclei[nuclei["id"].isin(positive)]
    assert len(nuclei) == len(positive), f"{slide_id}: labelled nuclei missing"
    mask = Image.new("L", size, color=0)
    canvas = ImageDraw.Draw(mask)
    for polygon in nuclei["polygon"]:
        vertices = rearrange(np.asarray(polygon), "(n c) -> n c", c=2) * scale
        canvas.polygon([tuple(v) for v in vertices], fill=255, outline=255)
    write_big_tiff(
        image=pyvips.Image.new_from_array(np.array(mask)),
        path=out_dir / f"{slide_id}.tiff",
        mpp_x=mpp_x,
        mpp_y=mpp_y,
        tile_width=tile,
        tile_height=tile,
    )
    return len(nuclei)


@with_cli_args(["+reports=icaird_predictions"])
@hydra.main(config_path="../../configs", config_name="reports", version_base=None)
def main(config: DictConfig) -> None:
    masks = config.region_masks
    out_dir = Path(masks.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    slides = pd.read_parquet(config.test_slides)
    slides = slides[slides["is_carcinoma"]]
    assert len(slides) == config.n_slides.positive
    jobs = slides[["slide_id", "slide_path", "slide_nuclei_path"]]
    work = partial(
        render,
        labels_dir=Path(masks.labels),
        out_dir=out_dir,
        level=masks.level,
        tile=masks.tile_size,
    )
    with ProcessPoolExecutor(masks.workers) as pool:
        counts = list(pool.map(work, jobs.itertuples(index=False, name=None)))
    print(f"{len(counts)} masks, {sum(counts):,} label-1 nuclei -> {out_dir}")


if __name__ == "__main__":
    main()
