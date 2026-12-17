"""Masks of the heatmap slides of the iCAIRD zone inspection (heatmap_selection.csv).

Per slide, with a max pyramid and named by subcategory and index (no slide ids):
    prediction/<name>.tiff  seed mean of the three shape seeds, each nucleus filled with int(255 p)
    coarse/<name>.tiff      dataset annotation (high grade and malignant), 255 inside
    regions/<name>.tiff     the pathologist's regions, 255 inside

    python -m reports.icaird_zone_heatmaps.render_masks
"""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import hydra
import numpy as np
import pandas as pd
import shapely
from einops import rearrange
from omegaconf import DictConfig
from openslide import OpenSlide
from PIL import Image, ImageDraw
from rasterio.features import rasterize
from rationai.masks import slide_resolution
from rationai.mlkit import with_cli_args
from ratiopath.parsers import GeoJSONParser

from nuclei_graph.mask_tiff import write_mask_tiff
from postprocessing.bootstrap_sources import nucleus_keys
from preprocessing.reannotation_labels_icaird_cervix import load_regions


LAYERS = ("prediction", "coarse", "regions")


def slug(name: str) -> str:
    """Display name to file stem: "CIN 3 #4" -> "cin3_04"."""
    subcategory, index = name.split(" #")
    return f"{subcategory.lower().replace(' ', '')}_{int(index):02d}"


def prediction_mask(job: dict, size: tuple[int, int], scale: np.ndarray) -> np.ndarray:
    nuclei = pd.read_parquet(job["nuclei_path"], columns=["id", "polygon"])
    keys = nucleus_keys(nuclei["id"])
    order = np.searchsorted(job["keys"], keys)
    assert len(job["keys"]) == len(keys), "nuclei != predictions"
    assert (job["keys"][order] == keys).all(), "nuclei != predictions"
    mask = Image.new("L", size, color=0)
    canvas = ImageDraw.Draw(mask)
    for polygon, p in zip(nuclei["polygon"], job["p"][order], strict=True):
        vertices = rearrange(np.asarray(polygon), "(n c) -> n c", c=2) * scale
        value = int(p * 255)
        canvas.polygon([tuple(v) for v in vertices], fill=value, outline=value)
    return np.asarray(mask)


def render(job: dict) -> str:
    out, name, level = Path(job["out"]), slug(job["name"]), job["level"]
    with OpenSlide(job["slide_path"]) as slide:
        width, height = slide.level_dimensions[level]
        base_x, base_y = slide_resolution(slide, 0)
        mpp = slide_resolution(slide, level)
    scale = np.array([base_x / mpp[0], base_y / mpp[1]])

    mask = prediction_mask(job, (width, height), scale)
    write_mask_tiff(mask, out / "prediction" / f"{name}.tiff", *mpp)

    parser = GeoJSONParser(job["annotation_path"])
    coarse = parser.get_polygons(classification_name=job["coarse_classes"])
    geometries = {
        "coarse": shapely.union_all(list(coarse)),
        "regions": load_regions(Path(job["regions_path"])),
    }
    for layer, geometry in geometries.items():
        scaled = shapely.transform(geometry, lambda xy: xy * scale)
        raster = rasterize(
            [(scaled, 255)], out_shape=(height, width), fill=0, dtype=np.uint8
        )
        assert raster.any(), f"{name}: empty {layer} mask"
        write_mask_tiff(raster, out / layer / f"{name}.tiff", *mpp)
    return name


def make_jobs(config: DictConfig) -> list[dict]:
    zones = Path(config.zones_dir)
    chosen = pd.read_csv(zones / "heatmap_selection.csv")
    index = pd.read_csv(zones / "private" / "slide_index.csv").set_index("name")
    slides = pd.read_parquet(config.test_slides)
    slides = slides.sort_values("slide_id", ignore_index=True)
    columns = ["slide", "key", "p"]
    seeds = [pd.read_parquet(p, columns=columns) for p in config.test_predictions]
    jobs = []
    for name in chosen["name"]:
        slide_id = index.loc[name, "slide_id"]
        row = int(np.flatnonzero(slides["slide_id"] == slide_id)[0])
        parts = [s[s["slide"] == row] for s in seeds]
        keys = parts[0]["key"].to_numpy()
        assert all(np.array_equal(p["key"].to_numpy(), keys) for p in parts)
        p = np.stack([s["p"].to_numpy() for s in parts]).astype(np.float64).mean(0)
        jobs.append(
            {
                "out": config.masks.dir,
                "name": name,
                "level": config.masks.level,
                "slide_path": slides.loc[row, "slide_path"],
                "nuclei_path": slides.loc[row, "slide_nuclei_path"],
                "keys": keys,
                "p": p,
                "annotation_path": f"{config.annotations_dir}/{slide_id}.txt",
                "regions_path": f"{config.regions_dir}/{slide_id}.tiff.json",
                "coarse_classes": config.coarse_classes,
            }
        )
    return jobs


@with_cli_args(["+reports=icaird_zone_heatmaps"])
@hydra.main(config_path="../../configs", config_name="reports", version_base=None)
def main(config: DictConfig) -> None:
    for layer in LAYERS:
        (Path(config.masks.dir) / layer).mkdir(parents=True, exist_ok=True)
    jobs = make_jobs(config)
    with ProcessPoolExecutor(len(jobs)) as pool:
        print("rendered", list(pool.map(render, jobs)), "->", config.masks.dir)


if __name__ == "__main__":
    main()
