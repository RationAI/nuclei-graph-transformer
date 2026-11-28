# ruff: noqa: RUF002, RUF003  (× in text is intended)
"""Masks of the heatmap slides of the iCAIRD zone inspection, for the report_fast page.

Per slide of heatmap_selection.csv (postprocessing.icaird_zone_inspection), at level 1 with a max
pyramid (nuclei_graph.mask_tiff), named by the slide's subcategory and index (no slide ids):
    prediction/<name>.tiff  seed mean of the three shape seeds' test predictions, each nucleus
                            polygon filled with int(p × 255) (as NucleiPredictionMasksCallback);
    coarse/<name>.tiff      the coarse dataset annotation (QuPath GeoJSON, high grade ∪ malignant),
                            255 inside;
    regions/<name>.tiff     the pathologist's regions (load_regions), 255 inside.

Usage: python -m reports.icaird_zone_heatmaps.render_masks <out_dir>
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import shapely
from einops import rearrange
from omegaconf import OmegaConf
from openslide import OpenSlide
from PIL import Image, ImageDraw
from rasterio.features import rasterize
from rationai.masks import slide_resolution
from ratiopath.parsers import GeoJSONParser

from nuclei_graph.mask_tiff import write_mask_tiff
from postprocessing.bootstrap_sources import nucleus_keys
from preprocessing.reannotation_labels_icaird_cervix import load_regions


LEVEL = 1
ZONES_DIR = Path("/mnt/projects/nuclei_based_wsi_analysis/evaluation/icaird_test/zone_inspection")
CONFIG = Path(__file__).resolve().parents[2] / "configs/postprocessing/icaird_zone_inspection.yaml"


def slug(name: str) -> str:
    """Display name -> file stem: "CIN 3 #4" -> "cin3_04"."""
    sub, idx = name.split(" #")
    return f"{sub.lower().replace(' ', '')}_{int(idx):02d}"


def render(job: dict) -> str:
    out, name = Path(job["out"]), slug(job["name"])
    with OpenSlide(job["slide_path"]) as slide:
        width, height = slide.level_dimensions[LEVEL]
        base_x, base_y = slide_resolution(slide, 0)
        mpp_x, mpp_y = slide_resolution(slide, LEVEL)
    sx, sy = base_x / mpp_x, base_y / mpp_y

    nuclei = pd.read_parquet(job["nuclei_path"], columns=["id", "polygon"])
    keys = nucleus_keys(nuclei["id"])
    pkeys, p = job["keys"], job["p"]
    pos = np.searchsorted(pkeys, keys)
    assert len(pkeys) == len(keys) and (pkeys[pos] == keys).all(), "nuclei != predictions"
    mask = Image.new("L", (width, height), color=0)
    canvas = ImageDraw.Draw(mask)
    for poly, v in zip(nuclei["polygon"], p[pos], strict=True):
        fill = int(v * 255)
        canvas.polygon([(x * sx, y * sy) for x, y in rearrange(poly, "(n c) -> n c", c=2)], fill=fill, outline=fill)
    write_mask_tiff(np.asarray(mask), out / "prediction" / f"{name}.tiff", mpp_x, mpp_y)

    polygons = list(GeoJSONParser(job["annotation_path"]).get_polygons(classification_name=job["coarse_classes"]))
    regions = load_regions(Path(job["regions_path"]))
    for folder, geom in (("coarse", shapely.union_all(polygons)), ("regions", regions)):
        scaled = shapely.transform(geom, lambda xy: xy * [sx, sy])
        raster = rasterize([(scaled, 255)], out_shape=(height, width), fill=0, dtype=np.uint8)
        assert raster.any(), f"{name}: empty {folder} mask"
        write_mask_tiff(raster, out / folder / f"{name}.tiff", mpp_x, mpp_y)
    return name


def main() -> None:
    out = Path(sys.argv[1])
    for folder in ("prediction", "coarse", "regions"):
        (out / folder).mkdir(parents=True, exist_ok=True)
    config = OmegaConf.to_container(OmegaConf.load(CONFIG))  # unresolved: paths substituted here
    project = "/mnt/projects/nuclei_based_wsi_analysis"
    chosen = pd.read_csv(ZONES_DIR / "heatmap_selection.csv")
    index = pd.read_csv(ZONES_DIR / "private" / "slide_index.csv")  # name -> slide id (not logged)
    slides = pd.read_parquet(f"{project}/evaluation/icaird_test/inference/test_slides.parquet")
    slides = slides.sort_values("slide_id", ignore_index=True)
    frames = [
        pd.read_parquet(f.replace("${project_path}", project), columns=["slide", "key", "p"])
        for f in config["test_predictions"]
    ]
    jobs = []
    for name in chosen["name"]:
        sid = index.loc[index["name"] == name, "slide_id"].item()
        row = int(np.flatnonzero(slides["slide_id"] == sid)[0])
        sel = [f[f["slide"] == row] for f in frames]
        assert all(np.array_equal(s["key"].to_numpy(), sel[0]["key"].to_numpy()) for s in sel)
        r = slides.loc[row]
        jobs.append(
            {
                "out": str(out),
                "name": name,
                "slide_path": r.slide_path,
                "nuclei_path": r.slide_nuclei_path,
                "keys": sel[0]["key"].to_numpy(),
                "p": np.stack([s["p"].to_numpy() for s in sel]).astype(np.float64).mean(0),
                "annotation_path": f"/mnt/data/Public/Public/cervix/iCAIRD/annotations/{sid}.txt",
                "regions_path": f"{project}/evaluation/icaird_test/report/regions_json/annotations/{sid}.tiff.json",
                "coarse_classes": config["coarse_classes"],
            }
        )
    with ProcessPoolExecutor(len(jobs)) as pool:
        print("rendered", list(pool.map(render, jobs)), "->", out)


if __name__ == "__main__":
    main()
