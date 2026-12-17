"""Shared by the checks of the iCAIRD cervix Cellpose batch."""

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from matplotlib.path import Path as Outline
from omegaconf import DictConfig

from preprocessing.icaird_cervix_cellpose.common import (
    NUM_VERTICES,
    column,
    slide_files,
)


LESIONS = ["outside", "low grade", "high grade", "malignant", "other"]  # code = index
GRADE = np.array(
    [0, 2, 3, 4, 1]
)  # of each code: outside < other < low < high < malignant


def lesion_polygons(slide_id: str, config: DictConfig) -> list[tuple[int, np.ndarray]]:
    """(lesion code, outer ring) of every annotated polygon of the slide."""
    path = Path(config.annotations_dir) / f"{slide_id}.txt"
    polygons = []
    for feature in json.loads(path.read_text())["features"]:
        geometry = feature["geometry"]
        parts = {"Polygon": [geometry["coordinates"]]}.get(
            geometry["type"],
            geometry["coordinates"] if geometry["type"] == "MultiPolygon" else [],
        )
        label = feature.get("properties", {}).get("classification") or {}
        name = label.get("name", "").lower().strip()
        code = LESIONS.index(name if name in LESIONS else "other")
        polygons += [(code, np.asarray(p[0], float)) for p in parts if len(p[0]) > 2]
    return polygons


def lesion_codes(
    centroids: np.ndarray, polygons: list[tuple[int, np.ndarray]]
) -> np.ndarray:
    """Lesion code of each centroid; where annotations overlap, the higher grade."""
    codes = np.zeros(len(centroids), np.int8)
    for code, ring in polygons:
        in_box = (centroids >= ring.min(0)) & (centroids <= ring.max(0))
        box = np.flatnonzero(in_box.all(1))
        if len(box):
            hit = box[Outline(ring).contains_points(centroids[box])]
            codes[hit[GRADE[code] > GRADE[codes[hit]]]] = code
    return codes


def slide_categories(config: DictConfig) -> dict[str, str]:
    """Diagnosis of each slide, from the index of the dataset."""
    index = pd.read_csv(config.index_csv)
    return dict(
        zip(index.slide.str.removesuffix(".isyntax"), index.category, strict=True)
    )


def lesion_counts(slide_id: str, codes: np.ndarray, flagged: np.ndarray, name: str):
    """Objects and flagged objects (column `name`) of a slide per lesion class."""
    return pd.DataFrame(
        {
            "slide_id": slide_id,
            "lesion": LESIONS,
            "objects": np.bincount(codes, minlength=len(LESIONS)),
            name: np.bincount(codes[flagged], minlength=len(LESIONS)),
        }
    )


def write_shares(
    counts: pd.DataFrame, name: str, out_dir: Path, config: DictConfig
) -> None:
    """Counts per slide and the shares of `name` by diagnosis and by lesion class."""

    def share(g: pd.DataFrame) -> pd.Series:
        objects, flagged = g["objects"].sum(), g[name].sum()
        pct = 100 * flagged / max(objects, 1)
        return pd.Series({"objects": objects, name: flagged, "pct": pct})

    columns = ["objects", name]
    counts = counts.assign(
        category=counts.slide_id.map(slide_categories(config)),
        inside_lesion=counts.lesion != "outside",
    )
    counts.to_csv(out_dir / "counts_by_slide_lesion.csv", index=False)
    by_category = counts.groupby(["category", "inside_lesion"])[columns].apply(share)
    by_category.to_csv(out_dir / "by_category_lesion.csv")
    by_class = counts.groupby("lesion")[columns].apply(share)
    by_class.to_csv(out_dir / "by_lesion_class.csv")
    per_slide = counts.groupby("slide_id")[columns].sum()
    pct = 100 * per_slide[name] / per_slide["objects"]
    print(share(counts).to_string(), by_category.to_string(), sep="\n\n")
    print(by_class.to_string())
    print(pct.describe(percentiles=[0.5, 0.9]).rename("pct per slide").to_string())


# --------------------------------------------------------------------------
# tile sample
# --------------------------------------------------------------------------


def tile_cores(tiles: pd.DataFrame, config: DictConfig) -> np.ndarray:
    """Level-0 boxes (x0, y0, x1, y1) of the tile parts whose objects are counted."""
    start, end = config.tile_sample.core_px
    xy = tiles[["tile_x", "tile_y"]].to_numpy()
    return np.concatenate([xy + start, xy + end], axis=1)


def in_boxes(points: np.ndarray, boxes: np.ndarray, margin: int = 0) -> np.ndarray:
    inside = np.zeros(len(points), bool)
    for box in boxes:
        low, high = box[:2] - margin, box[2:] + margin
        inside |= ((points >= low) & (points < high)).all(1)
    return inside


def lsp_detr_nuclei(
    slide_id: str, boxes: np.ndarray, margin: int, config: DictConfig
) -> tuple[np.ndarray, np.ndarray]:
    """Centroids and polygons of the LSP-DETR nuclei within `margin` px of the boxes."""
    centroids, polygons = [], []
    for file in slide_files(config.lsp_detr_dir, slide_id):
        table = pq.ParquetFile(file).read(columns=["centroid", "polygon"])
        c = column(table, "centroid", (2,))
        near = in_boxes(c, boxes, margin)
        centroids.append(c[near])
        polygons.append(column(table, "polygon", (NUM_VERTICES, 2))[near])
    return np.concatenate(centroids), np.concatenate(polygons)


# --------------------------------------------------------------------------
# objects and galleries
# --------------------------------------------------------------------------


def polygons_by_file(slide_id: str, config: DictConfig) -> list[np.ndarray]:
    """Polygons of the slide's objects in each parquet file of the batch."""
    files = slide_files(config.batches.cleaned, slide_id)
    tables = [pq.ParquetFile(f).read(columns=["polygon"]) for f in files]
    return [column(t, "polygon", (NUM_VERTICES, 2)) for t in tables]


def batch_polygons(slide_id: str, config: DictConfig) -> np.ndarray:
    """Polygons of the slide's objects, in batch order."""
    return np.concatenate(polygons_by_file(slide_id, config))


def caption(image: np.ndarray, text: str) -> None:
    cv2.putText(image, text, (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 2)


def write_gallery(tiles: list[np.ndarray], path: Path, columns: int = 4) -> None:
    """The RGB tiles (of one size) as a grid with `columns` columns."""
    missing = -len(tiles) % columns
    tiles = tiles + [np.full_like(tiles[0], 255)] * missing
    rows = [np.hstack(tiles[i : i + columns]) for i in range(0, len(tiles), columns)]
    grid = cv2.cvtColor(np.vstack(rows), cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(path), grid, [cv2.IMWRITE_JPEG_QUALITY, 90])
