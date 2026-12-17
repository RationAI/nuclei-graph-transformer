"""How often Cellpose outlines a whole cell instead of its nucleus, on a random sample of tiles.

Classes the objects of the sampled tiles by the LSP-DETR nuclei (a reference only) whose
centroid lies inside the outline: `nucleus` (the largest has at least `match_ratio` of the
object's area), `whole_cell_with_nucleus` (all are smaller) or `no_lsp` (none). The empty cells
removed by clean.py are classed too, but do not count as whole cells of the batch.

Writes objects.parquet and the shares overall, by diagnosis and lesion, and by slide.

    python -m preprocessing.icaird_cervix_cellpose.checks.whole_cells
"""

from functools import partial
from multiprocessing import Pool
from pathlib import Path

import hydra
import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq
from matplotlib.path import Path as Outline
from omegaconf import DictConfig, OmegaConf
from rationai.mlkit import with_cli_args
from scipy.spatial import cKDTree

from preprocessing.icaird_cervix_cellpose.checks.common import (
    LESIONS,
    batch_polygons,
    in_boxes,
    lesion_codes,
    lesion_polygons,
    lsp_detr_nuclei,
    slide_categories,
    tile_cores,
)
from preprocessing.icaird_cervix_cellpose.common import (
    NUM_VERTICES,
    column,
    slide_files,
)
from preprocessing.icaird_cervix_cellpose.stain_features import areas_um2


LSP_DETR_MARGIN = 200  # level-0 px around the tile cores


def removed_empty_cells(
    slide_id: str, config: DictConfig
) -> tuple[np.ndarray, np.ndarray]:
    """Ids and polygons of the empty cells that clean.py removed."""
    ids, polygons = [np.zeros(0, str)], [np.zeros((0, NUM_VERTICES, 2), np.float32)]
    for file in slide_files(config.batches.removed, slide_id):
        table = pq.ParquetFile(file).read(columns=["id", "polygon", "reason"])
        table = table.filter(pc.equal(table.column("reason"), "empty_cell"))
        ids.append(np.asarray(table.column("id").to_pylist(), str))
        polygons.append(column(table, "polygon", (NUM_VERTICES, 2)))
    return np.concatenate(ids), np.concatenate(polygons)


def objects(slide_id: str, config: DictConfig) -> tuple[pd.DataFrame, np.ndarray]:
    """The objects of the slide after the blood steps of clean.py, and their polygons."""
    original = np.load(Path(config.features.original) / f"{slide_id}.npz")
    kept = np.load(Path(config.features.cleaned) / f"{slide_id}.npz")["obj"]
    ids, removed_polygons = removed_empty_cells(slide_id, config)
    removed = pd.Index(original["id"]).get_indexer(ids)
    if (removed < 0).any():
        raise RuntimeError(f"{slide_id}: removed cells that are not original objects")
    obj = np.concatenate([kept, removed])
    table = pd.DataFrame(
        {
            "obj": obj,
            "area": original["area_um2"][obj],
            "cx": original["centroid"][obj, 0],
            "cy": original["centroid"][obj, 1],
            "empty_removed": np.arange(len(obj)) >= len(kept),
        }
    )
    polygons = np.concatenate([batch_polygons(slide_id, config), removed_polygons])
    return table, polygons


def class_objects(sample: tuple[str, pd.DataFrame], config: DictConfig) -> pd.DataFrame:
    """The objects in the slide's tiles with their class and lesion."""
    slide_id, tiles = sample
    table, polygons = objects(slide_id, config)
    boxes = tile_cores(tiles, config)
    inside = in_boxes(table[["cx", "cy"]].to_numpy(), boxes)
    table, polygons = table[inside].reset_index(drop=True), polygons[inside]
    areas = areas_um2(polygons, 1.0)  # px²

    centres, lsp_polygons = lsp_detr_nuclei(slide_id, boxes, LSP_DETR_MARGIN, config)
    lsp_areas = areas_um2(lsp_polygons, 1.0)
    tree = cKDTree(centres)
    classes, hits = [], []
    for polygon, area in zip(polygons, areas, strict=True):
        centre = polygon.mean(0)
        radius = np.linalg.norm(polygon - centre, axis=1).max()
        near = np.asarray(tree.query_ball_point(centre, radius), int)
        if len(near):
            near = near[Outline(polygon).contains_points(centres[near])]
        hits.append(len(near))
        if not len(near):
            classes.append("no_lsp")
        elif lsp_areas[near].max() >= config.whole_cells.match_ratio * area:
            classes.append("nucleus")
        else:
            classes.append("whole_cell_with_nucleus")

    codes = lesion_codes(
        table[["cx", "cy"]].to_numpy(float), lesion_polygons(slide_id, config)
    )
    return table.drop(columns=["cx", "cy"]).assign(
        slide_id=slide_id,
        cat=classes,
        n_lsp=hits,
        lesion=np.asarray(LESIONS, object)[codes],
    )


def share(g: pd.DataFrame) -> pd.Series:
    return pd.Series(
        {
            "objects": len(g),
            "slides": g.slide_id.nunique(),
            "whole_cells_with_nucleus": int(g.whole_cell.sum()),
            "pct": 100 * g.whole_cell.mean(),
        }
    )


@with_cli_args(["+preprocessing=icaird_cervix_cellpose_checks"])
@hydra.main(
    config_path="../../../configs", config_name="preprocessing", version_base=None
)
def main(config: DictConfig) -> None:
    OmegaConf.resolve(config)
    out_dir = Path(config.whole_cells.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tiles = pd.read_csv(config.tile_sample.tiles_csv)
    if config.slides:
        tiles = tiles[tiles.slide_id.isin(config.slides)]
    samples = list(tiles.groupby("slide_id"))
    with Pool(config.num_workers) as pool:
        table = pd.concat(
            pool.map(partial(class_objects, config=config), samples, chunksize=2),
            ignore_index=True,
        )
    table["category"] = table.slide_id.map(slide_categories(config))
    table.to_parquet(out_dir / "objects.parquet")

    table["whole_cell"] = (
        table["cat"] == "whole_cell_with_nucleus"
    ) & ~table.empty_removed
    table["inside_lesion"] = table.lesion != "outside"
    overall = share(table).to_frame("all").T
    overall.to_csv(out_dir / "whole_cells_overall.csv")
    by_lesion = table.groupby(["category", "inside_lesion"])[list(table)].apply(share)
    by_lesion.to_csv(out_dir / "whole_cells_by_category_lesion.csv")
    by_slide = table.groupby(["slide_id", "category"])[list(table)].apply(share)
    by_slide.drop(columns="slides").to_csv(out_dir / "whole_cells_by_slide.csv")
    print(overall.to_string())
    print(table[table.empty_removed]["cat"].value_counts().to_string())


if __name__ == "__main__":
    main()
