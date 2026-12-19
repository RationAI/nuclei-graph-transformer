"""Cleans the iCAIRD cervix Cellpose segmentation.

Removes, slide by slide, from the original objects (`batches.original`):
    1. red blood cells: red objects with almost no hematoxylin;
    2. every other object inside a blood region (see blood_regions.py);
    3. empty cells: large outlines with little hematoxylin, also compared with a ring around them.

Writes the kept nuclei (`batches.cleaned`) and the removed ones with the reason
(`batches.removed`), and logs the counts per slide. Finished slides are skipped
on a rerun; their counts are kept in `batches.removed`/_slides.csv.

    python -m preprocessing.nuclei.icaird_cervix_cellpose.clean
"""

import json
import os
import time
from functools import partial
from multiprocessing import Pool
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import hydra
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from omegaconf import DictConfig, OmegaConf
from openslide import OpenSlide
from rationai.mlkit import autolog, with_cli_args
from rationai.mlkit.lightning.loggers import MLFlowLogger
from scipy.spatial import cKDTree
from skimage.color import rgb2hed

from preprocessing.nuclei.icaird_cervix_cellpose.blood_regions import (
    blood_regions,
    in_regions,
    red_blood_cells,
)
from preprocessing.nuclei.icaird_cervix_cellpose.common import (
    NUM_VERTICES,
    column,
    open_slide,
    slide_files,
    slide_ids,
    write_checked,
)


REASONS = ["red_blood_cell", "in_blood_region", "empty_cell"]


def ring_contrast(
    slide: OpenSlide,
    polys: np.ndarray,
    objs: np.ndarray,
    occupied: np.ndarray,
    rule: DictConfig,
) -> np.ndarray:
    """[h_in, h_ring, ring_px] for each object in `objs` (indices into `polys`).

    `occupied` holds the polygons kept out of every ring: all Cellpose objects of the slide,
    with `polys` first, so that index k of `polys` is index k of `occupied`.
    """
    out = np.full((len(objs), 3), np.nan)
    if not len(objs):
        return out
    outer = np.ones((rule.ring_outer_px, rule.ring_outer_px), np.uint8)
    inner = np.ones((rule.ring_inner_px, rule.ring_inner_px), np.uint8)
    min_ring_px = rule.min_ring_px
    centres = occupied.mean(1)
    tree = cKDTree(centres)
    lo = np.floor(polys[objs].min(1)).astype(int) - rule.pad_px
    hi = np.ceil(polys[objs].max(1)).astype(int) + rule.pad_px
    blocks = np.floor(polys[objs].mean(1) / rule.block_px).astype(int)
    _, group = np.unique(blocks, axis=0, return_inverse=True)
    for g in np.unique(group):
        members = np.flatnonzero(group == g)
        b_lo, b_hi = lo[members].min(0), hi[members].max(0)
        size = b_hi - b_lo
        im = np.asarray(
            slide.read_region(
                tuple(int(v) for v in b_lo), 0, tuple(int(v) for v in size)
            ).convert("RGB")
        )
        hema = rgb2hed(im)[..., 0]
        glass = im.mean(2) > rule.glass
        for n in members:
            k = objs[n]
            p = polys[k]
            (x0, y0), (x1, y1) = lo[n] - b_lo, hi[n] - b_lo
            w, h = hi[n] - lo[n]
            m = np.zeros((h, w), np.uint8)
            cv2.fillPoly(m, [(p - lo[n]).astype(np.int32)], 1)
            occ = np.zeros((h, w), np.uint8)
            near = np.asarray(
                tree.query_ball_point(p.mean(0), max(w, h), p=np.inf), int
            )
            near = near[
                np.all(np.abs(centres[near] - p.mean(0)) < max(w, h), 1) & (near != k)
            ]
            if len(near):
                cv2.fillPoly(
                    occ, [(occupied[j] - lo[n]).astype(np.int32) for j in near], 1
                )
            ring = (
                (cv2.dilate(m, outer) > 0)
                & ~(cv2.dilate(m, inner) > 0)
                & (occ == 0)
                & ~glass[y0:y1, x0:x1]
            )
            if ring.sum() < min_ring_px:
                continue
            H = hema[y0:y1, x0:x1]
            out[n] = [H[m > 0].mean(), H[ring].mean(), ring.sum()]
    return out


def read_original(
    slide_id: str, f: np.lib.npyio.NpzFile, config: DictConfig
) -> tuple[list[Path], list[pa.Table]]:
    """The slide's original files, checked against the features row by row."""
    files = slide_files(config.batches.original, slide_id)
    tables = [pq.ParquetFile(p).read() for p in files]
    fi = f["file_index"]
    if len(fi) and (np.any(np.diff(fi) < 0) or fi.max() >= len(files)):
        raise RuntimeError(f"{slide_id}: features are not grouped by file")
    for i, (path, table) in enumerate(zip(files, tables, strict=True)):
        sel = fi == i
        if len(table) != sel.sum() or not np.array_equal(
            f["row"][sel], np.arange(len(table))
        ):
            raise RuntimeError(f"{path}: {len(table)} rows, features hold {sel.sum()}")
        if not np.array_equal(
            np.asarray(table.column("id").to_pylist(), str), f["id"][sel]
        ):
            raise RuntimeError(f"{path}: ids differ from the features")
        if not np.allclose(
            column(table, "centroid", (2,)), f["centroid"][sel], atol=0.5
        ):
            raise RuntimeError(f"{path}: centroids differ from the features")
    return files, tables


def measure(
    slide_id: str, f: np.lib.npyio.NpzFile, polys: np.ndarray, config: DictConfig
) -> dict[str, np.ndarray]:
    """Steps 1-3 for one slide: blood regions, and the empty-cell candidates with their contrast."""
    rule = config.empty_cells
    rbc = red_blood_cells(f, config.red_blood_cells)
    with open_slide(config, slide_id) as slide:
        size = slide.level_dimensions[0]
    regions = blood_regions(f["centroid"], rbc, size, config.blood_regions)
    inside = in_regions(f["centroid"], regions, config.blood_regions) & ~rbc
    ref = (f["npx"] > 0) & (f["area_um2"] < rule.typical_max_area_um2) & ~rbc
    h_ref = float(np.median(f["h"][ref])) if ref.any() else np.nan
    rel_h = f["h"] / h_ref
    cand = (
        ~(rbc | inside)
        & (f["npx"] > 0)
        & (f["area_um2"] >= rule.min_area_um2)
        & (rel_h < rule.max_relative_h)
    )
    obj = np.flatnonzero(cand)
    with open_slide(config, slide_id) as slide:
        m = ring_contrast(slide, polys, obj, polys, rule)
    contrast = m[:, 0] - m[:, 1]
    return {
        "obj": obj,
        "area_um2": f["area_um2"][obj],
        "rel_h": rel_h[obj].astype(np.float32),
        "h_in": m[:, 0],
        "h_ring": m[:, 1],
        "ring_px": m[:, 2],
        "contrast": contrast,
        # NaN (ring too small) compares False: kept
        "removed": contrast <= rule.max_contrast,
        "h_ref": np.float64(h_ref),
        "rbc": np.flatnonzero(rbc),
        "in_blood_region": np.flatnonzero(inside),
        "regions": regions,
    }


def clean_slide(slide_id: str, config: DictConfig) -> dict:
    removed_dir = Path(config.batches.removed)
    f = np.load(Path(config.features.original) / f"{slide_id}.npz")
    files, tables = read_original(slide_id, f, config)
    n = len(f["id"])
    stats = {
        "slide_id": slide_id,
        "objects": n,
        **dict.fromkeys(REASONS, 0),
        "kept": 0,
        "empty_candidates": 0,
        "empty_candidates_without_ring": 0,
        "blood_region_mm2": 0.0,
    }
    if not files:
        return stats

    store = removed_dir / "_measures" / f"{slide_id}.npz"
    if store.exists():
        meas = dict(np.load(store))
    else:
        polys = (
            np.concatenate(
                [column(t, "polygon", (NUM_VERTICES, 2)) for t in tables]
            ).astype(np.float32)
            if n
            else np.zeros((0, NUM_VERTICES, 2), np.float32)
        )
        meas = measure(slide_id, f, polys, config)
        tmp = store.with_name(f".{store.stem}.tmp.npz")
        np.savez_compressed(tmp, **meas)
        os.replace(tmp, store)

    reason = np.full(n, "", object)
    reason[meas["obj"][meas["removed"]]] = "empty_cell"
    reason[meas["in_blood_region"]] = "in_blood_region"
    reason[meas["rbc"]] = "red_blood_cell"
    rel_h = np.full(n, np.nan, np.float32)
    contrast = np.full(n, np.nan)
    rel_h[meas["obj"]] = meas["rel_h"]
    contrast[meas["obj"]] = meas["contrast"]

    out_dir = Path(config.batches.cleaned) / f"slide_id={slide_id}"
    out_dir.mkdir(parents=True, exist_ok=True)
    for i, (path, table) in enumerate(zip(files, tables, strict=True)):
        sel = np.flatnonzero(f["file_index"] == i)
        drop = reason[sel] != ""
        write_checked(table.filter(pa.array(~drop)), out_dir / path.name)
        out = removed_dir / f"slide_id={slide_id}" / path.name
        if drop.any():
            removed = (
                table.filter(pa.array(drop))
                .append_column("reason", pa.array(reason[sel][drop].astype(str)))
                .append_column("rel_h", pa.array(rel_h[sel][drop]))
                .append_column("contrast", pa.array(contrast[sel][drop]))
            )
            out.parent.mkdir(parents=True, exist_ok=True)
            write_checked(removed, out)
        elif out.exists():
            out.unlink()
    for r in REASONS:
        stats[r] = int((reason == r).sum())
    stats["kept"] = int((reason == "").sum())
    stats["empty_candidates"] = len(meas["obj"])
    stats["empty_candidates_without_ring"] = int(np.isnan(meas["contrast"]).sum())
    stats["blood_region_mm2"] = float(
        meas["regions"].sum()
        * (config.blood_regions.cell_px * config.dataset.mpp / 1000) ** 2
    )
    return stats


def count_rows(directory: Path, by_reason: bool = False) -> int | dict[str, int]:
    files = sorted(directory.glob("slide_id=*/*.parquet"))
    if not by_reason:
        return sum(pq.ParquetFile(p).metadata.num_rows for p in files)
    counts: dict[str, int] = {}
    for p in files:
        for k, v in (
            pd.Series(
                pq.ParquetFile(p).read(columns=["reason"]).column("reason").to_pylist()
            )
            .value_counts()
            .items()
        ):
            counts[k] = counts.get(k, 0) + int(v)
    return counts


def summarise(table: pd.DataFrame, config: DictConfig) -> dict:
    """The rules and counts of the whole clean-up, checked against the files on disk."""
    original = count_rows(Path(config.batches.original))
    kept = count_rows(Path(config.batches.cleaned))
    removed = count_rows(Path(config.batches.removed), by_reason=True)
    totals = {k: int(table[k].sum()) for k in ["objects", *REASONS, "kept"]}
    rules = {
        k: OmegaConf.to_container(config[k])
        for k in ("red_blood_cells", "blood_regions", "empty_cells")
    }
    return {
        "slides": len(table),
        "batches": OmegaConf.to_container(config.batches),
        "features": config.features.original,
        "rules": rules,  # as described in preprocessing/nuclei/icaird_cervix_cellpose/clean.py
        "slides_with_blood_regions": int((table.blood_region_mm2 > 0).sum()),
        "blood_region_mm2": round(float(table.blood_region_mm2.sum()), 2),
        "empty_cell_candidates": int(table.empty_candidates.sum()),
        "empty_cell_candidates_without_ring_kept": int(
            table.empty_candidates_without_ring.sum()
        ),
        "objects": totals["objects"],
        "kept": totals["kept"],
        "removed": {r: totals[r] for r in REASONS},
        "batch_rows_on_disk": kept,
        "removed_rows_on_disk": removed,
        "totals_add_up": (
            totals["objects"] == original
            and kept == totals["kept"]
            and removed == {r: totals[r] for r in REASONS if totals[r]}
            and kept + sum(removed.values()) == original
        ),
    }


@with_cli_args(["+preprocessing=nuclei/icaird_cervix_cellpose", "step=clean"])
@hydra.main(
    config_path="../../../configs", config_name="preprocessing", version_base=None
)
@autolog
def main(config: DictConfig, logger: MLFlowLogger) -> None:
    OmegaConf.resolve(config)
    cleaned_dir, removed_dir = (
        Path(config.batches.cleaned),
        Path(config.batches.removed),
    )
    (removed_dir / "_measures").mkdir(parents=True, exist_ok=True)
    cleaned_dir.mkdir(exist_ok=True)
    slides = config.slides or slide_ids(config.batches.original)
    done_path = removed_dir / "_done.txt"
    done = set(done_path.read_text().split()) if done_path.exists() else set()
    todo = [s for s in slides if s not in done]
    start = time.time()
    rows = []
    with (
        Pool(config.num_workers, maxtasksperchild=20) as pool,
        done_path.open("a") as done_file,
    ):
        results = pool.imap_unordered(partial(clean_slide, config=config), todo)
        for i, row in enumerate(results, 1):
            rows.append(row)
            done_file.write(f"{row['slide_id']}\n")
            done_file.flush()
            if i % 100 == 0:
                print(
                    f"{i}/{len(todo)} slides, {(time.time() - start) / 3600:.2f} h",
                    flush=True,
                )
    slides_csv = removed_dir / "_slides.csv"
    table = pd.DataFrame(rows)
    if slides_csv.exists():
        table = pd.concat([pd.read_csv(slides_csv), table]).drop_duplicates(
            "slide_id", keep="last"
        )
    table = table.sort_values("slide_id")
    table.to_csv(slides_csv, index=False)
    if config.slides:
        print(table.drop(columns="slide_id").sum().to_string())
        return

    summary = summarise(table, config)
    print(json.dumps(summary, indent=1))
    with TemporaryDirectory() as tmp:
        table.to_csv(Path(tmp) / "slides.csv", index=False)
        (Path(tmp) / "cleanup.json").write_text(json.dumps(summary, indent=1))
        logger.log_artifacts(tmp)
    if not summary["totals_add_up"]:
        raise SystemExit("the totals do not add up")


if __name__ == "__main__":
    main()
