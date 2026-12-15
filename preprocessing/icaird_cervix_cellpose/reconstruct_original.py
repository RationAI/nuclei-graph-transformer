"""Rebuilds the original iCAIRD cervix Cellpose segmentation from the first clean-up.

The first clean-up changed the segmentation in place but saved every removed row, so the
original is the cleaned batch plus those rows (`first_cleanup` of the config). Nuclei keep
their original order, except objects over 250 µm²: their position was not recorded, so they are
appended to the end of their file.

Writes `batches.original` and its stain features (`features.original`), the inputs of clean.py.

    python -m preprocessing.icaird_cervix_cellpose.reconstruct_original
"""

import json
import shutil
import time
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import hydra
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from omegaconf import DictConfig, OmegaConf
from rationai.mlkit import with_cli_args

from preprocessing.icaird_cervix_cellpose.blood_regions import (
    blood_regions,
    in_regions,
    red_blood_cells,
)
from preprocessing.icaird_cervix_cellpose.common import (
    FEATURES,
    NUM_VERTICES,
    column,
    open_slide,
    save_checked,
    slide_files,
    slide_ids,
    write_checked,
)


BATCH_COLUMNS = ["id", "polygon", "centroid"]


def all_features(slide_id: str, config: DictConfig) -> dict[str, np.ndarray]:
    """The stain features measured after the area filter, then those of the objects over 250 µm²."""
    orig = np.load(Path(config.features.segmented) / f"{slide_id}.npz")
    out = {k: orig[k] for k in [*FEATURES, "file_index"]}
    out["restored"] = np.zeros(len(out["h"]), bool)
    path = Path(config.first_cleanup.restored_features) / f"{slide_id}.npz"
    if path.exists():
        r = np.load(path)
        for k in [*FEATURES, "file_index"]:
            out[k] = np.concatenate([out[k], r[k].astype(out[k].dtype)])
        out["restored"] = np.concatenate([out["restored"], np.ones(len(r["h"]), bool)])
    return out


def regions_of(
    slide_id: str, feats: dict[str, np.ndarray], rbc: np.ndarray, config: DictConfig
) -> np.ndarray | None:
    """The blood regions of run 1 (computed from the features measured after the area filter)."""
    with open_slide(config, slide_id) as slide:
        size = slide.level_dimensions[0]
    regions = blood_regions(feats["centroid"], rbc, size, config.blood_regions)
    return regions if regions.any() else None


def read(directory: str, slide_id: str, schema: pa.Schema) -> dict[str, pa.Table]:
    """The rows of `directory` per file name, cut to the batch columns and cast to the batch schema."""
    out = {}
    for path in slide_files(directory, slide_id):
        table = pq.ParquetFile(path).read(columns=BATCH_COLUMNS)
        if not table.schema.equals(schema, check_metadata=False):
            raise RuntimeError(f"{path}: schema differs from the batch")
        out[path.name] = table.cast(schema)
    return out


def ids_by_position(
    tables: dict[str, pa.Table],
    names: list[str],
    file_index: np.ndarray,
    mask: np.ndarray,
    centroids: np.ndarray,
) -> dict[int, str]:
    """Feature row -> id, pairing the rows of `mask` in each file with that file's rows in order."""
    out = {}
    for name, table in tables.items():
        rows = np.flatnonzero(mask & (file_index == names.index(name)))
        if len(table) != len(rows):
            raise RuntimeError(
                f"{name}: {len(table)} rows, the rule selects {len(rows)}"
            )
        if not np.allclose(column(table, "centroid", (2,)), centroids[rows], atol=0.5):
            raise RuntimeError(f"{name}: centroids differ from the features")
        out |= dict(zip(rows.tolist(), table.column("id").to_pylist(), strict=True))
    if len(out) != mask.sum():
        raise RuntimeError(
            f"{mask.sum()} rows selected, {len(out)} found in the removed files"
        )
    return out


def reconstruct(slide_id: str, config: DictConfig) -> dict:
    first = config.first_cleanup
    files = slide_files(first.sources.batch, slide_id)
    names = [f.name for f in files]
    stats = {"slide_id": slide_id, "objects": 0, "appended": 0, "files": len(files)}
    stats |= dict.fromkeys(first.sources, 0)
    if not files:
        return stats
    schema = pq.ParquetFile(files[0]).schema_arrow
    tables = {k: read(d, slide_id, schema) for k, d in first.sources.items()}
    for k, t in tables.items():
        stats[k] = sum(len(v) for v in t.values())
        if any(n not in names for n in t):
            raise RuntimeError(
                f"{slide_id}: {first.sources[k]} holds a file the batch does not"
            )

    feats = all_features(slide_id, config)
    n_orig = int((~feats["restored"]).sum())
    orig = {
        k: feats[k][:n_orig]
        for k in ("file_index", "centroid", "npx", "r", "g", "b", "h")
    }
    ids = np.full(len(feats["h"]), None, object)

    # kept rows: objects_cleaned
    aligned = np.load(Path(first.cleaned_features) / f"{slide_id}.npz")
    ids[aligned["obj"]] = aligned["id"]
    kept = np.zeros(len(ids), bool)
    kept[aligned["obj"]] = True
    # blood: the rows the blood rule drops, in order
    rbc = red_blood_cells(orig, config.red_blood_cells)
    regions = regions_of(slide_id, orig, rbc, config)
    blood = rbc.copy()
    if regions is not None:
        blood |= in_regions(orig["centroid"], regions, config.blood_regions)
    by_pos = ids_by_position(
        tables["blood"], names, orig["file_index"], blood, orig["centroid"]
    )
    # empty cells: the rows `removed` in the measures, in order
    meas = np.load(Path(first.sources.empty) / "_measures" / f"{slide_id}.npz")
    empty = np.zeros(n_orig, bool)
    empty[meas["obj"][meas["removed"]]] = True
    by_pos_e = ids_by_position(
        tables["empty"], names, orig["file_index"], empty, orig["centroid"]
    )
    if (blood & empty).any() or (kept[:n_orig] & (blood | empty)).any():
        raise RuntimeError(f"{slide_id}: a feature row is assigned twice")
    for row, i in (by_pos | by_pos_e).items():
        ids[row] = i
    # objects over 250 µm²: ids saved by the restore
    if n_orig < len(ids):
        ids[n_orig:] = np.load(Path(first.restored_features) / f"{slide_id}.npz")["id"]
    if any(i is None for i in ids):
        raise RuntimeError(
            f"{slide_id}: {sum(i is None for i in ids)} feature rows have no id"
        )

    pool = pa.concat_tables([t for k in first.sources for t in tables[k].values()])
    index = pd.Index(pool.column("id").to_pylist())
    if not index.is_unique or len(index) != len(ids):
        raise RuntimeError(
            f"{slide_id}: {len(index)} source rows, {len(ids)} feature rows, unique {index.is_unique}"
        )
    take = index.get_indexer(ids.astype(str))
    if (take < 0).any() or len(np.unique(take)) != len(take):
        raise RuntimeError(
            f"{slide_id}: feature ids do not match the source rows one to one"
        )
    table = pool.take(pa.array(take))
    if not np.allclose(column(table, "centroid", (2,)), feats["centroid"], atol=0.5):
        raise RuntimeError(f"{slide_id}: centroids differ from the features")

    # objects over 250 µm² equal the area filter's rows (polygons exactly)
    source = read(first.area_filter, slide_id, schema)
    if source:
        src = pa.concat_tables(source.values())
        appended = table.slice(n_orig)
        if not (
            src.column("id").equals(appended.column("id"))
            and np.array_equal(
                column(src, "polygon", (NUM_VERTICES, 2)),
                column(appended, "polygon", (NUM_VERTICES, 2)),
            )
        ):
            raise RuntimeError(
                f"{slide_id}: objects over 250 µm² differ from {first.area_filter}"
            )

    # per file: its feature rows, then its objects over 250 µm²
    # all_features holds the feature rows, then the objects over 250 µm²: group them by file
    order = np.lexsort((np.arange(len(ids)), feats["restored"], feats["file_index"]))
    table = table.take(pa.array(order))
    file_index = feats["file_index"][order].astype(np.int32)
    out_dir = Path(config.batches.original) / f"slide_id={slide_id}"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = np.zeros(len(order), np.int64)
    for i, name in enumerate(names):
        sel = np.flatnonzero(file_index == i)
        rows[sel] = np.arange(len(sel))
        write_checked(table.take(pa.array(sel)), out_dir / name)

    out = {k: feats[k][order] for k in FEATURES}
    out |= {
        "id": ids[order].astype(str),
        "file_index": file_index,
        "row": rows,
        "appended": feats["restored"][order],
    }
    save_checked(Path(config.features.original) / f"{slide_id}.npz", out)
    stats["objects"] = len(ids)
    stats["appended"] = int(feats["restored"].sum())
    return stats


@with_cli_args(["+preprocessing=icaird_cervix_cellpose"])
@hydra.main(config_path="../../configs", config_name="preprocessing", version_base=None)
def main(config: DictConfig) -> None:
    OmegaConf.resolve(config)
    sources = config.first_cleanup.sources
    original_dir = Path(config.batches.original)
    original_dir.mkdir(exist_ok=True)
    Path(config.features.original).mkdir(exist_ok=True)
    for f in Path(sources.batch).glob("_completed_slides_*.txt"):
        shutil.copy2(f, original_dir / f.name)
    slides = config.slides or slide_ids(sources.batch)
    done_path = original_dir / "_done.txt"
    done = set(done_path.read_text().split()) if done_path.exists() else set()
    todo = [s for s in slides if s not in done]
    slides_csv = original_dir / "_slides.csv"
    rows = []
    with (
        Pool(config.num_workers, maxtasksperchild=20) as pool,
        done_path.open("a") as done_file,
    ):
        results = pool.imap_unordered(partial(reconstruct, config=config), todo)
        for i, row in enumerate(results, 1):
            rows.append(row)
            done_file.write(f"{row['slide_id']}\n")
            done_file.flush()
            if i % 200 == 0:
                print(f"{i}/{len(todo)}", flush=True)
    table = pd.DataFrame(rows)
    if slides_csv.exists():
        table = pd.concat([pd.read_csv(slides_csv), table]).drop_duplicates(
            "slide_id", keep="last"
        )
    table.sort_values("slide_id").to_csv(slides_csv, index=False)
    if config.slides:
        print(table.drop(columns="slide_id").sum().to_string())
        return

    total = int(table.objects.sum())
    objects_from = {k: int(table[k].sum()) for k in sources}
    written = sum(
        pq.ParquetFile(p).metadata.num_rows
        for p in original_dir.glob("slide_id=*/*.parquet")
    )
    area_filter = Path(config.first_cleanup.area_filter) / "_area_filter.json"
    expected = json.loads(area_filter.read_text())["runs"][-1]
    expected = expected["kept"] + expected["removed"]
    summary = {
        "date": time.strftime("%Y-%m-%d %H:%M:%S"),
        "slides": len(table),
        "objects": total,
        "objects_written": written,
        "objects_from": objects_from,
        "appended_objects_over_250um2": int(table.appended.sum()),
        "cellpose_objects_before_any_filter": expected,
        "totals_add_up": total == written == sum(objects_from.values()) == expected,
        "order": (
            "per file: the rows of the stain features (original Cellpose order, objects over 250 µm² "
            "left out), then that file's objects over 250 µm² in the area filter's order"
        ),
        "features": config.features.original,
        "script": "preprocessing.icaird_cervix_cellpose.reconstruct_original",
    }
    (original_dir / "_reconstruction.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    if not summary["totals_add_up"]:
        raise SystemExit("the totals do not add up")


if __name__ == "__main__":
    main()
