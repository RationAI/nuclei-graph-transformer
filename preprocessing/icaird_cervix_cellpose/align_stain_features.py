"""Stain features of the cleaned iCAIRD cervix segmentation, row for row.

Picks the rows of `features.original` that clean.py kept, by nucleus id, and writes them per
slide to `features.cleaned`, in the order of the cleaned parquet files.

    python -m preprocessing.icaird_cervix_cellpose.align_stain_features
"""

import json
import time
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import hydra
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from omegaconf import DictConfig, OmegaConf
from rationai.mlkit import with_cli_args

from preprocessing.icaird_cervix_cellpose.common import (
    FEATURES,
    column,
    save_checked,
    slide_files,
    slide_ids,
)


def align(slide_id: str, config: DictConfig) -> dict:
    f = np.load(Path(config.features.original) / f"{slide_id}.npz")
    index = pd.Index(f["id"])
    files = slide_files(config.batches.cleaned, slide_id)
    objs, ids, file_index, rows = [], [], [], []
    for i, file in enumerate(files):
        table = pq.ParquetFile(file).read(columns=["id", "centroid"])
        file_ids = np.asarray(table.column("id").to_pylist(), dtype=str)
        obj = index.get_indexer(file_ids)
        if (obj < 0).any() or (len(obj) and not (f["file_index"][obj] == i).all()):
            raise RuntimeError(
                f"{file}: ids that are not original objects of this file"
            )
        if np.any(np.diff(obj) <= 0):
            raise RuntimeError(f"{file}: rows are not in the original order")
        if not np.allclose(
            column(table, "centroid", (2,)), f["centroid"][obj], atol=0.5
        ):
            raise RuntimeError(f"{file}: centroids differ from the features")
        objs.append(obj)
        ids.append(file_ids)
        file_index.append(np.full(len(obj), i, np.int32))
        rows.append(np.arange(len(obj), dtype=np.int64))
    obj = np.concatenate(objs) if objs else np.zeros(0, np.int64)
    out = {k: f[k][obj] for k in FEATURES}
    out |= {
        "id": np.concatenate(ids) if ids else np.zeros(0, str),
        "file_index": np.concatenate(file_index)
        if file_index
        else np.zeros(0, np.int32),
        "row": np.concatenate(rows) if rows else np.zeros(0, np.int64),
        "obj": obj,
        "appended": f["appended"][obj],
    }
    if len(np.unique(out["id"])) != len(obj):
        raise RuntimeError(f"{slide_id}: nucleus ids are not unique")

    save_checked(Path(config.features.cleaned) / f"{slide_id}.npz", out)
    return {"slide_id": slide_id, "objects": len(obj)}


@with_cli_args(["+preprocessing=icaird_cervix_cellpose"])
@hydra.main(config_path="../../configs", config_name="preprocessing", version_base=None)
def main(config: DictConfig) -> None:
    OmegaConf.resolve(config)
    out_dir = Path(config.features.cleaned)
    out_dir.mkdir(parents=True, exist_ok=True)
    slides = config.slides or slide_ids(config.batches.cleaned)
    with Pool(config.num_workers, maxtasksperchild=50) as pool:
        rows = pool.map(partial(align, config=config), slides, chunksize=4)
    summary = {
        "date": time.strftime("%Y-%m-%d %H:%M:%S"),
        "slides": len(rows),
        "objects": sum(r["objects"] for r in rows),
        "order": "batch order: parquet files sorted by name, rows in file order",
        "features": config.features.original,
        "script": "preprocessing.icaird_cervix_cellpose.align_stain_features",
    }
    if not config.slides:
        (out_dir / "_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
