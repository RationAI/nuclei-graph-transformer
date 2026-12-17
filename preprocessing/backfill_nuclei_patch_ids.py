"""Adds `ids.npy` to the nuclei patch folders extracted before nuclei_patches.py wrote it.

The ids of the slide's nuclei are written only when every nucleus file is older than the
patches and the counts match, so that they are the nuclei the patches were cut from. Folders
that fail are left unchanged and listed in `patches_dir`/_ids_backfill_failed.csv; a summary
goes to `patches_dir`/_ids_backfill.json.

    python -m preprocessing.backfill_nuclei_patch_ids patches_dir=<folder> nuclei_dir=<folder>
"""

import json
import os
import time
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import hydra
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from omegaconf import DictConfig
from rationai.mlkit import with_cli_args

from nuclei_graph.data.datasets.nuclei_features import (
    IDS_FILE,
    PATCHES_FILE,
    ROWS_FILE,
)


def backfill(slide_dir: Path, nuclei_root: Path, dry_run: bool) -> dict[str, str]:
    slide = slide_dir.name
    row = {"slide": slide, "status": "", "reason": ""}
    if (slide_dir / IDS_FILE).exists():
        return row | {"status": "skipped", "reason": "ids.npy exists"}
    if not (slide_dir / ROWS_FILE).exists():
        return row | {
            "status": "failed",
            "reason": "no rows.npy (extraction unfinished)",
        }
    nuclei_files = sorted((nuclei_root / slide).glob("*.parquet"))
    if not nuclei_files:
        return row | {
            "status": "failed",
            "reason": f"no nuclei in {nuclei_root / slide}",
        }

    patch_files = [slide_dir / PATCHES_FILE, slide_dir / ROWS_FILE]
    oldest_patch = min(p.stat().st_mtime for p in patch_files if p.exists())
    newest_nuclei = max(p.stat().st_mtime for p in nuclei_files)
    if newest_nuclei >= oldest_patch:
        return row | {"status": "failed", "reason": "nuclei newer than the patches"}

    ids = np.sort(
        np.concatenate(
            [
                pq.read_table(p, columns=["id"]).column("id").to_numpy()
                for p in nuclei_files
            ]
        ).astype(str)
    )
    n_rows = len(np.load(slide_dir / ROWS_FILE, mmap_mode="r"))
    if len(ids) != n_rows:
        return row | {
            "status": "failed",
            "reason": f"{len(ids)} nuclei, rows.npy has {n_rows}",
        }
    if len(np.unique(ids)) != len(ids):
        return row | {"status": "failed", "reason": "duplicate nuclei ids"}
    if dry_run:
        return row | {"status": "would_write"}

    tmp = slide_dir / f".{IDS_FILE}.tmp"
    with open(tmp, "wb") as f:
        np.save(f, ids)
    if not np.array_equal(np.load(tmp), ids):
        tmp.unlink()
        return row | {"status": "failed", "reason": "read-back check failed"}
    os.replace(tmp, slide_dir / IDS_FILE)
    return row | {"status": "written"}


@with_cli_args(["+preprocessing=backfill_nuclei_patch_ids"])
@hydra.main(config_path="../configs", config_name="preprocessing", version_base=None)
def main(config: DictConfig) -> None:
    patches_dir, nuclei_dir = Path(config.patches_dir), Path(config.nuclei_dir)
    slide_dirs = sorted(p for p in patches_dir.glob("slide_id=*") if p.is_dir())
    run = partial(backfill, nuclei_root=nuclei_dir, dry_run=config.dry_run)
    with Pool(config.num_workers) as pool:
        table = pd.DataFrame(pool.map(run, slide_dirs, chunksize=8))
    counts = {k: int(v) for k, v in table.status.value_counts().items()}
    failed = table[table.status == "failed"]
    print(json.dumps(counts, indent=1), failed.to_string(index=False), sep="\n")
    if config.dry_run:
        return
    failed.to_csv(patches_dir / "_ids_backfill_failed.csv", index=False)
    summary = {
        "date": time.strftime("%Y-%m-%d %H:%M:%S"),
        "patches": str(patches_dir),
        "nuclei": str(nuclei_dir),
        "folders": len(table),
        **counts,
        "script": "preprocessing.backfill_nuclei_patch_ids",
    }
    path = patches_dir / "_ids_backfill.json"
    previous = json.loads(path.read_text())["runs"] if path.exists() else []
    path.write_text(json.dumps({"runs": [*previous, summary]}, indent=1))


if __name__ == "__main__":
    main()
