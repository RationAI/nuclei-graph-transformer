"""Shared by the clean-up steps of the iCAIRD cervix Cellpose batch."""

import os
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from omegaconf import DictConfig
from openslide import OpenSlide


NUM_VERTICES = 64  # per nucleus polygon
FEATURES = ["area_um2", "h", "e", "r", "g", "b", "npx", "centroid"]


def slide_ids(batch: str) -> list[str]:
    return sorted(
        p.name.removeprefix("slide_id=") for p in Path(batch).glob("slide_id=*")
    )


def slide_files(batch: str, slide_id: str) -> list[Path]:
    return sorted((Path(batch) / f"slide_id={slide_id}").glob("*.parquet"))


def open_slide(config: DictConfig, slide_id: str) -> OpenSlide:
    return OpenSlide(str(Path(config.slides_dir) / f"{slide_id}.tiff"))


def column(table: pa.Table, name: str, shape: tuple[int, ...]) -> np.ndarray:
    """A tensor column as an array (Ray's extension type is read through its storage)."""
    col = table.column(name).combine_chunks()
    if isinstance(col, pa.ExtensionArray):
        col = col.storage
    return np.asarray(col.flatten()).reshape(-1, *shape)


def write_checked(table: pa.Table, path: Path) -> None:
    """Write via a hidden temporary file; check rows, schema and ids before replacing `path`."""
    tmp = path.with_name(f".{path.name}.tmp")
    pq.write_table(table, tmp, compression="snappy")
    back = pq.ParquetFile(tmp)
    ok = back.metadata.num_rows == len(table) and back.schema_arrow.equals(
        table.schema, check_metadata=True
    )
    ok = ok and back.read(columns=["id"]).column("id").equals(table.column("id"))
    if not ok:
        tmp.unlink()
        raise RuntimeError(f"{tmp}: read-back check failed")
    os.replace(tmp, path)


def save_checked(path: Path, arrays: dict[str, np.ndarray]) -> None:
    """`np.savez` via a hidden temporary file, read back and compared before replacing `path`."""
    tmp = path.with_name(f".{path.stem}.tmp.npz")
    np.savez(tmp, **arrays)
    back = np.load(tmp)
    if set(back.files) != set(arrays) or not all(
        np.array_equal(back[k], arrays[k], equal_nan=k != "id") for k in arrays
    ):
        tmp.unlink()
        raise RuntimeError(f"{tmp}: read-back check failed")
    os.replace(tmp, path)
