"""The check that outputs hold no private ids, run before they are logged."""

import csv
import gzip
import re
from collections.abc import Iterable
from pathlib import Path

import numpy as np


HEX32 = re.compile(r"(?<![0-9a-f])[0-9a-f]{32}(?![0-9a-f])")
FORBIDDEN = {
    "MMCI slide id": re.compile(r"TP-\d{4}_"),
    "iCAIRD slide id": re.compile(r"IC-CX-\d+"),
    "credentials in a URL": re.compile(r"https?://[^/\s\"']*@"),
}
ID_COLUMN = re.compile(r"(^|_)(slide|patient|case)(_?id)?s?$")


def read_text(path: Path) -> str | None:
    """The text of a CSV or JSON file or the strings of an .npz; None for other files."""
    if path.suffix in {".csv", ".json"}:
        return path.read_text()
    if path.name.endswith(".csv.gz"):
        return gzip.decompress(path.read_bytes()).decode()
    if path.suffix == ".npz":
        with np.load(path) as arrays:
            strings = [a.ravel() for a in arrays.values() if a.dtype.kind in "US"]
            return " ".join(map(str, [*arrays.files, *np.concatenate([[], *strings])]))
    return None


def id_cells(table: str) -> set[str]:
    """The values in the slide, patient and case columns of a CSV table."""
    rows = csv.DictReader(table.splitlines())
    return {v for row in rows for k, v in row.items() if k and ID_COLUMN.search(k)}


def check_private(
    out: Path, private_ids: Iterable[str] = (), run_ids: set[str] | None = None
) -> None:
    """Fails if a CSV, JSON or .npz file in `out` holds a private id or credentials.

    With `run_ids`, every other 32-digit hex id counts as a (PANDA) slide id.
    """
    ids = set(map(str, private_ids))
    # a number can also be a count or part of a decimal: only whole numbers outside lists
    # match, and the id columns of tables
    numbers = {i for i in ids if i.isdigit()}
    number = re.compile(rf"(?<![\w.,])({'|'.join(numbers) or '(?!)'})(?![\w.,])")
    for path in sorted(out.rglob("*")):
        text = read_text(path)
        if text is None:
            continue
        for name, pattern in FORBIDDEN.items():
            assert not pattern.search(text), f"{name} in {path.name}"
        found = number.search(text) or any(i in text for i in ids - numbers)
        if ".csv" in path.suffixes:
            found = found or not numbers.isdisjoint(id_cells(text))
        assert not found, f"private id in {path.name}"
        if run_ids is not None:
            others = set(HEX32.findall(text)) - run_ids
            assert not others, (
                f"{len(others)} unexpected 32-digit hex ids in {path.name}"
            )
