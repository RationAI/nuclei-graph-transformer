"""Helpers shared by the analyses: code provenance, file checksums and privacy checks."""

import hashlib
import re
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd


REPO = Path(__file__).resolve().parents[1]


def code_commit(*paths: str, untracked: bool = False) -> str:
    """HEAD, with " (dirty)" if any of `paths` (relative to the repository) has changes."""

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=REPO, capture_output=True, text=True, check=True
        ).stdout.strip()

    files = f"--untracked-files={'all' if untracked else 'no'}"
    dirty = paths and git("status", "--porcelain", files, "--", *paths)
    return f"{git('rev-parse', 'HEAD')}{' (dirty)' if dirty else ''}"


def sha256(path: Path | str) -> str:
    with open(path, "rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def preflight(out: Path, private_ids: list[str]) -> None:
    """Fails if a text file in `out` holds a slide, patient or case id."""
    ids = re.compile(
        r"(?<![\w.,])("
        + "|".join(map(re.escape, sorted(set(private_ids))))
        + r")(?![\w.,])|TP-\d{4}_"
    )
    for path in out.iterdir():
        if path.suffix in {".csv", ".json"}:
            assert ids.search(path.read_text()) is None, f"private id in {path.name}"


def markdown_table(df: pd.DataFrame, floatfmt: str | None = None) -> str:
    def cell(value: object) -> str:
        if floatfmt and isinstance(value, float | np.floating):
            return format(value, floatfmt)
        return str(value)

    rows = [map(str, df.columns), ["---"] * len(df.columns)]
    rows += [map(cell, row) for row in df.itertuples(index=False)]
    return "\n".join("| " + " | ".join(row) + " |" for row in rows)
