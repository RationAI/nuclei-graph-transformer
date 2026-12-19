"""Helpers shared by the analyses: code provenance and file checksums."""

import hashlib
import subprocess
from pathlib import Path


REPO = Path(__file__).resolve().parents[1]
CODE = ("configs", "nuclei_graph", "postprocessing", "xai")


def code_commit() -> str:
    """HEAD, with " (dirty)" if the code or its configs differ from it."""

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=REPO, capture_output=True, text=True, check=True
        ).stdout.strip()

    dirty = git("status", "--porcelain", "--", *CODE)
    return f"{git('rev-parse', 'HEAD')}{' (dirty)' if dirty else ''}"


def sha256(path: Path | str) -> str:
    with open(path, "rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()
