"""Helpers shared by the concept analyses."""

import subprocess
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

from nuclei_graph.xai.activations import Activations
from nuclei_graph.xai.metrics import LinearHead


REPO = Path(__file__).resolve().parents[1]

THESIS_RC = {
    "font.family": "serif",
    "font.serif": ["cmr10"],
    "mathtext.fontset": "cm",
    "axes.formatter.use_mathtext": True,
    "axes.unicode_minus": False,
    "font.size": 8,
    "pdf.fonttype": 42,
}
FIG_W_CM = 16.0


def code_commit(*paths: str) -> tuple[str, bool]:
    """HEAD and whether tracked files have uncommitted changes.

    With `paths` (relative to the repository root), only files under them count.
    """
    repo = Path(__file__).parent
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repo,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    dirty = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=no", "--"]
        + [f":(top){path}" for path in paths],
        cwd=repo,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    return commit, bool(dirty)


def concept_letters(deck_key: str) -> list[tuple[int, str]]:
    """(SAE index, letter) in deck order; the index is used internally only."""
    key = pd.read_csv(deck_key)
    assert key["concept"].is_unique and len(key) == 16
    return list(zip(key["concept"].astype(int), key["letter"].astype(str), strict=True))


def ids_checksum(ids: np.ndarray) -> int:
    """Checksum of a slide's nucleus ids in index order."""
    return zlib.crc32("\n".join(map(str, ids)).encode())


def head_logits(head: LinearHead, activations: Activations) -> np.ndarray:
    return np.concatenate([head(activations.z(rows)) for rows in activations.chunks()])
