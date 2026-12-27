"""Helpers shared by the analyses: code provenance, logging of results and file checksums."""

import hashlib
import os
import subprocess
import sys
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml
from rationai.mlkit.lightning.loggers import MLFlowLogger

from nuclei_graph.mlflow_utils import tag_parent_run


REPO = Path(__file__).resolve().parents[1]
CODE = ("configs", "nuclei_graph", "postprocessing", "xai")
COMMIT_TAGS = ("mlflow.source.git.commit", "code_commit", "git.commit", "git_commit")


def code_commit() -> str:
    """HEAD, with " (dirty)" if the code or its configs differ from it."""

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=REPO, capture_output=True, text=True, check=True
        ).stdout.strip()

    dirty = git("status", "--porcelain", "--", *CODE)
    return f"{git('rev-parse', 'HEAD')}{' (dirty)' if dirty else ''}"


def logged_commit(tags: Mapping[str, str]) -> str:
    """The code commit in a run's tags (older runs use other tag names); "" without one."""
    commit = next((tags[key] for key in COMMIT_TAGS if key in tags), "")
    return commit.split()[0] if commit else ""


@contextmanager
def results_folder(
    logger: MLFlowLogger,
    parent_run: str | None = None,
    tags: Mapping[str, str] | None = None,
) -> Iterator[Path]:
    """A temporary folder whose files are logged to the run, unless the block fails.

    Tags the run with the code commit, its parent and `tags` first.
    """
    tag_parent_run(logger.run_id, parent_run)
    for key, value in {"code_commit": code_commit(), **(tags or {})}.items():
        logger.experiment.set_tag(logger.run_id, key, value)
    with TemporaryDirectory() as tmp:
        yield Path(tmp)
        logger.log_artifacts(tmp)


@contextmanager
def work_folder(path: str | None) -> Iterator[Path]:
    """The folder at `path`, which keeps an interrupted run, or a temporary one."""
    if path is None:
        with TemporaryDirectory() as tmp:
            yield Path(tmp)
    else:
        folder = Path(path)
        folder.mkdir(parents=True, exist_ok=True)
        yield folder


def sha256(path: Path | str) -> str:
    with open(path, "rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def composed_config(*overrides: str) -> dict:
    """The resolved config that `python -m nuclei_graph` has with these overrides.

    Hydra prints it in a process of its own, because the caller has a Hydra config already.
    """
    out = subprocess.run(
        [sys.executable, "-m", "nuclei_graph", *overrides, "--cfg", "job", "--resolve"],
        cwd=REPO,
        env={**os.environ, "PYTHONPATH": str(REPO)},
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return yaml.safe_load(out)
