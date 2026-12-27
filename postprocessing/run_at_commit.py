"""Runs the workers with the code of an older commit.

Stored predictions are reproduced with the code they were made with: the commit is checked out
in a temporary git worktree, which comes first on the worker's PYTHONPATH.
"""

import json
import os
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from postprocessing.common import REPO


WORKERS = REPO / "postprocessing" / "workers"
THREADS = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


@contextmanager
def worktree(commit: str, path: Path) -> Iterator[Path]:
    """The repository at `commit`, checked out at `path` and removed afterwards."""
    remove = ["git", "worktree", "remove", "--force", str(path)]
    if path.exists():  # left by an interrupted run
        subprocess.run(remove, cwd=REPO, check=False)
    subprocess.run(
        ["git", "worktree", "add", "--detach", str(path), commit],
        cwd=REPO,
        check=True,
        capture_output=True,
    )
    try:
        yield path
    finally:
        subprocess.run(remove, cwd=REPO, check=False)


def end_of_failed_log(
    folder: Path, name: str, codes: list[int], lines: int = 40
) -> str:
    """The last lines that the first failed worker of `run_worker` logged."""
    shard = next(i for i, code in enumerate(codes) if code != 0)
    log = (folder / f"{name}_{shard}.log").read_text(errors="replace")
    end = log.splitlines()[-lines:]
    return "\n".join([f"{name}_{shard}.log, exit code {codes[shard]}:", *end])


def run_worker(
    worker: str,
    commit: str,
    job: dict,
    folder: Path,
    name: str,
    shards: int | None = None,
    threads: int = 1,
) -> None:
    """Runs workers/`worker`.py (configs/worker.yaml) on `job` with the code of `commit`; the job is kept in `folder`.

    With `shards`, as many processes split the job, with `threads` CPU threads each; they log
    to `folder`.
    """
    folder.mkdir(parents=True, exist_ok=True)
    job_path = folder / f"{name}_job.json"
    job_path.write_text(json.dumps(job))
    with worktree(commit, folder / f"code_{commit}_{name}") as code:
        command = [sys.executable, str(WORKERS / f"{worker}.py")]
        command += [f"job='{job_path}'", f"code_root='{code}'"]  # quoted for Hydra
        env = {**os.environ, "PYTHONPATH": str(code)}
        if shards is None:
            subprocess.run(command, cwd=code, env=env, check=True)
            return
        env |= dict.fromkeys(THREADS, str(threads))
        env["TORCHINDUCTOR_COMPILE_THREADS"] = "1"
        processes = []
        for shard in range(shards):
            with open(folder / f"{name}_{shard}.log", "w") as log:
                processes.append(
                    subprocess.Popen(
                        [*command, f"shard={shard}", f"n_shards={shards}"],
                        cwd=code,
                        env=env,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                    )
                )
        codes = [p.wait() for p in processes]
        if any(codes):  # `folder` is often temporary: its logs go with it
            print(end_of_failed_log(folder, name, codes), flush=True)
        assert codes == [0] * shards, f"{name}: exit codes {codes} (logs in {folder})"
