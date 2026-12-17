# ruff: noqa: RUF002  (mathematical symbols in text are intended)
"""Which input suits which nuclei, by dominating concept (PANDA Radboud test).

The groups of `postprocessing.context_concepts` (whose counts must be reproduced) applied to the
shape, texture and position-only models of `postprocessing.results_sources`. Compares the mean
log-loss of the seed-mean probability between inputs, with intervals from the shared slide resamples.

Writes `groups.csv`, `replicates.npz`, `checks.json` and the group of every nucleus
(`dominant_group.npy`) to `out_dir`, without slide ids.

    python -m postprocessing.sources_concepts
"""

import json
import subprocess
from pathlib import Path

import hydra
import numpy as np
import pandas as pd
from omegaconf import DictConfig, OmegaConf
from rationai.mlkit import autolog, with_cli_args
from rationai.mlkit.lightning.loggers import MLFlowLogger

from nuclei_graph.mlflow_utils import tag_parent_run
from postprocessing.context_concepts import group_table, load_grouped
from postprocessing.results_context import REPO


SOURCES = (
    "postprocessing/sources_concepts.py",
    "postprocessing/context_concepts.py",
    "postprocessing/bootstrap_sources.py",
    "configs/postprocessing/sources_concepts.yaml",
    "configs/postprocessing/context_concepts.yaml",
    "configs/postprocessing/results_context.yaml",
    "configs/postprocessing/results_sources.yaml",
)


def code_commit() -> str:
    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=REPO, capture_output=True, text=True, check=True
        ).stdout.strip()

    dirty = git("status", "--porcelain", "--untracked-files=no", "--", *SOURCES)
    return f"{git('rev-parse', 'HEAD')}{' (dirty)' if dirty else ''}"


def check_runs(config: DictConfig) -> None:
    """The evaluation runs are those of tab:res-sources."""
    reference = OmegaConf.load(REPO / config.sources_config).configurations
    for name in config.configurations_used:
        runs = list(config.configurations[name].eval_runs)
        assert runs == list(reference[name].eval_runs), f"{name}: runs differ"
        assert len(runs) == 3, f"{name}: {len(runs)} seeds"


def check_reference_groups(config: DictConfig, table: pd.DataFrame) -> dict:
    """Per-group nucleus and carcinoma counts identical to the context-concepts run."""
    reference = pd.read_csv(config.reference_groups)
    cols = ["group", "n_nuclei", "n_carcinoma"]
    assert table["group"].tolist() == reference["group"].tolist(), "groups differ"
    assert table[cols].equals(reference[cols]), "group counts differ from the reference"
    return {
        "reference_run": config.reference_run,
        "reference_groups": str(config.reference_groups),
        "group_counts_identical": True,
    }


def compute(config: DictConfig) -> tuple[Path, dict]:
    out = Path(config.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    check_runs(config)
    data = load_grouped(config)
    table, diff_reps, checks = group_table(config, data)
    checks["grouping"] = check_reference_groups(config, table)
    assert checks["resamples"]["replicate_group_cells_without_nuclei"] == 0, (
        "a group is empty in some resample"
    )
    checks["configurations"] = {
        n: list(config.configurations[n].eval_runs) for n in config.configurations_used
    }

    table.to_csv(out / "groups.csv", index=False)
    np.savez_compressed(out / "replicates.npz", **diff_reps)  # type: ignore[arg-type]
    np.save(out / "dominant_group.npy", data["group"])
    (out / "checks.json").write_text(json.dumps(checks, indent=1, default=str))
    return out, checks


@with_cli_args(["+postprocessing=sources_concepts"])
@hydra.main(config_path="../configs", config_name="postprocessing", version_base=None)
@autolog
def main(config: DictConfig, logger: MLFlowLogger) -> None:
    tag_parent_run(logger.run_id, config.parent_run_id)
    client = logger.experiment
    client.set_tag(logger.run_id, "code_commit", code_commit())
    for key, value in config.links.items():
        client.set_tag(logger.run_id, key, value)
    out, _ = compute(config)
    table = pd.read_csv(out / "groups.csv")
    metrics = {}
    for r in table.to_dict("records"):
        g = r["group"]
        metrics[f"{g}/n_nuclei"] = float(r["n_nuclei"])
        metrics[f"{g}/carcinoma_share"] = float(r["carcinoma_share"])
        for n in config.configurations_used:
            metrics[f"{g}/log_loss_{n}"] = r[f"log_loss_{n}"]
        for d in config.differences:
            for suffix in ("", "_ci_lo", "_ci_hi", "_p"):
                metrics[f"{g}/{d.name}{suffix}"] = r[f"{d.name}{suffix}"]
    logger.log_metrics(metrics)
    for name in ("groups.csv", "checks.json", "replicates.npz"):
        logger.log_artifact(str(out / name))
    for source in SOURCES:
        logger.log_artifact(str(REPO / source), "code")
    (out / "config-resolved.yaml").write_text(OmegaConf.to_yaml(config, resolve=True))
    logger.log_artifact(str(out / "config-resolved.yaml"), "code")


if __name__ == "__main__":
    main()
