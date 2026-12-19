"""Final representations of the context and source models, for the linear probes.

For every model of `model_set`, writes the output of `net.final_norm` for a fixed random sample of
the validation nuclei (on which the probes are fitted) and for every test nucleus. Each model runs
with the code and config of its evaluation run (`nucleus_inference_at_commit.py`).

Stages: prepare (checkpoints and configs from MLflow), sample (slide tables and validation
sample), test_rows (test nuclei), extract (finished outputs are kept), check (the new test
probabilities against the stored ones).

    python -m postprocessing.concepts.context_probes_extract model_set=context
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import hydra
import mlflow
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml
from mlflow.tracking import MlflowClient
from omegaconf import DictConfig, OmegaConf
from rationai.mlkit import with_cli_args

from postprocessing.common import REPO
from postprocessing.comparisons.bootstrap_sources import (
    exact_metrics,
    label_predictions,
    load_labels,
    load_run,
    nucleus_keys,
)


def table_path(config: DictConfig, name: str) -> Path:
    """<name>.csv of the context set, <name>_<set>.csv of the others."""
    suffix = "" if config.model_set == "context" else f"_{config.model_set}"
    return Path(config.work_dir) / f"{name}{suffix}.csv"


def models(config: DictConfig) -> DictConfig:
    return config.model_sets[config.model_set]


# --------------------------------------------------------------------------
# prepare
# --------------------------------------------------------------------------


def remap(obj, old: str, new: str):
    """`obj` with the prefix `old` of every string in it replaced by `new`."""
    if isinstance(obj, dict):
        return {k: remap(v, old, new) for k, v in obj.items()}
    if isinstance(obj, list):
        return [remap(v, old, new) for v in obj]
    if isinstance(obj, str) and obj.startswith(old):
        return new + obj[len(old) :]
    return obj


def with_context(cfg: dict, context: str) -> dict:
    """The config with the data and net attention context set to `context`."""
    cfg = json.loads(json.dumps(cfg))
    cfg["data"]["context"] = context
    cfg["model"]["net"]["config"]["context"] = context
    return cfg


def prepare(config: DictConfig) -> None:
    client = MlflowClient()
    rows = []
    for model in models(config):
        eval_run = model.eval_run
        from_training = model.get("training_config", False)
        out = Path(config.work_dir) / "models" / eval_run
        out.mkdir(parents=True, exist_ok=True)
        run = client.get_run(eval_run)
        train_run = run.data.tags["mlflow.parentRunId"]
        cfg_run = train_run if from_training else eval_run
        cfg_path = mlflow.artifacts.download_artifacts(
            run_id=cfg_run,
            artifact_path="configs/config-resolved.yaml",
            dst_path=str(out),
        )
        cfg = yaml.safe_load(Path(cfg_path).read_text())
        if from_training:
            artifact = model.checkpoint
        else:
            uri = cfg["checkpoint"]
            prefix = f"{config.checkpoint_artifacts}/{train_run}/artifacts/"
            assert uri.startswith(prefix), uri
            artifact = uri[len(prefix) :]
        ckpt = out / "checkpoint.ckpt"
        if not ckpt.exists():
            path = mlflow.artifacts.download_artifacts(
                run_id=train_run,
                artifact_path=artifact,
                dst_path=str(out / "_download"),
            )
            Path(path).rename(ckpt)
        (out / "config.yaml").write_text(
            yaml.safe_dump(
                remap(cfg, config.remote_project_path, config.local_project_path)
            )
        )
        rows.append(
            {
                "configuration": model.configuration,
                "seed": model.seed,
                "eval_run": eval_run,
                "training_run": train_run,
                "commit": model.commit,
                "config_source": "training" if from_training else "evaluation",
                "checkpoint_artifact": artifact,
                "data_context": cfg["data"]["context"],
                "net_context": cfg["model"]["net"]["config"].get("context"),
                "k": cfg["data"]["k"],
                "block_size": cfg["data"]["block_size"],
                "attention_variant": cfg["model"]["net"]["config"].get(
                    "attention_variant"
                ),
                "use_rope": cfg["model"]["net"]["config"].get("use_rope"),
                "embedding_mode": cfg["data"]["dataset"].get("embedding_mode"),
                "patch_size": cfg["data"]["dataset"].get("patch_size"),
            }
        )
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(table_path(config, "models"), index=False)


# --------------------------------------------------------------------------
# nuclei
# --------------------------------------------------------------------------


def slide_tables(config: DictConfig) -> dict[str, pd.DataFrame]:
    slides = pd.read_parquet(Path(config.xai_dir) / "slides.parquet")
    slides["slide_nuclei_path"] = slides["slide_nuclei_path"].str.replace(
        config.remote_project_path, config.local_project_path, regex=False
    )
    return {
        split: slides[slides["split"] == split].sort_values(
            "slide_id", ignore_index=True
        )
        for split in config.splits
    }


def index_path(config: DictConfig, split: str) -> Path:
    return Path(config.xai_dir) / "activations" / split / "index.parquet"


def index_length(config: DictConfig, split: str) -> int:
    return pq.ParquetFile(index_path(config, split)).metadata.num_rows


def index_rows(
    config: DictConfig, split: str, part: pd.DataFrame, rows: np.ndarray
) -> pd.DataFrame:
    """(slide, key, xai_row) of the XAI index rows `rows`, sorted by (slide, key)."""
    index = pd.read_parquet(
        index_path(config, split), columns=["slide_id", "nucleus_id"]
    )
    chosen = index.iloc[rows]
    code = pd.Categorical(
        chosen["slide_id"].astype(str), categories=part["slide_id"]
    ).codes
    assert (code >= 0).all()
    df = pd.DataFrame(
        {
            "slide": code.astype(np.int16),
            "key": nucleus_keys(chosen["nucleus_id"]),
            "xai_row": rows,
        }
    ).sort_values(["slide", "key"], ignore_index=True)
    assert not df.duplicated(["slide", "key"]).any()
    return df


def validation_sample_check(df: pd.DataFrame, max_slide_share: float) -> dict:
    per_slide = df["slide"].value_counts()
    share = float(per_slide.max() / len(df))
    assert share <= max_slide_share, f"a slide holds {share:.2%} of the sample"
    return {
        "sampled": len(df),
        "slides_in_sample": len(per_slide),
        "max_slide_share": share,
    }


def sample(config: DictConfig) -> None:
    """Slide tables per split (sorted by slide id) and the random validation nuclei."""
    work_dir, settings = Path(config.work_dir), config.validation_sample
    tables = slide_tables(config)
    for split, part in tables.items():
        part.to_parquet(work_dir / f"slides_{split}.parquet", index=False)
    rng = np.random.default_rng(settings.seed)
    n_index = index_length(config, "validation")
    rows = np.sort(rng.choice(n_index, size=min(settings.size, n_index), replace=False))
    df = index_rows(config, "validation", tables["validation"], rows)
    info = {
        "seed": settings.seed,
        "validation": {
            "slides": len(tables["validation"]),
            "nuclei": n_index,
            **validation_sample_check(df, settings.max_slide_share),
        },
    }
    path = work_dir / config.splits.validation.rows
    if path.exists():  # an existing sample must be this draw
        old = pd.read_parquet(path)
        assert old.equals(df), "the existing validation sample is not this draw"
    else:
        df.to_parquet(path, index=False)
    (work_dir / "sample.json").write_text(json.dumps(info, indent=1))
    print(info)


def test_rows(config: DictConfig) -> None:
    """Every test nucleus of the XAI index, sorted by (slide, key)."""
    work_dir = Path(config.work_dir)
    part = slide_tables(config)["test"]
    assert part.equals(pd.read_parquet(work_dir / "slides_test.parquet"))
    df = index_rows(config, "test", part, np.arange(index_length(config, "test")))
    df.to_parquet(work_dir / config.splits.test.rows, index=False)
    print({"test": {"slides": len(part), "nuclei": len(df)}})


# --------------------------------------------------------------------------
# inference at a commit
# --------------------------------------------------------------------------


def run_job(work_dir: Path, commit: str, job: dict, name: str) -> None:
    """Runs nucleus_inference_at_commit on `job` in a git worktree of `commit`."""
    job_path = work_dir / "jobs" / f"{name}.json"
    job_path.parent.mkdir(parents=True, exist_ok=True)
    job_path.write_text(json.dumps(job))
    worktree = work_dir / "code" / f"code_{commit}_{name}"
    if worktree.exists():
        subprocess.run(
            ["git", "worktree", "remove", "--force", str(worktree)],
            cwd=REPO,
            check=False,
        )
    worktree.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["git", "worktree", "add", "--detach", str(worktree), commit],
        cwd=REPO,
        check=True,
        capture_output=True,
    )
    try:
        subprocess.run(
            [
                sys.executable,
                str(REPO / "postprocessing/workers/nucleus_inference_at_commit.py"),
                "--job",
                str(job_path),
                "--code-root",
                str(worktree),
            ],
            cwd=worktree,
            env={**os.environ, "PYTHONPATH": str(worktree)},
            check=True,
        )
    finally:
        subprocess.run(
            ["git", "worktree", "remove", "--force", str(worktree)],
            cwd=REPO,
            check=False,
        )


def compare(stored: pd.DataFrame, new: pd.DataFrame, y: np.ndarray) -> dict:
    m = stored.merge(
        new, on=["slide", "key"], suffixes=("_stored", "_new"), validate="1:1"
    )
    assert len(m) == len(stored) == len(new), "different nuclei"
    d = np.abs(m["p_stored"].to_numpy(np.float64) - m["p_new"].to_numpy(np.float64))
    stored_m = exact_metrics(y, m["p_stored"].to_numpy())
    new_m = exact_metrics(y, m["p_new"].to_numpy())
    return {
        "nuclei": len(m),
        "max_abs_p_diff": float(d.max()),
        "mean_abs_p_diff": float(d.mean()),
        "p99_abs_p_diff": float(np.quantile(d, 0.99)),
        "pearson_p": float(np.corrcoef(m["p_stored"], m["p_new"])[0, 1]),
        **{f"{k}_stored": v for k, v in stored_m.items()},
        **{f"{k}_repredicted": v for k, v in new_m.items()},
    }


def stored_on(
    config: DictConfig, slides: pd.DataFrame, eval_run: str
) -> tuple[pd.DataFrame, np.ndarray]:
    """The stored predictions of `eval_run` on `slides` (slide = row in `slides`), labels."""
    test = slide_tables(config)["test"]
    # the cached aligned predictions; downloaded if not cached yet
    stored, _ = load_run(
        eval_run,
        test["slide_id"].tolist(),
        Path(config.predictions_cache_dir),
        config.predictions_artifact,
    )
    position = {s: i for i, s in enumerate(slides["slide_id"])}
    stored["slide"] = test["slide_id"].to_numpy()[stored["slide"].to_numpy()]
    stored = stored[stored["slide"].isin(position)]
    stored["slide"] = stored["slide"].map(position).astype(np.int16)
    stored = stored.sort_values(["slide", "key"], ignore_index=True)
    labels = load_labels(
        slides[["slide_id", "is_carcinoma"]],
        Path(config.supervision_dir),
        config.label_column,
    )
    y, _ = label_predictions(stored, labels, slides["is_carcinoma"].to_numpy(bool))
    return stored, y


def extract(config: DictConfig) -> None:
    work_dir = Path(config.work_dir)
    for model in models(config):
        if config.only and model.configuration not in config.only:
            continue
        model_dir = work_dir / "models" / model.eval_run
        config_path = model_dir / "config.yaml"
        if "context" in model:
            cfg = yaml.safe_load(config_path.read_text())
            config_path = model_dir / "config_extract.yaml"
            config_path.write_text(yaml.safe_dump(with_context(cfg, model.context)))
        for split, files in config.splits.items():
            out = work_dir / "outputs" / f"{model.eval_run}_{files.output}.parquet"
            h_out = out.with_name(f"{out.stem}_h.npy")
            name = f"{model.configuration}{model.seed}_{files.output}"
            if out.exists() and h_out.exists() and h_out.with_suffix(".json").exists():
                print(f"{name}: done, skipped", flush=True)
                continue
            run_job(
                work_dir,
                model.commit,
                {
                    "slides": str(work_dir / f"slides_{split}.parquet"),
                    "runs": [
                        {
                            "checkpoint": str(model_dir / "checkpoint.ckpt"),
                            "config": str(config_path),
                        }
                    ],
                    "outputs": [str(out)],
                    "h_sample": str(work_dir / files.rows),
                    "h_outputs": [str(h_out)],
                    "device": config.device,
                },
                name,
            )


def check(config: DictConfig) -> None:
    work_dir = Path(config.work_dir)
    slides = pd.read_parquet(work_dir / "slides_test.parquet")
    rows = []
    for model in models(config):
        prefix = work_dir / "outputs" / model.eval_run
        out = Path(f"{prefix}_{config.splits.test.output}.parquet")
        if not out.exists():
            continue
        stored, y = stored_on(config, slides, model.eval_run)
        h_info = {
            files.output: json.loads(
                Path(f"{prefix}_{files.output}_h.json").read_text()
            )
            for files in config.splits.values()
        }
        rows.append(
            {
                "configuration": model.configuration,
                "seed": model.seed,
                "eval_run": model.eval_run,
                "commit": model.commit,
                "context_used": model.get("context", "as evaluation config"),
                **compare(stored, pd.read_parquet(out), y),
                **{
                    f"class_head_max_abs_diff_{t}": info["class_head_max_abs_diff"]
                    for t, info in h_info.items()
                },
                **{f"h_rows_{t}": info["rows"] for t, info in h_info.items()},
            }
        )
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(table_path(config, "check"), index=False)


STAGES = {
    "prepare": prepare,
    "sample": sample,
    "test_rows": test_rows,
    "extract": extract,
    "check": check,
}


@with_cli_args(["+postprocessing=concepts/context_probes_extract"])
@hydra.main(
    config_path="../../configs", config_name="postprocessing", version_base=None
)
def main(config: DictConfig) -> None:
    OmegaConf.resolve(config)
    mlflow.set_tracking_uri(config.logger.tracking_uri)
    Path(config.work_dir).mkdir(parents=True, exist_ok=True)
    for stage in config.stages:
        print(f"== {stage}", flush=True)
        STAGES[stage](config)


if __name__ == "__main__":
    main()
