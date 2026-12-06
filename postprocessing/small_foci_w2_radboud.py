"""Study small_foci, Wave 2 (PANDA Radboud): data preparation of the A5 arm.

Wave 1's code (`postprocessing.small_foci_radboud`) is kept unchanged (its hashes are checked against
Wave 1's test protocol); Wave 2 adds its stages here and reuses Wave 1's functions.

Stages (``stages``):

``benign_table``
    Training input of A5 (benign-epithelium negatives at a higher loss weight): the benign-epithelium
    nuclei of the train-table slides (train + validation; the validation datasets never load it) with
    their position in the id-sorted nuclei, from the Wave 2 train geometry (vertex rule of the
    Radboud label masks, class 2): on carcinoma slides class 2 without a carcinoma label
    (``y_rule == 0``), on negative slides every class 2 nucleus. Columns ``slide_key`` (a hash of the
    slide id), ``slide_nuclei``, ``index`` and ``key`` (64-bit prefix of the nucleus id) only, as the
    focus table: no slide, patient or case identifier. Logged to MLflow (experiment 37) with the
    commit of this code.
"""

import json
import subprocess
from pathlib import Path

import hydra
import mlflow
import numpy as np
import pandas as pd
from omegaconf import DictConfig, OmegaConf
from rationai.mlkit import with_cli_args
from tqdm import tqdm

from nuclei_graph.data.benign_epithelium import BENIGN_COLUMNS
from nuclei_graph.data.foci import slide_key
from postprocessing.small_foci_radboud import train_table


REPO = Path(__file__).parents[1]
BENIGN_CLASS = (
    2  # vertex-rule class of the label masks: 0 bg, 1 stroma, 2 benign, 3-5 Gleason
)


def code_commit() -> tuple[str, bool]:
    """HEAD of the repository and whether tracked files differ from it."""
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    dirty = subprocess.run(
        ["git", "diff", "--quiet", "HEAD", "--"], cwd=REPO, check=False
    ).returncode
    return head, dirty != 0


def benign_flags(cls: np.ndarray, y_rule: np.ndarray, is_carcinoma: bool) -> np.ndarray:
    """Benign-epithelium negatives of one slide (geometry rows)."""
    benign = cls == BENIGN_CLASS
    return benign & (y_rule == 0) if is_carcinoma else benign


def build_benign_table(config: DictConfig) -> tuple[pd.DataFrame, dict]:
    meta = train_table(config)
    gdir = Path(config.geometry_dirs.train)
    parts = []
    stats = {
        "slides": 0,
        "carcinoma_slides": 0,
        "negative_slides": 0,
        "slides_without_benign_epithelium": 0,
        "nuclei": 0,
        "benign_epithelium_carcinoma_slides": 0,
        "benign_epithelium_negative_slides": 0,
    }
    for row in tqdm(meta.itertuples(), total=len(meta), desc="benign table"):
        check = json.loads((gdir / "checks" / f"{row.slide_id}.json").read_text())
        # vertex rule == annot_label on carcinoma slides; negative slides have no label file
        # (labels 0 by the rule, as the geometry stage)
        expected = 0 if row.is_carcinoma else None
        assert check["label_mismatch"] == expected, f"slide {row.Index}: label check"
        n = pd.read_parquet(
            gdir / "nuclei" / f"{row.slide_id}.parquet",
            columns=["key", "cls", "y_rule"],
        )
        # geometry rows are in id order (nuclei sorted by id), as the training dataset's nuclei
        assert len(n) == row.nuclei_count, f"slide {row.Index}: nuclei count differs"
        assert len(n) == check["nuclei"], f"slide {row.Index}: geometry check differs"
        y_rule = n["y_rule"].to_numpy()
        if not row.is_carcinoma:
            y_rule = np.zeros_like(y_rule)  # labels are 0 on negative slides
        idx = np.flatnonzero(
            benign_flags(n["cls"].to_numpy(), y_rule, bool(row.is_carcinoma))
        )
        stats["slides"] += 1
        stats["nuclei"] += len(n)
        kind = "carcinoma" if row.is_carcinoma else "negative"
        stats[f"{kind}_slides"] += 1
        stats[f"benign_epithelium_{kind}_slides"] += len(idx)
        if len(idx) == 0:
            stats["slides_without_benign_epithelium"] += 1
            continue
        parts.append(
            pd.DataFrame(
                {
                    "slide_key": np.full(len(idx), slide_key(row.slide_id), np.uint64),
                    "slide_nuclei": np.full(len(idx), len(n), np.int32),
                    "index": idx.astype(np.int32),
                    "key": n["key"].to_numpy()[idx],
                }
            )
        )
    table = pd.concat(parts, ignore_index=True)[list(BENIGN_COLUMNS)]
    assert table["slide_key"].nunique() == len(parts), "slide_key collision"
    assert list(table.columns) == list(BENIGN_COLUMNS)
    stats |= {
        "slides_with_benign_epithelium": len(parts),
        "benign_epithelium_nuclei": len(table),
        "benign_class": BENIGN_CLASS,
    }
    return table, stats


def stage_benign_table(config: DictConfig) -> None:
    commit, dirty = code_commit()
    assert not dirty or config.benign_table.allow_dirty, (
        "commit the code before building the table"
    )
    table, stats = build_benign_table(config)
    path = Path(config.benign_table.path)
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(path, index=False)
    stats_path = path.parent / "stats.json"
    stats_path.write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))
    if not config.benign_table.log_mlflow:
        return
    mlflow.set_tracking_uri(config.mlflow_tracking_uri)
    with mlflow.start_run(
        experiment_id=str(config.metadata.experiment_id),
        run_name=str(config.benign_table.run_name),
        tags={"study": "small_foci", "role": "data", "wave": "2"},
    ) as run:
        mlflow.log_params(
            {
                "code_commit": commit,
                "code_dirty": dirty,
                "benign_class": BENIGN_CLASS,
                "geometry_closing_um": int(config.geometry.closing_um),
                "geometry_stride": int(config.geometry.stride),
                "overlap_threshold": float(config.overlap_threshold),
            }
        )
        mlflow.log_metrics(
            {k: v for k, v in stats.items() if isinstance(v, int | float)}
        )
        mlflow.log_artifact(str(path), "benign_table")
        mlflow.log_artifact(str(stats_path), "benign_table")
        mlflow.log_artifact(str(Path(__file__)), "code")
        print(
            f"benign-epithelium table: mlflow-artifacts:/{config.metadata.experiment_id}/"
            f"{run.info.run_id}/artifacts/benign_table/{path.name}"
        )


STAGES = {"benign_table": stage_benign_table}


@with_cli_args(["+postprocessing=small_foci_w2_radboud"])
@hydra.main(config_path="../configs", config_name="postprocessing", version_base=None)
def main(config: DictConfig) -> None:
    OmegaConf.resolve(config)
    for stage in config.stages:
        print(f"== {stage}")
        STAGES[stage](config)


if __name__ == "__main__":
    main()
