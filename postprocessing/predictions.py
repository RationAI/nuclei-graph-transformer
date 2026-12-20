"""Loading of the stored inputs shared by the analyses.

These are run configs, slide tables, predictions, labels, nucleus classes and resamples.

Nuclei are identified by (slide, key): the row of their slide in the table sorted by slide id,
and the first 64 bits of their id.
"""

import json
from collections.abc import Sequence
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NamedTuple

import numpy as np
import pandas as pd
import yaml
from mlflow.artifacts import download_artifacts
from mlflow.tracking import MlflowClient
from numpy.typing import NDArray
from omegaconf import DictConfig
from tqdm import tqdm

from nuclei_graph.data.datamodules.base import split_train_val
from nuclei_graph.data.supervision import SPARSE_ONLY_MARKER
from postprocessing.common import sha256


# --- runs ---


def run_config(client: MlflowClient, run_id: str, tmp: Path) -> dict:
    (tmp / run_id).mkdir(parents=True, exist_ok=True)
    path = client.download_artifacts(
        run_id, "configs/config-resolved.yaml", str(tmp / run_id)
    )
    return yaml.safe_load(Path(path).read_text())


def model_config(cfg: dict) -> dict[str, str]:
    """The model settings from a run's resolved config (some runs did not log all as params)."""
    net = cfg["model"]["net"]["config"]
    return {
        "embedding_mode": str(cfg["data"]["dataset"]["embedding_mode"]),
        "context": str(cfg["data"]["context"]),
        "k": str(cfg["data"]["k"]),
        "use_rope": str(net.get("use_rope", True)),  # default of the transformer config
        "attention_variant": str(net.get("attention_variant", "standard")),
    }


def remap(value, config: DictConfig):
    """`value` with the paths of the public cluster's project folder as mounted here (recursively)."""
    remote, local = str(config.remote_project_path), str(config.local_project_path)
    if isinstance(value, str):
        return local + value[len(remote) :] if value.startswith(remote) else value
    if isinstance(value, dict):
        return {k: remap(v, config) for k, v in value.items()}
    if isinstance(value, list):
        return [remap(v, config) for v in value]
    return value


# --- slides ---


def read_slides(uri: str, config: DictConfig) -> pd.DataFrame:
    """A slide table sorted by slide id, with the nuclei paths as mounted here."""
    slides = pd.read_parquet(download_artifacts(uri))
    slides = slides.sort_values("slide_id", ignore_index=True)
    slides["slide_nuclei_path"] = remap(slides["slide_nuclei_path"].tolist(), config)
    return slides


def validation_slides(config: DictConfig, cfgs: list[dict]) -> pd.DataFrame:
    """The validation slides of the training runs with the configs `cfgs` (one split)."""
    keys = ("metadata", "split_size", "split_stratify_col", "split_group_col")
    splits = [{k: c["data"][k] for k in keys} for c in cfgs]
    assert all(s == splits[0] for s in splits), "runs with different validation splits"
    metadata, size, stratify, group = splits[0].values()
    train = pd.read_parquet(download_artifacts(metadata["train"]))
    _, val = split_train_val(train, size, stratify, group)
    val = val.sort_values("slide_id", ignore_index=True)
    val["slide_nuclei_path"] = remap(val["slide_nuclei_path"].tolist(), config)
    return val


def load_slides(uri: str) -> pd.DataFrame:
    slides = pd.read_parquet(download_artifacts(uri))
    if "split" in slides.columns:  # a table of several splits (dry runs without MLflow)
        slides = slides[slides["split"] == "test"]
    return slides[["slide_id", "is_carcinoma"]].sort_values(
        "slide_id", ignore_index=True
    )


# --- nuclei ---


def nucleus_keys(ids: pd.Series) -> NDArray[np.uint64]:
    """The first 16 hex digits (64 bits) of each 64-hex-digit nucleus id."""
    assert (ids.str.len() == 64).all(), "unexpected nucleus id format"
    prefix = "".join(ids.str.slice(0, 16))
    return np.frombuffer(bytes.fromhex(prefix), dtype=">u8").astype(np.uint64)


def load_run(
    run_id: str, slide_ids: list[str], cache_dir: Path, artifact: str
) -> tuple[pd.DataFrame, dict]:
    """(slide, key, p) of the run's test predictions, sorted; cached per run."""
    path, info_path = cache_dir / f"{run_id}.parquet", cache_dir / f"{run_id}.json"
    if path.exists() and info_path.exists():
        return pd.read_parquet(path), json.loads(info_path.read_text())

    cache_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=cache_dir) as tmp:
        local = Path(
            download_artifacts(run_id=run_id, artifact_path=artifact, dst_path=tmp)
        )
        files = {f.stem for f in local.glob("*.parquet")}
        frames = []
        for s, slide_id in enumerate(tqdm(slide_ids, desc=f"reading {run_id[:8]}")):
            if slide_id not in files:
                continue
            d = pd.read_parquet(
                local / f"{slide_id}.parquet", columns=["id", "nuclei_prediction"]
            )
            keys = nucleus_keys(d["id"])
            assert d["id"].is_unique, f"{run_id}: duplicate nucleus ids in {slide_id}"
            assert len(np.unique(keys)) == len(keys), (
                f"64-bit key collision in {slide_id}"
            )
            frames.append(
                pd.DataFrame(
                    {
                        "slide": np.full(len(d), s, np.int16),
                        "key": keys,
                        "p": d["nuclei_prediction"].to_numpy(np.float32),
                    }
                )
            )
    df = pd.concat(frames, ignore_index=True).sort_values(
        ["slide", "key"], ignore_index=True
    )
    info = {
        "prediction_files": len(files),
        "files_outside_test_metadata": len(files - set(slide_ids)),
        "test_slides_without_predictions": len(set(slide_ids) - files),
        "nuclei": len(df),
    }
    df.to_parquet(path, index=False)
    info_path.write_text(json.dumps(info, indent=1))
    return df, info


def load_runs(
    run_ids: Sequence[str], slide_ids: list[str], cache_dir: Path, artifact: str
) -> tuple[pd.DataFrame, NDArray[np.float32], list[dict]]:
    """(slide, key) of the nuclei, the (runs, nuclei) predictions and each run's `load_run` info.

    The runs must hold predictions for the same nuclei.
    """
    keys, probs, infos = None, [], []
    for run_id in run_ids:
        df, info = load_run(run_id, slide_ids, cache_dir, artifact)
        if keys is None:
            keys = df[["slide", "key"]]
        for column in ("slide", "key"):
            assert np.array_equal(df[column].to_numpy(), keys[column].to_numpy()), (
                f"{run_id}: other nuclei than the first run"
            )
        probs.append(df["p"].to_numpy())
        infos.append(info)
        print(f"{run_id[:8]}: {len(df):,} nuclei", flush=True)
    return keys, np.stack(probs), infos


def load_labels(
    slides: pd.DataFrame, supervision_dir: Path, label_column: str
) -> pd.DataFrame:
    """(slide, key, label) of the annotation supervision of the carcinoma test slides."""
    assert not (supervision_dir / SPARSE_ONLY_MARKER).exists(), (
        f"{supervision_dir} holds sparse labels (0 = unlabelled): missing -> 0 does not apply"
    )
    frames = []
    for s, row in enumerate(slides.itertuples()):
        if not row.is_carcinoma:  # every nucleus is 0, whatever the supervision says
            continue
        d = pd.read_parquet(
            supervision_dir / f"{row.slide_id}.parquet", columns=["id", label_column]
        )
        assert set(d[label_column].unique()) <= {0, 1}
        frames.append(
            pd.DataFrame(
                {
                    "slide": np.full(len(d), s, np.int16),
                    "key": nucleus_keys(d["id"]),
                    "label_sup": d[label_column].to_numpy(np.int8),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def label_predictions(
    df: pd.DataFrame, labels: pd.DataFrame, carcinoma: NDArray[np.bool_]
) -> tuple[NDArray[np.int8], int]:
    """Labels of `df`'s nuclei as in the existing evaluation, and a count.

    The count is of nuclei of carcinoma slides without a supervision row (0 by the rule).
    """
    merged = df[["slide", "key"]].merge(
        labels, on=["slide", "key"], how="left", validate="1:1"
    )
    missing = (
        merged["label_sup"].isna().to_numpy() & carcinoma[merged["slide"].to_numpy()]
    )
    return merged["label_sup"].fillna(0).to_numpy(np.int8), int(missing.sum())


def load_ignore(slides: pd.DataFrame, ignore_dir: Path) -> pd.DataFrame:
    """(slide, key, ignore) of the nuclei with ignore_label = 1 in the pipeline's ignore files."""
    frames = []
    for s, row in enumerate(slides.itertuples()):
        path = ignore_dir / f"{row.slide_id}.parquet"
        if not path.exists():
            continue
        d = pd.read_parquet(path)
        assert set(d["ignore_label"].unique()) <= {0, 1}
        d = d[d["ignore_label"] == 1]
        parts = [c for c in ("another_pathology", "exclude") if c in d]
        frames.append(
            pd.DataFrame(
                {
                    "slide": np.full(len(d), s, np.int16),
                    "key": nucleus_keys(d["id"]),
                    "ignore": True,
                    **{c: d[c].to_numpy() for c in parts},
                }
            )
        )
    assert frames, "no ignore files for the test slides"
    return pd.concat(frames, ignore_index=True)


def epithelium_classes(
    config: DictConfig, slides: pd.DataFrame, slide: NDArray, y: NDArray
) -> tuple[NDArray[np.int8], dict]:
    """Vertex-rule class of every nucleus, in the (slide, key) order of the predictions.

    The cache stores each slide's classes in nucleus-id order. Keys are the first 64 bits of the
    hex ids, unique within a slide, so key order is id order.
    """
    e = config.epithelium
    xai_slides = pd.read_parquet(e.slides)
    xai_slides = xai_slides[xai_slides["split"] == "test"].set_index("slide_id")
    assert set(xai_slides.index) == set(slides["slide_id"]), "class cache: other slides"
    assert (
        xai_slides.loc[slides["slide_id"], "is_carcinoma"].to_numpy(bool)
        == slides["is_carcinoma"].to_numpy(bool)
    ).all(), "class cache: is_carcinoma differs"
    per_slide = np.bincount(slide, minlength=len(slides))
    assert (
        xai_slides.loc[slides["slide_id"], "n_nuclei"].to_numpy() == per_slide
    ).all(), "class cache: nuclei per slide differ from the predictions"
    cls = np.concatenate(
        [np.load(Path(e.classes_dir) / f"{s}.npy") for s in slides["slide_id"]]
    ).astype(np.int8)
    assert len(cls) == len(y)
    label_vs_class = {
        "label1_but_class_below_3": int(((y == 1) & (cls < 3)).sum()),
        "label0_but_class_3_to_5": int(((y == 0) & (cls >= 3)).sum()),
    }
    assert not any(label_vs_class.values()), label_vs_class
    return cls, label_vs_class


# --- bootstrap ---


def load_resamples(
    uri: str,
    slide_ids: list[str] | None = None,
    positive: NDArray[np.bool_] | None = None,
    seed: int | None = None,
) -> NDArray[np.float64]:
    """Saved slide multiplicities (resamples, slides), checked to be for these slides and strata."""
    saved = np.load(download_artifacts(uri))
    if slide_ids is not None:
        assert saved["slide_ids"].tolist() == list(slide_ids), "resamples: other slides"
    if positive is not None:
        assert np.array_equal(saved["positive"], positive), "resamples: other strata"
    if seed is not None:
        assert int(saved["seed"]) == seed, "resamples: other seed"
    return saved["multiplicities"].astype(np.float64)


class PatientResamples(NamedTuple):
    """`weights` is (resamples, slides): the multiplicity of each slide's patient."""

    patients: list[str]
    weights: NDArray[np.float64]
    seed: int
    sha256: str


def load_patient_resamples(
    run_id: str, artifact: str, slide_patients: pd.Series
) -> PatientResamples:
    """Saved patient multiplicities, checked to be for the patients of these slides."""
    path = download_artifacts(run_id=run_id, artifact_path=artifact)
    saved = np.load(path)
    patients = [str(p) for p in saved["patients"]]
    assert sorted(patients) == sorted(slide_patients.unique()), (
        "resamples: other patients"
    )
    multiplicities = saved["multiplicities"]
    assert (multiplicities.sum(1) == len(patients)).all()
    column = {p: i for i, p in enumerate(patients)}
    weights = multiplicities[:, slide_patients.map(column).to_numpy()]
    return PatientResamples(
        patients, weights.astype(np.float64), int(saved["seed"]), sha256(path)
    )
