"""Helpers shared by the concept analyses."""

import zlib

import numpy as np
import pandas as pd
from omegaconf import DictConfig
from rationai.mlkit.lightning.loggers import MLFlowLogger

from nuclei_graph.mlflow_utils import tag_parent_run
from nuclei_graph.xai.activations import Activations
from nuclei_graph.xai.metrics import LinearHead
from postprocessing.common import code_commit


def tag_run(config: DictConfig, logger: MLFlowLogger, prefix: str = "") -> None:
    """Tags the run with its parent (the explained model), the code and the linked runs."""
    tag_parent_run(logger.run_id, config.parent_run_id)
    tags = {f"{prefix}code_commit": code_commit("xai", "nuclei_graph", "configs")}
    tags |= {key: value for key, value in config.get("links", {}).items() if value}
    for key, value in tags.items():
        logger.experiment.set_tag(logger.run_id, f"xai.{key}", value)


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
