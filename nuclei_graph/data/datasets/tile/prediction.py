from collections.abc import Iterable

import numpy as np
import pandas as pd
import torch
from numpy.typing import NDArray
from pandas import DataFrame
from torch import Tensor

from nuclei_graph.data.datasets.tile.base import BaseTileDataset
from nuclei_graph.nuclei_graph_typing import Metadata, Targets


class TilePredictionDataset(BaseTileDataset):
    def __init__(
        self,
        metadata: DataFrame,
        uris: Iterable[str],
        thresholds: dict[str, float],
        tile_size: int,
        embedding_mode: str,
        margin: float | None = None,
        efd_order: int = 16,
        patch_size: int | None = None,
    ) -> None:
        super().__init__(
            metadata,
            uris,
            thresholds,
            efd_order,
            embedding_mode,
            carcinoma_filter=False,
            tile_size=tile_size,
            margin=margin,
            patch_size=patch_size,
        )

    def get_labels(
        self, tile: pd.Series, indices: NDArray[np.int64], ids: NDArray[np.str_]
    ) -> tuple[Targets, Tensor, Metadata]:
        graph_label = float(tile.get("is_carcinoma", tile.get("carcinoma", 0.0)))
        empty = len(indices) == 0
        return (
            {"nuclei": None, "graph": torch.tensor([graph_label])},
            torch.tensor([False])
            if empty
            else torch.ones(len(indices), dtype=torch.bool),
            {
                "slide_id": str(tile["stem"]),
                "x": int(tile["x"]),
                "y": int(tile["y"]),
                "nuclei_ids": np.full(1, -1, dtype=ids.dtype)
                if empty
                else ids[indices],
            },
        )
