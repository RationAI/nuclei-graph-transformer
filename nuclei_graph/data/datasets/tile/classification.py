from collections.abc import Iterable

import numpy as np
import pandas as pd
import torch
from numpy.typing import NDArray
from pandas import DataFrame
from torch import Tensor

from nuclei_graph.data.datasets.tile.base import BaseTileDataset
from nuclei_graph.data.supervision import DatasetSupervision
from nuclei_graph.nuclei_graph_typing import Metadata, Targets


class TileClassificationDataset(BaseTileDataset):
    def __init__(
        self,
        metadata: DataFrame,
        uris: Iterable[str],
        thresholds: dict[str, float],
        supervision: DatasetSupervision,
        tile_size: int,
        embedding_mode: str,
        margin: float | None = None,
        efd_order: int = 16,
        carcinoma_filter: bool = True,
        patch_size: int | None = None,
    ) -> None:
        super().__init__(
            metadata,
            uris,
            thresholds,
            efd_order,
            embedding_mode,
            carcinoma_filter,
            tile_size,
            margin,
            patch_size,
        )
        self.supervision = supervision

    def get_labels(
        self, tile: pd.Series, indices: NDArray[np.int64], ids: NDArray[np.str_]
    ) -> tuple[Targets, Tensor, Metadata]:
        nuclei_sup = self.supervision.supervision_map[tile["stem"]].nuclei_supervision
        checked = self.__dict__.setdefault("_label_ids_checked", set())
        if tile["stem"] not in checked:
            nuclei_sup.check_ids(ids)
            checked.add(tile["stem"])
        assert tile.get("carcinoma") is not None, "Tile carcinoma label is required."

        if len(indices) == 0:
            sup_mask = torch.tensor([False])
            targets = torch.tensor([0.0], dtype=torch.float32)
        else:
            sup_mask = nuclei_sup.get_sup_mask(len(ids))[indices]
            targets = nuclei_sup.get_targets(len(ids))[indices]
        return (
            {"nuclei": targets, "graph": torch.tensor([float(tile["carcinoma"])])},
            sup_mask,
            {"slide_id": tile["stem"], "x": int(tile["x"]), "y": int(tile["y"])},
        )
