import math
from typing import Any, Final, cast

import numpy as np
import torch
from scipy.spatial import cKDTree
from sklearn.neighbors import NearestNeighbors
from torch import Tensor

from nuclei_graph.data.block_mask import (
    BlockMask,
    block_spatial_sort,
    create_dense_document_mask,
    create_ragged_block_quantized_knn_mask,
    pack_and_shift_knn_indices,
)
from nuclei_graph.nuclei_graph_typing import (
    CONTEXT_MODES,
    Batch,
    BatchMetadata,
    Sample,
    Targets,
)


ROWS_AT_ONCE: Final[int] = 2**25  # pairs of nuclei whose distances are held at once


def neighbor_ranks(k: int, dilation: int, n: int) -> np.ndarray:
    """Which of the `n` nuclei, by distance rank (0: the nucleus itself), are neighbors.

    The nearest k/2 are always kept; the other k/2 are every `dilation`-th nucleus after them
    (dilated k-NN), so the dilation changes the reach and not the number of neighbors. In a
    graph too small for it, the largest dilation that fits is used.
    """
    near = k // 2
    dilation = min(dilation, (n - near) // (k - near))
    far = near - 1 + dilation * np.arange(1, k - near + 1)
    return np.concatenate([np.arange(near), far])


def nearest_neighbors(pos: np.ndarray, k: int, dilation: int = 1) -> np.ndarray:
    """The neighbor indices of every nucleus, (n, min(k, n)), itself among them."""
    n = len(pos)
    if dilation == 1 or n <= k:
        nbrs = NearestNeighbors(n_neighbors=min(k, n), metric="euclidean")
        return nbrs.fit(pos).kneighbors(pos)[1]
    # only the wanted ranks are returned: all of them would take GBs on a whole slide
    ranks = neighbor_ranks(k, dilation, n)
    return cKDTree(pos).query(pos, k=ranks + 1)[1].astype(np.int64)


@torch.no_grad()
def nearest_neighbors_on_device(pos: Tensor, k: int, dilation: int = 1) -> Tensor:
    """The lists of `nearest_neighbors`, found by brute force on the device of `pos`.

    For crops: on a GPU one of 4,500 nuclei takes 7 ms, while the k-d tree of
    `nearest_neighbors` takes half a second of a dataloader worker at dilation 85, half
    of its time for the crop. The lists are the same unless two neighbors lie exactly
    equally far from a nucleus. The squared distances are held for `ROWS_AT_ONCE / n`
    nuclei at a time (0.5 GB).
    """
    n = len(pos)
    plain = dilation == 1 or n <= k
    ranks = np.arange(min(k, n)) if plain else neighbor_ranks(k, dilation, n)
    wanted = torch.from_numpy(ranks).to(pos.device)
    # as the k-d tree: float64 differences (float32 or a matrix product swap close ranks)
    x, y = pos.double().unbind(dim=1)
    found = []
    for rows in torch.arange(n, device=pos.device).split(max(1, ROWS_AT_ONCE // n)):
        squared = (x[rows, None] - x[None, :]).square_()
        squared += (y[rows, None] - y[None, :]).square_()
        nearest = squared.topk(int(ranks[-1]) + 1, dim=1, largest=False).indices
        found.append(nearest[:, wanted])
    return torch.cat(found)


def pad_neighbors(knn: Tensor, k: int) -> Tensor:
    """Fills the lists of a graph with fewer than `k` nuclei up to `k` with -1."""
    n, found = knn.shape
    if found == k:
        return knn
    pad = torch.full((n, k - found), -1, dtype=knn.dtype, device=knn.device)
    return torch.cat([knn, pad], dim=1)


class GraphCollator:
    BUCKETS: Final[tuple[int, ...]] = (4096, 8192, 16384, 32768, 49152)

    def __init__(
        self,
        block_size: int = 128,
        k: int = 16,
        predict: bool = True,
        context: str = "knn",
        build_block_mask: bool = True,
        dilation: int = 1,
        build_neighbors: bool = True,
    ):
        """Initializes the collator.

        Args:
            block_size: Block size of the attention block mask.
            k: Number of nearest neighbors of each nucleus.
            predict: Leave out the labels.
            context: Attention context: "knn", "dense" or "none".
            build_block_mask: Build the attention block mask here. Otherwise the batch
                leaves it `None` and `ensure_block_mask` builds it later, on the device
                of the batch: whole slides can have millions of nuclei, and a mask
                built in a dataloader worker is held in host memory by every worker
                and passed through shared memory.
            dilation: Spread the farther half of the `k` neighbors (see `neighbor_ranks`);
                1 takes the `k` nearest.
            build_neighbors: Find the neighbors here. Otherwise the batch leaves them
                `None` and `ensure_neighbors` finds them later, on the device of the
                batch (see `nearest_neighbors_on_device`; for crops, not whole slides).
        """
        assert dilation >= 1
        assert build_neighbors or not build_block_mask, (
            "the block mask is built from the neighbors"
        )
        assert context in CONTEXT_MODES, f"Invalid context: {context}"
        self.block_size = block_size
        self.k = k
        self.predict = predict
        self.context = context
        self.build_block_mask = build_block_mask
        self.dilation = dilation
        self.build_neighbors = build_neighbors

    def _pick_bucket(self, seq_len: int) -> int:
        for b in self.BUCKETS:
            if seq_len <= b:
                return b
        return math.ceil(seq_len / self.block_size) * self.block_size

    def _pad(self, x: Tensor, total_seq_len: int, value: float = 0) -> Tensor:
        pad_len = total_seq_len - x.shape[0]
        if pad_len <= 0:
            return x
        pad_shape = (pad_len, *x.shape[1:])
        pad = torch.full(pad_shape, value, dtype=x.dtype, device=x.device)
        return torch.cat((x, pad), dim=0)

    def sort_order(self, sample: Sample, global_offset: int) -> np.ndarray:
        """The order of the sample's nuclei in the packed sequence.

        The block-aligned spatial sort of its positions; `global_offset` is the sample's
        start in the batch. Subclasses may override it (e.g. to reuse an order).
        """
        return block_spatial_sort(
            sample["pos"].numpy(), self.block_size, global_offset=global_offset
        )

    def _aggregate_metadata(
        self, batch: list[Sample], sort_indices_list: list[np.ndarray]
    ) -> BatchMetadata | None:
        first = batch[0].get("metadata")
        if not first:
            return None

        metadata_dict: dict[str, list[Any]] = {key: [] for key in first}

        for b, sort_indices in zip(batch, sort_indices_list, strict=True):
            meta = b.get("metadata")
            if meta is None:
                continue
            for key in first:
                value = meta.get(key)
                if key == "nuclei_ids" and value is not None:
                    value = value[sort_indices]
                metadata_dict[key].append(value)

        return cast("BatchMetadata", metadata_dict)

    def __call__(self, batch: list[Sample]) -> Batch:
        batch = [b for b in batch if len(b["pos"]) > 0]
        if not batch:
            raise ValueError("All samples in batch are empty.")

        has_features = batch[0].get("features") is not None
        has_bboxes = batch[0].get("bboxes") is not None

        all_pos, all_features, all_knns = [], [], []
        all_labels_nuclei: list[Tensor] = []
        all_labels_graph: list[Tensor] = []
        all_focus_nuclei: list[Tensor] = []
        all_benign: list[Tensor] = []
        all_surroundings: list[Tensor] = []
        all_sup_masks: list[Tensor] = []
        all_bboxes: list[Tensor] = []
        all_sort_indices: list[np.ndarray] = []

        current_global_idx = 0
        for b in batch:
            pos_tensor = b["pos"]

            sort_indices = self.sort_order(b, current_global_idx)
            all_sort_indices.append(sort_indices)
            sorted_pos = pos_tensor[sort_indices]

            if self.build_neighbors:
                knn = torch.from_numpy(
                    nearest_neighbors(sorted_pos.numpy(), self.k, self.dilation)
                )
                all_knns.append(pad_neighbors(knn, self.k))

            all_pos.append(sorted_pos)
            all_sup_masks.append(b["sup_mask"][sort_indices])

            if has_features:
                assert b["features"] is not None
                all_features.append(b["features"][sort_indices])
            if has_bboxes:
                assert b["bboxes"] is not None
                all_bboxes.append(b["bboxes"][sort_indices])

            if not self.predict:
                assert b["labels"]["nuclei"] is not None
                all_labels_nuclei.append(b["labels"]["nuclei"][sort_indices])

                if b["labels"].get("graph") is not None:
                    assert b["labels"]["graph"] is not None
                    all_labels_graph.append(b["labels"]["graph"])

                focus_nuclei = b["labels"].get("focus_nuclei")
                if focus_nuclei is not None:
                    all_focus_nuclei.append(focus_nuclei[sort_indices])
                benign = b["labels"].get("benign_epithelium")
                if benign is not None:
                    all_benign.append(benign[sort_indices])
                surroundings = b["labels"].get("surroundings")
                if surroundings is not None:
                    all_surroundings.append(surroundings[sort_indices])

            current_global_idx += len(sorted_pos)

        target_seq_len = self._pick_bucket(current_global_idx)

        targets = Targets({"nuclei": None, "graph": None})
        if not self.predict:
            targets["nuclei"] = self._pad(torch.cat(all_labels_nuclei), target_seq_len)
            targets["graph"] = torch.cat(all_labels_graph) if all_labels_graph else None
            if all_focus_nuclei:
                assert len(all_focus_nuclei) == len(batch)
                targets["focus_nuclei"] = self._pad(
                    torch.cat(all_focus_nuclei), target_seq_len
                )
            if all_benign:
                assert len(all_benign) == len(batch)
                targets["benign_epithelium"] = self._pad(
                    torch.cat(all_benign), target_seq_len, value=False
                )
            if all_surroundings:
                assert len(all_surroundings) == len(batch)
                targets["surroundings"] = self._pad(
                    torch.cat(all_surroundings), target_seq_len
                )

        block_mask = (
            build_block_mask(all_knns, self.block_size, self.context, target_seq_len)
            if self.build_block_mask
            else None
        )

        global_neighbor_idx = (
            pack_and_shift_knn_indices(all_knns, target_seq_len)
            if self.build_neighbors
            else None
        )

        return Batch(
            {
                "all_knns": all_knns if self.build_neighbors else None,
                "global_neighbor_idx": global_neighbor_idx,  # (target_seq_len, k), -1 = invalid
                **(
                    {}
                    if self.build_neighbors
                    else {"neighbors": (self.k, self.dilation)}
                ),
                "block_size": self.block_size,
                "block_mask": block_mask,
                "context": self.context,
                "pos": self._pad(torch.cat(all_pos), target_seq_len),
                "features": self._pad(torch.cat(all_features), target_seq_len)
                if has_features
                else None,
                "bboxes": self._pad(torch.cat(all_bboxes), target_seq_len)
                if has_bboxes
                else None,
                "sup_mask": self._pad(
                    torch.cat(all_sup_masks), target_seq_len, value=False
                ),
                "seq_lens": torch.stack([b["seq_len"] for b in batch]).to(torch.int32),
                "labels": targets,
                "metadata": self._aggregate_metadata(batch, all_sort_indices),
            }
        )


def build_block_mask(
    all_knns: list[Tensor], block_size: int, context: str, total_seq_len: int
) -> BlockMask | None:
    """The attention block mask of the packed samples (`None` for context "none").

    Built on the device of `all_knns`, the per-sample k-NN indices (one row per
    nucleus).
    """
    if context == "knn":
        return create_ragged_block_quantized_knn_mask(
            all_knns, block_size, total_seq_len=total_seq_len
        )
    if context == "dense":
        return create_dense_document_mask(
            [len(knn) for knn in all_knns],
            block_size,
            device=all_knns[0].device,
            total_seq_len=total_seq_len,
        )
    return None


def ensure_neighbors(batch: Batch) -> Batch:
    """Finds the neighbors of a batch whose collator left them out, in place.

    On the device the batch is on (see `nearest_neighbors_on_device`), once: later
    calls with the same batch reuse them.
    """
    if batch["global_neighbor_idx"] is None and "neighbors" in batch:
        k, dilation = batch["neighbors"]
        samples = batch["pos"].split(
            [
                *batch["seq_lens"].tolist(),
                len(batch["pos"]) - int(batch["seq_lens"].sum()),
            ]
        )[:-1]  # the last part is the padding of the bucket
        batch["all_knns"] = [
            pad_neighbors(nearest_neighbors_on_device(pos, k, dilation), k)
            for pos in samples
        ]
        batch["global_neighbor_idx"] = pack_and_shift_knn_indices(
            batch["all_knns"], len(batch["pos"])
        )
    return batch


def ensure_block_mask(batch: Batch) -> Batch:
    """Builds the block mask of a batch whose collator left it out, in place.

    The mask is built on the device the batch is on (see `GraphCollator`), once:
    later calls with the same batch reuse it.
    """
    context = batch.get("context")
    if batch["block_mask"] is None and context in ("knn", "dense"):
        ensure_neighbors(batch)
        assert batch["all_knns"] is not None
        batch["block_mask"] = build_block_mask(
            batch["all_knns"],
            batch["block_size"],
            context,
            total_seq_len=len(batch["pos"]),
        )
    return batch
