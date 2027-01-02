from typing import NamedTuple, NotRequired, TypedDict

import numpy as np
from numpy.typing import NDArray
from torch import Tensor
from torch.nn.attention.flex_attention import BlockMask


EMBEDDING_MODES = (
    "efd",
    "bbox",
    "blank",
    "efd_own_bbox",  # outlines as tokens; the own patch joins after the context layers
)
CONTEXT_MODES = ("none", "dense", "knn")  # which nuclei each nucleus attends to
POOLING_MODES = ("max", "mean", "top_k")  # nuclei-to-tile pooling

MAX_CROP_PATCH_SIDE = 8192

# Target nuclei patch physical size
TARGET_BBOX_CONTEXT_UM = 18.0
# Angle of the nucleus long axis (first EFD harmonic) in its patch; on the diagonal, a
# smaller patch holds elongated nuclei
BBOX_ROTATION_DEG = 45.0
# Margin kept around the nucleus polygon in its patch; everything beyond it is blanked
BBOX_MASK_MARGIN_UM = 1.0


class Box(NamedTuple):
    lx: int
    ly: int
    rx: int
    ry: int

    @property
    def w(self) -> int:
        return self.rx - self.lx

    @property
    def h(self) -> int:
        return self.ry - self.ly


class SlideSize(NamedTuple):
    w: int
    h: int


class DecodedRegion(NamedTuple):
    array: NDArray[np.uint8]
    origin_x: int
    origin_y: int


class Metadata(TypedDict):
    slide_id: str

    # Tile-specific
    x: NotRequired[int]
    y: NotRequired[int]

    # Crop-specific
    slide_path: NotRequired[str]
    slide_nuclei_path: NotRequired[str]
    nuclei_ids: NotRequired[NDArray[np.str_]]


class Targets(TypedDict):
    nuclei: Tensor | None
    graph: Tensor | None
    # size (carcinoma nuclei) of each nucleus's carcinoma focus, 0 outside (training only)
    focus_nuclei: NotRequired[Tensor | None]
    # whether each nucleus is benign epithelium (training only, small_foci A5)
    benign_epithelium: NotRequired[Tensor | None]
    # carcinoma share of the tissue around each nucleus, -1 without any (training only)
    surroundings: NotRequired[Tensor | None]


class Sample(TypedDict):
    features: Tensor | None
    labels: Targets
    pos: Tensor
    sup_mask: Tensor
    seq_len: Tensor
    metadata: Metadata | None
    bboxes: Tensor | None


class Outputs(TypedDict):
    graph: Tensor
    nuclei: Tensor
    attn_weights: Tensor
    # the logits before `CalledSurroundings`, of a model that has it
    local: NotRequired[Tensor]


class BatchMetadata(TypedDict):
    slide_id: list[str]

    x: NotRequired[list[int]]
    y: NotRequired[list[int]]

    slide_path: NotRequired[list[str]]
    slide_nuclei_path: NotRequired[list[str]]
    nuclei_ids: NotRequired[list[NDArray[np.str_]]]


class Batch(TypedDict):
    # None with `neighbors` (k, dilation): found on device by `ensure_neighbors`
    all_knns: list[Tensor] | None
    global_neighbor_idx: Tensor | None
    neighbors: NotRequired[tuple[int, int]]
    block_size: int
    block_mask: BlockMask | None  # None: built on device by `ensure_block_mask`
    context: NotRequired[str]
    pos: Tensor
    features: Tensor | None
    sup_mask: Tensor
    seq_lens: Tensor
    labels: Targets
    metadata: BatchMetadata | None
    bboxes: Tensor | None
