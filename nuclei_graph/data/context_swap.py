"""Context-swap augmentation of training crops.

Pieces of tissue from other slides are pasted into a crop. A piece is grown as a crop from a seed
nucleus of a drawn class (carcinoma or benign; benign epithelium where the dataset has its table)
and cut after a drawn number of nuclei of that class. It is placed on a nucleus of the crop whose
class is drawn independently, and the crop's nuclei too close to its nuclei are removed. Pasted
nuclei keep their own labels, so the label of a pasted nucleus cannot be read from its
surroundings. The pieces can be kept away from the labels that are least certain: carcinoma seeds
only in foci above a size, and benign pieces only from slides without carcinoma.

`NucleiClassificationDataset` applies it to training crops (`context_swap`); the default is off.
A piece is taken from the slide of the dataset's previous crop where that slide has a seed of the
class (its nuclei are already read), otherwise from a drawn slide.
"""

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import cKDTree


@dataclass(frozen=True)
class ContextSwap:
    """Parameters of the augmentation; all random draws use the global NumPy generator.

    Args:
        prob: Share of the crops that receive pieces.
        max_pieces: A crop that receives pieces gets 1 to `max_pieces` of them (uniform).
        piece_nuclei_min, piece_nuclei_max: Nuclei of the drawn class in a piece (log-uniform).
        carcinoma_prob: Probability that a piece is grown from a carcinoma seed.
        carcinoma_min_focus_nuclei: A carcinoma seed lies in a focus of at least this many
            carcinoma nuclei, and its piece holds no more carcinoma nuclei than that focus (needs
            the dataset's focus table; 0 = any carcinoma nucleus and no such cap).
        benign_negative_slides: Benign pieces are grown only on slides without carcinoma.
        site_carcinoma_prob: Probability that a piece is placed on a carcinoma nucleus of the
            crop (on any nucleus if the crop has none of the drawn class).
        clear_factor: The crop's nuclei closer to a nucleus of a piece than this times the
            crop's median nearest-neighbour distance are removed, so the density is kept.
        rotate: Rotate each piece by a random angle around its centre.
        grow_factor, grow_min: A piece is cut from a component of
            max(`grow_min`, `grow_factor` x its drawn size) nuclei around the seed.
        donor_draws: Slides drawn for a piece before it is left out.
    """

    prob: float = 1.0
    max_pieces: int = 3
    piece_nuclei_min: int = 5
    piece_nuclei_max: int = 256
    carcinoma_prob: float = 0.5
    carcinoma_min_focus_nuclei: int = 0
    benign_negative_slides: bool = False
    site_carcinoma_prob: float = 0.5
    clear_factor: float = 1.0
    rotate: bool = True
    grow_factor: int = 4
    grow_min: int = 64
    donor_draws: int = 3

    def __post_init__(self) -> None:
        assert 0.0 <= self.prob <= 1.0 and self.max_pieces >= 1
        assert 1 <= self.piece_nuclei_min <= self.piece_nuclei_max
        assert 0.0 <= self.carcinoma_prob <= 1.0
        assert self.carcinoma_min_focus_nuclei >= 0
        assert 0.0 <= self.site_carcinoma_prob <= 1.0
        assert self.clear_factor > 0.0 and self.grow_factor >= 1

    def draw_count(self) -> int:
        """Number of pieces of a crop: 0 with probability 1 - `prob`."""
        if np.random.rand() >= self.prob:
            return 0
        return int(np.random.randint(1, self.max_pieces + 1))

    def draw_size(self) -> int:
        """Nuclei of the drawn class in a piece."""
        lo, hi = np.log(self.piece_nuclei_min), np.log(self.piece_nuclei_max + 1)
        size = int(np.exp(np.random.uniform(lo, hi)))
        return min(max(size, self.piece_nuclei_min), self.piece_nuclei_max)

    def draw_angle(self) -> float:
        return float(np.random.uniform(0.0, 2.0 * np.pi)) if self.rotate else 0.0


class Piece(NamedTuple):
    """Nuclei of another slide, in the order they were grown.

    Positions and polygons are in µm relative to the centre of the piece (the mean of its
    centroids).
    """

    slide: int  # row of its slide in the dataset's metadata
    index: NDArray[np.int64]  # positions in the slide's id-sorted nuclei
    ids: NDArray[np.generic]  # the slide's nuclei ids (for the patches' id check)
    pos: NDArray[np.float32]  # (n, 2)
    polygons: NDArray[np.float32]  # (n, v, 2)
    labels: NDArray[np.float32]
    sup_mask: NDArray[np.bool_]
    focus_nuclei: NDArray[np.float32] | None
    benign_epithelium: NDArray[np.bool_] | None
    carcinoma: bool  # the class of its seed


def cut_piece(
    order: NDArray[np.int64], is_class: NDArray[np.bool_], size: int
) -> NDArray[np.int64]:
    """The prefix of the growth `order` up to its `size`-th nucleus of the class.

    With fewer such nuclei the prefix ends at the last one; without any it is empty.
    """
    cum = np.cumsum(is_class[order])
    if len(cum) == 0 or cum[-1] == 0:
        return order[:0]
    end = int(np.searchsorted(cum, min(size, int(cum[-1])))) + 1
    return order[:end]


def rotation(angle: float) -> NDArray[np.float32]:
    cos_a, sin_a = np.cos(angle), np.sin(angle)
    return np.array([[cos_a, -sin_a], [sin_a, cos_a]], dtype=np.float32)


def median_neighbour_distance(xy: NDArray[np.float32]) -> float:
    """Median distance of each point to its nearest other point (0 with fewer than two)."""
    if len(xy) < 2:
        return 0.0
    return float(np.median(cKDTree(xy).query(xy, k=2)[0][:, 1]))


def near_piece(
    piece_xy: NDArray[np.float32], xy: NDArray[np.float32], margin: float
) -> NDArray[np.bool_]:
    """Which of `xy` lie within `margin` of a nucleus of the piece."""
    if len(xy) == 0 or len(piece_xy) == 0:
        return np.zeros(len(xy), bool)
    dist, _ = cKDTree(piece_xy).query(xy, distance_upper_bound=margin)
    return dist <= margin
