"""The carcinoma share of the tissue around each nucleus, for the loss that balances it."""

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import cKDTree


NO_NEIGHBORS = -1.0  # no other supervised nucleus within the radius


def carcinoma_share(
    pos: NDArray[np.floating],
    targets: NDArray[np.generic],
    sup_mask: NDArray[np.bool_],
    chosen: NDArray[np.integer],
    radius_um: float,
) -> NDArray[np.float32]:
    """The share of carcinoma among the other supervised nuclei within the radius.

    `pos` (um), `targets` and `sup_mask` describe all nuclei of the slide, so that the share of
    a nucleus at the border of a crop counts the tissue outside the crop too. Read for the
    nuclei `chosen`; `NO_NEIGHBORS` where no other supervised nucleus lies within the radius.
    """
    carcinoma = (np.asarray(targets) > 0.5) & sup_mask
    at = pos[chosen]

    def within(points: NDArray[np.floating]) -> NDArray[np.int64]:
        if len(points) == 0:
            return np.zeros(len(at), np.int64)
        found = cKDTree(points).query_ball_point(at, radius_um, return_length=True)
        return np.asarray(found, np.int64)

    # a supervised nucleus finds itself
    n = within(pos[sup_mask]) - sup_mask[chosen]
    of_carcinoma = within(pos[carcinoma]) - carcinoma[chosen]
    share = np.full(len(at), NO_NEIGHBORS, np.float32)
    np.divide(of_carcinoma, n, out=share, where=n > 0, casting="unsafe")
    return share
