"""A model of a lower outline order reads its columns of the cached full-order features."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from nuclei_graph.data.datasets.nuclei_features import NucleiFeatureExtractor


WORKERS = Path(__file__).parents[1] / "postprocessing" / "workers"


def efd_columns(width: int, order: int) -> np.ndarray:
    sys.path.insert(0, str(WORKERS))
    try:
        from context_transplant_heads_at_commit import efd_columns as columns
    finally:
        sys.path.remove(str(WORKERS))
    return columns(width, order)


def features(polygons: np.ndarray, order: int) -> np.ndarray:
    ds = SimpleNamespace(efd_order=order)
    return NucleiFeatureExtractor.get_efd_features(ds, polygons, 0.5, 0.5)


def test_columns_of_a_lower_order() -> None:
    assert efd_columns(67, 16).tolist() == list(range(67))
    assert efd_columns(67, 1).tolist() == [0, 1, 2, 3, 64, 65, 66]
    assert efd_columns(67, 2).tolist() == [*range(8), 64, 65, 66]


def test_lower_order_features_are_columns_of_the_full_order() -> None:
    rng = np.random.default_rng(0)
    angle = np.linspace(0, 2 * np.pi, 32, endpoint=False)
    radius = 8 + rng.normal(scale=0.8, size=(50, 32))
    polygons = np.stack([radius * np.cos(angle), radius * np.sin(angle)], -1)
    polygons = (polygons + 20).astype(np.float32)
    full = features(polygons, 16)
    assert full.shape == (50, 67)
    for order in (1, 2, 4, 8):
        assert np.array_equal(
            features(polygons, order), full[:, efd_columns(67, order)]
        )
