"""The averages of the averaging baseline against exact sums."""

import numpy as np

from postprocessing.context_paper.averaging_baseline import crop_means, disk_means


def brute(xy: np.ndarray, z: np.ndarray, radius: float) -> np.ndarray:
    dist = np.hypot(*(xy[:, None] - xy[None]).transpose(2, 0, 1))
    return np.stack([z[d <= radius].mean(0) for d in dist])


def test_crop_means_are_exact_and_contain_the_nucleus() -> None:
    rng = np.random.default_rng(0)
    xy, z = rng.random((300, 2)) * 500, rng.normal(size=(300, 2)).astype(np.float32)
    wanted = np.arange(300) < 40
    got = crop_means(xy, z, wanted, [1e-6, 80.0])
    assert np.allclose(got[0], z[:40], atol=1e-6)
    assert np.allclose(got[1], brute(xy, z, 80.0)[:40], atol=1e-5)


def test_disk_means_on_the_grid() -> None:
    rng = np.random.default_rng(1)
    # nuclei at cell corners: the grid distances are the true ones
    cells = rng.permutation(120 * 90)[:800]
    xy = np.stack([cells // 90, cells % 90], 1) * 5.0 + 1000.0
    z = rng.normal(size=(800, 3))
    got = disk_means(xy, z, [22.0, 101.0, 2000.0], 5.0)
    for r, R in enumerate((22.0, 101.0, 2000.0)):  # no wrap-around for the largest
        assert np.allclose(got[r].T, brute(xy, z, R), atol=1e-5)
