"""The surroundings read from the nuclei whose group is called alike."""

import numpy as np
import pytest
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig, OmegaConf

import postprocessing.context_paper.alike_surroundings as alike
import postprocessing.context_paper.explicit_surroundings as ex
from postprocessing.common import REPO


@pytest.fixture(scope="module")
def config() -> DictConfig:
    with initialize_config_dir(str(REPO / "configs"), version_base=None):
        return compose(
            "postprocessing",
            ["+postprocessing=context_paper/explicit_surroundings"],
        )


def rule(**changed: float) -> DictConfig:
    of = {"group_um": 50, "width": 2, "step": 0.1, "nuclei": 100, "prior": 0.01}
    return OmegaConf.create({"radii_um": [100, 200], "alike": of | changed})


def test_the_term_against_all_pairs_of_nuclei(config: DictConfig) -> None:
    """On a fine grid of group log odds, against the sums written out."""
    rng = np.random.default_rng(0)
    slide = np.repeat([0, 1], [300, 200])
    xy, z = rng.uniform(0, 600, (500, 2)) + 3000, rng.normal(0, 2, 500)
    got, r = alike.alike_term(config, rule(), slide, xy, z), rule()
    p = 1 / (1 + np.exp(-z))
    for use in (slide == 0, slide == 1):
        at = np.floor((xy[use] - xy[use].min(0)) / 10) * 10
        d, q = np.hypot(*(at[:, None] - at[None]).transpose(2, 0, 1)), p[use]
        near = d <= 50
        group = (near @ q + 0.15) / (near.sum(1) + 0.5)
        group = np.log(group / (1 - group))
        w = np.exp(-((group[:, None] - group[None]) ** 2) / (2 * 2**2))
        np.fill_diagonal(w, 0)
        want = []
        for radius in r.radii_um:
            v = w * (d <= radius)
            mean = (v @ q + 1) / (v.sum(1) + 100)
            want.append(np.log(mean / (1 - mean)))
        assert got[use] == pytest.approx(np.mean(want, 0), abs=5e-3)


def test_another_tissue_around_a_group_hardly_counts(config: DictConfig) -> None:
    """A benign gland in carcinoma stays low, a large focus high, a lone call is not backed."""
    rng = np.random.default_rng(1)
    xy = rng.uniform(0, 600, (3000, 2))
    inside = np.hypot(*(xy - 300).T) < 90
    slide = np.zeros(len(xy), int)
    gland = alike.alike_term(config, rule(), slide, xy, np.where(inside, -5.0, 5.0))
    centre = np.hypot(*(xy - 300).T) < 30
    assert (gland[centre] < -2).all() and (gland[~inside] > 0).mean() > 0.9
    focus = alike.alike_term(config, rule(), slide, xy, np.where(inside, 5.0, -5.0))
    assert np.median(focus[centre]) > np.median(focus[~inside]) + 2
    lone = np.where(np.arange(len(xy)) == 0, 5.0, -5.0)
    assert alike.alike_term(config, rule(), slide, xy, lone)[0] < -2


def test_a_wide_kernel_takes_every_nucleus_alike(config: DictConfig) -> None:
    """Without the added nuclei it is then the plain term of `explicit_surroundings`."""
    rng = np.random.default_rng(2)
    xy, z = rng.uniform(0, 500, (400, 2)), rng.normal(0, 2, 400)
    slide = np.zeros(400, int)
    wide = rule(width=1e6, nuclei=0.5, prior=0.3)
    plain = [ex.surroundings_term(config, slide, xy, z, r) for r in wide.radii_um]
    got = alike.alike_term(config, wide, slide, xy, z)
    assert got == pytest.approx(np.mean(plain, 0), abs=1e-6)
