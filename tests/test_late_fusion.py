"""The joined scores of the late-fusion pilot."""

import numpy as np
from hydra import compose, initialize_config_dir

from postprocessing.common import REPO
from postprocessing.context_paper.late_fusion import fit, fuse


def test_fit_recovers_the_weights_of_both_scores() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(200_000, 2)) * [3.0, 0.5] + [1.0, -2.0]
    p = 1 / (1 + np.exp(-(0.8 * x[:, 0] + 2.0 * x[:, 1] + 3.0)))
    y = (rng.random(len(x)) < p).astype(int)
    beta = fit(x, y)
    assert np.allclose(beta[:2], [0.8, 2.0], atol=0.05)
    assert np.allclose(fuse(beta, x[:, 0], x[:, 1]), x @ beta[:2] + beta[2])


def test_the_seeds_and_models_of_both_configs_agree() -> None:
    with initialize_config_dir(str(REPO / "configs"), version_base=None):
        c = compose(
            "postprocessing", overrides=["+postprocessing=context_paper/late_fusion"]
        )
    models, sweep = c.coupling.configurations, c.sweep.comparisons
    assert list(models.texture_knn.eval_runs) == list(sweep.texture_knn.eval_runs)
    assert list(models.shape_knn.eval_runs) == list(c.proposed_model.eval_runs)
    names = set(c.late_fusion.fusions)
    assert {n for pair in c.late_fusion.between for n in pair} <= names
