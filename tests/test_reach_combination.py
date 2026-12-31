"""The combinations of the models of both reaches."""

from pathlib import Path

import numpy as np
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig, OmegaConf

import postprocessing.context_paper.reach_combination as rc


def config() -> DictConfig:
    folder = str(Path(__file__).parents[1] / "configs")
    with initialize_config_dir(config_dir=folder, version_base=None):
        return compose(
            "postprocessing", ["+postprocessing=context_paper/reach_combination"]
        )


def test_a_combination_is_a_weighted_mean_or_a_rule() -> None:
    short, long = np.array([2.0, -1.0, 0.0]), np.array([0.0, 3.0, -4.0])
    mean = rc.combined(short, long, OmegaConf.create({"short": 0.75}))
    assert np.allclose(mean, [1.5, 0.0, -1.0])
    higher = rc.combined(short, long, OmegaConf.create({"rule": "higher"}))
    lower = rc.combined(short, long, OmegaConf.create({"rule": "lower"}))
    assert higher.tolist() == [2.0, 3.0, 0.0] and lower.tolist() == [0.0, -1.0, -4.0]
    a = rc.Scores(short, short[:2], long)
    b = rc.Scores(long, long[:2], short)
    both = rc.join(a, b, OmegaConf.create({"short": 0.5}))
    assert np.allclose(both.validation, both.untouched)
    assert np.allclose(both.pieces, [1.0, 1.0])


def test_every_rule_names_a_pair_that_is_read() -> None:
    cfg = config()
    pairs = {f"{m} against {r}" for m, r in rc.pairs_named(cfg)}
    assert len(pairs) == 2 * (1 + 2 + 2 * 5)
    rules = cfg.reach_by_token.rules
    assert len(rules) == 16 and len({r.rule for r in rules}) == 16
    assert all(r.contrast == "pair" and r.of in pairs for r in rules)
    labels = [str(c.label) for c in cfg.reach_combination.combinations]
    for c in cfg.reach_combination.combinations:
        rc.combined(np.zeros(2), np.ones(2), c)
    assert len(set(labels)) == 5
