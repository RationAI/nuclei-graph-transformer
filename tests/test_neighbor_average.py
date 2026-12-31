"""The averages over the neighbor lists of the arms."""

import numpy as np
import pandas as pd
from omegaconf import OmegaConf

import postprocessing.context_paper.neighbor_average as na
from nuclei_graph.data.datamodules.collator import neighbor_ranks


def brute(xy: np.ndarray, z: np.ndarray, ranks: np.ndarray) -> np.ndarray:
    dist = np.hypot(*(xy[:, None] - xy[None]).transpose(2, 0, 1))
    lists = np.argsort(dist, axis=1, kind="stable")[:, ranks]
    return z[lists].mean(1)


def test_one_pass_is_the_mean_over_the_list_of_the_collator() -> None:
    rng = np.random.default_rng(0)
    xy, z = rng.random((400, 2)) * 300, rng.normal(size=(400, 3))
    near = na.averaged(xy, z, 24, 1, [1])[0]
    assert np.allclose(near, brute(xy, z, np.arange(24)), atol=1e-5)
    far = na.averaged(xy, z, 24, 7, [1])[0]
    ranks = neighbor_ranks(24, 7, 400)
    assert ranks[:12].tolist() == list(range(12)) and ranks[-1] == 11 + 7 * 12
    assert np.allclose(far, brute(xy, z, ranks), atol=1e-5)


def test_passes_repeat_the_average() -> None:
    rng = np.random.default_rng(1)
    xy, z = rng.random((200, 2)) * 100, rng.normal(size=(200, 2))
    one, three = na.averaged(xy, z, 8, 1, [1, 3])
    again = brute(xy, brute(xy, one.astype(np.float64), np.arange(8)), np.arange(8))
    assert np.allclose(three, again, atol=1e-5)
    constant = na.averaged(xy, np.ones((200, 1)), 8, 5, [1, 4])
    assert np.allclose(constant, 1)


def test_an_average_of_probabilities_is_read_as_its_logit() -> None:
    rng = np.random.default_rng(3)
    xy, z = rng.random((300, 2)) * 200, rng.normal(scale=4, size=(300, 2))
    assert np.array_equal(na.on_scale(z, na.LOGIT), z)
    p = na.on_scale(z, na.PROBABILITY)
    assert np.allclose(p, 1 / (1 + np.exp(-z))) and ((p > 0) & (p < 1)).all()
    mean_z = na.averaged(xy, z, 24, 1, [1])[0]
    assert na.as_logits(mean_z, na.LOGIT, 16.0) is mean_z
    mean_p = na.averaged(xy, p, 24, 1, [1])[0]
    read = na.as_logits(mean_p, na.PROBABILITY, 16.0)
    assert np.allclose(1 / (1 + np.exp(-read)), mean_p, atol=1e-6)
    # the order of the averages is kept, and it is not that of the averages of the logits
    for k in range(2):
        assert np.array_equal(np.argsort(read[:, k]), np.argsort(mean_p[:, k]))
        assert not np.array_equal(np.argsort(read[:, k]), np.argsort(mean_z[:, k]))
    # a sure benign nucleus pulls an average of logits down more than one of probabilities
    pair = np.array([[4.0], [-12.0]])
    of_probabilities = na.on_scale(pair, na.PROBABILITY).mean(0)
    assert na.on_scale(pair, na.LOGIT).mean() == -4.0
    assert -0.1 < na.as_logits(of_probabilities, na.PROBABILITY, 16.0)[0] < 0


def test_slide_averages_keep_the_slides_apart() -> None:
    rng = np.random.default_rng(2)
    xy, z = rng.random((90, 2)) * 50, rng.normal(size=(90, 2))
    slide = np.repeat([0, 1, 2], [40, 30, 20])
    cfg = OmegaConf.create(
        {"k": 6, "dilations": [1, 3], "passes": [1, 2], "workers": 2}
    )
    got = na.slide_averages(cfg, xy, z, slide, 3)
    assert got.shape == (2, 2, 90, 2)
    for s, (lo, hi) in enumerate([(0, 40), (40, 70), (70, 90)]):
        for d, dilation in enumerate((1, 3)):
            own = na.averaged(xy[lo:hi], z[lo:hi], 6, dilation, [1, 2])
            assert np.array_equal(got[d, :, lo:hi], own), s


def config() -> OmegaConf:
    return OmegaConf.create(
        {
            "neighbor_average": {
                "without_context": {"outlines": ["a"], "texture": ["b"]},
                "k": 24,
                "dilations": [1, 85],
                "passes": [1, 8],
            },
            "reach_by_token": {
                "tokens": [
                    {"label": "outlines", "arm": "x"},
                    {"label": "texture", "arm": "y"},
                ],
                "dilations": [1, 85],
                "rules": [
                    {
                        "rule": "pair",
                        "quantity": "q",
                        "replaced": "all",
                        "contrast": "pair",
                        "of": "outlines averaged 8x, dilation 85 against outlines, dilation 85",
                        "scale": "ratio",
                        "inside": [0.8, 1.25],
                    },
                    {
                        "rule": "among",
                        "models": "averaged 8x",
                        "quantity": "q",
                        "replaced": "all",
                        "contrast": "interaction",
                        "scale": "difference",
                        "inside": [-1, 1],
                    },
                ],
            },
            "kinds": ["pieces", "validation", "test"],
            "rf": {"ci_level": 0.95},
        }
    )


def test_every_average_is_paired_with_its_trained_model() -> None:
    pairs = na.pairs_named(config())
    assert len(pairs) == 2 * 2 * (1 + 2 * 2) and len(set(pairs)) == len(pairs)
    average = "texture averaged 8x, dilation 85"
    assert (average, "texture, dilation 85") in pairs
    assert (average, "texture without context") in pairs
    assert ("outlines, dilation 1", "outlines without context") in pairs
    named = na.cells_named(config())
    assert list(named) == ["trained", "averaged 1x", "averaged 8x"]
    assert named["averaged 8x"]["texture", 85] == average


def test_a_rule_is_read_among_its_own_models_only() -> None:
    cfg = config()
    base = {"quantity": "q", "replaced": "all", "same_rate_on": "t", "bound": ""}
    pair = cfg.reach_by_token.rules[0].of
    pairs = pd.DataFrame(
        [
            base
            | {
                "contrast": "pair",
                "of": pair,
                "scale": "ratio",
                "value": 1.0,
                "lo": 0.9,
                "hi": 1.1,
            }
        ]
    )
    among = base | {"contrast": "interaction", "of": "", "scale": "difference"}
    contrasts = pd.DataFrame(
        [
            among | {"models": "trained", "value": -5.0, "lo": -6.0, "hi": -4.0},
            among | {"models": "averaged 1x", "value": 3.0, "lo": 2.0, "hi": 4.0},
            among | {"models": "averaged 8x", "value": 0.0, "lo": -0.5, "hi": 0.5},
        ]
    )
    by_seed = pd.concat([contrasts.assign(seed=s) for s in (0, 1)], ignore_index=True)
    rules = na.rule_table(cfg, pairs, contrasts, by_seed)
    assert rules["rule"].tolist() == ["pair", "among"]
    assert rules["read"].tolist() == ["holds", "holds"]
    assert rules["models"].isna().tolist() == [True, False]
    assert rules["value"].tolist() == [1.0, 0.0]
