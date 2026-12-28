"""The exchange test against natural small carcinoma, on small cases with known values."""

import numpy as np
import pandas as pd
import pytest
from hydra import compose, initialize_config_dir

import postprocessing.context_paper.natural_foci as nf
import postprocessing.context_paper.separation_by_distance as sbd
from postprocessing.common import REPO


def nuclei(xy: list, y: list, slide: list) -> sbd.Nuclei:
    s = np.array(slide)
    label = np.array(y, np.int8)
    return sbd.Nuclei(
        [], s, s, s >= 0, np.array(xy, float), label, {}, np.ones((1, 1)), []
    )


def test_foci_and_groups() -> None:
    # slide 0: a focus of two nuclei, a focus of one 30 um away, one benign nucleus near the first
    # slide 1: one focus far from everything; slide 2: no carcinoma
    xy = [[0, 0], [5, 0], [35, 0], [0, 9], [400, 0], [0, 0], [90, 0], [0, 0]]
    y = [1, 1, 1, 0, 0, 1, 0, 0]
    n = nuclei(xy, y, [0, 0, 0, 0, 0, 1, 1, 2])
    focus = np.array([1, 1, 2, 0, 0, 1, 0, 0])
    foci, row = nf.foci_of(n, focus, 32.0)
    assert foci.to_numpy().tolist() == [[0, 2, 2, 1], [0, 1, 1, 1], [1, 1, 0, 0]]
    assert row.tolist() == [0, 0, 1, 2]

    g = nf.natural_groups(foci, row, n.slide[n.y == 1], 3)
    little, alone = g[nf.LITTLE], g[nf.ISOLATED]
    assert little.slide.tolist() == [0, 1]
    assert little.nuclei.tolist() == [3, 1]
    assert little.member.tolist() == [0, 0, 0, 1]
    assert [s.tolist() for _, s in little.sizes] == [[2, 2, 1, 1], [3, 3, 3, 1]]
    assert (alone.slide.tolist(), alone.nuclei.tolist()) == ([1], [1])
    assert alone.member.tolist() == [-1, -1, -1, 0]
    assert [r for r, _ in alone.sizes] == [nf.EVERYTHING, nf.NEARBY]


def test_recall_of_pieces_is_linear_in_the_logarithm() -> None:
    curves = pd.DataFrame(
        {
            "curve": "a",
            "surroundings_replaced": ["all", "all", "all", "450 um"],
            "piece_nuclei": [20, 5, 10, 5],
            "recall": [0.8, 0.0, 0.4, 1.0],
        }
    )
    got = nf.recall_of_pieces(curves, "a", "all", np.array([1, 5, 10 * 2**0.5, 99]))
    assert np.allclose(got, [0, 0, 0.6, 0.8])
    with pytest.raises(AssertionError):
        nf.recall_of_pieces(curves, "b", "all", np.array([5]))


def test_groups_count_once_and_slides_are_resampled() -> None:
    member = np.array([0, 0, 0, 0, 1, 2, 2, -1])
    values = np.array([1.0, 1, 1, 0, 0, 1, 0, 9])
    recall = nf.per_group(values, member, 3)
    assert recall.tolist() == [0.75, 0, 0.5]
    W = np.array([[1.0, 1, 0], [2, 0, 1], [0, 0, 3]])  # the third slide holds no group
    x = nf.over_slides(recall, np.array([0, 0, 1]), W)
    assert np.allclose(x[:3], [1.25 / 3, 1.25 / 3, 0.375])
    assert np.isnan(x[3])


def test_rank_correlation_by_column() -> None:
    x = np.array([[1.0, 3], [2, 2], [3, 1], [4, 0]])
    y = np.array([[10.0, 1], [20, 2], [30, 3], [40, 4]])
    assert np.allclose(nf.rank_correlation(x, y), [1, -1])


def test_surroundings_are_weighted_to_the_isolated_foci() -> None:
    with initialize_config_dir(str(REPO / "configs"), version_base=None):
        config = compose(
            "postprocessing",
            overrides=[
                "+postprocessing=context_paper/natural_foci",
                "natural.focus_size_bins=[1,3,9]",
            ],
        )
    # two sizes (2 and 4 nuclei); three of the four isolated foci are small
    foci = pd.DataFrame(
        {
            "slide": [0, 0, 1, 1, 0, 0, 0, 0, 0, 1],
            "nuclei": [2, 2, 2, 4, 2, 4, 2, 4, 2, 4],
            "others": 5,
            "carcinoma": [0, 0, 0, 0, 1, 1, 2, 2, 5, 5],
        }
    )
    focus_of = np.repeat(np.arange(len(foci)), foci["nuclei"])
    rate = dict.fromkeys(config.natural.models, 0.0)
    readings = {}
    for name in rate:
        # with context: every focus with carcinoma all around it, half of the others
        full = np.isin(focus_of, [8, 9]) & bool(config.natural.models[name].context)
        half = np.arange(len(focus_of)) % 2 == 0
        z = np.where(full | half, 1.0, -1.0)
        readings[name] = nf.Reading(z, np.zeros(0), 0.0, 0.5)
    t = nf.surroundings_table(config, foci, focus_of, readings, np.ones((2, 2)))
    of = t[t["model"] == "order_16"].set_index("carcinoma_around")
    assert of["foci"].dropna().tolist() == [4, 2, 2, 2]
    assert of.loc["none", "recall"] == pytest.approx(0.5)
    assert of.loc["50 to 100 %", "recall"] == pytest.approx(1)
    beyond = "50 to 100 % minus none, beyond the tokens alone"
    assert of.loc[beyond, ["recall", "lo", "hi"]].tolist() == pytest.approx([0.5] * 3)
    alone = t[t["model"] == "outline_self"].set_index("carcinoma_around")
    assert alone.loc["50 to 100 % minus none", "recall"] == pytest.approx(0)


def test_the_rate_is_the_same_on_the_chosen_slides() -> None:
    # slide 0: ten nuclei, slide 1: two; slide 2 is not chosen
    z = np.r_[np.arange(10.0), [20, 0.5], np.full(5, 99)]
    slide = np.r_[np.zeros(10, int), [1, 1], np.full(5, 2)]
    chosen = np.array([True, True, False])
    t = nf.rate_threshold(z, slide, chosen, 0.3)
    called = nf.per_group((z >= t).astype(float), slide, 3)
    assert t == 9
    assert called[chosen].mean() == pytest.approx(0.3)
    # one more nucleus of slide 0 adds a tenth of its rate, a twentieth of the mean
    assert nf.rate_threshold(z, slide, chosen, 0.35) == 8


def test_separation_inside_a_slide_and_between_slides() -> None:
    with initialize_config_dir(str(REPO / "configs"), version_base=None):
        config = compose(
            "postprocessing",
            overrides=[
                "+postprocessing=context_paper/natural_foci",
                "natural.min_benign=2",
                "natural.separation.carcinoma_per_slide=3",
            ],
        )
    # slides 0 and 1 hold little carcinoma, 2 more, 3 none; slide 1 has too little benign
    # epithelium. Every slide's scores are shifted by ten times its number.
    slide = np.array([0, 0, 1, 2, 2, 2])
    benign_slide = np.array([0, 0, 1, 2, 2, 3, 3])
    carcinoma = np.array([1.0, 3, 11, 22, 24, 26])
    benign = np.array([0.0, 2, 10, 21, 25, 30, 32])
    kinds = {
        nf.LITTLE: np.array([True, True, False, False]),
        nf.MORE: np.array([False, False, True, False]),
        nf.NONE: np.array([False, False, False, True]),
    }
    sides = nf.sides_of(config, kinds, slide, benign_slide)
    assert [sides.slides[k].tolist() for k in kinds] == [[0], [2], [3]]
    assert sides.carcinoma[nf.LITTLE].tolist() == [0, 1]
    assert sorted(sides.carcinoma[nf.MORE].tolist()) == [3, 4, 5]
    W = np.array([[1.0, 1, 1, 1], [2, 0, 1, 1]])
    x = nf.separation(sides, nf.Reading(carcinoma, benign, 0.0, 0.0), W)
    # slide 0: 1 and 3 against 0 and 2; slide 2: 22, 24 and 26 against 21 and 25
    assert x[nf.LITTLE, nf.SAME_SLIDE].tolist() == [0.75, 0.75, 0.75]
    assert x[nf.MORE, nf.SAME_SLIDE] == pytest.approx([4 / 6] * 3)
    # the shift decides between the slides
    assert x[nf.LITTLE, nf.NONE].tolist() == [0, 0, 0]
    assert x[nf.LITTLE, nf.MORE].tolist() == [0, 0, 0]
    assert x[nf.MORE, nf.NONE].tolist() == [0, 0, 0]
    # ties count half, and the shift of a slide changes nothing inside it
    tied = nf.Reading(carcinoma - slide * 10, np.array([0.0, 3, 0, 1, 5, 2, 2]), 0, 0)
    y = nf.separation(sides, tied, W)
    assert y[nf.LITTLE, nf.SAME_SLIDE][0] == pytest.approx((1 + 1 + 0.5) / 4)
    assert y[nf.MORE, nf.SAME_SLIDE][0] == pytest.approx(4 / 6)
    assert y[nf.MORE, nf.NONE][0] == pytest.approx((0.5 + 1 + 1) / 3)

    readings = dict.fromkeys(config.natural.models, tied)
    readings["outline_exact24"] = nf.Reading(carcinoma, benign, 0.0, 0.0)
    t = nf.separation_table(config, kinds, slide, benign_slide, readings, W)
    assert len(t) == len(nf.SEPARATIONS) * (
        len(config.natural.models) + len(config.natural.comparisons)
    )
    row = t[
        (t["model"] == "outline_blocks")
        & (t["minus"] == "outline_exact24")
        & (t["carcinoma_of_slides_with"] == nf.MORE)
        & (t["benign_epithelium_of"] == nf.NONE)
    ]
    assert row["auroc"].tolist() == pytest.approx([2.5 / 3])
    assert row["slides_with_carcinoma"].tolist() == [1]


def test_isolated_foci_by_the_carcinoma_elsewhere() -> None:
    with initialize_config_dir(str(REPO / "configs"), version_base=None):
        config = compose(
            "postprocessing",
            overrides=[
                "+postprocessing=context_paper/natural_foci",
                "natural.nuclei=[2,9]",
                "natural.elsewhere_bins=[0,10,inf]",
            ],
        )
    # the last focus is too small; the slides hold 5, 0 and 95 or more carcinoma nuclei elsewhere
    g = nf.Groups(
        np.array([0, 1, 2, 2]), np.array([5, 5, 5, 1]), np.zeros(0, int), ((), ())
    )
    recall = {"outline_dense_nopos": [0.0, 0.2, 0.9, 0], "outline_exact24": [0.8] * 4}
    values = {
        (nf.ISOLATED, name): {"recall": np.array(recall.get(name, [0.5] * 4))}
        for name in config.natural.models
    }
    total = np.array([10, 5, 100])
    t = nf.elsewhere_table(config, g, total, values, np.ones((2, 3)))
    dense = t[t["model"] == "outline_dense_nopos"]
    alone = dense[dense["minus"] == ""]
    assert alone["recall"].tolist() == pytest.approx([0.1, 0.9, 0.8])
    assert alone["foci"].dropna().tolist() == [2, 1]
    beyond = dense[dense["minus"] == "outline_exact24"]["recall"]
    assert beyond.tolist() == pytest.approx([-0.7, 0.1, 0.8])


def test_the_models_are_those_of_the_exchange_test() -> None:
    configs = {}
    with initialize_config_dir(str(REPO / "configs"), version_base=None):
        for name in ("natural_foci", "separation_by_distance"):
            override = f"+postprocessing=context_paper/{name}"
            configs[name] = compose("postprocessing", overrides=[override])
    models = configs["natural_foci"].natural.models
    others = configs["separation_by_distance"].separation.models
    assert set(models) == set(others)
    for name, m in models.items():
        runs = list(others[name].eval_runs)
        # the exchange test leaves out a seed of this model
        assert list(m.eval_runs) == (runs[1:] if name == "outline_exact24" else runs)
        assert len(m.thresholds) == len(m.eval_runs), name
        assert m.get("tokens_alone") in (None, "outline_self", "texture_self")
    natural = configs["natural_foci"].natural
    for c in natural.comparisons:
        assert {c.model, c.reference} <= set(models)
    for arm in natural.arms.values():
        assert all(models[name].context for name in arm)
