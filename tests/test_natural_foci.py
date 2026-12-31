"""The exchange test against natural small carcinoma, on small cases with known values."""

from itertools import product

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


def test_the_exchange_test_is_read_at_both_rates(monkeypatch) -> None:
    with initialize_config_dir(str(REPO / "configs"), version_base=None):
        override = "+postprocessing=context_paper/natural_foci"
        config = compose("postprocessing", overrides=[override])
    everything = float(config.sweep.all_radius_um)
    pieces = pd.DataFrame(
        {"condition": ["T2", "T2", "none"], "R_um": [everything, 450.0, 0.0]}
    )
    read = []

    def recall_tables(config, pt, units, weights, variants):
        read.append((pt["R_um"].tolist(), variants["model"]))
        rows = {"head": "model", "nuclei_set": ["piece", "piece", "core"]}
        rows |= {"condition": ["T2", "none", "T2"]}
        rows |= {"surroundings_replaced": ["all", "own", "all"]}
        recall = pd.DataFrame(rows | {"piece_nuclei": 5, "recall": [0.2, 0.9, 0.3]})
        recall["threshold"] = variants["model"]
        sizes = pd.DataFrame(rows | {"recall_level": 0.5, "critical_size": 100.0})
        return recall, sizes, {}

    monkeypatch.setattr(nf.ps, "sweep_dir", lambda config, name: REPO)
    monkeypatch.setattr(nf.pd, "read_parquet", lambda path: None)
    monkeypatch.setattr(nf.ps, "load_sweep", lambda config: (None, None))
    monkeypatch.setattr(nf.ps, "model_logits", lambda *a: (None, None, None))
    monkeypatch.setattr(nf.ps, "seed_mean", lambda z, seeds: None)
    monkeypatch.setattr(nf.ps, "piece_table", lambda *a: (pieces, None))
    monkeypatch.setattr(nf.ps, "recall_tables", recall_tables)
    monkeypatch.setattr(nf, "sweep_names", lambda config: {"a": "x", "b": "y"})
    # slide 0 holds no carcinoma and 35 benign epithelial nuclei, slide 1 is not chosen
    benign_slide = np.r_[np.zeros(35, int), np.ones(35, int)]
    z = np.r_[np.arange(35.0), np.full(35, 99.0)]
    readings = {
        k: nf.Reading(np.zeros(1), z, t, 0.9) for k, t in (("a", 1.5), ("b", 2.5))
    }
    kinds = {nf.NONE: np.array([True, False])}
    tables = nf.exchange_at_same_rate(
        config, kinds, benign_slide, readings, np.ones((3, 2))
    )

    assert set(tables) == {"recall_by_size_at_same_rate", "recovery_size_at_same_rate"}
    # the pieces with 450 um replaced are left out; a tenth of slide 0 is called from 31 on
    assert read == [([everything, 0.0], t) for t in (1.5, 31.0, 2.5, 31.0)]
    recall = tables["recall_by_size_at_same_rate"]
    assert recall.columns[:3].tolist() == ["model", "same_rate_on", "threshold"]
    assert {"head", "nuclei_set"}.isdisjoint(recall.columns)
    assert len(recall) == 2 * 2 * 2  # models, rates, the piece replaced and in its own
    own = recall[(recall["model"] == "b") & (recall["condition"] == "none")]
    assert own.set_index("same_rate_on")["threshold"].to_dict() == {
        nf.STATED: 2.5,
        nf.NONE: 31.0,
    }
    assert own["recall"].tolist() == [0.9, 0.9]
    sizes = tables["recovery_size_at_same_rate"]
    assert "condition" not in sizes
    assert len(sizes) == 2 * 2 and (sizes["surroundings_replaced"] == "all").all()
    assert sizes["threshold"].tolist() == [1.5, 31.0, 2.5, 31.0]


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
    assert np.isnan(
        x[nf.MORE, nf.OTHER_MORE]
    ).all()  # no other slide with more carcinoma
    # ties count half, and the shift of a slide changes nothing inside it
    tied = nf.Reading(carcinoma - slide * 10, np.array([0.0, 3, 0, 1, 5, 2, 2]), 0, 0)
    y = nf.separation(sides, tied, W)
    assert y[nf.LITTLE, nf.SAME_SLIDE][0] == pytest.approx((1 + 1 + 0.5) / 4)
    assert y[nf.MORE, nf.SAME_SLIDE][0] == pytest.approx(4 / 6)
    assert y[nf.MORE, nf.NONE][0] == pytest.approx((0.5 + 1 + 1) / 3)

    readings = dict.fromkeys(config.natural.models, tied)
    readings["outline_exact24"] = nf.Reading(carcinoma, benign, 0.0, 0.0)
    once = {name: nf.separation(sides, r, W) for name, r in readings.items()}
    t = nf.separation_table(config, sides, once)
    assert len(t) == (len(nf.SEPARATIONS) + len(nf.BETWEEN_POPULATIONS)) * (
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


def test_separation_against_the_other_slides_with_carcinoma() -> None:
    with initialize_config_dir(str(REPO / "configs"), version_base=None):
        config = compose(
            "postprocessing",
            overrides=[
                "+postprocessing=context_paper/natural_foci",
                "natural.min_benign=1",
            ],
        )
    # slides 0, 1 and 2 hold more carcinoma, slide 3 none, slide 4 little
    slide = np.array([0, 0, 1, 2, 2, 4])
    benign_slide = np.array([0, 1, 1, 2, 2, 3, 4])
    carcinoma = np.array([1.0, 3, 7, 3, 10, 50])
    benign = np.array([2.0, 4, 6, -1, 20, 100, 40])
    kinds = {
        nf.LITTLE: np.array([False, False, False, False, True]),
        nf.MORE: np.array([True, True, True, False, False]),
        nf.NONE: np.array([False, False, False, True, False]),
    }
    sides = nf.sides_of(config, kinds, slide, benign_slide)
    W = np.array([[1.0, 1, 1, 1, 1], [2, 0, 1, 1, 1]])
    x = nf.separation(sides, nf.Reading(carcinoma, benign, 0.0, 0.0), W)
    # the carcinoma of a slide (row) against the benign epithelium of a slide (column):
    #   [[0.5, 0, 0.5], [1, 1, 0.5], [1, 0.5, 0.5]]
    # inside a slide the diagonal counts, against the other slides everything beside it
    assert x[nf.MORE, nf.SAME_SLIDE] == pytest.approx([2 / 3, 2 / 3, 0.5])
    # second resample: slide 0 twice and slide 2 once; slide 0 is not paired with itself
    assert x[nf.MORE, nf.OTHER_MORE] == pytest.approx([3.5 / 6, 3.5 / 6, 0.75])
    gain = nf.between_populations(x)
    name = "other slides with more carcinoma minus the same slide"
    assert gain[nf.MORE, name] == pytest.approx([3.5 / 6 - 2 / 3] * 2 + [0.25])
    assert list(gain) == [
        (nf.MORE, "slides with no carcinoma minus the same slide"),
        (nf.MORE, name),
        (nf.MORE, "slides with no carcinoma minus other slides with more carcinoma"),
    ]


def test_slide_wins_hold_every_pair_of_the_pooled_score() -> None:
    rng = np.random.default_rng(0)
    # carcinoma on the slides 0 to 3, benign epithelium on 1 to 5; few values, so many ties
    slide, benign_slide = rng.integers(0, 4, 60), rng.integers(1, 6, 80)
    carcinoma = rng.integers(0, 8, 60).astype(float)
    benign = rng.integers(0, 8, 80).astype(float)
    reading = nf.Reading(carcinoma, benign, 0.0, 0.0)
    wins = nf.slide_wins(reading, slide, benign_slide, 6)
    higher = (carcinoma[:, None] > benign) + 0.5 * (carcinoma[:, None] == benign)
    for s, t in product(range(6), range(6)):
        assert wins[s, t] == higher[np.ix_(slide == s, benign_slide == t)].sum()
    # every pair lies in one cell: together the cells are the pooled AUROC
    positive = np.r_[np.ones(60, bool), np.zeros(80, bool)]
    assert wins.sum() == sbd.wins_of(np.r_[carcinoma, benign], positive)


def pooled_case() -> tuple[np.ndarray, np.ndarray, nf.Reading, np.ndarray]:
    """Slides 0 and 1 hold carcinoma, slide 2 holds none.

    The pairs that the carcinoma of a slide (row) wins against the benign epithelium of a slide
    (column), and their number:  [[1, 0, 2.5], [1, 1, 2]]  of  [[2, 4, 4], [1, 2, 2]].
    """
    slide, benign_slide = np.array([0, 0, 1]), np.array([0, 1, 1, 2, 2])
    reading = nf.Reading(np.array([1.0, 3, 5]), np.array([2.0, 4, 6, 0, 3]), 0.0, 0.0)
    return slide, benign_slide, reading, np.array([[1.0, 1, 1], [2, 0, 1]])


def test_the_pooled_score_by_the_slide_of_the_benign_nucleus() -> None:
    slide, benign_slide, reading, W = pooled_case()
    wins = nf.slide_wins(reading, slide, benign_slide, 3)
    assert wins.tolist() == [[1, 0, 2.5], [1, 1, 2], [0, 0, 0]]
    parts = nf.pooled_parts(wins, slide, benign_slide, W)
    # the test set, the same again, then slide 0 twice (not paired with itself) and slide 2
    assert parts[nf.SAME_SLIDE][0].tolist() == [2, 2, 2]
    assert parts[nf.SAME_SLIDE][1].tolist() == [4, 4, 4]
    assert parts[nf.POOLED_OTHER][0].tolist() == [1, 1, 0]
    assert parts[nf.POOLED_OTHER][1].tolist() == [5, 5, 0]
    assert parts[nf.POOLED_WITHOUT][0].tolist() == [4.5, 4.5, 5]
    assert parts[nf.POOLED_WITHOUT][1].tolist() == [6, 6, 8]
    assert parts[nf.POOLED_WITH][0].tolist() == [3, 3, 2]
    assert parts[nf.POOLED_ALL][0].tolist() == [7.5, 7.5, 7]
    assert parts[nf.POOLED_ALL][1].tolist() == [15, 15, 12]

    with initialize_config_dir(str(REPO / "configs"), version_base=None):
        override = "+postprocessing=context_paper/natural_foci"
        config = compose("postprocessing", overrides=[override])
    shifted = nf.Reading(reading.carcinoma + 10, reading.benign, 0.0, 0.0)
    readings = {"outline_exact24": reading, "outline_blocks": shifted}
    t, of_model = nf.pooled_table(config, slide, benign_slide, readings, W)
    assert len(t) == 5 * (2 + 1)  # populations, two models and their comparison
    own = t[(t["model"] == "outline_exact24") & (t["minus"] == "")]
    own = own.set_index("benign_epithelium_of")
    assert own["auroc"].to_dict() == pytest.approx(
        {
            nf.POOLED_ALL: 0.5,
            nf.SAME_SLIDE: 0.5,
            nf.POOLED_OTHER: 0.2,
            nf.POOLED_WITH: 3 / 9,
            nf.POOLED_WITHOUT: 0.75,
        }
    )
    assert own["share_of_pairs"].to_dict() == pytest.approx(
        {
            nf.POOLED_ALL: 1,
            nf.SAME_SLIDE: 4 / 15,
            nf.POOLED_OTHER: 5 / 15,
            nf.POOLED_WITH: 9 / 15,
            nf.POOLED_WITHOUT: 6 / 15,
        }
    )
    # the score against all benign epithelium is the mix of its two parts at the test set's share
    assert own.loc[nf.POOLED_ALL, "auroc"] == pytest.approx(0.6 * 3 / 9 + 0.4 * 0.75)
    gain = t[(t["model"] == "outline_blocks") & (t["minus"] == "outline_exact24")]
    assert gain["auroc"].tolist() == pytest.approx([0.5, 0.5, 0.8, 6 / 9, 0.25])
    assert of_model["outline_blocks"][nf.POOLED_ALL].tolist() == [1, 1, 1]


def test_the_separation_by_the_share_of_slides_without_carcinoma() -> None:
    with initialize_config_dir(str(REPO / "configs"), version_base=None):
        config = compose(
            "postprocessing",
            overrides=[
                "+postprocessing=context_paper/natural_foci",
                "natural.separation.share_steps=4",
            ],
        )
    flat = np.ones(3)
    # against the slides with carcinoma and against those without: test set, two resamples
    ends = {
        "outline_exact24": (0.9 * flat, 0.94 * flat),
        "outline_blocks": (np.array([0.86, 0.88, 0.91]), 0.96 * flat),
    }
    t = nf.share_table(config, {nf.ONCE: ends})
    assert len(t) == 5 * (2 + 1) and set(t["weighting"]) == {nf.ONCE}
    blocks = t[(t["model"] == "outline_blocks") & (t["minus"] == "")]
    assert blocks["share_without_carcinoma"].tolist() == [0, 0.25, 0.5, 0.75, 1]
    assert blocks["auroc"].tolist() == pytest.approx([0.86, 0.885, 0.91, 0.935, 0.96])
    gain = t[(t["model"] == "outline_blocks") & (t["minus"] == "outline_exact24")]
    assert gain["auroc"].tolist() == pytest.approx([-0.04, -0.025, -0.01, 0.005, 0.02])

    # the lines cross at 0.04 / 0.06, in the first resample at 0.5 and not in the second
    c = nf.crossing_table(config, {nf.ONCE: ends, nf.POOLED: ends}, {nf.POOLED: 0.4})
    assert c["weighting"].tolist() == [nf.ONCE, nf.POOLED]
    assert (c["model"] == "outline_blocks").all()
    assert (c["minus"] == "outline_exact24").all()
    assert c["at_share_0"].tolist() == pytest.approx([-0.04] * 2)
    assert c["at_share_1"].tolist() == pytest.approx([0.02] * 2)
    assert c["share"].tolist() == pytest.approx([2 / 3] * 2)
    assert c["lo"].tolist() == pytest.approx([0.5] * 2)
    assert c["hi"].tolist() == pytest.approx([0.5] * 2)
    assert c["resamples_with_a_crossing"].tolist() == [0.5, 0.5]
    assert np.isnan(c["share_in_test_set"].iloc[0])
    assert c["share_in_test_set"].iloc[1] == 0.4
    # a model that is ahead at both ends has no crossing
    ahead = {"outline_exact24": ends["outline_exact24"], "outline_blocks": (flat, flat)}
    none = nf.crossing_table(config, {nf.ONCE: ahead}, {})
    assert none["share"].isna().all() and none[
        "resamples_with_a_crossing"
    ].tolist() == [0]

    # the two weightings read the pairs of `separation` and of the pooled score
    once = {"m": {(nf.MORE, nf.OTHER_MORE): 1, (nf.MORE, nf.NONE): 2}}
    pooled = {"m": {nf.POOLED_WITH: 3, nf.POOLED_WITHOUT: 4}}
    assert nf.share_ends(once, pooled) == {
        nf.ONCE: {"m": (1, 2)},
        nf.POOLED: {"m": (3, 4)},
    }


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
    assert set(models) <= set(
        others
    )  # the separation also reads the models of the arms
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


def test_the_shares_below_ranked_scores_are_those_of_each_score() -> None:
    rng = np.random.default_rng(0)
    for many, few in ((500, 40), (7, 300), (1, 5), (50, 1)):
        # scores with ties, inside and between the two sides
        z = rng.integers(0, 12, many).astype(np.float64)
        ordered = np.sort(rng.integers(-2, 14, few).astype(np.float64))
        order = np.argsort(z, kind="stable")
        ranked = nf.shares_below(ordered, z[order])
        assert np.array_equal(ranked, nf.share_below(ordered, z[order]))
        back = np.argsort(order, kind="stable")
        assert np.array_equal(ranked[back], nf.share_below(ordered, z))
