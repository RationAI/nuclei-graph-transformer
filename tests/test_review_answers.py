"""The reading of the pathologist's returned form, on small cases with known values."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig, OmegaConf
from scipy.stats import binomtest

import postprocessing.context_paper.natural_foci as nf
import postprocessing.context_paper.review_answers as ra
import postprocessing.context_paper.review_regions as rr
import postprocessing.context_paper.separation_by_distance as sbd
from postprocessing.common import REPO


def composed(name: str) -> DictConfig:
    with initialize_config_dir(str(REPO / "configs"), version_base=None):
        return compose(
            "postprocessing", overrides=[f"+postprocessing=context_paper/{name}"]
        )


def rule(**changed: object) -> DictConfig:
    return OmegaConf.merge(composed("review_answers").review_answers, changed)


def form_text(rows: list[tuple], delimiter: str = ",") -> str:
    lines = [delimiter.join(rr.FORM_COLUMNS)]
    lines += [delimiter.join(str(v) for v in row) for row in rows]
    return "\n".join(lines) + "\n"


def key_of(kinds: list[str]) -> pd.DataFrame:
    """A key with one place per entry, every place on a slide of its own."""
    carcinoma = {
        rr.AMONG_BENIGN,
        rr.BESIDE_BENIGN,
        rr.LITTLE_CARCINOMA,
        rr.ONLY_CARCINOMA,
    }
    return pd.DataFrame(
        {
            "alias": [f"S{i + 1:03d}" for i in range(len(kinds))],
            "item": np.arange(1, len(kinds) + 1),
            "kind": kinds,
            "label": [rr.CARCINOMA if k in carcinoma else rr.BENIGN for k in kinds],
        }
    )


def answered(key: pd.DataFrame, answers: list[str]) -> pd.DataFrame:
    form = pd.DataFrame(
        {
            "alias": key["alias"],
            "item": key["item"],
            "answer": answers,
            "certainty": np.nan,
            "comment": "",
        }
    )
    return ra.joined(key, form)


def test_the_committed_config_keeps_the_rule_of_the_places() -> None:
    config, places = composed("review_answers"), composed("review_regions")
    assert list(config.kinds) == ["validation", "test"]
    assert config.review == places.review
    assert config.reach_by_token == composed("reach_by_token").reach_by_token
    r = config.review_answers
    assert (r.controls_confirmed, r.mixed_confirmed) == (0.9, 0.75)
    # every kind of the rule is a control or is read by itself
    assert set(ra.CONTROLS) < set(rr.KINDS)


def test_the_form_is_read_with_either_delimiter(tmp_path: Path) -> None:
    rows = [
        ("S001", 1, " Yes ", 5, "Gleason 3"),
        ("S001", 2, "cannot  tell", "", ""),
        ("S002", 3, "", "", ""),
        ("S003", 4, "NO", 2, "atrophy"),
    ]
    for delimiter, start in ((",", ""), (";", "\ufeff"), ("\t", "")):
        path = tmp_path / "form.csv"
        path.write_text(start + form_text(rows, delimiter), encoding="utf-8")
        form = ra.read_form(path)
        assert form["alias"].tolist() == ["S001", "S001", "S002", "S003"]
        assert form["item"].tolist() == [1, 2, 3, 4]
        assert form["answer"].tolist() == [ra.YES, ra.UNSURE, ra.EMPTY, ra.NO]
        assert form["certainty"].fillna(0).tolist() == [5, 0, 0, 2]
        assert form["comment"].tolist() == ["Gleason 3", "", "", "atrophy"]


def test_a_comment_may_hold_the_delimiter(tmp_path: Path) -> None:
    path = tmp_path / "form.csv"
    path.write_text(form_text([("S001", 1, "both", 3, '"3+4, cribriform; small"')]))
    form = ra.read_form(path)
    assert form["answer"].tolist() == [ra.BOTH]
    assert form["comment"].tolist() == ["3+4, cribriform; small"]


def test_what_is_not_an_answer_stops_the_reading(tmp_path: Path) -> None:
    path = tmp_path / "form.csv"
    path.write_text(form_text([("S001", 1, "probably", 3, "")]))
    with pytest.raises(AssertionError, match="probably"):
        ra.read_form(path)
    path.write_text(form_text([("S001", 1, "yes", 7, "")]))
    with pytest.raises(AssertionError, match="certainty"):
        ra.read_form(path)
    path.write_text("slide,item,answer\nS001,1,yes\n")
    with pytest.raises(AssertionError, match="columns of the form"):
        ra.read_form(path)


def test_the_form_holds_the_places_of_the_key() -> None:
    key = key_of([rr.ONLY_CARCINOMA, rr.ONLY_BENIGN])
    form = pd.DataFrame({"alias": key["alias"], "item": key["item"]})
    form = form.assign(answer=[ra.YES, ra.YES], certainty=np.nan, comment="")
    joined = ra.joined(key, form)
    # yes confirms carcinoma and contradicts benign
    assert joined["confirmed"].tolist() == [True, False]
    with pytest.raises(AssertionError, match="other places"):
        ra.joined(key, form.iloc[:1])
    with pytest.raises(AssertionError, match="twice"):
        ra.joined(key, pd.concat([form, form.iloc[:1]]))


def test_the_wilson_interval() -> None:
    for k, n in ((9, 10), (0, 20), (27, 30), (15, 20)):
        expected = binomtest(k, n).proportion_ci(0.95, method="wilson")
        assert ra.wilson(k, n, 0.95) == pytest.approx((expected.low, expected.high))
    assert np.isnan(ra.wilson(0, 0, 0.95)).all()


def test_the_controls_are_read_together() -> None:
    # 30 control places, 10 of each kind; 27 confirmed: at the bound of 9 in 10
    kinds = [k for k in ra.CONTROLS for _ in range(10)]
    key = key_of(kinds)
    right = key["label"].map(ra.CONFIRMS).tolist()
    wrong = [ra.NO if a == ra.YES else ra.YES for a in right]
    answers = right.copy()
    answers[0], answers[10], answers[20] = wrong[0], ra.BOTH, ra.UNSURE
    table = ra.confirmed_table(answered(key, answers), rule()).set_index("places_of")
    together = table.loc[ra.ALL_CONTROLS]
    assert (together["places"], together["answered"], together["confirmed"]) == (
        30,
        30,
        27,
    )
    assert together["share_confirmed"] == pytest.approx(0.9)
    assert together["read"] == ra.HOLDS
    # a control kind has its counts and no rule of its own
    one = table.loc[rr.ONLY_CARCINOMA]
    assert (one[ra.YES], one[ra.NO], one["confirmed"], one["read"]) == (9, 1, 9, "")
    assert table.loc[rr.ONLY_BENIGN_FREE, ra.BOTH] == 1
    assert table.loc[rr.ONLY_BENIGN, ra.UNSURE] == 1
    # one more place that is not confirmed: below the bound
    answers[1] = wrong[1]
    table = ra.confirmed_table(answered(key, answers), rule()).set_index("places_of")
    assert table.loc[ra.ALL_CONTROLS, "confirmed"] == 26
    assert table.loc[ra.ALL_CONTROLS, "read"] == ra.FAILS


def test_every_other_kind_is_read_by_itself() -> None:
    kinds = [rr.AMONG_BENIGN] * 5 + [rr.LITTLE_CARCINOMA] * 4 + [rr.AMONG_CARCINOMA] * 2
    key = key_of(kinds)
    answers = [
        ra.YES,
        ra.YES,
        ra.YES,
        ra.NO,
        ra.EMPTY,
    ]  # 3 of the 4 answered: at the bound
    answers += [
        ra.YES,
        ra.YES,
        ra.BOTH,
        ra.UNSURE,
    ]  # 2 of 4: both and cannot tell count
    answers += [ra.EMPTY, ra.EMPTY]  # nothing answered
    table = ra.confirmed_table(answered(key, answers), rule()).set_index("places_of")
    among = table.loc[rr.AMONG_BENIGN]
    assert (among["places"], among["answered"], among[ra.EMPTY]) == (5, 4, 1)
    assert (among["confirmed"], among["read"]) == (3, ra.CONFIRMED)
    assert (among["lo"], among["hi"]) == pytest.approx(ra.wilson(3, 4, 0.95))
    little = table.loc[rr.LITTLE_CARCINOMA]
    assert (little["confirmed"], little["share_confirmed"]) == (2, 0.5)
    assert little["read"] == ra.LIMITED
    none = table.loc[rr.AMONG_CARCINOMA]
    assert (none["answered"], none["read"]) == (0, ra.NOT_READ)
    assert np.isnan(none["share_confirmed"])
    # a kind without places is listed with zeros
    assert table.loc[rr.BESIDE_BENIGN, "places"] == 0
    assert table.loc[ra.ALL_CONTROLS, "read"] == ra.NOT_READ
    assert list(table.index) == [*rr.KINDS, ra.ALL_CONTROLS]


def nuclei() -> sbd.Nuclei:
    """Two slides with six nuclei each on a line, 10 um apart; the last of each is stroma."""
    xy = np.stack([np.tile(np.arange(6) * 10.0, 2), np.zeros(12)], axis=1)
    y = np.array([1, 1, 1, 0, 0, 0] * 2, np.int8)
    epithelium = np.array([False, False, False, True, True, False] * 2)
    return sbd.Nuclei(
        ["a", "b"],
        np.repeat([0, 1], 6),
        np.arange(100, 112).astype(np.uint64),
        np.ones(12, bool),
        xy,
        y,
        {nf.EPITHELIUM: epithelium},
        np.ones((1, 2)),
        [],
    )


def test_a_circle_holds_the_epithelial_nuclei_around_its_centre() -> None:
    n = nuclei()
    key = pd.DataFrame(
        {
            "item": [1, 2],
            "slide_id": ["b", "a"],
            "key": [f"{107:016x}", f"{104:016x}"],
            "inside": [3, 2],
        }
    )
    # around the nucleus at 10 um of slide b: 0, 10 and 20; around the benign nucleus at 40 um
    # of slide a: 30 and 40, since the nucleus at 50 is stroma
    rows = ra.circles(n, key, 10.5)
    assert [r.tolist() for r in rows] == [[6, 7, 8], [3, 4]]
    with pytest.raises(AssertionError, match="another circle"):
        ra.circles(n, key.assign(inside=[3, 3]), 10.5)
    with pytest.raises(AssertionError, match="centre"):  # stroma is no centre
        ra.circles(n, key.assign(key=[f"{107:016x}", f"{105:016x}"]), 10.5)


def test_the_share_called_in_a_circle() -> None:
    z = np.array([0.0, 1.0, 2.0, 3.0])
    rows = [np.array([0, 1, 2, 3]), np.array([2]), np.array([0, 1])]
    assert ra.called_share(z, 2.0, rows).tolist() == [0.5, 1.0, 0.0]


def test_calls_by_answer_and_the_reach_paired_by_place() -> None:
    key = key_of([rr.AMONG_BENIGN] * 3 + [rr.ONLY_BENIGN])
    key["alias"] = ["S001", "S001", "S002", "S003"]
    answers = answered(key, [ra.YES, ra.YES, ra.NO, ra.NO])
    calls = {
        ("outlines", 1): np.array([0.8, 0.6, 0.2, 0.1]),
        ("outlines", 85): np.array([0.4, 0.4, 0.3, 0.1]),
        ("texture", 1): np.array([1.0, 0.8, 0.0, 0.0]),
        ("texture", 85): np.array([1.0, 0.6, 0.0, 0.0]),
    }
    of_model, of_reach = ra.call_tables(answers, calls, rule(resamples=200))
    by = ["kind", "answer", "token", "dilation"]
    called = of_model.set_index(by)["called"]
    assert called[rr.AMONG_BENIGN, ra.YES, "outlines", 1] == pytest.approx(0.7)
    assert called[rr.AMONG_BENIGN, ra.YES, "outlines", 85] == pytest.approx(0.4)
    assert called[rr.AMONG_BENIGN, ra.NO, "outlines", 85] == pytest.approx(0.3)
    assert called[rr.ONLY_BENIGN, ra.NO, "texture", 1] == 0.0
    reach = of_reach.set_index(["kind", "answer", "token"])
    assert reach.loc[
        (rr.AMONG_BENIGN, ra.YES, "outlines"), "long_minus_short"
    ] == pytest.approx(-0.3)
    assert reach.loc[
        (rr.AMONG_BENIGN, ra.YES, "texture"), "long_minus_short"
    ] == pytest.approx(-0.1)
    # the two places with yes lie on one slide: no interval; the kinds in the rule's order
    yes = of_model[of_model["answer"] == ra.YES]
    assert (yes["places"] == 2).all() and (yes["slides"] == 1).all()
    assert yes[["lo", "hi"]].isna().all(axis=None)
    assert of_reach["kind"].drop_duplicates().tolist() == [
        rr.AMONG_BENIGN,
        rr.ONLY_BENIGN,
    ]
    assert of_reach.loc[of_reach["kind"] == rr.AMONG_BENIGN, "answer"].tolist() == [
        ra.YES,
        ra.YES,
        ra.NO,
        ra.NO,
    ]
    again = ra.call_tables(answers, calls, rule(resamples=200))
    pd.testing.assert_frame_equal(of_model, again[0])
    pd.testing.assert_frame_equal(of_reach, again[1])


def test_the_interval_over_slides() -> None:
    r, rng = rule(resamples=4000), np.random.default_rng(0)
    x = np.array([0.0, 0.0, 1.0, 1.0])
    # two slides that hold two equal places each: the mean of a resample is 0, 0.5 or 1
    lo, hi = ra.slide_interval(x, np.array(["a", "a", "b", "b"]), r, rng)
    assert (lo, hi) == (0.0, 1.0)
    # twenty slides with a place each, half of them called: the interval lies around the mean
    lo, hi = ra.slide_interval(np.tile([0.0, 1.0], 10), np.arange(20), r, rng)
    assert 0.2 < lo < 0.45 and 0.55 < hi < 0.8
    assert np.isnan(ra.slide_interval(x, np.array(["a"] * 4), r, rng)).all()
