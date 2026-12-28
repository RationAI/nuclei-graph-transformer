"""The places for the pathologist's review, on small cases with known values."""

import json

import numpy as np
import pandas as pd
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig, OmegaConf

import postprocessing.context_paper.natural_foci as nf
import postprocessing.context_paper.review_regions as rr
import postprocessing.context_paper.separation_by_distance as sbd
from postprocessing.common import REPO


def rule(**changed: object) -> DictConfig:
    with initialize_config_dir(str(REPO / "configs"), version_base=None):
        override = "+postprocessing=context_paper/review_regions"
        config = compose("postprocessing", overrides=[override])
    return OmegaConf.merge(config.review, changed)


def test_the_committed_rule_names_every_kind() -> None:
    r = rule()
    assert set(r.wanted) == set(rr.KINDS)
    assert sum(r.wanted.values()) == 110
    assert r.circle_um < r.beside_um < r.around_um < r.far_um


def test_one_centre_per_square() -> None:
    # squares of 10: two nuclei in the first (the second is nearer to its middle), one in the
    # next along x, one in the square above the first
    xy = np.array([[1.0, 1.0], [4.0, 6.0], [12.0, 3.0], [9.0, 19.0]])
    assert rr.centres(xy, 10.0).tolist() == [1, 2, 3]
    assert rr.centres(xy, 100.0).tolist() == [3]  # the nearest to (50, 50)


def test_counts_and_distances_without_nuclei() -> None:
    points, none = np.array([[0.0, 0.0], [3.0, 4.0]]), np.zeros((0, 2))
    assert rr.within(points, points, 5.0).tolist() == [2, 2]
    assert rr.within(points, none, 5.0).tolist() == [0, 0]
    assert rr.nearest(points, np.array([[0.0, 1.0]])).round(3).tolist() == [1.0, 4.243]
    assert np.isinf(rr.nearest(points, none)).all()


def test_a_place_holds_one_label() -> None:
    # nuclei on a line, 10 um apart: five carcinoma, then six benign
    xy = np.stack([np.arange(11) * 10.0, np.zeros(11)], axis=1)
    carcinoma = np.arange(11) < 5
    r = rule(grid_um=10, circle_um=10.5, circle_nuclei=3, around_um=30.5)
    p = rr.places_of(xy, carcinoma, r)
    # the ends hold two nuclei, the circles around 40 and 50 hold both labels
    assert p["nucleus"].tolist() == [1, 2, 3, 6, 7, 8, 9]
    assert p["label"].tolist() == [rr.CARCINOMA] * 3 + [rr.BENIGN] * 4
    assert (p["inside"] == 3).all()
    # around the nucleus at 20: 0 and 40 (carcinoma) and 50 (benign); at 60: 30, 40, 80, 90
    assert p["around"].tolist() == [2, 3, 4, 4, 4, 3, 2]
    assert p["carcinoma_around"].tolist() == [2, 2, 2, 2, 1, 0, 0]
    assert p["other_um"].tolist() == [40, 30, 20, 20, 30, 40, 50]
    assert p[["x_um", "y_um"]].to_numpy().tolist() == xy[p["nucleus"]].tolist()

    assert len(rr.places_of(xy, np.zeros(11, bool), rule(circle_nuclei=20))) == 0
    assert len(rr.places_of(np.zeros((0, 2)), np.zeros(0, bool), r)) == 0
    alone = rr.places_of(xy, np.zeros(11, bool), r)  # no carcinoma on the slide
    assert np.isinf(alone["other_um"]).all()
    assert (alone["carcinoma_around"] == 0).all()


def place(label: str, around: int, carcinoma: int, other: float) -> dict:
    return {
        "label": label,
        "around": around,
        "carcinoma_around": carcinoma,
        "other_um": other,
    }


def test_the_kinds() -> None:
    r = rule()
    c, b = rr.CARCINOMA, rr.BENIGN
    p = pd.DataFrame(
        [
            place(c, 100, 10, 60.0),  # nearly no carcinoma around
            place(c, 100, 11, 60.0),  # 11 %: neither few nor mixed
            place(c, 99, 0, 60.0),  # too few nuclei around
            place(b, 200, 180, 80.0),  # nearly all carcinoma around
            place(b, 200, 179, 80.0),
            place(c, 100, 25, 100.0),  # both around, the other label beside the circle
            place(b, 100, 75, 100.0),
            place(c, 100, 50, 100.5),  # the other label is too far
            place(b, 100, 76, 60.0),
            place(c, 300, 300, 400.0),  # control: carcinoma only
            place(c, 299, 299, 400.0),
            place(b, 300, 0, 1000.5),  # control: benign, far from carcinoma
            place(b, 300, 0, 1000.0),
            place(b, 300, 0, np.inf),
        ]
    )
    more = rr.kind_of(p, nf.MORE, r).tolist()
    assert more == [
        rr.AMONG_BENIGN,
        "",
        "",
        rr.AMONG_CARCINOMA,
        "",
        rr.BESIDE_BENIGN,
        rr.BESIDE_CARCINOMA,
        "",
        "",
        rr.ONLY_CARCINOMA,
        "",
        rr.ONLY_BENIGN,
        "",
        rr.ONLY_BENIGN,
    ]
    # on a slide with little carcinoma every carcinoma place is of that kind
    little = rr.kind_of(p, nf.LITTLE, r).tolist()
    assert [little[i] for i in (0, 1, 2, 5, 7, 9, 10)] == [rr.LITTLE_CARCINOMA] * 7
    assert little[6] == rr.BESIDE_CARCINOMA
    assert little[3] == rr.AMONG_CARCINOMA
    assert little[11] == ""
    # a slide without carcinoma gives the other benign control, and one with fewer carcinoma
    # nuclei than a slide with little carcinoma gives no carcinoma place of its own
    free = rr.kind_of(p, nf.NONE, r).tolist()
    assert [free[i] for i in (11, 12, 13)] == [rr.ONLY_BENIGN_FREE] * 3
    assert rr.kind_of(p, None, r).tolist()[0] == ""
    names = rr.slide_kind_names(
        {
            nf.LITTLE: np.array([True, False, False, False]),
            nf.MORE: np.array([False, True, False, False]),
            nf.NONE: np.array([False, False, True, False]),
        }
    )
    assert names.tolist() == [nf.LITTLE, nf.MORE, nf.NONE, None]


def test_places_of_every_slide() -> None:
    # slide 0: the line of the test above with stroma between; slide 1: benign epithelium only
    line = np.stack([np.arange(11) * 10.0, np.zeros(11)], axis=1)
    stroma = np.array([[25.0, 1.0], [55.0, 1.0]])
    xy = np.concatenate([line, stroma, line])
    y = np.array([1] * 5 + [0] * 6 + [0, 0] + [0] * 11, np.int8)
    slide = np.array([0] * 13 + [1] * 11)
    epithelium = np.array([False] * 5 + [True] * 6 + [False] * 2 + [True] * 11)
    n = sbd.Nuclei(
        ["a", "b"],
        slide,
        np.arange(100, 124).astype(np.uint64),
        np.ones(24, bool),
        xy,
        y,
        {nf.EPITHELIUM: epithelium},
        np.ones((1, 2)),
        [],
    )
    r = rule(
        grid_um=10,
        circle_um=10.5,
        circle_nuclei=3,
        around_um=30.5,
        around_nuclei=3,
        control_nuclei=3,
        few_share=0.5,
        mixed_share=[0.6, 0.7],
        beside_um=30.5,
    )
    p = rr.all_places(n, np.array([nf.MORE, nf.NONE], object), r)
    assert "nucleus" not in p
    # slide 0, carcinoma around: 2 of 2 at 10 (too few nuclei), 2 of 3 at 20, 2 of 4 at 30 and
    # at 60, 1 of 4 at 70; slide 1: the places with at least three nuclei around
    assert p[["slide", "kind", "key", "x_um"]].to_numpy().tolist() == [
        [0, rr.BESIDE_BENIGN, 102, 20.0],
        [0, rr.AMONG_BENIGN, 103, 30.0],
        [0, rr.AMONG_CARCINOMA, 106, 60.0],
        *[[1, rr.ONLY_BENIGN_FREE, 113 + i, 10.0 * i] for i in range(2, 9)],
    ]


def places(rows: list[tuple[int, str, float]]) -> pd.DataFrame:
    return pd.DataFrame(
        [{"slide": s, "kind": k, "x_um": x, "y_um": 0.0} for s, k, x in rows]
    )


def test_the_draw() -> None:
    # the kind on three slides draws before the kind on four, whatever their names
    a, b = rr.ONLY_CARCINOMA, rr.AMONG_BENIGN
    table = places(
        [
            (0, a, 0.0),
            (0, a, 400.0),  # too near to the first place of its slide
            (0, a, 2000.0),
            (0, b, 100.0),
            (1, a, 0.0),
            (2, a, 0.0),
            (2, b, 1000.0),
            (3, b, 0.0),
            (3, b, 5.0),
            (3, b, 9000.0),
            (3, b, 9900.0),
            (4, b, 0.0),
        ]
    )
    r = rule(per_slide=2, apart_um=500, wanted={a: 4, b: 6})
    drawn = [rr.draw(table, r, np.random.default_rng(seed)) for seed in range(40)]
    assert rr.draw(table, r, np.random.default_rng(3)).equals(drawn[3])
    for d in drawn:
        assert d.groupby("slide").size().max() == 2
        for _, part in d.groupby("slide"):
            x = part["x_um"].to_numpy()
            assert len(x) == 1 or abs(x[0] - x[1]) >= 500
        # one place of each of its three slides, then a second one on slide 0, the only slide
        # with another place far enough
        first = d.iloc[:4]
        assert (first["kind"] == a).all()
        assert sorted(first["slide"]) == [0, 0, 1, 2]
        assert first["slide"].iloc[3] == 0
        # slide 0 is full: the second kind gets slides 2 and 4 once, slide 3 twice, and stays
        # two places short
        second = d.iloc[4:]
        assert (second["kind"] == b).all()
        assert sorted(second["slide"]) == [2, 3, 3, 4]
    assert len({tuple(d["x_um"]) for d in drawn}) > 1
    # a table with other row labels gives the same places
    moved = table.set_axis(np.arange(len(table)) + 50)
    again = rr.draw(moved, r, np.random.default_rng(3))
    assert again.equals(drawn[3])


def test_numbers_and_circles(tmp_path) -> None:
    items = places([(7, rr.AMONG_BENIGN, 10.0), (2, rr.ONLY_CARCINOMA, 20.0)] * 2)
    items["x_um"] += np.arange(4)
    out = rr.numbered(items, [f"id{i}" for i in range(9)], np.random.default_rng(0))
    assert out["item"].tolist() == [1, 2, 3, 4]
    assert out["alias"].tolist() == ["S001", "S001", "S002", "S002"]
    assert out.groupby("alias")["slide"].nunique().tolist() == [1, 1]
    assert (out["slide_id"] == "id" + out["slide"].astype(str)).all()
    seen = {
        tuple(rr.numbered(items, ["x"] * 9, np.random.default_rng(s))["x_um"])
        for s in range(20)
    }
    assert len(seen) > 2  # the order inside a slide and of the slides is random

    ring = np.array(rr.circle(100.0, 50.0, 10.0))
    assert len(ring) == 65
    assert ring[0].tolist() == ring[-1].tolist() == [110.0, 50.0]
    assert np.allclose(np.hypot(*(ring - [100.0, 50.0]).T), 10.0, atol=0.1)

    out = out.assign(
        x_px=out["x_um"] * 2,
        y_px=5.0,
        radius_px=100.0,
        label=rr.CARCINOMA,
        slide_kind=nf.MORE,
        inside=20,
        around=100,
        carcinoma_around=3,
        other_um=61.26,
        key="00000000000000ff",
    )
    features = rr.geojson(out[out["alias"] == "S001"])["features"]
    assert [f["properties"]["name"] for f in features] == ["1", "2"]
    assert features[0]["geometry"]["type"] == "Polygon"
    assert len(features[0]["geometry"]["coordinates"][0]) == 65

    config = OmegaConf.create(
        {"private_dir": str(tmp_path / "private"), "review": rule()}
    )
    table = out[["slide", "kind"]].copy()
    folder = rr.write(config, {"items": out, "places": table})
    assert folder.stat().st_mode & 0o777 == 0o700
    reviewer = sorted(p.name for p in (folder / "reviewer").iterdir())
    assert reviewer == [
        "INSTRUCTIONS.txt",
        "S001.geojson",
        "S002.geojson",
        "review_form.csv",
    ]
    form = pd.read_csv(folder / "reviewer" / "review_form.csv")
    assert form.columns.tolist() == rr.FORM_COLUMNS
    assert form["item"].tolist() == [1, 2, 3, 4]
    assert form[rr.FORM_COLUMNS[2:]].isna().all().all()
    # nothing that the reviewer gets names a kind, a label or a slide
    told = "".join(p.read_text() for p in (folder / "reviewer").iterdir())
    for word in (rr.AMONG_BENIGN, rr.ONLY_CARCINOMA, "id2", "id7", "benign"):
        assert word not in told
    assert "100 um" in told
    key = pd.read_csv(folder / "answer_key.csv")
    assert key["kind"].tolist() == out["kind"].tolist()
    assert key["slide_id"].tolist() == out["slide_id"].tolist()
    assert key["other_um"].tolist() == [61.3] * 4
    selection = json.loads((folder / "selection.json").read_text())
    assert selection["items"] == 4
    assert selection["slides"] == 2
    assert selection["places"][rr.AMONG_BENIGN] == {
        "places": 2,
        "slides": 1,
        "wanted": 20,
        "drawn": 2,
    }
    assert selection["places"][rr.LITTLE_CARCINOMA]["drawn"] == 0
