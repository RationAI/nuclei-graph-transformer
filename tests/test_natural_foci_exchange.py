"""The exchange around natural small tumours, on small cases with known values."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig

import postprocessing.context_paper.natural_foci as nf
import postprocessing.context_paper.natural_foci_exchange as nfe
import postprocessing.context_paper.piece_size_sweep as ps
import postprocessing.transplants.context_transplant as ct_mod
from postprocessing.common import REPO


def config_of(*overrides: str) -> DictConfig:
    name = "+postprocessing=context_paper/natural_foci_exchange"
    with initialize_config_dir(str(REPO / "configs"), version_base=None):
        return compose("postprocessing", overrides=[name, *overrides])


def test_places_without_carcinoma() -> None:
    xy = np.array([[0.0, 0], [100, 0], [200, 0], [300, 0]])
    y = np.array([1, 0, 0, 0])
    allowed = np.array([False, True, False, True])
    at = nfe.places_without_carcinoma(xy, y, allowed, 99)
    assert at.tolist() == [1, 3]
    assert nfe.places_without_carcinoma(xy, y, allowed, 100).tolist() == [3]
    assert nfe.places_without_carcinoma(xy, 0 * y, allowed, 1e9).tolist() == [1, 3]


def test_donors_are_alike_and_free_of_carcinoma(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = config_of("sweep.radii_um=[10]", "foci_exchange.draws=99")
    # slide 0: a focus with three benign nuclei near it, a place with two nuclei more and a
    # crowded one; slide 1 has no carcinoma: places with one and with three nuclei
    x0 = [0, 1, 5, 6, 7, 100, 101, 102, 200, 201, 202, 203, 204, 205]
    x1 = [0, 50, 51, 52]
    y = np.array([1, 1, *[0] * 16])
    slide = np.repeat([0, 1], [len(x0), len(x1)])
    arrays = {
        "xy": np.c_[[*x0, *x1], np.zeros(len(y))].astype(float),
        "y": y,
        "slide": slide,
        "starts": np.array([0, len(x0), len(y)]),
        "cls": np.full(len(y), int(config.ct.benign_donor_class)),
    }
    monkeypatch.setattr(ct_mod, "load_array", lambda _c, name, mmap=True: arrays[name])
    units = pd.DataFrame(
        {"unit": [4], "target": "P", "row": 0, "seed": 0, "m": 2, "r_target_um": 0.5}
    )
    members = pd.DataFrame({"unit": 4, "target": "P", "gid": [0, 1]})
    slides = pd.DataFrame({"is_carcinoma": [True, False]})
    cohort = SimpleNamespace(data={"slides": slides})
    donors = nfe.pick_donors(config, cohort, units, members).set_index("condition")
    own, other = donors.loc[nfe.OWN], donors.loc[nfe.OTHER]
    assert (own["wanted"], own["nuclei"], own["donor_row"]) == (3, 3, 0)
    assert 100 <= arrays["xy"][own["donor_gid"], 0] <= 102
    assert (other["wanted"], other["nuclei"], other["donor_row"]) == (3, 3, 1)
    assert donors["own_slide"].tolist() == [True, False]


def test_a_third_place_beside_the_carcinoma_of_another_slide(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = config_of("sweep.radii_um=[10]", "foci_exchange.draws=99")
    # the slides of the test above, and slide 2 with carcinoma: three benign nuclei too near
    # to it and three far from it
    x0 = [0, 1, 5, 6, 7, 100, 101, 102, 200, 201, 202, 203, 204, 205]
    x1 = [0, 50, 51, 52]
    x2 = [0, 8, 9, 10, 300, 301, 302]
    y = np.zeros(len(x0) + len(x1) + len(x2), np.int64)
    y[[0, 1, len(x0) + len(x1)]] = 1
    starts = np.cumsum([0, len(x0), len(x1), len(x2)])
    arrays = {
        "xy": np.c_[[*x0, *x1, *x2], np.zeros(len(y))].astype(float),
        "y": y,
        "slide": np.repeat([0, 1, 2], np.diff(starts)),
        "starts": starts,
        "cls": np.full(len(y), int(config.ct.benign_donor_class)),
    }
    monkeypatch.setattr(ct_mod, "load_array", lambda _c, name, mmap=True: arrays[name])
    shares = SimpleNamespace(**arrays)
    beside = nfe.places_beside_carcinoma(shares, y == 0, 10.5)
    # of the slides that hold carcinoma only, and not within the radius of it
    assert arrays["xy"][beside, 0].tolist() == [*x0[5:], 300, 301, 302]

    units = pd.DataFrame(
        {"unit": [4], "target": "P", "row": 0, "seed": 0, "m": 2, "r_target_um": 0.5}
    )
    members = pd.DataFrame({"unit": 4, "target": "P", "gid": [0, 1]})
    slides = pd.DataFrame({"is_carcinoma": [True, False, True]})
    cohort = SimpleNamespace(data={"slides": slides})
    two = nfe.pick_donors(config, cohort, units, members)
    three = nfe.pick_donors(config, cohort, units, members, with_carcinoma=True)
    assert two["condition"].tolist() == [nfe.OWN, nfe.OTHER]
    pd.testing.assert_frame_equal(three.iloc[:2], two)  # drawn as without the third
    third = three.iloc[2]
    assert (third["condition"], third["donor_row"]) == (nfe.MIXED, 2)
    assert 300 <= arrays["xy"][third["donor_gid"], 0] <= 302
    # as many nuclei as the place on the own slide holds, as wanted of the other slide
    assert (third["wanted"], third["nuclei"], third["places"]) == (3, 3, 3)
    assert not third["own_slide"]

    # nine lone nuclei on that slide: a single candidate seldom fits, further ones do
    lone = np.arange(9) * 100.0 + 1000
    arrays["xy"] = np.r_[arrays["xy"], np.c_[lone, np.zeros(9)]]
    arrays["y"] = np.r_[y, np.zeros(9, np.int64)]
    arrays["slide"] = np.r_[arrays["slide"], np.full(9, 2)]
    arrays["starts"] = np.r_[starts[:-1], len(arrays["y"])]
    arrays["cls"] = np.full(len(arrays["y"]), int(config.ct.benign_donor_class))
    few = config_of("sweep.radii_um=[10]", "foci_exchange.draws=1")
    third = nfe.pick_donors(few, cohort, units, members, with_carcinoma=True).iloc[2]
    assert (third["places"], third["nuclei"], third["wanted"]) == (12, 3, 3)
    once = config_of(
        "sweep.radii_um=[10]", "foci_exchange.draws=1", "foci_exchange.rounds=1"
    )
    third = nfe.pick_donors(once, cohort, units, members, with_carcinoma=True).iloc[2]
    assert third["nuclei"] in (1, 3)


def test_tissue_of_a_slide_with_carcinoma_is_not_read_everywhere(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = config_of("ct.shards_cpu=1")
    everything = float(config.sweep.all_radius_um)
    tissues = (nfe.OWN, nfe.OTHER, nfe.MIXED)
    rows = [(c, r) for c in tissues for r in (450.0, everything)]
    jobs = []

    def worker(_w: str, _c: str, job: dict, crops: Path, _m: str, shards: int) -> None:
        jobs.append(job)
        table = pd.DataFrame(rows, columns=["condition", "R_um"])
        table.to_parquet(crops / "crops_0.parquet")

    monkeypatch.setattr(nfe, "run_worker", worker)
    monkeypatch.setattr(ps, "build_job", lambda *_: {"radii_um": [200.0, 450.0]})
    radii = [450.0, everything]
    nfe.build(config, None, tmp_path, tmp_path, radii, "removed", crop_offset=20)
    assert jobs == [
        {"radii_um": radii, "other_carcinoma": "removed", "crop_offset": 20}
    ]
    kept = pd.read_parquet(tmp_path / "crops_0.parquet")
    assert kept.loc[kept["R_um"] == 450.0, "condition"].tolist() == list(tissues)
    # farther the tissue of a slide with carcinoma would bring its tumour along
    assert kept.loc[kept["R_um"] > 450.0, "condition"].tolist() == [nfe.OTHER]

    nfe.build(config, None, tmp_path, tmp_path)  # the crops as they are stored
    assert jobs[1] == {"radii_um": [200.0, 450.0]}


def test_units_need_both_donors_of_a_similar_size() -> None:
    donors = pd.DataFrame(
        {
            "unit": [0, 0, 1, 1, 2, 3, 3],
            "nuclei": [10, 10, 10, 16, 10, 14, 21],
            "wanted": [10, 10, 10, 10, 10, 10, 14],
        }
    )
    assert nfe.comparable(donors, 1.5).tolist() == [0, 3]


def test_recall_and_gain_by_tissue() -> None:
    config = config_of()
    around = [nfe.UNCHANGED, "own slide, 450 um"]
    assert nfe.tissue_pairs([*around, "other slide, all"]) == []
    meta = pd.DataFrame({"crop_id": [0, 1, 2, 3], "unit": [0, 0, 1, 1]})
    meta["around"] = around * 2
    # focus 0 has nuclei 7 and 8 in both crops and 9 in the first only
    logits = pd.DataFrame(
        [(0, 7, 2), (0, 8, 2), (0, 9, 2), (1, 7, 2), (1, 8, 0), (2, 5, 0), (3, 5, 0)],
        columns=["crop_id", "gid", "z_model"],
    )
    t = nfe.focus_recall(logits, meta, 1.0)
    assert t["nuclei"].tolist() == [2, 1]
    assert t[around].to_numpy().tolist() == [[1, 0.5], [0, 0]]

    zero = t[around] * 0
    recall = {"texture_blocks": t[around], "order_16": zero + 0.1}
    table = nfe.recall_table(config, recall, np.array([0, 1]), np.ones((3, 2)))
    gain = table[table["minus"] == "order_16"].set_index("tissue_around")
    assert gain["recall"].tolist() == pytest.approx([0.4, 0.15])
    row = gain.loc["own slide, 450 um"]
    assert [row["change"], row["change_lo"]] == pytest.approx([-0.25, -0.25])
    assert row["left"] == pytest.approx(0.375)
    assert set(table["minus"]) == {"", "order_16"}

    other = "other slide, 450 um"
    recall = {name: t.assign(**{other: 0.0}) for name, t in recall.items()}
    table = nfe.recall_table(config, recall, np.array([0, 1]), np.ones((3, 2)))
    between = table[table["minus_tissue"] == other].set_index(["model", "minus"])
    assert between.loc[("texture_blocks", ""), "recall"] == pytest.approx(0.25)
    assert between.loc[("texture_blocks", "order_16"), "recall"] == pytest.approx(0.15)


def test_the_models_are_those_of_both_configs() -> None:
    config = config_of()
    names = nf.sweep_names(config)
    assert set(config.foci_exchange.models) <= set(names)
    assert names["outline_blocks"] == "proposed"
    assert names["texture_blocks"] == "texture_knn"
    for name, of_sweep in names.items():
        if of_sweep != "proposed":
            thresholds = ps.comparison_runs(config)[of_sweep]["threshold"]
            assert list(config.natural.models[name].thresholds) == thresholds.tolist()


def test_crops_without_the_other_carcinoma_are_named(tmp_path: Path) -> None:
    config = config_of("ct.shards_cpu=1")
    benign = {"R_um": 450.0, "n_inserted_carcinoma": 0.0}
    alone = benign | {"n_left_out": 7.0, "n_carcinoma_in_crop": 0.0}
    rows = [
        {"condition": "none", "R_um": 0.0},
        {"condition": nfe.OWN} | benign,
        {"condition": nfe.OWN} | alone,
        {"condition": nfe.OTHER} | alone,
        {"condition": nfe.MIXED} | alone,
        {"condition": nfe.OTHER} | alone | {"R_um": 1e6, "n_left_out": 0.0},
    ]
    pd.DataFrame(rows).to_parquet(tmp_path / "crops_0.parquet")
    around = nfe.read_crops(config, tmp_path)["around"].tolist()
    own, other = f"{nfe.OWN}, 450 um", f"{nfe.OTHER}, 450 um"
    without = [f"{own}, {nfe.ALONE}", f"{other}, {nfe.ALONE}"]
    controls = [f"{nfe.MIXED}, 450 um, {nfe.ALONE}", f"{nfe.OTHER}, all, {nfe.ALONE}"]
    assert around == [nfe.UNCHANGED, own, *without, *controls]
    assert nfe.tissue_pairs(around) == [tuple(without)]  # own has no partner here

    rows[2] = rows[2] | {"n_carcinoma_in_crop": 1.0}
    pd.DataFrame(rows).to_parquet(tmp_path / "crops_0.parquet")
    with pytest.raises(AssertionError, match="other tumour in the crop"):
        nfe.read_crops(config, tmp_path)
