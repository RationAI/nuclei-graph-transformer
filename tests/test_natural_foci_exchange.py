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
    ]
    pd.DataFrame(rows).to_parquet(tmp_path / "crops_0.parquet")
    around = nfe.read_crops(config, tmp_path)["around"].tolist()
    own, other = f"{nfe.OWN}, 450 um", f"{nfe.OTHER}, 450 um"
    without = [f"{own}, {nfe.ALONE}", f"{other}, {nfe.ALONE}"]
    assert around == [nfe.UNCHANGED, own, *without]
    assert nfe.tissue_pairs(around) == [tuple(without)]  # own has no partner here

    rows[2] = rows[2] | {"n_carcinoma_in_crop": 1.0}
    pd.DataFrame(rows).to_parquet(tmp_path / "crops_0.parquet")
    with pytest.raises(AssertionError, match="other tumour in the crop"):
        nfe.read_crops(config, tmp_path)
