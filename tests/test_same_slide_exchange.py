"""Pieces of tumour in benign tissue of their own slide, on small cases with known values."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig, OmegaConf

import postprocessing.context_paper.natural_foci_exchange as nx
import postprocessing.context_paper.piece_size_sweep as ps
import postprocessing.context_paper.same_slide_exchange as sse
from postprocessing.common import REPO


OWN, OTHER = f"{nx.OWN}, 450 um", f"{nx.OTHER}, 450 um"
WORKERS = REPO / "postprocessing" / "workers"
OWN_RECALL = {"texture_blocks": 0.8, "order_16": 1.0}  # in the own surroundings


def config_of(*overrides: str) -> DictConfig:
    name = "+postprocessing=context_paper/same_slide_exchange"
    with initialize_config_dir(str(REPO / "configs"), version_base=None):
        return compose("postprocessing", overrides=[name, *overrides])


def test_the_sizes_are_pieces_of_the_exchange_test() -> None:
    with initialize_config_dir(str(REPO / "configs"), version_base=None):
        sweep = compose(
            "postprocessing",
            overrides=["+postprocessing=context_paper/piece_size_sweep_epithelium"],
        )
    config = config_of()
    assert set(sse.sizes(config)) <= set(ps.sizes(sweep)) == set(ps.sizes(config))
    assert set(config.same_slide.mean_sizes) <= set(sse.sizes(config))
    assert {float(r) for r in config.same_slide.radii_um} <= set(ps.radii(sweep)[:-1])


def test_a_seed_has_the_same_donors_for_all_its_pieces(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = config_of("foci_exchange.tissue_ratio=1.5")
    units = pd.DataFrame(
        {
            "unit": [0, 1, 2, 3, 4, 5],
            "seed_index": [0, 0, 1, 1, 2, 2],
            "m": [10, 20, 20, 10, 10, 20],
            "r_target_um": [5.0, 4.0, 9.0, 3.0, 2.0, 6.0],
        }
    )
    asked = {}

    def pick(_c: object, _h: object, largest: pd.DataFrame, _m: object) -> pd.DataFrame:
        asked.update(largest.set_index("unit")["r_target_um"])
        # seed 0: alike; seed 1: twice as many nuclei on the other slide; seed 2: no own place
        rows = [(1, nx.OWN, 10, 99, 7), (1, nx.OTHER, 12, 10, 8)]
        rows += [(2, nx.OWN, 10, 10, 5), (2, nx.OTHER, 20, 10, 6)]
        columns = ["unit", "condition", "nuclei", "wanted", "donor_gid"]
        return pd.DataFrame(rows, columns=columns)

    monkeypatch.setattr(nx, "pick_donors", pick)
    donors = sse.seed_donors(config, None, units, pd.DataFrame())
    assert asked == {1: 5.0, 2: 9.0, 5: 6.0}  # the largest piece with the widest reach
    assert donors["seed_index"].unique().tolist() == [0]
    of_piece = donors.pivot(index="unit", columns="condition", values="donor_gid")
    assert of_piece.index.tolist() == [0, 1]
    assert (of_piece[nx.OWN] == 7).all() and (of_piece[nx.OTHER] == 8).all()


def test_stored_crops_with_the_same_radius() -> None:
    crops = pd.DataFrame(
        [
            (0, 4, "none", 0.0),
            (1, 4, "T2", 450.0),
            (2, 4, "T2", 200.0),
            (3, 4, "S2", 450.0),
            (4, 5, "none", 0.0),
        ],
        columns=["crop_id", "unit", "condition", "R_um"],
    )
    stored = sse.stored_crops(config_of(), crops, np.array([4]))
    assert stored["crop_id"].tolist() == [0, 1]
    assert stored["around"].tolist() == [nx.UNCHANGED, f"{sse.STORED}, 450 um"]


def test_every_piece_counts_once_and_slides_are_resampled() -> None:
    units = pd.DataFrame(
        {"unit": [0, 1, 2, 3], "m": [10, 20, 10, 20], "row": [0, 0, 1, 1]}
    )
    recall = pd.DataFrame({OWN: [0.0, 0.5, 1.0, 1.0]}, index=[0, 1, 2, 3])
    W = np.array([[2.0, 0.0], [0.0, 2.0]])
    curve = sse.size_curves([10, 20], recall, units, W)[OWN]
    assert curve.tolist() == [[0.5, 0.75], [0.0, 0.5], [1.0, 1.0]]


def curves_of(texture: list, outlines: list) -> sse.Curves:
    """Two models, own and other slide, the same in every resample."""
    return {
        (model, tissue): np.tile(np.array(recall, float), (4, 1))
        for model, by_tissue in (("texture_blocks", texture), ("order_16", outlines))
        for tissue, recall in zip((OWN, OTHER), by_tissue, strict=True)
    }


def test_recall_between_models_and_tissues() -> None:
    config = config_of("same_slide.sizes=[10,20]", "same_slide.mean_sizes=[10,20]")
    curves = curves_of([[0.5, 0.9], [0.3, 0.5]], [[0.2, 0.4], [0.2, 0.6]])
    t = sse.recall_table(config, curves).set_index(
        ["model", "minus", "tissue", "minus_tissue", "nuclei"]
    )["recall"]
    mean = "mean of 10 to 20"
    assert t["texture_blocks", "", OWN, "", 20] == pytest.approx(0.9)
    assert t["texture_blocks", "", OWN, OTHER, mean] == pytest.approx(0.3)
    assert t["order_16", "", OWN, OTHER, mean] == pytest.approx(-0.1)
    assert t["texture_blocks", "order_16", OWN, "", mean] == pytest.approx(0.4)
    assert t["texture_blocks", "order_16", OWN, OTHER, mean] == pytest.approx(0.4)


def test_recovery_sizes_and_their_ratios() -> None:
    config = config_of("same_slide.sizes=[10,20,40]", "same_slide.mean_sizes=[10]")
    # half is reached at 20 and 40 with texture, at 40 and 20 with outlines
    curves = curves_of([[0, 0.5, 1], [0, 0, 0.5]], [[0, 0, 0.5], [0, 0.5, 1]])
    curves |= {(m, nx.UNCHANGED): np.full((4, 3), own) for m, own in OWN_RECALL.items()}
    table = sse.recovery_table(config, curves)
    keys = ["model", "over", "tissue", "over_tissue"]
    size = table.set_index(["quantity", *keys])["value"].loc[sse.SIZE]
    assert size["texture_blocks", "", OWN, ""] == pytest.approx(20)
    assert size["texture_blocks", "order_16", OWN, ""] == pytest.approx(0.5)
    assert size["texture_blocks", "order_16", OTHER, ""] == pytest.approx(2)
    assert size["texture_blocks", "", OWN, OTHER] == pytest.approx(0.5)
    assert size["texture_blocks", "order_16", OWN, OTHER] == pytest.approx(0.25)
    # of the texture nuclei that are found in the own surroundings (0.8) half are 0.4
    left = table.set_index(["quantity", *keys])["value"].loc[sse.RELATIVE]
    assert left["texture_blocks", "", OWN, ""] == pytest.approx(10 * 2**0.8)
    assert left["order_16", "", OWN, ""] == pytest.approx(40)
    exchanged = table[table["tissue"] != nx.UNCHANGED]
    assert (exchanged["resolved"] == 1).all()
    assert exchanged[["lo", "hi"]].eq(exchanged["value"], axis=0).all(axis=None)


def test_a_ratio_leaves_out_resamples_without_a_recovery_size() -> None:
    row = sse.ratio_row(np.array([2.0, 1.0, np.nan, 3.0, np.inf]), 0.95)
    assert row == {"value": 2.0, "lo": 1.0, "hi": np.inf, "resolved": 0.75}


def test_the_crops_without_the_other_carcinoma_have_their_own_folder(
    tmp_path: Path,
) -> None:
    assert sse.variant_folder(config_of(), tmp_path) == tmp_path
    alone = config_of("same_slide.other_carcinoma=removed")
    assert sse.variant_folder(alone, tmp_path) == tmp_path / "without_other_carcinoma"
    assert sse.variant_folder(alone, tmp_path).is_dir()  # also when it exists
    with pytest.raises(AssertionError):
        sse.variant_folder(config_of("same_slide.other_carcinoma=gone"), tmp_path)


def test_the_config_of_the_only_tumour_changes_the_crops_alone() -> None:
    name = "+postprocessing=context_paper/same_slide_exchange_alone"
    with initialize_config_dir(str(REPO / "configs"), version_base=None):
        alone = compose("postprocessing", overrides=[name])
    alone, base = (OmegaConf.to_container(c) for c in (alone, config_of()))
    assert base["same_slide"]["other_carcinoma"] == "kept"
    assert alone["same_slide"].pop("other_carcinoma") == "removed"
    del base["same_slide"]["other_carcinoma"]
    assert alone["metadata"] != base["metadata"]
    assert alone | {"metadata": base["metadata"]} == base


def grid(nx_: int, ny: int) -> np.ndarray:
    """Nuclei 10 um apart."""
    x, y = np.meshgrid(np.arange(nx_) * 10.0, np.arange(ny) * 10.0)
    return np.c_[x.ravel(), y.ravel()]


def built_crops(tmp_path: Path, name: str, **options: str) -> tuple[pd.DataFrame, dict]:
    """The crops that the worker builds of one piece of tumour on a slide of two halves.

    Slide 0 is carcinoma left of x = 200 and benign right of it, slide 1 is benign. The piece
    are the nine nuclei around (100, 120); 40 um around it are replaced.
    """
    sys.path.insert(0, str(WORKERS))
    try:
        import context_transplant_at_commit as worker
    finally:
        sys.path.remove(str(WORKERS))
    host, other = grid(40, 25), grid(20, 20)
    xy = np.r_[host, other]
    y = np.r_[(host[:, 0] < 200).astype(np.int64), np.zeros(len(other), np.int64)]
    arrays = tmp_path / "arrays"
    arrays.mkdir(exist_ok=True)
    for key, values in {
        "xy": xy,
        "y": y,
        "starts": np.array([0, len(host), len(xy)]),
    }.items():
        np.save(arrays / f"{key}.npy", values)
    piece = np.flatnonzero(np.linalg.norm(host - [100, 120], axis=1) < 15)
    assert len(piece) == 9
    seed = int(np.flatnonzero((host == [100, 120]).all(1))[0])
    pd.DataFrame({"unit": [4], "target": "P", "row": 0, "seed": seed}).to_parquet(
        tmp_path / "targets.parquet"
    )
    pd.DataFrame({"unit": 4, "target": "P", "gid": piece}).to_parquet(
        tmp_path / "members.parquet"
    )
    places = {  # benign, and without carcinoma within the 40 um around the piece
        nx.OWN: int(np.flatnonzero((host == [300, 120]).all(1))[0]),
        nx.OTHER: len(host) + int(np.flatnonzero((other == [100, 100]).all(1))[0]),
    }
    donors = pd.DataFrame(
        {
            "unit": 4,
            "target": "P",
            "condition": list(places),
            "donor_gid": list(places.values()),
            "donor_row": [0, 1],
            "own_slide": [True, False],
        }
    )
    donors.to_parquet(tmp_path / "donors.parquet")
    out = tmp_path / name
    out.mkdir()
    job = {
        "arrays": str(arrays),
        "targets": str(tmp_path / "targets.parquet"),
        "target_members": str(tmp_path / "members.parquet"),
        "donors": str(tmp_path / "donors.parquet"),
        "radii_um": [40.0],
        "crop_size": 128,
        "spill_um": 5.0,
        "d_min_factor": 0.8,
        "out_dir": str(out),
        "n_shards": 1,
        "embedding_mode": "efd",
        "alpha": 0.8,
        "efd_order": 16,
        **options,
    }
    worker.run_build(job, pd.DataFrame({"slide": [0, 1]}), 0)
    meta = pd.read_parquet(out / "crops_0.parquet").set_index("condition")
    with np.load(out / "members_0.npz") as z:
        members = {k: z[k] for k in ("gid", "src", "role")}
    crops = {}
    for condition, c in meta.iterrows():
        of = slice(int(c["start"]), int(c["start"] + c["length"]))
        gid, src, role = (members[k][of] for k in ("gid", "src", "role"))
        crops[condition] = {
            "piece": set(gid[role == worker.TARGET]),
            "inserted": set(gid[src == worker.DONOR]),
            "kept": gid[(src == worker.HOST) & (role != worker.TARGET)],
            "y": y,
            "xy": xy,
        }
    return meta, crops


def test_the_other_carcinoma_of_the_slide_is_left_out_of_a_crop(tmp_path: Path) -> None:
    meta, crops = built_crops(tmp_path, "kept")
    alone, crops_alone = built_crops(tmp_path, "alone", other_carcinoma="removed")
    # the crops as they are stored: their ids and columns do not change
    assert meta["crop_id"].to_dict() == {"none": 450, nx.OWN: 451, nx.OTHER: 452}
    assert alone["crop_id"].to_dict() == {"none": 450, nx.OWN: 471, nx.OTHER: 472}
    assert set(alone.columns) - set(meta.columns) == {
        "n_left_out",
        "n_carcinoma_in_crop",
    }
    assert (meta["n_crop"] == 128).all() and (alone["n_crop"] == 128).all()
    for tissue in (nx.OWN, nx.OTHER):
        with_others, without = crops[tissue], crops_alone[tissue]
        y, xy = with_others["y"], with_others["xy"]
        # the same piece in the same replaced tissue
        assert without["piece"] == with_others["piece"] and len(without["piece"]) == 9
        assert without["inserted"] == with_others["inserted"]
        assert alone.loc[tissue, "n_inserted"] == meta.loc[tissue, "n_inserted"]
        assert alone.loc[tissue, "n_removed"] == meta.loc[tissue, "n_removed"]
        # beyond it the tumour that the piece was cut from, or the slide's benign half
        assert (y[with_others["kept"]] == 1).all() and len(with_others["kept"])
        assert (y[without["kept"]] == 0).all() and len(without["kept"])
        assert (xy[without["kept"], 0] >= 200).all()
        assert alone.loc[tissue, "n_carcinoma_in_crop"] == 0
        zone = meta.loc[tissue, "n_removed_carcinoma"]
        assert alone.loc[tissue, "n_left_out"] == (y == 1).sum() - 9 - zone
    # the crop as it is on the slide is not touched
    assert pd.isna(alone.loc["none", "n_left_out"])
    assert crops_alone["none"]["piece"] == crops["none"]["piece"]
    assert set(crops_alone["none"]["kept"]) == set(crops["none"]["kept"])
