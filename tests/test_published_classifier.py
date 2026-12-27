"""The published cell classifier: tiles, pasted tissue, samples and head, on small known cases."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig
from torch import nn

import postprocessing.context_paper.natural_foci_exchange as nx
import postprocessing.context_paper.piece_size_sweep as ps
import postprocessing.context_paper.published_classifier as pc
from postprocessing.common import REPO


def config_of(*overrides: str) -> DictConfig:
    name = "+postprocessing=context_paper/published_classifier"
    small = ["inference.device=cpu", "cellvit.workers=0", "cellvit.threads=1"]
    with initialize_config_dir(str(REPO / "configs"), version_base=None):
        return compose("postprocessing", overrides=[name, *small, *overrides])


def cells_at(*slides: list[tuple[float, float]], half: float = 8) -> pc.Cells:
    """Nuclei with square boxes at these centroids, one list per slide, at 0.5 um per pixel."""
    xy = np.array([p for s in slides for p in s], float)
    starts = np.cumsum([0, *(len(s) for s in slides)])
    box = np.concatenate([xy - half, xy + half], 1).astype(np.float32)
    return pc.Cells([f"slide {i}" for i in range(len(slides))], starts, xy, box, 0.5)


class Brightness(nn.Module):
    """Stands for the encoder: the mean brightness of the tokens under a nucleus."""

    def forward(self, image: torch.Tensor, cell: torch.Tensor, token: torch.Tensor):
        side = pc.PATCH
        of_token = image.float().mean(-1).unfold(1, side, side).unfold(2, side, side)
        z = of_token.mean((-1, -2)).flatten()[token]
        count = torch.bincount(cell)
        return torch.zeros(len(count)).index_add_(0, cell, z) / count


def test_every_point_lies_in_the_inner_part_of_its_tile() -> None:
    xy = np.array([[0, 0], [895.9, 896], [-1, 5000]])
    tile = pc.tile_of(xy)
    assert tile.tolist() == [[0, 0], [0, 1], [-1, 5]]
    inside = xy - pc.corner(tile)
    assert ((inside >= pc.MARGIN) & (inside < pc.SIDE - pc.MARGIN)).all()
    owner = np.array([7, 0, 12000])
    code = pc.of_code(pc.tile_code(owner, xy))
    assert np.array_equal(code, np.column_stack([owner, tile]))


def test_tokens_under_a_box() -> None:
    tile = np.array([1, 2])
    # from 20 to 40 pixels in x (tokens 1 and 2) and inside token 3 in y; a point at a corner
    box = np.array([[20, 50, 40, 60], [16, 16, 16, 16]]) + np.tile(pc.corner(tile), 2)
    cell, token = pc.tokens_under(box, tile)
    assert cell.tolist() == [0, 0, 1]
    assert token.tolist() == [3 * pc.GRID + 1, 3 * pc.GRID + 2, pc.GRID + 1]


def test_a_pixel_shows_the_slide_of_its_nearest_nucleus() -> None:
    at = np.array([1000, 0])
    stays, moved = np.array([[1200.0, 500]]), np.array([[1600.0, 500]])
    where = pc.pasted(stays, moved, at)
    middle = (1400 - 1000) // pc.STEP
    assert not where[:, :middle].any() and where[:, middle:].all()
    image = pc.paste(
        np.zeros((pc.SIDE, pc.SIDE, 3), np.uint8),
        np.full((pc.SIDE, pc.SIDE, 3), 200, np.uint8),
        where,
    )
    assert (image[:, : 400 - pc.STEP] == 0).all()
    assert (image[:, 400 + pc.STEP :] == 200).all()


@pytest.fixture
def plain_slides(monkeypatch: pytest.MonkeyPatch) -> None:
    """Slides of one brightness each: 100 for slide 0, 200 for slide 1."""

    def image_at(path: str, _at: np.ndarray) -> np.ndarray:
        value = {"slide 0": 100, "slide 1": 200}[path]
        return np.full((pc.SIDE, pc.SIDE, 3), value, np.uint8)

    monkeypatch.setattr(pc, "image_at", image_at)


@pytest.mark.usefixtures("plain_slides")
def test_the_exchange_moves_tissue_as_it_moves_nuclei() -> None:
    config = config_of()
    # slide 0: a piece of two nuclei, a neighbour 50 um and a nucleus 150 um away; the donor's
    # nuclei come to lie 60 um above the piece, on the neighbour and on the far nucleus, one of
    # them pasted into another tile
    cells = cells_at(
        [(400, 400), (440, 400), (540, 400), (740, 400), (3000, 400)],
        [(1420, 1280), (1540, 1400), (1740, 1400), (1420, 2200)],
    )
    crops = pd.DataFrame(
        {
            "crop_id": [10, 11, 12],
            "unit": 3,
            "row": 0,
            "donor_row": [-1, 1, 1],
            "offset_x": [0.0, -500, -500],
            "offset_y": [0.0, -500, -500],
            "R_um": [0.0, 100, 1e6],
            "d_min_um": 8.0,
        }
    )
    target, new, near = ps.TARGET, 2, 3
    rows = [(0, 0, target), (1, 0, target), (2, 0, near), (3, 0, near)]
    pieces = [(0, 0, target), (1, 0, target), (5, 1, new), (6, 1, new)]
    members = pd.DataFrame(
        [(10, *r) for r in rows]
        + [(11, *r) for r in [*pieces, (3, 0, near)]]
        + [(12, *r) for r in [*pieces, (7, 1, new), (8, 1, new)]],
        columns=["crop_id", "gid", "src", "role"],
    ).sample(frac=1, random_state=0)
    out = pc.exchanged_logits(config, Brightness(), cells, crops, members)
    shown = out.set_index(["crop_id", "gid"])[pc.NAME]
    assert (shown.loc[10] == 100).all()  # untouched
    assert shown.loc[11].to_dict() == {0: 100, 1: 100, 3: 100, 5: 200, 6: 200}
    assert shown.loc[12].to_dict() == {0: 100, 1: 100, 5: 200, 6: 200, 7: 200, 8: 200}
    assert not out.duplicated(pc.KEYS).any() and len(out) == len(members)


@pytest.mark.usefixtures("plain_slides")
def test_the_crops_that_another_analysis_logged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # a piece of two nuclei of slide 0 in tissue of slide 1; the logs hold the piece only
    cells = cells_at([(400, 400), (440, 400), (540, 400)], [(1420, 1280)])
    tissues = [f"{t}, 450 um" for t in (nx.OWN, nx.OTHER)]
    crops = pd.DataFrame(
        {
            "crop_id": [11, 12],
            "unit": 3,
            "row": 0,
            "n_target": 2,
            "donor_row": [0, 1],
            "offset_x": [5000.0, -500.0],
            "offset_y": [5000.0, -500.0],
            "R_um": 450.0,
            "d_min_um": 8.0,
            "around": tissues,
        }
    )
    logits = pd.DataFrame({"crop_id": [11, 11, 12, 12], "gid": [0, 1, 1, 0]})
    logits["z_model"] = 0.0
    out = tmp_path / "out"
    out.mkdir()

    def logged(crops: pd.DataFrame, logits: pd.DataFrame) -> None:
        crops.to_parquet(tmp_path / "crops.parquet")
        logits.to_parquet(tmp_path / "logits_texture_blocks.parquet")

    monkeypatch.setattr(
        pc, "download_artifacts", lambda run_id, artifact_path: tmp_path / artifact_path
    )
    config = config_of(
        "cellvit.foci_run=a",
        "cellvit.same_slide_run=b",
        "same_slide.sizes=[2]",
        "same_slide.mean_sizes=[2]",
    )
    everything = (config, Brightness(), 50.0, cells, np.ones((3, 1)), out)
    logged(crops, logits)
    pc.stage_same_slide(*everything)
    table = pd.read_csv(out / "same_slide_recall.csv")
    alone = table[table["minus_tissue"].isna() & (table["nuclei"] == "2")]
    assert alone["tissue"].tolist() == [nx.UNCHANGED, *tissues]
    assert (alone["recall"] == 1).all()  # as bright as slide 0, above 50
    assert (out / "same_slide_recovery.csv").exists()

    foci = pc.with_own_surroundings(crops, logits.assign(src=0, role=ps.TARGET))
    assert foci[1].groupby("crop_id")["gid"].agg(set).to_dict() == {
        crop: {0, 1} for crop in (-4, 11, 12)
    }
    logged(foci[0], foci[1].assign(z_model=0.0)[["crop_id", "gid", "z_model"]])
    pc.stage_foci(*everything)
    table = pd.read_csv(out / "recall_by_tissue.csv")
    assert set(table["tissue_around"]) == {nx.UNCHANGED, *tissues}


@pytest.mark.usefixtures("plain_slides")
def test_outputs_come_back_in_the_order_of_the_nuclei() -> None:
    cells = cells_at([(100, 100), (2000, 100), (120, 100)], [(5, 5), (900, 900)])
    nuclei = np.array([4, 1, 0, 3, 2])
    tiles = pc.SlideTiles(cells, nuclei)
    assert len(tiles) == 4
    z = pc.read_tiles(config_of("cellvit.batch=3"), Brightness(), tiles, "test")
    assert z.tolist() == [200, 100, 100, 200, 100]


def test_training_sample_counts_every_slide_once_per_label() -> None:
    near, far = [(100.0, 100.0), (110, 100), (120, 100)], [(5000.0, 5000.0)]
    cells = cells_at([*near, *far], near[:2])
    label = np.array([pc.CARCINOMA, pc.OTHER, pc.EPITHELIUM, pc.OTHER, 1, 2])
    rng = np.random.default_rng(0)
    nuclei, weight = pc.training_sample(cells, label, 1, rng)
    assert nuclei.tolist() == [0, 1, 2, 4, 5]  # the far tile holds no drawn nucleus
    assert weight == pytest.approx([1 / 2, 1 / 4, 1 / 4, 1 / 2, 1 / 2])
    drawn = pc.drawn_per_slide(np.zeros(9), np.repeat([0, 1, 2], 3), 2, rng)
    assert np.bincount(np.repeat([0, 1, 2], 3)[drawn]).tolist() == [0, 2, 2]


def test_validation_sample_stands_for_all_nuclei_of_a_label() -> None:
    # 30 nuclei in one tile and 10 in another one, all drawn: every nucleus counts once
    cells = cells_at([(100.0, 100.0)] * 30 + [(5000.0, 100.0)] * 10)
    label = np.full(40, pc.EPITHELIUM)
    rng = np.random.default_rng(0)
    nuclei, weight = pc.validation_sample(cells, label, {pc.EPITHELIUM: 99}, rng)
    assert nuclei.tolist() == list(range(40)) and weight == pytest.approx(1)
    # few draws: a tile weighs as much as it was drawn, and all of its nuclei are read
    shares = []
    for _ in range(300):
        nuclei, weight = pc.validation_sample(cells, label, {pc.EPITHELIUM: 4}, rng)
        assert weight.sum() == pytest.approx(4)
        shares.append(weight[nuclei < 30].sum() / 4)
    assert np.mean(shares) == pytest.approx(30 / 40, abs=0.04)


def test_threshold_calls_the_weighted_share() -> None:
    z, weight = np.array([3.0, 1.0, 2.0, 0.0]), np.array([1.0, 1.0, 2.0, 6.0])
    assert pc.threshold_at(z, weight, 0.1) == 3
    assert pc.threshold_at(z, weight, 0.25) == 2
    assert pc.threshold_at(z, weight, 0.35) == 1


@pytest.mark.parametrize("hidden", [0, 8])
def test_head_learns_and_is_stored(hidden: int, tmp_path: Path) -> None:
    settings = {"epochs": 30, "batch": 100, "lr": 0.02}
    config = config_of(*(f"cellvit.head.{k}={v}" for k, v in settings.items()))
    rng = np.random.default_rng(0)
    token = rng.normal(5, 3, (1000, 4)).astype(np.float32)
    sample = {
        "token": token,
        "label": np.where(token[:, 1] > 5, pc.CARCINOMA, pc.EPITHELIUM),
        "weight": np.ones(1000),
    }
    head = pc.fit_head(config, sample, hidden)
    with torch.inference_mode():
        z = head(torch.from_numpy(token)).numpy()
    assert ((z > 0) == (token[:, 1] > 5)).mean() > 0.95
    torch.save(head.state_dict(), tmp_path / "head.pt")
    (tmp_path / "head.json").write_text(f'{{"hidden": {hidden}, "threshold": 0.5}}')
    again, threshold = pc.stored_head(config, tmp_path)
    with torch.inference_mode():
        assert np.array_equal(again(torch.from_numpy(token)).numpy(), z)
    assert threshold == 0.5


def test_encoder_averages_the_last_tokens(tmp_path: Path) -> None:
    vit = pc.timm.create_model("vit_small_patch16_224", num_classes=0)
    state = {f"encoder.{k}": v for k, v in vit.state_dict().items()}
    state |= {"encoder.head.weight": torch.zeros(1), "decoder0.weight": torch.zeros(1)}
    torch.save({"model_state_dict": state}, tmp_path / "weights.pth")
    encoder = pc.Encoder(tmp_path / "weights.pth").eval()
    image = torch.randint(0, 255, (2, 64, 64, 3), dtype=torch.uint8)  # 16 tokens each
    everything = torch.arange(32)
    with torch.inference_mode():
        single = encoder(image, everything, everything)
        pairs = torch.tensor([0, 0, 1, 1, 1]), torch.tensor([3, 4, 16, 20, 31])
        z = encoder(image, *pairs)
        alone = encoder(image[1:], torch.arange(16), torch.arange(16))
    assert torch.allclose(z[0], single[[3, 4]].mean(0), atol=1e-4)
    assert torch.allclose(z[1], single[[16, 20, 31]].mean(0), atol=1e-4)
    assert torch.allclose(alone, single[16:], atol=0.2)  # tiles do not see each other


@pytest.mark.usefixtures("plain_slides")
def test_slide_scores_are_stored_as_an_evaluation_run_stores_them(
    tmp_path: Path,
) -> None:
    ids = [[f"{k:016x}{'0' * 48}" for k in keys] for keys in ([9, 2, 5], [7, 1])]
    paths = [str(tmp_path / f"nuclei_{s}.parquet") for s in range(2)]
    for path, i in zip(paths, ids, strict=True):
        pd.DataFrame({"id": i}).to_parquet(path)
    slides = pd.DataFrame({"slide_id": ["a", "b"], "slide_nuclei_path": paths})
    cells = cells_at([(10, 10), (2000, 10), (20, 10)], [(10, 10), (2000, 2000)])

    class Centred(Brightness):
        def forward(self, *batch: torch.Tensor) -> torch.Tensor:
            return super().forward(*batch) / 100 - 1

    (tmp_path / "out").mkdir()
    pc.stage_slides(config_of(), Centred(), cells, slides, tmp_path, tmp_path / "out")
    for name, i, p in (("a", ids[0], 0.5), ("b", ids[1], 1 / (1 + np.exp(-1)))):
        t = pd.read_parquet(tmp_path / "out" / "predictions" / f"{name}.parquet")
        assert t["id"].tolist() == sorted(i)
        assert t["nuclei_prediction"].to_numpy() == pytest.approx(p)
