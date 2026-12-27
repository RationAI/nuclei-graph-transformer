# ruff: noqa: N803  (W: resamples x slides, as in the other analyses)
r"""A published cell classifier, read like the models of the paper (context paper).

CellViT-256 (https://github.com/TIO-IKIM/CellViT) segments and classifies the nuclei of a tile of
1,024 pixels with a vision transformer whose attention spans the tile. Its own classes do not
tell carcinoma from benign glands well, so its encoder is kept as published and gets a head of
ours: a nucleus is the mean of the encoder's last tokens under its box, and a small network
trained on the labels of the training slides turns it into a logit. The nuclei are those of the
other models. A slide is read in tiles that overlap their neighbours by 64 pixels at every side,
a nucleus in the tile whose inner part holds it.

The exchange test (`piece_size_sweep`) is repeated on the images. A pixel around a piece shows the
slide of its nearest nucleus: the own slide where that nucleus stays, the donor where it was
removed or inserted. Pieces, donors and places are those of the other models. The tumour donor is
the control of the operation: it leaves the same seams and stains as the benign one.

Stages:
    head    tokens of sampled tiles of the training and validation slides; the head, its threshold
    pieces  logits of the pieces in every tissue; recall by size, recovery sizes
    foci    the same for the crops of `natural_foci_exchange`; recall by tissue
    same_slide  the same for the crops of `same_slide_exchange`
    slides  scores of all nuclei of the test slides, stored as those of the other models
`cellvit.work_dir` keeps what is finished, so that an interrupted run goes on.

    python -m postprocessing.context_paper.published_classifier
"""

import json
import shutil
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import cv2
import hydra
import numpy as np
import openslide
import pandas as pd
import timm
import torch
from mlflow.artifacts import download_artifacts
from numpy.typing import NDArray
from omegaconf import DictConfig
from rationai.mlkit import autolog, with_cli_args
from rationai.mlkit.lightning.loggers import MLFlowLogger
from scipy.spatial import cKDTree
from sklearn.metrics import roc_auc_score
from torch import Tensor, nn
from torch.nn.functional import binary_cross_entropy_with_logits
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

import postprocessing.context_paper.natural_foci_exchange as nfe
import postprocessing.context_paper.piece_size_sweep as ps
import postprocessing.context_paper.same_slide_exchange as sse
import postprocessing.foci.receptive_field_radboud as rf
import postprocessing.foci_training.small_foci_radboud as w1
import postprocessing.transplants.context_transplant as ct_mod
from postprocessing.common import code_commit, results_folder, sha256, work_folder
from postprocessing.context_paper.transplant_heads import KEYS
from postprocessing.predictions import nucleus_keys
from postprocessing.privacy import check_private


NAME = "cellvit"
SIDE, PATCH, MARGIN = 1024, 16, 64  # pixels of a tile, of a token, of the overlap
INNER, GRID = SIDE - 2 * MARGIN, SIDE // PATCH
STEP = 4  # pixels per cell of the map of the pasted tissue
AROUND = 256  # pixels around a tile whose nuclei can be the nearest of its pixels
OTHER, CARCINOMA, EPITHELIUM = 0, 1, 2  # labels


class Cells(NamedTuple):
    """Nuclei by slide and key: centroids and boxes (left, top, right, bottom) in pixels.

    The nuclei of slide s are those from starts[s] to starts[s + 1]. `mpp`: um per pixel.
    """

    path: list[str]
    starts: NDArray[np.int64]
    xy: NDArray[np.float64]
    box: NDArray[np.float32]
    mpp: float

    def slide(self) -> NDArray[np.int64]:
        return np.repeat(np.arange(len(self.path)), np.diff(self.starts))


# --------------------------------------------------------------------------
# Tiles
# --------------------------------------------------------------------------


def tile_of(xy: NDArray) -> NDArray[np.int64]:
    """The tile (column, row) whose inner part holds each point."""
    return np.floor(np.asarray(xy) / INNER).astype(np.int64)


def corner(tile: NDArray) -> NDArray[np.int64]:
    """The first pixel (x, y) of a tile on its slide."""
    return np.asarray(tile) * INNER - MARGIN


def tile_code(owner: NDArray, xy: NDArray) -> NDArray[np.int64]:
    """One number per point for its owner (a slide or a crop) and tile; `of_code` reads it."""
    tile = tile_of(xy) + 512  # below 0: nuclei pasted beyond the edge of a slide
    assert ((tile >= 0) & (tile < 1024)).all(), "tile out of range"
    return (np.asarray(owner, np.int64) << 20) + (tile[:, 0] << 10) + tile[:, 1]


def of_code(code: NDArray) -> NDArray[np.int64]:
    """(owner, column, row) of the numbers of `tile_code`."""
    return np.column_stack([code >> 20, (code >> 10 & 1023) - 512, (code & 1023) - 512])


def tokens_under(box: NDArray, tile: NDArray) -> tuple[NDArray, NDArray]:
    """The tokens of a tile that the boxes touch, as pairs (box, token)."""
    at = (np.asarray(box, np.float64) - np.tile(corner(tile), 2)) / PATCH
    lo = np.clip(np.floor(at[:, :2]), 0, GRID - 1).astype(np.int64)
    hi = np.clip(np.ceil(at[:, 2:]), lo + 1, GRID).astype(np.int64)
    width, n = hi[:, 0] - lo[:, 0], (hi - lo).prod(1)
    cell = np.repeat(np.arange(len(at)), n)
    k = np.arange(len(cell)) - np.repeat(np.cumsum(n) - n, n)
    x, y = lo[cell, 0] + k % width[cell], lo[cell, 1] + k // width[cell]
    return cell, y * GRID + x


@lru_cache(maxsize=8)
def opened(path: str) -> openslide.OpenSlide:
    return openslide.OpenSlide(path)


def image_at(path: str, at: NDArray) -> NDArray[np.uint8]:
    """The pixels of the tile that starts at `at`; white outside the slide."""
    region = opened(path).read_region((int(at[0]), int(at[1])), 0, (SIDE, SIDE))
    rgba = np.asarray(region)
    return np.where(rgba[..., 3:] > 0, rgba[..., :3], 255).astype(np.uint8)


def pasted(stays: NDArray, moved: NDArray, at: NDArray) -> NDArray[np.bool_]:
    """The cells (STEP pixels) of the tile at `at` whose nearest nucleus is not one that stays.

    `moved`: the nuclei removed from the slide and those inserted.
    """
    centre = np.arange(STEP / 2, SIDE, STEP)
    points = np.stack(np.meshgrid(centre, centre), -1).reshape(-1, 2) + at
    nearest = cKDTree(np.concatenate([stays, moved])).query(points)[1]
    return (nearest >= len(stays)).reshape(len(centre), len(centre))


def paste(own: NDArray, donor: NDArray, where: NDArray[np.bool_]) -> NDArray[np.uint8]:
    """The donor's pixels in the cells of `where`, with an edge as wide as one cell."""
    share = cv2.resize(where.astype(np.float32), own.shape[1::-1])[..., None]
    return np.rint(own + share * (donor.astype(np.float32) - own)).astype(np.uint8)


# --------------------------------------------------------------------------
# What is read: every item is an image and the tokens of its nuclei; `order`: these nuclei
# --------------------------------------------------------------------------


class Tiles(Dataset):
    """Tiles that hold chosen nuclei, numbered through as they are read (`order`)."""

    order: NDArray[np.int64]

    def __init__(self, owner: NDArray, xy: NDArray) -> None:
        code = tile_code(owner, xy)
        self.order = np.argsort(code, kind="stable")
        code, first = np.unique(code[self.order], return_index=True)
        self.tiles = of_code(code)
        self.ends = np.append(first, len(self.order))

    def __len__(self) -> int:
        return len(self.tiles)

    def rows(self, i: int) -> NDArray[np.int64]:
        return self.order[self.ends[i] : self.ends[i + 1]]


class SlideTiles(Tiles):
    """The slides as they are; `nuclei`: the nuclei to read."""

    def __init__(self, cells: Cells, nuclei: NDArray) -> None:
        slide = np.searchsorted(cells.starts, nuclei, side="right") - 1
        super().__init__(slide, cells.xy[nuclei])
        self.cells, self.nuclei = cells, nuclei

    def __getitem__(self, i: int) -> tuple[NDArray, NDArray, NDArray]:
        slide, tile = self.tiles[i, 0], self.tiles[i, 1:]
        image = image_at(self.cells.path[slide], corner(tile))
        return image, *tokens_under(self.cells.box[self.nuclei[self.rows(i)]], tile)


class PastedTiles(Tiles):
    """Pieces with the tissue of a donor in place of the tissue that the exchange replaces.

    `crops`: one row per crop of the exchange. `members`: its nuclei to read (crop_id, gid, src:
    1 for nuclei of the donor, role: `ps.TARGET` for those of the piece).
    """

    def __init__(
        self, cells: Cells, crops: pd.DataFrame, members: pd.DataFrame
    ) -> None:
        crop = pd.Index(crops["crop_id"]).get_indexer(members["crop_id"])
        shift = np.rint(crops[["offset_x", "offset_y"]].to_numpy() / cells.mpp)
        self.shift = shift.astype(np.int64)
        self.moved = self.shift[crop] * members["src"].to_numpy()[:, None]
        self.gid = members["gid"].to_numpy()
        super().__init__(crop, cells.xy[self.gid] + self.moved)
        self.cells = cells
        self.slide, self.donor = (crops[c].to_numpy() for c in ("row", "donor_row"))
        self.reach, self.apart = (
            crops[c].to_numpy() / cells.mpp for c in ("R_um", "d_min_um")
        )
        self.unit = crops["unit"].to_numpy()
        target = members["role"].to_numpy() == ps.TARGET
        piece = pd.Series(self.gid[target]).groupby(self.unit[crop[target]])
        self.piece = piece.unique().to_dict()

    def near(self, slide: int, at: NDArray) -> NDArray[np.int64]:
        """The nuclei of a slide in the tile that starts at `at` and around it."""
        lo, hi = self.cells.starts[slide], self.cells.starts[slide + 1]
        d = self.cells.xy[lo:hi] - at
        return lo + np.flatnonzero(((d > -AROUND) & (d < SIDE + AROUND)).all(1))

    def tissue(self, c: int, at: NDArray) -> NDArray[np.bool_]:
        """Where crop `c` shows the donor, by the rule with which the exchange moves nuclei."""
        xy, piece = self.cells.xy, self.piece[self.unit[c]]
        to_piece = cKDTree(xy[piece])
        own = self.near(self.slide[c], at)
        stays = np.isin(own, piece) | (to_piece.query(xy[own])[0] > self.reach[c])
        donor = xy[self.near(self.donor[c], at - self.shift[c])] + self.shift[c]
        d = to_piece.query(donor)[0]
        inserted = donor[(d >= self.apart[c]) & (d <= self.reach[c])]
        return pasted(xy[own[stays]], np.concatenate([xy[own[~stays]], inserted]), at)

    def __getitem__(self, i: int) -> tuple[NDArray, NDArray, NDArray]:
        c, tile = self.tiles[i, 0], self.tiles[i, 1:]
        at, rows = corner(tile), self.rows(i)
        own = image_at(self.cells.path[self.slide[c]], at)
        donor = image_at(self.cells.path[self.donor[c]], at - self.shift[c])
        box = self.cells.box[self.gid[rows]] + np.tile(self.moved[rows], 2)
        return paste(own, donor, self.tissue(c, at)), *tokens_under(box, tile)


# --------------------------------------------------------------------------
# The published encoder and the head
# --------------------------------------------------------------------------


class Encoder(nn.Module):
    """The published encoder; a nucleus is the mean of the last tokens under its box."""

    def __init__(self, checkpoint: Path) -> None:
        super().__init__()
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.vit = timm.create_model(
            "vit_small_patch16_224", num_classes=0, dynamic_img_size=True
        )
        self.vit.load_state_dict(
            {
                k.removeprefix("encoder."): v
                for k, v in state["model_state_dict"].items()
                if k.startswith("encoder.") and not k.startswith("encoder.head.")
            }
        )

    def forward(self, image: Tensor, cell: Tensor, token: Tensor) -> Tensor:
        x = image.permute(0, 3, 1, 2).float() / 127.5 - 1
        with torch.autocast(x.device.type, dtype=torch.bfloat16):
            last = self.vit.forward_intermediates(
                x, indices=1, norm=False, output_fmt="NLC", intermediates_only=True
            )[0]
        under = last.flatten(0, 1)[token].float()
        count = torch.bincount(cell)
        total = under.new_zeros(len(count), under.shape[1]).index_add_(0, cell, under)
        return total / count[:, None]


class Head(nn.Module):
    """A linear layer (hidden: 0) or a network with one hidden layer, on standardised tokens."""

    def __init__(self, inputs: int, hidden: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.register_buffer("mean", torch.zeros(inputs))
        self.register_buffer("std", torch.ones(inputs))
        layers: list[nn.Module] = [nn.Linear(hidden or inputs, 1)]
        if hidden:
            first = nn.Linear(inputs, hidden)
            layers = [first, nn.ReLU(), nn.Dropout(dropout), *layers]
        self.layers = nn.Sequential(*layers)

    def forward(self, x: Tensor) -> Tensor:
        return self.layers((x - self.mean) / self.std)[:, 0]


class Scorer(nn.Module):
    """The encoder with the head on it."""

    def __init__(self, encoder: nn.Module, head: Head) -> None:
        super().__init__()
        self.encoder, self.head = encoder, head

    def forward(self, image: Tensor, cell: Tensor, token: Tensor) -> Tensor:
        return self.head(self.encoder(image, cell, token))


def collate(items: list[tuple[NDArray, NDArray, NDArray]]) -> tuple[Tensor, ...]:
    """Tiles as one batch, their nuclei and tokens numbered through."""
    images, cells, tokens = zip(*items, strict=True)
    first = np.cumsum([0, *(c[-1] + 1 for c in cells)])
    cell = np.concatenate([c + f for c, f in zip(cells, first, strict=False)])
    token = np.concatenate([t + i * GRID**2 for i, t in enumerate(tokens)])
    return tuple(torch.from_numpy(a) for a in (np.stack(images), cell, token))


@torch.inference_mode()
def read_tiles(
    config: DictConfig, model: nn.Module, tiles: Tiles, what: str
) -> NDArray[np.float32]:
    """The model's output for the chosen nuclei of the tiles, in the order they were given in."""
    cv, device = config.cellvit, torch.device(str(config.inference.device))
    if device.type == "cpu":
        torch.set_num_threads(int(cv.threads))
    loader = DataLoader(
        tiles, int(cv.batch), num_workers=int(cv.workers), collate_fn=collate
    )
    model = model.to(device).eval()
    parts = [
        model(*(t.to(device) for t in batch)).cpu().numpy()
        for batch in tqdm(loader, desc=what, mininterval=20)
    ]
    out = np.empty((len(tiles.order), *parts[0].shape[1:]), np.float32)
    out[tiles.order] = np.concatenate(parts)
    return out


# --------------------------------------------------------------------------
# The head
# --------------------------------------------------------------------------


def cells_of(slides: pd.DataFrame) -> tuple[Cells, NDArray[np.uint64]]:
    """The nuclei of the slides and their keys."""
    xy, box, key = [], [], []
    for path in tqdm(slides["slide_nuclei_path"], desc="nuclei", mininterval=20):
        t = pd.read_parquet(path, columns=["id", "centroid", "polygon"])
        k = nucleus_keys(t["id"])
        order = np.argsort(k, kind="stable")
        outline = np.stack(t["polygon"].to_numpy()[order]).reshape(len(t), -1, 2)
        xy.append(np.stack(t["centroid"].to_numpy()[order]).astype(np.float64))
        box.append(np.concatenate([outline.min(1), outline.max(1)], 1))
        key.append(k[order])
    starts = np.cumsum([0, *(len(k) for k in key)])
    mpp = slides[["mpp_x", "mpp_y"]].to_numpy()
    assert np.allclose(mpp, mpp[0, 0], rtol=1e-3), "slides of several resolutions"
    paths = slides["slide_path"].tolist()
    cells = Cells(paths, starts, *map(np.concatenate, (xy, box)), float(mpp[0, 0]))
    return cells, np.concatenate(key)


def labels_of(config: DictConfig, slides: pd.DataFrame, key: NDArray) -> NDArray:
    """The labels of the nuclei of training or validation slides, in the order of `cells_of`."""
    out = []
    for s in slides.itertuples():
        path = Path(config.geometry_dirs.train) / "nuclei" / f"{s.slide_id}.parquet"
        t = pd.read_parquet(path, columns=["key", "cls", "y_rule"]).sort_values("key")
        carcinoma = (t["y_rule"] == 1) & s.is_carcinoma
        epithelium = t["cls"] == int(config.ct.benign_donor_class)
        label = np.select([carcinoma, epithelium], [CARCINOMA, EPITHELIUM], OTHER)
        out.append(t.assign(label=label))
    table = pd.concat(out)
    assert np.array_equal(table["key"], key), "labels of other nuclei"
    return table["label"].to_numpy()


def drawn_per_slide(
    slide: NDArray, label: NDArray, draws: int, rng: np.random.Generator
) -> NDArray[np.int64]:
    """Per slide up to `draws` random carcinoma and as many random benign epithelial nuclei."""
    order = rng.permutation(np.flatnonzero(label != OTHER))
    rank = pd.Series(order).groupby([slide[order], label[order]]).cumcount()
    return order[rank.to_numpy() < draws]


def equal_slides(slide: NDArray, positive: NDArray[np.bool_]) -> NDArray[np.float64]:
    """Weights with which every slide counts once per label, and both labels alike in total."""
    group = 2 * slide + positive
    w = 1 / np.bincount(group)[group]
    return w / np.bincount(positive, w)[positive.astype(np.int64)]


def training_sample(
    cells: Cells, label: NDArray, draws: int, rng: np.random.Generator
) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
    """All nuclei of the tiles that hold a nucleus drawn per slide, and their weights."""
    slide = cells.slide()
    code = tile_code(slide, cells.xy)
    nuclei = np.flatnonzero(
        np.isin(code, code[drawn_per_slide(slide, label, draws, rng)])
    )
    return nuclei, equal_slides(slide[nuclei], label[nuclei] == CARCINOMA)


def validation_sample(
    cells: Cells, label: NDArray, draws: dict[int, int], rng: np.random.Generator
) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
    """Nuclei that stand, with their weights, for all nuclei of their label.

    Nuclei of a label are drawn at random; each stands for those of its label in its tile, which
    are all read.
    """
    code = tile_code(cells.slide(), cells.xy)
    nuclei, weight = [], []
    for which, n in draws.items():
        pool = np.flatnonzero(label == which)
        drawn = code[rng.choice(pool, min(n, len(pool)), replace=False)]
        tile, times = np.unique(drawn, return_counts=True)
        read = pool[np.isin(code[pool], tile)]
        of_tile = np.searchsorted(tile, code[read])
        nuclei.append(read)
        weight.append((times / np.bincount(of_tile))[of_tile])
    return np.concatenate(nuclei), np.concatenate(weight)


def sampled_tokens(
    config: DictConfig, encoder: nn.Module, slides: pd.DataFrame, split: str
) -> dict[str, NDArray]:
    """Tokens, labels and weights of the nuclei in the sampled tiles of a split."""
    cv = config.cellvit
    rng = np.random.default_rng([int(cv.seed), split == "validation"])
    cells, key = cells_of(slides)
    label = labels_of(config, slides, key)
    if split == "training":
        n = int(cv.training.draws_per_slide)
        nuclei, weight = training_sample(cells, label, n, rng)
    else:
        d = cv.validation.draws
        draws = {CARCINOMA: int(d.carcinoma), EPITHELIUM: int(d.epithelium)}
        nuclei, weight = validation_sample(cells, label, draws, rng)
    tiles = SlideTiles(cells, nuclei)
    return {
        "token": read_tiles(config, encoder, tiles, f"{split} tokens"),
        "label": label[nuclei],
        "weight": weight,
        "slides": np.array(len(np.unique(tiles.tiles[:, 0]))),
        "tiles": np.array(len(tiles)),
    }


def fit_head(config: DictConfig, sample: dict[str, NDArray], hidden: int) -> Head:
    """A head that tells carcinoma from all other nuclei of the training sample."""
    h = config.cellvit.head
    torch.manual_seed(int(config.cellvit.seed))
    x = torch.from_numpy(sample["token"])
    y = torch.from_numpy(sample["label"] == CARCINOMA).float()
    weight = torch.from_numpy(sample["weight"] / sample["weight"].mean()).float()
    head = Head(x.shape[1], hidden, float(h.dropout))
    head.mean, head.std = x.mean(0), x.std(0)
    optimizer = torch.optim.AdamW(
        head.parameters(), lr=float(h.lr), weight_decay=float(h.weight_decay)
    )
    for _ in range(int(h.epochs)):
        for i in torch.randperm(len(x)).split(int(h.batch)):
            loss = binary_cross_entropy_with_logits(head(x[i]), y[i], weight[i])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return head.eval()


def threshold_at(z: NDArray, weight: NDArray, rate: float) -> float:
    """The logit from which on this share of the weighted nuclei is called."""
    order = np.argsort(-z)
    share = np.cumsum(weight[order]) / weight.sum()
    return float(z[order[np.searchsorted(share, rate)]])


def stage_head(config: DictConfig, encoder: nn.Module, work: Path, out: Path) -> None:
    """The head of `cellvit.head.hidden` with the best validation AUROC, and its threshold."""
    cv, sample = config.cellvit, {}
    slides = {"validation": w1.validation_slides(config)}
    training = w1.train_table(config)
    training = training[
        ~training["slide_id"].isin(slides["validation"]["slide_id"])
    ].sample(int(cv.training.slides), random_state=int(cv.seed))
    slides["training"] = training.sort_values("slide_id", ignore_index=True)
    for split, table in slides.items():
        path = work / f"tokens_{split}.npz"
        if not path.exists():
            t = sampled_tokens(config, encoder, table, split)
            np.savez(path.with_suffix(".tmp.npz"), **t)
            path.with_suffix(".tmp.npz").rename(path)
        sample[split] = dict(np.load(path))

    v, rate, rows, heads = sample["validation"], float(cv.validation.rate), [], {}
    carcinoma, weight = v["label"] == CARCINOMA, v["weight"]
    for hidden in map(int, cv.head.hidden):
        heads[hidden] = fit_head(config, sample["training"], hidden)
        with torch.inference_mode():
            z = heads[hidden](torch.from_numpy(v["token"])).double().numpy()
        t = threshold_at(z[~carcinoma], weight[~carcinoma], rate)
        found = np.average(z[carcinoma] >= t, weights=weight[carcinoma])
        rows.append(
            {
                "hidden": hidden,
                "auroc": float(roc_auc_score(carcinoma, z, sample_weight=weight)),
                "benign_epithelium_called": rate,
                "threshold": t,
                "carcinoma_found": float(found),
            }
        )
    table = pd.DataFrame(rows)
    print(table.round(3).to_string())
    table.to_csv(out / "validation.csv", index=False)
    best = table.loc[table["auroc"].idxmax()]
    read = {
        split: {
            "slides": int(s["slides"]),
            "tiles": int(s["tiles"]),
            "carcinoma nuclei": int((s["label"] == CARCINOMA).sum()),
            "benign epithelial nuclei": int((s["label"] == EPITHELIUM).sum()),
            "other nuclei": int((s["label"] == OTHER).sum()),
        }
        for split, s in sample.items()
    }
    info = {"hidden": int(best["hidden"]), "threshold": best["threshold"], "read": read}
    (out / "head.json").write_text(json.dumps(info, indent=1))
    torch.save(heads[int(best["hidden"])].state_dict(), out / "head.pt")


def stored_head(config: DictConfig, folder: Path) -> tuple[Head, float]:
    """The head and its threshold: of this run, or of the run `cellvit.head_run`."""
    run = config.cellvit.head_run
    if run is not None:
        for file in ("head.json", "head.pt"):
            download_artifacts(run_id=run, artifact_path=file, dst_path=str(folder))
    info = json.loads((folder / "head.json").read_text())
    state = torch.load(folder / "head.pt", weights_only=True)
    head = Head(len(state["mean"]), int(info["hidden"]))
    head.load_state_dict(state)
    return head.eval(), float(info["threshold"])


# --------------------------------------------------------------------------
# Exchanged tissue
# --------------------------------------------------------------------------


def exchanged_logits(
    config: DictConfig,
    model: nn.Module,
    cells: Cells,
    crops: pd.DataFrame,
    members: pd.DataFrame,
) -> pd.DataFrame:
    """`members`, the nuclei to read of every crop (KEYS), with their logits.

    A nucleus in the own surroundings of several nested pieces is read once.
    """
    own = members["crop_id"].isin(crops.loc[crops["donor_row"] < 0, "crop_id"])
    t = members[own]
    nuclei, row = np.unique(t["gid"], return_inverse=True)
    z = read_tiles(config, model, SlideTiles(cells, nuclei), "own surroundings")
    parts = [t.assign(**{NAME: z[row]})]
    if not own.all():
        t = members[~own]
        tiles = PastedTiles(cells, crops[crops["donor_row"] >= 0], t)
        z = read_tiles(config, model, tiles, "replaced surroundings")
        parts.append(t.assign(**{NAME: z}))
    return pd.concat(parts).sort_values(KEYS, ignore_index=True)


def stage_pieces(
    config: DictConfig,
    model: nn.Module,
    threshold: float,
    cells: Cells,
    W: NDArray,
    work: Path,
    out: Path,
) -> None:
    """The logits of the pieces, stored as those of the sweep's other models, and its tables."""
    folder = out / ps.comparison_artifact(NAME, code_commit()[:8])
    folder.mkdir(parents=True)
    radii = [0.0, *(float(r) for r in config.cellvit.radii_um)]
    logits, metas = [], []
    for j in range(int(config.ct.shards_cpu)):
        crops = pd.read_parquet(ps.sweep_dir(config, "build") / f"crops_{j}.parquet")
        with np.load(ps.sweep_dir(config, "build") / f"members_{j}.npz") as z:
            members = pd.DataFrame({k: z[k] for k in ("gid", "src", "role")})
        members["crop_id"] = np.repeat(crops["crop_id"].to_numpy(), crops["length"])
        crops = crops[crops["R_um"].isin(radii)]
        read = (members["role"] > 0) & members["crop_id"].isin(crops["crop_id"])
        path = work / f"heads_{j}.parquet"
        if not path.exists():
            t = exchanged_logits(config, model, cells, crops, members.loc[read, KEYS])
            t.to_parquet(path.with_suffix(".tmp"))
            path.with_suffix(".tmp").rename(path)
        shutil.copy(path, folder)
        logits.append(pd.read_parquet(path))
        metas.append(crops)
    units_dir = ps.sweep_dir(config, "units")
    units = pd.read_parquet(units_dir / "units.parquet")
    pieces, _ = ps.piece_table(
        config,
        ps.seed_mean(pd.concat(logits, ignore_index=True), [NAME]),
        pd.concat(metas, ignore_index=True),
        units,
        pd.read_parquet(units_dir / "members.parquet"),
    )
    recall, sizes, _ = ps.recall_tables(config, pieces, units, W, {"model": threshold})
    for name, table in (("recall_by_size", recall), ("recovery_size", sizes)):
        table.drop(columns="head").to_csv(out / f"{name}.csv", index=False)


def logged_exchange(config: DictConfig, run: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The crops that a run exchanged and logged, and the nuclei of their pieces (KEYS)."""

    def table(name: str) -> pd.DataFrame:
        file = f"{name}.parquet"
        return pd.read_parquet(download_artifacts(run_id=run, artifact_path=file))

    logits = table(f"logits_{config.foci_exchange.models[0]}")
    return table("crops"), logits.assign(src=0, role=ps.TARGET)[KEYS]


def piece_recall(
    config: DictConfig,
    model: nn.Module,
    threshold: float,
    cells: Cells,
    crops: pd.DataFrame,
    members: pd.DataFrame,
    file: Path,
) -> pd.DataFrame:
    """The recall of every piece (rows) by the tissue around it; the logits go to `file`."""
    z = exchanged_logits(config, model, cells, crops, members)
    z.to_parquet(file)
    recall = nfe.focus_recall(z.rename(columns={NAME: "z_model"}), crops, threshold)
    recall = recall.drop(columns="nuclei")
    assert recall.notna().all(axis=None) and len(recall) == crops["unit"].nunique()
    return recall


def stage_foci(
    config: DictConfig,
    model: nn.Module,
    threshold: float,
    cells: Cells,
    W: NDArray,
    out: Path,
) -> None:
    """The recall of natural small tumours by the tissue around them (`natural_foci_exchange`)."""
    crops, members = logged_exchange(config, str(config.cellvit.foci_run))
    file = out / f"foci_logits_{NAME}.parquet"
    recall = piece_recall(config, model, threshold, cells, crops, members, file)
    slide = crops.groupby("unit")["row"].first().loc[recall.index].to_numpy()
    table = nfe.recall_table(config, {NAME: recall}, slide, W)
    table.to_csv(out / "recall_by_tissue.csv", index=False)


def with_own_surroundings(
    crops: pd.DataFrame, members: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Exchanged crops with one more per piece, which stays in its own surroundings."""
    first = crops.drop_duplicates("unit")
    new = -1 - first["unit"]  # crop ids that no exchanged crop has
    own = first.assign(crop_id=new, donor_row=-1, R_um=0.0, around=nfe.UNCHANGED)
    of_first = members[members["crop_id"].isin(first["crop_id"])]
    crop_id = of_first["crop_id"].map(dict(zip(first["crop_id"], new, strict=True)))
    return (
        pd.concat([own, crops], ignore_index=True),
        pd.concat([of_first.assign(crop_id=crop_id), members], ignore_index=True),
    )


def stage_same_slide(
    config: DictConfig,
    model: nn.Module,
    threshold: float,
    cells: Cells,
    W: NDArray,
    out: Path,
) -> None:
    """The pieces in tissue of their own slide and of another one (`same_slide_exchange`)."""
    run = str(config.cellvit.same_slide_run)
    crops, members = with_own_surroundings(*logged_exchange(config, run))
    file = out / f"same_slide_logits_{NAME}.parquet"
    recall = piece_recall(config, model, threshold, cells, crops, members, file)
    units = crops.drop_duplicates("unit").rename(columns={"n_target": "m"})
    of_tissue = sse.size_curves(sse.sizes(config), recall, units, W)
    curves = {(NAME, tissue): curve for tissue, curve in of_tissue.items()}
    for name, table in (("recall", sse.recall_table), ("recovery", sse.recovery_table)):
        table(config, curves).to_csv(out / f"same_slide_{name}.csv", index=False)


# --------------------------------------------------------------------------
# Test slides
# --------------------------------------------------------------------------


def stage_slides(
    config: DictConfig,
    model: nn.Module,
    cells: Cells,
    slides: pd.DataFrame,
    work: Path,
    out: Path,
) -> None:
    """The scores of all nuclei of the test slides, a file per slide as in every evaluation run."""
    folder = work / str(config.predictions_artifact)
    folder.mkdir(exist_ok=True)
    files = [folder / f"{s}.parquet" for s in slides["slide_id"]]
    todo = [s for s, f in enumerate(files) if not f.exists()]
    for part in np.array_split(todo, len(todo) // 50 + 1):
        ends = [(int(cells.starts[s]), int(cells.starts[s + 1])) for s in part]
        nuclei = np.concatenate([np.arange(lo, hi) for lo, hi in ends] or [[]])
        if not len(nuclei):
            continue
        tiles = SlideTiles(cells, nuclei)
        p = torch.from_numpy(read_tiles(config, model, tiles, "test slides"))
        p = p.double().sigmoid().float().numpy()
        cuts = np.cumsum([hi - lo for lo, hi in ends])[:-1]
        for s, of_slide in zip(part, np.split(p, cuts), strict=True):
            ids = pd.read_parquet(slides["slide_nuclei_path"].iat[s], columns=["id"])
            order = np.argsort(nucleus_keys(ids["id"]), kind="stable")
            t = ids.iloc[order].assign(nuclei_prediction=of_slide)
            t.to_parquet(files[s].with_suffix(".tmp"), index=False)
            files[s].with_suffix(".tmp").rename(files[s])
    shutil.copytree(folder, out / folder.name, dirs_exist_ok=True)


# --------------------------------------------------------------------------


@with_cli_args(["+postprocessing=context_paper/published_classifier"])
@hydra.main(
    config_path="../../configs", config_name="postprocessing", version_base=None
)
@autolog
def main(config: DictConfig, logger: MLFlowLogger) -> None:
    cv, stages = config.cellvit, list(config.stages)
    assert sha256(cv.checkpoint) == cv.checkpoint_sha256, "not the published weights"
    encoder = Encoder(Path(cv.checkpoint))
    with results_folder(logger) as out, work_folder(cv.work_dir) as work:
        if "head" in stages:
            stage_head(config, encoder, work, out)
        if set(stages) - {"head"}:
            head, threshold = stored_head(config, out)
            model = Scorer(encoder, head)
            data, ix = rf.test_data(config)
            W = rf.resample_weights(config, data, ix)
            cells, key = cells_of(data["slides"])
            assert np.array_equal(key, data["key"]), "other nuclei than the test set"
        if "foci" in stages:
            stage_foci(config, model, threshold, cells, W, out)
        if "same_slide" in stages:
            stage_same_slide(config, model, threshold, cells, W, out)
        if "pieces" in stages:
            stage_pieces(config, model, threshold, cells, W, work, out)
        if "slides" in stages:
            stage_slides(config, model, cells, data["slides"], work, out)
        runs = {r for m in config.natural.models.values() for r in m.eval_runs}
        runs |= ct_mod.run_ids(config) | ps.comparison_run_ids(config)
        check_private(out, run_ids=runs)


if __name__ == "__main__":
    main()
