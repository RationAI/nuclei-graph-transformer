"""Context-swap augmentation: pieces of other slides pasted into training crops.

Synthetic slides with different resolutions; the default (no swap) must stay unchanged.
"""

import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf
from scipy.spatial import cKDTree
from torch import nn

from nuclei_graph.data.context_swap import (
    ContextSwap,
    cut_piece,
    median_neighbour_distance,
    near_piece,
)
from nuclei_graph.data.datamodules.collator import GraphCollator
from nuclei_graph.data.datamodules.crop import CropDataModule
from nuclei_graph.data.datasets.crop.nuclei_classification import (
    NucleiClassificationDataset,
)
from nuclei_graph.data.foci import nucleus_keys, slide_key
from nuclei_graph.data.supervision import (
    AnnotationNucleiSupervision,
    DatasetSupervision,
    SlideSupervision,
)


N = 900
# slide: (carcinoma slide, µm per pixel); the left half of a carcinoma slide is carcinoma
SLIDES = {"a": (True, 0.5), "b": (True, 0.25), "n": (False, 0.5)}


def make_slides(tmp_path: Path) -> dict:
    """Three slides of 900 nuclei on a jittered 20 µm grid, ellipses of 3-6 x 2-4 µm."""
    float_list = pa.list_(pa.float32())
    t = np.linspace(0, 2 * np.pi, 32, endpoint=False)
    meta, sup, tables = [], {}, {}
    for s, (name, (carcinoma, mpp)) in enumerate(SLIDES.items()):
        rng = np.random.default_rng(s)
        grid = np.stack(np.meshgrid(np.arange(30), np.arange(30)), -1).reshape(-1, 2)
        centroids = grid * 20.0 + rng.uniform(-3, 3, size=(N, 2))  # µm
        a, b = rng.uniform(3, 6, N), rng.uniform(2, 4, N)
        phi = rng.uniform(0, np.pi, N)
        x, y = a[:, None] * np.cos(t), b[:, None] * np.sin(t)
        polygons = np.stack(
            [
                centroids[:, :1] + x * np.cos(phi)[:, None] - y * np.sin(phi)[:, None],
                centroids[:, 1:] + x * np.sin(phi)[:, None] + y * np.cos(phi)[:, None],
            ],
            -1,
        )
        ids = np.array([rng.bytes(32).hex() for _ in range(N)])
        order = np.argsort(ids)  # the order of get_nuclei
        ids, centroids, polygons = ids[order], centroids[order], polygons[order]
        elongated = (np.abs(a - b) > 1.0)[order]  # with a defined orientation
        path = tmp_path / f"{name}.parquet"
        pq.write_table(
            pa.table(
                {
                    "id": pa.array(ids),
                    "polygon": pa.array(
                        [(q / mpp).ravel().astype(np.float32) for q in polygons],
                        float_list,
                    ),
                    "centroid": pa.array(
                        [(c / mpp).astype(np.float32) for c in centroids], float_list
                    ),
                }
            ),
            path,
        )
        labels = (centroids[:, 0] < 300.0).astype(np.float32) * carcinoma
        meta.append(
            {
                "slide_id": name,
                "slide_nuclei_path": str(path),
                "slide_path": "",
                "is_carcinoma": carcinoma,
                "mpp_x": mpp,
                "mpp_y": mpp,
            }
        )
        sup[name] = SlideSupervision(
            int(carcinoma),
            AnnotationNucleiSupervision(carcinoma, torch.from_numpy(labels)),
        )
        tables[name] = {
            "xy": centroids,
            "polygons": polygons,
            "labels": labels,
            "elongated": elongated,
        }
    return {
        "meta": pd.DataFrame(meta),
        "sup": DatasetSupervision(sup),
        "slides": tables,
    }


def dataset(data: dict, **kwargs) -> NucleiClassificationDataset:
    return NucleiClassificationDataset(
        metadata=data["meta"],
        embedding_mode="efd",
        supervision=data["sup"],
        crop_size_min=200,
        crop_size_max=300,
        efd_order=4,
        **kwargs,
    )


def seed_all(s: int) -> None:
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)


@pytest.fixture
def data(tmp_path: Path) -> dict:
    return make_slides(tmp_path)


class Recorder:
    """Records the pieces and their placement of each sample drawn from a dataset."""

    def __init__(self, ds: NucleiClassificationDataset) -> None:
        self.pieces: list = []
        self.keep: list = []
        self.moves: list = []
        self.pos: np.ndarray | None = None
        self.labels: np.ndarray | None = None
        place = ds.place_pieces

        def record(pieces, pos, labels, sup_mask):
            keep, moves = place(pieces, pos, labels, sup_mask)
            self.pieces, self.keep, self.moves = pieces, keep, moves
            self.pos, self.labels = pos, labels
            return keep, moves

        ds.place_pieces = record  # type: ignore[method-assign]


# --------------------------------------------------------------------------
# Pieces and footprints
# --------------------------------------------------------------------------


def test_cut_piece_ends_at_the_drawn_class_count() -> None:
    order = np.array([4, 0, 7, 2, 9, 5])
    is_class = np.zeros(10, bool)
    is_class[[4, 7, 9]] = True
    assert cut_piece(order, is_class, 1).tolist() == [4]
    assert cut_piece(order, is_class, 2).tolist() == [4, 0, 7]
    assert cut_piece(order, is_class, 3).tolist() == [4, 0, 7, 2, 9]
    # fewer nuclei of the class than drawn: up to the last one
    assert cut_piece(order, is_class, 8).tolist() == [4, 0, 7, 2, 9]
    assert len(cut_piece(order, np.zeros(10, bool), 3)) == 0
    assert len(cut_piece(order[:0], is_class, 3)) == 0


def test_nuclei_near_a_piece() -> None:
    piece = np.array([[0, 0], [10, 0], [10, 10], [0, 10]], np.float32)
    xy = np.array([[5, 5], [1, 1], [-1.5, -1.5], [-2, -2], [30, 5]], np.float32)
    # the centre is 7.1 from every nucleus of the piece: it stays
    assert near_piece(piece, xy, margin=2.5).tolist() == [
        False,
        True,
        True,
        False,
        False,
    ]
    assert len(near_piece(piece, np.zeros((0, 2), np.float32), 1.0)) == 0
    assert not near_piece(piece[:0], xy, 1.0).any()
    assert median_neighbour_distance(piece) == 10.0
    assert median_neighbour_distance(piece[:1]) == 0.0


def test_draws_of_count_and_size() -> None:
    swap = ContextSwap(prob=0.3, max_pieces=4, piece_nuclei_min=5, piece_nuclei_max=64)
    np.random.seed(0)
    counts = np.array([swap.draw_count() for _ in range(4000)])
    assert abs((counts == 0).mean() - 0.7) < 0.03
    assert set(counts[counts > 0]) == {1, 2, 3, 4}
    sizes = np.array([swap.draw_size() for _ in range(4000)])
    assert sizes.min() == 5 and sizes.max() == 64
    # log-uniform: the median is near the geometric mean of the bounds
    assert 15 <= np.median(sizes) <= 22
    assert ContextSwap(rotate=False).draw_angle() == 0.0
    with pytest.raises(AssertionError):
        ContextSwap(piece_nuclei_min=10, piece_nuclei_max=5)


# --------------------------------------------------------------------------
# Swapped crops
# --------------------------------------------------------------------------


def test_default_is_unchanged_and_whole_slides_are_never_swapped(data: dict) -> None:
    control = dataset(data)
    off = dataset(data, context_swap=ContextSwap(prob=0.0))
    assert control.context_swap is None
    for seed in range(5):
        for idx in range(3):
            seed_all(seed)
            a = control[idx]
            seed_all(seed)
            b = off[idx]
            for key in ("features", "pos", "sup_mask", "seq_len"):
                assert torch.equal(a[key], b[key]), key
            assert torch.equal(a["labels"]["nuclei"], b["labels"]["nuclei"])
    whole = dataset(data, context_swap=ContextSwap(prob=1.0), full_slide=True)
    assert whole.context_swap is None and len(whole[0]["pos"]) == N


@pytest.mark.parametrize("rotate", [False, True])
def test_pasted_nuclei_keep_their_labels_shape_and_layout(
    data: dict, rotate: bool
) -> None:
    """Checked for hosts and donors of different resolutions, without augmentations."""
    swap = ContextSwap(prob=1.0, max_pieces=3, piece_nuclei_max=40, rotate=rotate)
    ds = dataset(data, context_swap=swap)
    rec = Recorder(ds)
    names = list(SLIDES)
    donors = set()
    for seed in range(12):
        idx = seed % 3
        seed_all(seed)
        sample = ds[idx]
        host_keep, piece_keep = rec.keep[0], rec.keep[1:]
        assert rec.pos is not None
        n_host = len(host_keep)
        assert len(sample["pos"]) == n_host + sum(len(k) for k in piece_keep)
        assert int(sample["seq_len"]) == len(sample["pos"])
        margin = median_neighbour_distance(rec.pos)

        start = n_host
        raw = sample["pos"].numpy()
        removed, near = np.zeros(len(rec.pos), bool), np.zeros(len(rec.pos), bool)
        for piece, keep, move in zip(rec.pieces, piece_keep, rec.moves, strict=True):
            donor = names[piece.slide]
            assert piece.slide != idx
            donors.add((names[idx], donor))
            table = data["slides"][donor]
            members = piece.index[keep]
            stop = start + len(keep)
            # labels of their own slide
            assert np.array_equal(
                sample["labels"]["nuclei"][start:stop].numpy(), table["labels"][members]
            )
            assert bool(sample["sup_mask"][start:stop].all())
            # layout: distances between the piece's nuclei as on their slide (µm)
            if len(keep) > 1:
                d_new = np.linalg.norm(raw[start:stop][1:] - raw[start], axis=1)
                d_old = np.linalg.norm(
                    table["xy"][members][1:] - table["xy"][members][0], axis=1
                )
                assert np.allclose(d_new, d_old, atol=1e-2)
            # shape: the EFD features of the nuclei on their own slide
            mpp = SLIDES[donor][1]
            own = ds.get_efd_features(
                (table["polygons"][members] / mpp).astype(np.float32), mpp, mpp
            )
            pasted = sample["features"][start:stop].numpy()
            assert np.allclose(pasted[:, :-2], own[:, :-2], atol=2e-3)
            if not rotate:
                long = table["elongated"][members]
                assert np.allclose(pasted[long, -2:], own[long, -2:], atol=2e-3)
            # the crop's nuclei too close to the piece are gone, the others stay
            rot, site = move[:2], move[2]
            piece_xy = piece.pos @ rot.T + site
            assert cKDTree(piece_xy).query(rec.pos[host_keep])[0].min() > margin
            removed[np.setdiff1d(np.arange(len(rec.pos)), host_keep)] = True
            near |= cKDTree(piece_xy).query(rec.pos)[0] <= margin
            start = stop
        assert start == len(sample["pos"])
        assert np.array_equal(removed, near)
    assert {("a", "b"), ("b", "a")} <= donors  # both resolutions as host and as donor


def test_piece_class_is_independent_of_its_site(data: dict) -> None:
    swap = ContextSwap(prob=1.0, max_pieces=1, piece_nuclei_max=12)
    ds = dataset(data, context_swap=swap)
    rec = Recorder(ds)
    table = np.zeros((2, 2), int)
    for seed in range(300):
        seed_all(seed)
        ds[seed % 2]  # the carcinoma slides: crops with both classes
        if not rec.pieces:
            continue
        assert rec.pos is not None and rec.labels is not None
        site = int(np.argmin(np.linalg.norm(rec.pos - rec.moves[0][2], axis=1)))
        table[int(rec.pieces[0].carcinoma), int(rec.labels[site])] += 1
    assert table.min() >= 30, table
    share = table[:, 1] / table.sum(axis=1)  # carcinoma sites, per piece class
    assert abs(share[0] - share[1]) < 0.15, table
    # a carcinoma piece holds carcinoma nuclei, a benign piece of a negative slide none
    seed_all(0)
    piece = ds.grow_piece(0, True, 10)
    assert piece is not None and piece.labels.sum() == 10 and piece.carcinoma
    piece = ds.grow_piece(2, False, 10)
    assert piece is not None and piece.labels.sum() == 0 and len(piece.index) == 10
    assert ds.grow_piece(2, True, 10) is None  # no carcinoma seed on a negative slide


def test_pieces_come_from_the_previous_slide_when_it_has_a_seed(data: dict) -> None:
    ds = dataset(data, context_swap=ContextSwap(prob=1.0, max_pieces=3))
    rec = Recorder(ds)
    reads: list[str] = []
    get_nuclei = ds.get_nuclei

    def counted(path, columns=None):
        reads.append(Path(path).stem)
        return get_nuclei(path, columns)

    ds.get_nuclei = counted  # type: ignore[method-assign]
    seed_all(0)
    ds[0]  # the first crop has no previous slide: its pieces are read from drawn slides
    assert reads[0] == "a" and set(reads[1:]) <= {"b", "n"} and len(reads) > 1
    for host, previous in (
        (1, 0),
        (0, 1),
    ):  # carcinoma slides hold seeds of both classes
        reads.clear()
        ds[host]
        assert rec.pieces and all(p.slide == previous for p in rec.pieces)
        assert len(reads) == 1  # only the crop's own slide
    reads.clear()
    ds[2]
    ds[0]  # after the negative slide: its carcinoma pieces need a drawn carcinoma slide
    assert all(p.slide == (1 if p.carcinoma else 2) for p in rec.pieces)
    reads.clear()
    ds[0]  # the same slide again: never its own donor
    assert rec.pieces and all(p.slide != 0 for p in rec.pieces)


def foci_table(data: dict, tmp_path: Path) -> str:
    """Focus table of the synthetic slides: a focus of the top five rows and one of the rest."""
    rows = []
    for name, table in data["slides"].items():
        index = np.flatnonzero(table["labels"] == 1)
        if len(index) == 0:
            continue
        ids = pd.read_parquet(tmp_path / f"{name}.parquet", columns=["id"])["id"]
        focus = (table["xy"][index, 1] >= 90.0).astype(np.int32)
        sizes = np.bincount(focus)[focus]
        rows.append(
            pd.DataFrame(
                {
                    "slide_key": np.uint64(slide_key(name)),
                    "slide_nuclei": len(ids),
                    "index": index.astype(np.int32),
                    "key": nucleus_keys(ids.to_numpy()[index]),
                    "focus": focus,
                    "focus_nuclei": sizes.astype(np.int32),
                }
            )
        )
    path = tmp_path / "foci.parquet"
    pd.concat(rows, ignore_index=True).to_parquet(path)
    return str(path)


def test_pieces_avoid_the_least_certain_labels(data: dict, tmp_path: Path) -> None:
    foci = foci_table(data, tmp_path)
    # per carcinoma slide: a focus of about 80 nuclei and one of about 380
    swap = ContextSwap(
        prob=1.0,
        max_pieces=3,
        piece_nuclei_max=12,
        carcinoma_min_focus_nuclei=150,
        benign_negative_slides=True,
    )
    ds = dataset(data, foci=foci, context_swap=swap)
    rec = Recorder(ds)
    seen = {True: 0, False: 0}
    for i in range(60):
        seed_all(i)
        ds[i % 2]  # the carcinoma slides as hosts
        for p in rec.pieces:
            seen[p.carcinoma] += 1
            if p.carcinoma:  # the seed is the first nucleus of the growth
                assert p.slide in (0, 1) and p.focus_nuclei[0] > 150
            else:
                assert p.slide == 2 and (p.labels == 0).all()
    assert min(seen.values()) > 20
    # a piece holds no more carcinoma nuclei than the focus of its seed
    capped = ContextSwap(
        prob=1.0,
        max_pieces=3,
        piece_nuclei_min=200,
        piece_nuclei_max=300,
        carcinoma_min_focus_nuclei=50,
    )
    ds = dataset(data, foci=foci, context_swap=capped)
    rec = Recorder(ds)
    sizes = []
    for i in range(60):
        seed_all(i)
        ds[i % 3]
        for p in rec.pieces:
            if p.carcinoma:
                sizes.append((int(p.focus_nuclei[0]), int((p.labels == 1).sum())))
    assert all(n <= focus for focus, n in sizes)
    # the small focus gives pieces of its own size, the large one whole pieces
    assert any(n == focus < 150 for focus, n in sizes)
    assert sum(n >= 200 for _, n in sizes) > 20
    # no slide holds a focus above the limit: carcinoma pieces are left out
    never = ContextSwap(prob=1.0, carcinoma_min_focus_nuclei=10_000)
    ds = dataset(data, foci=foci, context_swap=never)
    rec = Recorder(ds)
    for i in range(10):
        seed_all(i)
        ds[i % 3]
        assert not any(p.carcinoma for p in rec.pieces)
    with pytest.raises(AssertionError, match="needs foci"):
        dataset(data, context_swap=never)


def test_swapped_crops_pass_the_augmentations_and_the_collator(data: dict) -> None:
    from nuclei_graph.data.augmentations import Compose, FieldRotation

    ds = dataset(
        data,
        context_swap=ContextSwap(prob=1.0, max_pieces=2, piece_nuclei_max=30),
        augmentations=Compose([FieldRotation()]),
    )
    seed_all(3)
    samples = [ds[i] for i in (0, 1, 2, 0)]
    for s in samples:
        n = len(s["pos"])
        assert s["features"].shape == (n, 4 * 4 + 3) and s["bboxes"] is None
        assert s["labels"]["nuclei"].shape == (n,) and s["sup_mask"].shape == (n,)
        assert torch.isfinite(s["features"]).all() and torch.isfinite(s["pos"]).all()
        assert torch.allclose(s["pos"].mean(0), torch.zeros(2), atol=1e-2)
        # no two nuclei on top of each other
        assert cKDTree(s["pos"].numpy()).query(s["pos"].numpy(), k=2)[0][:, 1].min() > 1
    batch = GraphCollator(block_size=16, k=4, predict=False, context="knn")(samples)
    total = int(batch["seq_lens"].sum())
    assert total == sum(len(s["pos"]) for s in samples)
    assert batch["labels"]["nuclei"].shape == batch["sup_mask"].shape
    assert int(batch["sup_mask"].sum()) == total


@pytest.mark.parametrize(("mode", "width"), [("bbox", 2), ("efd_own_bbox", 4 * 4 + 3)])
def test_texture_patches_of_pasted_nuclei_are_their_own(
    data: dict, tmp_path: Path, mode: str, width: int
) -> None:
    """Precomputed patches: each patch holds its slide and nucleus."""
    from nuclei_graph.data.datasets.nuclei_features import (
        IDS_FILE,
        PARAMS_FILE,
        PATCHES_FILE,
        ROWS_FILE,
        patches_params,
    )

    root = tmp_path / "patches"
    root.mkdir()
    (root / PARAMS_FILE).write_text(json.dumps(patches_params(4)))
    for s, row in enumerate(data["meta"].itertuples()):
        folder = root / f"slide_id={row.slide_id}"
        folder.mkdir()
        rows = np.random.default_rng(s).permutation(N)  # stored in another order
        patches = np.zeros((N, 3, 4, 4), np.uint8)
        patches[rows, 0], patches[rows, 1] = s, (np.arange(N) % 251)[:, None, None]
        patches[rows, 2] = (np.arange(N) // 251)[:, None, None]
        np.save(folder / PATCHES_FILE, patches)
        np.save(folder / ROWS_FILE, rows)
        ids = pd.read_parquet(row.slide_nuclei_path, columns=["id"])["id"]
        np.save(folder / IDS_FILE, np.sort(ids.to_numpy().astype(str)))
    ds = NucleiClassificationDataset(
        metadata=data["meta"],
        embedding_mode=mode,
        supervision=data["sup"],
        crop_size_min=200,
        crop_size_max=300,
        efd_order=4,
        patch_size=4,
        patches_path=str(root),
        context_swap=ContextSwap(prob=1.0, max_pieces=2, piece_nuclei_max=30),
    )
    rec = Recorder(ds)
    for seed in range(6):
        idx = seed % 3
        seed_all(seed)
        sample = ds[idx]
        n = len(sample["pos"])
        assert sample["bboxes"].shape == (n, 3, 4, 4)
        assert sample["features"].shape == (n, width)
        patches = sample["bboxes"].numpy().astype(int)
        slide = patches[:, 0, 0, 0]
        nucleus = patches[:, 1, 0, 0] + 251 * patches[:, 2, 0, 0]
        members = [(idx, None), *((p.slide, p.index) for p in rec.pieces)]
        start = 0
        for (source, index), keep in zip(members, rec.keep, strict=True):
            stop = start + len(keep)
            assert (slide[start:stop] == source).all()
            if index is not None:
                assert np.array_equal(nucleus[start:stop], index[keep])
            start = stop
        assert start == n and len(rec.pieces) > 0
    with pytest.raises(AssertionError, match="patches_path"):
        NucleiClassificationDataset(
            metadata=data["meta"],
            embedding_mode="bbox",
            supervision=data["sup"],
            patch_size=4,
            context_swap=ContextSwap(),
        )


def test_eval_datasets_drop_the_swap() -> None:
    dm = CropDataModule.__new__(CropDataModule)
    dm.dataset_cfg = OmegaConf.create({"context_swap": {"prob": 0.5}, "foci": None})
    assert dm.eval_dataset_overrides() == {"context_swap": None, "foci": None}


# --------------------------------------------------------------------------
# Configurations and the weights of a checkpoint
# --------------------------------------------------------------------------


def resolved(arm: str, *overrides: str) -> dict:
    from hydra import compose, initialize_config_dir

    import nuclei_graph.__main__  # noqa: F401  (resolvers)

    with initialize_config_dir(
        str(Path(__file__).parents[1] / "configs"), version_base=None, job_name="ml"
    ):
        c = compose(
            "ml",
            overrides=[
                f"experiment/modeling/training=nuclei_level/{arm}",
                "seed=0",
                *overrides,
            ],
        )
    return OmegaConf.to_container(c, resolve=True)  # type: ignore[return-value]


def flat(d: dict, prefix: str = "") -> dict:
    out: dict = {}
    for k, v in d.items():
        out |= flat(v, f"{prefix}{k}.") if isinstance(v, dict) else {f"{prefix}{k}": v}
    return out


def changed(a: dict, b: dict) -> set[str]:
    a, b = flat(a), flat(b)
    return {
        k
        for k in set(a) | set(b)
        if a.get(k, "<absent>") != b.get(k, "<absent>")
        and not k.startswith(("logger.", "metadata."))
    }


def test_context_swap_arm_changes_only_the_swap() -> None:
    control = resolved("small_foci/control")
    arm = resolved("context_paper/context_swap")
    keys = changed(control, arm)
    assert keys and all(
        k.startswith(("data.dataset.context_swap", "benign_epithelium_table"))
        or k in ("data.dataset.benign_epithelium", "data.dataset.foci")
        for k in keys
    ), keys
    assert arm["model"]["train_loss"] == "bce" and arm["init_checkpoint"] is None
    swap = instantiate(arm["data"]["dataset"]["context_swap"])
    assert swap == ContextSwap(
        prob=1.0,
        max_pieces=3,
        piece_nuclei_max=640,
        carcinoma_min_focus_nuclei=50,
        benign_negative_slides=True,
    )

    tuned = resolved("context_paper/context_swap_finetune", "init_checkpoint=x.ckpt")
    assert changed(arm, tuned) == {
        "init_checkpoint",
        "trainer.max_epochs",
        "model.lr",
        "model.warmup_epochs",
    }
    plain = resolved("context_paper/finetune_control", "init_checkpoint=x.ckpt")
    assert changed(tuned, plain) == {
        k for k in flat(tuned) if k.startswith("data.dataset.context_swap")
    } | {"data.dataset.context_swap"}
    assert plain["data"]["dataset"]["context_swap"] is None


def test_load_weights_of_a_checkpoint(tmp_path: Path) -> None:
    from nuclei_graph.__main__ import load_weights

    torch.manual_seed(0)
    source, target = nn.Linear(3, 2), nn.Linear(3, 2)
    path = tmp_path / "model.ckpt"
    torch.save({"state_dict": source.state_dict(), "epoch": 7}, path)
    assert not torch.equal(source.weight, target.weight)
    load_weights(target, str(path))  # type: ignore[arg-type]
    assert torch.equal(source.weight, target.weight)
    assert torch.equal(source.bias, target.bias)
