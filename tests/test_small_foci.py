"""Study small_foci: focus table, seeding, losses, benign-epithelium table, self head.

A1 seeding; A2, A3, A4, A5 and A7 losses; the A5 benign-epithelium table; the B1 self-evidence head.

The defaults must keep the current behaviour.
"""

import random
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from omegaconf import OmegaConf
from torch import nn

from nuclei_graph.data.benign_epithelium import (
    BENIGN_COLUMNS,
    BenignEpitheliumTable,
)
from nuclei_graph.data.datamodules.collator import GraphCollator
from nuclei_graph.data.datamodules.crop import CropDataModule
from nuclei_graph.data.datasets.crop.nuclei_classification import (
    NucleiClassificationDataset,
)
from nuclei_graph.data.foci import FOCI_COLUMNS, FociTable, nucleus_keys, slide_key
from nuclei_graph.data.supervision import (
    AnnotationNucleiSupervision,
    DatasetSupervision,
    SlideSupervision,
)
from nuclei_graph.meta_archs.nuclei import (
    NucleiModelMetaArch,
    crop_balanced_bce,
    floored_focus_weighted_bce,
    floored_focus_weights,
    focus_weighted_bce,
)
from nuclei_graph.modeling.models.transformer import Transformer


# --------------------------------------------------------------------------
# Synthetic slide: 600 nuclei, a large focus (300 carcinoma nuclei) and a small one (12)
# --------------------------------------------------------------------------

N, BIG, SMALL = 600, 300, 12


def make_slide(tmp_path: Path) -> dict:
    rng = np.random.default_rng(0)
    side = int(np.ceil(np.sqrt(N)))
    grid = np.stack(np.meshgrid(np.arange(side), np.arange(side)), -1).reshape(-1, 2)[
        :N
    ]
    centroids = grid * 20.0 + rng.uniform(-3, 3, size=(N, 2))
    t = np.linspace(0, 2 * np.pi, 32, endpoint=False)
    polygons = [
        np.stack([c[0] + a * np.cos(t), c[1] + b * np.sin(t)], 1).ravel()
        for c, a, b in zip(
            centroids, rng.uniform(3, 6, N), rng.uniform(2, 4, N), strict=True
        )
    ]
    ids = [rng.bytes(32).hex() for _ in range(N)]
    float_list = pa.list_(pa.float32())  # as the nuclei tables: list<float>
    pq.write_table(
        pa.table(
            {
                "id": pa.array(ids),
                "polygon": pa.array(
                    [q.astype(np.float32) for q in polygons], float_list
                ),
                "centroid": pa.array(
                    [c.astype(np.float32) for c in centroids], float_list
                ),
            }
        ),
        path := tmp_path / "nuclei.parquet",
    )
    nuclei = pd.read_parquet(path)
    nuclei = nuclei.sort_values("id", ignore_index=True)  # get_nuclei order
    # spatial foci: the BIG left-most nuclei, and the SMALL nuclei nearest the far corner
    xy = np.stack(nuclei["centroid"].tolist())
    focus = np.zeros(N, np.int32)
    focus[np.argsort(xy[:, 0], kind="stable")[:BIG]] = 1
    corner = np.linalg.norm(xy - xy.max(0), axis=1)
    focus[np.argsort(corner, kind="stable")[:SMALL]] = 2
    assert (focus == 1).sum() == BIG and (focus == 2).sum() == SMALL
    labels = (focus > 0).astype(np.float32)
    meta = pd.DataFrame(
        {
            "slide_id": ["s0"],
            "slide_nuclei_path": [str(path)],
            "slide_path": [""],
            "is_carcinoma": [True],
            "mpp_x": [0.5],
            "mpp_y": [0.5],
        }
    )
    sup = DatasetSupervision(
        {
            "s0": SlideSupervision(
                1, AnnotationNucleiSupervision(True, torch.from_numpy(labels))
            )
        }
    )
    car = np.flatnonzero(focus > 0)
    sizes = np.where(focus[car] == 1, BIG, SMALL).astype(np.int32)
    table = pd.DataFrame(
        {
            "slide_key": np.full(len(car), slide_key("s0"), np.uint64),
            "slide_nuclei": np.full(len(car), N, np.int32),
            "index": car.astype(np.int32),
            "key": nucleus_keys(nuclei["id"].to_numpy()[car]),
            "focus": focus[car],
            "focus_nuclei": sizes,
        }
    )[list(FOCI_COLUMNS)]
    foci_path = tmp_path / "foci.parquet"
    table.to_parquet(foci_path)
    return {
        "meta": meta,
        "sup": sup,
        "foci": str(foci_path),
        "ids": nuclei["id"].to_numpy(),
        "focus": focus,
        "labels": labels,
    }


def dataset(slide: dict, **kwargs) -> NucleiClassificationDataset:
    return NucleiClassificationDataset(
        metadata=slide["meta"],
        embedding_mode="efd",
        supervision=slide["sup"],
        crop_size_min=40,
        crop_size_max=80,
        efd_order=4,
        **kwargs,
    )


def seed_all(s: int) -> None:
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)


@pytest.fixture
def slide(tmp_path: Path) -> dict:
    return make_slide(tmp_path)


# --------------------------------------------------------------------------
# Focus table
# --------------------------------------------------------------------------


def test_foci_table_sizes_and_id_check(slide: dict) -> None:
    table = FociTable(slide["foci"])
    sizes = table.focus_sizes("s0", N, slide["ids"])
    expected = np.where(
        slide["focus"] == 1, BIG, np.where(slide["focus"] == 2, SMALL, 0)
    )
    assert np.array_equal(sizes, expected)
    assert table.get("other") is None
    assert np.array_equal(table.focus_sizes("other", 5), np.zeros(5))
    wrong = slide["ids"].copy()
    c, b = np.flatnonzero(slide["focus"] > 0)[0], np.flatnonzero(slide["focus"] == 0)[0]
    wrong[c], wrong[b] = (
        wrong[b],
        wrong[c],
    )  # a carcinoma nucleus swapped with a benign one
    with pytest.raises(AssertionError, match="carcinoma nuclei differ"):
        FociTable(slide["foci"]).get("s0", wrong)
    wrong = slide["ids"].copy()
    c0, c1 = np.flatnonzero(slide["focus"] > 0)[:2]
    wrong[c0], wrong[c1] = wrong[c1], wrong[c0]  # two carcinoma nuclei reordered
    with pytest.raises(AssertionError, match="carcinoma nuclei differ"):
        FociTable(slide["foci"]).get("s0", wrong)
    with pytest.raises(AssertionError, match="nuclei"):
        FociTable(slide["foci"]).get("s0", slide["ids"][:-1])


def test_focus_seed_uniform_over_foci(slide: dict) -> None:
    table = FociTable(slide["foci"])
    pos = np.flatnonzero(slide["labels"] == 1).tolist()
    random.seed(0)
    seeds = [table.focus_seed("s0", pos, slide["ids"])[0] for _ in range(4000)]
    in_small = np.mean(slide["focus"][seeds] == 2)
    assert abs(in_small - 0.5) < 0.03  # uniform over nuclei: 12 / 312 = 0.04
    assert set(seeds) <= set(pos)
    # only foci holding a supervised positive are drawn; no foci -> uniform over the seeds
    only_big = [p for p in pos if slide["focus"][p] == 1]
    assert all(
        slide["focus"][table.focus_seed("s0", only_big)[0]] == 1 for _ in range(200)
    )
    assert table.focus_seed("other", [3, 4]) in ([3], [4])
    assert table.focus_seed("s0", []) == []


# --------------------------------------------------------------------------
# Dataset and collator
# --------------------------------------------------------------------------


def test_default_dataset_draws_unchanged_by_foci(slide: dict) -> None:
    """Loading the focus table (seeding by nucleus) adds labels but no random draw."""
    plain, with_foci = dataset(slide), dataset(slide, foci=slide["foci"])
    assert plain.foci is None and plain.pos_seed_mode == "nucleus"
    for s in range(20):
        seed_all(s)
        a = plain[0]
        seed_all(s)
        b = with_foci[0]
        for key in ("features", "pos", "sup_mask", "seq_len"):
            assert torch.equal(a[key], b[key]), key
        assert torch.equal(a["labels"]["nuclei"], b["labels"]["nuclei"])
        assert "focus_nuclei" not in a["labels"]
        sizes = b["labels"]["focus_nuclei"]
        assert torch.equal(sizes > 0, b["labels"]["nuclei"] == 1)
        assert set(sizes.unique().tolist()) <= {0.0, float(BIG), float(SMALL)}


def test_focus_seeding_reaches_the_small_focus(slide: dict) -> None:
    """Crops grown from focus seeds contain the small focus far more often."""
    counts = {}
    for mode in ("nucleus", "focus"):
        ds = dataset(slide, foci=slide["foci"], pos_seed_mode=mode)
        seed_all(0)
        hits = 0
        for _ in range(300):
            sizes = ds[0]["labels"]["focus_nuclei"]
            hits += int((sizes == SMALL).any())
        counts[mode] = hits
    assert counts["focus"] > 2 * counts["nucleus"] + 20, counts


def test_focus_seed_mode_needs_foci(slide: dict) -> None:
    with pytest.raises(AssertionError, match="focus table"):
        dataset(slide, pos_seed_mode="focus")
    with pytest.raises(AssertionError, match="pos_seed_mode"):
        dataset(slide, foci=slide["foci"], pos_seed_mode="slide")


def test_collator_packs_focus_sizes_with_labels(slide: dict) -> None:
    ds = dataset(slide, foci=slide["foci"])
    seed_all(1)
    samples = [ds[0] for _ in range(3)]
    batch = GraphCollator(block_size=16, k=4, predict=False, context="knn")(samples)
    n = int(batch["seq_lens"].sum())
    sizes, labels = batch["labels"]["focus_nuclei"], batch["labels"]["nuclei"]
    assert sizes.shape == labels.shape
    assert torch.equal(sizes[:n] > 0, labels[:n] == 1)
    assert (sizes[n:] == 0).all()
    plain = GraphCollator(block_size=16, k=4, predict=False, context="knn")(
        [dataset(slide)[0]]
    )
    assert "focus_nuclei" not in plain["labels"]


def test_eval_datasets_drop_the_focus_options() -> None:
    dm = CropDataModule.__new__(CropDataModule)
    dm.dataset_cfg = OmegaConf.create({"foci": "x", "pos_seed_mode": "focus"})
    assert dm.eval_dataset_overrides() == {"foci": None, "pos_seed_mode": "nucleus"}
    dm.dataset_cfg = OmegaConf.create({"foci": "x", "benign_epithelium": "y"})
    assert dm.eval_dataset_overrides() == {"foci": None, "benign_epithelium": None}
    dm.dataset_cfg = OmegaConf.create({})
    assert dm.eval_dataset_overrides() == {}


# --------------------------------------------------------------------------
# Losses
# --------------------------------------------------------------------------


def bce(z: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return nn.functional.binary_cross_entropy_with_logits(z, y, reduction="none")


def test_focus_weighted_bce() -> None:
    z = torch.tensor([0.3, -1.0, 2.0, 0.5, -0.2])
    y = torch.tensor([1.0, 1.0, 0.0, 1.0, 0.0])
    sizes = torch.tensor([4.0, 100.0, 0.0, 25.0, 0.0])
    w = sizes[y == 1] ** -0.5
    weights = torch.ones(5)
    weights[y == 1] = w / w.mean()
    assert torch.isclose(weights[y == 1].mean(), torch.tensor(1.0))
    expected = (weights * bce(z, y)).mean()
    assert torch.allclose(focus_weighted_bce(z, y, sizes, 0.5), expected)
    # equal focus sizes (or power 0): the mean BCE
    same = torch.where(y == 1, 7.0, 0.0)
    assert torch.allclose(focus_weighted_bce(z, y, same, 0.5), bce(z, y).mean())
    assert torch.allclose(focus_weighted_bce(z, y, sizes, 0.0), bce(z, y).mean())
    # no positives: the mean BCE; a positive without a focus size is an error
    assert torch.allclose(
        focus_weighted_bce(z, torch.zeros(5), sizes, 0.5), bce(z, torch.zeros(5)).mean()
    )
    with pytest.raises(AssertionError):
        focus_weighted_bce(z, y, torch.zeros(5), 0.5)


def test_crop_balanced_bce() -> None:
    z = torch.tensor([0.3, -1.0, 2.0, 0.5, -0.2, 1.5, -2.0])
    y = torch.tensor([1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
    crop = torch.tensor([0, 0, 0, 1, 1, 2, 2])  # crop 2: negatives only
    b = bce(z, y)
    c0 = b[0] + (b[1] + b[2]) / 2
    c1 = b[3] + b[4]
    c2 = (b[5] + b[6]) / 2
    expected = (c0 + c1 + c2) / 3
    assert torch.allclose(crop_balanced_bce(z, y, crop, 3), expected)
    # a crop without supervised nuclei is left out
    assert torch.allclose(crop_balanced_bce(z, y, crop, 4), expected)


class Net(nn.Module):
    def forward(self, **kwargs) -> dict:
        n = int(kwargs["seq_lens"].sum())
        x = kwargs["x"][:n]
        return {"nuclei": x[:, :1], "graph": x[:1, 0], "attn_weights": x[:, 0]}


def batch_for_loss() -> dict:
    torch.manual_seed(0)
    n, pad = 11, 5
    labels = (torch.rand(n + pad) > 0.5).float()
    labels[n:] = 0
    sup = torch.ones(n + pad, dtype=torch.bool)
    sup[[2, 7]] = False
    return {
        "features": torch.randn(n + pad, 3),
        "pos": torch.zeros(n + pad, 2),
        "block_mask": None,
        "seq_lens": torch.tensor([4, 7], dtype=torch.int32),
        "global_neighbor_idx": torch.zeros(n + pad, 1, dtype=torch.long),
        "sup_mask": sup,
        "labels": {
            "nuclei": labels,
            "graph": None,
            "focus_nuclei": torch.where(labels == 1, 9.0, 0.0),
        },
    }


@pytest.mark.parametrize("loss", ["bce", "focus_weighted", "crop_balanced", "focal"])
def test_meta_arch_training_loss(loss: str) -> None:
    arch = NucleiModelMetaArch(lr=1e-4, warmup_epochs=1, net=Net(), train_loss=loss)
    arch.log = lambda *a, **k: None  # type: ignore[method-assign]
    batch = batch_for_loss()
    n = int(batch["seq_lens"].sum())
    sup = batch["sup_mask"][:n]
    z = batch["features"][:n, 0][sup]
    y = batch["labels"]["nuclei"][:n][sup]
    got = arch.training_step(batch)
    if loss in (
        "bce",
        "focus_weighted",
    ):  # equal focus sizes: focus_weighted = mean BCE
        assert torch.allclose(got, nn.BCEWithLogitsLoss()(z, y))
    elif loss == "focal":
        assert torch.allclose(got, focal_reference(z, y, 2.0).mean())
    else:
        crop = torch.repeat_interleave(torch.arange(2), torch.tensor([4, 7]))[sup]
        assert torch.allclose(got, crop_balanced_bce(z, y, crop, 2))


def test_meta_arch_rejects_unknown_loss() -> None:
    with pytest.raises(AssertionError):
        NucleiModelMetaArch(lr=1e-4, warmup_epochs=1, net=Net(), train_loss="unknown")


def focal_reference(z: torch.Tensor, y: torch.Tensor, gamma: float) -> torch.Tensor:
    """Per-nucleus focal loss (1 - p_t)^gamma * BCE, no alpha (Lin et al. 2017)."""
    p = torch.sigmoid(z)
    p_t = p * y + (1 - p) * (1 - y)
    return (1 - p_t) ** gamma * bce(z, y)


def test_focal_loss_a7() -> None:
    """A7: gamma = 2, no alpha weighting, mean over the supervised nuclei; gamma 0 = mean BCE."""
    z = torch.tensor([0.3, -1.0, 2.0, 0.5, -0.2, 4.0])
    y = torch.tensor([1.0, 1.0, 0.0, 1.0, 0.0, 1.0])
    arch = NucleiModelMetaArch(lr=1e-4, warmup_epochs=1, net=Net(), train_loss="focal")
    assert arch.focal_gamma == 2.0
    sup = torch.ones(6, dtype=torch.bool)
    got = arch.training_loss({}, z, y, sup)  # type: ignore[arg-type]
    assert torch.allclose(got, focal_reference(z, y, 2.0).mean())
    # positives and negatives are weighted alike (no alpha): swapping the classes and the logits
    assert torch.allclose(got, arch.training_loss({}, -z, 1 - y, sup))  # type: ignore[arg-type]
    arch0 = NucleiModelMetaArch(
        lr=1e-4, warmup_epochs=1, net=Net(), train_loss="focal", focal_gamma=0.0
    )
    assert torch.allclose(
        arch0.training_loss({}, z, y, sup),  # type: ignore[arg-type]
        nn.BCEWithLogitsLoss()(z, y),
    )


def test_loss_defaults_unchanged() -> None:
    """Defaults of the meta-architecture stay the mean BCE (control, A2 and A3 unchanged)."""
    arch = NucleiModelMetaArch(lr=1e-4, warmup_epochs=1, net=Net())
    assert arch.train_loss == "bce"
    assert arch.focus_weight_power == 0.5


# --------------------------------------------------------------------------
# Self-evidence head (B1)
# --------------------------------------------------------------------------


def net_config(**extra) -> dict:
    return OmegaConf.create(
        {
            "efd_order": 4,
            "node_features": 19,
            "norm_dim": 17,
            "dim": 32,
            "hidden_dim": 64,
            "num_heads": 4,
            "num_layers": 2,
            "num_classes": 1,
            "drop_path_rate": 0.0,
            "embedding_mode": "efd",
            "context": "none",  # self-only (needs the standard variant): B1 is independent of it
            "use_rope": True,
            "attention_variant": "standard",
            **extra,
        }
    )


def test_self_head_default_keeps_the_model() -> None:
    torch.manual_seed(0)
    without_key = Transformer(net_config())
    torch.manual_seed(0)
    default = Transformer(net_config(self_head=False))
    assert default.self_head is None
    a, b = without_key.state_dict(), default.state_dict()
    assert a.keys() == b.keys()
    assert all(torch.equal(a[k], b[k]) for k in a)


def test_self_head_adds_a_self_logit() -> None:
    torch.manual_seed(0)
    base = Transformer(net_config())
    torch.manual_seed(0)
    model = Transformer(net_config(self_head=True))
    sd_base, sd = base.state_dict(), model.state_dict()
    assert set(sd) - set(sd_base) == {"self_head.weight", "self_head.bias"}
    assert all(torch.equal(sd_base[k], sd[k]) for k in sd_base)  # created last

    model.eval()
    n, total = 10, 16
    x = torch.randn(total, 19)
    pos = torch.randn(total, 2)
    seq_lens = torch.tensor([6, 4])
    out = model(x=x, pos=pos, block_mask=None, seq_lens=seq_lens)
    assert out["nuclei"].shape == (n, 1)
    assert torch.allclose(out["nuclei"], out["nuclei_context"] + out["nuclei_self"])
    h0 = model.prepare_features(x, pos, None, n, seq_lens)
    assert torch.allclose(out["nuclei_self"], model.self_head(h0[:n]))
    # the context logit is the base model's logit (same parameters)
    base.eval()
    ref = base(x=x, pos=pos, block_mask=None, seq_lens=seq_lens)
    assert torch.allclose(ref["nuclei"], out["nuclei_context"], atol=1e-6)
    assert "nuclei_self" not in ref

    model.train()
    model(x=x, pos=pos, block_mask=None, seq_lens=seq_lens)["nuclei"].sum().backward()
    assert model.self_head.weight.grad is not None
    assert model.class_head.weight.grad is not None


# --------------------------------------------------------------------------
# Wave 2: A4 (floored focus-size weight) and A5 (+ benign-epithelium negatives)
# --------------------------------------------------------------------------

N0, EXPONENT, CAP, BENIGN_WEIGHT = 2000.0, 0.35, 4.0, 2.5


def a4_reference(sizes: np.ndarray) -> np.ndarray:
    """A4 positive weight: clamp((N0 / size)^0.35, 1, 4), no renormalization."""
    return np.clip((N0 / sizes) ** EXPONENT, 1.0, CAP)


def test_floored_focus_weights_a4() -> None:
    """Large foci exactly 1, small foci capped at 4, negatives 1; no renormalization."""
    sizes = torch.tensor(
        [1.0, 5.0, 38.0, 39.0, 200.0, 1999.0, 2000.0, 6000.0, 0.0, 0.0]
    )
    y = torch.tensor([1.0] * 8 + [0.0, 0.0])
    w = floored_focus_weights(y, sizes, N0, EXPONENT, CAP)
    assert (
        w[0] == 4.0 and w[1] == 4.0 and w[2] == 4.0
    )  # (2000 / 38)^0.35 = 4.0006: capped
    assert 3.9 < w[3] < 4.0
    assert torch.allclose(
        w[:8], torch.from_numpy(a4_reference(sizes[:8].numpy())).float()
    )
    assert w[5] > 1.0 and w[6] == 1.0 and w[7] == 1.0  # n0 and larger: exactly 1
    assert torch.equal(w[8:], torch.ones(2))
    # no renormalization: a batch of large foci only keeps weight 1, the weights do not depend on
    # the other nuclei of the batch
    assert torch.equal(
        floored_focus_weights(
            torch.ones(3), torch.tensor([5e3, 1e4, 3e4]), N0, EXPONENT, CAP
        ),
        torch.ones(3),
    )
    assert torch.equal(
        floored_focus_weights(y[:2], sizes[:2], N0, EXPONENT, CAP), w[:2]
    )
    with pytest.raises(AssertionError, match="focus size"):
        floored_focus_weights(torch.ones(2), torch.zeros(2), N0, EXPONENT, CAP)


def test_floored_focus_weighted_bce_a4_a5() -> None:
    """mean(w x BCE) over all nuclei; A5 weights only the benign-epithelium negatives."""
    z = torch.tensor([0.3, -1.0, 2.0, 0.5, -0.2, 4.0, 1.5])
    y = torch.tensor([1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0])
    sizes = torch.tensor([10.0, 5000.0, 0.0, 300.0, 0.0, 0.0, 0.0])
    benign = torch.tensor([False, False, True, False, False, True, False])
    w4 = torch.tensor(
        [
            *a4_reference(np.array([10.0, 5000.0])),
            1.0,
            a4_reference(np.array([300.0]))[0],
            1.0,
            1.0,
            1.0,
        ]
    ).float()
    expected4 = (w4 * bce(z, y)).sum() / 7
    got4 = floored_focus_weighted_bce(z, y, sizes, N0, EXPONENT, CAP)
    assert torch.allclose(got4, expected4)
    w5 = w4.clone()
    w5[benign] = BENIGN_WEIGHT
    got5 = floored_focus_weighted_bce(
        z, y, sizes, N0, EXPONENT, CAP, benign, BENIGN_WEIGHT
    )
    assert torch.allclose(got5, (w5 * bce(z, y)).sum() / 7)
    w = floored_focus_weights(y, sizes, N0, EXPONENT, CAP, benign, BENIGN_WEIGHT)
    assert torch.equal(w != w4, benign)  # only the benign-epithelium negatives change
    assert bool((y[benign] == 0).all())
    with pytest.raises(AssertionError, match="benign-epithelium flag on a positive"):
        floored_focus_weights(y, sizes, N0, EXPONENT, CAP, y > 0.5, BENIGN_WEIGHT)


def test_meta_arch_a4_a5() -> None:
    """The meta-architecture's A4 / A5 loss: supervised nuclei only; A5 needs the flags."""
    batch = batch_for_loss()
    n = int(batch["seq_lens"].sum())
    sup = batch["sup_mask"][:n]
    labels = batch["labels"]["nuclei"]
    batch["labels"]["focus_nuclei"] = torch.where(
        labels == 1, torch.arange(len(labels)).float() * 400 + 10, 0.0
    )
    benign = (labels == 0) & (torch.arange(len(labels)) % 2 == 0)
    batch["labels"]["benign_epithelium"] = benign
    z = batch["features"][:n, 0][sup]
    y = labels[:n][sup]
    sizes = batch["labels"]["focus_nuclei"][:n][sup]
    a4 = NucleiModelMetaArch(
        lr=1e-4, warmup_epochs=1, net=Net(), train_loss="floored_focus_weighted"
    )
    assert (a4.focus_weight_n0, a4.focus_weight_exponent, a4.focus_weight_cap) == (
        N0,
        EXPONENT,
        CAP,
    )
    a4.log = lambda *a, **k: None  # type: ignore[method-assign]
    assert torch.allclose(
        a4.training_step(batch),
        floored_focus_weighted_bce(z, y, sizes, N0, EXPONENT, CAP),
    )
    a5 = NucleiModelMetaArch(
        lr=1e-4,
        warmup_epochs=1,
        net=Net(),
        train_loss="floored_focus_weighted",
        benign_epithelium_weight=BENIGN_WEIGHT,
    )
    a5.log = lambda *a, **k: None  # type: ignore[method-assign]
    expected = floored_focus_weighted_bce(
        z, y, sizes, N0, EXPONENT, CAP, benign[:n][sup], BENIGN_WEIGHT
    )
    assert torch.allclose(a5.training_step(batch), expected)
    assert not torch.allclose(expected, a4.training_step(batch))
    del batch["labels"]["benign_epithelium"]
    with pytest.raises(AssertionError, match="benign_epithelium"):
        a5.training_step(batch)
    with pytest.raises(AssertionError, match="floored_focus_weighted"):
        NucleiModelMetaArch(
            lr=1e-4, warmup_epochs=1, net=Net(), benign_epithelium_weight=BENIGN_WEIGHT
        )
    # validation stays the unweighted mean BCE (checkpoint rule)
    a5.val_step_losses, a5.val_step_sizes = [], []
    batch["labels"]["benign_epithelium"] = benign
    a5.validation_step(batch)
    assert torch.allclose(
        a5.val_step_losses[0] / a5.val_step_sizes[0], bce(z, y).mean()
    )
    assert (
        NucleiModelMetaArch(
            lr=1e-4, warmup_epochs=1, net=Net()
        ).benign_epithelium_weight
        == 1.0
    )


def add_negative_slide_and_benign_table(slide: dict, tmp_path: Path) -> dict:
    """A negative slide n0 (the same nuclei, labels 0) and a benign-epithelium table.

    s0 (carcinoma): every third non-carcinoma nucleus is benign epithelium; n0: every third nucleus,
    carcinoma-shaped regions included (class 2 on a negative slide).
    """
    meta = pd.concat(
        [slide["meta"], slide["meta"].assign(slide_id="n0", is_carcinoma=False)],
        ignore_index=True,
    )
    sup = DatasetSupervision(
        {
            **slide["sup"].supervision_map,
            "n0": SlideSupervision(
                0, AnnotationNucleiSupervision(False, torch.zeros(N))
            ),
        }
    )
    every_third = np.arange(N) % 3 == 0
    flags = {"s0": every_third & (slide["focus"] == 0), "n0": every_third}
    keys = nucleus_keys(slide["ids"])
    rows = [
        pd.DataFrame(
            {
                "slide_key": np.full(int(f.sum()), slide_key(s), np.uint64),
                "slide_nuclei": np.full(int(f.sum()), N, np.int32),
                "index": np.flatnonzero(f).astype(np.int32),
                "key": keys[f],
            }
        )
        for s, f in flags.items()
    ]
    path = tmp_path / "benign.parquet"
    pd.concat(rows, ignore_index=True)[list(BENIGN_COLUMNS)].to_parquet(path)
    return {**slide, "meta": meta, "sup": sup, "benign": str(path), "flags": flags}


def test_benign_table_flags_and_id_check(slide: dict, tmp_path: Path) -> None:
    s = add_negative_slide_and_benign_table(slide, tmp_path)
    table = BenignEpitheliumTable(s["benign"])
    assert len(table) == 2
    for sid in ("s0", "n0"):
        assert np.array_equal(table.mask(sid, N, s["ids"]), s["flags"][sid])
    assert not table.mask("other", 5).any()
    cols = pd.read_parquet(s["benign"]).columns
    assert list(cols) == [
        "slide_key",
        "slide_nuclei",
        "index",
        "key",
    ]  # no slide identifier
    wrong = s["ids"].copy()
    b, o = np.flatnonzero(s["flags"]["s0"])[0], np.flatnonzero(~s["flags"]["s0"])[0]
    wrong[b], wrong[o] = wrong[o], wrong[b]
    with pytest.raises(AssertionError, match="nuclei differ"):
        BenignEpitheliumTable(s["benign"]).get("s0", wrong)
    with pytest.raises(AssertionError, match="nuclei"):
        BenignEpitheliumTable(s["benign"]).get("s0", s["ids"][:-1])


def test_a5_dataset_flags_negatives_only_and_draws_unchanged(
    slide: dict, tmp_path: Path
) -> None:
    """Loading the tables draws no random number: crops identical to the control's.

    The flags lie on negatives only, and negative slides carry no positive label.
    """
    s = add_negative_slide_and_benign_table(slide, tmp_path)
    control = dataset(s)
    a5 = dataset(s, foci=s["foci"], benign_epithelium=s["benign"])
    a4 = dataset(s, foci=s["foci"])
    assert control.benign_epithelium is None and a4.benign_epithelium is None
    for seed in range(20):
        for idx in (0, 1):
            seed_all(seed)
            a = control[idx]
            seed_all(seed)
            b = a5[idx]
            seed_all(seed)
            c = a4[idx]
            for key in ("features", "pos", "sup_mask", "seq_len"):
                assert torch.equal(a[key], b[key]), key
                assert torch.equal(a[key], c[key]), key
            assert torch.equal(a["labels"]["nuclei"], b["labels"]["nuclei"])
            assert "benign_epithelium" not in a["labels"]
            assert "benign_epithelium" not in c["labels"]
            flags, y = b["labels"]["benign_epithelium"], b["labels"]["nuclei"]
            assert flags.dtype == torch.bool and flags.shape == y.shape
            assert not bool((flags & (y == 1)).any())
            if idx == 1:  # negative slide
                assert bool((y == 0).all())
                assert bool((b["labels"]["focus_nuclei"] == 0).all())
    batch = GraphCollator(block_size=16, k=4, predict=False, context="knn")(
        [a5[0], a5[1]]
    )
    n = int(batch["seq_lens"].sum())
    flags = batch["labels"]["benign_epithelium"]
    assert flags.dtype == torch.bool and flags.shape == batch["labels"]["nuclei"].shape
    assert flags[:n].any() and not flags[n:].any()
    assert not bool((flags[:n] & (batch["labels"]["nuclei"][:n] == 1)).any())


# Step 0 (postprocessing/foci_training/small_foci_w2_weights.py): 200 training batches of seed 0 (A2's config),
# aggregated to positive nuclei per batch, focus-area bin and focus size, and the negatives per batch
# (no identifiers). Its reported A4 medians per bin and pooled positive / negative weight ratios:
STEP0 = Path(__file__).parent / "data" / "small_foci_w2_step0"
STEP0_A4_MEDIAN = {
    "<5 nuclei": 4.0,
    "0-0.001": 4.0,
    "0.001-0.003": 4.0,
    "0.003-0.01": 4.0,
    "0.01-0.03": 3.0203959167873817,
    "0.03-0.1": 2.0423013606691836,
    "0.1-0.3": 1.4168861171681972,
    "0.3-1": 1.0,
    "1-3": 1.0,
    "3-10": 1.0,
}
STEP0_POOLED = {"A4": 0.8372095803012095, "A5": 0.6224207336447389}
STEP0_FIRST_BATCHES = {  # batch: (A4, A5) ratios of batch_ratios.csv
    0: (0.6733451578964214, 0.4869572459319144),
    1: (0.8945731419214134, 0.6201274938317565),
}


def test_a4_a5_weights_reproduce_step0() -> None:
    """The training loss's weights reproduce Step 0's numbers.

    `floored_focus_weights` gives Step 0's A4 medians per area bin, its per-batch ratios on fixed
    batches and its pooled ratios (0.84 A4, 0.62 A5).
    """
    counts = pd.read_parquet(STEP0 / "positive_size_counts.parquet")
    neg = pd.read_csv(STEP0 / "batch_negatives.csv").set_index("batch")
    assert len(neg) == 200 and set(counts["batch"]) == set(neg.index)
    sizes = np.sort(counts["size"].unique()).astype(np.float32)
    w = floored_focus_weights(
        torch.ones(len(sizes)), torch.from_numpy(sizes), N0, EXPONENT, CAP
    ).numpy()
    counts["w"] = w[np.searchsorted(sizes, counts["size"].to_numpy())]
    for b, expected in STEP0_A4_MEDIAN.items():
        q = counts[counts["bin"] == b]
        median = float(np.median(np.repeat(q["w"].to_numpy(), q["count"].to_numpy())))
        assert median == pytest.approx(expected, rel=1e-6), b

    def ratios(c: pd.DataFrame, n: pd.DataFrame) -> tuple[float, float]:
        pos_w = float((c["w"] * c["count"]).sum())
        neg_w = float(n["negatives"].sum())
        benign_w = neg_w + (BENIGN_WEIGHT - 1) * float(
            n["benign_epithelium_negatives"].sum()
        )
        return pos_w / neg_w, pos_w / benign_w

    for batch, expected in STEP0_FIRST_BATCHES.items():
        got = ratios(counts[counts["batch"] == batch], neg.loc[[batch]])
        assert got == pytest.approx(expected, rel=1e-5), batch
    a4, a5 = ratios(counts, neg)
    assert a4 == pytest.approx(STEP0_POOLED["A4"], rel=1e-5)
    assert a5 == pytest.approx(STEP0_POOLED["A5"], rel=1e-5)
    assert round(a4, 2) == 0.84 and round(a5, 2) == 0.62


ARMS_W2 = (
    "a7_focal",
    "a4_floored_focus_weight",
    "a5_floored_focus_weight_benign_epithelium",
)
LOSS_KEYS = (  # the only resolved keys allowed to differ from the control (besides labels)
    "model.train_loss",
    "model.focal_gamma",
    "model.focus_weight_n0",
    "model.focus_weight_exponent",
    "model.focus_weight_cap",
    "model.benign_epithelium_weight",
    "data.dataset.foci",  # focus sizes only (pos_seed_mode stays nucleus)
    "data.dataset.benign_epithelium",
    "benign_epithelium_table",
    "benign_epithelium_table_run",
)


def resolved_training_config(arm: str) -> dict:
    from hydra import compose, initialize_config_dir

    import nuclei_graph.__main__  # noqa: F401  (code_commit / code_dirty resolvers)

    with initialize_config_dir(
        str(Path(__file__).parents[1] / "configs"), version_base=None, job_name="ml"
    ):
        c = compose(
            "ml",
            overrides=[
                f"experiment/modeling/training=nuclei_level/small_foci/{arm}",
                "seed=0",
            ],
        )

    def flat(d: dict, prefix: str = "") -> dict:
        out = {}
        for k, v in d.items():
            out |= (
                flat(v, f"{prefix}{k}.") if isinstance(v, dict) else {f"{prefix}{k}": v}
            )
        return out

    return flat(OmegaConf.to_container(c, resolve=True))  # type: ignore[arg-type]


@pytest.mark.parametrize("arm", ARMS_W2)
def test_wave2_configs_change_only_the_loss(arm: str) -> None:
    """Seed, sampler, splits, epochs, augmentations and the checkpoint rule as the control."""
    control, c = resolved_training_config("control"), resolved_training_config(arm)
    changed = {
        k
        for k in set(control) | set(c)
        if control.get(k, "<absent>") != c.get(k, "<absent>")
        and not k.startswith(("logger.", "metadata."))
    }
    assert changed <= set(LOSS_KEYS), changed - set(LOSS_KEYS)
    assert c["seed"] == 0 and c["monitor"] == "validation/loss"
    assert c["checkpoint_mode"] == "min"
    assert c.get("data.dataset.pos_seed_mode", "nucleus") == "nucleus"
    if arm != "a7_focal":
        assert c["metadata.hyperparams.code_commit"] != "unknown"


def test_wave2_selection_rule_as_committed() -> None:
    """The committed rule: boundaries inclusive / strict as written."""
    from postprocessing.foci_training.small_foci_w2_radboud import (
        apply_selection,
        selection_rule,
    )

    rule = selection_rule()
    assert rule["reference"] == "control"

    def comp(small: tuple, large_u: float, neg_lo: float, auprc: float) -> pd.DataFrame:
        rows = [
            ("recall_small_mFPR", small[0], small[1], 0.0),
            ("recall_large_mFPR", -0.01, large_u, 0.0),
            ("FPR_neg_mFPR", 0.0, 0.0, neg_lo),
            ("AUPRC", auprc, 0.0, 0.0),
        ]
        return pd.DataFrame(
            [
                {
                    "model": "x",
                    "reference": "control",
                    "metric": m,
                    "difference": d,
                    "seed_units": u,
                    "ci_lo": lo,
                    "ci_hi": 1.0,
                }
                for m, d, u, lo in rows
            ]
        )

    def verdict(*args) -> bool:
        return bool(apply_selection(rule, comp(*args), ["x"])["qualifies"].iloc[0])

    assert verdict((0.10, 2.01), -2.0, 0.0, -0.005)  # all at their boundaries
    assert not verdict((0.0999, 5.0), 0.0, -1.0, 0.0)  # small-focus difference
    assert not verdict((0.2, 2.0), 0.0, -1.0, 0.0)  # units must be strictly above 2
    assert not verdict((0.2, 5.0), -2.01, -1.0, 0.0)  # large-focus recall
    assert not verdict(
        (0.2, 5.0), 0.0, 0.0001, 0.0
    )  # negative-slide FPR interval above 0
    assert not verdict((0.2, 5.0), 0.0, -1.0, -0.0051)  # AUPRC


def test_wave2_neighbour_share_bins() -> None:
    from postprocessing.foci_training.small_foci_w2_radboud import share_bins

    config = OmegaConf.create(
        {"w2": {"neighbour_share_bins": [0.0, 0.25, 0.5, 0.75, 1.0]}}
    )
    share = np.array([np.nan, 0.0, 6 / 24, 0.2499, 0.5, 17 / 24, 0.75, 1.0])
    b, labels = share_bins(config, share)
    assert labels == ["0-0.25", "0.25-0.5", "0.5-0.75", "0.75-1"]
    assert b.tolist() == [-1, 0, 1, 0, 2, 2, 3, 3]
