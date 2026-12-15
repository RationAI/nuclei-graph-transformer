"""Input perturbations of the stable concepts (tab:res-interventions).

Tests whether changing one geometric property of the input changes the concept activations
as their morphometry predicts. Targets are the most activated test nuclei of each stable
concept, with random active and inactive nuclei as controls. The model runs on a crop of the
nuclei nearest to the target, before and after each perturbation: spreading or compressing the
neighbourhood, rounding or rotating nuclei, and removing the nearest neighbours.

Perturbed crops keep the block partition of the unperturbed crop, since moving nuclei would
otherwise re-sort the k-NN attention blocks; the `*_resort` variants check this choice.

Stages: `check` (crop against whole-slide codes), `run` (resumable, one file per slide),
`report` (tables and figures). Settings and hypotheses: configs/xai/concept_perturbation.yaml.

    python -m xai.concept_perturbation +experiment=xai/radboud
"""

import json
import math
import tempfile
import time
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path

import hydra
import matplotlib


matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
import torch
from einops import rearrange
from hydra.utils import instantiate
from lightning.fabric.utilities.apply_func import move_data_to_device
from numpy.typing import NDArray
from omegaconf import DictConfig, OmegaConf
from rationai.mlkit import autolog, with_cli_args
from rationai.mlkit.lightning.loggers import MLFlowLogger
from tqdm import tqdm

from nuclei_graph.data.block_mask import (
    BlockMask,
    _MaskMod,
    pack_and_shift_knn_indices,
)
from nuclei_graph.data.datamodules.collator import GraphCollator
from nuclei_graph.data.datasets.crop.base import BaseCropDataset
from nuclei_graph.data.efd import elliptic_fourier_descriptors
from nuclei_graph.mlflow_utils import tag_parent_run
from nuclei_graph.nuclei_graph_typing import Sample
from nuclei_graph.xai.runtime import setup_precision
from nuclei_graph.xai.sae import load_autoencoder
from xai.concept_masks import code_commit
from xai.concept_morphometry import FIG_W_CM, THESIS_RC, concept_letters


NUM_CONCEPTS = 16
GROUPS = ("top", "active", "inactive")
JUDGED_GROUPS = ("top", "active")  # hypotheses: top (pre-specified), active (added)

PERTURBATIONS = (
    "spread",
    "compress",
    "nbr_ellipse",
    "own_ellipse",
    "own_circle",
    "nbr_rotate",
    "remove_8nn",
)
RESORT = ("spread_resort", "compress_resort", "remove_8nn_resort")
VARIANTS = ("none", *PERTURBATIONS, *RESORT)
LABELS = {
    "spread": "P1 spread x1.5",
    "compress": "P1 compress x0.75",
    "nbr_ellipse": "P2 neighbours → ellipse",
    "own_ellipse": "P3 own → ellipse",
    "own_circle": "P3 own → circle",
    "nbr_rotate": "P4 neighbours rotated",
    "remove_8nn": "P5 8-NN removed",
    "spread_resort": "P1 spread x1.5 (re-sorted)",
    "compress_resort": "P1 compress x0.75 (re-sorted)",
    "remove_8nn_resort": "P5 8-NN removed (re-sorted)",
}
SHORT = {
    "spread": "spread\n$\\times$1.5",
    "compress": "compress\n$\\times$0.75",
    "nbr_ellipse": "nbrs $\\to$\nellipse",
    "own_ellipse": "own $\\to$\nellipse",
    "own_circle": "own $\\to$\ncircle",
    "nbr_rotate": "nbrs\nrotated",
    "remove_8nn": "8-NN\nremoved",
}


@dataclass(frozen=True)
class Perturbation:
    """Settings `perturbation` of configs/xai/concept_perturbation.yaml."""

    crop_size: int
    radius_um: float
    spread: float
    compress: float
    num_removed: int


def predicted_signs(hypotheses: Mapping[str, Mapping[str, int]]) -> dict:
    """(concept, perturbation) -> predicted sign of Δκ."""
    return {
        (letter, name): sign
        for letter, signs in hypotheses.items()
        for name, sign in signs.items()
    }


# --- targets ---


def top_rows(
    kappa: NDArray, slide_codes: NDArray, n: int, max_per_slide: int
) -> NDArray:
    """The `n` rows with the highest κ > 0, at most `max_per_slide` per slide, descending."""
    order = np.argsort(-kappa, kind="stable")
    per_slide: dict[int, int] = {}
    rows = []
    for i in order:
        if kappa[i] <= 0 or len(rows) >= n:
            break
        s = int(slide_codes[i])
        if per_slide.get(s, 0) >= max_per_slide:
            continue
        per_slide[s] = per_slide.get(s, 0) + 1
        rows.append(i)
    return np.asarray(rows, dtype=np.int64)


def select_targets(
    codes: NDArray,
    slide_codes: NDArray,
    concepts: dict[str, int],
    n: int,
    max_per_slide: int,
    seed: int,
) -> pd.DataFrame:
    """(concept, group, row) of the targets; `codes` (n, k) are the whole-slide κ."""
    rng = np.random.default_rng(seed)
    frames = []
    for letter, j in concepts.items():
        kappa = np.asarray(codes[:, j])
        active = np.flatnonzero(kappa > 0)
        inactive = np.flatnonzero(kappa == 0)
        groups = {
            "top": top_rows(kappa, slide_codes, n, max_per_slide),
            "active": np.sort(rng.choice(active, n, replace=False)),
            "inactive": np.sort(rng.choice(inactive, n, replace=False)),
        }
        for group, rows in groups.items():
            assert len(rows) == n, f"{letter} {group}: {len(rows)} targets"
            frames.append(
                pd.DataFrame(
                    {
                        "concept": letter,
                        "sae_index": j,
                        "group": group,
                        "row": rows,
                        "kappa_slide": kappa[rows],
                    }
                )
            )
    targets = pd.concat(frames, ignore_index=True)
    targets["slide"] = slide_codes[targets["row"]]
    return targets


# --- geometry (any unit; polygons (n, v, 2), centroids (n, 2)) ---


def polygon_area(polygons: NDArray) -> NDArray:
    """Signed shoelace area of each polygon (positive counter-clockwise in x-right, y-up)."""
    x, y = polygons[..., 0], polygons[..., 1]
    return 0.5 * (x * np.roll(y, -1, axis=-1) - np.roll(x, -1, axis=-1) * y).sum(-1)


def first_harmonic(polygons: NDArray) -> NDArray:
    """The first EFD harmonic (a, b, c, d) of each polygon, start-point normalised.

    Computed by `nuclei_graph.data.efd.elliptic_fourier_descriptors`, as the model's
    features: (a, c) is the semi-major axis, (b, d) the semi-minor one.
    """
    return elliptic_fourier_descriptors(np.asarray(polygons, np.float64), order=1)[:, 0]


def ellipse_polygons(polygons: NDArray, centroids: NDArray) -> NDArray:
    """Each polygon's first-harmonic ellipse, scaled to its area, centred on `centroids`.

    Same vertex count and winding as the polygon; the orientation and axis ratio are the
    first harmonic's. The area matched is the polygon's (shoelace) area.
    """
    a, b, c, d = first_harmonic(polygons).T
    t = np.linspace(0, 2 * np.pi, polygons.shape[1], endpoint=False)
    x = a[:, None] * np.cos(t) + b[:, None] * np.sin(t)
    y = c[:, None] * np.cos(t) + d[:, None] * np.sin(t)
    return scaled_to_area(np.stack([x, y], -1), polygons, centroids)


def circle_polygons(polygons: NDArray, centroids: NDArray) -> NDArray:
    """A circle of each polygon's area around `centroids` (same vertex count and winding)."""
    t = np.linspace(0, 2 * np.pi, polygons.shape[1], endpoint=False)
    unit = np.broadcast_to(np.stack([np.cos(t), np.sin(t)], -1), polygons.shape)
    return scaled_to_area(unit.astype(np.float64), polygons, centroids)


def scaled_to_area(shapes: NDArray, polygons: NDArray, centroids: NDArray) -> NDArray:
    """`shapes` (centred at 0) scaled to the polygons' areas, moved to `centroids`."""
    target = np.abs(polygon_area(np.asarray(polygons, np.float64)))
    current = np.abs(polygon_area(shapes))
    scale = np.sqrt(target / np.maximum(current, np.finfo(np.float64).tiny))
    out = shapes * scale[:, None, None] + np.asarray(centroids, np.float64)[:, None]
    return match_winding(out, polygons)


def match_winding(new: NDArray, old: NDArray) -> NDArray:
    flip = np.sign(polygon_area(new)) != np.sign(
        polygon_area(np.asarray(old, np.float64))
    )
    new[flip] = new[flip, ::-1]
    return new


def moment_axis_ratio(polygons: NDArray) -> NDArray:
    """Major / minor axis of each polygon's second-moment (inertia) ellipse, >= 1."""
    p = np.asarray(polygons, np.float64)
    x, y = p[..., 0], p[..., 1]
    xn, yn = np.roll(x, -1, axis=-1), np.roll(y, -1, axis=-1)
    cross = x * yn - xn * y
    area = 0.5 * cross.sum(-1)
    cx = ((x + xn) * cross).sum(-1) / (6 * area)
    cy = ((y + yn) * cross).sum(-1) / (6 * area)
    sxx = ((x**2 + x * xn + xn**2) * cross).sum(-1) / (12 * area) - cx**2
    syy = ((y**2 + y * yn + yn**2) * cross).sum(-1) / (12 * area) - cy**2
    sxy = ((x * yn + 2 * x * y + 2 * xn * yn + xn * y) * cross).sum(-1) / (
        24 * area
    ) - cx * cy
    half_trace, det = (sxx + syy) / 2, sxx * syy - sxy**2
    root = np.sqrt(np.maximum(half_trace**2 - det, 0))
    return np.sqrt((half_trace + root) / np.maximum(half_trace - root, 1e-300))


def rotate_polygons(polygons: NDArray, centroids: NDArray, angles: NDArray) -> NDArray:
    """Each polygon rotated about its centroid by its angle (radians)."""
    cos, sin = np.cos(angles)[:, None], np.sin(angles)[:, None]
    p = np.asarray(polygons, np.float64) - np.asarray(centroids)[:, None]
    x = cos * p[..., 0] - sin * p[..., 1]
    y = sin * p[..., 0] + cos * p[..., 1]
    return np.stack([x, y], -1) + np.asarray(centroids)[:, None]


def within_radius(centroids: NDArray, target: int, radius: float) -> NDArray:
    """Indices of the nuclei with centroid distance < `radius` from `target`, without it."""
    d = np.linalg.norm(centroids - centroids[target], axis=1)
    idx = np.flatnonzero(d < radius)
    return idx[idx != target]


def nearest(centroids: NDArray, target: int, n: int) -> NDArray:
    """The `n` nearest nuclei to `target` (without it), nearest first."""
    d = np.linalg.norm(centroids - centroids[target], axis=1)
    d[target] = np.inf
    n = min(n, len(d) - 1)
    idx = np.argpartition(d, n - 1)[:n] if n > 0 else np.empty(0, np.int64)
    return idx[np.argsort(d[idx], kind="stable")]


def crop_around(centroids: NDArray, target: int, size: int) -> NDArray:
    """The `size` nuclei nearest to `target` (it included), in ascending index order."""
    if len(centroids) <= size:
        return np.arange(len(centroids))
    d = np.linalg.norm(centroids - centroids[target], axis=1)
    d[target] = -1.0  # first, also among nuclei at the same centroid
    return np.sort(np.argpartition(d, size - 1)[:size])


# --- crops and variants ---


@dataclass
class Crop:
    """One target's crop. Local indices; µm centroids, px polygons (as the nuclei table)."""

    target: int  # local index of the target
    centroids_um: NDArray[np.float32]  # (n, 2)
    centroids_px: NDArray[np.float64]  # (n, 2)
    polygons_px: NDArray[np.float32]  # (n, v, 2)
    features: NDArray[np.float32]  # (n, f)
    mpp: float


@dataclass
class Variant:
    keep: NDArray[np.int64]  # local indices of the nuclei in the run, ascending
    centroids_um: NDArray[np.float32]  # (n, 2), of all crop nuclei
    polygons: dict[int, NDArray] = field(default_factory=dict)  # local index -> new px
    resort: bool = False
    n_changed: int = 0


def make_variants(
    crop: Crop, rng: np.random.Generator, settings: Perturbation
) -> dict[str, Variant]:
    t, c_um, c_px, mpp = crop.target, crop.centroids_um, crop.centroids_px, crop.mpp
    n = len(c_um)
    all_idx = np.arange(n)
    near = within_radius(c_um.astype(np.float64), t, settings.radius_um)
    out: dict[str, Variant] = {"none": Variant(all_idx, c_um)}

    for name in ("spread", "compress"):
        factor = getattr(settings, name)
        new_um = c_um.astype(np.float64).copy()
        new_um[near] = c_um[t] + factor * (c_um[near] - c_um[t].astype(np.float64))
        shift_px = (new_um[near] - c_um[near]) / mpp
        polys = {
            int(i): crop.polygons_px[i] + shift_px[k][None] for k, i in enumerate(near)
        }
        for resort in (False, True):
            key = f"{name}_resort" if resort else name
            out[key] = Variant(
                all_idx, new_um.astype(np.float32), polys, resort, len(near)
            )

    if len(near):
        ell = ellipse_polygons(crop.polygons_px[near], c_px[near])
        out["nbr_ellipse"] = Variant(
            all_idx,
            c_um,
            dict(zip(near.tolist(), ell, strict=True)),
            n_changed=len(near),
        )
        angles = rng.uniform(0, 2 * np.pi, len(near))
        rot = rotate_polygons(crop.polygons_px[near], c_px[near], angles)
        out["nbr_rotate"] = Variant(
            all_idx,
            c_um,
            dict(zip(near.tolist(), rot, strict=True)),
            n_changed=len(near),
        )
    else:  # nothing to change: the unperturbed run
        out["nbr_ellipse"] = Variant(all_idx, c_um)
        out["nbr_rotate"] = Variant(all_idx, c_um)

    own = crop.polygons_px[[t]]
    out["own_ellipse"] = Variant(
        all_idx, c_um, {t: ellipse_polygons(own, c_px[[t]])[0]}, n_changed=1
    )
    out["own_circle"] = Variant(
        all_idx, c_um, {t: circle_polygons(own, c_px[[t]])[0]}, n_changed=1
    )

    removed = nearest(c_um.astype(np.float64), t, settings.num_removed)
    keep = np.setdiff1d(all_idx, removed)
    out["remove_8nn"] = Variant(keep, c_um, n_changed=len(removed))
    out["remove_8nn_resort"] = Variant(keep, c_um, resort=True, n_changed=len(removed))
    assert set(out) == set(VARIANTS)
    return out


def variant_inputs(
    crop: Crop,
    variant: Variant,
    base_order: NDArray[np.int64],
    centre: NDArray,
    extractor: "SlideNuclei",
) -> tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.int64] | None, int]:
    """(features, centred positions, fixed order or None, target position) of a run.

    Rows follow `variant.keep`; the fixed order is `base_order` (the unperturbed crop's
    spatial sort, local indices) restricted to `keep`, None to re-sort.
    """
    features = crop.features.copy()
    if variant.polygons:
        idx = np.fromiter(variant.polygons, np.int64)
        polys = np.stack([variant.polygons[i] for i in idx.tolist()]).astype(np.float32)
        features[idx] = extractor.get_efd_features(polys, crop.mpp, crop.mpp)
    keep = variant.keep
    pos = (variant.centroids_um[keep] - centre).astype(np.float32)
    target_pos = int(np.searchsorted(keep, crop.target))
    assert keep[target_pos] == crop.target
    order = None
    if not variant.resort:
        rank = np.full(len(crop.features), -1)
        rank[keep] = np.arange(len(keep))
        order = rank[base_order]
        order = order[order >= 0]
    return features[keep], pos, order, target_pos


# --- model ---


def legacy_knn_block_mask(
    neighbor_indices_list: list[torch.Tensor], block_size: int, total_seq_len: int
) -> BlockMask:
    """The k-NN block mask as the model was trained and its activations extracted with.

    `create_ragged_block_quantized_knn_mask` before 752565f2 ("fix: block mask"; here as
    at c6b9aff1, the commit of the activation extraction): every adjacent block pair is
    in the partial list, and pairs of pure blocks are in the full list as well, so
    flex_attention counts their keys twice (keys of a block that also holds padding or
    another sample count once). Model run c8f26853 (Oct 2026) predates the fix; with the
    current mask its logits on whole slides differ from the stored ones by ~0.13 on
    average, with this one by TF32 noise only.
    """
    device = neighbor_indices_list[0].device
    n_real = sum(neighbors.shape[0] for neighbors in neighbor_indices_list)
    k = neighbor_indices_list[0].shape[1]
    packed = pack_and_shift_knn_indices(neighbor_indices_list, total_seq_len)
    doc_ids = torch.cat(
        [
            torch.full((n.shape[0],), doc, dtype=torch.int32, device=device)
            for doc, n in enumerate(neighbor_indices_list)
        ]
        + [torch.full((total_seq_len - n_real,), -1, dtype=torch.int32, device=device)]
    )
    num_blocks = math.ceil(total_seq_len / block_size)

    q_block_ids = (
        (torch.arange(total_seq_len, device=device) // block_size)
        .unsqueeze(1)
        .expand(total_seq_len, k)
    )
    kv_block_ids = packed // block_size
    valid = packed >= 0
    adj = torch.zeros((num_blocks, num_blocks), dtype=torch.bool, device=device)
    adj[q_block_ids[valid], kv_block_ids[valid]] = True

    def compress(matrix: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        cols = torch.arange(num_blocks, dtype=torch.int32, device=device).expand(
            num_blocks, num_blocks
        )
        ordered, _ = torch.where(matrix, cols, num_blocks + 1).sort(dim=-1)
        indices = torch.where(
            ordered > num_blocks,
            torch.tensor(-1, dtype=torch.int32, device=device),
            ordered.to(torch.int32),
        )
        return matrix.sum(dim=-1, dtype=torch.int32), indices

    starts = torch.arange(num_blocks, device=device) * block_size
    ends = torch.clamp(starts + block_size - 1, max=total_seq_len - 1)
    pure = doc_ids[starts] == doc_ids[ends]
    kv_num_blocks, kv_indices = compress(adj)
    full_num_blocks, full_indices = compress(adj & pure[:, None] & pure[None, :])
    return BlockMask.from_kv_blocks(
        kv_num_blocks=kv_num_blocks.view(1, 1, num_blocks),
        kv_indices=kv_indices.view(1, 1, num_blocks, num_blocks),
        full_kv_num_blocks=full_num_blocks.view(1, 1, num_blocks),
        full_kv_indices=full_indices.view(1, 1, num_blocks, num_blocks),
        BLOCK_SIZE=(block_size, block_size),
        mask_mod=_MaskMod(doc_ids),
        seq_lengths=(total_seq_len, total_seq_len),
    )


class SlideNuclei(BaseCropDataset):
    """The crop datasets' nucleus loading and feature code, without a dataset behind it."""

    def __init__(self, efd_order: int) -> None:
        self.efd_order = efd_order
        self.patch_size = None
        self.embedding_mode = "efd"
        self.augmentations = None

    def __getitem__(self, idx: int) -> Sample:  # type: ignore[override]
        raise NotImplementedError


class FixedOrderCollator(GraphCollator):
    """`GraphCollator` for one sample whose order may be given (`order`) instead of sorted."""

    order: NDArray[np.int64] | None = None

    def sort_order(self, sample: Sample, global_offset: int) -> NDArray[np.int64]:
        if self.order is None:
            return super().sort_order(sample, global_offset)
        assert global_offset == 0 and len(self.order) == len(sample["pos"])
        return np.asarray(self.order)


def make_sample(features: NDArray, pos: NDArray) -> Sample:
    n = len(pos)
    return Sample(
        {
            "features": torch.from_numpy(np.ascontiguousarray(features)),
            "bboxes": None,
            "labels": {"nuclei": None, "graph": None},
            "pos": torch.from_numpy(np.ascontiguousarray(pos)),
            "sup_mask": torch.ones(n, dtype=torch.bool),
            "seq_len": torch.tensor(n, dtype=torch.int32),
            "metadata": None,
        }
    )


def collate(
    collator: FixedOrderCollator, features: NDArray, pos: NDArray, order: NDArray | None
) -> tuple[dict, NDArray[np.int64]]:
    """The model inputs of one run and the order its rows were sorted into."""
    sample = make_sample(features, pos)
    collator.order = order
    used = collator.sort_order(sample, 0)
    batch = collator([sample])
    collator.order = None
    return {k: v for k, v in batch.items() if k != "metadata"}, used


def load_model(config: DictConfig) -> tuple[torch.nn.Module, DictConfig]:
    """The frozen model and the `data` section of its training config."""
    with tempfile.TemporaryDirectory() as tmp:
        path = mlflow.artifacts.download_artifacts(config.model_config, dst_path=tmp)
        model_config = OmegaConf.load(path)
        path = mlflow.artifacts.download_artifacts(config.checkpoint, dst_path=tmp)
        state = torch.load(path, map_location="cpu", weights_only=False)["state_dict"]
    data = model_config.data
    merged = OmegaConf.merge(data, config.expected_data)
    assert merged == data, (
        f"data of {config.model_config} is not {config.expected_data}"
    )
    model = instantiate(model_config.model)
    model.load_state_dict(state)
    return model.eval().to(config.device), data


class Runner:
    """Runs crops through the frozen model and reads h, z and κ of the target."""

    def __init__(self, config: DictConfig) -> None:
        self.device, self.legacy_mask = config.device, config.legacy_mask
        self.model, data = load_model(config)
        self.sae = load_autoencoder(config.sae_model)[0].to(self.device)
        self.captured: torch.Tensor | None = None
        self.model.net.final_norm.register_forward_hook(self._hook)
        self.block_size, self.k, self.context = (
            data.block_size,
            data.k,
            data.context,
        )
        self.efd_order = data.dataset.efd_order

    def collator(self) -> FixedOrderCollator:
        return FixedOrderCollator(
            block_size=self.block_size,
            k=self.k,
            predict=True,
            context=self.context,
            build_block_mask=False,  # built on the GPU, as in prediction
        )

    def _hook(
        self, module: torch.nn.Module, inputs: tuple, output: torch.Tensor
    ) -> None:
        self.captured = output.detach()

    @torch.inference_mode()
    def __call__(self, inputs: dict, position: int) -> tuple[NDArray, float]:
        """κ (16,) and z of the row at `position` of the sorted sequence."""
        inputs = move_data_to_device(inputs, self.device)
        if self.legacy_mask:
            inputs["block_mask"] = legacy_knn_block_mask(
                inputs["all_knns"],
                inputs["block_size"],
                total_seq_len=len(inputs["global_neighbor_idx"]),
            )
        out = self.model(inputs)
        assert self.captured is not None
        h = self.captured[0, position].float()
        z = self.model.net.class_head(h).squeeze(-1)
        assert torch.allclose(z, out["nuclei"][position].squeeze(-1), atol=1e-4)
        kappa = self.sae.encode(h[None])[0]
        return kappa.cpu().numpy(), float(z)


# --- slides ---


def test_slides(path: str) -> pd.DataFrame:
    slides = pd.read_parquet(path)
    return slides[slides["split"] == "test"].sort_values("offset", ignore_index=True)


@dataclass
class SlideJob:
    slide: int  # position among the test slides
    rows: NDArray[np.int64]  # test-index rows of the slide's targets
    nucleus_ids: NDArray  # their nucleus ids (checked against the nuclei table)


def slide_crops(
    job: SlideJob, slide: pd.Series, extractor: SlideNuclei, settings: Perturbation
) -> Iterator[tuple[int, Crop, int]]:
    """(row, crop, number of nuclei within `radius_um`) of each target of the slide."""
    assert np.isclose(slide.mpp_x, slide.mpp_y)
    mpp = float(slide.mpp_x)
    nuclei = extractor.get_nuclei(
        slide.slide_nuclei_path, ["id", "centroid", "polygon"]
    )
    assert len(nuclei) == slide.n_nuclei
    centroids_um = extractor.get_centroids(nuclei, slide.mpp_x, slide.mpp_y)
    centroids_px = np.stack(nuclei["centroid"].tolist()).astype(np.float64)
    polygons = rearrange(np.array(nuclei["polygon"].tolist()), "n (v c) -> n v c", c=2)
    for row, nucleus_id in zip(job.rows.tolist(), job.nucleus_ids, strict=True):
        t = row - int(slide.offset)
        assert str(nuclei["id"].iloc[t]) == str(nucleus_id), "nucleus id mismatch"
        idx = crop_around(centroids_um, t, settings.crop_size)
        local_t = int(np.searchsorted(idx, t))
        polys = polygons[idx]
        crop = Crop(
            target=local_t,
            centroids_um=centroids_um[idx],
            centroids_px=centroids_px[idx],
            polygons_px=polys,
            features=extractor.get_efd_features(polys, slide.mpp_x, slide.mpp_y),
            mpp=mpp,
        )
        n_near = len(
            within_radius(
                crop.centroids_um.astype(np.float64), local_t, settings.radius_um
            )
        )
        yield row, crop, n_near


def prepared_runs(
    job: SlideJob,
    slide: pd.Series,
    variants: tuple[str, ...],
    collator: FixedOrderCollator,
    extractor: SlideNuclei,
    settings: Perturbation,
    seed: int,
) -> list[dict]:
    """All runs of a slide's targets, collated (CPU; a DataLoader worker calls it)."""
    runs = []
    for row, crop, n_near in slide_crops(job, slide, extractor, settings):
        rng = np.random.default_rng([seed, row])
        built = make_variants(crop, rng, settings)
        centre = crop.centroids_um.mean(0)
        base_pos = (crop.centroids_um - centre).astype(np.float32)
        base_order = collator.sort_order(make_sample(crop.features, base_pos), 0)
        own = crop.polygons_px[[crop.target]]
        ratio = {
            "none": float(moment_axis_ratio(own)[0]),
            "own_ellipse": float(
                moment_axis_ratio(built["own_ellipse"].polygons[crop.target][None])[0]
            ),
        }
        for name in variants:
            features, pos, order, target_pos = variant_inputs(
                crop, built[name], base_order, centre, extractor
            )
            inputs, used = collate(collator, features, pos, order)
            position = int(np.flatnonzero(used == target_pos)[0])
            runs.append(
                {
                    "row": row,
                    "slide": job.slide,
                    "variant": name,
                    "inputs": inputs,
                    "position": position,
                    "crop_n": len(pos),
                    "n_within_radius": n_near,
                    "n_changed": built[name].n_changed,
                    "target_axis_ratio": ratio.get(name, np.nan),
                }
            )
    return runs


class SlideRuns(torch.utils.data.Dataset):
    """The prepared runs of one slide per item (built in the DataLoader workers)."""

    def __init__(
        self,
        jobs: list[SlideJob],
        slides: pd.DataFrame,
        variants: tuple[str, ...],
        collator_args: dict,
        efd_order: int,
        settings: Perturbation,
        seed: int,
    ) -> None:
        self.jobs, self.slides, self.variants = jobs, slides, variants
        self.collator_args, self.efd_order = collator_args, efd_order
        self.settings, self.seed = settings, seed

    def __len__(self) -> int:
        return len(self.jobs)

    def __getitem__(self, i: int) -> list[dict]:
        torch.set_num_threads(1)
        job = self.jobs[i]
        collator = FixedOrderCollator(
            predict=True, build_block_mask=False, **self.collator_args
        )
        return prepared_runs(
            job,
            self.slides.iloc[job.slide],
            self.variants,
            collator,
            SlideNuclei(self.efd_order),
            self.settings,
            self.seed,
        )


def run_targets(
    rows: NDArray[np.int64],
    variants: tuple[str, ...],
    out_dir: Path,
    config: DictConfig,
) -> pd.DataFrame:
    """κ and z of every (row, variant); one parquet per slide in `out_dir` (resumable)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    slides = test_slides(config.slides)
    index = pd.read_parquet(Path(config.activations_dir) / "test" / "index.parquet")
    slide_of_row = np.searchsorted(slides["offset"].to_numpy(), rows, side="right") - 1
    jobs = []
    for s in np.unique(slide_of_row):
        if (out_dir / f"slide_{s:04d}.parquet").exists():
            continue
        r = np.sort(rows[slide_of_row == s])
        jobs.append(SlideJob(int(s), r, index["nucleus_id"].to_numpy()[r]))

    runner = Runner(config)
    args = {"block_size": runner.block_size, "k": runner.k, "context": runner.context}
    settings = Perturbation(**config.perturbation)
    dataset = SlideRuns(
        jobs, slides, variants, args, runner.efd_order, settings, config.seed
    )
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=None,
        shuffle=False,
        num_workers=config.num_workers,
        collate_fn=lambda x: x,
        prefetch_factor=2 if config.num_workers else None,
        persistent_workers=False,
    )
    for job, runs in tqdm(
        zip(jobs, loader, strict=True), total=len(jobs), desc="slides"
    ):
        records = []
        for run in runs:
            kappa, z = runner(run.pop("inputs"), run["position"])
            records.append(
                {**run, "z": z, **{f"k{j}": kappa[j] for j in range(NUM_CONCEPTS)}}
            )
        frame = pd.DataFrame(records)
        tmp = out_dir / f".slide_{job.slide:04d}.parquet"
        frame.to_parquet(tmp, index=False)
        tmp.rename(out_dir / f"slide_{job.slide:04d}.parquet")
    return pd.concat(
        [pd.read_parquet(p) for p in sorted(out_dir.glob("slide_*.parquet"))],
        ignore_index=True,
    )


# --- statistics ---


def slide_bootstrap(
    numer: NDArray,
    denom: NDArray,
    slides: NDArray,
    n_boot: int,
    rng: np.random.Generator,
) -> tuple[float, float, float]:
    """Σ numer / Σ denom and its 95 % percentile interval from resampling slides."""
    codes, inv = np.unique(slides, return_inverse=True)
    num = np.bincount(inv, weights=numer, minlength=len(codes))
    den = np.bincount(inv, weights=denom, minlength=len(codes))
    total = den.sum()
    estimate = num.sum() / total if total > 0 else np.nan
    if total == 0:
        return np.nan, np.nan, np.nan
    draws = rng.integers(0, len(codes), (n_boot, len(codes)))
    with np.errstate(invalid="ignore", divide="ignore"):
        boot = num[draws].sum(1) / den[draws].sum(1)
    boot[~np.isfinite(boot)] = np.nan  # resamples without any denominator
    lo, hi = np.nanpercentile(boot, [2.5, 97.5])
    return float(estimate), float(lo), float(hi)


def summarise(
    raw: pd.DataFrame, targets: pd.DataFrame, n_boot: int, seed: int
) -> pd.DataFrame:
    """One row per (concept, group, perturbation); see the module docstring."""
    rng = np.random.default_rng(seed)
    base = raw[raw["variant"] == "none"].set_index("row")
    rows = []
    for (letter, group), tg in targets.groupby(["concept", "group"], sort=False):
        j = int(tg["sae_index"].iloc[0])
        r = tg["row"].to_numpy()
        slides = tg["slide"].to_numpy()
        k0 = base.loc[r, f"k{j}"].to_numpy(np.float64)
        z0 = base.loc[r, "z"].to_numpy(np.float64)
        on0 = k0 > 0
        for variant in (*PERTURBATIONS, *RESORT):
            pert = raw[raw["variant"] == variant].set_index("row").loc[r]
            k1 = pert[f"k{j}"].to_numpy(np.float64)
            dk = k1 - k0
            dz = pert["z"].to_numpy(np.float64) - z0
            ones = np.ones(len(r))
            stat = {
                "d_kappa": slide_bootstrap(dk, ones, slides, n_boot, rng),
                "rel_change": slide_bootstrap(dk, k0, slides, n_boot, rng),
                "d_z": slide_bootstrap(dz, ones, slides, n_boot, rng),
                "off_share": slide_bootstrap(
                    (on0 & (k1 == 0)).astype(float),
                    on0.astype(float),
                    slides,
                    n_boot,
                    rng,
                ),
                "on_share": slide_bootstrap(
                    (~on0 & (k1 > 0)).astype(float),
                    (~on0).astype(float),
                    slides,
                    n_boot,
                    rng,
                ),
            }
            row = {
                "concept": letter,
                "sae_index": j,
                "group": group,
                "perturbation": variant,
                "n_targets": len(r),
                "n_slides": len(np.unique(slides)),
                "n_active_crop": int(on0.sum()),
                "kappa0_crop_mean": float(k0.mean()),
                "kappa_slide_mean": float(tg["kappa_slide"].mean()),
                "kappa1_mean": float(k1.mean()),
                "z0_mean": float(z0.mean()),
                "n_changed_mean": float(pert["n_changed"].mean()),
            }
            for name, (est, lo, hi) in stat.items():
                row |= {name: est, f"{name}_lo": lo, f"{name}_hi": hi}
            rows.append(row)
    return pd.DataFrame(rows)


def verdict(lo: float, hi: float, sign: int) -> str:
    """The verdict of a hypothesis from the interval (lo, hi) of its effect.

    `holds` if the interval lies on the predicted side of 0, `opposite` if on the other.
    """
    if sign * lo > 0 and sign * hi > 0:
        return "holds"
    if sign * lo < 0 and sign * hi < 0:
        return "opposite"
    return "not supported"


def judge(summary: pd.DataFrame, predicted: dict) -> pd.DataFrame:
    """Verdict of each hypothesis on the top targets and on the random active controls."""
    by = summary.set_index(["group", "concept", "perturbation"])
    rows = []
    for group in JUDGED_GROUPS:
        for (letter, pert), sign in predicted.items():
            s = by.loc[(group, letter, pert)]
            rows.append(
                {
                    "group": group,
                    "concept": letter,
                    "perturbation": pert,
                    "predicted": "rise" if sign > 0 else "drop",
                    **{
                        f"{name}{end}": s[f"{name}{end}"]
                        for name in ("d_kappa", "rel_change", "d_z")
                        for end in ("", "_lo", "_hi")
                    },
                    "off_share": s["off_share"],
                    "verdict": verdict(s["d_kappa_lo"], s["d_kappa_hi"], sign),
                }
            )
    return pd.DataFrame(rows)


def check_crops(
    raw: pd.DataFrame, codes: NDArray, logits: NDArray, concepts: dict[str, int]
) -> dict:
    """Unperturbed crop vs. whole slide: Pearson r of all 16 codes and of the logits."""
    base = raw[raw["variant"] == "none"]
    rows = base["row"].to_numpy()
    crop_k = base[[f"k{j}" for j in range(NUM_CONCEPTS)]].to_numpy(np.float64)
    slide_k = np.asarray(codes[rows], np.float64)
    crop_z, slide_z = (
        base["z"].to_numpy(np.float64),
        np.asarray(logits[rows], np.float64),
    )
    stable = list(concepts.values())
    active_agree = ((crop_k > 0) == (slide_k > 0))[:, stable].mean()
    return {
        "n_targets": len(rows),
        "pearson_kappa_all16": float(
            np.corrcoef(crop_k.ravel(), slide_k.ravel())[0, 1]
        ),
        "pearson_kappa_stable8": float(
            np.corrcoef(crop_k[:, stable].ravel(), slide_k[:, stable].ravel())[0, 1]
        ),
        "pearson_kappa_per_concept": {
            letter: float(np.corrcoef(crop_k[:, j], slide_k[:, j])[0, 1])
            for letter, j in concepts.items()
        },
        "mean_abs_diff_kappa": float(np.abs(crop_k - slide_k).mean()),
        "active_state_agreement_stable8": float(active_agree),
        "pearson_logit": float(np.corrcoef(crop_z, slide_z)[0, 1]),
        "mean_abs_diff_logit": float(np.abs(crop_z - slide_z).mean()),
        "max_abs_diff_logit": float(np.abs(crop_z - slide_z).max()),
    }


# --- report ---


def fmt(v: float, lo: float, hi: float, scale: float = 100.0, digits: int = 0) -> str:
    return (
        f"{v * scale:+.{digits}f} [{lo * scale:+.{digits}f}, {hi * scale:+.{digits}f}]"
    )


def tex_pct(value: float) -> str:
    """A signed whole percentage, with a math minus for LaTeX."""
    return f"{value * 100:+.0f}".replace("-", "$-$")


def latex_table(
    summary: pd.DataFrame, verdicts: pd.DataFrame, group: str, letters: list[str]
) -> str:
    """Relative change of κ_j of a target group (%), CI below; hypotheses marked.

    Hypothesis cells carry the predicted direction (arrow), bold when the hypothesis holds.
    """
    top = summary[summary["group"] == group].set_index(["concept", "perturbation"])
    judged = verdicts[verdicts["group"] == group]
    marks = {(r.concept, r.perturbation): r for r in judged.itertuples()}
    head = " & ".join(
        r"\makecell{" + SHORT[p].replace("\n", r" \\ ") + "}" for p in PERTURBATIONS
    )
    lines = [
        r"\begin{tabular}{l" + "r" * len(PERTURBATIONS) + "}",
        r"\toprule",
        r"Concept & " + head + r" \\",
        r"\midrule",
    ]
    for letter in letters:
        cells = []
        for p in PERTURBATIONS:
            s = top.loc[(letter, p)]
            est = tex_pct(s["rel_change"])
            ci = f"{tex_pct(s['rel_change_lo'])}, {tex_pct(s['rel_change_hi'])}"
            m = marks.get((letter, p))
            if m is not None:
                arrow = r"$\uparrow$" if m.predicted == "rise" else r"$\downarrow$"
                est = (r"\textbf{" + est + "}" if m.verdict == "holds" else est) + arrow
            cells.append(r"\makecell{" + est + r" \\ {\scriptsize [" + ci + "]}}")
        lines.append(letter + " & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    return "\n".join(lines)


# --- the intervention grid of the thesis (tab:res-interventions) ---

GRID = ("spread", "compress", "nbr_rotate", "own_ellipse", "own_circle")
GRID_GROUPS = ("top", "active")
GRID_LABELS = {
    "spread": "neighbors spread",
    "compress": "neighbors compressed",
    "nbr_rotate": "neighbors rotated",
    "own_ellipse": r"own contour $\to$ ellipse",
    "own_circle": r"own contour $\to$ circle",
}


def pct_text(value: float) -> str:
    """A relative change in % as the thesis prints it: signed, whole, one decimal below 1 %."""
    v = value * 100
    return f"{v:+.1f}" if abs(round(v)) < 1 else f"{v:+.0f}"


def intervention_grid(summary: pd.DataFrame, letters: list[str]) -> pd.DataFrame:
    """One row per (concept, intervention) of `GRID`: relative change of the top / active."""
    by = summary.set_index(["group", "concept", "perturbation"])
    rows = []
    for letter in letters:
        for p in GRID:
            row: dict = {
                "concept": letter,
                "intervention": p,
                "label": GRID_LABELS[p],
            }
            for group in GRID_GROUPS:
                s = by.loc[(group, letter, p)]
                row |= {
                    f"{group}_rel_change": s["rel_change"],
                    f"{group}_rel_change_lo": s["rel_change_lo"],
                    f"{group}_rel_change_hi": s["rel_change_hi"],
                    f"{group}_pct": pct_text(s["rel_change"]),
                    f"{group}_d_kappa": s["d_kappa"],
                    f"{group}_off_share": s["off_share"],
                    f"{group}_n_targets": int(s["n_targets"]),
                    f"{group}_n_active_crop": int(s["n_active_crop"]),
                }
            rows.append(row)
    return pd.DataFrame(rows)


def grid_latex(grid: pd.DataFrame, num_targets: int) -> str:
    """tab:res-interventions with every stable concept and intervention (thesis style)."""

    def cell(text: str) -> str:
        return "$" + text + r"\%$"

    lines = [
        r"\begin{tabular}{@{}llcc@{}}",
        r"\toprule",
        rf"Concept & Change of the input & Top {num_targets} & Random active \\",
    ]
    for letter, sub in grid.groupby("concept", sort=False):
        lines.append(r"\midrule")
        for r in sub.itertuples():
            lines.append(
                f"{letter} & {r.label} & {cell(r.top_pct)} & {cell(r.active_pct)} \\\\"
            )
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    return "\n".join(lines)


def grid_markdown(grid: pd.DataFrame, config: DictConfig) -> str:
    num = config.targets.num
    lines = [
        "# Interventions on the input: relative change Σ Δκ_j / Σ κ_j",
        "",
        (
            f"Targets per concept: top = its {num} most activated test nuclei (at most "
            f"{config.targets.max_per_slide} per slide); active = {num} random test nuclei "
            f"with κ_j > 0. Model run on the {config.perturbation.crop_size} nuclei nearest "
            f"to the target; 95 % percentile intervals from {config.n_boot} slide-bootstrap "
            "resamples."
        ),
        "",
        f"| Concept | Change of the input | Top {num} | Random active |",
        "|---|---|---|---|",
    ]
    for r in grid.itertuples():
        cells = [
            f"{getattr(r, g + '_pct')} % [{getattr(r, g + '_rel_change_lo') * 100:+.0f}, "
            f"{getattr(r, g + '_rel_change_hi') * 100:+.0f}]"
            for g in GRID_GROUPS
        ]
        label = r.label.replace(r"$\to$", "→")
        lines.append(f"| {r.concept} | {label} | {cells[0]} | {cells[1]} |")
    return "\n".join(lines) + "\n"


VERDICT_SYMBOL = {
    "holds": r"\checkmark",
    "opposite": r"\times",
    "not supported": r"\circ",
}


def figure(
    summary: pd.DataFrame,
    verdicts: pd.DataFrame,
    letters: list[str],
    predicted: dict,
    config: DictConfig,
    path: Path,
) -> None:
    """Relative change of κ_j (Σ Δκ_j / Σ κ_j, %) of the top targets and active controls.

    Hypothesis cells are shaded; above them the predicted direction and the verdicts on
    the top targets and on the active controls (✓ holds, × opposite, ∘ not supported).
    """
    num, cap = config.targets.num, config.targets.max_per_slide
    style = {  # identity: colour and marker shape
        "top": ("#2a78d6", "o", "full", rf"top {num} ($\leq${cap} per slide)"),
        "active": ("#eb6834", "^", "none", f"{num} random active"),
    }
    offsets = {"top": -0.14, "active": 0.14}
    held = {
        (r.group, r.concept, r.perturbation): r.verdict for r in verdicts.itertuples()
    }
    with plt.rc_context(THESIS_RC):
        fig, axes = plt.subplots(
            4,
            2,
            figsize=(FIG_W_CM / 2.54, 19 / 2.54),
            sharex=True,
            layout="constrained",
        )
        x = np.arange(len(PERTURBATIONS))
        for ax, letter in zip(axes.ravel(), letters, strict=True):
            sub = summary[(summary["concept"] == letter)].set_index(
                ["group", "perturbation"]
            )
            for k, p in enumerate(PERTURBATIONS):
                if (letter, p) in predicted:
                    ax.axvspan(k - 0.45, k + 0.45, color="#ececec", lw=0, zorder=0)
                    arrow = r"\uparrow" if predicted[(letter, p)] > 0 else r"\downarrow"
                    marks = "".join(
                        VERDICT_SYMBOL[held[(g, letter, p)]] for g in JUDGED_GROUPS
                    )
                    ax.text(
                        k,
                        1.0,
                        rf"${arrow}\,{marks}$",
                        transform=ax.get_xaxis_transform(),
                        ha="center",
                        va="bottom",
                        fontsize=7,
                        color="#000000",
                    )
            ax.axhline(0, color="#9a9a9a", lw=0.6, zorder=1)
            for group, (color, marker, fill, _) in style.items():
                rows = sub.loc[[(group, p) for p in PERTURBATIONS]]
                y = rows["rel_change"].to_numpy() * 100
                lo = rows["rel_change_lo"].to_numpy() * 100
                hi = rows["rel_change_hi"].to_numpy() * 100
                ax.errorbar(
                    x + offsets[group],
                    y,
                    yerr=[y - lo, hi - y],
                    fmt=marker,
                    color=color,
                    mfc=color if fill == "full" else "white",
                    ms=3.6,
                    mew=0.9,
                    elinewidth=0.9,
                    capsize=0,
                    zorder=3,
                )
            ax.set_title(f"Concept {letter}", loc="left", fontsize=8, pad=11)
            ax.set_xlim(-0.6, len(PERTURBATIONS) - 0.4)
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(length=2, labelsize=7)
            ax.grid(axis="y", color="#e6e6e6", lw=0.5, zorder=0)
            ax.set_axisbelow(True)
        for ax in axes[-1]:
            ax.set_xticks(x, [SHORT[p] for p in PERTURBATIONS], fontsize=6.5)
        for ax in axes[:, 0]:
            ax.set_ylabel(r"change of $\kappa_j$ (%)", fontsize=7)
        handles = [
            plt.Line2D(
                [],
                [],
                ls="",
                marker=m,
                color=c,
                mfc=c if f == "full" else "white",
                ms=4,
                mew=0.9,
                label=lab,
            )
            for c, m, f, lab in style.values()
        ]
        handles.append(
            plt.Rectangle(
                (0, 0),
                1,
                1,
                color="#ececec",
                label=(
                    r"hypothesis: $\uparrow\downarrow$ predicted; top, active: "
                    r"$\checkmark$ holds, $\times$ opposite, $\circ$ n.s."
                ),
            )
        )
        fig.legend(
            handles=handles,
            loc="outside upper center",
            ncol=3,
            frameon=False,
            fontsize=7,
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path)
        fig.savefig(path.with_suffix(".png"), dpi=200)
        plt.close(fig)


def hypotheses_markdown(verdicts: pd.DataFrame, check: dict) -> str:
    lines = [
        "# Input perturbations of the stable concepts: hypotheses",
        "",
        (
            f"Crop check ({check['n_targets']} random targets): Pearson r of the 16 "
            f"codes, crop vs. whole slide = {check['pearson_kappa_all16']:.3f} (logit "
            f"r = {check['pearson_logit']:.3f}, mean |Δz| = "
            f"{check['mean_abs_diff_logit']:.3f})."
        ),
        "",
        (
            "Relative change = Σ Δκ_j / Σ κ_j over the group's targets, 95 % "
            "slide-bootstrap CI; verdict from the CI of the mean Δκ_j. The top-target "
            "verdict was specified before the run; the active-control verdict was added "
            "after it, because the top targets sit at a ceiling (see note.md)."
        ),
        "",
        (
            "| Concept | Perturbation | Predicted | Group | Relative change | Δz | "
            "Switch-off | Verdict |"
        ),
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in verdicts.sort_values(["concept", "perturbation", "group"]).itertuples():
        lines.append(
            f"| {r.concept} | {LABELS[r.perturbation]} | {r.predicted} | {r.group} | "
            f"{fmt(r.rel_change, r.rel_change_lo, r.rel_change_hi)} % | "
            f"{fmt(r.d_z, r.d_z_lo, r.d_z_hi, scale=1.0, digits=2)} | "
            f"{r.off_share * 100:.0f} % | {r.verdict} |"
        )
    return "\n".join(lines) + "\n"


# --- stages ---


def load_targets(
    config: DictConfig, codes: NDArray, concepts: dict[str, int]
) -> pd.DataFrame:
    """The targets of `output_dir`, selected on the first call."""
    path = Path(config.output_dir) / "targets.parquet"
    if path.exists():
        return pd.read_parquet(path)
    slides = test_slides(config.slides)
    assert int(slides["n_nuclei"].sum()) == len(codes)
    slide_codes = np.repeat(np.arange(len(slides)), slides["n_nuclei"].to_numpy())
    targets = select_targets(
        np.asarray(codes),
        slide_codes,
        concepts,
        config.targets.num,
        config.targets.max_per_slide,
        config.seed,
    )
    targets.to_parquet(path, index=False)
    return targets


def check(
    config: DictConfig,
    rows: NDArray[np.int64],
    codes: NDArray,
    logits: NDArray,
    concepts: dict[str, int],
) -> None:
    out_dir = Path(config.output_dir)
    rng = np.random.default_rng(config.seed)
    rows = np.sort(rng.choice(rows, config.n_check, replace=False))
    start = time.time()
    raw = run_targets(rows, ("none",), out_dir / "check", config)
    result = check_crops(raw, codes, logits, concepts)
    result["seconds"] = time.time() - start
    (out_dir / "check.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


def report(
    config: DictConfig,
    targets: pd.DataFrame,
    codes: NDArray,
    logits: NDArray,
    concepts: dict[str, int],
) -> None:
    out_dir, figure_dir = Path(config.output_dir), Path(config.figure_dir)
    figure_dir.mkdir(parents=True, exist_ok=True)
    letters, predicted = list(concepts), predicted_signs(config.hypotheses)
    raw = pd.concat(
        [pd.read_parquet(p) for p in sorted((out_dir / "raw").glob("slide_*.parquet"))],
        ignore_index=True,
    )
    assert set(raw["row"]) == set(targets["row"]), "run incomplete"
    assert raw.groupby("row")["variant"].nunique().eq(len(VARIANTS)).all()
    raw.to_parquet(out_dir / "raw.parquet", index=False)

    summary = summarise(raw, targets, config.n_boot, config.seed)
    verdicts = judge(summary, predicted)
    crop_check = json.loads((out_dir / "check.json").read_text())
    summary.to_csv(out_dir / "perturbation_summary.csv", index=False)
    verdicts.to_csv(out_dir / "hypotheses.csv", index=False)
    (out_dir / "hypotheses.md").write_text(hypotheses_markdown(verdicts, crop_check))
    for group in JUDGED_GROUPS:
        (out_dir / f"tab_res_concept_perturbation_{group}.tex").write_text(
            latex_table(summary, verdicts, group, letters)
        )
    print(verdicts.to_string())

    grid = intervention_grid(summary, letters)
    grid.to_csv(out_dir / "interventions_grid.csv", index=False)
    (out_dir / "interventions_grid.md").write_text(grid_markdown(grid, config))
    (out_dir / "tab_res_interventions_full.tex").write_text(
        grid_latex(grid, config.targets.num)
    )
    print((out_dir / "interventions_grid.md").read_text())

    path = figure_dir / "res_concept_perturbation.pdf"
    figure(summary, verdicts, letters, predicted, config, path)
    unperturbed = raw[raw["variant"] == "none"]
    stats = {
        "model_run": config.parent_run_id,
        "sae_model": Path(config.sae_model).name,
        "checkpoint": config.checkpoint,
        "code_commit": code_commit()[0],
        "targets": OmegaConf.to_container(config.targets),
        "perturbation": OmegaConf.to_container(config.perturbation),
        "n_unique_targets": targets["row"].nunique(),
        "n_boot": config.n_boot,
        "seed": config.seed,
        "crop_check": crop_check,
        "crop_check_all_targets": check_crops(raw, codes, logits, concepts),
        "neighbours_within_radius": unperturbed["n_within_radius"].describe().to_dict(),
        "hypotheses": verdicts.to_dict(orient="records"),
    }
    (figure_dir / f"{path.stem}_stats.json").write_text(json.dumps(stats, indent=2))


def run_stages(config: DictConfig) -> None:
    out_dir = Path(config.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    codes = np.load(config.codes, mmap_mode="r")
    logits = np.load(
        Path(config.activations_dir) / "test" / "logits.npy", mmap_mode="r"
    )
    index_of = {letter: j for j, letter in concept_letters(config.deck_key)}
    concepts = {letter: index_of[letter] for letter in config.stable_concepts}
    targets = load_targets(config, codes, concepts)
    rows = np.unique(targets["row"].to_numpy())
    if "check" in config.stages:
        check(config, rows, codes, logits, concepts)
    if "run" in config.stages:
        run_targets(rows, VARIANTS, out_dir / "raw", config)
    if "report" in config.stages:
        report(config, targets, codes, logits, concepts)


@with_cli_args(["+xai=concept_perturbation"])
@hydra.main(config_path="../configs", config_name="xai", version_base=None)
@autolog
def main(config: DictConfig, logger: MLFlowLogger) -> None:
    tag_parent_run(logger.run_id, config.parent_run_id)
    for key, value in setup_precision(config.matmul_precision).items():
        logger.experiment.set_tag(logger.run_id, key, value)
    run_stages(config)
    if "report" in config.stages:
        for path in sorted(Path(config.output_dir).iterdir()):
            if path.is_file():
                logger.log_artifact(str(path), "concept_perturbation")
        logger.log_artifacts(config.figure_dir, "concept_perturbation/figures")


if __name__ == "__main__":
    main()
