"""Thesis figure: the main stable concepts on one region of a PANDA Radboud test slide.

One square region (`window_um`, 750 µm), shown as H&E (with the annotation outlines) and as one panel per
concept (`concepts`, thesis letters of the review deck) in which every nucleus polygon is
filled with one blue whose opacity follows the review's ramp: v = min(c_ij / s_j, 1),
alpha 0 for v ≤ `ramp_start`, rising linearly to `max_alpha` at v = 1, over the H&E
converted to grayscale and lightened. c_ij are the encoder codes of the analysed SAE
(k = 16, seed 1; `codes_test.npy`, as `xai.concept_masks`) and s_j the 0.99 quantile of
the positive c_j over all test nuclei (checked against `scales.json` of the review runs).

Stages (`stage`):

- `select`: windows of `window_um` with a `stride_um` stride on all test slides. A window
  is kept when it has at least `min_nuclei` nuclei (centroids); at least
  `min_tissue_fraction` of its area in the tissue mask with its holes filled (a cheap
  pre-filter); at most `max_qc_fraction` of its area in the union of the QC masks (blur,
  folding, residual artifacts); annotated carcinoma (Gleason 3-5) and benign epithelium
  covering at least `min_carcinoma_fraction` and `min_benign_fraction` of its annotated
  tissue; and at most `max_glass_fraction` of its H&E is glass (bright, unsaturated) in
  blobs of at least `glass_min_blob_um`² (the hole-filled tissue mask alone counts gaps
  between fragments as tissue). Every required concept needs at least `min_strong`
  strongly active nuclei (c > `strong` · s_j). Score: the minimum over
  the required concepts of the share of their strongly active nuclei inside their
  compartment (by the label mask at the nucleus centroid): carcinoma (≥ 3), epithelium
  (≥ 2) or stroma (< 2, tissue outside all gland annotations). The best `num_windows`
  windows (non-overlapping, at most `max_per_slide` per slide, `min_slides` slides if
  there are enough) go to a contact sheet. Everything is written to `work_dir` only (private: slide
  ids and coordinates); nothing is logged.
- `render`: the window ranked `choice` in the contact sheet, at native resolution
  (level 0, 0.486 µm/px). Panels (JPEG; H&E with and without the annotation outlines),
  the colour bar and a preview PDF (large H&E, concepts in a 2 x 2 grid) go to
  `figure_dir` with letters-only names, the public provenance (`provenance.json`, no
  identifiers) next to them and to MLflow; the private provenance (slide id, window
  coordinates, letter -> SAE index) to `work_dir` only.

The original specification (500 µm, no background, benign ≥ 10 %) admitted no window:
strongly active A nuclei never occur next to annotated benign epithelium; the defaults
are the relaxation the author accepted (750 µm, benign ≥ 5 %, glass ≤ 20 %).

Usage:
    python -m xai.concept_region_figure +experiment=xai/radboud stage=select [path_remap=...]
    python -m xai.concept_region_figure +experiment=xai/radboud stage=render choice=<k>
"""

import json
import os
from dataclasses import dataclass
from itertools import pairwise
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import cv2
import hydra
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pyvips
from matplotlib import font_manager
from matplotlib.patches import Rectangle
from omegaconf import DictConfig, OmegaConf
from PIL import Image, ImageDraw, ImageFont
from rationai.mlkit import with_cli_args
from ratiopath.openslide import OpenSlide
from scipy.ndimage import binary_fill_holes

from nuclei_graph.xai.tissue import TissueMask
from xai.concept_masks import code_commit


COMPARTMENTS = {
    "carcinoma": lambda label: label >= 3,
    "epithelium": lambda label: label >= 2,
    "stroma": lambda label: label < 2,
}


def remap(path: str, config: DictConfig) -> str:
    rule = config.path_remap
    if rule is not None and str(path).startswith(rule["from"]):
        return rule["to"] + str(path)[len(rule["from"]) :]
    return str(path)


# --------------------------------------------------------------------------- data


@dataclass
class Data:
    slides: pd.DataFrame  # test slides, offset order
    centroids: np.ndarray  # (n, 2) µm
    c: np.ndarray  # (n, concepts) in `letters` order
    letters: list[str]
    scales: np.ndarray  # s_j per letter
    key: dict[str, int]  # letter -> SAE index (private)
    review_scales: dict[str, float]


def load(config: DictConfig) -> Data:
    slides = pd.read_parquet(remap(config.slides, config))
    slides = slides[slides["split"] == "test"].sort_values("offset")
    index = pq.read_table(
        Path(remap(config.activations_dir, config)) / "test" / "index.parquet",
        columns=["centroid_x_um", "centroid_y_um"],
    )
    codes = np.load(remap(config.codes, config), mmap_mode="r")
    assert len(index) == len(codes) == slides["n_nuclei"].sum()

    deck = pd.read_csv(remap(config.deck_key, config)).set_index("letter")
    review = list(config.review_letters)
    assert (deck.loc[review, "section"] == "main").all()  # the stable concepts
    key = {letter: int(deck.loc[letter, "concept"]) for letter in review}

    # s_j for every review concept, checked against both review runs
    review_scales = {}
    for letter in review:
        cj = np.asarray(codes[:, key[letter]])
        review_scales[letter] = float(np.quantile(cj[cj > 0], config.scale_quantile))
    for name, path in config.reference_scales.items():
        ref = json.loads(Path(path).read_text())
        for letter in review:
            value = ref[f"concept_{letter}"]
            value = value["s"] if isinstance(value, dict) else value
            assert np.isclose(review_scales[letter], value, rtol=1e-6, atol=0), (
                f"s_j of {letter} differs from {name}"
            )

    letters = list(config.concepts)
    c = np.asarray(codes[:, [key[letter] for letter in letters]])
    centroids = np.stack(
        [
            index.column("centroid_x_um").to_numpy(),
            index.column("centroid_y_um").to_numpy(),
        ],
        axis=1,
    )
    return Data(
        slides=slides.reset_index(drop=True),
        centroids=centroids,
        c=c,
        letters=letters,
        scales=np.array([review_scales[letter] for letter in letters]),
        key={letter: key[letter] for letter in letters},
        review_scales=review_scales,
    )


# ---------------------------------------------------------------------- selection


def box_sum(cells: np.ndarray, k: int) -> np.ndarray:
    """Sums over k x k blocks of cells (axes 0, 1), for every block start."""
    integral = np.zeros((cells.shape[0] + 1, cells.shape[1] + 1, *cells.shape[2:]))
    integral[1:, 1:] = cells.cumsum(0).cumsum(1)
    return integral[k:, k:] - integral[:-k, k:] - integral[k:, :-k] + integral[:-k, :-k]


def window_counts(
    xy: np.ndarray, weights: np.ndarray, stride: float, k: int
) -> np.ndarray:
    """Per window (start cell (ix, iy)), the sums of `weights` (n x m) over its nuclei."""
    cell = np.floor(xy / stride).astype(np.int64)
    shape = (int(cell[:, 0].max()) + 1, int(cell[:, 1].max()) + 1)
    flat = np.ravel_multi_index((cell[:, 0], cell[:, 1]), shape)
    cells = np.stack(
        [
            np.bincount(flat, weights=weights[:, m], minlength=shape[0] * shape[1])
            for m in range(weights.shape[1])
        ],
        axis=-1,
    ).reshape(*shape, weights.shape[1])
    if shape[0] < k or shape[1] < k:
        return np.zeros((0, 0, weights.shape[1]))
    return box_sum(cells, k)


def read_page(path: str, page: int) -> np.ndarray:
    image = pyvips.Image.new_from_file(path, page=page)
    array = image.numpy()
    return array if array.ndim == 2 else array[..., 0]


def area_fraction(
    mask: np.ndarray, um_per_px: float, x0: np.ndarray, y0: np.ndarray, size: float
) -> np.ndarray:
    """Share of each window [x0, x0 + size) x [y0, y0 + size) covered by `mask` (outside = 0)."""
    integral = np.zeros((mask.shape[0] + 1, mask.shape[1] + 1))
    integral[1:, 1:] = mask.astype(np.float64).cumsum(0).cumsum(1)
    c0 = np.clip(np.rint(x0 / um_per_px).astype(int), 0, mask.shape[1])
    c1 = np.clip(np.rint((x0 + size) / um_per_px).astype(int), 0, mask.shape[1])
    r0 = np.clip(np.rint(y0 / um_per_px).astype(int), 0, mask.shape[0])
    r1 = np.clip(np.rint((y0 + size) / um_per_px).astype(int), 0, mask.shape[0])
    inside = integral[r1, c1] - integral[r0, c1] - integral[r1, c0] + integral[r0, c0]
    full = np.rint(size / um_per_px) ** 2
    return inside / full


def glass_mask(rgb: np.ndarray, sel: DictConfig, um_per_px: float) -> np.ndarray:
    """Glass in blobs of at least `glass_min_blob_um`² (bright and unsaturated pixels)."""
    rgb = rgb.astype(np.float64)
    glass = (rgb.mean(-1) > sel.glass_min_brightness) & (
        rgb.max(-1) - rgb.min(-1) < sel.glass_max_saturation
    )
    _, labels, stats, _ = cv2.connectedComponentsWithStats(
        glass.astype(np.uint8), connectivity=8
    )
    big = 1 + np.flatnonzero(
        stats[1:, cv2.CC_STAT_AREA] >= (sel.glass_min_blob_um / um_per_px) ** 2
    )
    return np.isin(labels, big)


def background_fraction(
    slide: Any, x0_um: float, y0_um: float, sel: DictConfig
) -> float:
    with OpenSlide(slide.slide_path) as wsi:
        downsample = wsi.level_downsamples[sel.glass_level]
        um_per_px = slide.mpp_x * downsample
        size = round(float(sel.window_um / um_per_px))
        location = (
            round(float(x0_um / slide.mpp_x)),
            round(float(y0_um / slide.mpp_x)),
        )
        rgb = np.asarray(
            wsi.read_region(location, sel.glass_level, (size, size)).convert("RGB")
        )
    return float(glass_mask(rgb, sel, um_per_px).mean())


# worker globals (fork)
_G: dict[str, Any] = {}


def slide_windows(i: int) -> pd.DataFrame:
    config, data, required = _G["config"], _G["data"], _G["required"]
    sel = config.selection
    slide = data.slides.iloc[i]
    rows = slice(slide.offset, slide.offset + slide.n_nuclei)
    xy, c = data.centroids[rows], data.c[rows]
    strong = c > sel.strong * data.scales
    k = round(float(sel.window_um / sel.stride_um))

    # 1) counts only (cheap)
    weights = np.column_stack([np.ones(len(xy)), strong]).astype(np.float64)
    counts = window_counts(xy, weights, sel.stride_um, k)
    if counts.size == 0:
        return pd.DataFrame()
    ok = counts[..., 0] >= sel.min_nuclei
    for j in required:
        ok &= counts[..., 1 + j] >= sel.min_strong
    ix, iy = np.nonzero(ok)
    if len(ix) == 0:
        return pd.DataFrame()
    x0, y0 = ix * sel.stride_um, iy * sel.stride_um

    # 2) tissue mask with its holes filled (outside the image = non-tissue): a cheap
    # pre-filter; gaps between fragments are measured on the H&E in step 5
    tissue = TissueMask.read(
        remap(str(Path(config.tissue_masks_dir) / f"{slide.slide_id}.tiff"), config),
        slide.mpp_x,
        sel.tissue_um_per_px,
    )
    filled = binary_fill_holes(tissue.mask)
    tissue_fraction = area_fraction(filled, tissue.um_per_px, x0, y0, sel.window_um)
    keep = tissue_fraction >= sel.min_tissue_fraction - 1e-9

    # 3) QC: union of the masks (page 0, same extent as level 0)
    qc = None
    for name in config.qc_masks:
        path = remap(
            str(Path(config.qc_masks_dir) / name / f"{slide.slide_id}.tiff"), config
        )
        page = read_page(path, 0) >= config.qc_threshold
        qc = page if qc is None else qc | page
    qc_um = (
        slide.mpp_x * pyvips.Image.new_from_file(slide.slide_path).width / qc.shape[1]
    )
    qc_fraction = area_fraction(qc, qc_um, x0, y0, sel.window_um)
    keep &= qc_fraction <= sel.max_qc_fraction

    # 4) annotation: carcinoma and benign epithelium, each ≥ min fraction of annotated tissue
    label_path = Path(config.label_masks_dir) / f"{slide.slide_id}_mask.tiff"
    label = read_page(str(label_path), sel.label_level)
    label_um = slide.mpp_x * 4**sel.label_level
    annotated = area_fraction(label > 0, label_um, x0, y0, sel.window_um)
    carcinoma = area_fraction(label >= 3, label_um, x0, y0, sel.window_um)
    benign = area_fraction(label == 2, label_um, x0, y0, sel.window_um)
    with np.errstate(invalid="ignore", divide="ignore"):
        carcinoma_share = carcinoma / annotated
        benign_share = benign / annotated
    keep &= (annotated > 0) & (carcinoma_share >= sel.min_carcinoma_fraction)
    keep &= benign_share >= sel.min_benign_fraction
    if not keep.any():
        return pd.DataFrame()

    # 5) background in the H&E itself: glass (bright, unsaturated) in connected blobs of at
    # least `glass_min_blob_um`² (gaps between fragments, the core's edge; small lumens are
    # not counted), read at `glass_level` for the windows left
    glass_fraction = np.full(len(x0), np.nan)
    for w in np.flatnonzero(keep):
        glass_fraction[w] = background_fraction(slide, x0[w], y0[w], sel)
    keep &= glass_fraction <= sel.max_glass_fraction
    if not keep.any():
        return pd.DataFrame()

    # 6) compartment shares of the strongly active nuclei (label at the centroid)
    px = np.clip(
        (xy / label_um).astype(np.int64), 0, [label.shape[1] - 1, label.shape[0] - 1]
    )
    nucleus_label = label[px[:, 1], px[:, 0]]
    compartment = np.column_stack(
        [
            COMPARTMENTS[config.concepts[letter].compartment](nucleus_label)
            for letter in data.letters
        ]
    )
    inside = window_counts(
        xy, (strong & compartment).astype(np.float64), sel.stride_um, k
    )
    active = window_counts(xy, (c > 0).astype(np.float64), sel.stride_um, k)

    ix, iy = ix[keep], iy[keep]
    out = {
        "slide_index": i,
        "x0_um": ix * sel.stride_um,
        "y0_um": iy * sel.stride_um,
        "n_nuclei": counts[ix, iy, 0].astype(int),
        "carcinoma_fraction": carcinoma_share[keep],
        "benign_fraction": benign_share[keep],
        "qc_fraction": qc_fraction[keep],
        "tissue_fraction": tissue_fraction[keep],
        "glass_fraction": glass_fraction[keep],
    }
    shares = []
    for j, letter in enumerate(data.letters):
        n_strong = counts[ix, iy, 1 + j]
        share = inside[ix, iy, j] / np.maximum(n_strong, 1)
        out[f"{letter}_active"] = active[ix, iy, j].astype(int)
        out[f"{letter}_strong"] = n_strong.astype(int)
        out[f"{letter}_share"] = share
        if j in required:
            shares.append(share)
    out["score"] = np.min(shares, axis=0)
    out["strong_required"] = np.sum(
        [out[f"{data.letters[j]}_strong"] for j in required], axis=0
    )
    return pd.DataFrame(out)


def pick(windows: pd.DataFrame, sel: DictConfig) -> pd.DataFrame:
    ranked = windows.sort_values(["score", "strong_required"], ascending=False)
    chosen: list[pd.Series] = []
    for _, w in ranked.iterrows():
        same = [p for p in chosen if p.slide_index == w.slide_index]
        if len(same) >= sel.max_per_slide:
            continue
        if any(
            abs(p.x0_um - w.x0_um) < sel.window_um
            and abs(p.y0_um - w.y0_um) < sel.window_um
            for p in same
        ):
            continue
        # keep room for the slide minimum
        n_slides = len({p.slide_index for p in chosen} | {w.slide_index})
        if n_slides + (sel.num_windows - len(chosen) - 1) < sel.min_slides:
            continue
        chosen.append(w)
        if len(chosen) == sel.num_windows:
            break
    out = pd.DataFrame(chosen).reset_index(drop=True)
    out.insert(0, "rank", np.arange(1, len(out) + 1))
    if out["slide_index"].nunique() < sel.min_slides:
        print(f"only {out['slide_index'].nunique()} slides have qualifying windows")
    return out


# ---------------------------------------------------------------------- rendering


def hex_rgb(color: str) -> np.ndarray:
    color = color.lstrip("#")
    return np.array([int(color[i : i + 2], 16) for i in (0, 2, 4)], dtype=np.float64)


@dataclass
class Region:
    rgb: np.ndarray  # (size, size, 3) uint8, level 0
    label: np.ndarray  # (size, size) uint8 label mask, level 0
    polygons: list[np.ndarray]  # level-0 px, relative to the crop
    c: np.ndarray  # (nuclei, concepts)
    size: int


def read_region(
    data: Data, config: DictConfig, slide_index: int, x0_um: float, y0_um: float
) -> Region:
    slide = data.slides.iloc[slide_index]
    mpp = float(slide.mpp_x)
    size = round(float(config.selection.window_um / mpp))
    x0, y0 = round(float(x0_um / mpp)), round(float(y0_um / mpp))
    with OpenSlide(slide.slide_path) as wsi:
        rgb = np.asarray(wsi.read_region((x0, y0), 0, (size, size)).convert("RGB"))
    label_path = str(Path(config.label_masks_dir) / f"{slide.slide_id}_mask.tiff")
    label = (
        pyvips.Image.new_from_file(label_path, page=0).crop(x0, y0, size, size).numpy()
    )
    label = label if label.ndim == 2 else label[..., 0]

    rows = slice(slide.offset, slide.offset + slide.n_nuclei)
    xy = data.centroids[rows]
    margin = 20.0  # µm: nuclei cut by the window border are drawn (clipped)
    near = np.flatnonzero(
        (xy[:, 0] >= x0_um - margin)
        & (xy[:, 0] < x0_um + config.selection.window_um + margin)
        & (xy[:, 1] >= y0_um - margin)
        & (xy[:, 1] < y0_um + config.selection.window_um + margin)
    )
    nuclei = pd.read_parquet(
        Path(remap(slide.slide_nuclei_path, config)) / "nuclei.parquet",
        columns=["id", "polygon", "centroid"],
    )
    nuclei = nuclei.sort_values("id").reset_index(
        drop=True
    )  # index order (xai.concept_masks)
    assert len(nuclei) == slide.n_nuclei
    centroid_px = np.stack(nuclei["centroid"].to_numpy())
    assert np.allclose(centroid_px * mpp, xy, atol=0.05), (
        "centroids do not match the index"
    )
    polygons = [
        np.asarray(nuclei["polygon"].iloc[i], dtype=np.float64).reshape(-1, 2)
        - [x0, y0]
        for i in near
    ]
    return Region(
        rgb=rgb, label=label, polygons=polygons, c=data.c[rows][near], size=size
    )


def lightened_gray(rgb: np.ndarray, weight: float) -> np.ndarray:
    gray = rgb.astype(np.float64) @ np.array([0.299, 0.587, 0.114])
    return weight * gray + (1 - weight) * 255.0


def to_panel(image: np.ndarray, px: int) -> np.ndarray:
    """Area-downsample a native (level-0) panel to `px` x `px`."""
    return cv2.resize(image, (px, px), interpolation=cv2.INTER_AREA)


def concept_panel(
    region: Region, j: int, scale: float, render: DictConfig, color: str
) -> np.ndarray:
    """Lightened gray H&E with the nuclei filled by the ramp of c_j / s_j (panel_px)."""
    base = lightened_gray(region.rgb, render.gray_weight)
    v = np.minimum(region.c[:, j] / scale, 1.0)
    alpha = (
        np.clip((v - render.ramp_start) / (1 - render.ramp_start), 0, 1)
        * render.max_alpha
    )
    ss = render.supersample
    canvas = Image.new("L", (region.size * ss, region.size * ss), 0)
    draw = ImageDraw.Draw(canvas)
    for polygon, a in zip(region.polygons, alpha, strict=True):
        if a <= 0:
            continue  # no outlines on inactive nuclei
        draw.polygon((polygon * ss).ravel().tolist(), fill=round(float(255 * a)))
    a = (
        np.asarray(canvas.resize((region.size, region.size), Image.BOX), np.float64)
        / 255
    )
    out = base[..., None] * (1 - a[..., None]) + hex_rgb(color) * a[..., None]
    return to_panel(np.clip(np.rint(out), 0, 255).astype(np.uint8), render.panel_px)


def background_gray(region: Region, config: DictConfig, mpp: float) -> float:
    """Median of the lightened tissue (non-glass) pixels: the colour bar's low end."""
    base = lightened_gray(region.rgb, config.render.gray_weight)
    glass = glass_mask(region.rgb, config.selection, mpp)
    return float(np.median(base[~glass]))


def dashes(pts: np.ndarray, dash: float, gap: float) -> list[np.ndarray]:
    """Split a closed polyline into dashes of `dash` separated by `gap` (arc length)."""
    pts = np.vstack([pts, pts[:1]])
    arc = np.concatenate(
        [[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    )
    on = (arc % (dash + gap)) < dash
    out, start = [], None
    for k in range(len(pts)):
        if on[k] and start is None:
            start = k
        if start is not None and (not on[k] or k == len(pts) - 1):
            if k > start:
                out.append(pts[start : k + 1])
            start = None
    return out


def he_panel(
    region: Region, render: DictConfig, mpp: float, outlines: bool, halo: bool
) -> np.ndarray:
    """H&E at panel_px; with `outlines`: carcinoma (>= 3) and benign epithelium (2) outlined.

    The benign line is dashed when `benign.dashed`; with `benign.closing_um` > 0 its mask is
    closed with a disk first (joins gland fragments; 20 µm bridges stroma).

    Contours (islands and holes) enclosing less than `outline.min_area_um2` are dropped. Lines
    are drawn on a supersampled canvas and area-downsampled (antialiasing); with `halo`, a
    dark stroke `halo.extra_px` wider goes under every line.
    """
    px, o = render.panel_px, render.outline
    out = to_panel(region.rgb, px).astype(np.float64)
    if not outlines:
        return out.astype(np.uint8)
    ss = o.supersample
    k = px * ss / region.size  # native px -> supersampled panel px
    min_px = o.min_area_um2 / mpp**2
    halo_mask = np.zeros((px * ss, px * ss), np.uint8)
    lines = []
    # benign epithelium: a closing joins the fragments of a gland (carcinoma pixels stay out)
    benign = (region.label == 2).astype(np.uint8)
    r = round(render.benign.closing_um / mpp)
    if r > 0:
        disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        benign = cv2.morphologyEx(benign, cv2.MORPH_CLOSE, disk) & (region.label < 3)
    for mask, color, dashed in (
        (benign > 0, render.benign.color, bool(render.benign.dashed)),
        (region.label >= 3, render.carcinoma_color, False),
    ):
        contours, _ = cv2.findContours(
            mask.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE
        )
        polylines = []
        for c in contours:
            if cv2.contourArea(c) < min_px:
                continue
            pts = c.reshape(-1, 2).astype(np.float64) * k
            if dashed:
                polylines += [
                    (d, False)
                    for d in dashes(
                        pts, render.benign.dash_px * ss, render.benign.gap_px * ss
                    )
                ]
            else:
                polylines.append((pts, True))
        line_mask = np.zeros_like(halo_mask)
        for pts, closed in polylines:
            p = [pts.round().astype(np.int32)]
            cv2.polylines(line_mask, p, closed, 255, round(o.px * ss), cv2.LINE_8)
            if halo:
                width = round((o.px + o.halo.extra_px) * ss)
                cv2.polylines(halo_mask, p, closed, 255, width, cv2.LINE_8)
        lines.append((line_mask, color))

    def alpha(m: np.ndarray) -> np.ndarray:
        a = cv2.resize(
            m.astype(np.float32) / 255, (px, px), interpolation=cv2.INTER_AREA
        )
        return a[..., None].astype(np.float64)

    if halo:
        a = alpha(halo_mask) * o.halo.alpha
        out = out * (1 - a) + hex_rgb(o.halo.color) * a
    for line_mask, color in lines:
        a = alpha(line_mask)
        out = out * (1 - a) + hex_rgb(color) * a
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def font(render: DictConfig, bold: bool, px: int) -> ImageFont.FreeTypeFont:
    directory = Path(render.font_dir)
    path = directory / ("lmroman10-bold.otf" if bold else "lmroman10-regular.otf")
    assert path.exists(), f"missing font {path}"
    return ImageFont.truetype(str(path), px)


def add_label(image: np.ndarray, text: str, render: DictConfig) -> np.ndarray:
    """`text` flush in the top-left corner on a white box (label_pad_px padding)."""
    pil = Image.fromarray(image)
    draw = ImageDraw.Draw(pil)
    f = font(render, bold=True, px=render.label_px)
    left, top, right, bottom = draw.textbbox((0, 0), text, font=f)
    pad = render.label_pad_px
    draw.rectangle((0, 0, right - left + 2 * pad, bottom - top + 2 * pad), fill="white")
    draw.text((pad - left, pad - top), text, font=f, fill="black")
    return np.asarray(pil)


def add_scale_bar(
    image: np.ndarray, um_per_px: float, render: DictConfig
) -> np.ndarray:
    pil = Image.fromarray(image)
    draw = ImageDraw.Draw(pil)
    length = render.scale_bar_um / um_per_px
    margin = round(float(render.margin_fraction * image.shape[1]))
    f = font(render, bold=False, px=render.scale_label_px)
    text = f"{render.scale_bar_um:g} \u00b5m"  # upright micro sign (regular font)
    left, top, right, bottom = draw.textbbox((0, 0), text, font=f)
    x0 = margin
    y1 = image.shape[0] - margin
    y0 = y1 - render.scale_bar_px_height
    draw.rectangle((x0, y0, x0 + length - 1, y1 - 1), fill="black")
    tx = x0 + length / 2 - (right - left) / 2 - left
    ty = y0 - 10 - (bottom - top) - top
    draw.text((tx, ty), text, font=f, fill="black")
    return np.asarray(pil)


def save_jpeg(image: np.ndarray, path: Path, quality: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image).save(path, quality=quality, subsampling=0, dpi=(300, 300))


def draw_colorbar(
    fig: plt.Figure, x_mm: float, y_mm: float, render: DictConfig, low_gray: float
) -> None:
    """Colour bar block (colorbar.width_mm x height_mm, lower-left at x_mm, y_mm) in vector.

    The bar runs from ramp_start to 1 of s_j: the panels' ramp over the lightened background
    gray `low_gray`, drawn as abutting rectangles (no raster image in the PDF).
    """
    cb = render.colorbar
    fw, fh = fig.get_size_inches() * 25.4
    side = cb.side_mm  # room for the half-width of the end tick labels
    ax = fig.add_axes(
        (
            (x_mm + side) / fw,
            (y_mm + cb.height_mm - cb.top_mm - cb.bar_mm) / fh,
            (cb.width_mm - 2 * side) / fw,
            cb.bar_mm / fh,
        )
    )
    v = np.linspace(render.ramp_start, 1.0, cb.steps + 1)
    color = hex_rgb(render.color)
    for a0, a1 in pairwise(v):
        mid = (a0 + a1) / 2
        alpha = (mid - render.ramp_start) / (1 - render.ramp_start) * render.max_alpha
        rgb = (low_gray * (1 - alpha) + color * alpha) / 255
        overlap = (a1 - a0) * 0.6  # abutting fills without hairline seams
        ax.add_patch(
            Rectangle(
                (a0, 0), a1 - a0 + overlap, 1, facecolor=rgb, edgecolor="none", lw=0
            )
        )
    ax.set_xlim(render.ramp_start, 1)
    ax.set_ylim(0, 1)
    ax.set_yticks([])
    ticks = list(cb.ticks)
    ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
    ax.tick_params(axis="x", length=2, width=0.5, pad=1.5, labelsize=cb.font_pt)
    ax.set_xlabel(r"activation / $s_j$", fontsize=cb.font_pt, labelpad=2)
    for side_name in ("top", "right", "left"):
        ax.spines[side_name].set_visible(False)
    ax.spines["bottom"].set_linewidth(0.5)


def save_colorbar(render: DictConfig, path: Path, low_gray: float) -> None:
    style(render)
    cb = render.colorbar
    fig = plt.figure(figsize=(cb.width_mm / 25.4, cb.height_mm / 25.4))
    draw_colorbar(fig, 0, 0, render, low_gray)
    fig.savefig(path)
    plt.close(fig)


def style(render: DictConfig) -> None:
    fonts = sorted(Path(render.font_dir).glob("*.otf"))
    for f in fonts:
        font_manager.fontManager.addfont(str(f))
    mpl.rcParams.update(
        {
            "font.family": "Latin Modern Roman" if fonts else "serif",
            "font.size": render.colorbar.font_pt,
            "mathtext.fontset": "cm",
            "axes.linewidth": 0.5,
            "pdf.fonttype": 42,
        }
    )


def thumbnail(image: np.ndarray, px: int) -> np.ndarray:
    return np.asarray(Image.fromarray(image).resize((px, px), Image.LANCZOS))


# ------------------------------------------------------------------------- stages


def run_select(config: DictConfig, data: Data) -> None:
    sel = config.selection
    work = Path(config.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    required = [
        j for j, letter in enumerate(data.letters) if config.concepts[letter].required
    ]
    _G.update(config=config, data=data, required=required)
    with get_context("fork").Pool(sel.workers) as pool:
        parts = pool.map(slide_windows, range(len(data.slides)), chunksize=4)
    windows = pd.concat([p for p in parts if len(p)], ignore_index=True)
    windows.insert(
        1, "slide_id", data.slides["slide_id"].to_numpy()[windows["slide_index"]]
    )
    windows.to_parquet(work / "candidates.parquet")  # private
    chosen = pick(windows, sel)
    chosen.to_csv(work / "contact_sheet_windows.csv", index=False)  # private (ids)

    # public summary: ordinal slide numbers instead of ids
    ordinal = {s: k + 1 for k, s in enumerate(dict.fromkeys(chosen["slide_index"]))}
    table = chosen.drop(columns=["slide_id", "slide_index", "x0_um", "y0_um"])
    table.insert(1, "slide", chosen["slide_index"].map(ordinal))
    table.to_csv(work / "contact_sheet_scores.csv", index=False)
    funnel = {
        "test_slides": len(data.slides),
        "slides_with_windows": int(windows["slide_index"].nunique()),
        "windows_passing": len(windows),
    }
    (work / "selection_summary.json").write_text(json.dumps(funnel, indent=2))

    # contact sheet: H&E (outlines) + required concepts + optional ones
    render = config.render
    px = render.contact_panel_px
    rows = []
    for w in chosen.itertuples(index=False):
        region = read_region(data, config, w.slide_index, w.x0_um, w.y0_um)
        mpp = float(data.slides.iloc[w.slide_index].mpp_x)
        um_per_px = config.selection.window_um / render.panel_px
        he = he_panel(region, render, mpp, outlines=True, halo=True)
        panels = [
            thumbnail(
                add_scale_bar(add_label(he, "H&E", render), um_per_px, render), px
            )
        ]
        for j, letter in enumerate(data.letters):
            panel = concept_panel(region, j, data.scales[j], render, render.color)
            panels.append(thumbnail(add_label(panel, letter, render), px))
        rows.append((w, np.concatenate(panels, axis=1)))
    style(render)
    fig, axes = plt.subplots(
        len(rows), 1, figsize=(len(data.letters) + 1, 1.35 * len(rows)), dpi=200
    )
    for ax, (w, strip) in zip(np.atleast_1d(axes), rows, strict=True):
        ax.imshow(strip)
        ax.set_axis_off()
        parts = ", ".join(
            f"{letter} {getattr(w, f'{letter}_strong')}/{getattr(w, f'{letter}_share'):.2f}"
            for letter in data.letters
        )
        ax.set_title(
            f"#{w.rank}  slide {ordinal[w.slide_index]}  score {w.score:.3f}  n = {w.n_nuclei}  "
            f"carcinoma {w.carcinoma_fraction:.0%}  benign {w.benign_fraction:.0%}  glass {w.glass_fraction:.0%}  QC {w.qc_fraction:.1%}\n"
            f"strong / share in compartment: {parts}",
            fontsize=5,
            loc="left",
        )
    fig.tight_layout(pad=0.3)
    fig.savefig(work / "contact_sheet.pdf")
    fig.savefig(work / "contact_sheet.jpg", dpi=200)
    plt.close(fig)
    print(json.dumps(funnel))
    print(table.to_string(index=False, float_format=lambda x: f"{x:.3f}"))


def run_render(config: DictConfig, data: Data) -> None:
    assert config.choice is not None, "render needs choice=<rank>"
    work = Path(config.work_dir)
    chosen = pd.read_csv(work / "contact_sheet_windows.csv")
    w = chosen[chosen["rank"] == int(config.choice)].iloc[0]
    slide_index = int(w.slide_index)
    assert data.slides.iloc[slide_index].slide_id == w.slide_id
    render = config.render
    out = Path(config.figure_dir)
    out.mkdir(parents=True, exist_ok=True)
    region = read_region(data, config, slide_index, float(w.x0_um), float(w.y0_um))
    mpp = float(data.slides.iloc[slide_index].mpp_x)

    um_per_px = config.selection.window_um / render.panel_px
    files = []
    for halo, name in (
        (True, "concept_region_he.jpg"),
        (False, "concept_region_he_nohalo.jpg"),
    ):
        image = he_panel(region, render, mpp, outlines=True, halo=halo)
        image = add_scale_bar(add_label(image, "H&E", render), um_per_px, render)
        save_jpeg(image, out / name, render.jpeg_quality)
        files.append(name)
    for j, letter in enumerate(data.letters):
        image = add_label(
            concept_panel(region, j, data.scales[j], render, render.color),
            letter,
            render,
        )
        name = f"concept_region_{letter}.jpg"
        save_jpeg(image, out / name, render.jpeg_quality)
        files.append(name)
    sizes = {Image.open(out / f).size for f in files}
    assert sizes == {(render.panel_px, render.panel_px)}, f"panel sizes: {sizes}"
    low_gray = background_gray(region, config, mpp)
    save_colorbar(render, out / "concept_colorbar.pdf", low_gray)
    files.append("concept_colorbar.pdf")

    # preview at print size: 3 x 2 grid (H&E, G, B / H, A, colour bar)
    pv = render.preview
    style(render)
    fig = plt.figure(figsize=(pv.width_mm / 25.4, pv.height_mm / 25.4))
    names = ["he", *data.letters, None]
    assert len(names) == 6, (
        "the preview grid holds H&E, four concepts and the colour bar"
    )
    top = (pv.height_mm - 2 * pv.panel_mm - pv.gap_mm) / 2  # vertical margin
    for k, name in enumerate(names):
        row, col = divmod(k, 3)
        x = col * (pv.panel_mm + pv.gap_mm)
        y = pv.height_mm - top - (row + 1) * pv.panel_mm - row * pv.gap_mm
        if name is None:  # colour bar, centred in its slot
            cb = render.colorbar
            draw_colorbar(
                fig,
                x + (pv.panel_mm - cb.width_mm) / 2,
                y + (pv.panel_mm - cb.height_mm) / 2,
                render,
                low_gray,
            )
            continue
        ax = fig.add_axes(
            (
                x / pv.width_mm,
                y / pv.height_mm,
                pv.panel_mm / pv.width_mm,
                pv.panel_mm / pv.height_mm,
            )
        )
        ax.imshow(Image.open(out / f"concept_region_{name}.jpg"), interpolation="none")
        ax.set_axis_off()
    fig.savefig(out / "concept_region_preview.pdf", dpi=600)
    plt.close(fig)
    files.append("concept_region_preview.pdf")

    # numbers of the region (nuclei with the centroid in the window)
    numbers = {}
    for j, letter in enumerate(data.letters):
        numbers[letter] = {
            "s_j": float(data.scales[j]),
            "active": int(w[f"{letter}_active"]),
            "strong": int(w[f"{letter}_strong"]),
            "share_in_compartment": float(w[f"{letter}_share"]),
            "compartment": config.concepts[letter].compartment,
            "required": bool(config.concepts[letter].required),
        }
    numbers.update(
        compartment_shares(data, config, slide_index, float(w.x0_um), float(w.y0_um))
    )
    commit, dirty = code_commit(
        "xai/concept_region_figure.py", "configs/xai/concept_region_figure.yaml"
    )
    public = {
        "runs": dict(config.mlflow.links),
        "codes": "encoder codes c (codes_test.npy, as xai.concept_masks), not the NNLS refit",
        "code_commit": commit,
        "code_dirty": dirty,
        "window_um": config.selection.window_um,
        "panel_px": int(render.panel_px),
        "native_px": int(region.size),
        "mpp": mpp,
        "um_per_panel_px": um_per_px,
        "colorbar_low_gray": low_gray,
        "selection": OmegaConf.to_container(config.selection),
        "contact_sheet_rank": int(config.choice),
        "score": float(w.score),
        "n_nuclei": int(w.n_nuclei),
        "carcinoma_fraction_of_annotated": float(w.carcinoma_fraction),
        "benign_fraction_of_annotated": float(w.benign_fraction),
        "qc_fraction": float(w.qc_fraction),
        "concepts": numbers["concepts"],
        "render": OmegaConf.to_container(render),
    }
    for letter in data.letters:
        public["concepts"][letter] = {**numbers[letter], **public["concepts"][letter]}
    (out / "provenance.json").write_text(json.dumps(public, indent=2))
    private = {
        "slide_id": str(w.slide_id),
        "x0_um": float(w.x0_um),
        "y0_um": float(w.y0_um),
        "x0_px": round(float(w.x0_um / mpp)),
        "y0_px": round(float(w.y0_um / mpp)),
        "key": data.key,
    }
    (work / "private_provenance.json").write_text(json.dumps(private, indent=2))
    if config.mlflow.log:
        print("MLflow run:", log_mlflow(config, out, [*files, "provenance.json"]))


def compartment_shares(
    data: Data, config: DictConfig, slide_index: int, x0_um: float, y0_um: float
) -> dict:
    """Per concept, the shares of its active and strongly active nuclei in each compartment."""
    slide = data.slides.iloc[slide_index]
    rows = slice(slide.offset, slide.offset + slide.n_nuclei)
    xy, c = data.centroids[rows], data.c[rows]
    size = config.selection.window_um
    inside = (
        (xy[:, 0] >= x0_um)
        & (xy[:, 0] < x0_um + size)
        & (xy[:, 1] >= y0_um)
        & (xy[:, 1] < y0_um + size)
    )
    level = config.selection.label_level
    label = read_page(
        str(Path(config.label_masks_dir) / f"{slide.slide_id}_mask.tiff"), level
    )
    label_um = slide.mpp_x * 4**level
    px = np.clip(
        (xy[inside] / label_um).astype(np.int64),
        0,
        [label.shape[1] - 1, label.shape[0] - 1],
    )
    lab = label[px[:, 1], px[:, 0]]
    groups = {"carcinoma": lab >= 3, "benign_epithelium": lab == 2, "stroma": lab < 2}
    out: dict[str, Any] = {"concepts": {}}
    for j, letter in enumerate(data.letters):
        cj = c[inside, j]
        entry = {}
        for kind, mask in (
            ("active", cj > 0),
            ("strong", cj > config.selection.strong * data.scales[j]),
        ):
            n = int(mask.sum())
            entry[f"{kind}_by_compartment"] = {
                g: (float((mask & m).sum() / n) if n else None)
                for g, m in groups.items()
            }
        out["concepts"][letter] = entry
    out["concepts"]["_nuclei_by_compartment"] = {
        g: int(m.sum()) for g, m in groups.items()
    }
    return out


def log_mlflow(config: DictConfig, out: Path, files: list[str]) -> str:
    from mlflow.tracking import MlflowClient

    client = MlflowClient(tracking_uri=config.mlflow.tracking_uri)
    commit, dirty = code_commit(
        "xai/concept_region_figure.py", "configs/xai/concept_region_figure.yaml"
    )
    tags = {
        "mlflow.parentRunId": config.parent_run_id,
        "mlflow.runName": config.mlflow.run_name,
        "mlflow.source.git.commit": commit,
        "mlflow.user": os.environ.get("MLFLOW_TRACKING_USERNAME", ""),
        **{f"link.{k}": v for k, v in config.mlflow.links.items()},
    }
    run = client.create_run(config.mlflow.experiment_id, tags=tags).info.run_id
    provenance = json.loads((out / "provenance.json").read_text())
    client.log_param(run, "code_commit", commit)
    client.log_param(run, "code_dirty", dirty)
    client.log_param(run, "window_um", provenance["window_um"])
    client.log_param(run, "contact_sheet_rank", provenance["contact_sheet_rank"])
    client.log_metric(run, "score", provenance["score"])
    for letter, entry in provenance["concepts"].items():
        if letter.startswith("_"):
            continue
        client.log_param(run, f"s_{letter}", entry["s_j"])
        client.log_metric(run, f"{letter}/active", entry["active"])
        client.log_metric(run, f"{letter}/strong", entry["strong"])
    for name in files:
        client.log_artifact(run, str(out / name), "figure")
    repo = Path(__file__).parent.parent
    client.log_artifact(run, str(repo / "xai/concept_region_figure.py"), "code")
    client.log_artifact(
        run, str(repo / "configs/xai/concept_region_figure.yaml"), "code"
    )
    client.set_terminated(run)
    return run


@with_cli_args(["+xai=concept_region_figure"])
@hydra.main(config_path="../configs", config_name="xai", version_base=None)
def main(config: DictConfig) -> None:
    data = load(config)
    if config.stage == "select":
        run_select(config, data)
    elif config.stage == "render":
        run_render(config, data)
    else:
        raise ValueError(f"unknown stage: {config.stage}")


if __name__ == "__main__":
    main()
