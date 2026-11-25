"""Thesis figure: what the pathologist's re-annotation changes for the iCAIRD nucleus labels.

One square region (450 µm, read at ~0.5 µm/px) of a re-annotated positive iCAIRD test slide:
the close-up of figures/icaird_reannotation.pdf. The slide is chosen by its position in the
sorted list of the re-annotated slides' label files (`SLIDE_POSITION`), so that no slide ID
appears in the code, the output or the logs.

(a) H&E with the outlines of the coarse annotation shipped with the dataset (malignant +
    high grade, the classes of the coarse carcinoma labels; blue) and of the pathologist's
    regions (xOpat export, sensitive MLflow experiment 187, run "review-2026-11"; green).
(b) The same crop, H&E lightened, with the Cellpose-SAM nuclei (the cleaned batch the labels
    are built on) filled by their evaluation label:
        positive: >= 75% of the 64 polygon vertices inside the pathologist's regions,
                  the rule of preprocessing/reannotation_labels_icaird_cervix.py (checked
                  here against the stored label files, nucleus by nucleus);
        ignored:  every other nucleus of the slide (annotation_sparse);
    and outlined, the nuclei whose label the coarse annotation would change, "inside" meaning
    the same 75% vertex rule applied to the coarse polygons:
        coarse only: inside the coarse annotation, outside the regions (would have been positive);
        regions only: inside the regions, outside the coarse annotation (would have been ignored).

The coarse labels of the training slides used a stricter rule (all vertices inside a
rasterised carcinoma mask). The stats report that variant too, as `coarse_all_vertices`.

Also counts, for the crop and for all re-annotated slides, the nuclei inside the coarse
annotation, inside the regions and inside both, and the share of the coarse-annotation
nuclei outside the regions. Written to `<out>_stats.json` with no slide IDs (the per-slide
rows carry only the category).

    uv run python -m visualization.icaird_reannotation_labels_figure [--workers 12]
"""

import argparse
import json
import re
from multiprocessing import Pool
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib


matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
import shapely
from matplotlib.collections import PolyCollection
from matplotlib.colors import to_rgba_array
from matplotlib.lines import Line2D
from matplotlib.offsetbox import (
    AnchoredOffsetbox,
    AuxTransformBox,
    HPacker,
    TextArea,
    VPacker,
)
from matplotlib.patches import Patch
from mlflow.artifacts import download_artifacts
from openslide import OpenSlide
from shapely.geometry import shape

from postprocessing.bootstrap_sources import THESIS_RC
from preprocessing.reannotation_labels_icaird_cervix import load_regions


ICAIRD = Path("/mnt/data/Public/Public/cervix/iCAIRD")
PROJECT = Path("/mnt/projects/nuclei_based_wsi_analysis")
NUCLEI = PROJECT / "nuclei_segmentation" / "iCAIRD" / "cervix_cellpose"
LABELS = PROJECT / "nuclei_supervision" / "iCAIRD" / "reannotation"
REGIONS_TRACKING_URI = "http://mlflow.rationai-mlflow:5000/"  # the sensitive cloud
REGIONS_URI = "mlflow-artifacts:/187/43a04125fe1b463ab4008ba22f6a372b/artifacts/annotations"
OUT = Path("figures/icaird_reannotation_labels.pdf")

SLIDE_POSITION = 35  # 0-based, in the sorted label files of the 60 re-annotated slides
VIEW = (18150, 8550, 19950, 10350)  # level-0 px (0.25 µm/px): 450 µm, as the close-up of
LEVEL = 1  # figures/icaird_reannotation.pdf; read at ~0.5 µm/px
MIN_INSIDE = 0.75  # the label rule (configs/preprocessing/reannotation_labels_icaird_cervix.yaml)
COARSE_CLASSES = re.compile(r"(?i)^(high\s*grade|malignant)$")  # as the carcinoma mask
CATEGORY = {
    "cin2": "CIN 2",
    "cin3": "CIN 3",
    "squamous_carcinoma": "squamous cell carcinoma",
    "adenocarcinoma": "adenocarcinoma",
    "cgin": "CGIN",
    "other": "other malignancy",
}

# Okabe-Ito; grey levels (0.299 R + 0.587 G + 0.114 B) kept apart for grayscale print
COARSE = "#0072b2"  # blue, grey 80
REGION = "#009e73"  # green, grey 106
POSITIVE = REGION
IGNORED = "#c8c8c8"  # grey 200, on the lightened H&E (about 230)
REGIONS_ONLY = "#f0e442"  # yellow, grey 213: an outline on the green fill
INK = "#000000"
LIGHTEN = 0.5  # (b): H&E blended with white

WIDTH_IN, GAP_IN, TITLE_IN, LEGEND_IN = 5.9, 0.12, 0.17, 0.36
FONT_PT, TITLE_FONT_PT = 6.5, 7.5
LINE_LW, OUTLINE_LW, NUCLEUS_EDGE_LW, BAR_LW = 1.0, 0.55, 0.15, 0.9  # pt
BAR_UM = 100
TITLES = ("(a) Coarse annotation and pathologist's regions", "(b) Nucleus labels")


def coarse_geometry(slide_id: str) -> shapely.Geometry:
    """Union of the coarse malignant and high-grade polygons (holes kept), level-0 px."""
    features = json.loads((ICAIRD / "annotations" / f"{slide_id}.txt").read_text())["features"]
    parts = [
        shapely.make_valid(shape(f["geometry"]))
        for f in features
        if COARSE_CLASSES.match(f.get("properties", {}).get("classification", {}).get("name", ""))
    ]
    assert parts, "no coarse malignant / high-grade polygon"
    return shapely.union_all(parts)


def inside_fraction(geom: shapely.Geometry, polygons: np.ndarray) -> np.ndarray:
    shapely.prepare(geom)
    inside = shapely.contains_xy(geom, polygons[..., 0].ravel(), polygons[..., 1].ravel())
    return inside.reshape(polygons.shape[:2]).mean(axis=1)


def load_nuclei(slide_id: str) -> pd.DataFrame:
    nuclei = pd.read_parquet(NUCLEI / f"slide_id={slide_id}", columns=["id", "polygon"])
    return nuclei.sort_values("id", ignore_index=True)


def slide_counts(args: tuple[str, Path]) -> dict:
    """Nuclei inside the coarse annotation, the regions and both; checked against the labels."""
    slide_id, region_path = args
    nuclei = load_nuclei(slide_id)
    polygons = np.stack(nuclei["polygon"].to_numpy()).reshape(len(nuclei), -1, 2)
    in_region = inside_fraction(load_regions(region_path), polygons) >= MIN_INSIDE
    coarse_fraction = inside_fraction(coarse_geometry(slide_id), polygons)
    in_coarse, in_coarse_all = coarse_fraction >= MIN_INSIDE, coarse_fraction >= 1.0
    labels = pd.read_parquet(LABELS / f"{slide_id}.parquet").sort_values("id", ignore_index=True)
    assert labels["id"].equals(nuclei["id"]) and np.array_equal(
        labels["annot_label"].to_numpy() == 1, in_region
    ), "the label rule does not reproduce the stored labels"
    return {
        "nuclei": len(nuclei),
        "coarse": int(in_coarse.sum()),
        "regions": int(in_region.sum()),
        "both": int((in_coarse & in_region).sum()),
        "coarse_all_vertices": int(in_coarse_all.sum()),
        "both_coarse_all_vertices": int((in_coarse_all & in_region).sum()),
    }


def summarise(rows: pd.DataFrame) -> dict:
    s = rows[["nuclei", "coarse", "regions", "both", "coarse_all_vertices", "both_coarse_all_vertices"]].sum()
    out = {k: int(v) for k, v in s.items()}
    out["coarse_only"] = out["coarse"] - out["both"]
    out["regions_only"] = out["regions"] - out["both"]
    out["coarse_outside_regions_share"] = round(out["coarse_only"] / out["coarse"], 4) if out["coarse"] else None
    out["regions_outside_coarse_share"] = round(out["regions_only"] / out["regions"], 4) if out["regions"] else None
    out["coarse_all_vertices_outside_regions_share"] = (
        round(1 - out["both_coarse_all_vertices"] / out["coarse_all_vertices"], 4)
        if out["coarse_all_vertices"]
        else None
    )
    if len(rows) > 1:
        share = 1 - rows["both"] / rows["coarse"].where(rows["coarse"] > 0)
        out["slides"] = len(rows)
        out["coarse_outside_regions_share_per_slide"] = {
            q: round(float(share.quantile(p)), 4) for q, p in [("min", 0), ("q25", 0.25), ("median", 0.5), ("q75", 0.75), ("max", 1)]
        }
        out["slides_with_regions_only_nuclei"] = int((rows["regions"] > rows["both"]).sum())
    return out


def um_label(value: str, size: float) -> HPacker:
    """'<value> µm' with only the µ in STIXGeneral (cmr10 has no upright µ)."""
    cm = {"size": size, "family": "serif", "color": INK}
    stix = {"size": size, "family": "STIXGeneral", "color": INK}
    unit = HPacker(children=[TextArea("µ", textprops=stix), TextArea("m", textprops=cm)], sep=0, pad=0)
    return HPacker(children=[TextArea(value, textprops=cm), unit], sep=2.2, pad=0)


def scale_bar(ax, length_um: float) -> None:
    bar = AuxTransformBox(ax.transData)
    bar.add_artist(Line2D([0, length_um], [0, 0], color=INK, lw=BAR_LW))
    packed = VPacker(children=[um_label(f"{length_um:g}", FONT_PT), bar], align="center", sep=1.0, pad=0)
    box = AnchoredOffsetbox(loc="lower right", child=packed, pad=0.2, borderpad=0.25, frameon=True)
    box.patch.set(facecolor="white", edgecolor="none", alpha=0.8)
    ax.add_artist(box)


def frame(ax, x0: float, y0: float, x1: float, y1: float) -> None:
    ax.set_xlim(x0, x1)
    ax.set_ylim(y1, y0)  # image orientation: y down
    ax.set_aspect("equal")
    ax.set_autoscale_on(False)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set(lw=0.4, color=INK)


def rings(geom: shapely.Geometry) -> list[np.ndarray]:
    out = []
    for part in shapely.get_parts(geom):
        if part.geom_type != "Polygon":
            continue
        out.append(np.asarray(part.exterior.coords))
        out.extend(np.asarray(r.coords) for r in part.interiors)
    return out


def legend(fig, x_in: float, side: float, height: float, handles, labels) -> None:
    fig.legend(
        handles,
        labels,
        loc="center",
        bbox_to_anchor=((x_in + side / 2) / WIDTH_IN, LEGEND_IN / 2 / height),
        ncol=2,
        frameon=False,
        fontsize=FONT_PT,
        handlelength=1.4,
        handleheight=0.8,
        handletextpad=0.5,
        columnspacing=1.2,
        labelspacing=0.3,
        borderaxespad=0,
        borderpad=0,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()

    label_files = sorted(LABELS.glob("*.parquet"))
    assert len(label_files) == 60, len(label_files)
    slides = [p.stem for p in label_files]
    slide_id = slides[SLIDE_POSITION]
    index = pd.read_csv(ICAIRD / "index.csv")
    index["slide_id"] = index["slide"].str.removesuffix(".isyntax")
    category = index.set_index("slide_id")["subcategory"]

    mlflow.set_tracking_uri(REGIONS_TRACKING_URI)
    with TemporaryDirectory() as tmp:
        regions_dir = Path(download_artifacts(artifact_uri=REGIONS_URI, dst_path=tmp))
        region_files = {s: regions_dir / f"{s}.tiff.json" for s in slides}
        assert all(p.exists() for p in region_files.values()), "a re-annotated slide has no regions"
        regions = load_regions(region_files[slide_id])
        with Pool(args.workers) as pool:
            per_slide = pd.DataFrame(pool.map(slide_counts, [(s, region_files[s]) for s in slides]))
    per_slide["category"] = [CATEGORY[category[s]] for s in slides]
    coarse = coarse_geometry(slide_id)

    # the crop: nuclei with their centroid in the view
    nuclei = load_nuclei(slide_id)
    polygons = np.stack(nuclei["polygon"].to_numpy()).reshape(len(nuclei), -1, 2)
    x0, y0, x1, y1 = VIEW
    centre = polygons.mean(axis=1)
    sel = (centre[:, 0] >= x0) & (centre[:, 0] < x1) & (centre[:, 1] >= y0) & (centre[:, 1] < y1)
    polygons = polygons[sel]
    in_region = inside_fraction(regions, polygons) >= MIN_INSIDE
    coarse_fraction = inside_fraction(coarse, polygons)
    in_coarse = coarse_fraction >= MIN_INSIDE
    labels = pd.read_parquet(LABELS / f"{slide_id}.parquet").set_index("id")["annot_label"]
    assert np.array_equal(labels.loc[nuclei["id"][sel]].to_numpy() == 1, in_region)
    crop = pd.DataFrame(
        {
            "nuclei": [int(sel.sum())],
            "coarse": [int(in_coarse.sum())],
            "regions": [int(in_region.sum())],
            "both": [int((in_coarse & in_region).sum())],
            "coarse_all_vertices": [int((coarse_fraction >= 1).sum())],
            "both_coarse_all_vertices": [int(((coarse_fraction >= 1) & in_region).sum())],
        }
    )

    with plt.rc_context(THESIS_RC):
        with OpenSlide(ICAIRD / "slides" / f"{slide_id}.tiff") as slide:
            mpp = float(slide.properties["openslide.mpp-x"])
            ds = slide.level_downsamples[LEVEL]
            size = (round((x1 - x0) / ds), round((y1 - y0) / ds))
            he = np.asarray(slide.read_region((x0, y0), LEVEL, size).convert("RGB"))
        extent = (x0 * mpp, x1 * mpp, y1 * mpp, y0 * mpp)
        view_um = tuple(v * mpp for v in VIEW)

        side = (WIDTH_IN - GAP_IN) / 2
        height = TITLE_IN + side + LEGEND_IN
        fig = plt.figure(figsize=(WIDTH_IN, height))
        xs = (0.0, side + GAP_IN)
        axes = [fig.add_axes((x / WIDTH_IN, LEGEND_IN / height, side / WIDTH_IN, side / height)) for x in xs]

        # (a) H&E and the two annotations
        ax = axes[0]
        ax.imshow(he, extent=extent, interpolation="lanczos")
        for ring in rings(coarse):
            ax.plot(*(ring * mpp).T, color=COARSE, lw=LINE_LW)
        for ring in rings(regions):
            ax.plot(*(ring * mpp).T, color=REGION, lw=LINE_LW, zorder=3)
        frame(ax, *view_um)
        scale_bar(ax, BAR_UM)

        # (b) labels on the lightened H&E
        ax = axes[1]
        light = (he * (1 - LIGHTEN) + 255 * LIGHTEN).astype(np.uint8)
        ax.imshow(light, extent=extent, interpolation="lanczos")
        xy = polygons * mpp
        fill = np.where(in_region[:, None], to_rgba_array(POSITIVE), to_rgba_array(IGNORED))
        ax.add_collection(PolyCollection(xy, facecolors=fill, edgecolors="#4d4d4d", linewidths=NUCLEUS_EDGE_LW, zorder=2))
        coarse_only, regions_only = in_coarse & ~in_region, in_region & ~in_coarse
        for mask, color in [(coarse_only, COARSE), (regions_only, REGIONS_ONLY)]:
            if mask.any():
                ax.add_collection(PolyCollection(xy[mask], facecolors="none", edgecolors=color, linewidths=OUTLINE_LW, zorder=3))
        frame(ax, *view_um)

        for x, title in zip(xs, TITLES, strict=True):
            fig.text((x + side / 2) / WIDTH_IN, 1 - TITLE_IN / 2 / height, title, ha="center", va="center", fontsize=TITLE_FONT_PT)
        legend(
            fig, xs[0], side, height,
            [Line2D([], [], color=COARSE, lw=LINE_LW * 1.5), Line2D([], [], color=REGION, lw=LINE_LW * 1.5)],
            ["Coarse annotation", "Pathologist's regions"],
        )
        handles = [
            Patch(facecolor=POSITIVE, edgecolor="#4d4d4d", lw=NUCLEUS_EDGE_LW),
            Patch(facecolor=IGNORED, edgecolor="#4d4d4d", lw=NUCLEUS_EDGE_LW),
        ]
        names = ["Positive", "Ignored"]
        if coarse_only.any():
            handles.append(Patch(facecolor=IGNORED, edgecolor=COARSE, lw=OUTLINE_LW * 1.5))
            names.append("Coarse only (would be positive)")
        if regions_only.any():
            handles.append(Patch(facecolor=POSITIVE, edgecolor=REGIONS_ONLY, lw=OUTLINE_LW * 1.5))
            names.append("Regions only (would be ignored)")
        legend(fig, xs[1], side, height, handles, names)

        OUT.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(OUT)
        fig.savefig(OUT.with_suffix(".png"), dpi=600)
        plt.close(fig)

    stats = {
        "region": {
            "category": CATEGORY[category[slide_id]],
            "size_um": round((x1 - x0) * mpp),
            "read_um_per_px": round(mpp * ds, 3),
            "position_in_sorted_label_files": SLIDE_POSITION,
            "view_level0_px": list(VIEW),
            "source": "the close-up (b) of figures/icaird_reannotation.pdf",
        },
        "rule": (
            f"inside = at least {MIN_INSIDE:.0%} of the 64 polygon vertices within the geometry "
            "(the pathologist's regions or the coarse malignant + high-grade polygons); "
            "positive = inside the regions, every other nucleus of the slide ignored"
        ),
        "crop": summarise(crop),
        "all_reannotated_slides": summarise(per_slide),
        "by_category": {c: summarise(g) for c, g in per_slide.groupby("category")},
        "label_files_reproduced": f"{len(per_slide)}/{len(per_slide)}",
        "legend_b": names,
    }
    path = OUT.with_name(f"{OUT.stem}_stats.json")
    path.write_text(json.dumps(stats, indent=2))
    per_slide.sort_values(["category", "nuclei"]).to_csv(
        OUT.with_name(f"{OUT.stem}_per_slide.csv"), index=False
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
