"""Predicted probability by subcategory and by lesion extent, iCAIRD re-annotated test slides.

Zone-inspection follow-up (postprocessing.icaird_zone_inspection, box_stats.csv). Two panels in the
style of the patient / share-bin score figures: (a) per subcategory, (b) per bin of the lesion
extent (nuclei inside the coarse dataset annotation). Per group two boxes: the nuclei in the
pathologist's regions (zone 1, red) and the nuclei outside the coarse annotation (zone 3, grey); the
negative test slides as a last grey group behind a dotted line. Box = quartiles, whisker = 5th to 95th
percentile, median line; every slide weighted equally. Logit y axis; dashed line = the validation
Youden threshold (reference only). Thesis results style (visualization.thesis_results_figures).

Usage: uv run -m visualization.icaird_extent_detection_figure [--results-dir DIR] [--out-dir DIR]
"""

import argparse
import json
from pathlib import Path

import matplotlib


matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from visualization.thesis_results_figures import (
    FONT_SIZE,
    GRID,
    INK,
    RC,
    TEXT_W_IN,
    clean_spines,
    save_figure,
)


RESULTS_DIR = Path("/mnt/projects/nuclei_based_wsi_analysis/evaluation/icaird_test/zone_inspection/followup")
STEM = "icaird_extent_detection"
RED, GREY = "#B03A3A", "#8C8C8C"
KINDS = {  # kind -> (colour, x offset)
    "zone 1": (RED, -0.17),
    "zone 3": (GREY, 0.17),
    "negative": (GREY, 0.0),
}
BOX_W = 0.3
P_TICKS = (0.001, 0.01, 0.1, 0.5, 0.9, 0.99, 0.999)
FIG_H_IN = 2.7


def logit(p: np.ndarray | float) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    return np.log(p) - np.log1p(-p)


def kilo(v: float) -> str:
    return f"{v / 1e3:g}k"


def extent_label(key: str) -> str:
    """Two lines (tick labels are top-aligned: the last lines of all groups stay level)."""
    lo, hi = (float(v) for v in key.split("-"))
    if lo == 0:
        return f"\n$<$ {kilo(hi)}"
    if not np.isfinite(hi):
        return f"\n$\\geq$ {kilo(lo)}"
    return f"{kilo(lo)} to\n{kilo(hi)}"


def name_label(name: str) -> str:
    return "Adeno-\ncarcinoma" if name == "Adenocarcinoma" else f"\n{name}"


def compact(n: float) -> str:
    return f"{n / 1e6:.1f}M" if n >= 1e6 else f"{n / 1e3:.0f}k" if n >= 1e4 else f"{n / 1e3:.1f}k"


def draw_box(ax: plt.Axes, x: float, r: pd.Series, color: str) -> None:
    q05, q25, q50, q75, q95 = logit(r[["q05", "q25", "q50", "q75", "q95"]].to_numpy(float))
    ax.vlines(x, q05, q95, color=color, linewidth=0.8, zorder=2)
    ax.add_patch(plt.Rectangle((x - BOX_W / 2, q25), BOX_W, q75 - q25, facecolor=color, alpha=0.45,
                               edgecolor=color, linewidth=0.6, zorder=3))
    ax.hlines(q50, x - BOX_W / 2, x + BOX_W / 2, color=color, linewidth=1.6, zorder=4)


def panel(ax: plt.Axes, d: pd.DataFrame, labels: list[str], xlabel: str, t: float) -> None:
    groups = list(dict.fromkeys(d.loc[d["kind"] != "negative", "group"]))
    for i, g in enumerate(groups):
        for r in d[d["group"] == g].itertuples():
            color, dx = KINDS[r.kind]
            draw_box(ax, i + dx, d.loc[r.Index], color)
    neg = d[d["kind"] == "negative"].iloc[0]
    xn = len(groups) + 0.3
    draw_box(ax, xn, neg, GREY)
    ax.axvline(len(groups) - 0.35, color=INK, linewidth=0.6, linestyle=(0, (1, 2)))
    ax.axhline(logit(t), color=INK, linewidth=0.8, linestyle=(0, (4, 2.5)), zorder=1)
    ax.set_xticks([*range(len(groups)), xn], [*labels, f"negative\nslides\n{int(neg['slides'])}"])
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.6, xn + 0.5)
    ax.set_ylim(logit(0.0006), logit(0.9997))
    ax.set_yticks(logit(np.array(P_TICKS)), [f"{p:g}" for p in P_TICKS])
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_xlabel(xlabel)
    clean_spines(ax)


def extent_figure(boxes: pd.DataFrame, t: float) -> plt.Figure:
    with plt.rc_context(RC):
        fig, (ax_a, ax_b) = plt.subplots(
            1, 2, figsize=(TEXT_W_IN, FIG_H_IN), sharey=True, gridspec_kw={"width_ratios": [7.9, 4.9]}
        )
        a = boxes[boxes["panel"] == "subcategory"].reset_index(drop=True)
        sub = a[a["kind"] == "zone 1"]
        panel(ax_a, a, [f"{name_label(g)}\n{compact(m)}" for g, m in zip(sub["group"], sub["median_extent"], strict=True)],
              "subcategory (median coarse-annotation nuclei)", t)
        b = boxes[boxes["panel"] == "extent"].reset_index(drop=True)
        ext = b[b["kind"] == "zone 1"]
        panel(ax_b, b, [f"{extent_label(g)}\n{n}" for g, n in zip(ext["group"], ext["slides"], strict=True)],
              "coarse-annotation nuclei (number of slides)", t)
        ax_a.set_ylabel("Predicted probability")
        for ax, tag in ((ax_a, "(a)"), (ax_b, "(b)")):
            ax.set_title(tag, loc="left", fontsize=FONT_SIZE + 1, pad=4)
        handles = [
            Patch(facecolor=RED, alpha=0.45, edgecolor=RED, label="pathologist's regions"),
            Patch(facecolor=GREY, alpha=0.45, edgecolor=GREY, label="outside the coarse annotation / negative slides"),
            Line2D([], [], color=INK, linewidth=0.8, linestyle=(0, (4, 2.5)),
                   label="threshold (Youden's J on validation)"),
        ]
        fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, fontsize=FONT_SIZE - 0.5,
                   bbox_to_anchor=(0.5, 1.0), handlelength=1.6, columnspacing=1.4)
        fig.tight_layout(rect=(0, 0, 1, 0.93), w_pad=1.2)
    return fig


def save_extent_figure(boxes: pd.DataFrame, t: float, out_dir: Path) -> None:
    save_figure(extent_figure(boxes, t), Path(out_dir), STEM)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--out-dir", type=Path, default=RESULTS_DIR / "figures")
    args = parser.parse_args()
    boxes = pd.read_csv(args.results_dir / "box_stats.csv")
    t = json.loads((args.results_dir / "validation_thresholds.json").read_text())["youden_recomputed"]
    save_extent_figure(boxes, t, args.out_dir)


if __name__ == "__main__":
    main()
