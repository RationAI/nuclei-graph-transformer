"""Predicted probability of the lesional nuclei on iCAIRD, by subcategory and by lesion extent.

Zone-inspection follow-up (postprocessing.icaird_zone_inspection, box_stats.csv): shape + RoVE,
mean of three seeds; 60 re-annotated positive and 185 negative test slides. In the style of the
MMCI-patient / Radboud share-bin score figure.
    (a) one red box per subcategory: the nuclei inside the pathologist's regions (zone 1), ordered by
        the median number of nuclei in the coarse annotation (largest left);
    (b) one red box per bin of the lesion extent (nuclei in the coarse annotation, largest left), then
        behind a dotted line one grey box: every nucleus of the negative slides.
The nuclei outside the coarse annotation and the rest of the coarse annotation are not drawn. Box =
quartiles, whisker = 5th to 95th percentile, median line; every slide weighted equally. Logit y axis.

Usage: uv run -m visualization.icaird_scores_figure [--results-dir DIR] [--out-dir DIR]
"""

import argparse
from itertools import pairwise
from pathlib import Path

import matplotlib


matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import to_rgba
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
STEM = "icaird_scores"
RED, GREY = "#B03A2E", "#9A9A9A"  # as res_patient_scores
BOX_W = 0.28  # data units, as res_patient_scores (groups 1 apart)
OFFSET = 0.165  # box centre from the group centre, as res_patient_scores: red left, hollow right
P_TICKS = (0.001, 0.01, 0.1, 0.5, 0.9, 0.99, 0.999)
FIG_H_IN = 2.7
TICK_SIZE = FONT_SIZE - 1  # x labels of both panels; at 8 pt the bin labels of (b) do not fit side by side
NAMES = {"Adenocarcinoma": "Adenocarc."}
LABEL_PT = (8.5, 17.0)  # baselines of the name and the slide count, points below the x axis (both panels)
XLABEL_PAD = 17.0
MIN_GAP_PT = 2.0  # asserted horizontal gap between neighbouring x labels


def logit(p: np.ndarray | float) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    return np.log(p) - np.log1p(-p)


def kilo(v: float) -> str:
    return f"{v / 1e3:g}k"


def extent_label(key: str) -> str:
    lo, hi = (float(v) for v in key.split("-"))
    if lo == 0:
        return f"$<${kilo(hi)}"  # the glyph brings its own space
    if not np.isfinite(hi):
        return f"$\\geq${kilo(lo)}"
    return f"{kilo(lo)} to {kilo(hi)}"


def tick_labels(ax: plt.Axes, xs: list[float], names: list[str], counts: list[int]) -> None:
    """Two lines per tick (name, number of slides) on fixed baselines, so both panels line up."""
    ax.set_xticks(xs, [""] * len(xs))
    for x, name, n in zip(xs, names, counts, strict=True):
        for text, dy in ((NAMES.get(name, name), LABEL_PT[0]), (str(n), LABEL_PT[1])):
            ax.annotate(text, (x, 0), xycoords=ax.get_xaxis_transform(), xytext=(0, -dy), gid="xlabel",
                        textcoords="offset points", ha="center", va="baseline", fontsize=TICK_SIZE,
                        annotation_clip=False)


def assert_no_overlap(fig: plt.Figure) -> None:
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    boxes = sorted((t.get_window_extent(r) for ax in fig.axes for t in ax.texts if t.get_gid() == "xlabel"),
                   key=lambda b: (round(b.y0), b.x0))
    gap = MIN_GAP_PT * fig.dpi / 72
    for b0, b1 in pairwise(boxes):
        if round(b0.y0) == round(b1.y0):
            assert b1.x0 - b0.x1 >= gap, f"x labels overlap: {b0} {b1}"


def draw_box(ax: plt.Axes, x: float, r: pd.Series, color: str, hollow: bool = False) -> None:
    q05, q25, q50, q75, q95 = logit(r[["q05", "q25", "q50", "q75", "q95"]].to_numpy(float))
    ax.vlines(x, q05, q95, color=color, linewidth=0.8, zorder=2)
    fill = {"facecolor": "white", "edgecolor": color, "linewidth": 0.8} if hollow else {
        "facecolor": to_rgba(color, 0.45), "edgecolor": to_rgba(color, 0.45), "linewidth": 0.6}
    ax.add_patch(plt.Rectangle((x - BOX_W / 2, q25), BOX_W, q75 - q25, zorder=3, **fill))
    ax.hlines(q50, x - BOX_W / 2, x + BOX_W / 2, color=color, linewidth=1.6, zorder=4)


def style(ax: plt.Axes, xlabel: str) -> None:
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(logit(0.0006), logit(0.9997))
    ax.set_yticks(logit(np.array(P_TICKS)), [f"{p:g}" for p in P_TICKS])
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_xlabel(xlabel, labelpad=XLABEL_PAD)
    clean_spines(ax)


def zone3(boxes: pd.DataFrame, panel: pd.DataFrame, name: str) -> pd.DataFrame:
    """Zone-3 rows (same slides, tissue outside the coarse annotation) in the order of the zone-1 rows."""
    z3 = boxes[(boxes["panel"] == name) & (boxes["kind"] == "zone 3")].set_index("group").loc[panel["group"]]
    assert (z3["slides"].to_numpy() == panel["slides"].to_numpy()).all()
    return z3.reset_index()


def scores_figure(boxes: pd.DataFrame) -> plt.Figure:
    a = boxes[(boxes["panel"] == "subcategory") & (boxes["kind"] == "zone 1")]
    a = a.sort_values("median_extent", ascending=False, kind="stable").reset_index(drop=True)
    b = boxes[(boxes["panel"] == "extent") & (boxes["kind"] == "zone 1")].iloc[::-1].reset_index(drop=True)
    a3, b3 = zone3(boxes, a, "subcategory"), zone3(boxes, b, "extent")
    neg = boxes[(boxes["panel"] == "extent") & (boxes["kind"] == "negative")].iloc[0]
    assert len(a) == 6 and len(b) == 4 and a["slides"].sum() == b["slides"].sum() == 60

    with plt.rc_context(RC):
        fig, (ax_a, ax_b) = plt.subplots(
            1, 2, figsize=(TEXT_W_IN, FIG_H_IN), sharey=True, gridspec_kw={"width_ratios": [5.0, 6.0]}
        )
        for i, r in a.iterrows():
            draw_box(ax_a, i - OFFSET, r, RED)
            draw_box(ax_a, i + OFFSET, a3.loc[i], GREY, hollow=True)
        tick_labels(ax_a, list(range(len(a))), list(a["group"]), [int(n) for n in a["slides"]])
        ax_a.set_xlim(-0.5, len(a) - 0.5)
        style(ax_a, "subcategory (number of slides)")

        for i, r in b.iterrows():
            draw_box(ax_b, i - OFFSET, r, RED)
            draw_box(ax_b, i + OFFSET, b3.loc[i], GREY, hollow=True)
        xn = len(b) + 0.2
        draw_box(ax_b, xn, neg, GREY)
        ax_b.axvline(len(b) - 0.4, color=INK, linewidth=0.6, linestyle=(0, (1, 2)))
        tick_labels(ax_b, [*range(len(b)), xn], [*map(extent_label, b["group"]), "negative slides"],
                    [*(int(n) for n in b["slides"]), int(neg["slides"])])
        ax_b.set_xlim(-0.5, xn + 0.5)
        style(ax_b, "nuclei in the coarse annotation (number of slides)")

        ax_a.set_ylabel("Predicted probability (logit scale)")
        for ax, tag in ((ax_a, "(a)"), (ax_b, "(b)")):
            ax.set_title(tag, loc="left", fontsize=FONT_SIZE + 1, pad=4)
        handles = [
            Patch(facecolor=RED, alpha=0.45, edgecolor=RED, label="lesional nuclei (pathologist's regions)"),
            Patch(facecolor="white", edgecolor=GREY, linewidth=0.8,
                  label="unlabeled nuclei outside the coarse annotation"),
            Patch(facecolor=GREY, alpha=0.45, edgecolor=GREY, label="nuclei of negative slides"),
        ]
        fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, fontsize=FONT_SIZE - 0.5,
                   bbox_to_anchor=(0.5, 1.0), handlelength=1.6, columnspacing=1.6)
        fig.tight_layout(rect=(0, 0, 1, 0.93), w_pad=1.2)
        assert_no_overlap(fig)
    return fig


def save_scores_figure(boxes: pd.DataFrame, out_dir: Path) -> None:
    save_figure(scores_figure(boxes), Path(out_dir), STEM)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--out-dir", type=Path, default=RESULTS_DIR / "figures")
    args = parser.parse_args()
    save_scores_figure(pd.read_csv(args.results_dir / "box_stats.csv"), args.out_dir)


if __name__ == "__main__":
    main()
