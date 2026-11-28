"""Median carcinoma score vs signed distance to the annotated boundary: iCAIRD vs PANDA Radboud.

One panel: the pooled median score of the nuclei in each 25 µm bin of the signed centroid distance
(negative inside), with the 95 % slide-bootstrap band; iCAIRD around the pathologist's regions,
PANDA Radboud around the carcinoma regions of the gland masks (50 µm closing). Bins with fewer
than `min_slides` slides are not drawn. Style of the thesis results figures
(visualization.thesis_results_figures).

Usage: uv run -m visualization.icaird_zone_distance_figure [--results-dir DIR] [--out-dir DIR]
(reads distance_curve.csv of postprocessing.icaird_zone_inspection).
"""

import argparse
from pathlib import Path

import matplotlib


matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from visualization.thesis_results_figures import (
    FONT_SIZE,
    GRID,
    INK,
    RC,
    TEXT_W_IN,
    clean_spines,
    save_figure,
)


RESULTS_DIR = Path("/mnt/projects/nuclei_based_wsi_analysis/evaluation/icaird_test/zone_inspection")
STEM = "icaird_zone_distance"
STYLE = {  # dataset -> (colour, label)
    "iCAIRD": ("#8E3B8E", "iCAIRD (pathologist's regions)"),
    "PANDA Radboud": ("#2C6E9B", "PANDA Radboud (gland masks)"),
}
FIG_H_IN = 2.6


def distance_figure(curve: pd.DataFrame, min_slides: int) -> plt.Figure:
    with plt.rc_context(RC):
        fig, ax = plt.subplots(figsize=(0.75 * TEXT_W_IN, FIG_H_IN))
        for dataset, (color, label) in STYLE.items():
            d = curve[(curve["dataset"] == dataset) & (curve["slides"] >= min_slides)]
            x = (d["bin_lo_um"] + d["bin_hi_um"]) / 2
            ax.fill_between(x, d["ci_lo"], d["ci_hi"], color=color, alpha=0.18, linewidth=0)
            ax.plot(x, d["median"], color=color, linewidth=1.2, label=label)
        ax.axvline(0, color=INK, linewidth=0.7, linestyle=(0, (3, 2)))
        ax.text(-20, 0.45, r"$\leftarrow$ inside", ha="right", va="center", color=INK, fontsize=FONT_SIZE - 1)
        ax.text(20, 0.45, r"outside $\rightarrow$", ha="left", va="center", color=INK, fontsize=FONT_SIZE - 1)
        drawn = curve[curve["slides"] >= min_slides]
        ax.set_xlim(100 * np.floor(drawn["bin_lo_um"].min() / 100), curve["bin_hi_um"].max())
        ax.set_ylim(0, 1)
        ax.set_xlabel(r"signed distance to the region boundary ($\mu$m)")
        ax.set_ylabel("median carcinoma score")
        ax.grid(axis="y", color=GRID, linewidth=0.6)
        clean_spines(ax)
        ax.legend(frameon=False, loc="center right", bbox_to_anchor=(1.0, 0.68), fontsize=FONT_SIZE - 1)
        fig.tight_layout()
    return fig


def save_distance_figure(curve: pd.DataFrame, out_dir: Path, min_slides: int) -> None:
    save_figure(distance_figure(curve, min_slides), Path(out_dir), STEM)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--out-dir", type=Path, default=RESULTS_DIR / "figures")
    parser.add_argument("--min-slides", type=int, default=5)
    args = parser.parse_args()
    curve = pd.read_csv(args.results_dir / "distance_curve.csv")
    save_distance_figure(curve, args.out_dir, args.min_slides)


if __name__ == "__main__":
    main()
