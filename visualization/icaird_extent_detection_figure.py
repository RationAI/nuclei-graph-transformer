"""Lesion extent vs detection on the 60 re-annotated iCAIRD test slides (zone-inspection follow-up).

One panel: the slides binned by lesion extent (nuclei inside the coarse dataset annotation, decade
bins, the top two merged) against each slide's median prediction score of the pathologist's-region
(zone-1) nuclei on a logit axis (the scores saturate near 1). Boxes over the slides of a bin
(quartiles, whiskers 1.5 IQR, computed on the logit scale), with every slide drawn on top (colour
and marker by subcategory, Okabe-Ito; horizontal jitter only). No threshold. Style of the thesis
results figures (visualization.thesis_results_figures).

Usage: uv run -m visualization.icaird_extent_detection_figure [--results-dir DIR] [--out-dir DIR]
(reads followup/extent_detection.csv of postprocessing.icaird_zone_inspection).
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


RESULTS_DIR = Path("/mnt/projects/nuclei_based_wsi_analysis/evaluation/icaird_test/zone_inspection/followup")
STEM = "icaird_extent_detection"
STYLE = {  # subcategory -> (colour, marker); Okabe-Ito
    "CIN 2": ("#E69F00", "o"),
    "CIN 3": ("#56B4E9", "s"),
    "SCC": ("#D55E00", "^"),
    "Adenocarcinoma": ("#009E73", "D"),
    "CGIN": ("#0072B2", "v"),
    "Other": ("#CC79A7", "P"),
}
EDGES = (0, 1_000, 10_000, 100_000, np.inf)  # nuclei inside the coarse annotation
LABELS = (r"$<10^3$", r"$10^3$ to $10^4$", r"$10^4$ to $10^5$", r"$\geq 10^5$")
P_TICKS = (0.01, 0.1, 0.5, 0.9, 0.99, 0.999)
FIG_H_IN = 2.6
JITTER = 0.16


def logit(p: np.ndarray) -> np.ndarray:
    return np.log(p) - np.log1p(-p)


def extent_figure(per: pd.DataFrame) -> plt.Figure:
    assert ((per["median_z1"] > 0) & (per["median_z1"] < 1)).all(), "scores of exactly 0 / 1"
    b = np.digitize(per["coarse_nuclei"], EDGES[1:-1])
    y = logit(per["median_z1"].to_numpy(float))
    rng = np.random.default_rng(0)
    with plt.rc_context(RC):
        fig, ax = plt.subplots(figsize=(0.75 * TEXT_W_IN, FIG_H_IN))
        groups = [y[b == i] for i in range(len(LABELS))]
        ax.boxplot(
            groups, positions=range(len(LABELS)), widths=0.55, showfliers=False, patch_artist=True,
            boxprops={"facecolor": "#f2f2f2", "edgecolor": INK, "linewidth": 0.7},
            medianprops={"color": INK, "linewidth": 1.1}, whiskerprops={"color": INK, "linewidth": 0.7},
            capprops={"color": INK, "linewidth": 0.7}, zorder=1,
        )
        x = b + rng.uniform(-JITTER, JITTER, len(b))
        for sub, (color, marker) in STYLE.items():
            m = (per["subcategory"] == sub).to_numpy()
            ax.scatter(x[m], y[m], s=14, c=color, marker=marker, edgecolors="white", linewidths=0.4,
                       label=sub, zorder=3)
        ax.set_xticks(range(len(LABELS)), [f"{lab}\n(n = {len(g)})" for lab, g in zip(LABELS, groups, strict=True)])
        ax.set_yticks(logit(np.array(P_TICKS)), [f"{p:g}" for p in P_TICKS])
        ax.set_xlabel("nuclei inside the coarse annotation")
        ax.set_ylabel("median score in the\npathologist's regions (logit)")
        ax.grid(axis="y", color=GRID, linewidth=0.6)
        clean_spines(ax)
        ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=FONT_SIZE - 1,
                  handletextpad=0.2, borderaxespad=0.3)
        fig.tight_layout()
    return fig


def save_extent_figure(per: pd.DataFrame, out_dir: Path) -> None:
    save_figure(extent_figure(per), Path(out_dir), STEM)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--out-dir", type=Path, default=RESULTS_DIR / "figures")
    args = parser.parse_args()
    save_extent_figure(pd.read_csv(args.results_dir / "extent_detection.csv"), args.out_dir)


if __name__ == "__main__":
    main()
