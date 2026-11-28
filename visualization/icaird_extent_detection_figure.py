"""Lesion extent vs detection on the 60 re-annotated iCAIRD test slides (zone-inspection follow-up).

One panel: per slide, the number of nuclei inside the coarse dataset annotation (log x) against the
share of the pathologist's-region (zone-1) nuclei called carcinoma at the validation Youden
threshold; colour and marker by subcategory (Okabe-Ito). Style of the thesis results figures
(visualization.thesis_results_figures).

Usage: uv run -m visualization.icaird_extent_detection_figure [--results-dir DIR] [--out-dir DIR]
(reads followup/extent_detection.csv and followup/validation_thresholds.json of
postprocessing.icaird_zone_inspection).
"""

import argparse
import json
from pathlib import Path

import matplotlib


matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import pandas as pd

from visualization.thesis_results_figures import (
    FONT_SIZE,
    GRID,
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
FIG_H_IN = 2.6


def extent_figure(per: pd.DataFrame, t: float) -> plt.Figure:
    with plt.rc_context(RC):
        fig, ax = plt.subplots(figsize=(0.75 * TEXT_W_IN, FIG_H_IN))
        for sub, (color, marker) in STYLE.items():
            d = per[per["subcategory"] == sub]
            ax.scatter(d["coarse_nuclei"], 100 * d["share_z1_t"], s=16, c=color, marker=marker,
                       edgecolors="white", linewidths=0.4, label=sub, zorder=3)
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
        ax.set_ylim(-3, 103)
        ax.set_xlabel("nuclei inside the coarse annotation (log scale)")
        ax.set_ylabel(f"pathologist's regions:\n% nuclei called (t = {t:.3f})")
        ax.grid(color=GRID, linewidth=0.6)
        clean_spines(ax)
        ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=FONT_SIZE - 1,
                  handletextpad=0.2, borderaxespad=0.3)
        fig.tight_layout()
    return fig


def save_extent_figure(per: pd.DataFrame, t: float, out_dir: Path) -> None:
    save_figure(extent_figure(per, t), Path(out_dir), STEM)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--out-dir", type=Path, default=RESULTS_DIR / "figures")
    args = parser.parse_args()
    per = pd.read_csv(args.results_dir / "extent_detection.csv")
    t = json.loads((args.results_dir / "validation_thresholds.json").read_text())["youden_recomputed"]
    save_extent_figure(per, t, args.out_dir)


if __name__ == "__main__":
    main()
