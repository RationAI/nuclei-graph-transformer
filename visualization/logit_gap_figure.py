"""Figure of postprocessing.logit_gap_concepts C2: mean concept contributions by h (label composition of the 24 nearest nuclei).

Two panels (carcinoma, benign), x = h bin (k = 24), y = mean contribution φ_j of each stable
concept, the unstable group and the residual. Colours: the concept sign convention of the thesis
(sae_fig.tex: conneg #4A7FC1 against carcinoma, conpos #D9822B towards carcinoma), in shades per
concept with a marker of its own; unstable grey, residual black dashed. A supplementary figure
splits the benign nuclei by compartment (stroma, benign epithelium).
"""

import sys
from pathlib import Path

import matplotlib as mpl


mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import to_rgb
from omegaconf import DictConfig


MARKERS = {
    "G": "o",
    "B": "s",
    "H": "D",
    "F": "^",
    "D": "v",
    "A": "o",
    "E": "s",
    "C": "D",
}
UNSTABLE, RESID = "unstable (8)", "residual"


def shade(hex_colour: str, t: float) -> tuple:
    """T < 0: towards black, t > 0: towards white."""
    c = np.asarray(to_rgb(hex_colour))
    return tuple(c * (1 + t) if t < 0 else c + (1 - c) * t)


def compact(n: int) -> str:
    """Nucleus count for a tick label: 41.7k, 1.71M."""
    if n >= 1_000_000:
        return f"{n / 1e6:.2f}M"
    return f"{n / 1e3:.1f}k" if n >= 1000 else str(n)


def concept_colours(config: DictConfig) -> dict:
    g = config.gap
    neg_t = np.linspace(
        -0.45, 0.5, len(g.negative)
    )  # in tab:res-concepts order: darkest first
    pos_t = np.linspace(-0.35, 0.4, len(g.positive))
    out = {
        c: shade(g.colours.negative, t) for c, t in zip(g.negative, neg_t, strict=True)
    }
    out |= {
        c: shade(g.colours.positive, t) for c, t in zip(g.positive, pos_t, strict=True)
    }
    return out


def style(config: DictConfig) -> float:
    try:
        sys.path.insert(0, str(config.hom.style_dir))
        import thesis_style as ts

        ts.apply()
        return ts.TEXTWIDTH_IN
    except ImportError:
        return 455 / 72.27


def panel(
    ax, df: pd.DataFrame, group: str, title: str, config: DictConfig, colours: dict
) -> None:
    sub = df[(df.group == group) & (df.h_bin_index >= 0)]
    bins = sub.drop_duplicates("h_bin_index").sort_values("h_bin_index")
    x = np.arange(len(bins))
    for c in config.gap.concepts:
        v = sub[sub.term == c].sort_values("h_bin_index")["mean"].to_numpy()
        ax.plot(
            x,
            v,
            color=colours[c],
            marker=MARKERS[c],
            ms=3.2,
            lw=1.0,
            label=c,
            mec="white",
            mew=0.4,
        )
    v = sub[sub.term == UNSTABLE].sort_values("h_bin_index")["mean"].to_numpy()
    ax.plot(x, v, color="#8c8c8c", marker="x", ms=3.2, lw=1.0, label="8 unstable")
    v = sub[sub.term == RESID].sort_values("h_bin_index")["mean"].to_numpy()
    ax.plot(x, v, color="#222222", lw=1.0, dashes=(3, 2), label="residual $r$")
    ax.axhline(0, color="#666666", lw=0.6, zorder=0)
    ax.set_xticks(x)
    ax.set_xticklabels(
        [f"{b}\n{compact(n)}" for b, n in zip(bins.h_bin, bins.n_nuclei, strict=True)],
        fontsize=5.8,
    )
    ax.set_xlabel(
        "$h$: label composition of the 24 nearest nuclei; below: nuclei per bin"
    )
    ax.set_title(title, loc="left")
    ax.yaxis.grid(True, color="#e6e6e6", lw=0.5)
    ax.set_axisbelow(True)


def save_figures(config: DictConfig, csv: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    width = style(config)
    df = pd.read_csv(csv)
    colours = concept_colours(config)
    for name, panels in (
        (
            "logit_gap_c2_homophily",
            [
                ("carcinoma", "Carcinoma nuclei"),
                ("benign (all)", "Benign nuclei (all compartments)"),
            ],
        ),
        (
            "logit_gap_c2_benign_compartments",
            [
                ("benign: stroma", "Benign nuclei: stroma"),
                ("benign: benign epithelium", "Benign nuclei: benign epithelium"),
            ],
        ),
    ):
        fig, axes = plt.subplots(1, 2, figsize=(width, 2.9), sharey=False)
        for ax, (group, title) in zip(axes, panels, strict=True):
            panel(ax, df, group, title, config, colours)
        axes[0].set_ylabel(r"mean contribution $\phi_j$ (logit)")
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(
            handles,
            labels,
            loc="outside right center",
            fontsize=6.2,
            handlelength=2.0,
            title="concept",
            title_fontsize=6.2,
        )
        for ext in ("pdf", "png"):
            fig.savefig(out / f"{name}.{ext}", dpi=300)
        plt.close(fig)
