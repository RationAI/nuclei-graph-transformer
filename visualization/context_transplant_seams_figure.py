"""Radial density profiles of the context transplants (POST HOC seam addendum), appendix figure.

One panel per R: median density of the non-target nuclei (nuclei per mm² of ring area, 10 um
rings) by distance from the nearest focus / piece nucleus, with the interquartile range over
targets, for T1, S1, T2, S2 and the unmodified crops (small foci, tumour pieces) and the edges of
the large foci; vertical lines: R (outer seam) and the median d_min (inner seam).
Styling: thesis_style.py from ``style_dir`` (as figures/scripts/groups_net.py).
"""

import sys
from pathlib import Path

import matplotlib


matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D


FOCUS, PIECE, GREY = "#3366aa", "#cc7722", "#777777"
LINES = {
    "T1": (FOCUS, "-", "T1: small focus, carcinoma context"),
    "S1": (FOCUS, (0, (3, 1.5)), "S1: small focus, benign context (sham)"),
    "T2": (PIECE, "-", "T2: tumour piece, benign context"),
    "S2": (PIECE, (0, (3, 1.5)), "S2: tumour piece, carcinoma context (sham)"),
}


def profile_figure(
    style_dir: str,
    prof: pd.DataFrame,
    radii: list[float],
    gaps: pd.DataFrame,
    out: Path,
) -> None:
    sys.path.insert(0, str(style_dir))
    import thesis_style as ts

    ts.apply()
    fig, axs = plt.subplots(1, len(radii), figsize=(ts.TEXTWIDTH_IN, 2.4), sharey=True)
    for i, (ax, R) in enumerate(zip(axs, radii, strict=True)):
        xmax = R + 100
        refs = (
            (
                prof[(prof["condition"] == "none") & (prof["target"] == "F")],
                FOCUS,
                (0, (1, 1.2)),
            ),
            (
                prof[(prof["condition"] == "none") & (prof["target"] == "P")],
                PIECE,
                (0, (1, 1.2)),
            ),
            (prof[prof["condition"] == "large focus edge"], GREY, (0, (5, 2))),
        )
        for d, c, ls in refs:
            d = d[d["ring_hi_um"] <= xmax]
            x = (d["ring_lo_um"] + d["ring_hi_um"]) / 2
            ax.plot(x, d["density_median_per_mm2"], color=c, ls=ls, lw=0.8)
        for cond, (c, ls, _) in LINES.items():
            d = prof[(prof["condition"] == cond) & (prof["R_um"] == R)]
            x = (d["ring_lo_um"] + d["ring_hi_um"]) / 2
            ax.fill_between(
                x,
                d["density_q25"],
                d["density_q75"],
                color=c,
                alpha=0.10 if ls == "-" else 0.06,
                lw=0,
            )
            ax.plot(x, d["density_median_per_mm2"], color=c, ls=ls, lw=1.1)
        dmin = gaps.loc[
            (gaps["R_um"] == R) & (gaps["condition"] == "T1"), "d_min_median_um"
        ]
        ax.axvline(R, color=ts.MUTED, lw=0.6)
        if len(dmin):
            ax.axvline(float(dmin.iloc[0]), color=ts.MUTED, lw=0.6, ls=(0, (1, 1.5)))
        ax.set_xlim(0, xmax)
        ax.set_title(rf"$R$ = {R:g} $\mu$m", fontsize=7.5, loc="left")
        if i == 0:
            ax.set_ylabel(r"nuclei per mm$^2$")
        ax.yaxis.grid(True)
        ax.set_axisbelow(True)
        ts.panel_label(ax, "abc"[i])
    handles = [
        Line2D([], [], color=c, ls=ls, lw=1.1, label=lab)
        for c, ls, lab in LINES.values()
    ]
    handles += [
        Line2D(
            [],
            [],
            color=FOCUS,
            ls=(0, (1, 1.2)),
            lw=0.8,
            label="small foci, unmodified",
        ),
        Line2D(
            [],
            [],
            color=PIECE,
            ls=(0, (1, 1.2)),
            lw=0.8,
            label="tumour pieces, unmodified",
        ),
        Line2D(
            [],
            [],
            color=GREY,
            ls=(0, (5, 2)),
            lw=0.8,
            label="large foci, edge (natural)",
        ),
    ]
    axs[len(axs) // 2].set_xlabel(
        r"distance from the nearest focus / piece nucleus ($\mu$m)"
    )
    fig.legend(
        handles=handles,
        loc="outside lower center",
        ncol=4,
        fontsize=6,
        handlelength=2.2,
        columnspacing=1.0,
    )
    fig.savefig(out)
    fig.savefig(out.with_suffix(".png"), dpi=300)
    plt.close(fig)
