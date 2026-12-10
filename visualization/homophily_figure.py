"""Figures of postprocessing.homophily_groups (POST HOC), in the style of res_groups_context.

A: (a) recall difference per homophily bin, carcinoma nuclei; (b) specificity difference per bin,
benign nuclei; k-NN minus self-only (the primary pair), 95% slide-bootstrap intervals; styling of the
thesis's figures/scripts/groups_net.py (thesis_style.py from ``style_dir``).
B: weighted ECDF of the homophily of the training nuclei per arm, with the test distributions.
"""

import sys
from pathlib import Path

import matplotlib


matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


PAIR = "knn_vs_self"


def _style(style_dir: str):
    sys.path.insert(0, str(style_dir))
    import thesis_style as ts

    ts.apply()
    return ts


def _panel(
    ax, ts, d: pd.DataFrame, labels: list[str], cls: str, show_labels: bool
) -> None:
    carc, ben = ts.INK, "#3366aa"
    c = carc if cls == "carcinoma" else ben
    for i, lab in enumerate(labels):
        r = d.loc[f"h {lab}"]
        if i % 2 == 0:
            ax.axhspan(i - 0.5, i + 0.5, color="#f4f4f4", lw=0, zorder=-1)
        ax.hlines(i, r.ci_lo, r.ci_hi, color=c, lw=1.2, zorder=2)
        ax.plot(
            r.delta_pp,
            i,
            "o" if cls == "carcinoma" else "s",
            ms=4.2 if cls == "carcinoma" else 3.8,
            color=c,
            mfc=c if cls == "carcinoma" else "white",
            mec=c,
            mew=0.9,
            zorder=3,
        )
        neg = r.delta_pp < 0
        ax.annotate(
            f"{r.delta_pp:+.1f}".replace("-", "$-$"),
            (r.ci_lo if neg else r.ci_hi, i),
            xytext=(-4 if neg else 4, 0),
            textcoords="offset points",
            ha="right" if neg else "left",
            va="center",
            fontsize=5.5,
            color=c,
        )
        ax.annotate(
            f"n = {int(r.n):,}",
            (1.0, i),
            xycoords=("axes fraction", "data"),
            xytext=(4, 0),
            textcoords="offset points",
            ha="left",
            va="center",
            fontsize=5,
            color=ts.MUTED,
            annotation_clip=False,
        )
    ax.axvline(0, color=ts.MUTED, lw=0.6, zorder=1)
    ax.set_ylim(len(labels) - 0.5, -0.5)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(
        [("$h = 1$" if lab == "1" else f"$h \\in {lab}$") for lab in labels]
        if show_labels
        else []
    )
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=4)
    ax.set_xlabel(r"$\Delta$ (percentage points)")


def figure_a(
    style_dir: str, deltas: pd.DataFrame, out: Path, labels: list[str]
) -> None:
    ts = _style(style_dir)
    out.mkdir(parents=True, exist_ok=True)
    d = deltas[deltas["pair"] == PAIR]
    fig, axs = plt.subplots(
        1, 2, figsize=(ts.TEXTWIDTH_IN, 2.4), gridspec_kw={"wspace": 0.24}
    )
    for i, (ax, section, cls, title) in enumerate(
        (
            (
                axs[0],
                "h: carcinoma",
                "carcinoma",
                "carcinoma nuclei: recall, k-NN vs self-only",
            ),
            (
                axs[1],
                "h: benign",
                "benign",
                "benign nuclei: specificity, k-NN vs self-only",
            ),
        )
    ):
        _panel(
            ax, ts, d[d["section"] == section].set_index("group"), labels, cls, i == 0
        )
        lo = min(d[d["section"] == section]["ci_lo"].min(), 0)
        hi = max(d[d["section"] == section]["ci_hi"].max(), 0)
        pad = 0.3 * (hi - lo)
        ax.set_xlim(lo - pad, hi + pad)
        ax.text(
            0,
            1.02,
            title,
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            fontsize=7.5,
            color=ts.INK,
        )
        ax.text(
            -0.02,
            1.02,
            f"({'ab'[i]})",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=7.5,
            color=ts.INK,
        )
    for ext in ("pdf", "png"):
        fig.savefig(out / f"homophily_groups.{ext}", dpi=300)
    plt.close(fig)


ARM_LABELS = {
    "control": "control",
    "a1_focus_seeding": "A1 focus seeding",
    "a2_focus_weight": "A2 focus weight",
    "a3_crop_balanced": "A3 crop balanced",
    "a4_floored_focus_weight": "A4 floored focus weight",
}


def figure_b(style_dir: str, ecdf: pd.DataFrame, out: Path) -> None:
    ts = _style(style_dir)
    out.mkdir(parents=True, exist_ok=True)
    fig, axs = plt.subplots(
        1, 2, figsize=(ts.TEXTWIDTH_IN, 2.9), gridspec_kw={"wspace": 0.2}
    )
    palette = ["#222222", "#3366aa", "#cc7722", "#33997a", "#aa3377"]
    arms = [
        n
        for n in ecdf["distribution"].unique()
        if not n.startswith("test") and n.endswith("(carcinoma)")
    ]
    for j, (ax, cls) in enumerate(((axs[0], "carcinoma"), (axs[1], "benign"))):
        names = arms if cls == "carcinoma" else ["control (benign)"]
        for i, n in enumerate(names):
            e = ecdf[ecdf["distribution"] == n]
            ax.step(
                e["h"],
                e["ecdf"],
                where="post",
                color=palette[i % 5],
                lw=1.0,
                label=ARM_LABELS[n.rsplit(" (", 1)[0]] + " (train, loss-weighted)",
            )
        tests = (
            [("test: small-focus carcinoma", "--"), ("test: all carcinoma", ":")]
            if cls == "carcinoma"
            else [("test: all benign", ":")]
        )
        for n, ls in tests:
            e = ecdf[ecdf["distribution"] == n]
            ax.step(
                e["h"],
                e["ecdf"],
                where="post",
                color=ts.MUTED,
                lw=1.0,
                ls=ls,
                label="test: all nuclei of the class" if ls == ":" else n,
            )
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.0)
        ax.set_xlabel("homophily $h$ (24 nearest nuclei)")
        ax.set_ylabel("cumulative share" if j == 0 else "")
        ax.text(
            0,
            1.02,
            f"{cls} nuclei",
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            fontsize=7.5,
            color=ts.INK,
        )
        ax.text(
            -0.02,
            1.02,
            f"({'ab'[j]})",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=7.5,
            color=ts.INK,
        )
    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="outside lower center",
        ncol=3,
        fontsize=5.5,
        handlelength=2.0,
        frameon=False,
    )
    for ext in ("pdf", "png"):
        fig.savefig(out / f"homophily_training.{ext}", dpi=300)
    plt.close(fig)
