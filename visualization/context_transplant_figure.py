
"""Figures of postprocessing.context_transplant (POST HOC), in the style of res_groups_context.

main_figure: (a) median logit of the focus / piece nuclei, (b) recall, against the transplant
radius R, for T1, S1, T2, S2, with 95 % slide-bootstrap bands; dashed: the unmodified small foci
and tumor pieces; dotted (a): the validation threshold (mean over seeds).
examples_figure: one T1 crop and one T2 crop at R = 200 um, nuclei as contours coloured by the
predicted probability (proposed model, seed mean), focus / piece nuclei outlined. No slide ids, no
coordinates (positions relative to the target's centroid, axes hidden, scale bar).
o3_figure: median logit by the carcinoma share within 200 um, per class, for self-only, k-NN and
the proposed model, and the k-NN - self-only difference.
Styling: thesis_style.py from ``style_dir`` (as figures/scripts/groups_net.py).
"""

import sys
from pathlib import Path

import matplotlib


matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D


FOCUS, PIECE = "#3366aa", "#cc7722"
LINES = {
    "T1": ("F", FOCUS, "-", "o", "T1: small focus, carcinoma context"),
    "S1": ("F", FOCUS, (0, (3, 1.5)), "o", "S1: small focus, benign context (sham)"),
    "T2": ("P", PIECE, "-", "s", "T2: tumor piece, benign context"),
    "S2": ("P", PIECE, (0, (3, 1.5)), "s", "S2: tumor piece, carcinoma context (sham)"),
}
MODEL_COLORS = {"self": "#999999", "knn": "#3366aa", "main": "#cc7722"}
MODEL_LABELS = {"self": "self-only", "knn": "k-NN (no positions)", "main": "proposed (k-NN + RoVE)"}


def _style(style_dir: str):
    sys.path.insert(0, str(style_dir))
    import thesis_style as ts

    ts.apply()
    return ts


def main_figure(style_dir: str, scores: pd.DataFrame, threshold: float, out: Path) -> None:
    ts = _style(style_dir)
    s = scores[scores["model"] == "main"]
    fig, axs = plt.subplots(1, 2, figsize=(ts.TEXTWIDTH_IN, 2.5))
    for ax, (what, ylab, scale) in zip(
        axs,
        (("median_logit", "median logit of the focus / piece nuclei", 1.0),
         ("recall", "recall of the focus / piece nuclei (%)", 100.0)),
        strict=True,
    ):
        radii = sorted(s.loc[s["condition"] != "none", "R_um"].unique())
        for cond, (_, c, ls, mk, _) in LINES.items():
            d = s[s["condition"] == cond].sort_values("R_um")
            x = d["R_um"].to_numpy()
            ax.fill_between(x, scale * d[f"{what}_lo"], scale * d[f"{what}_hi"], color=c,
                            alpha=0.12 if ls == "-" else 0.07, lw=0)
            ax.plot(x, scale * d[what], color=c, ls=ls, lw=1.1, marker=mk, ms=3.2,
                    mfc=c if ls == "-" else "white", mec=c, mew=0.8)
        # the logged tables label the pieces "tumour piece"; the unmodified-pieces line is drawn
        # above the curves (it lies on S2 at large R)
        for tgt_name, c, z in (("small focus", FOCUS, 0.5), ("tumour piece", PIECE, 3.0)):
            b = s[(s["condition"] == "none") & (s["target"] == tgt_name)].iloc[0]
            ax.axhline(scale * b[what], color=c, lw=0.7, ls=(0, (5, 2.5)), zorder=z)
        if what == "median_logit":
            ax.axhline(threshold, color=ts.MUTED, lw=0.7, ls=(0, (1, 1.5)), zorder=0.5)
        ax.set_xscale("log")
        ax.set_xticks(radii)
        ax.set_xticklabels([f"{r:g}" for r in radii])
        ax.minorticks_off()
        ax.set_xlabel(r"radius $R$ of the replaced context ($\mu$m)")
        ax.set_ylabel(ylab)
        ax.yaxis.grid(True)
        ax.set_axisbelow(True)
    ts.panel_label(axs[0], "a")
    ts.panel_label(axs[1], "b")
    handles = [
        Line2D([], [], color=c, ls=ls, marker=mk, ms=3.2, mfc=c if ls == "-" else "white", mec=c,
               lw=1.1, label=lab)
        for _, c, ls, mk, lab in LINES.values()
    ]
    handles += [
        Line2D([], [], color=FOCUS, lw=0.7, ls=(0, (5, 2.5)), label="small foci, unmodified"),
        Line2D([], [], color=PIECE, lw=0.7, ls=(0, (5, 2.5)), label="tumor pieces, unmodified"),
        Line2D([], [], color=ts.MUTED, lw=0.7, ls=(0, (1, 1.5)), label="validation threshold"),
    ]
    fig.legend(handles=handles, loc="outside lower center", ncol=3, handlelength=2.2,
               columnspacing=1.2, fontsize=6.5)
    fig.savefig(out)
    fig.savefig(out.with_suffix(".png"), dpi=300)
    plt.close(fig)


def _polygons(config, gids: np.ndarray, src: np.ndarray, offset: np.ndarray) -> list[np.ndarray]:
    """Contours (um) of the crop's nuclei; donor nuclei translated with their centroids."""
    from einops import rearrange

    import postprocessing.context_transplant as ct_mod
    import postprocessing.receptive_field_radboud as rf

    data, _ = rf.test_data(config)
    starts = ct_mod.load_array(config, "starts", mmap=False)
    slide = ct_mod.load_array(config, "slide", mmap=False)
    out: list[np.ndarray | None] = [None] * len(gids)
    for s in np.unique(slide[gids]):
        row = data["slides"].iloc[int(s)]
        nuc = pd.read_parquet(row.slide_nuclei_path, columns=["id", "polygon"])
        nuc = nuc.sort_values("id").reset_index(drop=True)
        sel = np.flatnonzero(slide[gids] == s)
        local = gids[sel] - starts[s]
        poly = rearrange(np.array(nuc["polygon"].iloc[local].tolist()), "n (v c) -> n v c", c=2)
        poly = poly * np.array([float(row.mpp_x), float(row.mpp_y)])
        for k, i in enumerate(sel):
            out[i] = poly[k] + (offset if src[i] == 1 else 0.0)
    return out  # type: ignore[return-value]


def examples_figure(config, examples: dict, threshold: float, out: Path) -> None:
    from matplotlib.collections import PolyCollection
    from scipy.spatial import cKDTree

    ts = _style(str(config.ct.style_dir))
    import postprocessing.context_transplant_analysis as an

    meta = an.load_crops(config).set_index("crop_id")
    R = float(config.ct.example_radius_um)
    window = R + 160.0
    fig, axs = plt.subplots(1, 2, figsize=(ts.TEXTWIDTH_IN, 2.85))
    cmap = plt.get_cmap("viridis")
    for ax, (cond, ex) in zip(axs, examples.items(), strict=True):
        d = ex["nuclei"]
        c = meta.loc[ex["crop_id"]]
        offset = np.array([c.offset_x, c.offset_y])
        z = d[[f"main_{s}" for s in (0, 1, 2)]].to_numpy().mean(1)
        prob = 1 / (1 + np.exp(-z))
        tgt = d["role"].to_numpy() == 1
        centre = d.loc[tgt, ["x", "y"]].to_numpy().mean(0)
        rel = d[["x", "y"]].to_numpy() - centre
        near = np.abs(rel).max(1) <= window + 20
        polys = _polygons(config, d["gid"].to_numpy()[near], d["src"].to_numpy()[near], offset)
        polys = [p - centre for p in polys]
        pc = PolyCollection(polys, array=prob[near], cmap=cmap, clim=(0, 1), lw=0.15,
                            edgecolors="face")
        ax.add_collection(pc)
        tsel = tgt[near]
        ax.add_collection(PolyCollection([p for p, t in zip(polys, tsel, strict=True) if t],
                                         facecolors="none", edgecolors="black", lw=0.7))
        # boundary of the replaced zone (distance R to the nearest target nucleus)
        tree = cKDTree(rel[tgt])
        g = np.linspace(-window, window, 400)
        gx, gy = np.meshgrid(g, g)
        dist, _ = tree.query(np.c_[gx.ravel(), gy.ravel()])
        ax.contour(gx, gy, dist.reshape(gx.shape), levels=[R], colors=[ts.MUTED],
                   linewidths=0.6, linestyles="--")
        ax.set_xlim(-window, window)
        ax.set_ylim(window, -window)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.plot([window - 120, window - 20], [window - 15, window - 15], color=ts.INK, lw=1.2)
        ax.text(window - 70, window - 22, r"100 $\mu$m", ha="center", va="bottom", fontsize=6.5)
        title = {
            "T1": rf"(a) T1: small focus, carcinoma context within {R:g} $\mu$m",
            "T2": rf"(b) T2: tumor piece, benign context within {R:g} $\mu$m",
        }[cond]
        ax.set_title(title, fontsize=7, loc="left")
        t_prob = 1 / (1 + np.exp(-threshold))
        ax.text(0.0, -0.02, f"target nuclei outlined (n = {int(tgt.sum())}); median $\\Delta$ logit of this "
                f"crop {ex['median_dlogit_this_crop']:+.2f} (all targets {ex['median_dlogit_all_targets']:+.2f})",
                transform=ax.transAxes, fontsize=5.5, color=ts.MUTED, va="top")
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 1))
    cb = fig.colorbar(sm, ax=axs, shrink=0.7, pad=0.01, aspect=30)
    cb.set_label("predicted probability (proposed model, seed mean)")
    cb.ax.axhline(t_prob, color="white", lw=0.8)
    fig.savefig(out)
    fig.savefig(out.with_suffix(".png"), dpi=300)
    plt.close(fig)


def o3_figure(style_dir: str, o3: pd.DataFrame, out: Path, labels: list[str]) -> None:
    ts = _style(style_dir)
    fig, axs = plt.subplots(2, 2, figsize=(ts.TEXTWIDTH_IN, 3.6), sharex=True,
                            gridspec_kw={"height_ratios": [2.2, 1]})
    x = np.arange(len(labels))
    centres = [f"{0.05 + 0.1 * i:.2f}" for i in range(len(labels))]
    for j, cls in enumerate(("carcinoma", "benign")):
        d = o3[o3["class"] == cls].set_index("local_share_200um").reindex(labels)
        ax = axs[0, j]
        for m in ("self", "knn", "main"):
            c = MODEL_COLORS[m]
            ax.fill_between(x, d[f"median_{m}_lo"], d[f"median_{m}_hi"], color=c, alpha=0.15, lw=0)
            ax.plot(x, d[f"median_{m}"], color=c, lw=1.1, marker="o", ms=2.8, label=MODEL_LABELS[m])
        ax.set_title(f"{cls} nuclei", fontsize=7.5, loc="left")
        ax.yaxis.grid(True)
        ax.set_axisbelow(True)
        if j == 0:
            ax.set_ylabel("median logit")
        ax2 = axs[1, j]
        ax2.axhline(0, color=ts.MUTED, lw=0.6)
        ax2.fill_between(x, d["knn_minus_self_lo"], d["knn_minus_self_hi"], color=MODEL_COLORS["knn"],
                         alpha=0.2, lw=0)
        ax2.plot(x, d["knn_minus_self"], color=MODEL_COLORS["knn"], lw=1.1, marker="o", ms=2.8)
        ax2.yaxis.grid(True)
        ax2.set_axisbelow(True)
        if j == 0:
            ax2.set_ylabel("k-NN (no positions)\n$-$ self-only")
        ax2.set_xticks(x)
        ax2.set_xticklabels(centres, rotation=0)
        ax2.set_xlabel(r"carcinoma share within 200 $\mu$m (bin center)")
    ts.panel_label(axs[0, 0], "a")
    ts.panel_label(axs[0, 1], "b")
    axs[0, 0].legend(loc="upper left", handlelength=1.6)
    fig.savefig(out)
    fig.savefig(out.with_suffix(".png"), dpi=300)
    plt.close(fig)
