# ruff: noqa: RUF001, RUF002  (mathematical symbols in text are intended)
r"""Local homophily of nuclei and the small-foci problem (PANDA Radboud test; POST HOC, exploratory).

The groups analysis (`postprocessing.disagreement_groups`, MLflow run f666d5c2, code 47ad7c8b) with
one change: nuclei are grouped by their local homophily. Its functions are reused unchanged:
`load_test` (stored test predictions, seed-mean probability, labels), `Bootstrap` and `tables` (Δ =
share(X correct, Y wrong) − share(Y correct, X wrong) per group, percentile intervals over the
shared stratified slide resamples). Thresholds: each configuration's own validation Youden
threshold of the seed-mean probability as logged by the groups run (the self-only, k-NN and dense
validation predictions are not on this pod); the thesis model's is also recomputed here.

Homophily h_i: among the K = 24 nearest nuclei of the same slide (centroid distance, i excluded),
the share of the labelled ones with i's label; undefined with fewer than 12 labelled. Two-hop
h_i^(2): the same over the nuclei at exactly two hops of the directed k-NN graph. Every nucleus is
labelled here (dense annotation labels, missing -> 0, as the groups run; training: every nucleus
supervised), which is checked and reported.

Stages:
    export: focus bins, mask classes and centroids of the test nuclei (homophily_foci_export).
    test_h: h and h^(2) of every test nucleus.
    train_crops: B, the crops of 5 epochs of the control's (and A1's) training pipeline and the
        homophily of every training nucleus (homophily_train_crops_at_commit, at 8aabc982).
    analyze: A1-A7, B1-B5 tables, figures, report; one MLflow run (experiment 37).
No slide ids leave the work folder.
"""

import json
import multiprocessing as mp
import os
import subprocess
import sys
from itertools import pairwise
from pathlib import Path

import hydra
import mlflow
import numpy as np
import pandas as pd
import torch
from mlflow.tracking import MlflowClient
from numpy.typing import NDArray
from omegaconf import DictConfig, OmegaConf
from rationai.mlkit import with_cli_args
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
from tqdm import tqdm

import postprocessing.disagreement_groups as dg
from nuclei_graph.meta_archs import nuclei as losses
from postprocessing.disagreement_analysis import configurations
from postprocessing.small_foci_radboud import HEX32, weighted_median
from postprocessing.tile.bootstrap_pixel_vs_nuclei import git_info


REPO = Path(__file__).parents[1]
CODE = (
    "postprocessing/homophily_groups.py",
    "postprocessing/homophily_foci_export.py",
    "postprocessing/homophily_train_crops_at_commit.py",
    "visualization/homophily_figure.py",
    "configs/postprocessing/homophily_groups.yaml",
    *dg.SOURCES,
)
TRAIN_SCRIPT = "postprocessing/homophily_train_crops_at_commit.py"
LOSS_FUNCTIONS = (
    "focus_weighted_bce",
    "crop_balanced_bce",
    "floored_focus_weights",
    "floored_focus_weighted_bce",
)


def out_dir(config: DictConfig, *parts: str) -> Path:
    path = Path(config.hom.out_dir).joinpath(*parts)
    path.mkdir(parents=True, exist_ok=True)
    return path


# --------------------------------------------------------------------------
# homophily on a k-NN graph
# --------------------------------------------------------------------------


def knn_graph(xy: NDArray, k: int) -> NDArray[np.int64]:
    """The k nearest nuclei of each nucleus (itself excluded; duplicates: the farthest dropped)."""
    n = len(xy)
    k = min(k, n - 1)
    _, nb = cKDTree(xy).query(xy, k=k + 1)
    drop = nb == np.arange(n)[:, None]
    has_self = drop.any(1)
    drop[~has_self, -1] = True
    assert (drop.sum(1) == 1).all()
    return nb[~drop].reshape(n, k)


def one_hop(nb: NDArray, y: NDArray, labelled: NDArray) -> tuple[NDArray, NDArray]:
    lab = labelled[nb]
    same = lab & (y[nb] == y[:, None])
    return lab.sum(1).astype(np.int32), same.sum(1).astype(np.int32)


def two_hop(nb: NDArray, y: NDArray, labelled: NDArray) -> tuple[NDArray, NDArray]:
    """Labelled and same-label nuclei at exactly two hops (neighbours of neighbours, not i or N(i))."""
    n = len(nb)
    rows = np.arange(n, dtype=np.int64)[:, None]
    pairs = np.unique((rows * n + nb[nb].reshape(n, -1)).ravel())
    first = np.unique(np.concatenate([rows, nb], 1) + rows * n)
    pairs = pairs[~np.isin(pairs, first, assume_unique=True)]
    r, j = pairs // n, pairs % n
    lab = labelled[j]
    same = lab & (y[j] == y[r])
    return (
        np.bincount(r, weights=lab, minlength=n).astype(np.int32),
        np.bincount(r, weights=same, minlength=n).astype(np.int32),
    )


def _slide_h(args: tuple) -> tuple:
    xy, y, k = args
    labelled = np.ones(len(y), bool)  # every test nucleus is labelled (dense labels)
    nb = knn_graph(xy, k)
    return (*one_hop(nb, y, labelled), *two_hop(nb, y, labelled))


# --------------------------------------------------------------------------
# stages: export, test_h, train_crops
# --------------------------------------------------------------------------


def export_path(config: DictConfig) -> Path:
    return out_dir(config, "cache") / "foci_test.npz"


def stage_export(config: DictConfig) -> None:
    subprocess.run(
        [
            sys.executable,
            "-m",
            "postprocessing.homophily_foci_export",
            str(export_path(config)),
        ],
        cwd=REPO,
        check=True,
    )


def test_data(config: DictConfig) -> tuple[dict, dict]:
    """The groups run's test data (four configurations) and the export, aligned (asserted)."""
    runs = configurations(config)
    runs = {name: runs[name] for name in config.hom.configurations}
    data = dg.load_test(config, runs)
    ex = dict(np.load(export_path(config)))
    assert ex["slide_ids"].tolist() == data["slides"]["slide_id"].tolist(), "slides"
    assert np.array_equal(ex["slide"], data["slide"]), "slide index"
    assert np.array_equal(ex["key"], data["key"]), "nuclei"
    assert np.array_equal(ex["y"], data["y"]), "labels"
    return data, ex


def stage_test_h(config: DictConfig) -> None:
    ex = dict(np.load(export_path(config)))
    slide, y, xy = ex["slide"], ex["y"], ex["xy"]
    starts = np.r_[0, np.cumsum(np.bincount(slide))]
    jobs = [
        (xy[starts[s] : starts[s + 1]], y[starts[s] : starts[s + 1]], int(config.hom.k))
        for s in range(len(starts) - 1)
    ]
    with mp.get_context("fork").Pool(int(config.groups.workers)) as pool:
        parts = list(
            tqdm(pool.imap(_slide_h, jobs, chunksize=2), total=len(jobs), desc="h")
        )
    out = {
        name: np.concatenate([p[i] for p in parts])
        for i, name in enumerate(("lab1", "same1", "lab2", "same2"))
    }
    np.savez(out_dir(config, "cache") / "homophily_test.npz", **out)


def stage_train_crops(config: DictConfig) -> None:
    t = config.hom.train
    tmp = out_dir(config, "train")
    for name, d in t.drawings.items():
        dst = tmp / name
        worktree = tmp / f"code_{d.commit}"
        if not worktree.exists():
            subprocess.run(
                ["git", "worktree", "add", "--detach", str(worktree), d.commit],
                cwd=REPO,
                check=True,
                capture_output=True,
            )
        env = {**os.environ, "PYTHONPATH": str(worktree)}
        modes = ["crops"] + (["homophily"] if name == "control" else [])
        try:
            for mode in modes:
                done = dst / ("crops.npz" if mode == "crops" else "homophily.npz")
                if done.exists():
                    continue
                cmd = [
                    sys.executable,
                    str(REPO / TRAIN_SCRIPT),
                    "--mode",
                    mode,
                    "--config",
                    str(d.config),
                    "--code-root",
                    str(worktree),
                    "--out",
                    str(dst),
                    "--seed",
                    str(int(t.seed)),
                    "--epochs",
                    str(int(t.epochs)),
                    "--foci",
                    str(t.foci),
                    "--workers",
                    str(int(t.workers)),
                ]
                subprocess.run(cmd, cwd=worktree, env=env, check=True)
        finally:
            subprocess.run(
                ["git", "worktree", "remove", "--force", str(worktree)],
                cwd=REPO,
                check=False,
            )


# --------------------------------------------------------------------------
# A: groups, tables, medians, correlations
# --------------------------------------------------------------------------


def bin_labels(config: DictConfig) -> list[str]:
    e = list(config.hom.bin_edges)
    return [f"[{lo:g}, {hi:g})" for lo, hi in pairwise(e)] + ["1"]


def h_bins(config: DictConfig, lab: NDArray, same: NDArray) -> tuple[NDArray, NDArray]:
    """H and its bin (len(edges) - 1 = the h = 1 bin; -1 undefined)."""
    ok = lab >= int(config.hom.min_labelled)
    h = np.full(len(lab), np.nan)
    h[ok] = same[ok] / lab[ok]
    edges = np.asarray(config.hom.bin_edges, float)
    b = np.full(len(lab), -1, np.int8)
    b[ok] = np.searchsorted(edges, h[ok], side="right") - 1
    b[ok & (h == 1.0)] = len(edges) - 1
    assert (b[ok] >= 0).all() and (b[ok] <= len(edges) - 1).all()
    return h, b


def thresholds(config: DictConfig) -> tuple[pd.DataFrame, dict]:
    """The groups run's logged thresholds; the thesis model's recomputed from validation (check)."""
    tmp = out_dir(config, "cache", "groups_run")
    client = MlflowClient()
    for name in ("thresholds.csv", "checks.json", "deltas.csv"):
        if not (tmp / name).exists():
            client.download_artifacts(config.hom.groups_run, name, str(tmp))
    th = pd.read_csv(tmp / "thresholds.csv")
    th = th[th["configuration"].isin(list(config.hom.configurations))].reset_index(
        drop=True
    )
    assert len(th) == len(config.hom.configurations)
    # recompute shape_knn with the groups code from validation predictions made on this pod
    # (reported: re-predictions here differ slightly from the groups run's, as its test check notes)
    t_logged = float(th.set_index("configuration").loc["shape_knn", "threshold"])
    empty = tmp / "no_reference_thresholds.json"
    empty.write_text("{}")
    check_cfg = OmegaConf.merge(
        config,
        {
            "validation": {
                "source": {"shape_knn": str(config.hom.validation_check_source)},
                "inference_dir": str(config.hom.validation_check_inference_dir),
                "reference_names": {"shape_knn": "none"},
                "reference_thresholds": str(empty),
            }
        },
    )
    runs = configurations(config)
    recomputed, val_info = dg.thresholds(check_cfg, {"shape_knn": runs["shape_knn"]})
    t_new = float(recomputed["threshold"].iloc[0])
    info = {
        "source": f"thresholds.csv of run {config.hom.groups_run}",
        "shape_knn_logged": t_logged,
        "shape_knn_recomputed_here": t_new,
        "shape_knn_difference": t_new - t_logged,
        "validation": val_info,
    }
    return th, info


def build_groups(
    config: DictConfig, data: dict, ex: dict, hom: dict
) -> tuple[list[dict], dict]:
    y = data["y"]
    carc, ben = y == 1, y == 0
    labels = bin_labels(config)
    _, b1 = h_bins(config, hom["lab1"], hom["same1"])
    _, b2 = h_bins(config, hom["lab2"], hom["same2"])
    cls = ex["cls"]
    comp = {name: cls == int(v) for name, v in config.hom.compartments.items()}
    small = np.isin(ex["bin"], ex["small_bins"])
    other = carc & (ex["bin"] >= 0) & ~small
    groups = []

    def add(section: str, cls_name: str, base: NDArray, bins: NDArray) -> None:
        for j, lab in enumerate(labels):
            groups.append(
                {
                    "section": section,
                    "group": f"h {lab}",
                    "true_class": cls_name,
                    "mask": base & (bins == j),
                }
            )

    for tag, b in (("h", b1), ("h2", b2)):
        add(f"{tag}: carcinoma", "carcinoma", carc, b)
        add(f"{tag}: benign", "benign", ben, b)
        for name, m in comp.items():
            add(f"{tag}: benign, {name}", "benign", ben & m, b)
    add("h: carcinoma, small focus", "carcinoma", carc & small, b1)
    add("h: carcinoma, other focus", "carcinoma", other, b1)
    groups.append(
        {
            "section": "overall",
            "group": "all carcinoma",
            "true_class": "carcinoma",
            "mask": carc,
        }
    )
    groups.append(
        {
            "section": "overall",
            "group": "all benign",
            "true_class": "benign",
            "mask": ben,
        }
    )

    ref = json.loads(
        (Path(config.hom.out_dir) / "cache" / "groups_run" / "checks.json").read_text()
    )
    by_class = {
        str(int(k)): int(v)
        for k, v in zip(*np.unique(cls[ben], return_counts=True), strict=True)
    }
    assert by_class == ref["groups"]["benign_by_class"], (
        by_class,
        ref["groups"]["benign_by_class"],
    )
    checks = {
        "nuclei": len(y),
        "unlabelled_nuclei": 0,
        "h_undefined": int((b1 < 0).sum()),
        "h2_undefined": int((b2 < 0).sum()),
        "h_labelled_neighbours_min": int(hom["lab1"].min()),
        "h2_two_hop_nuclei_quantiles_5_50_95": [
            float(q) for q in np.quantile(hom["lab2"], [0.05, 0.5, 0.95])
        ],
        "benign_by_class_equals_groups_run": by_class,
        "carcinoma_small_focus": int((carc & small).sum()),
        "carcinoma_other_focus": int(other.sum()),
        "carcinoma_not_in_a_binned_focus": int((carc & (ex["bin"] < 0)).sum()),
    }
    return groups, checks


def check_overall(config: DictConfig, deltas: pd.DataFrame) -> dict:
    """The overall Δ of the primary pair equals the groups run's self_vs_knn (sign flipped)."""
    ref = pd.read_csv(Path(config.hom.out_dir) / "cache" / "groups_run" / "deltas.csv")
    ref = ref[(ref["pair"] == "self_vs_knn") & (ref["section"] == "overall")].set_index(
        "group"
    )
    mine = deltas[(deltas["pair"] == "knn_vs_self") & (deltas["section"] == "overall")]
    out = {}
    for r in mine.itertuples():
        g = ref.loc[r.group]
        assert abs(r.delta_pp + g.delta_pp) < 1e-9, (r.group, r.delta_pp, g.delta_pp)
        assert abs(r.ci_lo + g.ci_hi) < 1e-9 and abs(r.ci_hi + g.ci_lo) < 1e-9
        out[r.group] = {"delta_pp": r.delta_pp, "groups_run": -g.delta_pp}
    return out


def logit(p: NDArray, clip: float) -> NDArray:
    p = np.asarray(p, np.float64)
    with np.errstate(divide="ignore"):
        z = np.log(p) - np.log1p(-p)
    return np.clip(z, -clip, clip)


def logit_medians(
    config: DictConfig, data: dict, groups: list[dict], boot: dg.Bootstrap
) -> pd.DataFrame:
    """Median logit (seed-mean probability) per group and model; model − self-only, intervals.

    Point values exact; resample medians from per-slide histograms (bin width 2 clip / bins).
    """
    clip = float(config.hom.logit_clip)
    n_bins = int(config.hom.logit_bins)
    centers = np.linspace(-clip, clip, n_bins + 1)
    centers = (centers[:-1] + centers[1:]) / 2
    z = {n: logit(p, clip) for n, p in data["p_mean"].items()}
    zb = {
        n: np.clip(((v + clip) / (2 * clip) * n_bins).astype(np.int64), 0, n_bins - 1)
        for n, v in z.items()
    }
    rows = []
    for g in groups:
        if not g["section"].startswith(("h:", "h2:", "overall")):
            continue
        m = g["mask"]
        if not m.any():
            continue
        sl = boot.slide[m]
        reps, point = {}, {}
        for n in z:
            hist = (
                np.bincount(sl * n_bins + zb[n][m], minlength=boot.n_slides * n_bins)
                .reshape(boot.n_slides, n_bins)
                .astype(np.float32)
            )
            cum = np.cumsum(boot.w.astype(np.float32) @ hist, axis=1)
            half = cum[:, -1:] / 2
            reps[n] = centers[np.argmax(cum >= half, axis=1)]
            point[n] = float(np.median(z[n][m]))
        for n in z:
            row = {k: g[k] for k in ("section", "group", "true_class")}
            row |= {"model": n, "n": int(m.sum()), "median_logit": point[n]}
            row["ci_lo"], row["ci_hi"] = boot.ci(reps[n])
            if n != "self":
                row["diff_vs_self"] = point[n] - point["self"]
                row["diff_ci_lo"], row["diff_ci_hi"] = boot.ci(reps[n] - reps["self"])
            rows.append(row)
    return pd.DataFrame(rows)


def within_slide(
    config: DictConfig, data: dict, hom: dict, boot: dg.Bootstrap
) -> tuple[pd.DataFrame, dict]:
    """Per slide with ≥ 50 carcinoma nuclei: Spearman(h, logit) of its carcinoma nuclei; medians."""
    clip = float(config.hom.logit_clip)
    h, _ = h_bins(config, hom["lab1"], hom["same1"])
    y, slide = data["y"], data["slide"]
    carc = (y == 1) & np.isfinite(h)
    per = np.bincount(slide[carc], minlength=boot.n_slides)
    eligible = np.flatnonzero(per >= int(config.hom.min_carcinoma_per_slide))
    rho = {n: np.full(boot.n_slides, np.nan) for n in data["p_mean"]}
    for s in eligible:
        m = carc & (slide == s)
        if np.ptp(h[m]) == 0:
            continue  # constant h: undefined
        for n, p in data["p_mean"].items():
            rho[n][s] = spearmanr(h[m], logit(p[m], clip)).statistic
    ok = np.isfinite(rho["self"])
    rows = []
    reps_self = weighted_median(rho["self"][ok], boot.w[:, ok])
    for n, r in rho.items():
        reps = weighted_median(r[ok], boot.w[:, ok])
        row = {
            "model": n,
            "slides": int(ok.sum()),
            "median_rho": float(np.median(r[ok])),
        }
        row["ci_lo"], row["ci_hi"] = boot.ci(reps)
        if n != "self":
            d = r[ok] - rho["self"][ok]
            row["median_paired_diff_vs_self"] = float(np.median(d))
            dreps = weighted_median(d, boot.w[:, ok])
            row["paired_ci_lo"], row["paired_ci_hi"] = boot.ci(dreps)
            row["diff_of_medians_vs_self"] = row["median_rho"] - float(
                np.median(rho["self"][ok])
            )
            row["diff_ci_lo"], row["diff_ci_hi"] = boot.ci(reps - reps_self)
        rows.append(row)
    info = {
        "slides_with_50_carcinoma": len(eligible),
        "slides_constant_h": int(len(eligible) - ok.sum()),
    }
    return pd.DataFrame(rows), info


# --------------------------------------------------------------------------
# B: training crops weighted by each arm's loss
# --------------------------------------------------------------------------


def check_losses(config: DictConfig) -> dict:
    """The loss functions here are those of the arms' commits; the arms' configs use the losses."""
    import ast
    import hashlib

    def sources(rev: str) -> dict[str, str]:
        src = subprocess.run(
            ["git", "show", f"{rev}:nuclei_graph/meta_archs/nuclei.py"],
            cwd=REPO,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        tree = ast.parse(src)
        return {
            n.name: hashlib.sha256(ast.get_source_segment(src, n).encode()).hexdigest()
            for n in tree.body
            if isinstance(n, ast.FunctionDef) and n.name in LOSS_FUNCTIONS
        }

    head = sources("HEAD")
    for rev in ("8aabc982", "856c63be"):
        for name, h in sources(rev).items():
            assert head[name] == h, f"{name} differs at {rev}"
    arms = config.hom.train.arms
    for arm, path in config.hom.train.arm_configs.items():
        m = OmegaConf.load(path).model
        a = arms[arm]
        assert m.train_loss == a.loss, (arm, m.train_loss)
        if a.loss == "focus_weighted":
            assert float(m.focus_weight_power) == float(a.power)
        if a.loss == "floored_focus_weighted":
            assert (
                float(m.focus_weight_n0),
                float(m.focus_weight_exponent),
                float(m.focus_weight_cap),
            ) == (float(a.n0), float(a.exponent), float(a.cap))
            assert float(m.benign_epithelium_weight) == 1.0
    for name in ("control", "a1_focus_seeding"):
        m = OmegaConf.load(config.hom.train.drawings[name].config).model
        assert m.train_loss == "bce"
    return {k: v[:16] for k, v in head.items()}


def batch_weights(
    arm: DictConfig, t: NDArray, focus: NDArray, crop: NDArray
) -> NDArray:
    """Effective per-nucleus weight of one batch: d loss / d z at z = 0, divided by (½ − y)."""
    z = torch.zeros(len(t), dtype=torch.float64, requires_grad=True)
    tt = torch.as_tensor(t, dtype=torch.float64)
    if arm.loss == "bce":
        loss = torch.nn.BCEWithLogitsLoss()(z, tt)
    elif arm.loss == "focus_weighted":
        loss = losses.focus_weighted_bce(
            z, tt, torch.as_tensor(focus), float(arm.power)
        )
    elif arm.loss == "crop_balanced":
        c = torch.as_tensor(crop, dtype=torch.long)
        loss = losses.crop_balanced_bce(z, tt, c, int(c.max()) + 1)
    else:
        loss = losses.floored_focus_weighted_bce(
            z,
            tt,
            torch.as_tensor(focus),
            float(arm.n0),
            float(arm.exponent),
            float(arm.cap),
        )
    loss.backward()
    return (z.grad / (0.5 - tt)).numpy()


def train_weights(config: DictConfig) -> tuple[dict, dict]:
    """Per arm: h, target and weight of every supervised crop nucleus of its drawing."""
    t = config.hom.train
    base = Path(config.hom.out_dir) / "train"
    hz = dict(np.load(base / "control" / "homophily.npz"))
    slides_h = pd.read_parquet(base / "control" / "homophily_slides.parquet")[
        "slide_id"
    ]
    offsets = hz["offsets"]
    ok = hz["labelled"] >= int(config.hom.min_labelled)
    h_all = np.where(ok, hz["same"] / np.maximum(hz["labelled"], 1), np.nan)
    drawings, info = {}, {"h_undefined_training_nuclei": int((~ok).sum())}
    for name in t.drawings:
        d = dict(np.load(base / name / "crops.npz"))
        sl = pd.read_parquet(base / name / "slides.parquet")["slide_id"]
        assert sl.tolist() == slides_h.tolist(), f"{name}: training table differs"
        assert d["sup"].all(), "unsupervised nuclei in a crop"
        g = offsets[d["slide"]] + d["local"]
        assert np.array_equal(hz["target"][g], d["target"]), f"{name}: targets"
        d["h"], d["focus"] = h_all[g], hz["focus_nuclei"][g]
        drawings[name] = d
        info[f"{name}_crops"] = len(
            np.unique(
                d["epoch"].astype(np.int64) * 10**6 + d["batch"] * 100 + d["crop"]
            )
        )
        info[f"{name}_nuclei"] = len(g)
        info[f"{name}_crop_meta"] = json.loads((base / name / "crops.json").read_text())
    arms = {}
    for arm_name, arm in t.arms.items():
        d = drawings[arm.drawing]
        key = d["epoch"].astype(np.int64) * 100_000 + d["batch"]
        order = np.argsort(key, kind="stable")
        bounds = np.flatnonzero(np.diff(key[order])) + 1
        w = np.empty(len(key))
        for idx in tqdm(np.split(order, bounds), desc=arm_name):
            w[idx] = batch_weights(
                arm, d["target"][idx], d["focus"][idx], d["crop"][idx]
            )
        assert np.isfinite(w).all() and (w >= 0).all()
        arms[arm_name] = {"h": d["h"], "target": d["target"], "w": w}
    return arms, info


def weighted_summary(
    config: DictConfig, h: NDArray, w: NDArray, ref_mean: float | None
) -> dict:
    ok = np.isfinite(h)
    h, w = h[ok], w[ok] / w[ok].sum()
    edges = np.asarray(config.hom.bin_edges, float)
    b = np.searchsorted(edges, h, side="right") - 1
    b[h == 1.0] = len(edges) - 1
    shares = np.bincount(b, weights=w, minlength=len(edges))
    out = {
        f"share h {lab}": float(s)
        for lab, s in zip(bin_labels(config), shares, strict=True)
    }
    out["share h < 0.5"] = float(w[h < 0.5].sum())
    out["mean h"] = float((w * h).sum())
    if ref_mean is not None:
        out["mean h − test small foci"] = out["mean h"] - ref_mean
    return out


def recall_table(config: DictConfig) -> pd.DataFrame:
    """Δ small-focus recall at matched FPR vs control (test): Wave 1 (A1-A3) and Wave 2 (A4)."""
    client = MlflowClient()
    tmp = out_dir(config, "cache", "recall")
    runs = client.search_runs(
        ["37"], filter_string="tags.study = 'small_foci'", max_results=1000
    )
    (w1_run,) = [
        r.info.run_id
        for r in runs
        if r.info.run_id.startswith(config.hom.recall_runs.wave1_test)
    ]
    f = tmp / "results" / "bootstrap_vs_control.csv"
    if not f.exists():
        client.download_artifacts(w1_run, "results/bootstrap_vs_control.csv", str(tmp))
    w1t = pd.read_csv(f)
    w2t = pd.read_csv(config.hom.wave2_test_table)
    rows = [
        {
            "arm": "control",
            "delta_recall_small_mFPR": 0.0,
            "ci_lo": 0.0,
            "ci_hi": 0.0,
            "source": "reference",
        }
    ]
    for arm, table, run in (
        ("a1_focus_seeding", w1t, w1_run),
        ("a2_focus_weight", w1t, w1_run),
        ("a3_crop_balanced", w1t, w1_run),
        ("a4_floored_focus_weight", w2t, str(config.hom.recall_runs.wave2_test)),
    ):
        r = table[(table["metric"] == "recall_small_mFPR") & (table["model"] == arm)]
        assert len(r) == 1, (arm, len(r))
        r = r.iloc[0]
        rows.append(
            {
                "arm": arm,
                "delta_recall_small_mFPR": float(r["difference"]),
                "ci_lo": float(r["ci_lo"]),
                "ci_hi": float(r["ci_hi"]),
                "source": f"run {run[:8]}",
            }
        )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# analyze
# --------------------------------------------------------------------------


def fmt(v: float, lo: float, hi: float, d: int = 1, sign: bool = True) -> str:
    s = "+" if sign else ""
    return f"{v:{s}.{d}f} [{lo:{s}.{d}f}, {hi:{s}.{d}f}]"


def md(df: pd.DataFrame) -> str:
    head = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "|" + "---|" * len(df.columns)
    return "\n".join(
        [
            head,
            sep,
            *(
                "| " + " | ".join(map(str, r)) + " |"
                for r in df.itertuples(index=False)
            ),
        ]
    )


def report(
    config: DictConfig,
    deltas: pd.DataFrame,
    sizes: pd.DataFrame,
    medians: pd.DataFrame,
    rho: pd.DataFrame,
    b_dist: pd.DataFrame,
    recall: pd.DataFrame,
    checks: dict,
) -> str:
    lines = [
        "# Local homophily and small foci (POST HOC, EXPLORATORY)",
        "",
        str(config.hom.run_description),
        "",
        "## Checks",
        "",
        "```",
        json.dumps(checks, indent=1, default=str),
        "```",
    ]

    def delta_table(section: str, pairs: list[str]) -> str:
        d = deltas[deltas["section"] == section]
        out = sizes[sizes["section"] == section][["group", "n", "n_slides"]].set_index(
            "group"
        )
        for p in pairs:
            dp = d[d["pair"] == p].set_index("group")
            out[p] = [
                fmt(r.delta_pp, r.ci_lo, r.ci_hi)
                for r in dp.loc[out.index].itertuples()
            ]
        return md(out.reset_index())

    pairs = [p.name for p in config.pairs]
    sections = [
        ("A1. Recall Δ (pp) by h, carcinoma", "h: carcinoma"),
        ("A2. Specificity Δ (pp) by h, benign", "h: benign"),
        *[
            (f"A2. Specificity Δ (pp) by h, benign nuclei, {c}", f"h: benign, {c}")
            for c in config.hom.compartments
        ],
        (
            "A5. Recall Δ (pp) by h, carcinoma of small foci (< 0.003 mm²)",
            "h: carcinoma, small focus",
        ),
        (
            "A5. Recall Δ (pp) by h, carcinoma of other foci (≥ 0.003 mm², ≥ 5 nuclei)",
            "h: carcinoma, other focus",
        ),
        ("Overall (reproduces the groups run)", "overall"),
    ]
    for title, section in sections:
        lines += ["", f"## {title}", "", delta_table(section, pairs)]
    lines += ["", "## A3. Median logit by h and class (seed-mean probability)", ""]
    m = medians[medians["section"].isin(["h: carcinoma", "h: benign"])]
    tab = m.pivot_table(
        index=["section", "group"], columns="model", values="median_logit", sort=False
    )
    diff = (
        m[m["model"] != "self"]
        .assign(
            d=lambda x: [
                fmt(a, b, c, 2)
                for a, b, c in zip(
                    x.diff_vs_self, x.diff_ci_lo, x.diff_ci_hi, strict=True
                )
            ]
        )
        .pivot_table(
            index=["section", "group"],
            columns="model",
            values="d",
            aggfunc="first",
            sort=False,
        )
    )
    diff.columns = [f"Δ {c} − self" for c in diff.columns]
    lines.append(md(pd.concat([tab.round(2), diff], axis=1).reset_index()))
    lines += [
        "",
        "## A4. Within-slide Spearman(h, logit), carcinoma nuclei, slides with ≥ 50",
        "",
    ]
    lines.append(md(rho.round(3)))
    lines += ["", "## A7. Two-hop homophily h^(2) (compact)", ""]
    rows = []
    for section in (
        "h2: carcinoma",
        "h2: benign",
        *[f"h2: benign, {c}" for c in config.hom.compartments],
    ):
        d = deltas[deltas["section"] == section]
        for g in d["group"].unique():
            r = {"section": section, "group": g}
            for p in pairs:
                x = d[(d["group"] == g) & (d["pair"] == p)].iloc[0]
                r["n"] = int(x.n)
                r[p] = fmt(x.delta_pp, x.ci_lo, x.ci_hi)
            mm = medians[
                (medians["section"] == section) & (medians["group"] == g)
            ].set_index("model")
            if len(mm):
                r["median logit self / k-NN"] = (
                    f"{mm.loc['self', 'median_logit']:.2f} / {mm.loc['knn', 'median_logit']:.2f}"
                )
                k = mm.loc["knn"]
                r["Δ median logit k-NN − self"] = fmt(
                    k.diff_vs_self, k.diff_ci_lo, k.diff_ci_hi, 2
                )
            rows.append(r)
    lines.append(md(pd.DataFrame(rows)))
    lines += [
        "",
        "## B. Homophily of the training nuclei, weighted by each arm's loss",
        "",
        (
            "Shares and means of h with each nucleus weighted by the arm's effective loss weight"
            " (weights of the class summing to 1); test rows unweighted. Δ small-focus recall at"
            " matched FPR vs control (Appendix E.4, test, pp, 95% interval) from the runs named."
            " A table only: no regression, no causal claim."
        ),
        "",
        "### Carcinoma nuclei",
        "",
    ]
    share_cols = [c for c in b_dist.columns if c.startswith(("share", "mean"))]
    carc = b_dist[b_dist["class"] == "carcinoma"].set_index("distribution")[share_cols]
    carc = carc.round(3)
    rec = recall.set_index("arm")
    carc["Δ small-focus recall, mFPR (pp)"] = [
        fmt(
            100 * rec.loc[n, "delta_recall_small_mFPR"],
            100 * rec.loc[n, "ci_lo"],
            100 * rec.loc[n, "ci_hi"],
        )
        if n in rec.index and n != "control"
        else ("reference" if n == "control" else "")
        for n in carc.index
    ]
    carc["source"] = [
        rec.loc[n, "source"] if n in rec.index else "" for n in carc.index
    ]
    lines.append(md(carc.reset_index()))
    ben = b_dist[b_dist["class"] == "benign"].set_index("distribution")
    ben = ben[[c for c in share_cols if "test small foci" not in c]].round(3)
    lines += ["", "### Benign nuclei (control only)", "", md(ben.reset_index())]
    return "\n".join(lines) + "\n"


def stage_analyze(config: DictConfig) -> None:
    out = out_dir(config, "results")
    th, th_info = thresholds(config)
    th.to_csv(out / "thresholds.csv", index=False)
    data, ex = test_data(config)
    hom = dict(np.load(Path(config.hom.out_dir) / "cache" / "homophily_test.npz"))
    groups, group_checks = build_groups(config, data, ex, hom)
    sizes, metrics, deltas = dg.tables(config, data, groups, th)
    overall = check_overall(config, deltas)
    boot = dg.Bootstrap(config, data["slide"], len(data["slides"]))
    medians = logit_medians(config, data, groups, boot)
    rho, rho_info = within_slide(config, data, hom, boot)
    for name, df in (
        ("groups.csv", sizes),
        ("metrics.csv", metrics),
        ("deltas.csv", deltas),
        ("logit_medians.csv", medians),
        ("within_slide_spearman.csv", rho),
    ):
        df.to_csv(out / name, index=False)

    # B
    loss_hashes = check_losses(config)
    arms, train_info = train_weights(config)
    y = data["y"]
    h_test, _ = h_bins(config, hom["lab1"], hom["same1"])
    small = (y == 1) & np.isin(ex["bin"], ex["small_bins"])
    ref_small = float(np.nanmean(h_test[small]))
    rows, ecdf = [], {}
    tests = {
        "test: small-focus carcinoma": (h_test[small], "carcinoma"),
        "test: all carcinoma": (h_test[y == 1], "carcinoma"),
        "test: all benign": (h_test[y == 0], "benign"),
    }
    for name, (hv, cls) in tests.items():
        rows.append(
            {
                "distribution": name,
                "class": cls,
                **weighted_summary(
                    config,
                    hv,
                    np.ones(len(hv)),
                    ref_small if cls == "carcinoma" else None,
                ),
            }
        )
        ecdf[name] = (hv, np.ones(len(hv)))
    for arm_name, a in arms.items():
        for cls, tv in (("carcinoma", 1), ("benign", 0)):
            if cls == "benign" and arm_name != "control":
                continue
            m = a["target"] == tv
            rows.append(
                {
                    "distribution": arm_name,
                    "class": cls,
                    **weighted_summary(
                        config,
                        a["h"][m],
                        a["w"][m],
                        ref_small if cls == "carcinoma" else None,
                    ),
                }
            )
            ecdf[f"{arm_name} ({cls})"] = (a["h"][m], a["w"][m])
    b_dist = pd.DataFrame(rows)
    recall = recall_table(config)
    b_table = (
        b_dist[b_dist["class"] == "carcinoma"]
        .merge(recall, left_on="distribution", right_on="arm", how="left")
        .drop(columns="arm")
    )
    b_dist.to_csv(out / "train_homophily_distributions.csv", index=False)
    b_table.to_csv(out / "train_homophily_vs_small_focus_recall.csv", index=False)
    recall.to_csv(out / "small_focus_recall_mfpr.csv", index=False)
    ec_rows = []
    for name, (hv, w) in ecdf.items():
        ok = np.isfinite(hv)
        s = (
            pd.Series(w[ok] / w[ok].sum())
            .groupby(np.round(hv[ok], 6))
            .sum()
            .sort_index()
        )
        ec_rows += [
            {"distribution": name, "h": float(k), "weight": float(v), "ecdf": float(c)}
            for k, v, c in zip(
                s.index, s.to_numpy(), s.cumsum().to_numpy(), strict=True
            )
        ]
    pd.DataFrame(ec_rows).to_csv(out / "train_homophily_ecdf.csv", index=False)

    checks = {
        "thresholds": th_info,
        "groups": group_checks,
        "overall_reproduces_groups_run": overall,
        "within_slide": rho_info,
        "loss_function_sha256_16": loss_hashes,
        "training": train_info,
        "test_small_focus_mean_h": ref_small,
    }
    (out / "checks.json").write_text(json.dumps(checks, indent=1, default=str))
    (out / "report.md").write_text(
        report(config, deltas, sizes, medians, rho, b_dist, recall, checks)
    )

    from visualization.homophily_figure import figure_a, figure_b

    figure_a(config.hom.style_dir, deltas, out / "figures", bin_labels(config))
    figure_b(
        config.hom.style_dir,
        pd.read_csv(out / "train_homophily_ecdf.csv"),
        out / "figures",
    )

    allowed = {
        config.hom.groups_run,
        str(config.hom.recall_runs.wave2_test),
        config.hom.groups_commit[:40],
    }
    for f in out.rglob("*"):
        if f.suffix in {".csv", ".json", ".md"}:
            bad = (
                set(HEX32.findall(f.read_text()))
                - allowed
                - {r for v in configurations(config).values() for r in v}
            )
            assert not bad, f"{f}: unexpected 32-hex tokens"
    print((out / "report.md").read_text())
    if not bool(config.hom.get("log_mlflow", True)):
        return
    with mlflow.start_run(
        experiment_id="37",
        run_name=str(config.hom.run_name),
        tags={
            "study": "homophily_groups",
            "post_hoc": "true",
            "role": "post_hoc_exploratory",
            "groups_run": str(config.hom.groups_run),
            "mlflow.note.content": str(config.hom.run_description),
            **git_info(*CODE),
        },
    ) as run:
        mlflow.log_params(
            {
                "post_hoc": True,
                "k": int(config.hom.k),
                "min_labelled": int(config.hom.min_labelled),
                "pairs": ",".join(p.name for p in config.pairs),
                "bootstrap_seed": 20261108,
                "train_seed": int(config.hom.train.seed),
                "train_epochs": int(config.hom.train.epochs),
                "groups_run": str(config.hom.groups_run),
                "groups_commit": str(config.hom.groups_commit)[:8],
            }
        )
        mlflow.log_artifacts(str(out), "results")
        for f in CODE:
            mlflow.log_artifact(str(REPO / f), "code")
        print(f"MLflow run {run.info.run_id}")


STAGES = {
    "export": stage_export,
    "test_h": stage_test_h,
    "train_crops": stage_train_crops,
    "analyze": stage_analyze,
}


@with_cli_args(["+postprocessing=homophily_groups"])
@hydra.main(config_path="../configs", config_name="postprocessing", version_base=None)
def main(config: DictConfig) -> None:
    OmegaConf.resolve(config)
    mlflow.set_tracking_uri(config.mlflow_tracking_uri)
    for stage in config.stages:
        print(f"== {stage}")
        STAGES[stage](config)


if __name__ == "__main__":
    main()
