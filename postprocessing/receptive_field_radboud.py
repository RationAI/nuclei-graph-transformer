"""Receptive field of the proposed model around small carcinoma foci (PANDA Radboud test, post hoc).

Exploratory, not pre-registered: inference only. The proposed model is ``existing_models.main``
of small_foci_radboud (shape, k-NN, rotated values; three seeds), run with the code of its
evaluation runs (``rf.commit``). Foci, focus-size bins and labels are exactly those of
``postprocessing.small_foci_radboud`` (its ``load_split`` / ``eval_index`` on the test geometry of
Wave 2, which reproduces Wave 1's test counts).

Stages:
    regions: small foci (< 0.003 mm²), large foci (1-3 mm²) and benign-epithelium controls on the
        negative slides; per region its nuclei, the benign nuclei within 50 um and the crop seed
        (the region nucleus nearest the region's centroid). Also the nuclei centroids (um).
    predict: per region and crop size, the logits of the region's nuclei and of the nearby benign
        nuclei inside a crop grown with the training procedure; the whole-slide logits of every
        nucleus (``receptive_field_inference_at_commit.py``, sharded on the GPU).
    radius: per carcinoma nucleus the carcinoma share (by label) within each radius and on the
        slide, itself excluded.
    probe: attention distances per layer and input gradients by distance (2,000 nuclei per group).
    analyze: the tables, seed means with 95% intervals over the canonical slide resamples of
        Radboud test; one MLflow run (experiment 37) marked post hoc.

No slide ids leave the work folder: results hold slide counts, region counts and statistics only.
"""

import hashlib
import json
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
import yaml
from mlflow.tracking import MlflowClient
from numpy.typing import NDArray
from omegaconf import DictConfig, OmegaConf
from rationai.mlkit import with_cli_args
from scipy.spatial import cKDTree
from scipy.stats import rankdata
from tqdm import tqdm

import postprocessing.small_foci_radboud as w1
from nuclei_graph.data.foci import nucleus_keys
from postprocessing.tile.bootstrap_pixel_vs_nuclei import git_info


REPO = Path(__file__).parents[1]
INFERENCE = "postprocessing/receptive_field_inference_at_commit.py"
CODE = (
    "postprocessing/receptive_field_radboud.py",
    INFERENCE,
    "configs/postprocessing/receptive_field_radboud.yaml",
    "postprocessing/small_foci_radboud.py",
    "configs/postprocessing/small_foci_radboud.yaml",
    "configs/postprocessing/small_foci_w2_radboud.yaml",
)
GROUPS = ("small_focus", "large_focus", "benign_control")


def rf_dir(config: DictConfig, name: str) -> Path:
    path = Path(config.rf[name])
    path.mkdir(parents=True, exist_ok=True)
    return path


def test_data(config: DictConfig) -> tuple[dict, dict]:
    data = w1.load_split(config, "test")
    ix = w1.eval_index(config, data)
    return data, ix


def focus_area(data: dict) -> NDArray[np.float64]:
    """Closed area (mm²) of each carcinoma nucleus's focus (NaN for the other nuclei)."""
    f = data["foci"]
    area = pd.Series(
        f["area_mm2"].to_numpy(),
        index=f["slide"].to_numpy().astype(np.int64) * 10_000_000
        + f["focus"].to_numpy(),
    )
    out = np.full(len(data["y"]), np.nan)
    car = np.flatnonzero(data["y"] == 1)
    gid = data["slide"][car].astype(np.int64) * 10_000_000 + data["focus"][car]
    out[car] = area.reindex(gid).to_numpy()
    assert np.isfinite(out[car]).all()
    return out


def centroids(config: DictConfig, data: dict) -> NDArray[np.float64]:
    """Nucleus centroids (um, slide-table mpp) in split order (slide, key); cached."""
    path = rf_dir(config, "tmp_dir") / "centroids_test.npy"
    if path.exists():
        xy = np.load(path)
        assert len(xy) == len(data["key"])
        return xy
    starts = np.r_[0, np.cumsum(np.bincount(data["slide"]))]
    xy = np.empty((len(data["key"]), 2))
    for s, row in enumerate(
        tqdm(data["slides"].itertuples(), total=len(data["slides"]), desc="centroids")
    ):
        nuc = pd.read_parquet(row.slide_nuclei_path, columns=["id", "centroid"])
        keys = nucleus_keys(nuc["id"].to_numpy())
        order = np.argsort(keys, kind="stable")
        lo, hi = int(starts[s]), int(starts[s + 1])
        assert np.array_equal(keys[order], data["key"][lo:hi]), f"slide {s}: nuclei"
        c = np.stack(nuc["centroid"].to_numpy()[order]).astype(np.float64)
        xy[lo:hi] = c * np.array([float(row.mpp_x), float(row.mpp_y)])
    np.save(path, xy)
    return xy


# --------------------------------------------------------------------------
# regions
# --------------------------------------------------------------------------


def check_training(config: DictConfig) -> dict:
    """The proposed model's training crop range, alpha and k from its training runs' configs."""
    client = MlflowClient()
    tmp = rf_dir(config, "tmp_dir") / "training_configs"
    out = {}
    for run in config.existing_models[config.rf.model].training_runs:
        (tmp / run).mkdir(parents=True, exist_ok=True)
        cfg = yaml.safe_load(
            Path(
                client.download_artifacts(
                    run, "configs/config-resolved.yaml", str(tmp / run)
                )
            ).read_text()
        )
        d = cfg["data"]
        got = (
            [int(d["dataset"]["crop_size_min"]), int(d["dataset"]["crop_size_max"])],
            float(d["dataset"]["alpha"]),
            int(d["k"]),
        )
        assert got == (
            list(config.rf.training_crop_range),
            float(config.rf.alpha),
            24,
        ), f"{run[:8]}: {got}"
        out[run[:8]] = got
    return out


def stage_regions(config: DictConfig) -> None:
    rf = config.rf
    training = check_training(config)
    data, ix = test_data(config)
    xy = centroids(config, data)
    y, slide = data["y"], data["slide"]
    starts = np.r_[0, np.cumsum(np.bincount(slide, minlength=len(data["slides"])))]
    area = focus_area(data)
    near_um = float(rf.near_benign_um)

    regions, interest = [], []
    trees: dict[int, cKDTree] = {}

    def tree(s: int) -> cKDTree:
        if s not in trees:
            trees.clear()
            trees[s] = cKDTree(xy[starts[s] : starts[s + 1]])
        return trees[s]

    def add(group: str, members: NDArray, a: float) -> None:
        s = int(slide[members[0]])
        c = xy[members].mean(0)
        seed = members[np.argmin(np.linalg.norm(xy[members] - c, axis=1))]
        r = len(regions)
        regions.append(
            {
                "region": r,
                "group": group,
                "row": s,
                "n_nuclei": len(members),
                "area_mm2": a,
                "seed_key": data["key"][seed],
            }
        )
        near = np.empty(0, np.int64)
        if group != "benign_control":
            lo = int(starts[s])
            hits = tree(s).query_ball_point(xy[members], near_um)
            near = lo + np.unique(np.concatenate([np.asarray(h, int) for h in hits]))
            near = near[y[near] == 0]
        interest.append(
            pd.DataFrame(
                {
                    "region": r,
                    "key": data["key"][np.r_[members, near]],
                    "role": np.r_[np.zeros(len(members)), np.ones(len(near))].astype(
                        np.int8
                    ),
                }
            )
        )

    small_sizes = []
    for group, sel in (
        ("small_focus", np.isin(ix["bin"], ix["small_bins"])),
        ("large_focus", ix["bin"] == ix["large_bin"]),
    ):
        idx = np.flatnonzero(sel)
        gid = slide[idx].astype(np.int64) * 10_000_000 + data["focus"][idx]
        order = np.argsort(gid, kind="stable")
        idx, gid = idx[order], gid[order]
        cuts = np.flatnonzero(np.diff(gid)) + 1
        for members in tqdm(np.split(idx, cuts), desc=group):
            assert (y[members] == 1).all() and len(members) >= 5
            add(group, members, float(area[members[0]]))
            if group == "small_focus":
                small_sizes.append(len(members))

    # controls: as many as small foci, spread evenly over the negative slides with benign epithelium
    c = rf.control
    rng = np.random.default_rng(int(c.seed))
    negative = ~data["slides"]["is_carcinoma"].to_numpy(bool)
    benign = {
        s: np.flatnonzero(data["cls"][starts[s] : starts[s + 1]] == int(c.benign_class))
        + int(starts[s])
        for s in np.flatnonzero(negative)
    }
    eligible = np.array(
        sorted(s for s, b in benign.items() if len(b) >= int(c.min_slide_nuclei))
    )
    assert all((y[b] == 0).all() for b in benign.values())
    n_controls = len(small_sizes)
    slides_c = rng.permutation(eligible)[np.arange(n_controls) % len(eligible)]
    sizes_c = np.asarray(small_sizes)[rng.permutation(n_controls)]
    centres = {s: rng.permutation(benign[s]) for s in eligible}
    used = dict.fromkeys(eligible.tolist(), 0)
    for s, m in tqdm(
        zip(slides_c, sizes_c, strict=True), total=n_controls, desc="controls"
    ):
        b = benign[s]
        centre = centres[s][used[s] % len(b)]
        used[s] += 1
        _, nn = cKDTree(xy[b]).query(xy[centre], k=min(int(m), len(b)))
        add("benign_control", b[np.atleast_1d(nn)], float("nan"))

    out = rf_dir(config, "regions_dir")
    reg = pd.DataFrame(regions)
    reg.to_parquet(out / "regions.parquet", index=False)
    pd.concat(interest, ignore_index=True).to_parquet(
        out / "interest.parquet", index=False
    )
    counts = {
        "training_runs": training,
        "regions": reg["group"].value_counts().to_dict(),
        "negative_slides": int(negative.sum()),
        "control_slides": len(eligible),
        "max_controls_per_slide": int(max(used.values())),
        "control_centres_reused": int(
            sum(max(0, used[s] - len(benign[s])) for s in eligible)
        ),
    }
    (out / "regions.json").write_text(json.dumps(counts, indent=1))
    print(json.dumps(counts, indent=1))


# --------------------------------------------------------------------------
# predict / probe: subprocesses with the evaluation commit's code
# --------------------------------------------------------------------------


def model_runs(config: DictConfig) -> list[dict]:
    m = config.existing_models[config.rf.model]
    root = Path(config.rf.checkpoints_dir)
    runs = []
    for train, ev, commit in zip(
        m.training_runs, m.eval_runs, m.eval_commits, strict=True
    ):
        assert str(commit)[:8] == str(config.rf.commit)
        cfg = yaml.safe_load(
            (root / ev / "configs" / "config-resolved.yaml").read_text()
        )
        assert cfg["mlflow_parent_run_id"] == train, f"{ev[:8]}: not of {train[:8]}"
        runs.append(
            {
                "checkpoint": str(root / ev / "checkpoint.ckpt"),
                "config": str(root / ev / "config.yaml"),
            }
        )
    return runs


def run_job(config: DictConfig, job: dict, name: str) -> None:
    tmp = rf_dir(config, "tmp_dir")
    path = tmp / f"{name}_job.json"
    path.write_text(json.dumps(job))
    commit = str(config.rf.commit)
    worktree = tmp / f"code_{commit}"
    if not worktree.exists():
        subprocess.run(
            ["git", "worktree", "add", "--detach", str(worktree), commit],
            cwd=REPO,
            check=True,
            capture_output=True,
        )
    n = int(config.rf.shards)
    threads = str(int(config.rf.threads_per_shard))
    env = {
        **os.environ,
        "PYTHONPATH": str(worktree),
        **dict.fromkeys(
            ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"), threads
        ),
        "TORCHINDUCTOR_COMPILE_THREADS": "1",
    }
    try:
        procs = []
        for shard in range(n):
            log = open(tmp / f"{name}_{shard}.log", "w")  # noqa: SIM115
            procs.append(
                subprocess.Popen(
                    [
                        sys.executable,
                        str(REPO / INFERENCE),
                        "--job",
                        str(path),
                        "--code-root",
                        str(worktree),
                        "--shard",
                        str(shard),
                        "--n-shards",
                        str(n),
                    ],
                    cwd=worktree,
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
            )
        codes = [p.wait() for p in procs]
        assert codes == [0] * n, f"{name}: exit codes {codes}"
    finally:
        subprocess.run(
            ["git", "worktree", "remove", "--force", str(worktree)],
            cwd=REPO,
            check=False,
        )


def job_slides(config: DictConfig, data: dict, rows: NDArray) -> str:
    slides = data["slides"].iloc[rows].copy()
    slides.insert(0, "row", rows.astype(np.int16))
    # largest slides first: the shards share the work evenly
    n = np.bincount(data["slide"])[rows]
    slides = slides.iloc[np.argsort(-n, kind="stable")]
    path = rf_dir(config, "tmp_dir") / f"slides_{len(rows)}.parquet"
    slides.to_parquet(path, index=False)
    return str(path)


def stage_predict(config: DictConfig) -> None:
    rf = config.rf
    out = rf_dir(config, "predictions_dir")
    assert not any(out.glob("*.parquet")), f"{out}: predictions exist"
    data = w1.load_split(config, "test")
    reg_dir = Path(rf.regions_dir)
    regions = pd.read_parquet(reg_dir / "regions.parquet")
    rows = np.unique(regions["row"].to_numpy())
    job = {
        "mode": "crops",
        "slides": job_slides(config, data, rows),
        "regions": str(reg_dir / "regions.parquet"),
        "interest": str(reg_dir / "interest.parquet"),
        "sizes": [int(n) for n in rf.crop_sizes],
        "alpha": float(rf.alpha),
        "runs": model_runs(config),
        "device": str(config.inference.device),
        "out_dir": str(out),
    }
    run_job(config, job, "predict")


def stage_probe(config: DictConfig) -> None:
    rf, p = config.rf, config.rf.probe
    out = rf_dir(config, "probe_dir")
    assert not any(out.glob("*.parquet")), f"{out}: probe results exist"
    data, ix = test_data(config)
    y, cls = data["y"], data["cls"]
    negative_nuclei = ix["negative_slide_nuclei"]
    pools = {
        "small_focus": np.isin(ix["bin"], ix["small_bins"]),
        "large_focus": ix["bin"] == ix["large_bin"],
        "benign_epithelium": negative_nuclei
        & (y == 0)
        & (cls == int(rf.control.benign_class)),
        "stroma": negative_nuclei & (y == 0) & (cls == int(p.stroma_class)),
    }
    assert list(pools) == list(p.groups)
    rng = np.random.default_rng(int(p.seed))
    parts = []
    for g, sel in pools.items():
        pick = np.sort(rng.choice(np.flatnonzero(sel), int(p.per_group), replace=False))
        parts.append(
            pd.DataFrame(
                {
                    "row": data["slide"][pick].astype(np.int16),
                    "key": data["key"][pick],
                    "group": g,
                }
            )
        )
    sample = pd.concat(parts, ignore_index=True).sort_values(["row", "key"])
    assert not sample.duplicated(["row", "key"]).any()
    path = rf_dir(config, "tmp_dir") / "probe_sample.parquet"
    sample.to_parquet(path, index=False)
    job = {
        "mode": "probe",
        "slides": job_slides(config, data, np.unique(sample["row"].to_numpy())),
        "sample": str(path),
        "distance_bins_um": [float(b) for b in p.distance_bins_um],
        "quantile": float(p.quantile),
        "alpha": float(rf.alpha),
        "runs": model_runs(config),
        "device": str(config.inference.device),
        "out_dir": str(out),
    }
    run_job(config, job, "probe")


# --------------------------------------------------------------------------
# radius: carcinoma share within r
# --------------------------------------------------------------------------


def stage_radius(config: DictConfig) -> None:
    """Per carcinoma nucleus: carcinoma share among the other nuclei within each radius (exact)."""
    data, _ = test_data(config)
    xy = centroids(config, data)
    y, slide = data["y"], data["slide"]
    radii = torch.as_tensor(np.asarray(config.rf.radii_um, float), device="cuda")
    starts = np.r_[0, np.cumsum(np.bincount(slide, minlength=len(data["slides"])))]
    car_all = np.flatnonzero(y == 1)
    n_r = len(radii)
    share = np.full((len(car_all), n_r + 1), np.nan, np.float32)
    others = np.zeros((len(car_all), n_r), np.int32)
    k = 0
    for s in tqdm(range(len(data["slides"])), desc="radius"):
        lo, hi = int(starts[s]), int(starts[s + 1])
        car = np.flatnonzero(y[lo:hi] == 1)
        if not len(car):
            continue
        pts = torch.as_tensor(xy[lo:hi], device="cuda")
        lab = torch.as_tensor(y[lo:hi] == 1, device="cuda")
        for c0 in range(0, len(car), 2048):
            q = car[c0 : c0 + 2048]
            d = torch.cdist(pts[q], pts)  # (q, n) float64
            n_in = torch.stack([(d <= r).sum(1) for r in radii], 1).double() - 1
            c_in = torch.stack([((d <= r) & lab).sum(1) for r in radii], 1).double() - 1
            # itself excluded (d = 0, a carcinoma nucleus)
            sh = torch.where(n_in > 0, c_in / n_in.clamp(min=1), torch.nan)
            share[k : k + len(q), :n_r] = sh.float().cpu().numpy()
            others[k : k + len(q)] = n_in.int().cpu().numpy()
            k += len(q)
        n_s, c_s = hi - lo, len(car)
        share[k - len(car) : k, n_r] = (c_s - 1) / max(n_s - 1, 1)
    assert k == len(car_all)
    out = rf_dir(config, "tmp_dir")
    np.save(out / "radius_share.npy", share)
    np.save(out / "radius_others.npy", others)


# --------------------------------------------------------------------------
# analyze
# --------------------------------------------------------------------------


def resample_weights(config: DictConfig, data: dict, ix: dict) -> NDArray[np.float64]:
    r = np.load(config.rf.bootstrap_resamples)
    assert int(r["seed"]) == int(config.bootstrap.resamples_seed) == 20261108
    assert list(r["slide_ids"]) == data["slides"]["slide_id"].tolist(), (
        "resample slides"
    )
    assert np.array_equal(r["positive"], ix["positive_slides"]), "resample strata"
    return r["multiplicities"].astype(np.float64)


def ci(reps: NDArray, level: float) -> tuple[float, float]:
    a = (1 - level) / 2
    lo, hi = np.nanquantile(reps, [a, 1 - a])
    return float(lo), float(hi)


def thresholds(config: DictConfig) -> list[float]:
    name = str(config.rf.model)
    t = json.loads(Path(config.rf.thresholds).read_text())[name]
    t_check = json.loads(Path(config.rf.thresholds_check).read_text())[name]
    assert np.allclose(t, t_check, atol=1e-6) and len(t) == 3, (t, t_check)
    return [float(v) for v in t]


def load_predictions(
    config: DictConfig,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    d = Path(config.rf.predictions_dir)
    n = int(config.rf.shards)
    read = lambda what: pd.concat(
        [pd.read_parquet(d / f"{what}_{s}.parquet") for s in range(n)],
        ignore_index=True,
    )
    return read("whole"), read("crops"), read("crop_meta")


def check_whole(
    config: DictConfig, data: dict, whole: pd.DataFrame
) -> tuple[dict, list[NDArray]]:
    """The job's whole-slide logits against the stored test predictions (same nuclei)."""
    whole = whole.rename(columns={"row": "slide"})
    stored = w1.existing_scores(config, str(config.rf.model), data)
    pos = pd.MultiIndex.from_arrays([data["slide"], data["key"]])
    where = pos.get_indexer(pd.MultiIndex.from_arrays([whole["slide"], whole["key"]]))
    assert (where >= 0).all()
    out = {"nuclei_compared": len(where)}
    for m in range(3):
        z = whole[f"logit_{m}"].to_numpy(np.float64)
        p_new = 1 / (1 + np.exp(-z))
        p_old = 1 / (1 + np.exp(-stored[m][where].astype(np.float64)))
        ok = np.abs(z) < 12  # the stored logits come from float32 probabilities
        dz = np.abs(z[ok] - stored[m][where][ok])
        out[f"seed{m}_max_abs_dp"] = float(np.abs(p_new - p_old).max())
        out[f"seed{m}_abs_dlogit_q50_q99_q999_max"] = [
            float(v) for v in np.quantile(dz, [0.5, 0.99, 0.999, 1.0])
        ]
        out[f"seed{m}_share_abs_dlogit_above_0.1_0.5"] = [
            float((dz > 0.1).mean()),
            float((dz > 0.5).mean()),
        ]
    return out, stored


def region_stats(
    regions: pd.DataFrame,
    interest: pd.DataFrame,
    whole: pd.DataFrame,
    crops: pd.DataFrame,
    ts: list[float],
) -> pd.DataFrame:
    """Per region, size, role and seed: medians (crop, whole slide, paired), recall counts, n."""
    reg_row = regions.set_index("region")["row"]
    crops = crops.merge(interest, on=["region", "key"], how="left", validate="m:1")
    assert crops["role"].notna().all()
    crops["row"] = reg_row.reindex(crops["region"]).to_numpy()
    w = whole.set_index(["row", "key"])
    idx = w.index.get_indexer(pd.MultiIndex.from_arrays([crops["row"], crops["key"]]))
    assert (idx >= 0).all()
    cols = {}
    for m in range(3):
        c = crops[f"logit_{m}"].to_numpy()
        ws = w[f"logit_{m}"].to_numpy()[idx]
        cols[f"crop_{m}"] = c
        cols[f"ws_{m}"] = ws
        cols[f"diff_{m}"] = c - ws
        cols[f"hit_crop_{m}"] = (c >= ts[m]).astype(np.float64)
        cols[f"hit_ws_{m}"] = (ws >= ts[m]).astype(np.float64)
    df = pd.DataFrame(
        {
            "region": crops["region"],
            "size": crops["size"],
            "role": crops["role"],
            **cols,
        }
    )
    g = df.groupby(["region", "size", "role"])
    med = g[[c for c in cols if not c.startswith("hit")]].median()
    med.columns = [f"med_{c}" for c in med.columns]
    hits = g[[c for c in cols if c.startswith("hit")]].sum()
    out = pd.concat([med, hits, g.size().rename("n")], axis=1).reset_index()
    return out


def weighted_ratio(num: NDArray, den: NDArray, weights: NDArray) -> NDArray:
    return (weights @ num) / (weights @ den)


def crop_table(
    config: DictConfig,
    regions: pd.DataFrame,
    stats: pd.DataFrame,
    meta: pd.DataFrame,
    weights: NDArray,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    level = float(config.rf.ci_level)
    lo_train = int(config.rf.training_crop_range[0])
    rows, seed_rows = [], []
    reg = regions.set_index("region")
    for group in GROUPS:
        ids = reg.index[reg["group"] == group]
        for size in config.rf.crop_sizes:
            mt = meta[(meta["size"] == size) & meta["region"].isin(ids)]
            row = {
                "group": group,
                "N": int(size),
                "below_training_range": bool(size < lo_train),
                "regions": len(ids),
                "crop_n_median": float(mt["crop_n"].median()),
                "crops_whole_slide": float((mt["crop_n"] == mt["slide_n"]).mean()),
                "crop_radius_um_median": float(mt["radius_um"].median()),
            }
            for role, tag in ((0, "region"), (1, "near_benign")):
                if group == "benign_control" and role == 1:
                    continue
                st = stats[(stats["size"] == size) & (stats["role"] == role)]
                st = st[st["region"].isin(ids)]
                w = weights[:, reg.loc[st["region"], "row"].to_numpy()]
                row[f"{tag}_regions_with_nuclei"] = len(st)
                for what in ("crop", "ws", "diff"):
                    point, reps = [], []
                    for m in range(3):
                        v = st[f"med_{what}_{m}"].to_numpy()
                        point.append(float(np.median(v)))
                        reps.append(w1.weighted_median(v, w))
                        seed_rows.append(
                            {
                                "group": group,
                                "N": int(size),
                                "stat": f"{tag}_median_{what}",
                                "seed": m,
                                "value": point[-1],
                            }
                        )
                    row[f"{tag}_median_{what}"] = float(np.mean(point))
                    row[f"{tag}_median_{what}_lo"], row[f"{tag}_median_{what}_hi"] = ci(
                        np.mean(reps, 0), level
                    )
                if group == "small_focus" and role == 0:
                    for what in ("crop", "ws"):
                        point, reps = [], []
                        for m in range(3):
                            h, n = (
                                st[f"hit_{what}_{m}"].to_numpy(),
                                st["n"].to_numpy(float),
                            )
                            point.append(float(h.sum() / n.sum()))
                            reps.append(weighted_ratio(h, n, w))
                            seed_rows.append(
                                {
                                    "group": group,
                                    "N": int(size),
                                    "stat": f"recall_{what}",
                                    "seed": m,
                                    "value": point[-1],
                                }
                            )
                        row[f"recall_{what}"] = float(np.mean(point))
                        row[f"recall_{what}_lo"], row[f"recall_{what}_hi"] = ci(
                            np.mean(reps, 0), level
                        )
                        if what == "crop":
                            rec_crop = (point, reps)
                    d_point = np.mean(rec_crop[0]) - row["recall_ws"]
                    d_reps = np.mean(rec_crop[1], 0) - np.mean(reps, 0)
                    row["recall_diff"] = float(d_point)
                    row["recall_diff_lo"], row["recall_diff_hi"] = ci(d_reps, level)
            rows.append(row)
    return pd.DataFrame(rows), pd.DataFrame(seed_rows)


def suff_stats(
    slide: NDArray, x: NDArray, y: NDArray, z: NDArray, n_slides: int
) -> NDArray:
    """Per slide: n, sums of x, y, z, their squares and cross products (n_slides, 10)."""
    cols = [np.ones_like(x), x, y, z, x * x, y * y, z * z, x * y, x * z, y * z]
    return np.stack(
        [np.bincount(slide, weights=c, minlength=n_slides) for c in cols], 1
    )


def corr_from_stats(s: NDArray) -> tuple[NDArray, NDArray]:
    """Pearson r(x, y) and partial r(x, y | z) from summed statistics (..., 10)."""
    n = s[..., 0]
    mx, my, mz = s[..., 1] / n, s[..., 2] / n, s[..., 3] / n
    vx = s[..., 4] / n - mx * mx
    vy = s[..., 5] / n - my * my
    vz = s[..., 6] / n - mz * mz
    cxy = s[..., 7] / n - mx * my
    cxz = s[..., 8] / n - mx * mz
    cyz = s[..., 9] / n - my * mz
    rxy = cxy / np.sqrt(vx * vy)
    rxz = cxz / np.sqrt(vx * vz)
    ryz = cyz / np.sqrt(vy * vz)
    partial = (rxy - rxz * ryz) / np.sqrt((1 - rxz**2) * (1 - ryz**2))
    return rxy, partial


def radius_table(
    config: DictConfig,
    data: dict,
    ix: dict,
    stored: list[NDArray],
    weights: NDArray,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Spearman (ranks of the subset) of logit with share, and partial given log10 focus area.

    Intervals: the subset's ranks are kept fixed and the slide resamples reweight the per-slide
    sums (the rank correlation of the resample up to the re-ranking).
    """
    tmp = Path(config.rf.tmp_dir)
    share = np.load(tmp / "radius_share.npy")
    car = np.flatnonzero(data["y"] == 1)
    log_area = np.log10(focus_area(data)[car])
    small = np.isin(ix["bin"][car], ix["small_bins"])
    labels = [f"{r:g} um" for r in config.rf.radii_um] + ["slide"]
    n_slides = len(data["slides"])
    level = float(config.rf.ci_level)
    rows, seed_rows = [], []
    for subset, sel in (
        ("all carcinoma", np.ones(len(car), bool)),
        ("small foci", small),
    ):
        for j, lab in enumerate(labels):
            ok = sel & np.isfinite(share[:, j])
            sl = data["slide"][car[ok]].astype(np.int64)
            ry = rankdata(share[ok, j])
            rz = rankdata(log_area[ok])
            point, part, reps_r, reps_p = [], [], [], []
            for m in range(3):
                rx = rankdata(stored[m][car[ok]])
                s = suff_stats(sl, rx, ry, rz, n_slides)
                r0, p0 = corr_from_stats(s.sum(0))
                rb, pb = corr_from_stats(weights @ s)
                point.append(float(r0))
                part.append(float(p0))
                reps_r.append(rb)
                reps_p.append(pb)
                seed_rows += [
                    {
                        "subset": subset,
                        "radius": lab,
                        "stat": "spearman",
                        "seed": m,
                        "value": float(r0),
                    },
                    {
                        "subset": subset,
                        "radius": lab,
                        "stat": "partial_spearman",
                        "seed": m,
                        "value": float(p0),
                    },
                ]
            row = {
                "subset": subset,
                "radius": lab,
                "nuclei": int(ok.sum()),
                "nuclei_without_neighbours": int(
                    (sel & ~np.isfinite(share[:, j])).sum()
                ),
                "median_share": float(np.median(share[ok, j])),
                "spearman": float(np.mean(point)),
                "partial_spearman_log_area": float(np.mean(part)),
            }
            row["spearman_lo"], row["spearman_hi"] = ci(np.mean(reps_r, 0), level)
            row["partial_lo"], row["partial_hi"] = ci(np.mean(reps_p, 0), level)
            rows.append(row)
    return pd.DataFrame(rows), pd.DataFrame(seed_rows)


def probe_tables(
    config: DictConfig, data: dict, weights: NDArray
) -> tuple[pd.DataFrame, pd.DataFrame, dict] | None:
    d = Path(config.rf.probe_dir)
    shards = sorted(int(f.stem.rsplit("_", 1)[1]) for f in d.glob("probe_check_*.json"))
    if not shards:
        return None
    assert shards == list(range(len(shards))), shards  # every shard finished
    att = pd.concat([pd.read_parquet(d / f"attention_{s}.parquet") for s in shards])
    grad = pd.concat([pd.read_parquet(d / f"gradients_{s}.parquet") for s in shards])
    checks = [json.loads((d / f"probe_check_{s}.json").read_text()) for s in shards]
    check = {k: max(c[k] for c in checks) for k in checks[0]}
    level = float(config.rf.ci_level)
    n_slides = len(data["slides"])

    def mean_ci(values: NDArray, slide: NDArray) -> tuple[float, NDArray]:
        num = np.bincount(slide, weights=values, minlength=n_slides)
        den = np.bincount(slide, minlength=n_slides).astype(float)
        return float(num.sum() / den.sum()), (weights @ num) / (weights @ den)

    rows = []
    for (g, layer), part in att.groupby(["group", "layer"], sort=False):
        row = {"group": g, "layer": int(layer)}
        for what in ("mean_um", "q_um", "n_keys"):
            pts, reps = [], []
            for m in range(3):
                pm = part[part["model"] == m]
                p0, rb = mean_ci(pm[what].to_numpy(float), pm["row"].to_numpy())
                pts.append(p0)
                reps.append(rb)
            row[what] = float(np.mean(pts))
            row[f"{what}_lo"], row[f"{what}_hi"] = ci(np.mean(reps, 0), level)
        row["median_mean_um"] = float(part["mean_um"].median())
        rows.append(row)
    att_tab = pd.DataFrame(rows)

    edges = list(config.rf.probe.distance_bins_um)
    labels = [f"{lo:g}-{hi:g} um" for lo, hi in pairwise(edges)]
    labels.append(f"> {edges[-1]:g} um")
    rows = []
    for g, part in grad.groupby("group", sort=False):
        total = sum(part[f"sum_{j}"] for j in range(len(edges)))
        for j, lab in enumerate(labels):
            row = {"group": g, "distance": lab}
            for what in ("mean_abs_grad", "share_of_total"):
                pts, reps = [], []
                for m in range(3):
                    pm = part[part["model"] == m]
                    tm = total[part["model"] == m]
                    has = pm[f"n_{j}"].to_numpy() > 0
                    v = (
                        pm[f"sum_{j}"] / pm[f"n_{j}"].clip(lower=1)
                        if what == "mean_abs_grad"
                        else pm[f"sum_{j}"] / tm
                    ).to_numpy(float)
                    p0, rb = mean_ci(v[has], pm["row"].to_numpy()[has])
                    pts.append(p0)
                    reps.append(rb)
                row[what] = float(np.mean(pts))
                row[f"{what}_lo"], row[f"{what}_hi"] = ci(np.mean(reps, 0), level)
            row["nuclei_with_keys_in_bin"] = int((part[f"n_{j}"] > 0).sum() / 3)
            rows.append(row)
    return att_tab, pd.DataFrame(rows), check


def fmt(v: float, lo: float | None = None, hi: float | None = None, d: int = 3) -> str:
    if lo is None:
        return f"{v:.{d}f}"
    return f"{v:+.{d}f} [{lo:+.{d}f}, {hi:+.{d}f}]"


def md_table(df: pd.DataFrame) -> str:
    head = "| " + " | ".join(df.columns) + " |"
    sep = "|" + "---|" * len(df.columns)
    body = [
        "| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)
    ]
    return "\n".join([head, sep, *body])


def report(
    config: DictConfig,
    crop: pd.DataFrame,
    radius: pd.DataFrame,
    probe: tuple | None,
    counts: dict,
) -> str:
    lines = [
        "# Receptive field around small foci: PANDA Radboud test (POST HOC, exploratory)",
        "",
        str(config.rf.run_description),
        "",
        (
            "Means over three seeds; 95% intervals over the canonical slide resamples. "
            "N = 128 and 256 (*) are below the training range 512-8192."
        ),
        "",
        "## Counts",
        "",
        "```",
        json.dumps(counts, indent=1),
        "```",
        "",
        "## 1. Crop intervention",
    ]
    for group in GROUPS:
        g = crop[crop["group"] == group]
        cols = {
            "N": [
                f"{n}{'*' if b else ''}"
                for n, b in zip(g["N"], g["below_training_range"], strict=True)
            ],
            "crop n (median)": g["crop_n_median"].map(lambda v: f"{v:.0f}"),
            "crops = whole slide": g["crops_whole_slide"].map(lambda v: f"{v:.1%}"),
            "crop radius um": g["crop_radius_um_median"].map(lambda v: f"{v:.0f}"),
            "median logit crop": [
                fmt(*r)
                for r in g[
                    [
                        "region_median_crop",
                        "region_median_crop_lo",
                        "region_median_crop_hi",
                    ]
                ].to_numpy()
            ],
            "median logit whole slide": [
                fmt(*r)
                for r in g[
                    ["region_median_ws", "region_median_ws_lo", "region_median_ws_hi"]
                ].to_numpy()
            ],
            "median Δ (crop - whole)": [
                fmt(*r)
                for r in g[
                    [
                        "region_median_diff",
                        "region_median_diff_lo",
                        "region_median_diff_hi",
                    ]
                ].to_numpy()
            ],
        }
        if group == "small_focus":
            cols["recall crop"] = [
                fmt(*r)
                for r in g[
                    ["recall_crop", "recall_crop_lo", "recall_crop_hi"]
                ].to_numpy()
            ]
            cols["recall whole"] = [
                fmt(*r)
                for r in g[["recall_ws", "recall_ws_lo", "recall_ws_hi"]].to_numpy()
            ]
            cols["Δ recall"] = [
                fmt(*r)
                for r in g[
                    ["recall_diff", "recall_diff_lo", "recall_diff_hi"]
                ].to_numpy()
            ]
        lines += [
            "",
            f"### {group} ({int(g['regions'].iloc[0])} regions)",
            "",
            md_table(pd.DataFrame(cols)),
        ]
        if group != "benign_control":
            nb = pd.DataFrame(
                {
                    "N": g["N"],
                    "regions with near-benign in crop": g[
                        "near_benign_regions_with_nuclei"
                    ].astype(int),
                    "near-benign median logit crop": [
                        fmt(*r)
                        for r in g[
                            [
                                "near_benign_median_crop",
                                "near_benign_median_crop_lo",
                                "near_benign_median_crop_hi",
                            ]
                        ].to_numpy()
                    ],
                    "whole slide": [
                        fmt(*r)
                        for r in g[
                            [
                                "near_benign_median_ws",
                                "near_benign_median_ws_lo",
                                "near_benign_median_ws_hi",
                            ]
                        ].to_numpy()
                    ],
                    "median Δ": [
                        fmt(*r)
                        for r in g[
                            [
                                "near_benign_median_diff",
                                "near_benign_median_diff_lo",
                                "near_benign_median_diff_hi",
                            ]
                        ].to_numpy()
                    ],
                }
            )
            lines += [
                "",
                f"Benign nuclei within {config.rf.near_benign_um} um of the focus, inside the crop:",
                "",
                md_table(nb),
            ]
    lines += ["", "## 2. Radius curve (stored whole-slide test predictions)", ""]
    r = radius.copy()
    lines.append(
        md_table(
            pd.DataFrame(
                {
                    "subset": r["subset"],
                    "radius": r["radius"],
                    "nuclei": r["nuclei"],
                    "median share": r["median_share"].map(lambda v: f"{v:.3f}"),
                    "Spearman": [
                        fmt(*x)
                        for x in r[
                            ["spearman", "spearman_lo", "spearman_hi"]
                        ].to_numpy()
                    ],
                    "partial | log area": [
                        fmt(*x)
                        for x in r[
                            ["partial_spearman_log_area", "partial_lo", "partial_hi"]
                        ].to_numpy()
                    ],
                }
            )
        )
    )
    if probe is not None:
        att, grad, check = probe
        lines += [
            "",
            "## 3. Attention distances and input gradients",
            "",
            f"Reconstruction check: {json.dumps(check)}",
            "",
            md_table(
                pd.DataFrame(
                    {
                        "group": att["group"],
                        "layer": att["layer"],
                        "attention-weighted mean distance um": [
                            fmt(*x, d=1)
                            for x in att[
                                ["mean_um", "mean_um_lo", "mean_um_hi"]
                            ].to_numpy()
                        ],
                        "attention p90 distance um": [
                            fmt(*x, d=1)
                            for x in att[["q_um", "q_um_lo", "q_um_hi"]].to_numpy()
                        ],
                        "admitted keys": att["n_keys"].map(lambda v: f"{v:.0f}"),
                    }
                )
            ),
            "",
            md_table(
                pd.DataFrame(
                    {
                        "group": grad["group"],
                        "distance": grad["distance"],
                        "mean abs dz/dx": [
                            f"{a:.3e} [{b:.3e}, {c:.3e}]"
                            for a, b, c in grad[
                                [
                                    "mean_abs_grad",
                                    "mean_abs_grad_lo",
                                    "mean_abs_grad_hi",
                                ]
                            ].to_numpy()
                        ],
                        "share of gradient mass": [
                            fmt(*x)
                            for x in grad[
                                [
                                    "share_of_total",
                                    "share_of_total_lo",
                                    "share_of_total_hi",
                                ]
                            ].to_numpy()
                        ],
                    }
                )
            ),
        ]
    return "\n".join(lines) + "\n"


def code_hashes() -> dict[str, str]:
    return {f: hashlib.sha256((REPO / f).read_bytes()).hexdigest() for f in CODE}


def stage_analyze(config: DictConfig) -> None:
    rf = config.rf
    data, ix = test_data(config)
    weights = resample_weights(config, data, ix)
    ts = thresholds(config)
    regions = pd.read_parquet(Path(rf.regions_dir) / "regions.parquet")
    interest = pd.read_parquet(Path(rf.regions_dir) / "interest.parquet")
    whole, crops, meta = load_predictions(config)
    whole_check, stored = check_whole(config, data, whole)
    stats = region_stats(regions, interest, whole, crops, ts)
    crop_tab, crop_seeds = crop_table(config, regions, stats, meta, weights)
    radius_tab, radius_seeds = radius_table(config, data, ix, stored, weights)
    probe = probe_tables(config, data, weights)

    n_per_slide = np.bincount(data["slide"])
    counts = {
        **json.loads((Path(rf.regions_dir) / "regions.json").read_text()),
        "test_slides": len(n_per_slide),
        "nuclei_per_slide_median": float(np.median(n_per_slide)),
        "nuclei_per_slide_quartiles": [
            float(q) for q in np.quantile(n_per_slide, [0.25, 0.75])
        ],
        "slides_below_8192_nuclei": int((n_per_slide < 8192).sum()),
        "youden_thresholds": ts,
        "whole_slide_check": whole_check,
        "seed_not_in_crop": int((~meta["seed_in_crop"]).sum()),
    }
    out = rf_dir(config, "results_dir")
    crop_tab.to_csv(out / "crop_intervention.csv", index=False)
    crop_seeds.to_csv(out / "crop_intervention_per_seed.csv", index=False)
    radius_tab.to_csv(out / "radius_curve.csv", index=False)
    radius_seeds.to_csv(out / "radius_curve_per_seed.csv", index=False)
    if probe is not None:
        probe[0].to_csv(out / "attention_distance.csv", index=False)
        probe[1].to_csv(out / "input_gradients.csv", index=False)
    (out / "counts.json").write_text(json.dumps(counts, indent=1))
    (out / "report.md").write_text(report(config, crop_tab, radius_tab, probe, counts))
    print((out / "report.md").read_text())

    m = config.existing_models[rf.model]
    allowed = set(m.training_runs) | set(m.eval_runs)
    w1.preflight(out, allowed)
    if not bool(rf.log_mlflow):
        return
    hashes = code_hashes()
    with mlflow.start_run(
        experiment_id=str(config.metadata.experiment_id),
        run_name=str(rf.run_name),
        tags={
            "study": "receptive_field",
            "role": "post_hoc_exploratory",
            "post_hoc": "true",
            "mlflow.note.content": str(rf.run_description),
            **git_info(*CODE),
        },
    ) as run:
        mlflow.log_params(
            {
                "post_hoc": True,
                "split": "test",
                "model": str(rf.model),
                "evaluation_commit": str(rf.commit),
                "bootstrap_seed": int(config.bootstrap.resamples_seed),
                "control_seed": int(rf.control.seed),
                "probe_seed": int(rf.probe.seed),
                "crop_sizes": ",".join(str(n) for n in rf.crop_sizes),
                **{f"training_run_seed{i}": r for i, r in enumerate(m.training_runs)},
                **{f"code_sha256_{Path(f).name}": h[:16] for f, h in hashes.items()},
            }
        )
        for f in CODE:
            mlflow.log_artifact(str(REPO / f), "code")
        (out / "code_sha256.json").write_text(json.dumps(hashes, indent=1))
        mlflow.log_artifacts(str(out), "results")
        print(f"MLflow run {run.info.run_id}")


STAGES = {
    "regions": stage_regions,
    "predict": stage_predict,
    "radius": stage_radius,
    "probe": stage_probe,
    "analyze": stage_analyze,
}


@with_cli_args(["+postprocessing=receptive_field_radboud"])
@hydra.main(config_path="../configs", config_name="postprocessing", version_base=None)
def main(config: DictConfig) -> None:
    OmegaConf.resolve(config)
    mlflow.set_tracking_uri(config.mlflow_tracking_uri)
    for stage in config.stages:
        print(f"== {stage}")
        STAGES[stage](config)


if __name__ == "__main__":
    main()
