
r"""Context transplants around small carcinoma foci (PANDA Radboud test; POST HOC).

A causal test of the context effect on small foci: the neighbourhood of a focus is replaced by
tissue of another slide while the focus itself is kept, then a crop is grown as in training and
predicted with the existing checkpoints. Plus four observational checks (O1-O4) from the stored
test predictions. Definitions: ``configs/postprocessing/context_transplant.yaml`` (fixed before
the results). Foci, crop seeds, crop growth, thresholds and resamples are those of the
receptive-field run (``postprocessing.receptive_field_radboud``, MLflow 98f067f7).

Stages:
    prepare: checkpoints of the H3 self-only and k-NN models (``context_probes_extract prepare``),
        thresholds, the feature cache of every test nucleus (``context_transplant_at_commit``,
        mode features, at the evaluation commit), the carcinoma shares within 200 / 450 um.
    units: the small foci (all, or a sample), tumour pieces, donors.
    build: the modified slides and their 4,096-nucleus crops (CPU shards, evaluation commit).
    predict: logits of the crops for each commit's models (GPU shards).
    observe: O1-O4 from the stored test predictions.
    analyze: checks, tables, figures, report; one MLflow run (experiment 37) marked post hoc.

No slide ids leave the work folder.
"""

import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import hydra
import mlflow
import numpy as np
import pandas as pd
import torch
import yaml
from numpy.typing import NDArray
from omegaconf import DictConfig, OmegaConf
from rationai.mlkit import with_cli_args
from scipy.spatial import cKDTree
from tqdm import tqdm

import postprocessing.receptive_field_radboud as rf


REPO = Path(__file__).parents[1]
WORKER = "postprocessing/context_transplant_at_commit.py"
CODE = (
    "postprocessing/context_transplant.py",
    WORKER,
    "postprocessing/context_transplant_analysis.py",
    "visualization/context_transplant_figure.py",
    "configs/postprocessing/context_transplant.yaml",
    "postprocessing/receptive_field_inference_at_commit.py",
    "postprocessing/receptive_field_radboud.py",
    "configs/postprocessing/receptive_field_radboud.yaml",
    "scripts/reporting/context_probes_extract.py",
)
CONDITIONS = {"F": ("T1", "S1"), "P": ("T2", "S2")}
DONOR_KIND = {"T1": "carcinoma", "S1": "benign", "T2": "benign", "S2": "carcinoma"}


# --------------------------------------------------------------------------
# paths and subprocesses
# --------------------------------------------------------------------------


def base_dir(config: DictConfig, *parts: str) -> Path:
    path = Path(config.ct.out_dir).joinpath(*parts)
    path.mkdir(parents=True, exist_ok=True)
    return path


def run_dir(config: DictConfig, *parts: str) -> Path:
    """<out_dir>/main, or <out_dir>/pilot with pilot_units > 0."""
    sub = "pilot" if int(config.ct.pilot_units) > 0 else "main"
    return base_dir(config, sub, *parts)


def arrays_dir(config: DictConfig) -> Path:
    return base_dir(config, "cache", "arrays")


def load_array(config: DictConfig, name: str, mmap: bool = True) -> NDArray:
    return np.load(arrays_dir(config) / f"{name}.npy", mmap_mode="r" if mmap else None)


def context_probes_module():
    path = REPO / "scripts/reporting/context_probes_extract.py"
    spec = importlib.util.spec_from_file_location("context_probes_extract", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run_worker(
    config: DictConfig, commit: str, job: dict, name: str, n_shards: int
) -> float:
    """The worker in n_shards processes with the commit's code (a temporary git worktree)."""
    logs = base_dir(config, "logs")
    path = logs / f"{name}_job.json"
    path.write_text(json.dumps(job))
    worktree = base_dir(config, "_code") / f"code_{commit}_{name}"
    if worktree.exists():
        subprocess.run(
            ["git", "worktree", "remove", "--force", str(worktree)],
            cwd=REPO,
            check=False,
        )
    subprocess.run(
        ["git", "worktree", "add", "--detach", str(worktree), commit],
        cwd=REPO,
        check=True,
        capture_output=True,
    )
    threads = str(int(config.ct.threads_per_shard))
    env = {
        **os.environ,
        "PYTHONPATH": str(worktree),
        **dict.fromkeys(
            (
                "OMP_NUM_THREADS",
                "MKL_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "NUMEXPR_NUM_THREADS",
            ),
            threads,
        ),
        "TORCHINDUCTOR_COMPILE_THREADS": "1",
    }
    t0 = time.time()
    try:
        procs = []
        for shard in range(n_shards):
            log = open(logs / f"{name}_{shard}.log", "w")  # noqa: SIM115
            procs.append(
                subprocess.Popen(
                    [
                        sys.executable,
                        str(REPO / WORKER),
                        "--job",
                        str(path),
                        "--code-root",
                        str(worktree),
                        "--shard",
                        str(shard),
                        "--n-shards",
                        str(n_shards),
                    ],
                    cwd=worktree,
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
            )
        codes = [p.wait() for p in procs]
        assert codes == [0] * n_shards, f"{name}: exit codes {codes} (logs in {logs})"
    finally:
        subprocess.run(
            ["git", "worktree", "remove", "--force", str(worktree)],
            cwd=REPO,
            check=False,
        )
    return time.time() - t0


def slides_table(config: DictConfig, data: dict, rows: NDArray | None = None) -> str:
    """The split's slide table with its row index (largest slides first), for the workers."""
    rows = np.arange(len(data["slides"])) if rows is None else np.asarray(rows)
    slides = data["slides"].iloc[rows].copy()
    slides.insert(0, "row", rows.astype(np.int16))
    n = np.bincount(data["slide"], minlength=len(data["slides"]))[rows]
    slides = slides.iloc[np.argsort(-n, kind="stable")]
    path = base_dir(config, "cache") / f"slides_{len(rows)}.parquet"
    slides.to_parquet(path, index=False)
    return str(path)


# --------------------------------------------------------------------------
# models and thresholds
# --------------------------------------------------------------------------


def model_table(config: DictConfig) -> pd.DataFrame:
    """One row per (configuration, seed): eval run, commit, checkpoint, config, name."""
    path = base_dir(config, "cache") / "models.csv"
    if path.exists():
        return pd.read_csv(path)
    cpe = context_probes_module()
    main_runs = rf.model_runs(config)  # asserts the main runs' commit
    root = Path(config.ct.context_models_dir)
    rows = []
    for name, m in config.ct.models.items():
        for seed, (ev, commit) in enumerate(zip(m.eval_runs, m.commits, strict=True)):
            if name == "main":
                ckpt, cfg = main_runs[seed]["checkpoint"], main_runs[seed]["config"]
            else:
                d = root / ev
                ckpt, cfg = str(d / "checkpoint.ckpt"), str(d / "config.yaml")
                if ev in cpe.CONTEXT_OVERRIDE:  # as context_probes_extract.extract
                    c = yaml.safe_load(Path(cfg).read_text())
                    cfg = str(d / "config_extract.yaml")
                    Path(cfg).write_text(
                        yaml.safe_dump(cpe.with_context(c, cpe.CONTEXT_OVERRIDE[ev]))
                    )
            # the context_probes_extract table: same commit per eval run
            ref = {r[2]: r[3] for r in cpe.MODELS + cpe.SOURCE_MODELS}
            assert ref[ev] == str(commit), (name, ev[:8], commit)
            c = yaml.safe_load(Path(cfg).read_text())
            rows.append(
                {
                    "configuration": name,
                    "seed": seed,
                    "name": f"{name}_{seed}",
                    "eval_run": ev,
                    "commit": str(commit),
                    "checkpoint": ckpt,
                    "config": cfg,
                    "data_context": c["data"]["context"],
                    "net_context": c["model"]["net"]["config"].get("context"),
                    "use_rope": c["model"]["net"]["config"].get("use_rope"),
                    "rotate_v": c["model"]["net"]["config"].get("rotate_v"),
                    "k": c["data"]["k"],
                    "embedding_mode": c["data"]["dataset"]["embedding_mode"],
                    "efd_order": c["data"]["dataset"]["efd_order"],
                    "alpha": c["data"]["dataset"].get("alpha"),
                }
            )
    df = pd.DataFrame(rows)
    assert (df["embedding_mode"] == "efd").all() and df["efd_order"].nunique() == 1
    assert set(df.loc[df["configuration"] == "self", "data_context"]) == {"none"}
    assert set(df.loc[df["configuration"] != "self", "data_context"]) == {"knn"}
    df.to_csv(path, index=False)
    return df


def thresholds(config: DictConfig) -> dict:
    """Per configuration: the per-seed validation Youden thresholds (logits) and their mean."""
    path = base_dir(config, "cache") / "thresholds.json"
    if path.exists():
        return json.loads(path.read_text())
    out = {"main": rf.thresholds(config)}
    ref = base_dir(config, "cache", "reference")
    csv = ref / "thresholds.csv"
    if not csv.exists():
        mlflow.artifacts.download_artifacts(
            run_id=str(config.ct.groups_run),
            artifact_path="thresholds.csv",
            dst_path=str(ref),
        )
    th = pd.read_csv(csv).set_index("configuration")
    for name in ("self", "knn"):
        p = [float(th.loc[name, f"seed{i}_threshold"]) for i in (1, 2, 3)]
        out[name] = [float(np.log(v) - np.log1p(-v)) for v in p]
    # the main model's thresholds against the groups run's (probability scale, re-predicted)
    p_main = 1 / (1 + np.exp(-np.asarray(out["main"])))
    out["main_vs_groups_run_max_abs_dp"] = float(
        np.abs(
            p_main
            - np.array([th.loc["shape_knn", f"seed{i}_threshold"] for i in (1, 2, 3)])
        ).max()
    )
    out["mean"] = {n: float(np.mean(out[n])) for n in ("main", "self", "knn")}
    path.write_text(json.dumps(out, indent=1))
    return out


# --------------------------------------------------------------------------
# prepare
# --------------------------------------------------------------------------


def dataset_params(config: DictConfig) -> dict:
    models = model_table(config)
    main = models[models["configuration"] == "main"].iloc[0]
    return {
        "embedding_mode": "efd",
        "efd_order": int(main["efd_order"]),
        "alpha": float(config.rf.alpha),
        "device": str(config.inference.device),
    }


def build_arrays(config: DictConfig, data: dict, feat_dir: Path) -> None:
    """Global arrays in split order from the per-slide feature files (keys asserted)."""
    out = arrays_dir(config)
    if (out / "done.json").exists():
        return
    n = len(data["key"])
    starts = np.r_[0, np.cumsum(np.bincount(data["slide"], minlength=len(data["slides"])))]
    first = np.load(feat_dir / "slide_0.npz")
    dim = first["feat"].shape[1]
    feat = np.lib.format.open_memmap(out / "feat.npy", "w+", np.float32, (n, dim))
    xy = np.empty((n, 2), np.float64)
    for s in tqdm(range(len(data["slides"])), desc="arrays"):
        lo, hi = int(starts[s]), int(starts[s + 1])
        d = np.load(feat_dir / f"slide_{s}.npz")
        assert np.array_equal(d["key"], data["key"][lo:hi]), f"slide row {s}: keys"
        xy[lo:hi] = d["xy"]
        feat[lo:hi] = d["feat"]
    feat.flush()
    del feat
    np.save(out / "xy.npy", xy)
    np.save(out / "key.npy", data["key"])
    np.save(out / "y.npy", data["y"].astype(np.int8))
    np.save(out / "starts.npy", starts.astype(np.int64))
    np.save(out / "slide.npy", data["slide"].astype(np.int16))
    np.save(out / "cls.npy", data["cls"])
    # the receptive-field run's centroids (float64 mpp) against the dataset's (float32 mpp)
    xy_rf = rf.centroids(config, data)
    (out / "done.json").write_text(
        json.dumps(
            {
                "nuclei": n,
                "feature_dim": int(dim),
                "max_abs_centroid_diff_um_vs_rf": float(np.abs(xy - xy_rf).max()),
            },
            indent=1,
        )
    )


def feature_check_file(config: DictConfig, data: dict) -> str:
    """Polygons and cached features of 500 nuclei of one slide: each commit's EFD is checked on it."""
    path = base_dir(config, "cache") / "feature_check.npz"
    if path.exists():
        return str(path)
    from einops import rearrange

    row = data["slides"].iloc[0]
    nuc = pd.read_parquet(row.slide_nuclei_path, columns=["id", "polygon"])
    nuc = nuc.sort_values("id").reset_index(drop=True).iloc[:500]
    polygons = rearrange(np.array(nuc["polygon"].tolist()), "n (v c) -> n v c", c=2)
    feat = load_array(config, "feat")[:500]
    np.savez(
        path,
        polygons=polygons,
        mpp_x=float(row.mpp_x),
        mpp_y=float(row.mpp_y),
        feat=np.asarray(feat),
    )
    return str(path)


def carcinoma_shares(config: DictConfig, data: dict) -> None:
    """Per nucleus: carcinoma share among the other nuclei within each radius (exact, GPU).

    Centroids of the receptive-field run (its radius curve used the same), itself excluded.
    """
    out = arrays_dir(config)
    radii_um = [float(r) for r in config.ct.share_radii_um]
    if all((out / f"share_{r:g}.npy").exists() for r in radii_um):
        return
    xy = rf.centroids(config, data)
    y, slide = data["y"], data["slide"]
    starts = np.r_[0, np.cumsum(np.bincount(slide, minlength=len(data["slides"])))]
    radii = torch.as_tensor(radii_um, dtype=torch.float64, device="cuda")
    share = np.full((len(y), len(radii_um)), np.nan, np.float32)
    others = np.zeros((len(y), len(radii_um)), np.int32)
    for s in tqdm(range(len(data["slides"])), desc="shares"):
        lo, hi = int(starts[s]), int(starts[s + 1])
        pts = torch.as_tensor(xy[lo:hi], device="cuda")
        lab = torch.as_tensor(y[lo:hi] == 1, device="cuda")
        for q0 in range(0, hi - lo, 2048):
            q = torch.arange(q0, min(q0 + 2048, hi - lo), device="cuda")
            d = torch.cdist(pts[q], pts)
            n_in = torch.stack([(d <= r).sum(1) for r in radii], 1) - 1
            c_in = torch.stack([((d <= r) & lab).sum(1) for r in radii], 1)
            c_in = c_in - lab[q].long()[:, None]  # itself excluded
            sh = torch.where(n_in > 0, c_in.double() / n_in.clamp(min=1), torch.nan)
            share[lo + q0 : lo + q0 + len(q)] = sh.float().cpu().numpy()
            others[lo + q0 : lo + q0 + len(q)] = n_in.int().cpu().numpy()
    for j, r in enumerate(radii_um):
        np.save(out / f"share_{r:g}.npy", share[:, j])
        np.save(out / f"others_{r:g}.npy", others[:, j])
    # the receptive-field run's shares of the carcinoma nuclei (200 um column) reproduced
    rf_share = np.load(Path(config.rf.tmp_dir) / "radius_share.npy")
    col = [float(r) for r in config.rf.radii_um].index(200.0)
    car = np.flatnonzero(y == 1)
    a, b = share[car, radii_um.index(200.0)], rf_share[:, col]
    same = np.isclose(a, b, atol=1e-6) | (np.isnan(a) & np.isnan(b))
    assert same.all(), f"200 um shares differ from the receptive-field run: {(~same).sum()}"


def stage_prepare(config: DictConfig) -> None:
    data, _ = rf.test_data(config)
    cpe = context_probes_module()
    root = Path(config.ct.context_models_dir)
    need = [
        ev
        for name in ("self", "knn")
        for ev in config.ct.models[name].eval_runs
        if not (root / ev / "checkpoint.ckpt").exists()
    ]
    if need:
        cpe.prepare("context")  # downloads the Q3 checkpoints and configs (context set)
    models = model_table(config)
    th = thresholds(config)
    print(models[["name", "eval_run", "commit", "data_context", "use_rope"]])
    print(json.dumps(th["mean"], indent=1))

    feat_dir = base_dir(config, "cache", "features")
    if not (arrays_dir(config) / "done.json").exists():
        missing = [
            s
            for s in range(len(data["slides"]))
            if not (feat_dir / f"slide_{s}.npz").exists()
        ]
        if missing:
            job = {
                "mode": "features",
                "slides": slides_table(config, data, np.asarray(missing)),
                "out_dir": str(feat_dir),
                **dataset_params(config),
            }
            secs = run_worker(
                config, str(config.ct.commit), job, "features", int(config.ct.shards_cpu)
            )
            print(f"features: {secs:.0f} s")
        build_arrays(config, data, feat_dir)
    feature_check_file(config, data)
    carcinoma_shares(config, data)
    print((arrays_dir(config) / "done.json").read_text())


# --------------------------------------------------------------------------
# units: foci, pieces, donors
# --------------------------------------------------------------------------


def small_foci(config: DictConfig, data: dict, ix: dict) -> pd.DataFrame:
    """The receptive-field run's small foci with their members (global rows), seeds checked."""
    regions = pd.read_parquet(Path(config.rf.regions_dir) / "regions.parquet")
    regions = regions[regions["group"] == "small_focus"].reset_index(drop=True)
    y, slide = data["y"], data["slide"]
    idx = np.flatnonzero(np.isin(ix["bin"], ix["small_bins"]))
    gid = slide[idx].astype(np.int64) * 10_000_000 + data["focus"][idx]
    order = np.argsort(gid, kind="stable")
    idx, gid = idx[order], gid[order]
    groups = np.split(idx, np.flatnonzero(np.diff(gid)) + 1)
    where = pd.MultiIndex.from_arrays([slide, data["key"]])
    seeds = where.get_indexer(
        pd.MultiIndex.from_arrays([regions["row"], regions["seed_key"]])
    )
    assert (seeds >= 0).all()
    owner = np.full(len(y), -1, np.int64)
    for g, members in enumerate(groups):
        owner[members] = g
    xy_rf = rf.centroids(config, data)
    rows = []
    for r, seed in zip(regions.itertuples(), seeds, strict=True):
        members = groups[owner[seed]]
        assert len(members) == r.n_nuclei and (y[members] == 1).all()
        c = xy_rf[members].mean(0)
        assert members[np.argmin(np.linalg.norm(xy_rf[members] - c, axis=1))] == seed
        rows.append(
            {
                "region": int(r.region),
                "row": int(r.row),
                "seed": int(seed),
                "m": len(members),
                "area_mm2": float(r.area_mm2),
                "members": members.astype(np.int64),
            }
        )
    assert len(rows) == 4621, len(rows)
    return pd.DataFrame(rows)


def stratified_sample(foci: pd.DataFrame, n: int, seed: int) -> NDArray[np.int64]:
    """N foci, proportional allocation over slides (largest remainders), random within slide."""
    rng = np.random.default_rng(seed)
    counts = foci.groupby("row").size()
    quota = counts / counts.sum() * n
    take = np.floor(quota).astype(int)
    rest = n - int(take.sum())
    frac = (quota - take).to_numpy()
    tie = rng.random(len(frac))
    extra = np.lexsort((tie, -frac))[:rest]
    take.iloc[extra] += 1
    picked = []
    for row, k in take.items():
        if k:
            pool = foci.index[foci["row"] == row].to_numpy()
            picked.append(rng.choice(pool, int(k), replace=False))
    out = np.sort(np.concatenate(picked))
    assert len(out) == n
    return out


class Shares:
    """Exact label shares among the other nuclei within a radius of a core nucleus (dataset xy)."""

    def __init__(self, config: DictConfig) -> None:
        self.xy = load_array(config, "xy", mmap=False)
        self.y = load_array(config, "y", mmap=False)
        self.starts = load_array(config, "starts", mmap=False)
        self.slide = load_array(config, "slide", mmap=False)
        self.trees: dict[int, cKDTree] = {}

    def tree(self, s: int) -> cKDTree:
        if s not in self.trees:
            if len(self.trees) > 64:
                self.trees.clear()
            lo, hi = self.starts[s], self.starts[s + 1]
            self.trees[s] = cKDTree(self.xy[lo:hi])
        return self.trees[s]

    def shares(self, core: int, radii: list[float], label: int) -> list[float]:
        s = int(self.slide[core])
        lo = int(self.starts[s])
        out = []
        for r in radii:
            hit = np.asarray(self.tree(s).query_ball_point(self.xy[core], r), int) + lo
            hit = hit[hit != core]
            out.append(float((self.y[hit] == label).mean()) if len(hit) else float("nan"))
        return out


def pick_donor(
    shares: Shares,
    pool: NDArray,
    pool_slide: NDArray,
    exclude_slide: int,
    radii: list[float],
    label: int,
    threshold: float,
    rng: np.random.Generator,
    max_draws: int,
) -> dict:
    """The first random candidate (not on exclude_slide) meeting the rule at every radius.

    Else the candidate with the highest share at its worst radius among max_draws draws.
    """
    best, best_min = None, -1.0
    draws = 0
    while draws < max_draws:
        cand = pool[rng.integers(len(pool), size=64)]
        cand = cand[pool_slide[cand] != exclude_slide]  # pool_slide: slide of every nucleus
        for c in cand:
            draws += 1
            sh = shares.shares(int(c), radii, label)
            worst = min(sh) if not np.isnan(sh).any() else -1.0
            if worst >= threshold:
                return {"donor_gid": int(c), "shares": sh, "draws": draws, "fallback": False}
            if worst > best_min:
                best, best_min = (int(c), sh), worst
            if draws >= max_draws:
                break
    assert best is not None
    return {"donor_gid": best[0], "shares": best[1], "draws": draws, "fallback": True}


def stage_units(config: DictConfig) -> None:
    ct = config.ct
    out = run_dir(config, "units")
    data, ix = rf.test_data(config)
    foci = small_foci(config, data, ix)
    pilot = int(ct.pilot_units)
    if pilot > 0:
        rng = np.random.default_rng(int(ct.seeds.sample) + 1)
        chosen = np.sort(rng.choice(len(foci), pilot, replace=False))
        selection = f"pilot: {pilot} random foci"
    elif ct.use_sample is None:
        raise ValueError("ct.use_sample is unset: run the pilot and set it from pilot.json")
    elif bool(ct.use_sample):
        chosen = stratified_sample(foci, int(ct.sample_size), int(ct.seeds.sample))
        selection = f"stratified sample of {int(ct.sample_size)} foci (seed {int(ct.seeds.sample)})"
    else:
        chosen = np.arange(len(foci))
        selection = "all small foci"
    units = foci.iloc[chosen].reset_index(drop=True)
    units.insert(0, "unit", np.arange(len(units)))
    y = load_array(config, "y", mmap=False)
    slide = load_array(config, "slide", mmap=False)
    cls = load_array(config, "cls", mmap=False)
    xy = load_array(config, "xy", mmap=False)
    r_seed = float(ct.piece_seed_radius_um)
    share = load_array(config, f"share_{r_seed:g}", mmap=False)

    # tumour-piece seeds: carcinoma, >= 90 % carcinoma among the other nuclei within 450 um
    eligible = np.flatnonzero((y == 1) & (share >= float(ct.piece_seed_share)))
    rng = np.random.default_rng(int(ct.seeds.pieces))
    piece_seed = np.empty(len(units), np.int64)
    for u in units.itertuples():
        while True:
            c = int(eligible[rng.integers(len(eligible))])
            if slide[c] != u.row:
                break
        piece_seed[u.unit] = c
    units["piece_seed"] = piece_seed
    units["piece_row"] = slide[piece_seed].astype(int)
    job_units = out / "piece_units.parquet"
    units[["unit", "m", "piece_seed", "piece_row"]].to_parquet(job_units)
    pieces_dir = run_dir(config, "pieces")
    for f in pieces_dir.glob("*.parquet"):
        f.unlink()
    job = {
        "mode": "pieces",
        "slides": slides_table(config, data),
        "arrays": str(arrays_dir(config)),
        "units": str(job_units),
        "grow_sizes": [int(v) for v in ct.piece_grow_sizes],
        "out_dir": str(pieces_dir),
        **dataset_params(config),
    }
    run_worker(config, str(ct.commit), job, "pieces", int(ct.shards_cpu))
    pm = pd.concat(
        [pd.read_parquet(f) for f in sorted(pieces_dir.glob("pieces_meta_*.parquet"))]
    ).set_index("unit")
    pmem = pd.concat(
        [pd.read_parquet(f) for f in sorted(pieces_dir.glob("pieces_[0-9]*.parquet"))]
    )
    piece_members = {u: g["gid"].to_numpy() for u, g in pmem.groupby("unit")}
    assert len(piece_members) == len(units)

    # targets: F (the focus, its receptive-field seed) and P (seed = nucleus nearest its centroid)
    targets, tmembers = [], []
    for u in units.itertuples():
        for tgt, members, row in (
            ("F", u.members, u.row),
            ("P", piece_members[u.unit], u.piece_row),
        ):
            assert (slide[members] == row).all() and (y[members] == 1).all()
            c = xy[members].mean(0)
            r_t = float(np.linalg.norm(xy[members] - c, axis=1).max())
            seed = (
                int(u.seed)
                if tgt == "F"
                else int(members[np.argmin(np.linalg.norm(xy[members] - c, axis=1))])
            )
            targets.append(
                {"unit": u.unit, "target": tgt, "row": int(row), "seed": seed,
                 "m": len(members), "r_target_um": r_t}
            )
            tmembers.append(pd.DataFrame({"unit": u.unit, "target": tgt, "gid": members}))
    targets = pd.DataFrame(targets)
    tmembers = pd.concat(tmembers, ignore_index=True)

    # donors
    shares = Shares(config)
    radii = [float(r) for r in ct.radii_um]
    negative = ~data["slides"]["is_carcinoma"].to_numpy(bool)
    pools = {
        "carcinoma": np.flatnonzero(
            (y == 1) & (share >= float(ct.donor_prefilter_share))
        ),
        "benign": np.flatnonzero(
            (cls == int(ct.benign_donor_class)) & negative[slide] & (y == 0)
        ),
    }
    label = {"carcinoma": 1, "benign": 0}
    donors = []
    for t in tqdm(targets.itertuples(), total=len(targets), desc="donors"):
        for code, cond in enumerate(CONDITIONS[t.target]):
            kind = DONOR_KIND[cond]
            rng = np.random.default_rng(
                [int(ct.seeds.donors), int(t.unit), 0 if t.target == "F" else 1, code]
            )
            pool = pools[kind]
            d = pick_donor(
                shares,
                pool,
                slide,
                int(t.row),
                [R + t.r_target_um for R in radii],
                label[kind],
                float(ct.donor_share),
                rng,
                int(ct.donor_max_draws),
            )
            donors.append(
                {
                    "unit": t.unit,
                    "target": t.target,
                    "condition": cond,
                    "kind": kind,
                    "donor_gid": d["donor_gid"],
                    "donor_row": int(slide[d["donor_gid"]]),
                    "draws": d["draws"],
                    "fallback": d["fallback"],
                    **{f"share_R{R:g}": v for R, v in zip(radii, d["shares"], strict=True)},
                }
            )
    donors = pd.DataFrame(donors)
    host = donors.merge(targets[["unit", "target", "row"]], on=["unit", "target"])
    assert len(host) == len(donors) and (host["donor_row"] != host["row"]).all()

    # example candidates: random units whose T1 / T2 crops at the example radius keep every nucleus
    rng = np.random.default_rng(int(ct.seeds.examples))
    k = min(int(ct.example_candidates), len(units))
    examples = np.sort(rng.choice(len(units), k, replace=False))

    units.drop(columns=["members"]).to_parquet(out / "units.parquet", index=False)
    targets.to_parquet(out / "targets.parquet", index=False)
    tmembers.to_parquet(out / "target_members.parquet", index=False)
    donors.to_parquet(out / "donors.parquet", index=False)
    info = {
        "selection": selection,
        "units": len(units),
        "focus_slides": int(units["row"].nunique()),
        "piece_slides": int(units["piece_row"].nunique()),
        "piece_seed_pool": len(eligible),
        "piece_seed_pool_slides": int(np.unique(slide[eligible]).size),
        "piece_grown_benign_median": float(pm["grown_benign"].median()),
        "piece_grow_size_counts": pm["grow_size"].value_counts().to_dict(),
        "donor_pools": {k: len(v) for k, v in pools.items()},
        "donor_pool_slides": {k: int(np.unique(slide[v]).size) for k, v in pools.items()},
        "donor_fallbacks": donors.groupby("condition")["fallback"].sum().to_dict(),
        "donor_below_share_by_R": {
            cond: {
                f"{R:g}": int((g[f"share_R{R:g}"] < float(ct.donor_share)).sum())
                for R in radii
            }
            for cond, g in donors.groupby("condition")
        },
        "donor_draws_median": donors.groupby("condition")["draws"].median().to_dict(),
        "example_units": examples.tolist(),
    }
    (out / "units.json").write_text(json.dumps(info, indent=1, default=int))
    print(json.dumps(info, indent=1, default=int))


# --------------------------------------------------------------------------
# build and predict
# --------------------------------------------------------------------------


def stage_build(config: DictConfig) -> None:
    ct = config.ct
    units_dir = run_dir(config, "units")
    out = run_dir(config, "build")
    assert not any(out.glob("crops_*.parquet")), f"{out}: crops exist"
    data, _ = rf.test_data(config)
    job = {
        "mode": "build",
        "slides": slides_table(config, data),
        "arrays": str(arrays_dir(config)),
        "targets": str(units_dir / "targets.parquet"),
        "target_members": str(units_dir / "target_members.parquet"),
        "donors": str(units_dir / "donors.parquet"),
        "radii_um": [float(r) for r in ct.radii_um],
        "crop_size": int(ct.crop_size),
        "spill_um": float(ct.spill_um),
        "d_min_factor": float(ct.d_min_factor),
        "out_dir": str(out),
        **dataset_params(config),
    }
    secs = run_worker(config, str(ct.commit), job, "build", int(ct.shards_cpu))
    timing = run_dir(config) / "timing.json"
    t = json.loads(timing.read_text()) if timing.exists() else {}
    t["build_s"] = secs
    timing.write_text(json.dumps(t, indent=1))
    print(f"build: {secs:.0f} s")


def example_crops(config: DictConfig) -> list[int]:
    info = json.loads((run_dir(config, "units") / "units.json").read_text())
    radii = [float(r) for r in config.ct.radii_um]
    r_i = radii.index(float(config.ct.example_radius_um))
    # crop ids: unit * 100 + (0 F | 50 P) + 1 + condition index * len(radii) + radius index
    return [
        int(u) * 100 + base + 1 + r_i
        for u in info["example_units"]
        for base in (0, 50)  # T1 (first condition of F), T2 (first condition of P)
    ]


def stage_predict(config: DictConfig) -> None:
    ct = config.ct
    data, _ = rf.test_data(config)
    models = model_table(config)
    params = dataset_params(config)
    out = run_dir(config, "predictions")
    all_r = [0.0] + [float(r) for r in ct.radii_um]
    knn_r = [0.0] + [float(r) for r in ct.knn_radii_um]
    timing = run_dir(config) / "timing.json"
    t = json.loads(timing.read_text()) if timing.exists() else {}
    commits = list(dict.fromkeys(models["commit"]))
    commits.remove(str(ct.commit))
    for commit in [str(ct.commit), *commits]:
        here = models[models["commit"] == commit]
        groups = []
        for name, g in here.groupby("configuration", sort=False):
            groups.append(
                {
                    "name": name,
                    "radii_um": all_r if ct.models[name].radii == "all" else knn_r,
                    "runs": [
                        {"checkpoint": r.checkpoint, "config": r.config, "name": r.name}
                        for r in g.itertuples()
                    ],
                }
            )
        job = {
            "mode": "predict",
            "tag": commit,
            "slides": slides_table(config, data),
            "arrays": str(arrays_dir(config)),
            "build_dir": str(run_dir(config, "build")),
            "build_shards": int(ct.shards_cpu),
            "groups": groups,
            "feature_check": feature_check_file(config, data),
            "example_crops": example_crops(config) if commit == str(ct.commit) else [],
            "example_group": "main",
            "out_dir": str(out),
            **params,
        }
        secs = run_worker(config, commit, job, f"predict_{commit}", int(ct.shards_gpu))
        t[f"predict_{commit}_s"] = secs
        timing.write_text(json.dumps(t, indent=1))
        print(f"predict {commit}: {secs:.0f} s")


def stage_pilot_estimate(config: DictConfig) -> None:
    """Extrapolated runtime of all 4,621 small foci from the pilot's build and predict times."""
    assert int(config.ct.pilot_units) > 0
    t = json.loads((run_dir(config) / "timing.json").read_text())
    n = int(config.ct.pilot_units)
    per_unit = sum(t.values()) / n
    total_h = per_unit * 4621 / 3600
    est = {
        "pilot_units": n,
        "seconds": t,
        "seconds_per_unit": per_unit,
        "estimated_hours_all_4621": total_h,
        "estimated_hours_sample": per_unit * int(config.ct.sample_size) / 3600,
        "max_runtime_h": float(config.ct.max_runtime_h),
        "use_sample": bool(total_h > float(config.ct.max_runtime_h)),
    }
    (base_dir(config) / "pilot.json").write_text(json.dumps(est, indent=1))
    print(json.dumps(est, indent=1))


def code_hashes() -> dict[str, str]:
    return {
        f: hashlib.sha256((REPO / f).read_bytes()).hexdigest()
        for f in CODE
        if (REPO / f).exists()
    }


def stage_observe(config: DictConfig) -> None:
    from postprocessing.context_transplant_analysis import observe

    observe(config)


def stage_analyze(config: DictConfig) -> None:
    from postprocessing.context_transplant_analysis import analyze

    analyze(config)


STAGES = {
    "prepare": stage_prepare,
    "units": stage_units,
    "build": stage_build,
    "predict": stage_predict,
    "pilot_estimate": stage_pilot_estimate,
    "observe": stage_observe,
    "analyze": stage_analyze,
}


@with_cli_args(["+postprocessing=context_transplant"])
@hydra.main(config_path="../configs", config_name="postprocessing", version_base=None)
def main(config: DictConfig) -> None:
    OmegaConf.resolve(config)
    mlflow.set_tracking_uri(config.mlflow_tracking_uri)
    for stage in config.stages:
        print(f"== {stage}", flush=True)
        STAGES[stage](config)


if __name__ == "__main__":
    main()
