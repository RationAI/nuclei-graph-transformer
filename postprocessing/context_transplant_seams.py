# ruff: noqa: N803  (symbols in text; W and R as in the text)
r"""Seam diagnostics and clearance sensitivity of the context transplants (POST HOC addendum).

Reuses the transplant run's code, commit, seeds, foci, pieces, donors and crops
(``postprocessing.context_transplant``, work folder ``<ct.out_dir>/main``); nothing is redesigned.

Stages:
    geometry: on the transplant run's crops (every condition x R and the unmodified crops), the
        radial density of the non-target nuclei in 10 um rings by distance from the nearest target
        nucleus (0 to R + 100 um), the nearest-neighbour distance in the 20 um bands around the
        inner seam (the target) and the outer seam (distance R), and the inner-seam gap (per target:
        median over its nuclei of the distance to the nearest non-target nucleus); the same at
        natural boundaries: small foci in their native context (the unmodified focus crops) and
        the edges of the 310 large foci (whole-slide nuclei). No inference.
    identity: R = 200 um, the context removed and the same nuclei reinserted through the insertion
        step (``context_transplant_seams_at_commit``, identity), with d_min disabled and with
        d_min = 0.8 x the median NN distance; logits of the proposed model.
    clearance: T1, S1, T2, S2 at R = 200 um with d_min = 0.5, 0.8, 1.2 x the median NN distance,
        same foci and donors; logits of the proposed model (three seeds).
    analyze: tables, figure, report (pass / fail per check); one MLflow run (experiment 37).
"""

import json
import multiprocessing as mp
from pathlib import Path

import hydra
import mlflow
import numpy as np
import pandas as pd
from numpy.typing import NDArray
from omegaconf import DictConfig, OmegaConf
from rationai.mlkit import with_cli_args
from scipy import ndimage
from scipy.spatial import cKDTree
from tqdm import tqdm

import postprocessing.context_transplant as ct_mod
import postprocessing.context_transplant_analysis as an
import postprocessing.receptive_field_radboud as rf


WORKER = "postprocessing/context_transplant_seams_at_commit.py"
CODE = (
    "postprocessing/context_transplant_seams.py",
    WORKER,
    "configs/postprocessing/context_transplant_seams.yaml",
    "postprocessing/context_transplant_seams_report.py",
    "postprocessing/context_transplant_seams_sham.py",
    "postprocessing/context_transplant_seams_extra.py",
    "postprocessing/context_transplant_seams_coverage.py",
    "postprocessing/context_transplant_thesis_numbers.py",
    "postprocessing/context_transplant_redraw.py",
    "visualization/context_transplant_seams_figure.py",
    *ct_mod.CODE,
)


def seams_dir(config: DictConfig, *parts: str) -> Path:
    return ct_mod.base_dir(config, "seams", *parts)


def main_dir(config: DictConfig, *parts: str) -> Path:
    return ct_mod.base_dir(config, "main", *parts)


# --------------------------------------------------------------------------
# geometry
# --------------------------------------------------------------------------


def ring_areas(xy_t: NDArray, r_max: float, width: float, px: float) -> NDArray:
    """Area (mm²) of the rings [k w, (k + 1) w) of distance to the nearest target nucleus."""
    lo = xy_t.min(0) - r_max - 2 * px
    shape = np.ceil((xy_t.max(0) + r_max + 2 * px - lo) / px).astype(int)
    grid = np.ones(shape, bool)
    ij = np.floor((xy_t - lo) / px).astype(int)
    grid[ij[:, 0], ij[:, 1]] = False
    d = (
        ndimage.distance_transform_edt(grid) * px
    )  # distance to the nearest target pixel centre
    n = int(np.ceil(r_max / width))
    k = np.floor(d / width).astype(np.int64)
    return np.bincount(k[k < n], minlength=n)[:n] * px * px / 1e6


def nuclei_rings(d: NDArray, r_max: float, width: float) -> NDArray:
    n = int(np.ceil(r_max / width))
    d = d[d < n * width]  # also drops inf (beyond a KD-tree query bound)
    k = np.floor(d / width).astype(np.int64)
    return np.bincount(k, minlength=n)[:n]


def bands(
    d: NDArray, is_t: NDArray, gap_t: NDArray, nn: NDArray, R: float, half: float
) -> dict:
    """NN distances in the inner and outer seam bands.

    Inner: non-target nuclei within `half` of the target and target nuclei within `half` of a
    non-target nucleus; outer: |d - R| <= half.
    """
    inner = np.r_[nn[(~is_t) & (d <= half)], nn[is_t][gap_t <= half]]
    out = {"inner": inner}
    if R > 0:
        out["outer"] = nn[(~is_t) & (np.abs(d - R) <= half)]
    return out


def _geometry_shard(args: tuple) -> tuple:
    """One build shard of the transplant run: per crop the profile, bands and inner gap."""
    build_dir, arrays_dir, j, radii, width, px, half, r_profile = args
    xy_all = np.load(Path(arrays_dir) / "xy.npy", mmap_mode="r")
    meta = pd.read_parquet(Path(build_dir) / f"crops_{j}.parquet")
    with np.load(Path(build_dir) / f"members_{j}.npz") as z:
        mem = {
            k: z[k] for k in ("gid", "src", "role")
        }  # read once: NpzFile re-reads per access
    prof_rows, band_rows, gap_rows = [], [], []
    areas: dict = {}
    for c in meta.itertuples():
        sl = slice(int(c.start), int(c.start) + int(c.length))
        gid, src, role = mem["gid"][sl], mem["src"][sl], mem["role"][sl]
        xy = np.asarray(xy_all[gid]) + src[:, None] * np.array([c.offset_x, c.offset_y])
        is_t = role == 1
        key = (int(c.unit), c.target)
        if key not in areas:
            areas.clear()
            areas[key] = ring_areas(xy[is_t], r_profile, width, px)
        d, _ = cKDTree(xy[is_t]).query(xy)
        nn = cKDTree(xy).query(xy, k=2)[0][:, 1]
        gap_t, _ = cKDTree(xy[~is_t]).query(xy[is_t])
        R = float(c.R_um)
        r_max = R + 100.0 if R > 0 else r_profile
        counts = nuclei_rings(d[~is_t], r_profile, width)
        n_r = int(np.ceil(r_max / width))
        info = {
            "unit": int(c.unit),
            "target": c.target,
            "condition": c.condition,
            "R_um": R,
            "row": int(c.row),
        }
        dens = counts[:n_r] / areas[key][:n_r]
        prof_rows.append({**info, "density": dens.astype(np.float32)})
        gap_rows.append(
            {
                **info,
                "inner_gap_um": float(np.median(gap_t)),
                "d_min_um": float(c.d_min_um),
            }
        )
        for R_b in [R] if R > 0 else [0.0, *radii]:
            for band, v in bands(d, is_t, gap_t, nn, R_b, half).items():
                if R == 0 and band == "outer":
                    band = f"outer_{R_b:g}"
                elif R == 0 and R_b > 0:
                    continue
                band_rows.append({**info, "band": band, "nn": v.astype(np.float32)})
    return prof_rows, band_rows, gap_rows


def large_foci_geometry(
    config: DictConfig, width: float, px: float, half: float, r_profile: float
) -> tuple[list, list, list]:
    """The same quantities at the edges of the 310 large foci, on the whole-slide nuclei."""
    data, ix = rf.test_data(config)
    xy = ct_mod.load_array(config, "xy", mmap=False)
    starts = ct_mod.load_array(config, "starts", mmap=False)
    foci = an.focus_groups(data, ix, "large")
    assert len(foci) == 310
    prof, band_rows, gaps = [], [], []
    for f in tqdm(foci, desc="large foci"):
        s = int(data["slide"][f[0]])
        lo, hi = int(starts[s]), int(starts[s + 1])
        xs = xy[lo:hi]
        assert (f >= lo).all() and (f < hi).all(), (
            "focus nuclei outside their slide's rows"
        )
        is_t = np.zeros(hi - lo, bool)
        is_t[f - lo] = True
        tree_t = cKDTree(xs[is_t])
        d, _ = tree_t.query(xs, distance_upper_bound=r_profile + 50)
        near = d <= r_profile + 30
        nn = cKDTree(xs).query(xs[near], k=2)[0][:, 1]
        gap_t, _ = cKDTree(xs[~is_t]).query(xs[is_t])
        info = {
            "unit": -1,
            "target": "L",
            "condition": "large focus edge",
            "R_um": 0.0,
            "row": s,
        }
        areas = ring_areas(xs[is_t], r_profile, width, px)
        dens = nuclei_rings(d[~is_t], r_profile, width) / areas
        prof.append({**info, "density": dens.astype(np.float32)})
        edge = gap_t <= half
        gaps.append(
            {
                **info,
                "inner_gap_um": float(np.median(gap_t)),
                "inner_gap_edge_um": float(np.median(gap_t[edge]))
                if edge.any()
                else np.nan,
                "d_min_um": np.nan,
            }
        )
        is_t_n = is_t[near]
        # gaps of the target nuclei inside `near`, in their order (gap_t is in xs[is_t] order)
        pos = np.searchsorted(np.flatnonzero(is_t), np.flatnonzero(near)[is_t_n])
        v = bands(d[near], is_t_n, gap_t[pos], nn, 0.0, half)["inner"]
        band_rows.append({**info, "band": "inner", "nn": v.astype(np.float32)})
    return prof, band_rows, gaps


def stage_geometry(config: DictConfig) -> None:
    sc = config.seams
    out = seams_dir(config, "geometry")
    radii = [float(r) for r in config.ct.radii_um]
    r_profile = max(radii) + 100.0
    width, px, half = float(sc.ring_um), float(sc.pixel_um), float(sc.band_um)
    jobs = [
        (
            str(main_dir(config, "build")),
            str(ct_mod.arrays_dir(config)),
            j,
            radii,
            width,
            px,
            half,
            r_profile,
        )
        for j in range(int(config.ct.shards_cpu))
    ]
    with mp.get_context("spawn").Pool(int(sc.workers)) as pool:
        parts = list(
            tqdm(
                pool.imap_unordered(_geometry_shard, jobs),
                total=len(jobs),
                desc="geometry",
            )
        )
    prof = [r for p in parts for r in p[0]]
    band_rows = [r for p in parts for r in p[1]]
    gaps = [r for p in parts for r in p[2]]
    lp, lb, lg = large_foci_geometry(config, width, 2.0, half, r_profile)
    prof += lp
    band_rows += lb
    gaps += lg
    pd.to_pickle(
        {"profiles": prof, "bands": band_rows, "gaps": pd.DataFrame(gaps)},
        out / "geometry.pkl",
    )
    print(f"geometry: {len(prof)} profiles, {len(band_rows)} bands")


# --------------------------------------------------------------------------
# inference variants
# --------------------------------------------------------------------------


def run_variant(
    config: DictConfig, name: str, extra: dict, seeds: tuple = an.SEEDS
) -> None:
    """Build and predict one variant (R = 200 um) with the proposed model's given seeds."""
    ct = config.ct
    units_dir = main_dir(config, "units")
    build = seams_dir(config, "variants", name, "build")
    preds = seams_dir(config, "variants", name, "predictions")
    data, _ = rf.test_data(config)
    params = ct_mod.dataset_params(config)
    ct_mod.WORKER = (
        WORKER  # the addendum's worker (imports the transplant worker unchanged)
    )
    if not any(build.glob("crops_*.parquet")):
        job = {
            "mode": "build_variant",
            "slides": ct_mod.slides_table(config, data),
            "arrays": str(ct_mod.arrays_dir(config)),
            "targets": str(units_dir / "targets.parquet"),
            "target_members": str(units_dir / "target_members.parquet"),
            "donors": str(units_dir / "donors.parquet"),
            "radii_um": [float(config.seams.radius_um)],
            "crop_size": int(ct.crop_size),
            "spill_um": float(ct.spill_um),
            "out_dir": str(build),
            **params,
            **extra,
        }
        ct_mod.run_worker(
            config, str(ct.commit), job, f"seams_build_{name}", int(ct.shards_cpu)
        )
    if not any(preds.glob("logits_*.parquet")):
        models = ct_mod.model_table(config)
        main = models[models["name"].isin([f"main_{s}" for s in seeds])]
        assert len(main) == len(seeds), main
        job = {
            "mode": "predict",
            "tag": str(ct.commit),
            "slides": ct_mod.slides_table(config, data),
            "arrays": str(ct_mod.arrays_dir(config)),
            "build_dir": str(build),
            "build_shards": int(ct.shards_cpu),
            "groups": [
                {
                    "name": "main",
                    "radii_um": [
                        0.0,
                        *extra.get("radii_um", [float(config.seams.radius_um)]),
                    ],
                    "runs": [
                        {"checkpoint": r.checkpoint, "config": r.config, "name": r.name}
                        for r in main.itertuples()
                    ],
                }
            ],
            "feature_check": ct_mod.feature_check_file(config, data),
            "example_crops": [],
            "out_dir": str(preds),
            **params,
        }
        ct_mod.run_worker(
            config, str(ct.commit), job, f"seams_predict_{name}", int(ct.shards_gpu)
        )


def stage_identity(config: DictConfig) -> None:
    # one seed (seed 0), as specified
    run_variant(
        config, "identity_no_dmin", {"identity": True, "d_min_factor": 0.0}, (0,)
    )
    run_variant(
        config, "identity_dmin_0.8", {"identity": True, "d_min_factor": 0.8}, (0,)
    )


def stage_clearance(config: DictConfig) -> None:
    """T1, S1, T2, S2 at R = 200 um with fixed clearances (um), three seeds; then the inner gaps.

    POST HOC deviation: the pre-specified multipliers (0.5, 0.8, 1.2 x median NN) were replaced by
    fixed clearances calibrated on the geometry of item 1 (native inner gaps), not on outcomes.
    """
    sc = config.seams
    for c in sc.clearances_um:
        name = f"clearance_{float(c):g}um"
        run_variant(config, name, {"d_min_um": float(c)})
        variant_gaps(config, name)


def variant_gaps(config: DictConfig, name: str) -> None:
    sc = config.seams
    out = seams_dir(config, "variants", name) / "inner_gaps.parquet"
    if out.exists():
        return
    R = float(sc.radius_um)
    jobs = [
        (
            str(seams_dir(config, "variants", name, "build")),
            str(ct_mod.arrays_dir(config)),
            j,
            [R],
            float(sc.ring_um),
            float(sc.pixel_um),
            float(sc.band_um),
            R + 100.0,
        )
        for j in range(int(config.ct.shards_cpu))
    ]
    with mp.get_context("spawn").Pool(int(sc.workers)) as pool:
        parts = list(pool.imap_unordered(_geometry_shard, jobs))
    pd.DataFrame([r for p in parts for r in p[2]]).to_parquet(out)


def density_clearance(config: DictConfig) -> tuple[float, dict]:
    """The fixed clearance whose inner gaps are closest to native (geometry only, no outcomes)."""
    geo = pd.read_pickle(seams_dir(config, "geometry") / "geometry.pkl")["gaps"]
    native = geo[geo["condition"] == "none"].groupby("target")["inner_gap_um"].median()
    dev = {}
    for c in config.seams.clearances_um:
        g = pd.read_parquet(
            seams_dir(config, "variants", f"clearance_{float(c):g}um")
            / "inner_gaps.parquet"
        )
        g = g[g["condition"] != "none"]
        med = g.groupby(["condition", "target"])["inner_gap_um"].median()
        dev[float(c)] = float(
            np.mean([abs(v - native[t]) for (_, t), v in med.items()])
        )
    return min(dev, key=dev.get), dev


def stage_density(config: DictConfig) -> None:
    """Density matching at R = 200 um (thinning; sparser donors rejected in the analysis)."""
    c, dev = density_clearance(config)
    print(
        f"density matching at the clearance {c:g} um (mean |gap - native|: {dev})",
        flush=True,
    )
    run_variant(
        config,
        "density_match",
        {
            "d_min_um": c,
            "density_match": True,
            "match_seed": int(config.seams.match_seed),
        },
    )
    variant_gaps(config, "density_match")
    (seams_dir(config, "variants", "density_match") / "choice.json").write_text(
        json.dumps({"clearance_um": c, "mean_abs_gap_deviation_um": dev}, indent=1)
    )


def variant_pairs(config: DictConfig, name: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Target nuclei of a variant with their logits in its unmodified crop (and seed means)."""
    d = seams_dir(config, "variants", name)
    n = int(config.ct.shards_cpu)
    meta = pd.concat(
        [pd.read_parquet(d / "build" / f"crops_{j}.parquet") for j in range(n)],
        ignore_index=True,
    )
    assert meta["crop_id"].is_unique
    logits = pd.concat(
        [
            pd.read_parquet(
                d / "predictions" / f"logits_{config.ct.commit}_{j}.parquet"
            )
            for j in range(n)
        ],
        ignore_index=True,
    )
    # the seeds predicted for the variant (identity: seed 0 only; clearance: all three)
    cols = [f"main_{s}" for s in an.SEEDS if f"main_{s}" in logits]
    assert cols and not logits[cols].isna().any().any(), name
    logits["z_main"] = logits[cols].to_numpy(np.float64).mean(1)
    return an.paired(logits, meta), meta


# --------------------------------------------------------------------------
# entry
# --------------------------------------------------------------------------


def stage_sham(config: DictConfig) -> None:
    """Sham diagnosis from the transplant run's stored outputs (no inference)."""
    import postprocessing.context_transplant_seams_sham as sh
    from visualization.context_transplant_seams_figure import dose_response_figure

    level = float(config.rf.ci_level)
    res = seams_dir(config, "results")
    data, ix = rf.test_data(config)
    W = rf.resample_weights(config, data, ix)
    th = ct_mod.thresholds(config)
    meta = an.load_crops(config)
    logits = an.seed_means(an.load_logits(config, ct_mod.model_table(config)))
    pt = an.paired(logits, meta)
    del logits
    st = an.target_stats(pt, "main", th["mean"]["main"])
    del pt
    u = sh.unit_table(st, meta)
    # the regression replicates at the original sample reproduce the point estimate
    g = u[(u["R_um"] == 200.0) & np.isfinite(u["dshare"])]
    i1, s1 = sh.wls_reps(
        g["dshare"].to_numpy(float),
        g["dlogit"].to_numpy(float),
        g["row"].to_numpy(),
        np.ones((1, W.shape[1])),
    )
    s0, i0 = np.polyfit(g["dshare"], g["dlogit"], 1)
    assert abs(i1[0] - i0) < 1e-8 and abs(s1[0] - s0) < 1e-8, (i1, i0, s1, s0)
    u.to_parquet(
        seams_dir(config, "cache") / "sham_units.parquet"
    )  # per unit: not logged
    dose = sh.dose_summary(u)
    reg = sh.regression_table(u, W, level, ["R_um"])
    s2 = sh.s2_table(pd.read_csv(main_dir(config, "results") / "scores.csv"))
    for name, df in (
        ("sham_s2.csv", s2),
        ("sham_dose.csv", dose),
        ("sham_dose_response_pooled.csv", reg),
    ):
        df.to_csv(res / name, index=False)
    dose_response_figure(
        str(config.ct.style_dir),
        u,
        reg,
        [200.0, 450.0],
        res / "context_transplant_dose_response.pdf",
    )
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        for df in (s2, dose, reg):
            print(df.round(4).to_string())


def stage_analyze(config: DictConfig) -> None:
    from postprocessing.context_transplant_seams_report import analyze

    analyze(config)


STAGES = {
    "geometry": stage_geometry,
    "sham": stage_sham,
    "identity": stage_identity,
    "clearance": stage_clearance,
    "density": stage_density,
    "gleason": lambda c: __import__(
        "postprocessing.context_transplant_seams_extra", fromlist=["x"]
    ).stage_gleason(c),
    "hull_geometry": lambda c: __import__(
        "postprocessing.context_transplant_seams_extra", fromlist=["x"]
    ).stage_hull_geometry(c),
    "hull": lambda c: __import__(
        "postprocessing.context_transplant_seams_extra", fromlist=["x"]
    ).stage_hull(c),
    "stromal": lambda c: __import__(
        "postprocessing.context_transplant_seams_extra", fromlist=["x"]
    ).stage_stromal(c),
    "coverage": lambda c: __import__(
        "postprocessing.context_transplant_seams_coverage", fromlist=["x"]
    ).stage_coverage(c),
    "figures": lambda c: __import__(
        "postprocessing.context_transplant_redraw", fromlist=["x"]
    ).stage_figures(c),
    "analyze": stage_analyze,
}


@with_cli_args(["+postprocessing=context_transplant_seams"])
@hydra.main(config_path="../configs", config_name="postprocessing", version_base=None)
def main(config: DictConfig) -> None:
    OmegaConf.resolve(config)
    mlflow.set_tracking_uri(config.mlflow_tracking_uri)
    for stage in config.stages:
        print(f"== {stage}", flush=True)
        STAGES[stage](config)


if __name__ == "__main__":
    main()
