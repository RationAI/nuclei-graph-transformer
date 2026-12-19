"""Worker of `postprocessing.transplants.context_transplant_seams`, run on a worktree of an evaluation commit.

Mode `predict` is that of `context_transplant_at_commit`. Mode `build_variant` is its `build` with
options: `radii_um`, `d_min_factor` or `d_min_um` (clearance), `conditions`, and
    density_match  thin the donor to the number of removed nuclei; sparser donors are flagged
    identity       reinsert the host's own removed nuclei
    hull           keep the host nuclei inside the convex hull of the target

Crop ids are unique within one build only.
"""

import argparse
import json
import sys
import time
from pathlib import Path

from context_transplant_at_commit import (
    DONOR,
    HOST_NEAR,
    INSERTED_NEAR,
    OTHER,
    TARGET,
    Geometry,
    arrays,
    run_predict,
    zone_area_mm2,
)


def run_build_variant(job: dict, slides, shard: int) -> None:
    import numpy as np
    import pandas as pd
    from scipy.spatial import cKDTree
    from tqdm import tqdm

    geo = Geometry(job, slides)
    a = arrays(job, ("xy", "y", "starts", "cls"))
    hull_rule = bool(job.get("hull", False))
    starts = np.asarray(a["starts"])
    targets = pd.read_parquet(job["targets"])
    targets = targets[targets["unit"] % job["n_shards"] == shard]
    tmembers = pd.read_parquet(job["target_members"])
    tmembers = tmembers[tmembers["unit"].isin(targets["unit"])]
    by_target = {
        k: g["gid"].to_numpy() for k, g in tmembers.groupby(["unit", "target"])
    }
    identity = bool(job.get("identity", False))
    if not identity:
        donors = pd.read_parquet(job["donors"])
        donors = donors[donors["unit"].isin(targets["unit"])]
        if job.get("conditions"):
            donors = donors[donors["condition"].isin(job["conditions"])]
    radii = [float(r) for r in job["radii_um"]]
    r_max = max(radii)
    size = int(job["crop_size"])
    spill = float(job["spill_um"])
    factor = float(job.get("d_min_factor", 0.0))
    d_min_abs = job.get(
        "d_min_um"
    )  # a fixed clearance (um) instead of factor x median NN
    out = Path(job["out_dir"])

    meta, gids, srcs, roles = [], [], [], []
    n_members = 0
    t0 = time.time()

    def record(crop_id: int, info: dict, gid, src, role) -> None:
        nonlocal n_members
        meta.append(
            {"crop_id": crop_id, **info, "start": n_members, "length": len(gid)}
        )
        gids.append(gid.astype(np.int64))
        srcs.append(src.astype(np.int8))
        roles.append(role.astype(np.int8))
        n_members += len(gid)

    for t in tqdm(targets.itertuples(), total=len(targets), desc=f"build {shard}"):
        s = int(t.row)
        lo, hi = int(starts[s]), int(starts[s + 1])
        xy_h = np.asarray(a["xy"][lo:hi])
        y_h = np.asarray(a["y"][lo:hi])
        members = by_target[(t.unit, t.target)] - lo
        seed = int(t.seed) - lo
        is_t = np.zeros(hi - lo, bool)
        is_t[members] = True
        tree_t = cKDTree(xy_h[members])
        if hull_rule:
            import shapely

            hull = shapely.MultiPoint(xy_h[members]).convex_hull
            # host nuclei inside the hull stay (part of the focus; not scored as targets)
            in_hull = shapely.contains_xy(hull, xy_h[:, 0], xy_h[:, 1]) & ~is_t
        centre = xy_h[members].mean(0)
        d_h, _ = tree_t.query(xy_h, distance_upper_bound=r_max * 1.01 + 1)
        unmod = geo.crop(xy_h, seed, size)
        nn = cKDTree(xy_h[unmod]).query(xy_h[unmod], k=2)[0][:, 1]
        median_nn = float(np.median(nn))
        d_min = float(d_min_abs) if d_min_abs is not None else factor * median_nn
        base = {
            "unit": int(t.unit),
            "target": t.target,
            "row": s,
            "d_min_um": d_min,
            "median_nn_um": median_nn,
            "n_target": len(members),
        }
        role = np.where(
            is_t[unmod], TARGET, np.where(d_h[unmod] <= spill, HOST_NEAR, OTHER)
        )
        cid = int(t.unit) * 100 + (0 if t.target == "F" else 50)
        record(
            cid,
            {
                **base,
                "condition": "none",
                "R_um": 0.0,
                "donor_row": -1,
                "offset_x": 0.0,
                "offset_y": 0.0,
                "n_crop": len(unmod),
                "targets_in_crop": int(is_t[unmod].sum()),
            },
            lo + unmod,
            np.zeros(len(unmod)),
            role,
        )
        if identity:
            variants = [("I", s, np.zeros(2))]
        else:
            mine = donors[(donors["unit"] == t.unit) & (donors["target"] == t.target)]
            variants = [
                (
                    d.condition,
                    int(d.donor_row),
                    centre - np.asarray(a["xy"][int(d.donor_gid)]),
                )
                for d in mine.itertuples()
            ]
        for c_i, (cond, sd, offset) in enumerate(variants):
            dlo, dhi = int(starts[sd]), int(starts[sd + 1])
            xy_d = np.asarray(a["xy"][dlo:dhi])
            y_d = np.asarray(a["y"][dlo:dhi])
            c_d = np.asarray(a["cls"][dlo:dhi])
            xy_d2 = xy_d + offset
            d_d, _ = tree_t.query(xy_d2, distance_upper_bound=r_max * 1.01 + 1)
            own = (
                is_t if identity else np.zeros(dhi - dlo, bool)
            )  # the host's context only
            for r_i, R in enumerate(radii):
                remove = (~is_t) & (d_h <= R)
                drop = np.zeros(dhi - dlo, bool)
                if hull_rule:
                    remove &= ~in_hull  # the hull is not part of the replaced zone
                    dil = hull.buffer(
                        d_min
                    )  # donor nuclei inside the dilated hull dropped
                    drop = shapely.contains_xy(dil, xy_d2[:, 0], xy_d2[:, 1])
                keep = np.flatnonzero(~remove)
                ins = np.flatnonzero((d_d <= R) & (d_d >= d_min) & ~own & ~drop)
                match = {}
                if job.get("density_match"):
                    # thinning: a donor denser than the removed host context is thinned at random
                    # to the removed count (same zone, so the same density); a sparser donor
                    # cannot be matched (flagged; rejected in the analysis)
                    n_rem = int(remove.sum())
                    match = {
                        "n_inserted_before_matching": len(ins),
                        "matched": len(ins) >= n_rem,
                    }
                    if len(ins) > n_rem:
                        rng = np.random.default_rng(
                            [
                                int(job["match_seed"]),
                                int(t.unit),
                                int(t.target == "P"),
                                c_i,
                                r_i,
                            ]
                        )
                        ins = np.sort(rng.choice(ins, n_rem, replace=False))
                xy_m = np.concatenate([xy_h[keep], xy_d2[ins]])
                gid = np.concatenate([lo + keep, dlo + ins])
                src = np.r_[np.zeros(len(keep), np.int8), np.ones(len(ins), np.int8)]
                dist = np.r_[d_h[keep], d_d[ins]]
                tgt = np.r_[is_t[keep], np.zeros(len(ins), bool)]
                seed_m = int(np.searchsorted(keep, seed))
                assert keep[seed_m] == seed
                crop = geo.crop(xy_m, seed_m, size)
                near = dist[crop] <= spill
                role = np.where(
                    tgt[crop],
                    TARGET,
                    np.where(
                        near & (src[crop] == DONOR),
                        INSERTED_NEAR,
                        np.where(near, HOST_NEAR, OTHER),
                    ),
                )
                record(
                    cid + 1 + c_i * len(radii) + r_i,
                    {
                        **base,
                        "condition": cond,
                        "R_um": R,
                        "donor_row": sd,
                        "offset_x": float(offset[0]),
                        "offset_y": float(offset[1]),
                        "n_crop": len(crop),
                        "targets_in_crop": int(tgt[crop].sum()),
                        "zone_area_mm2": zone_area_mm2(xy_h[members], tree_t, R),
                        "n_removed": int(remove.sum()),
                        "n_removed_carcinoma": int((y_h[remove] == 1).sum()),
                        "n_inserted": len(ins),
                        "n_inserted_carcinoma": int((y_d[ins] == 1).sum()),
                        "n_inserted_in_crop": int((src[crop] == DONOR).sum()),
                        "n_inserted_labelled": int((c_d[ins] >= 1).sum()),
                        "n_inserted_stroma": int((c_d[ins] == 1).sum()),
                        **(
                            {
                                "n_host_in_hull": int(in_hull.sum()),
                                "n_donor_dropped_hull": int((drop & (d_d <= R)).sum()),
                            }
                            if hull_rule
                            else {}
                        ),
                        **match,
                    },
                    gid[crop],
                    src[crop],
                    role,
                )
    pd.DataFrame(meta).to_parquet(out / f"crops_{shard}.parquet")
    np.savez(
        out / f"members_{shard}.npz",
        gid=np.concatenate(gids),
        src=np.concatenate(srcs),
        role=np.concatenate(roles),
    )
    print(f"build_variant shard {shard}: {time.time() - t0:.0f} s", file=sys.stderr)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--job", required=True)
    parser.add_argument("--code-root", required=True)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--n-shards", type=int, default=1)
    args = parser.parse_args()

    import pandas as pd
    import torch

    import nuclei_graph

    root = Path(args.code_root).resolve()
    assert Path(nuclei_graph.__file__).resolve().is_relative_to(root), (
        f"nuclei_graph imported from {nuclei_graph.__file__}, not {root}"
    )
    job = json.loads(Path(args.job).read_text())
    job["n_shards"] = args.n_shards
    torch.set_float32_matmul_precision("high")
    slides = pd.read_parquet(job["slides"]).reset_index(drop=True)
    if job["mode"] == "build_variant":
        run_build_variant(job, slides, args.shard)
    else:
        run_predict(job, slides, args.shard)
    print(f"nuclei_graph from {Path(nuclei_graph.__file__).parent}", file=sys.stderr)


if __name__ == "__main__":
    main()
