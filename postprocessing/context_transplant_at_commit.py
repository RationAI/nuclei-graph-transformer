"""Context transplants (POST HOC): feature cache, tumour pieces, modified crops and their logits, at a commit.

Run by ``postprocessing.context_transplant`` in subprocesses whose ``PYTHONPATH`` starts with a git
worktree of an evaluation commit, so that the ``nuclei_graph`` imported here is that commit's
(asserted with ``--code-root``). The slide geometry, EFD features, crop growth and forward pass are
those of ``receptive_field_inference_at_commit`` (``Runner``: ``PredictionDataset`` geometry and EFD
features, the commit's own ``get_crop_indices``, ``GraphCollator(predict=True)``, one sample per
batch, TF32 matmuls), imported from it unchanged.

Global arrays (``arrays`` in the job, one row per test nucleus in the split order of
``small_foci_radboud.load_split``: slide row, then key): ``key.npy``, ``xy.npy`` (centroids in um as
``PredictionDataset.get_centroids``), ``feat.npy`` (EFD features), ``y.npy`` (label), ``starts.npy``
(first row of each slide).

Modes (``mode`` in the job):

``features``: per slide, keys, centroids and EFD features exactly as ``Runner.slide`` ->
    ``<out_dir>/slide_<row>.npz``; asserts that the id order is the key order.
``pieces``: per unit, a tumour piece grown with ``get_crop_indices`` (Delaunay graph, best-first,
    alpha of training) from the piece seed; its growth order is cut after the m-th carcinoma
    nucleus (m = the paired focus's carcinoma nuclei); P = the carcinoma nuclei of that prefix.
``build``: per unit and target (focus F or piece P), the unmodified 4,096-nucleus crop from the
    target's seed, d_min = factor x median nearest-neighbour distance in it, and for every
    condition (donor) and radius R the replacement (remove the non-target nuclei within R of the
    nearest target nucleus; translate the donor tissue so the donor core lands on the target's
    centroid, no rotation; insert the translated donor nuclei within R of the nearest target
    nucleus and not closer than d_min to it) followed by the 4,096-nucleus crop of the modified
    slide from the same seed. Writes the crop members (global row, source, role) in growth order
    and the delivered dose.
``predict``: logits of the crops' nuclei for every model group of the commit; keeps the target
    nuclei and the nuclei within ``spill_um`` of the target (roles > 0) and, for the example
    crops, every nucleus.

Only standard-library and third-party modules are imported at module level (the
``nuclei_graph`` of the worktree is imported inside the functions).
"""

import argparse
import json
import sys
import time
from pathlib import Path

from receptive_field_inference_at_commit import Runner


# member roles in a crop
OTHER, TARGET, INSERTED_NEAR, HOST_NEAR = 0, 1, 2, 3
HOST, DONOR = 0, 1


class Geometry:
    """The commit's PredictionDataset (geometry, EFD features, crop growth) without models."""

    def __init__(self, job: dict, slides) -> None:
        import inspect

        from nuclei_graph.data.datasets.crop.prediction import PredictionDataset

        kw = {
            "embedding_mode": job["embedding_mode"],
            "alpha": float(job["alpha"]),
            "efd_order": int(job["efd_order"]),
        }
        accepted = inspect.signature(PredictionDataset).parameters
        self.ds = PredictionDataset(
            slides, **{k: v for k, v in kw.items() if k in accepted}
        )
        assert self.ds.alpha == float(job["alpha"])
        self.ds.full_slide = False  # crops: get_crop_indices grows a component

    def crop(self, xy, seed: int, size: int):
        """get_crop_indices on float32 centroids, the dtype of PredictionDataset.get_centroids."""
        import numpy as np

        return self.ds.get_crop_indices(
            np.asarray(xy, np.float32), [int(seed)], int(size)
        )


def arrays(job: dict, names=("key", "xy", "feat", "y", "starts")) -> dict:
    import numpy as np

    d = Path(job["arrays"])
    return {n: np.load(d / f"{n}.npy", mmap_mode="r") for n in names}


# --------------------------------------------------------------------------
# features
# --------------------------------------------------------------------------


def run_features(job: dict, slides, shard: int) -> None:
    import numpy as np
    from tqdm import tqdm

    geo = Geometry(job, slides)
    out = Path(job["out_dir"])
    for row in tqdm(slides.itertuples(), total=len(slides), desc=f"features {shard}"):
        path = out / f"slide_{row.row}.npz"
        if path.exists():
            continue
        s = Runner.slide(geo, row)  # Runner.slide only uses self.ds
        keys = s["keys"]
        assert (keys[1:] > keys[:-1]).all(), "id order is not the key order"
        np.savez(
            path.with_suffix(".tmp.npz"),
            key=keys,
            xy=np.asarray(s["centroids"], np.float64),
            feat=np.asarray(s["features"], np.float32),
        )
        path.with_suffix(".tmp.npz").rename(path)


# --------------------------------------------------------------------------
# pieces
# --------------------------------------------------------------------------


def run_pieces(job: dict, slides, shard: int) -> None:
    import numpy as np
    import pandas as pd
    from tqdm import tqdm

    geo = Geometry(job, slides)
    a = arrays(job, ("xy", "y", "starts"))
    units = pd.read_parquet(job["units"])
    units = units.iloc[shard :: job["n_shards"]]
    rows, members = [], []
    for u in tqdm(units.itertuples(), total=len(units), desc=f"pieces {shard}"):
        lo, hi = int(a["starts"][u.piece_row]), int(a["starts"][u.piece_row + 1])
        xy = np.asarray(a["xy"][lo:hi])
        y = np.asarray(a["y"][lo:hi])
        seed = int(u.piece_seed) - lo
        assert y[seed] == 1
        for size in job["grow_sizes"]:
            order = geo.crop(xy, seed, min(int(size), hi - lo))
            cum = np.cumsum(y[order] == 1)
            if cum[-1] >= u.m:
                break
        assert cum[-1] >= u.m, f"unit {u.unit}: piece too small"
        end = int(np.searchsorted(cum, u.m)) + 1  # prefix up to the m-th carcinoma nucleus
        prefix = order[:end]
        piece = prefix[y[prefix] == 1]
        assert len(piece) == u.m and order[0] == seed
        rows.append(
            {
                "unit": u.unit,
                "grown": end,
                "grown_benign": int(end - len(piece)),
                "grow_size": int(size),
            }
        )
        members.append(
            pd.DataFrame({"unit": u.unit, "gid": (lo + piece).astype(np.int64)})
        )
    out = Path(job["out_dir"])
    pd.DataFrame(rows).to_parquet(out / f"pieces_meta_{shard}.parquet")
    pd.concat(members, ignore_index=True).to_parquet(out / f"pieces_{shard}.parquet")


# --------------------------------------------------------------------------
# build
# --------------------------------------------------------------------------


def zone_area_mm2(xy_target, tree, radius: float) -> float:
    """Area of the union of discs of `radius` around the target nuclei (grid, step radius / 100)."""
    import numpy as np

    h = radius / 100.0
    lo = xy_target.min(0) - radius - h
    hi = xy_target.max(0) + radius + h
    gx = np.arange(lo[0], hi[0], h) + h / 2
    gy = np.arange(lo[1], hi[1], h) + h / 2
    pts = np.stack(np.meshgrid(gx, gy, indexing="ij"), -1).reshape(-1, 2)
    d, _ = tree.query(pts, distance_upper_bound=radius * 1.0001)
    return float((d <= radius).sum() * h * h / 1e6)


def run_build(job: dict, slides, shard: int) -> None:
    import numpy as np
    import pandas as pd
    from scipy.spatial import cKDTree
    from tqdm import tqdm

    geo = Geometry(job, slides)
    a = arrays(job, ("xy", "y", "starts"))
    starts = np.asarray(a["starts"])
    targets = pd.read_parquet(job["targets"])
    targets = targets[targets["unit"] % job["n_shards"] == shard]
    tmembers = pd.read_parquet(job["target_members"])
    tmembers = tmembers[tmembers["unit"].isin(targets["unit"])]
    by_target = {k: g["gid"].to_numpy() for k, g in tmembers.groupby(["unit", "target"])}
    donors = pd.read_parquet(job["donors"])
    donors = donors[donors["unit"].isin(targets["unit"])]
    radii = [float(r) for r in job["radii_um"]]
    r_max = max(radii)
    size = int(job["crop_size"])
    spill = float(job["spill_um"])
    factor = float(job["d_min_factor"])
    out = Path(job["out_dir"])

    meta, gids, srcs, roles = [], [], [], []
    n_members = 0
    t0 = time.time()

    def record(crop_id: int, info: dict, gid, src, role) -> None:
        nonlocal n_members
        meta.append({"crop_id": crop_id, **info, "start": n_members, "length": len(gid)})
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
        assert (members >= 0).all() and (members < hi - lo).all() and seed in set(members)
        is_t = np.zeros(hi - lo, bool)
        is_t[members] = True
        tree_t = cKDTree(xy_h[members])
        centre = xy_h[members].mean(0)
        r_target = float(np.linalg.norm(xy_h[members] - centre, axis=1).max())
        d_h, _ = tree_t.query(xy_h, distance_upper_bound=r_max * 1.01 + 1)

        unmod = geo.crop(xy_h, seed, size)
        nn = cKDTree(xy_h[unmod]).query(xy_h[unmod], k=2)[0][:, 1]
        d_min = factor * float(np.median(nn))
        base = {
            "unit": int(t.unit),
            "target": t.target,
            "row": s,
            "d_min_um": d_min,
            "r_target_um": r_target,
            "n_target": len(members),
        }
        role = np.where(is_t[unmod], TARGET, np.where(d_h[unmod] <= spill, HOST_NEAR, OTHER))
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
                "crop_radius_um": float(
                    np.linalg.norm(xy_h[unmod] - xy_h[seed], axis=1).max()
                ),
                "targets_in_crop": int(is_t[unmod].sum()),
            },
            lo + unmod,
            np.zeros(len(unmod)),
            role,
        )
        areas = {R: zone_area_mm2(xy_h[members], tree_t, R) for R in radii}
        mine = donors[(donors["unit"] == t.unit) & (donors["target"] == t.target)]
        for c_i, d in enumerate(mine.itertuples()):
            sd = int(d.donor_row)
            dlo, dhi = int(starts[sd]), int(starts[sd + 1])
            assert sd != s
            xy_d = np.asarray(a["xy"][dlo:dhi])
            y_d = np.asarray(a["y"][dlo:dhi])
            offset = centre - np.asarray(a["xy"][int(d.donor_gid)])
            xy_d2 = xy_d + offset
            d_d, _ = tree_t.query(xy_d2, distance_upper_bound=r_max * 1.01 + 1)
            for r_i, R in enumerate(radii):
                remove = (~is_t) & (d_h <= R)
                keep = np.flatnonzero(~remove)
                ins = np.flatnonzero((d_d <= R) & (d_d >= d_min))
                xy_m = np.concatenate([xy_h[keep], xy_d2[ins]])
                gid = np.concatenate([lo + keep, dlo + ins])
                src = np.r_[np.zeros(len(keep), np.int8), np.ones(len(ins), np.int8)]
                dist = np.r_[d_h[keep], d_d[ins]]
                tgt = np.r_[is_t[keep], np.zeros(len(ins), bool)]
                seed_m = int(np.searchsorted(keep, seed))
                assert keep[seed_m] == seed
                crop = geo.crop(xy_m, seed_m, size)
                in_crop_ins = int((src[crop] == DONOR).sum())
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
                        "condition": d.condition,
                        "R_um": R,
                        "donor_row": sd,
                        "offset_x": float(offset[0]),
                        "offset_y": float(offset[1]),
                        "n_crop": len(crop),
                        "crop_radius_um": float(
                            np.linalg.norm(xy_m[crop] - xy_m[seed_m], axis=1).max()
                        ),
                        "targets_in_crop": int(tgt[crop].sum()),
                        "zone_area_mm2": areas[R],
                        "n_removed": int(remove.sum()),
                        "n_removed_carcinoma": int((y_h[remove] == 1).sum()),
                        "n_inserted": len(ins),
                        "n_inserted_carcinoma": int((y_d[ins] == 1).sum()),
                        "n_inserted_in_crop": in_crop_ins,
                        "n_inserted_near": int((d_d[ins] <= spill).sum()),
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
    print(f"build shard {shard}: {time.time() - t0:.0f} s", file=sys.stderr)


# --------------------------------------------------------------------------
# predict
# --------------------------------------------------------------------------


def run_predict(job: dict, slides, shard: int) -> None:
    """Build shards j with j % n_shards == shard; one output per build shard."""
    import numpy as np
    import pandas as pd
    from tqdm import tqdm

    a = arrays(job, ("xy", "feat"))
    build = Path(job["build_dir"])
    groups = []
    for g in job["groups"]:
        runner = Runner({**job, "runs": g["runs"]}, slides)
        groups.append((g, runner))
    check = job.get("feature_check")
    if check:  # the cached features = this commit's features of the same polygons
        ref = np.load(check)
        f = groups[0][1].ds.get_efd_features(
            ref["polygons"], float(ref["mpp_x"]), float(ref["mpp_y"])
        )
        assert np.array_equal(f, ref["feat"]), "EFD features differ from the cache"
    examples = set(job.get("example_crops", []))
    out = Path(job["out_dir"])
    tag = job["tag"]
    for j in range(int(job["build_shards"])):
        if j % job["n_shards"] != shard:
            continue
        done = out / f"logits_{tag}_{j}.parquet"
        if done.exists():
            continue
        meta = pd.read_parquet(build / f"crops_{j}.parquet")
        if job.get("crop_ids") is not None:
            meta = meta[meta["crop_id"].isin(job["crop_ids"])]
        with np.load(build / f"members_{j}.npz") as z:
            mem = {k: z[k] for k in ("gid", "src", "role")}  # read once: NpzFile re-reads per access
        rows, ex_rows = [], []
        t0 = time.time()
        for c in tqdm(meta.itertuples(), total=len(meta), desc=f"predict {tag} {j}"):
            sl = slice(int(c.start), int(c.start) + int(c.length))
            gid, src, role = mem["gid"][sl], mem["src"][sl], mem["role"][sl]
            offset = np.array([c.offset_x, c.offset_y])
            # float32 as PredictionDataset.get_centroids (the host rows are exactly its values)
            xy = (np.asarray(a["xy"][gid]) + src[:, None] * offset).astype(np.float32)
            feat = np.asarray(a["feat"][gid])
            s = {"centroids": xy, "features": feat}
            keep = role > 0
            cols = {}
            for g, runner in groups:
                if float(c.R_um) not in [float(r) for r in g["radii_um"]]:
                    continue
                z = runner.logits(s, np.arange(len(gid)))
                for m, run in enumerate(g["runs"]):
                    cols[run["name"]] = z[m]
                if g["name"] == job.get("example_group") and int(c.crop_id) in examples:
                    ex_rows.append(
                        pd.DataFrame(
                            {
                                "crop_id": int(c.crop_id),
                                "gid": gid,
                                "src": src,
                                "role": role,
                                "x": xy[:, 0],
                                "y": xy[:, 1],
                                **{r["name"]: z[m] for m, r in enumerate(g["runs"])},
                            }
                        )
                    )
            if not cols:
                continue
            rows.append(
                pd.DataFrame(
                    {
                        "crop_id": np.full(int(keep.sum()), int(c.crop_id), np.int64),
                        "gid": gid[keep],
                        "src": src[keep],
                        "role": role[keep],
                        **{k: v[keep].astype(np.float32) for k, v in cols.items()},
                    }
                )
            )
        if ex_rows:
            pd.concat(ex_rows, ignore_index=True).to_parquet(
                out / f"examples_{tag}_{j}.parquet"
            )
        tmp = done.with_suffix(".tmp.parquet")
        pd.concat(rows, ignore_index=True).to_parquet(tmp)
        tmp.rename(done)
        print(f"predict {tag} build shard {j}: {time.time() - t0:.0f} s", file=sys.stderr)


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
    mode = job["mode"]
    if mode == "features":
        mine = slides.iloc[args.shard :: args.n_shards].reset_index(drop=True)
        run_features(job, mine, args.shard)
    elif mode == "pieces":
        run_pieces(job, slides, args.shard)
    elif mode == "build":
        run_build(job, slides, args.shard)
    else:
        run_predict(job, slides, args.shard)
    print(f"nuclei_graph from {Path(nuclei_graph.__file__).parent}", file=sys.stderr)


if __name__ == "__main__":
    main()
