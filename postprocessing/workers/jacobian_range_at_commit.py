"""Worker of `postprocessing.context_paper.jacobian_range`, run on a worktree of the models' commit.

For each listed nucleus the gradient of its logit with respect to the token embedding (the input
of the first layer) of every nucleus of the crop, and with respect to every position. The norm of
the gradient per nucleus is its influence; the worker returns the influence summed over distance
bins, and the influence-weighted mean distance. One output per build shard of the crops.
"""

from pathlib import Path

import hydra
import worker_job
from context_transplant_at_commit import arrays
from context_transplant_heads_at_commit import Patches, efd_columns
from omegaconf import DictConfig
from receptive_field_inference_at_commit import Runner


def influences(model, inputs: dict, targets) -> tuple:
    """(targets, n) norms of d logit / d token embedding and d logit / d position."""
    import torch

    net = model.net
    embed = net.prepare_features
    leaf = {}

    def embedding(*args, **kwargs):
        leaf["x"] = embed(*args, **kwargs).detach().requires_grad_()
        return leaf["x"]

    net.prepare_features = embedding
    rows = []
    try:
        # The compiled attention allows one backward pass per forward pass.
        for t in targets:
            pos = inputs["pos"].detach().clone().requires_grad_()
            out = model({**inputs, "pos": pos})["nuclei"].squeeze(-1).ravel()
            grads = torch.autograd.grad(
                out[int(t)], (leaf["x"], pos), allow_unused=True
            )
            rows.append(
                [
                    torch.zeros(len(out), device=out.device)
                    if g is None
                    else g[: len(out)].float().norm(dim=-1)
                    for g in grads
                ]
            )
    finally:
        del net.prepare_features  # the class method again
    return tuple(torch.stack([r[i] for r in rows]) for i in range(2))


def distances(xy, targets, device):
    """(targets, n) distances in um from the listed nuclei to every nucleus of the crop.

    In double precision and from the differences of the coordinates. The product form that
    `torch.cdist` takes for many points loses the near distances of nuclei that lie far from the
    origin of their slide in single precision, and with the reduced precision of matrix products
    that the workers set on a GPU it loses them altogether.
    """
    import torch

    here = torch.as_tensor(xy, dtype=torch.float64, device=device)
    return torch.cdist(here[targets], here, compute_mode="donot_use_mm_for_euclid_dist")


def run(job: dict, slides, shard: int) -> None:
    import numpy as np
    import pandas as pd
    import torch

    a = arrays(job, ("xy", "feat", "key", "starts"))
    runner = Runner(job, slides)
    for model in runner.models:
        model.requires_grad_(False)
    # own patches join after the context layers: they are no part of the tokens taken here
    assert runner.orientation_only == runner.bbox, "a model with own patches"
    patches = Patches(runner, slides, a) if runner.bbox else None
    own = efd_columns(a["feat"].shape[1], int(runner.ds.efd_order))
    edges = torch.tensor(
        job["distance_bins_um"], dtype=torch.float64, device=runner.device
    )
    build = Path(job["build_dir"])
    for j in range(int(job["build_shards"])):
        if j % job["n_shards"] != shard:
            continue
        meta = pd.read_parquet(build / f"crops_{j}.parquet")
        meta = meta[meta["crop_id"].isin(job["crop_ids"])]
        with np.load(build / f"members_{j}.npz") as z:
            mem = {k: z[k] for k in ("gid", "src", "role")}
        rows = []
        for c in meta.itertuples():
            sl = slice(int(c.start), int(c.start) + int(c.length))
            gid, src, role = mem["gid"][sl], mem["src"][sl], mem["role"][sl]
            offset = np.array([c.offset_x, c.offset_y])
            exact = np.asarray(a["xy"][gid], np.float64) + src[:, None] * offset
            xy = exact.astype(np.float32)
            s = {"centroids": xy, "features": np.asarray(a["feat"][gid])[:, own]}
            if patches is not None:
                s["features"] = s["features"][:, -2:]
                s["bboxes"] = patches.read(gid)
            batch, order = runner.batch(s, np.arange(len(gid)))
            inputs = runner.inputs(batch)
            targets = np.flatnonzero(role[order] == 1)
            d = distances(exact[order], targets, runner.device)
            d[torch.arange(len(targets)), targets] = 0
            others = torch.ones_like(d, dtype=torch.bool)
            others[torch.arange(len(targets)), targets] = False
            which = torch.bucketize(d, edges[1:-1], right=True)
            for run_, model in zip(job["runs"], runner.models, strict=True):
                for of, w in zip(
                    ("tokens", "positions"),
                    influences(model, inputs, targets),
                    strict=True,
                ):
                    w = w.double()
                    total, rest = w.sum(1), (w * others).sum(1)
                    bins = torch.zeros(len(targets), len(edges) - 1, device=w.device)
                    bins = bins.double().scatter_add_(1, which, w * others)
                    table = {
                        "crop_id": int(c.crop_id),
                        "gid": gid[order][targets],
                        "name": run_["name"],
                        "influence_of": of,
                        "total": total.cpu().numpy(),
                        "own_share": (1 - rest / total).cpu().numpy(),
                        "range_others_um": ((w * d).sum(1) / rest).cpu().numpy(),
                        "range_um": ((w * d).sum(1) / total).cpu().numpy(),
                        "mean_distance_um": (d.sum(1) / others.sum(1)).cpu().numpy(),
                    }
                    for k in range(bins.shape[1]):
                        table[f"bin_{k}"] = (bins[:, k] / rest).cpu().numpy()
                    rows.append(pd.DataFrame(table))
        if rows:
            pd.concat(rows, ignore_index=True).to_parquet(
                Path(job["out_dir"]) / f"influence_{j}.parquet"
            )


@hydra.main(config_path="../../configs", config_name="worker", version_base=None)
def main(config: DictConfig) -> None:
    job, slides = worker_job.load(config)
    run(job, slides, config.shard)


if __name__ == "__main__":
    main()
