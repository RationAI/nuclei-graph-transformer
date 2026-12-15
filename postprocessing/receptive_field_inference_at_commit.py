"""Crop and whole-slide logits, attention and input gradients of checkpoints, at a given commit.

Run by ``postprocessing.receptive_field_radboud`` in subprocesses whose ``PYTHONPATH`` starts
with a git worktree of the evaluation runs' commit, so that the ``nuclei_graph`` imported here is
that commit's (asserted with ``--code-root``). The forward pass mirrors
``postprocessing/nucleus_inference_at_commit.py`` (``PredictionDataset`` geometry and EFD features,
``GraphCollator(predict=True)``, one sample per batch, TF32 matmuls).

Job (``--job``, JSON): ``slides`` (parquet: ``row`` = slide row of the split, and the dataset's
metadata columns), ``runs`` (list of {"checkpoint", "config"}), ``device``, ``out_dir``, ``mode``.

``mode = "crops"`` also takes ``regions`` (parquet: region, row, seed_key), ``interest``
(parquet: region, key) and ``sizes``. Per slide: the whole-slide logits of every nucleus, then
per region and size N a crop grown by the commit's own ``get_crop_indices`` from the seed nucleus
(the training procedure with a single valid seed: deterministic), and the crop logits of the
region's ``interest`` nuclei inside the crop. Outputs per shard: ``whole_<shard>.parquet`` (row,
key, logit_<m>), ``crops_<shard>.parquet`` (region, size, key, logit_<m>) and
``crop_meta_<shard>.parquet`` (region, size, crop_n, slide_n, radius_um, seed_in_crop).

``mode = "probe"`` takes ``sample`` (parquet: row, key, group) and ``distance_bins_um``. Per
sampled nucleus i and layer: the attention probabilities over the keys (head mean), rebuilt as
softmax(q_i k_j / sqrt(d)) over the keys the block mask admits, with the multiplicity the kernel
uses (a key block in both the partial and the full list counts twice); checked against the
attention output at i. Then the input gradient d z_i / d x_j at the output of ``input_proj`` (the
input tokens), mean |.| over the token's dimensions, summed per distance bin. Outputs:
``attention_<shard>.parquet`` (row, key, group, layer, model, mean_um, q_um, ...) and
``gradients_<shard>.parquet`` (row, key, group, model, bin sums and counts).
Only standard-library and third-party modules are imported at module level.
"""

import argparse
import inspect
import json
import sys
import time
from pathlib import Path


DATA_KEYS = ("block_size", "k", "context")


def nucleus_keys(ids):  # as postprocessing.bootstrap_sources.nucleus_keys
    import numpy as np

    ids = np.asarray(ids).astype(str)
    assert np.char.str_len(ids).min(initial=64) == 64, "unexpected nucleus id format"
    prefix = "".join(s[:16] for s in ids)
    return np.frombuffer(bytes.fromhex(prefix), dtype=">u8").astype(np.uint64)


class Runner:
    """Models of one commit, the dataset helpers and the collator of their configuration."""

    def __init__(self, job: dict, slides) -> None:
        import torch
        import yaml
        from hydra.utils import instantiate

        from nuclei_graph.data.datamodules.collator import GraphCollator
        from nuclei_graph.data.datasets.crop.prediction import PredictionDataset

        self.device = job["device"]
        cfgs = [yaml.safe_load(Path(r["config"]).read_text()) for r in job["runs"]]
        d = cfgs[0]["data"]
        for c in cfgs[1:]:
            assert {k: c["data"][k] for k in DATA_KEYS} == {k: d[k] for k in DATA_KEYS}
            same = {k: v for k, v in c["data"]["dataset"].items() if k != "_target_"}
            assert same == {k: v for k, v in d["dataset"].items() if k != "_target_"}
        assert d["dataset"]["embedding_mode"] == "efd", "EFD features only"
        self.models = []
        for r, cfg in zip(job["runs"], cfgs, strict=True):
            model = instantiate(cfg["model"])
            state = torch.load(r["checkpoint"], map_location="cpu", weights_only=False)
            model.load_state_dict(state["state_dict"])
            self.models.append(model.eval().to(self.device))
        kw = {
            "embedding_mode": d["dataset"]["embedding_mode"],
            "alpha": float(job["alpha"]),
            "efd_order": d["dataset"]["efd_order"],
        }
        accepted = inspect.signature(PredictionDataset).parameters
        self.ds = PredictionDataset(
            slides, **{k: v for k, v in kw.items() if k in accepted}
        )
        assert self.ds.alpha == float(job["alpha"])
        self.ds.full_slide = False  # crops: get_crop_indices grows a component
        self.collate = GraphCollator(
            block_size=d["block_size"], k=d["k"], predict=True, context=d["context"]
        )
        self.block_size = int(d["block_size"])

    def slide(self, row) -> dict:
        """The slide's nuclei (id order): keys, centroids (um), EFD features of every nucleus."""
        import numpy as np
        from einops import rearrange

        nuclei = self.ds.get_nuclei(row.slide_nuclei_path)
        centroids = self.ds.get_centroids(nuclei, row.mpp_x, row.mpp_y)
        polygons = rearrange(
            np.array(nuclei["polygon"].tolist()), "n (v c) -> n v c", c=2
        )
        feats = self.ds.get_efd_features(polygons, row.mpp_x, row.mpp_y)
        return {
            "keys": nucleus_keys(nuclei["id"].to_numpy()),
            "centroids": centroids,
            "polygons": polygons,
            "features": feats,
        }

    def batch(self, s: dict, idx) -> tuple[dict, object]:
        """One sample of nuclei `idx` (as PredictionDataset) collated; the collated order of `idx`."""
        import numpy as np
        import torch

        from nuclei_graph.nuclei_graph_typing import Sample

        pos = s["centroids"][idx]
        pos_centered = (pos - pos.mean(axis=0)).astype(np.float32)
        sample = Sample(
            {
                "features": torch.as_tensor(s["features"][idx], dtype=torch.float32),
                "bboxes": None,
                "labels": {"nuclei": None, "graph": None},
                "pos": torch.as_tensor(pos_centered, dtype=torch.float32),
                "sup_mask": torch.ones(len(idx), dtype=torch.bool),
                "seq_len": torch.tensor(len(idx), dtype=torch.int32),
                "metadata": {"nuclei_ids": np.asarray(idx)},
            }
        )
        batch = self.collate([sample])
        return batch, np.asarray(batch["metadata"]["nuclei_ids"][0])

    def inputs(self, batch: dict) -> dict:
        from lightning.fabric.utilities.apply_func import move_data_to_device

        return move_data_to_device(
            {k: v for k, v in batch.items() if k != "metadata"}, self.device
        )

    def logits(self, s: dict, idx):
        """Logits (models, len(idx)) of nuclei `idx` predicted together, in `idx` order."""
        import numpy as np
        import pandas as pd
        import torch

        batch, order = self.batch(s, idx)
        inputs = self.inputs(batch)
        where = pd.Index(idx).get_indexer(order)
        z = np.empty((len(self.models), len(idx)), np.float32)
        for m, model in enumerate(self.models):
            with torch.inference_mode():
                out = model(inputs)["nuclei"].squeeze(-1).float().cpu().numpy().ravel()
            assert len(out) == len(idx)
            z[m, where] = out
        return z


def run_crops(job: dict, runner: Runner, slides, shard: int) -> None:
    import numpy as np
    import pandas as pd
    from tqdm import tqdm

    regions = pd.read_parquet(job["regions"])
    interest = pd.read_parquet(job["interest"])
    by_region = {r: g["key"].to_numpy() for r, g in interest.groupby("region")}
    sizes = [int(n) for n in job["sizes"]]
    out = Path(job["out_dir"])
    n_models = len(runner.models)
    whole, crops, meta = [], [], []
    checked = False
    t0 = time.time()
    for row in tqdm(slides.itertuples(), total=len(slides), desc=f"shard {shard}"):
        s = runner.slide(row)
        n = len(s["keys"])
        all_idx = np.arange(n)
        z = runner.logits(s, all_idx)
        whole.append(
            pd.DataFrame(
                {
                    "row": np.full(n, row.row, np.int16),
                    "key": s["keys"],
                    **{f"logit_{m}": z[m] for m in range(n_models)},
                }
            )
        )
        key_index = pd.Index(s["keys"])
        assert key_index.is_unique, "duplicate nucleus keys"
        for reg in regions[regions["row"] == row.row].itertuples():
            seed = int(key_index.get_loc(reg.seed_key))
            want = key_index.get_indexer(by_region[reg.region])
            assert (want >= 0).all(), "interest nuclei missing from the slide"
            for size in sizes:
                crop = runner.ds.get_crop_indices(s["centroids"], [seed], size)
                if not checked:  # features indexed = features of the crop's polygons
                    f = runner.ds.get_efd_features(
                        s["polygons"][crop], row.mpp_x, row.mpp_y
                    )
                    assert np.array_equal(f, s["features"][crop]), "EFD features"
                    checked = True
                zc = runner.logits(s, crop)
                pos_in_crop = pd.Index(crop).get_indexer(want)
                inside = pos_in_crop >= 0
                crops.append(
                    pd.DataFrame(
                        {
                            "region": np.full(int(inside.sum()), reg.region, np.int32),
                            "size": np.full(int(inside.sum()), size, np.int16),
                            "key": s["keys"][want[inside]],
                            **{
                                f"logit_{m}": zc[m, pos_in_crop[inside]]
                                for m in range(n_models)
                            },
                        }
                    )
                )
                d = np.linalg.norm(s["centroids"][crop] - s["centroids"][seed], axis=1)
                meta.append(
                    {
                        "region": reg.region,
                        "size": size,
                        "crop_n": len(crop),
                        "slide_n": n,
                        "radius_um": float(d.max()),
                        "seed_in_crop": bool((crop == seed).any()),
                    }
                )
    pd.concat(whole, ignore_index=True).to_parquet(out / f"whole_{shard}.parquet")
    pd.concat(crops, ignore_index=True).to_parquet(out / f"crops_{shard}.parquet")
    pd.DataFrame(meta).to_parquet(out / f"crop_meta_{shard}.parquet")
    print(f"shard {shard}: {time.time() - t0:.0f} s", file=sys.stderr)


def allowed_multiplicity(block_mask, rows, n_keys: int, block: int):
    """(len(rows), n_keys) multiplicity of each key in the kernel's sum for query rows `rows`."""
    import torch

    dev = block_mask.kv_indices.device
    rows = torch.as_tensor(rows, device=dev)
    qb = rows // block
    kb = torch.arange(n_keys, device=dev) // block
    n_kb = block_mask.kv_indices.shape[-1]

    def listed(num, idx):
        mark = torch.zeros(len(rows), n_kb, dtype=torch.bool, device=dev)
        num_q = num[0, 0, qb]
        idx_q = idx[0, 0, qb]
        valid = torch.arange(idx_q.shape[1], device=dev)[None, :] < num_q[:, None]
        # only the listed entries (the padding of the lists must not clear a listed block)
        r, c = torch.nonzero(valid, as_tuple=True)
        mark[r, idx_q[r, c].long()] = True
        return mark[:, kb]

    partial = listed(block_mask.kv_num_blocks, block_mask.kv_indices)
    full = (
        listed(block_mask.full_kv_num_blocks, block_mask.full_kv_indices)
        if block_mask.full_kv_num_blocks is not None
        else torch.zeros_like(partial)
    )
    kv = torch.arange(n_keys, device=dev)
    zero = torch.zeros((), dtype=torch.long, device=dev)
    mod = block_mask.mask_mod(zero, zero, rows[:, None], kv[None, :])
    return (partial & mod).float() + full.float()


def run_probe(job: dict, runner: Runner, slides, shard: int) -> None:
    import numpy as np
    import pandas as pd
    import torch
    from einops import rearrange
    from tqdm import tqdm

    from nuclei_graph.modeling.layers import attention as attn_mod

    # one forward, one backward per sampled nucleus (retain_graph): no donated buffers
    torch._functorch.config.donated_buffer = False
    sample = pd.read_parquet(job["sample"])
    edges = np.asarray(job["distance_bins_um"], float)
    q_level = float(job["quantile"])
    out = Path(job["out_dir"])
    att_rows, grad_rows = [], []
    max_out_err = 0.0
    max_mass_err = 0.0
    max_ref = 0.0
    for row in tqdm(slides.itertuples(), total=len(slides), desc=f"probe {shard}"):
        pick = sample[sample["row"] == row.row]
        if pick.empty:
            continue
        s = runner.slide(row)
        n = len(s["keys"])
        batch, order = runner.batch(s, np.arange(n))
        inputs = runner.inputs(batch)
        # collated position of each sampled nucleus; positions (um) in collated order
        local = pd.Index(s["keys"]).get_indexer(pick["key"].to_numpy())
        assert (local >= 0).all()
        rows_c = pd.Index(order).get_indexer(local)
        pos_c = torch.as_tensor(s["centroids"][order], dtype=torch.float64)
        dist = torch.cdist(pos_c[rows_c], pos_c).to(runner.device)  # (picked, n)
        bmask = inputs["block_mask"]
        mult = allowed_multiplicity(bmask, rows_c, n, runner.block_size)
        for m, model in enumerate(runner.models):
            captured: list[tuple] = []

            def hook(mod, args, _out, captured=captured, rows_c=rows_c):
                x, pos, block_mask = args
                q, k, v = rearrange(
                    mod.qkv(x),
                    "b n (three h d) -> three b h n d",
                    three=3,
                    d=mod.head_dim,
                )
                q, k = mod.rope(q, pos), mod.rope(k, pos)
                if mod.rotate_v:
                    v = mod.rope(v, pos)
                ref = attn_mod.flex_attention(q, k, v, block_mask=block_mask)
                ref = ref[0] if isinstance(ref, tuple) else ref
                captured.append((q[0, :, rows_c], k[0], v[0], ref[0, :, rows_c]))

            handles = [
                layer.self_attn.register_forward_hook(hook)
                for layer in model.net.layers
            ]
            with torch.inference_mode():
                model(inputs)
            for h in handles:
                h.remove()
            for layer, (q, k, v, ref) in enumerate(captured):
                q, k, v, ref = (t.double() for t in (q, k[:, :n], v[:, :n], ref))
                scores = torch.einsum("hid,hjd->hij", q, k) / q.shape[-1] ** 0.5
                w = mult[None] * torch.exp(scores - scores.max(-1, keepdim=True).values)
                p = w / w.sum(-1, keepdim=True)  # (heads, picked, n)
                recon = torch.einsum("hij,hjd->hid", p, v)
                err = float((recon - ref).abs().max())
                assert err < 0.1, f"attention reconstruction: max error {err}"
                max_out_err = max(max_out_err, err)
                max_ref = max(max_ref, float(ref.abs().max()))
                pm = p.mean(0).double()  # head mean
                max_mass_err = max(max_mass_err, float((pm.sum(-1) - 1).abs().max()))
                mean_um = (pm * dist).sum(-1)
                srt, o = torch.sort(dist, dim=-1)
                cum = torch.cumsum(torch.gather(pm, 1, o), dim=-1)
                qi = torch.searchsorted(
                    cum,
                    torch.full(
                        (len(rows_c), 1), q_level, dtype=cum.dtype, device=cum.device
                    ),
                )
                q_um = torch.gather(srt, 1, qi.clamp(max=n - 1)).squeeze(1)
                att_rows.append(
                    pd.DataFrame(
                        {
                            "row": pick["row"].to_numpy(),
                            "key": pick["key"].to_numpy(),
                            "group": pick["group"].to_numpy(),
                            "model": m,
                            "layer": layer,
                            "mean_um": mean_um.cpu().numpy(),
                            "q_um": q_um.cpu().numpy(),
                            "n_keys": (mult > 0).sum(-1).cpu().numpy(),
                        }
                    )
                )
            # input gradients: d z_i / d x_j at the input tokens (output of input_proj)
            tokens: list = []

            def leaf(_mod, _args, o, tokens=tokens):
                x = o.detach().requires_grad_(True)  # the input tokens as a leaf
                tokens.append(x)
                return x

            model.requires_grad_(False)
            handle = model.net.input_proj.register_forward_hook(leaf)
            with torch.enable_grad():
                z = model(inputs)["nuclei"].squeeze(-1).reshape(-1)
            handle.remove()
            (x_in,) = tokens
            bins = np.searchsorted(edges, dist.cpu().numpy(), side="right") - 1
            for t, i in enumerate(rows_c):
                x_in.grad = None
                z[i].backward(retain_graph=t < len(rows_c) - 1)
                g = x_in.grad.reshape(-1, x_in.shape[-1])[:n].abs().mean(-1)
                g = g.double().cpu().numpy()
                b = bins[t]
                sums = np.bincount(b, weights=g, minlength=len(edges))
                cnts = np.bincount(b, minlength=len(edges))
                grad_rows.append(
                    {
                        "row": int(pick["row"].iloc[t]),
                        "key": pick["key"].iloc[t],
                        "group": pick["group"].iloc[t],
                        "model": m,
                        "self": float(g[i]),
                        **{f"sum_{j}": float(sums[j]) for j in range(len(edges))},
                        **{f"n_{j}": int(cnts[j]) for j in range(len(edges))},
                    }
                )
            del z, x_in, tokens
    pd.concat(att_rows, ignore_index=True).to_parquet(
        out / f"attention_{shard}.parquet"
    )
    pd.DataFrame(grad_rows).to_parquet(out / f"gradients_{shard}.parquet")
    (out / f"probe_check_{shard}.json").write_text(
        json.dumps(
            {
                "max_attention_output_error": max_out_err,
                "max_abs_attention_output": max_ref,
                "max_mass_error": max_mass_err,
            }
        )
    )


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
    torch.set_float32_matmul_precision("high")
    slides = pd.read_parquet(job["slides"]).reset_index(drop=True)
    mine = slides.iloc[args.shard :: args.n_shards].reset_index(drop=True)
    runner = Runner(job, slides)
    if job["mode"] == "crops":
        run_crops(job, runner, mine, args.shard)
    else:
        run_probe(job, runner, mine, args.shard)
    print(f"nuclei_graph from {Path(nuclei_graph.__file__).parent}", file=sys.stderr)


if __name__ == "__main__":
    main()
