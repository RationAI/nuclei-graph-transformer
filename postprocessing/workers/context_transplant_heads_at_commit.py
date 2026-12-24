"""Worker of `postprocessing.context_paper.transplant_heads`, run on a worktree of the evaluation commit.

The crops of `context_transplant` are predicted as in its mode `predict`; the output of the final
norm (the input of the classification head) is also read by the stored linear heads of
`balanced_head`. One output per build shard: the model's logit and the logit of every head, per
seed, of the target nuclei and those within `spill_um`. With `store_h` in the job, only the crops
of the listed (target, condition, R) are predicted and the representations of those nuclei are
kept instead (float16, one array per build shard). Texture models read the stored patches of the
crop's nuclei, host and donor alike. A model trained with a lower outline order reads its columns
of the cached features, which hold the full order.
"""

import argparse
import json
import sys
import time
from pathlib import Path

from context_transplant_at_commit import arrays
from receptive_field_inference_at_commit import Runner, nucleus_keys


class Patches:
    """Stored patches of nuclei given by their row in the split's arrays (texture tokens).

    The arrays hold each slide's nuclei in `get_nuclei` order, which the patches are stored for;
    the nucleus keys of a slide are compared with the arrays' once. The patches are read with the
    commit's reader, which takes the slide's number of nuclei or, since the ids are stored with
    the patches, the ids.
    """

    def __init__(self, runner: Runner, slides, a: dict) -> None:
        import inspect

        import numpy as np

        self.ds = runner.ds
        reader = inspect.signature(self.ds.read_nuclei_bboxes).parameters
        self.by_ids = list(reader)[-1] == "ids"
        assert self.by_ids or list(reader)[-1] == "n_nuclei", list(reader)
        self.slides = slides.set_index("row")
        self.starts = np.asarray(a["starts"])
        self.key = a["key"]
        self.ids: dict[int, np.ndarray] = {}  # of the slides whose keys were compared

    def read(self, gid):
        import numpy as np
        import torch

        rows = np.searchsorted(self.starts, gid, side="right") - 1
        out = None
        for row in np.unique(rows):
            lo, hi = int(self.starts[row]), int(self.starts[row + 1])
            slide = self.slides.loc[int(row)]
            if row not in self.ids:
                ids = self.ds.get_nuclei(slide.slide_nuclei_path)["id"].to_numpy()
                assert np.array_equal(nucleus_keys(ids), self.key[lo:hi]), (
                    slide.slide_id
                )
                self.ids[row] = ids
            m = rows == row
            p = self.ds.read_nuclei_bboxes(
                slide.slide_id, gid[m] - lo, self.ids[row] if self.by_ids else hi - lo
            )
            if out is None:
                out = torch.empty((len(gid), *p.shape[1:]), dtype=p.dtype)
            out[torch.as_tensor(m)] = p
        return out


class HeadRunner(Runner):
    """Runner that also applies linear heads (weight and bias on the raw h) to the final norm."""

    def __init__(self, job: dict, slides) -> None:
        import numpy as np
        import torch

        super().__init__(job, slides)
        self.captured: dict[int, object] = {}
        self.keep_h = bool(job.get("store_h"))
        self.h: dict[int, object] = {}  # per model: h of the last crop, in `idx` order
        self.heads = []
        self.max_diff = [0.0 for _ in self.models]
        for m, (model, run) in enumerate(zip(self.models, job["runs"], strict=True)):
            model.net.final_norm.register_forward_hook(
                lambda _mod, _inp, out, m=m: self.captured.__setitem__(m, out.detach())
            )
            d = model.net.class_head.in_features
            if job["heads"]:
                with np.load(run["heads"]) as z:
                    names = [str(n) for n in z["names"]]
                    sel = [names.index(h) for h in job["heads"]]
                    w = torch.as_tensor(z["weight"][sel], device=self.device).double()
                    b = torch.as_tensor(z["bias"][sel], device=self.device).double()
            else:  # a model without stored heads is read by its own head only
                w = torch.zeros((0, d), dtype=torch.double, device=self.device)
                b = torch.zeros(0, dtype=torch.double, device=self.device)
            assert w.shape[1] == d
            self.heads.append((w, b))

    def head_logits(self, s: dict, idx):
        """Model logits (models, n) and head logits (models, heads, n) of `idx`, in `idx` order."""
        import numpy as np
        import pandas as pd
        import torch

        batch, order = self.batch(s, idx)
        inputs = self.inputs(batch)
        where = pd.Index(idx).get_indexer(order)
        n = len(idx)
        z = np.empty((len(self.models), n), np.float32)
        zh = np.empty((len(self.models), len(self.heads[0][1]), n), np.float32)
        for m, model in enumerate(self.models):
            with torch.inference_mode():
                out = model(inputs)["nuclei"].squeeze(-1).float().ravel()
                assert len(out) == n
                h = self.captured.pop(m)
                h = h.reshape(-1, h.shape[-1])[:n]
                own = model.net.class_head(h).squeeze(-1).float()
                self.max_diff[m] = max(self.max_diff[m], float((own - out).abs().max()))
                w, b = self.heads[m]
                heads = (h.double() @ w.T + b).T.float()
            z[m, where] = out.cpu().numpy()
            zh[m][:, where] = heads.cpu().numpy()
            if self.keep_h:
                self.h[m] = np.empty((n, h.shape[1]), np.float16)
                self.h[m][where] = h.half().cpu().numpy()
        return z, zh


def efd_columns(width: int, order: int):
    """The columns of cached EFD features of `width` that are the features of a lower `order`.

    The features are four coefficients per harmonic, in the order of the harmonics, then the
    log scale and the two orientation features. Scale and rotation are normalised by the first
    harmonic alone, so the features of a lower order are the same numbers without the later
    harmonics (checked against the commit's own features in `run`).
    """
    import numpy as np

    full = (width - 3) // 4
    assert width == 4 * full + 3 and 1 <= order <= full, (width, order)
    return np.r_[np.arange(4 * order), np.arange(4 * full, width)]


def run(job: dict, slides, shard: int) -> None:
    """Build shards j with j % n_shards == shard; one output per build shard."""
    import numpy as np
    import pandas as pd
    from tqdm import tqdm

    a = arrays(job, ("xy", "feat", "key", "starts"))
    build = Path(job["build_dir"])
    runner = HeadRunner(job, slides)
    patches = Patches(runner, slides, a) if runner.bbox else None
    # the model's outline order: its columns of the cached features (all of them at full order)
    own = efd_columns(a["feat"].shape[1], int(runner.ds.efd_order))
    lower = len(own) < a["feat"].shape[1]
    check = job.get("feature_check")
    if check:  # the cached features = this commit's features of the same polygons
        ref = np.load(check)
        mpp = float(ref["mpp_x"]), float(ref["mpp_y"])
        f = runner.ds.get_efd_features(ref["polygons"], *mpp)
        assert np.array_equal(f, ref["feat"][:, own]), (
            "EFD features differ from the cache"
        )
        if (
            runner.orientation_only
        ):  # a texture token's features: the last two EFD features
            f = runner.ds.get_orientation_features(ref["polygons"], *mpp)
            assert np.array_equal(f, ref["feat"][:, -2:]), "orientation features"
    out = Path(job["out_dir"])
    names = [r["name"] for r in job["runs"]]
    store = {(t, c, float(r)) for t, c, r in job.get("store_h") or []}
    for j in range(int(job["build_shards"])):
        if j % job["n_shards"] != shard:
            continue
        done = out / f"heads_{j}.parquet"
        if done.exists():
            continue
        meta = pd.read_parquet(build / f"crops_{j}.parquet")
        if job.get("crop_ids") is not None:
            meta = meta[meta["crop_id"].isin(job["crop_ids"])]
        if store:
            kinds = zip(meta["target"], meta["condition"], meta["R_um"], strict=True)
            meta = meta[[(t, c, float(r)) in store for t, c, r in kinds]]
        h_rows = []
        with np.load(build / f"members_{j}.npz") as z:
            mem = {k: z[k] for k in ("gid", "src", "role")}
            # the nuclei whose tokens the members carry (their own unless the crops say so)
            mem["tok"] = z["tok"] if "tok" in z.files else mem["gid"]
        rows = []
        t0 = time.time()
        for c in tqdm(meta.itertuples(), total=len(meta), desc=f"heads {j}"):
            sl = slice(int(c.start), int(c.start) + int(c.length))
            gid, src, role = mem["gid"][sl], mem["src"][sl], mem["role"][sl]
            tok = mem["tok"][sl]
            offset = np.array([c.offset_x, c.offset_y])
            # float32 as PredictionDataset.get_centroids (the host rows are exactly its values)
            xy = (np.asarray(a["xy"][gid]) + src[:, None] * offset).astype(np.float32)
            s = {"centroids": xy, "features": np.asarray(a["feat"][tok])}
            if lower:
                s["features"] = s["features"][:, own]
            if runner.orientation_only:
                s["features"] = s["features"][:, -2:]
            if patches is not None:
                s["bboxes"] = patches.read(tok)
            keep = role > 0
            z, zh = runner.head_logits(s, np.arange(len(gid)))
            if store:
                h_rows.append(
                    np.stack([runner.h[m][keep] for m in range(len(names))], 1)
                )
            cols = {}
            for m, name in enumerate(names):
                cols[name] = z[m][keep]
                for i, head in enumerate(job["heads"]):
                    cols[f"{head}@{name}"] = zh[m, i][keep]
            rows.append(
                pd.DataFrame(
                    {
                        "crop_id": np.full(int(keep.sum()), int(c.crop_id), np.int64),
                        "gid": gid[keep],
                        "src": src[keep],
                        "role": role[keep],
                        **cols,
                    }
                )
            )
        (out / f"check_{j}.json").write_text(
            json.dumps(
                {
                    "class_head_max_abs_diff": dict(
                        zip(names, runner.max_diff, strict=True)
                    )
                }
            )
        )
        if store:  # rows as the parquet's; (nuclei, models, d)
            np.save(out / f"h_{j}.npy", np.concatenate(h_rows))
        tmp = done.with_suffix(".tmp.parquet")
        pd.concat(rows, ignore_index=True).to_parquet(tmp)
        tmp.rename(done)
        print(f"heads build shard {j}: {time.time() - t0:.0f} s", file=sys.stderr)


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
    run(job, slides, args.shard)
    print(f"nuclei_graph from {Path(nuclei_graph.__file__).parent}", file=sys.stderr)


if __name__ == "__main__":
    main()
