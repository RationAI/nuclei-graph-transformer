"""Training crops of an arm, and the homophily of every training nucleus, at the arm's commit.

Run by ``postprocessing.homophily_groups`` in a subprocess whose ``PYTHONPATH`` starts with a git
worktree of the arm's training commit (asserted with ``--code-root``), on the arm's resolved
training config (``config-remapped.yaml`` of its training run).

``--mode crops``: the training data pipeline as the training entry point builds it
(``seed_everything(seed, workers=True)``, ``instantiate(config.data, _recursive_=False)``,
``setup("fit")``, ``train_dataloader()``: its sampler, batch size, ``drop_last``, workers,
persistent workers and Lightning's worker seeding), iterated for ``--epochs`` epochs. Only the
collate function's inner part is replaced by a list (the GraphCollator draws no random numbers);
it keeps the training's ``ReleaseMemory`` wrapper, which returns each worker's freed memory to the
OS after every batch (without it the workers grow past the pod's memory in epoch 0); each sample
is the dataset's own ``__getitem__`` (crop, augmentation, features), from which the crop's nucleus
indices (id order), targets and supervision mask are kept. Output ``crops.npz``: per crop nucleus
epoch, batch, crop (position in the batch), slide (row of the training table), local (index in
the slide's id order), target, sup; and ``slides.parquet`` (the training table's slide ids).

``--mode homophily``: per training slide (id order, as ``get_nuclei``): the k = 24 nearest nuclei
by centroid (um, the slide table's mpp; itself excluded), the number of supervised ones and of
those with the nucleus's own target, and the focus size of each nucleus (``FociTable`` of
``--foci``; 0 outside carcinoma). Output ``homophily.npz`` (concatenated, slide offsets).
Only standard-library and third-party modules are imported at module level.
"""

import argparse
import json
import sys
from pathlib import Path


K = 24


def knn_same(xy, target, sup):
    """(labelled neighbours, same-label labelled neighbours) among the K nearest, itself excluded."""
    import numpy as np
    from scipy.spatial import cKDTree

    n = len(xy)
    k = min(K, n - 1)
    _, nb = cKDTree(xy).query(xy, k=k + 1)
    rows = np.arange(n)[:, None]
    drop = nb == rows
    has_self = drop.any(1)
    drop[~has_self, -1] = (
        True  # duplicate centroid: itself not returned, drop the farthest
    )
    assert (drop.sum(1) == 1).all()
    nb = nb[~drop].reshape(n, k)
    lab = sup[nb]
    same = lab & (target[nb] == target[:, None])
    return lab.sum(1).astype(np.int16), same.sum(1).astype(np.int16)


def setup(config_path: str, seed: int):
    from hydra.utils import instantiate
    from lightning import seed_everything
    from omegaconf import OmegaConf

    cfg = OmegaConf.load(config_path)
    seed_everything(seed, workers=True)
    dm = instantiate(cfg.data, _recursive_=False)
    dm.setup("fit")
    return cfg, dm


def run_crops(args) -> None:
    import numpy as np
    import pandas as pd
    from lightning.fabric.utilities.seed import pl_worker_init_function
    from torch.utils.data import DataLoader
    from tqdm import tqdm

    from nuclei_graph.data.memory import ReleaseMemory

    _, dm = setup(args.config, args.seed)
    ds = dm.train_dataset
    base = type(ds)

    class Recording(base):  # type: ignore[misc, valid-type]
        def get_crop_indices(self, *a, **kw):
            crop = super().get_crop_indices(*a, **kw)
            self._crop = crop
            return crop

        def __getitem__(self, idx):
            self._crop = None
            s = super().__getitem__(idx)
            n = int(s["seq_len"])
            assert self._crop is not None and len(self._crop) == n
            return {
                "idx": int(idx),
                "local": np.asarray(self._crop, np.int32),
                "target": s["labels"]["nuclei"].numpy().astype(np.int8),
                "sup": s["sup_mask"].numpy().astype(bool),
            }

    ds.__class__ = Recording
    ref = dm.train_dataloader()
    assert isinstance(ref.collate_fn, ReleaseMemory), type(ref.collate_fn)
    dl = DataLoader(
        ds,
        batch_size=ref.batch_size,
        sampler=ref.sampler,
        drop_last=ref.drop_last,
        num_workers=ref.num_workers,
        prefetch_factor=ref.prefetch_factor,
        persistent_workers=ref.persistent_workers,
        collate_fn=ReleaseMemory(list),
        worker_init_fn=pl_worker_init_function,
    )
    cols: dict[str, list] = {
        k: [] for k in ("epoch", "batch", "crop", "slide", "local", "target", "sup")
    }
    for epoch in range(args.epochs):
        for b, batch in enumerate(tqdm(dl, desc=f"epoch {epoch}")):
            for c, s in enumerate(batch):
                n = len(s["local"])
                cols["epoch"].append(np.full(n, epoch, np.int8))
                cols["batch"].append(np.full(n, b, np.int32))
                cols["crop"].append(np.full(n, c, np.int8))
                cols["slide"].append(np.full(n, s["idx"], np.int32))
                cols["local"].append(s["local"])
                cols["target"].append(s["target"])
                cols["sup"].append(s["sup"])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "crops.npz", **{k: np.concatenate(v) for k, v in cols.items()})
    pd.DataFrame({"slide_id": ds.metadata["slide_id"].to_numpy()}).to_parquet(
        out / "slides.parquet", index=False
    )
    meta = {
        "batch_size": ref.batch_size,
        "drop_last": ref.drop_last,
        "num_workers": ref.num_workers,
        "sampler": type(ref.sampler).__name__,
        "samples_per_epoch": len(ref.sampler),
        "batches_per_epoch": len(dl),
        "epochs": args.epochs,
        "seed": args.seed,
        "dataset": base.__name__,
        "pos_seed_mode": getattr(ds, "pos_seed_mode", None),
    }
    (out / "crops.json").write_text(json.dumps(meta, indent=1))


def homophily_slide(job):
    import numpy as np

    ds, foci, i = job
    row = ds.metadata.iloc[i]
    nuclei = ds.get_nuclei(row.slide_nuclei_path)
    xy = ds.get_centroids(nuclei, row.mpp_x, row.mpp_y).astype(np.float64)
    ids = nuclei["id"].to_numpy()
    sup = ds.get_nuclei_sup(row.slide_id, ids)
    n = len(nuclei)
    target = sup.get_targets(n).numpy().astype(np.int8)
    mask = sup.get_sup_mask(n).numpy().astype(bool)
    lab, same = knn_same(xy, target, mask)
    sizes = foci.focus_sizes(row.slide_id, n, ids).astype(np.int32)
    return i, target, mask, lab, same, sizes


_STATE: dict = {}


def _init(ds, foci) -> None:
    _STATE["ds"], _STATE["foci"] = ds, foci


def _work(i):
    return homophily_slide((_STATE["ds"], _STATE["foci"], i))


def run_homophily(args) -> None:
    import multiprocessing as mp

    import numpy as np
    import pandas as pd
    from tqdm import tqdm

    from nuclei_graph.data.foci import FociTable

    _, dm = setup(args.config, args.seed)
    ds = dm.train_dataset
    foci = FociTable(args.foci)
    n_slides = len(ds.metadata)
    parts: dict[int, tuple] = {}
    # spawn, not fork: the parent holds threads (jemalloc's background thread among them), and forked
    # workers deadlocked on its locks after a few hundred slides
    ctx = mp.get_context("spawn")
    with ctx.Pool(args.workers, initializer=_init, initargs=(ds, foci)) as pool:
        for i, *rest in tqdm(
            pool.imap_unordered(_work, range(n_slides), chunksize=4),
            total=n_slides,
            desc="homophily",
        ):
            parts[i] = rest
    order = [parts[i] for i in range(n_slides)]
    sizes = np.array([len(p[0]) for p in order])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    np.savez(
        out / "homophily.npz",
        offsets=np.r_[0, np.cumsum(sizes)],
        target=np.concatenate([p[0] for p in order]),
        sup=np.concatenate([p[1] for p in order]),
        labelled=np.concatenate([p[2] for p in order]),
        same=np.concatenate([p[3] for p in order]),
        focus_nuclei=np.concatenate([p[4] for p in order]),
    )
    pd.DataFrame({"slide_id": ds.metadata["slide_id"].to_numpy()}).to_parquet(
        out / "homophily_slides.parquet", index=False
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("crops", "homophily"), required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--code-root", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--foci")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    import nuclei_graph

    root = Path(args.code_root).resolve()
    assert Path(nuclei_graph.__file__).resolve().is_relative_to(root), (
        f"nuclei_graph imported from {nuclei_graph.__file__}, not {root}"
    )
    if args.mode == "crops":
        run_crops(args)
    else:
        run_homophily(args)
    print(f"nuclei_graph from {Path(nuclei_graph.__file__).parent}", file=sys.stderr)


if __name__ == "__main__":
    main()
