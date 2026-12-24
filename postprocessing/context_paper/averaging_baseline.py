# ruff: noqa: N803  (R: radius, D: distances, as in the other analyses)
"""The averaging baseline of the context paper: is learned context more than smoothing?

The score of the model without context, averaged over all nuclei within a radius (the nucleus
itself among them), needs no training and uses the neighbourhood in the simplest way. It is read
by the two tests of the paper with their definitions: the separation of carcinoma and benign
nuclei by distance (`separation_by_distance`) and the exchange around tumour pieces
(`piece_size_sweep`). What it reproduces of a model with context is explained by smoothing.

    python -m postprocessing.context_paper.averaging_baseline
"""

import json
import multiprocessing as mp
from pathlib import Path
from tempfile import TemporaryDirectory

import hydra
import numpy as np
import pandas as pd
from numpy.typing import NDArray
from omegaconf import DictConfig, open_dict
from rationai.mlkit import autolog, with_cli_args
from rationai.mlkit.lightning.loggers import MLFlowLogger
from scipy.fft import irfft2, next_fast_len, rfft2
from scipy.spatial.distance import cdist
from scipy.special import logit
from tqdm import tqdm

import postprocessing.context_paper.piece_size_sweep as ps
import postprocessing.context_paper.separation_by_distance as sbd
import postprocessing.context_paper.transplant_heads as th_mod
import postprocessing.foci.receptive_field_radboud as rf
from postprocessing.common import results_folder
from postprocessing.privacy import check_private


_G: dict = {}


def disk_means(
    xy: NDArray, values: NDArray, radii: list[float], cell: float
) -> NDArray[np.float32]:
    """(radii, columns, nuclei): mean of every column of `values` within each radius.

    Sums over a grid of `cell` um by convolution with a disk, so a distance is off by up to
    about one cell; exact sums over whole slides would take 10^10 pairs for the large radii.
    """
    at = np.floor((xy - xy.min(0)) / cell).astype(np.int64)
    shape = at.max(0) + 1
    size = [next_fast_len(int(s + 2 * np.ceil(max(radii) / cell)), True) for s in shape]
    flat = at[:, 0] * size[1] + at[:, 1]

    def grid(weights: NDArray | None) -> NDArray:
        sums = np.bincount(flat, weights, minlength=size[0] * size[1])
        return rfft2(sums.reshape(size))

    spectra = [grid(None)] + [grid(v) for v in values.T]
    steps = [np.minimum(np.arange(s), s - np.arange(s)) * cell for s in size]
    distance = np.hypot(steps[0][:, None], steps[1][None])
    out = np.empty((len(radii), values.shape[1], len(xy)), np.float32)
    for r, R in enumerate(radii):
        disk = rfft2((distance <= R).astype(np.float64))
        n, *sums = (irfft2(f * disk, s=size)[at[:, 0], at[:, 1]] for f in spectra)
        out[r] = np.stack(sums) / np.maximum(np.rint(n), 1)
    return out


def _slide_means(s: int) -> NDArray[np.float32]:
    lo, hi = _G["starts"][s], _G["starts"][s + 1]
    return disk_means(_G["xy"][lo:hi], _G["z"][lo:hi], _G["radii"], _G["cell"])


def crop_means(
    xy: NDArray, z: NDArray, wanted: NDArray[np.bool_], radii: list[float]
) -> NDArray[np.float32]:
    """(radii, wanted nuclei, columns): the exact means over the nuclei of a crop."""
    D = cdist(xy[wanted], xy)
    inside = [(D <= R).astype(np.float32) for R in radii]
    return np.stack([(w @ z) / w.sum(1, keepdims=True) for w in inside])


def _crop_shard(j: int) -> pd.DataFrame:
    """The averaged logits of the pieces and their neighbours in the crops of a build shard."""
    build, xy, z = _G["build"], _G["xy"], _G["z"]
    crops = pd.read_parquet(build / f"crops_{j}.parquet")
    crops = crops[crops["condition"].isin(["none", "T2"])]
    parts = []
    with np.load(build / f"members_{j}.npz") as f:
        gid, src, role = f["gid"], f["src"], f["role"]
    for c in crops.itertuples():
        sl = slice(int(c.start), int(c.start) + int(c.length))
        g, keep = gid[sl], role[sl] > 0
        offset = np.array([c.offset_x, c.offset_y])
        here = xy[g] + src[sl][:, None] * offset
        means = crop_means(here, z[g].astype(np.float32), keep, _G["radii"])
        part = pd.DataFrame(
            {
                "crop_id": np.full(int(keep.sum()), int(c.crop_id), np.int64),
                "gid": g[keep],
                "src": src[sl][keep],
                "role": role[sl][keep],
            }
        )
        for r, R in enumerate(_G["radii"]):
            for k in range(z.shape[1]):
                part[f"{name_of(R)}_{k + 1}"] = means[r, :, k]
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def name_of(R: float) -> str:
    return f"average_{R:g}um"


def same_rate(z: NDArray, benign: NDArray[np.bool_], rate: float) -> float:
    return float(np.quantile(z[benign], 1 - rate))


def register(config: DictConfig, thresholds: dict[str, list[float]]) -> None:
    """The averages as models of both tests, beside the stored models they are read against."""
    ab, sp, sw = config.averaging, config.separation, config.sweep
    seeds = range(1, len(sw.reference.eval_runs) + 1)
    with open_dict(config):
        sp.models = {k: sp.models[k] for k in ab.separation_models}
        sw.comparisons = {k: sw.comparisons[k] for k in ab.sweep_models}
        sw.between = []
        sp.comparisons = []
        sp.interactions = []  # of the stored models: read by separation_by_distance
        for R in ab.radii_um:
            name = name_of(R)
            sp.models[name] = {
                "label": f"{ab.token} without context, averaged within {R:g} um",
                "eval_runs": [f"{name}_{k}" for k in seeds],
            }
            sw.comparisons[name] = {
                "title": f"{ab.token} without context, averaged within {R:g} um",
                "eval_runs": [f"{name}_{k}" for k in seeds],
                "commits": ["average"] * len(seeds),
                "thresholds": thresholds[name],
            }
            sp.comparisons.append(
                {"kind": "average", "model": name, "reference": ab.own}
            )
            for model in ab.separation_models:
                if model != ab.own:
                    sp.comparisons.append(
                        {"kind": "learned", "model": model, "reference": name}
                    )


@with_cli_args(["+postprocessing=context_paper/averaging_baseline"])
@hydra.main(
    config_path="../../configs", config_name="postprocessing", version_base=None
)
@autolog
def main(config: DictConfig, logger: MLFlowLogger) -> None:
    ab, clip = config.averaging, float(config.probability_clip)
    radii = [float(R) for R in ab.radii_um]
    names = [name_of(R) for R in radii]
    with results_folder(logger) as out, TemporaryDirectory() as tmp:
        n = sbd.radboud_nuclei(config)
        benign = n.y == 0

        def logits(runs: list[str]) -> NDArray[np.float64]:
            p = [sbd.probabilities(config, n, r).astype(np.float64) for r in runs]
            return logit(np.clip(np.stack(p, 1), clip, 1 - clip))

        z = logits(list(config.separation.models[ab.own].eval_runs))
        main_z = logits(list(config.proposed_model.eval_runs))
        at = float(np.mean(rf.thresholds(config)))
        rate = float((main_z.mean(1)[benign] >= at).mean())

        starts = np.searchsorted(n.slide, np.arange(len(n.slide_ids) + 1))
        _G.update(xy=n.xy, z=z, starts=starts, radii=radii, cell=float(ab.cell_um))
        fork = mp.get_context("fork")
        with fork.Pool(int(ab.workers)) as pool:
            jobs = pool.imap(_slide_means, range(len(n.slide_ids)), chunksize=4)
            found = list(tqdm(jobs, total=len(n.slide_ids), desc="averages"))
        means = np.concatenate(found, axis=2)  # radii, seeds, nuclei
        scores, thresholds = {}, {}
        for r, name in enumerate(names):
            thresholds[name] = [same_rate(v, benign, rate) for v in means[r]]
            for k, v in enumerate(means[r], 1):
                path = Path(tmp) / f"{name}_{k}.npy"
                np.save(path, v)
                scores[path.stem] = path
        del means, found, main_z
        register(config, thresholds)

        # the exchange test
        _G.update(build=ps.sweep_dir(config, "build"))
        with fork.Pool(int(ab.workers)) as pool:
            jobs = pool.imap(_crop_shard, range(int(config.ct.shards_cpu)))
            crops = pd.concat(
                tqdm(jobs, total=int(config.ct.shards_cpu), desc="crops"),
                ignore_index=True,
            )
        for name in names:
            folder = Path(tmp) / name
            folder.mkdir()
            cols = [c for c in crops if c.startswith(f"{name}_")]
            # the readers expect one file per build shard
            for j in range(int(config.ct.shards_cpu)):
                part = crops[th_mod.KEYS + cols] if j == 0 else crops.iloc[:0]
                part[th_mod.KEYS + cols].to_parquet(folder / f"heads_{j}.parquet")
            ps.PREDICTED[name, "average"] = folder
        del crops
        exchange(config, n).to_csv(out / "piece_and_neighbours.csv", index=False)
        critical(config, n).to_csv(out / "critical_size.csv", index=False)
        piece_radius(config).to_csv(out / "piece_radius.csv", index=False)
        (out / "averaging.json").write_text(
            json.dumps({"benign_called": rate, "thresholds": thresholds}, indent=1)
        )
        sbd.compute(config, out, n, scores)
        check_private(out, n.private, None)


def pieces(config: DictConfig) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    units = ps.sweep_dir(config, "units")
    return (
        ps.load_crops(config),
        pd.read_parquet(units / "units.parquet"),
        pd.read_parquet(units / "members.parquet"),
    )


def exchange(config: DictConfig, n: sbd.Nuclei) -> pd.DataFrame:
    meta, units, members = pieces(config)
    _, main_logits = ps.load_sweep(config)
    return ps.neighbour_table(config, main_logits, meta, units, members, n.weights)


def critical(config: DictConfig, n: sbd.Nuclei) -> pd.DataFrame:
    """Recall-by-size readings of the pieces in benign surroundings, every model by seed mean."""
    meta, units, members = pieces(config)
    meta = meta[meta["condition"].isin(["none", "T2"])]
    _, main_logits = ps.load_sweep(config)
    rows = []
    for name in ps.model_names(config):
        z, cols, thr = ps.model_logits(config, name, main_logits)
        z = z[z["crop_id"].isin(meta["crop_id"])]
        pt, _ = ps.piece_table(config, ps.seed_mean(z, cols), meta, units, members)
        t = {"model": float(np.mean(thr))}
        rows.append(
            ps.recall_tables(config, pt, units, n.weights, t)[1].assign(model=name)
        )
    return pd.concat(rows).drop(columns="head")


def piece_radius(config: DictConfig) -> pd.DataFrame:
    """How large the pieces are: distance of the farthest nucleus from the seed (um)."""
    meta, units, _ = pieces(config)
    own = meta[meta["condition"] == "none"].merge(units[["unit", "m"]], on="unit")
    q = own.groupby("m")["r_target_um"].quantile([0.25, 0.5, 0.75]).unstack()
    q.columns = ["radius_um_q1", "radius_um_median", "radius_um_q3"]
    return q.rename_axis("piece_nuclei").reset_index()


if __name__ == "__main__":
    main()
