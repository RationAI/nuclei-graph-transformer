# ruff: noqa: N803  (W as in the transplant analysis)
"""How far does each model look? The Jacobian range in um (context paper).

The influence of a nucleus j on the decision for a nucleus i is the norm of the gradient of the
logit of i with respect to the token embedding of j. The range of i is the mean distance to the
other nuclei weighted with their influence, the normalised range of Bamberger et al. (ICML 2025,
https://proceedings.mlr.press/v267/bamberger25a.html) with distances in um instead of hops. It is
taken at the token embedding because outline descriptors and pixels are no comparable inputs. The
gradient with respect to the positions is reported beside it, as positions enter through the
attention and the position-only model has nothing but them.

The origins are the five core carcinoma nuclei of the pieces of `piece_size_sweep`, in their own
surroundings and with benign tissue everywhere else. The range is a local sensitivity: it says
where small changes of the input reach the decision, not what replacing the tissue does.

    python -m postprocessing.context_paper.jacobian_range
"""

from pathlib import Path
from tempfile import TemporaryDirectory

import hydra
import numpy as np
import pandas as pd
from numpy.typing import NDArray
from omegaconf import DictConfig
from rationai.mlkit import autolog, with_cli_args
from rationai.mlkit.lightning.loggers import MLFlowLogger

import postprocessing.context_paper.piece_size_sweep as ps
import postprocessing.foci.receptive_field_radboud as rf
import postprocessing.transplants.context_transplant as ct_mod
from postprocessing.common import results_folder
from postprocessing.context_paper.token_exchange import (
    cell_means,
    model_runs,
    mounted,
)
from postprocessing.privacy import check_private
from postprocessing.run_at_commit import run_worker
from postprocessing.stats import percentile_interval


SURROUNDINGS = {"none": "its own (tumour)", "T2": "benign tissue"}


def chosen_crops(config: DictConfig) -> pd.DataFrame:
    """The crops of the smallest piece in its own surroundings and in benign tissue."""
    meta = ps.load_crops(config)
    meta = meta[meta["n_target"] == ps.sizes(config)[0]]
    everything = meta["R_um"] == float(config.sweep.all_radius_um)
    meta = meta[
        (meta["condition"] == "none") | ((meta["condition"] == "T2") & everything)
    ]
    if config.jacobian.max_pieces is not None:  # trial
        meta = meta[
            meta["unit"].isin(
                np.sort(meta["unit"].unique())[: config.jacobian.max_pieces]
            )
        ]
    assert (meta.groupby("unit").size() == 2).all()
    return meta


def influence(
    config: DictConfig, cohort: ps.Cohort, name: str, crops: NDArray, folder: Path
) -> pd.DataFrame:
    """The worker's table of a model: one row per nucleus, seed and kind of input."""
    runs, _ = model_runs(config, name)
    parts = []
    for commit, group in runs.groupby("commit", sort=True):
        work = folder / f"{name}_{commit}"
        work.mkdir()
        if "training" in group:
            group = ps.training_models(config, group, work)
        group = mounted(config, group, work)
        job = ps.predict_job(config, cohort, group, work, heads=False, work=folder)
        job["crop_ids"] = [int(c) for c in crops]
        job["distance_bins_um"] = [float(e) for e in config.jacobian.distance_bins_um]
        run_worker(
            "jacobian_range_at_commit",
            str(commit),
            job,
            work,
            f"jacobian_{name}_{commit}",
            shards=int(config.ct.shards_gpu),
            threads=int(config.ct.threads_per_shard),
        )
        parts += [pd.read_parquet(f) for f in sorted(work.glob("influence_*.parquet"))]
    return pd.concat(parts, ignore_index=True)


def measures(z: pd.DataFrame, edges: list[float]) -> pd.DataFrame:
    """The columns averaged over nuclei: ranges, own share and influence beyond the radii."""
    bins = z[[f"bin_{k}" for k in range(len(edges) - 1)]].to_numpy()
    out = z[["crop_id", "influence_of", "name"]].copy()
    out["range of the influence of others (um)"] = z["range_others_um"]
    out["share of the influence that is its own"] = z["own_share"]
    for radius in (200.0, 450.0):
        beyond = bins[:, edges.index(radius) :].sum(1)
        out[f"share of the influence of others beyond {radius:g} um"] = beyond
    out["mean distance of the other nuclei (um)"] = z["mean_distance_um"]
    return out


def tables(
    config: DictConfig, meta: pd.DataFrame, found: dict[str, pd.DataFrame], W: NDArray
) -> dict[str, pd.DataFrame]:
    level = float(config.rf.ci_level)
    edges = [float(e) for e in config.jacobian.distance_bins_um]
    meta = meta.set_index("crop_id")
    rows, per_seed, reps = [], [], {}
    for name, z in found.items():
        m = measures(z, edges)
        quantities = list(m.columns[3:])
        for (kind, seed), g in m.groupby(["influence_of", "name"]):
            condition = g["crop_id"].map(meta["condition"])
            for c, v in g.groupby(condition)[quantities].mean().iterrows():
                info = {"model": name, "seed": seed, "influence_of": kind}
                per_seed.append({**info, "surroundings": SURROUNDINGS[str(c)], **v})
        # the mean over the seeds and the nuclei of a piece
        crop = m.groupby(["influence_of", "crop_id"])[quantities].mean()
        for kind in crop.index.levels[0]:
            one = crop.loc[kind]
            for c, label in SURROUNDINGS.items():
                own = one[one.index.map(meta["condition"]) == c]
                keep = own.notna().all(axis=1)
                own = own[keep]  # no influence at all: no range
                if own.empty:
                    continue
                w = W[:, meta.loc[own.index, "row"].to_numpy()]
                means = cell_means(own.to_numpy(float), w)
                for i, q in enumerate(quantities):
                    lo, hi = percentile_interval(means[1:, i], level)
                    info = {"model": name, "influence_of": kind, "surroundings": label}
                    info |= {"quantity": q, "pieces": len(own)}
                    rows.append({**info, "value": means[0, i], "lo": lo, "hi": hi})
                    reps[name, kind, label, q] = means[:, i]
    between = []
    for a, b in config.jacobian.between:
        for (name, kind, label, q), v in reps.items():
            if name != a or (b, kind, label, q) not in reps:
                continue
            other = reps[b, kind, label, q]
            for how, d in (("difference", v - other), ("ratio", v / other)):
                lo, hi = percentile_interval(d[1:], level)
                row = {"model": a, "against": b, "influence_of": kind}
                row |= {"surroundings": label, "quantity": q, "comparison": how}
                between.append({**row, "value": d[0], "lo": lo, "hi": hi})
    return {
        "ranges": pd.DataFrame(rows),
        "per_seed": pd.DataFrame(per_seed),
        "between_models": pd.DataFrame(between),
    }


@with_cli_args(["+postprocessing=context_paper/jacobian_range"])
@hydra.main(
    config_path="../../configs", config_name="postprocessing", version_base=None
)
@autolog
def main(config: DictConfig, logger: MLFlowLogger) -> None:
    with results_folder(logger) as out, TemporaryDirectory() as tmp:
        cohort = ps.radboud(config)
        meta = chosen_crops(config)
        found = {}
        for name in map(str, config.jacobian.models):
            found[name] = influence(
                config, cohort, name, meta["crop_id"].to_numpy(), Path(tmp)
            )
            print(f"{name}: {len(found[name])} rows", flush=True)
        data, ix = rf.test_data(config)
        W = rf.resample_weights(config, data, ix)
        for name, table in tables(config, meta, found, W).items():
            table.to_csv(out / f"{name}.csv", index=False)
        runs = {r for t in ps.comparison_runs(config).values() for r in t["eval_run"]}
        check_private(out, run_ids=ct_mod.run_ids(config) | runs)


if __name__ == "__main__":
    main()
