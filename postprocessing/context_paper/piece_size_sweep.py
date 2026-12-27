# ruff: noqa: N803  (W and R as in the transplant analysis)
"""Size sweep of tumour pieces in benign surroundings (context paper).

How many carcinoma nuclei must a piece of tumour hold before the proposed model finds it without
tumour around it? The seeds are those of the context transplants (carcinoma, at least 90 %
carcinoma within 450 um). One crop growth per seed gives nested pieces (the first m carcinoma
nuclei), so within a seed only the size changes; donors are shared by the sizes of a seed. Every
piece is predicted in its own surroundings and with the other nuclei within R replaced by benign
donor tissue (T2) or by tumour donor tissue (S2, the control of the operation), R = 200 um,
450 um or the whole slide, with the workers and rules of
`postprocessing.transplants.context_transplant`. The model's head and the burden-balanced heads
read every crop. The foci of the test slides by size are the observational counterpart, and a
model without context is the reference: it scores a nucleus the same in any surroundings. Other
models (`sweep.comparisons`, e.g. position only) read the same crops at the same false-positive
rate; each is compared with the proposed model over the same slide resamples, and a model with
its own no-context reference also by which nuclei the tokens alone recognise. The logits of
a piece are also set against those of the benign epithelium beside it while the tissue further
away is replaced: a model that decides for the region moves both together.

Stages: units, build and predict (GPU; crops and logits on disk), predict_comparisons (GPU; the
logits are logged to the run, and an analysis reads them from the run named by the comparison's
`predictions_run`; comparisons without it were predicted to disk earlier), analyze (tables,
figures).

    python -m postprocessing.context_paper.piece_size_sweep
"""

import json
import time
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp
from typing import NamedTuple

import hydra
import numpy as np
import pandas as pd
import yaml
from mlflow.artifacts import download_artifacts
from mlflow.tracking import MlflowClient
from numpy.typing import NDArray
from omegaconf import DictConfig
from rationai.mlkit import autolog, with_cli_args
from rationai.mlkit.lightning.loggers import MLFlowLogger
from tqdm import tqdm

import postprocessing.context_paper.transplant_heads as th_mod
import postprocessing.foci.receptive_field_radboud as rf
import postprocessing.foci_training.small_foci_radboud as w1
import postprocessing.transplants.context_transplant as ct_mod
import postprocessing.transplants.context_transplant_analysis as cta
from postprocessing.common import results_folder
from postprocessing.context_paper.local_prior_posthoc import auroc
from postprocessing.foci.foci_radboud import stored_scores
from postprocessing.predictions import remap
from postprocessing.privacy import check_private
from postprocessing.run_at_commit import run_worker
from postprocessing.stats import percentile_interval, spearman


CONDITIONS = ("T2", "S2")  # benign donor, carcinoma donor (as the transplants)
DONOR_KIND = {"T2": "benign", "S2": "carcinoma"}
TARGET = 1  # member role of the workers
# logits of comparisons predicted by this process: (name, commit) -> folder
PREDICTED: dict[tuple[str, str], Path] = {}


class Cohort(NamedTuple):
    """The slides the pieces are cut from.

    `data`: the slide table `slides` and the slide row of every nucleus `slide`; `patient`: the
    patient of every slide row (a donor comes from another patient); `params`: the dataset
    parameters of the workers.
    """

    data: dict
    patient: NDArray
    params: dict


def radboud(config: DictConfig) -> Cohort:
    """The PANDA Radboud test slides, one per patient as far as known."""
    data, _ = rf.test_data(config)
    return Cohort(data, np.arange(len(data["slides"])), ct_mod.dataset_params(config))


def donor_class(config: DictConfig) -> NDArray[np.bool_]:
    """The nuclei of the tissue class of the benign donors (null: every nucleus)."""
    kind = config.ct.benign_donor_class
    if kind is None:
        return np.ones(len(ct_mod.load_array(config, "y")), bool)
    return ct_mod.load_array(config, "cls", mmap=False) == int(kind)


def sweep_dir(config: DictConfig, *parts: str) -> Path:
    return ct_mod.base_dir(config, str(config.sweep.out), *parts)


def sizes(config: DictConfig) -> list[int]:
    out = [int(m) for m in config.sweep.sizes]
    assert out == sorted(set(out)) and out[0] >= int(config.sweep.core)
    return out


def radii(config: DictConfig) -> list[float]:
    """The finite radii, then the radius that stands for the whole slide."""
    return [float(r) for r in config.sweep.radii_um] + [
        float(config.sweep.all_radius_um)
    ]


def radius_label(config: DictConfig, R: float) -> str:
    if R == 0:
        return "own"
    whole = float(config.sweep.all_radius_um) <= R
    return "all" if whole else f"{R:g} um"


# --------------------------------------------------------------------------
# units
# --------------------------------------------------------------------------


def comparison_runs(config: DictConfig) -> dict[str, pd.DataFrame]:
    """The other models that read the crops: per seed its run, commit, files and threshold.

    Checkpoints and configurations are those of `context_probes_extract`; the commit is the one
    of the run's evaluation. The thresholds are logits. A comparison with `from_training_runs`
    lists training runs instead: `training_models` fetches their files for a prediction. Such
    a run is read with the checkpoint it kept, or as `<run>@epoch=<E>` with the weights it logged
    after that epoch (`small_foci_radboud.training_info`).
    """
    root = Path(config.ct.context_models_dir)
    out = {}
    for name, c in (config.sweep.get("comparisons") or {}).items():
        assert len(c.eval_runs) == len(c.commits) == len(c.thresholds), name
        out[str(name)] = pd.DataFrame(
            {
                "seed": range(1, len(c.eval_runs) + 1),
                "name": [f"{name}_{i}" for i in range(1, len(c.eval_runs) + 1)],
                "eval_run": [str(r) for r in c.eval_runs],
                "commit": [str(v) for v in c.commits],
                "checkpoint": [str(root / r / "checkpoint.ckpt") for r in c.eval_runs],
                "config": [str(root / r / "config.yaml") for r in c.eval_runs],
                "threshold": [float(v) for v in c.thresholds],
                "training": bool(c.get("from_training_runs", False)),
            }
        )
    return out


def comparison_run_ids(config: DictConfig) -> set[str]:
    """The MLflow runs of the comparisons, without the epoch of their weights."""
    runs = comparison_runs(config).values()
    return {r.partition("@")[0] for t in runs for r in t["eval_run"]}


def training_models(
    config: DictConfig, runs: pd.DataFrame, folder: Path
) -> pd.DataFrame:
    """`runs` with the files of its training runs downloaded from MLflow into `folder`.

    A training run is predicted with the checkpoint it stored and its training config (paths
    as mounted here); the commit listed for it has to be the one it was trained at.
    """
    runs = runs.copy()
    client = MlflowClient()
    for i, r in runs[runs["training"]].iterrows():
        info = w1.training_info(client, r.eval_run, folder)
        assert info["final"], f"{r.eval_run}: {info['status']}"
        assert info["commit"].startswith(r.commit), (
            f"{r.eval_run} was trained at {info['commit']}, listed with {r.commit}"
        )
        target = folder / r.eval_run  # of `<run>@epoch=<E>` too: weights of one epoch
        target.mkdir(parents=True, exist_ok=True)
        checkpoint = w1.download_checkpoint(
            client, info["training_run"], info["checkpoint"], target
        )
        cfg = target / "config-remapped.yaml"
        cfg.write_text(yaml.safe_dump(remap(info["train_cfg"], config)))
        runs.loc[i, ["checkpoint", "config"]] = [str(checkpoint), str(cfg)]
    return runs


def comparison_artifact(name: str, commit: str) -> str:
    """Where the logits of a comparison at a commit are kept in the run that predicted them."""
    return f"predictions/{name}_{commit}"


@cache
def downloaded(run: str, artifact: str) -> Path:
    """The artifact folder of an MLflow run, downloaded once per process."""
    path = download_artifacts(
        run_id=run, artifact_path=artifact, dst_path=mkdtemp(prefix="piece_sweep_")
    )
    return Path(path)


def comparison_dir(config: DictConfig, name: str, commit: str) -> Path:
    """Folder with the logits of a comparison: of this process, of its run, or on disk."""
    if (name, commit) in PREDICTED:
        return PREDICTED[name, commit]
    run = config.sweep.comparisons[name].get("predictions_run")
    if run is not None:
        return downloaded(str(run), comparison_artifact(name, commit))
    return sweep_dir(config, f"predictions_{name}_{commit}")


def comparison_logits(
    config: DictConfig, name: str
) -> tuple[pd.DataFrame, list[str], list[float]]:
    """The stored logits of a comparison (all its commits), its seed columns and thresholds."""
    runs = comparison_runs(config)[name]
    n = int(config.ct.shards_cpu)
    z = None
    for commit in sorted(set(runs["commit"])):
        d = comparison_dir(config, name, commit)
        part = pd.concat(
            [pd.read_parquet(d / f"heads_{j}.parquet") for j in range(n)],
            ignore_index=True,
        )
        z = part if z is None else z.merge(part, on=th_mod.KEYS, validate="1:1")
    assert z is not None and not z.duplicated(th_mod.KEYS).any()
    return z, list(runs["name"]), [float(t) for t in runs["threshold"]]


def draw_candidates(
    eligible: NDArray, slide: NDArray, per_slide: int, rng: np.random.Generator
) -> pd.DataFrame:
    """Up to `per_slide` random eligible nuclei of every slide of the pool, in drawn order."""
    rows = []
    for s in np.unique(slide[eligible]):
        pool = eligible[slide[eligible] == s]
        for k, c in enumerate(rng.permutation(pool)[:per_slide]):
            rows.append({"piece_row": int(s), "draw": k, "piece_seed": int(c)})
    out = pd.DataFrame(rows)
    out.insert(0, "seed_id", np.arange(len(out)))
    return out


def accept_seeds(
    cand: pd.DataFrame, xy: NDArray, max_size: int, per_slide: int, apart: float
) -> pd.DataFrame:
    """The seeds kept among the candidates, at most `per_slide` on a slide.

    In drawn order: a candidate is kept when its growth holds `max_size` carcinoma nuclei and
    its seed lies at least `apart` from the seeds already kept on the slide.
    """
    keep = []
    for _, g in cand.sort_values(["piece_row", "draw"]).groupby("piece_row"):
        kept: list[int] = []
        for c in g.itertuples():
            if c.carcinoma < max_size or len(kept) == per_slide:
                continue
            d = np.linalg.norm(xy[kept] - xy[c.piece_seed], axis=1)
            if (d >= apart).all():
                kept.append(int(c.piece_seed))
                keep.append(int(c.seed_id))
    out = cand[cand["seed_id"].isin(keep)].reset_index(drop=True)
    out.insert(0, "seed_index", np.arange(len(out)))
    return out


def stage_units(config: DictConfig, cohort: Cohort) -> None:
    ct, sw = config.ct, config.sweep
    out = sweep_dir(config, "units")
    assert not (out / "units.parquet").exists(), f"{out}: units exist"
    y = ct_mod.load_array(config, "y", mmap=False)
    slide = ct_mod.load_array(config, "slide", mmap=False)
    xy = ct_mod.load_array(config, "xy", mmap=False)
    share = ct_mod.load_array(
        config, f"share_{float(ct.piece_seed_radius_um):g}", mmap=False
    )
    ms = sizes(config)

    # candidate seeds: the transplants' rule, spread over the slides of the pool
    eligible = np.flatnonzero((y == 1) & (share >= float(ct.piece_seed_share)))
    rng = np.random.default_rng(int(sw.seeds.candidates))
    cand = draw_candidates(eligible, slide, int(sw.candidates_per_slide), rng)
    cand.to_parquet(out / "candidates.parquet", index=False)
    nested = sweep_dir(config, "units", "nested")
    for f in nested.glob("*.parquet"):
        f.unlink()
    job = {
        "slides": ct_mod.slides_table(config, cohort.data),
        "arrays": str(ct_mod.arrays_dir(config)),
        "candidates": str(out / "candidates.parquet"),
        "max_size": ms[-1],
        "grow_size": int(sw.grow_size),
        "out_dir": str(nested),
        **cohort.params,
    }
    ct_mod.run_shards(
        config,
        str(ct.commit),
        job,
        "sweep_nested",
        int(ct.shards_cpu),
        worker="piece_size_sweep_at_commit",
    )
    grown = pd.concat(
        [pd.read_parquet(f) for f in sorted(nested.glob("nested_meta_*.parquet"))]
    )
    cand = cand.merge(grown, on="seed_id", validate="1:1")
    seeds = accept_seeds(
        cand, xy, ms[-1], int(sw.seeds_per_slide), float(sw.min_seed_distance_um)
    )
    members = pd.concat(
        [pd.read_parquet(f) for f in sorted(nested.glob("nested_[0-9]*.parquet"))]
    )
    members = members.merge(seeds[["seed_id", "seed_index"]], on="seed_id")
    members = members.sort_values(["seed_index", "rank"], ignore_index=True)
    assert len(members) == len(seeds) * ms[-1] and (y[members["gid"]] == 1).all()

    # units: one per seed and size; target = the first m carcinoma nuclei of the growth
    units, tmembers = [], []
    r_largest = np.empty(len(seeds))
    for s in seeds.itertuples():
        gids = members.loc[members["seed_index"] == s.seed_index, "gid"].to_numpy()
        assert gids[0] == s.piece_seed and (slide[gids] == s.piece_row).all()
        for j, m in enumerate(ms):
            g = gids[:m]
            c = xy[g].mean(0)
            d = np.linalg.norm(xy[g] - c, axis=1)
            unit = int(s.seed_index) * len(ms) + j
            units.append(
                {
                    "unit": unit,
                    "target": "P",
                    "seed_index": int(s.seed_index),
                    "row": int(s.piece_row),
                    "seed": int(g[np.argmin(d)]),  # crop seed: nearest the centroid
                    "m": m,
                    "r_target_um": float(d.max()),
                }
            )
            tmembers.append(pd.DataFrame({"unit": unit, "target": "P", "gid": g}))
            r_largest[s.seed_index] = float(d.max())
    units = pd.DataFrame(units)
    tmembers = pd.concat(tmembers, ignore_index=True)

    # donors: one benign and one carcinoma donor per seed, for all its sizes
    shares = ct_mod.Shares(config)
    finite = [float(r) for r in sw.radii_um]
    negative = ~cohort.data["slides"]["is_carcinoma"].to_numpy(bool)
    patient = cohort.patient[slide]  # of every nucleus
    pools = {
        "carcinoma": np.flatnonzero(
            (y == 1) & (share >= float(ct.donor_prefilter_share))
        ),
        "benign": np.flatnonzero(donor_class(config) & negative[slide] & (y == 0)),
    }
    label = {"carcinoma": 1, "benign": 0}
    density = sw.get("benign_donor_density")
    if density is not None:  # nuclei within the seed radius, relative to the seed's
        others = ct_mod.load_array(config, f"others_{float(ct.piece_seed_radius_um):g}")
        others = np.asarray(others)
    per_seed = []
    for s in tqdm(seeds.itertuples(), total=len(seeds), desc="donors"):
        for code, cond in enumerate(CONDITIONS):
            kind = DONOR_KIND[cond]
            pool = pools[kind]
            if density is not None and kind == "benign":
                pool = pool[others[pool] >= float(density) * others[s.piece_seed]]
            d = ct_mod.pick_donor(
                shares,
                pool,
                patient,
                int(cohort.patient[s.piece_row]),
                [R + r_largest[s.seed_index] for R in finite],
                label[kind],
                float(ct.donor_share),
                np.random.default_rng([int(sw.seeds.donors), int(s.seed_id), code]),
                int(ct.donor_max_draws),
            )
            per_seed.append(
                {
                    "seed_index": int(s.seed_index),
                    "condition": cond,
                    "kind": kind,
                    "donor_gid": d["donor_gid"],
                    "donor_row": int(slide[d["donor_gid"]]),
                    "draws": d["draws"],
                    "fallback": d["fallback"],
                    **{
                        f"share_R{R:g}": v
                        for R, v in zip(finite, d["shares"], strict=True)
                    },
                }
            )
    per_seed = pd.DataFrame(per_seed)
    donors = units[["unit", "target", "seed_index"]].merge(per_seed, on="seed_index")
    order = donors["condition"].map({c: i for i, c in enumerate(CONDITIONS)})
    donors = donors.assign(order=order).sort_values(["unit", "order"])
    donors = donors.drop(columns="order").reset_index(drop=True)
    host = donors.merge(units[["unit", "row"]], on="unit")
    assert len(donors) == 2 * len(units) and (host["donor_row"] != host["row"]).all()

    seeds.to_parquet(out / "seeds.parquet", index=False)
    members.to_parquet(out / "members.parquet", index=False)
    tmembers.to_parquet(out / "target_members.parquet", index=False)
    donors.to_parquet(out / "donors.parquet", index=False)
    units.to_parquet(out / "units.parquet", index=False)
    info = {
        "seed_pool": len(eligible),
        "seed_pool_slides": int(np.unique(slide[eligible]).size),
        "candidates": len(cand),
        "candidates_grown_from_seed": int((cand["carcinoma"] >= 0).sum()),
        "candidates_reaching_size": {
            str(m): int((cand["carcinoma"] >= m).sum()) for m in ms
        },
        "seeds": len(seeds),
        "seed_slides": int(seeds["piece_row"].nunique()),
        "units": len(units),
        "piece_radius_um_median_by_size": {
            str(m): float(v)
            for m, v in units.groupby("m")["r_target_um"].median().items()
        },
        "grown_nuclei_median_by_size": {
            str(m): float(members.loc[members["rank"] == m - 1, "prefix"].median())
            for m in ms
        },
        "donor_pools": {k: len(v) for k, v in pools.items()},
        "donor_fallbacks": per_seed.groupby("condition")["fallback"].sum().to_dict(),
        "donor_draws_median": per_seed.groupby("condition")["draws"].median().to_dict(),
        "donor_share_min": {
            cond: {f"{R:g}": float(g[f"share_R{R:g}"].min()) for R in finite}
            for cond, g in per_seed.groupby("condition")
        },
    }
    (out / "units.json").write_text(json.dumps(info, indent=1, default=int))
    print(json.dumps(info, indent=1, default=int))


# --------------------------------------------------------------------------
# build and predict
# --------------------------------------------------------------------------


def build_job(
    config: DictConfig,
    cohort: Cohort,
    units: Path,
    out: Path,
    work: Path | None = None,
) -> dict:
    """The job of the build workers for the units, their nuclei and donors in the folder `units`.

    `work`: the folder for the slide table of the workers (default: the transplants' cache).
    """
    ct = config.ct
    return {
        "mode": "build",
        "slides": ct_mod.slides_table(config, cohort.data, folder=work),
        "arrays": str(ct_mod.arrays_dir(config)),
        "targets": str(units / "units.parquet"),
        "target_members": str(units / "target_members.parquet"),
        "donors": str(units / "donors.parquet"),
        "radii_um": radii(config),
        "crop_size": int(ct.crop_size),
        "spill_um": float(ct.spill_um),
        "d_min_factor": float(ct.d_min_factor),
        "out_dir": str(out),
        **cohort.params,
    }


def stage_build(config: DictConfig, cohort: Cohort) -> None:
    ct = config.ct
    out = sweep_dir(config, "build")
    assert not any(out.glob("crops_*.parquet")), f"{out}: crops exist"
    job = build_job(config, cohort, sweep_dir(config, "units"), out)
    secs = ct_mod.run_shards(
        config, str(ct.commit), job, "sweep_build", int(ct.shards_cpu)
    )
    (sweep_dir(config) / "timing_build.json").write_text(json.dumps({"build_s": secs}))
    print(f"build: {secs:.0f} s")


def predict_job(
    config: DictConfig,
    cohort: Cohort,
    runs: pd.DataFrame,
    out: Path,
    heads: bool = True,
    work: Path | None = None,
) -> dict:
    """The job of the prediction workers for the models `runs` (`heads`: also the stored heads).

    `work`: the folder for the slide table of the workers (default: the transplants' cache).
    """
    ct = config.ct
    return {
        "slides": ct_mod.slides_table(config, cohort.data, folder=work),
        "arrays": str(ct_mod.arrays_dir(config)),
        "build_dir": str(sweep_dir(config, "build")),
        "build_shards": int(ct.shards_cpu),
        "runs": [
            {
                "checkpoint": r.checkpoint,
                "config": r.config,
                "name": r.name,
                "heads": str(th_mod.heads_file(config, r.eval_run)),
            }
            for r in runs.itertuples()
        ],
        "heads": [str(h) for h in config.sweep.heads] if heads else [],
        "feature_check": ct_mod.feature_check_file(config, cohort.data),
        "out_dir": str(out),
        **cohort.params,
    }


def stage_predict(config: DictConfig, cohort: Cohort) -> None:
    ct = config.ct
    out = sweep_dir(config, "predictions")
    job = predict_job(config, cohort, th_mod.main_models(config), out)
    secs = ct_mod.run_shards(
        config,
        str(ct.commit),
        job,
        "sweep_predict",
        int(ct.shards_gpu),
        worker="context_transplant_heads_at_commit",
    )
    (sweep_dir(config) / "timing_predict.json").write_text(
        json.dumps({"predict_s": secs})
    )
    print(f"predict: {secs:.0f} s")


def stage_predict_comparisons(config: DictConfig, cohort: Cohort, out: Path) -> None:
    """The stored crops predicted by the other models, each with the code of its commit.

    The burden-balanced heads exist for the models of `balanced_head` only; the other models are
    read by their own head. `sweep.predict_only` names the comparisons to predict (null: all).
    The logits go to `out` (the results folder of the run), so they are logged to the run; its
    id is then the comparison's `predictions_run`. The crops and features are only read, the
    files of training runs are fetched from MLflow, and the workers' job files and logs are
    temporary.
    """
    only = config.sweep.get("predict_only")
    done = []
    with TemporaryDirectory() as tmp:
        for name, runs in comparison_runs(config).items():
            if only is not None and name not in only:
                continue
            for commit, group in runs.groupby("commit", sort=True):
                heads = all(
                    th_mod.heads_file(config, r).exists() for r in group["eval_run"]
                )
                folder = out / comparison_artifact(name, str(commit))
                folder.mkdir(parents=True)
                group = training_models(config, group, Path(tmp))
                job = predict_job(config, cohort, group, folder, heads, Path(tmp))
                start = time.time()
                run_worker(
                    "context_transplant_heads_at_commit",
                    str(commit),
                    job,
                    Path(tmp),
                    f"sweep_predict_{name}_{commit}",
                    shards=int(config.ct.shards_gpu),
                    threads=int(config.ct.threads_per_shard),
                )
                PREDICTED[name, str(commit)] = folder
                done.append(
                    {
                        "comparison": name,
                        "commit": str(commit),
                        "models": list(group["name"]),
                        "training_or_evaluation_runs": list(group["eval_run"]),
                        "artifact": comparison_artifact(name, str(commit)),
                        "seconds": time.time() - start,
                    }
                )
                print(f"predict {name} at {commit}: {done[-1]['seconds']:.0f} s")
    (out / "predicted_comparisons.json").write_text(json.dumps(done, indent=1))


# --------------------------------------------------------------------------
# analyze
# --------------------------------------------------------------------------


def crossing_size(ms: list[int], recall: NDArray, level: float) -> float:
    """The size at which recall first reaches `level`, linear in log size between the sizes.

    The smallest size if recall is already there, infinity if no size reaches it.
    """
    r = np.asarray(recall, float)
    above = np.flatnonzero(r >= level)
    if len(above) == 0:
        return float("inf")
    i = int(above[0])
    if i == 0:
        return float(ms[0])
    t = (level - r[i - 1]) / (r[i] - r[i - 1])
    return float(np.exp(np.log(ms[i - 1]) + t * (np.log(ms[i]) - np.log(ms[i - 1]))))


def crossing_interval(reps: NDArray, level: float) -> tuple[float, float]:
    """Percentile interval of crossing sizes; a bound is infinite when that many resamples never cross."""
    tail = (1 - level) / 2
    lo, hi = np.quantile(np.asarray(reps, float), [tail, 1 - tail], method="nearest")
    return float(lo), float(hi)


def load_crops(config: DictConfig) -> pd.DataFrame:
    """One row per crop of the pieces."""
    b = sweep_dir(config, "build")
    parts = [f"crops_{j}.parquet" for j in range(int(config.ct.shards_cpu))]
    meta = pd.concat([pd.read_parquet(b / f) for f in parts], ignore_index=True)
    assert meta["crop_id"].is_unique
    return meta


def load_sweep(config: DictConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    p = sweep_dir(config, "predictions")
    parts = [f"heads_{j}.parquet" for j in range(int(config.ct.shards_cpu))]
    z = pd.concat([pd.read_parquet(p / f) for f in parts], ignore_index=True)
    assert not z.duplicated(th_mod.KEYS).any()
    return load_crops(config), z


def composition(config: DictConfig, meta: pd.DataFrame) -> pd.DataFrame:
    """Per crop: the carcinoma share among its nuclei outside the piece."""
    y = ct_mod.load_array(config, "y", mmap=False)
    b = sweep_dir(config, "build")
    rows = []
    for j in range(int(config.ct.shards_cpu)):
        crops = pd.read_parquet(b / f"crops_{j}.parquet")
        with np.load(b / f"members_{j}.npz") as z:
            gid, role = z["gid"], z["role"]
        other = role != TARGET
        start = crops["start"].to_numpy()
        car = np.add.reduceat(((y[gid] == 1) & other).astype(np.int64), start)
        n = np.add.reduceat(other.astype(np.int64), start)
        rows.append(
            pd.DataFrame(
                {
                    "crop_id": crops["crop_id"],
                    "others": n,
                    "others_carcinoma_share": car / np.maximum(n, 1),
                }
            )
        )
    out = meta.merge(pd.concat(rows), on="crop_id", validate="1:1")
    assert len(out) == len(meta)
    return out


def composition_table(
    config: DictConfig, comp: pd.DataFrame, units: pd.DataFrame
) -> pd.DataFrame:
    c = comp.merge(units[["unit", "m"]], on="unit", validate="m:1")
    rows = []
    for (cond, R, m), g in c.groupby(["condition", "R_um", "m"]):
        rows.append(
            {
                "condition": cond,
                "surroundings_replaced": radius_label(config, R),
                "piece_nuclei": m,
                "crops": len(g),
                "crop_nuclei_median": float(g["n_crop"].median()),
                "crop_radius_um_median": float(g["crop_radius_um"].median()),
                "piece_nuclei_in_crop_share": float(
                    g["targets_in_crop"].sum() / g["n_target"].sum()
                ),
                "inserted_in_crop_median": float(g["n_inserted_in_crop"].median()),
                # of the nuclei outside the piece, the share that is original tissue
                "original_share_median": float(
                    1 - (g["n_inserted_in_crop"] / g["others"].clip(lower=1)).median()
                ),
                "others_carcinoma_share_median": float(
                    g["others_carcinoma_share"].median()
                ),
                "others_carcinoma_share_mean": float(
                    g["others_carcinoma_share"].mean()
                ),
            }
        )
    return pd.DataFrame(rows)


def recall_tables(
    config: DictConfig,
    pt: pd.DataFrame,
    units: pd.DataFrame,
    W: NDArray,
    variants: dict[str, float],
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Recall and median logit per head, nuclei set, condition, radius and size; critical sizes.

    The critical size at a level is the size at which the recall reaches it, the relative size
    the one at which this share of the recall in the own surroundings is reached. Also the recall
    curves over the sizes, (head, nuclei set, condition, R) -> (values, resamples).
    """
    level = float(config.rf.ci_level)
    ms = sizes(config)
    rows, curves = [], {}
    for head, t in variants.items():
        for nuclei, sub in (("piece", pt), ("core", pt[pt["core"]])):
            st = cta.target_stats(sub, head, t)
            st = st.merge(units[["unit", "m"]], on="unit", validate="m:1")
            for (cond, R), g in st.groupby(["condition", "R_um"]):
                summ = [cta.Summ(g[g["m"] == m], W) for m in ms]
                for m, s in zip(ms, summ, strict=True):
                    r = cta.row_of(head, "P", cond, R, s, level)
                    r.pop("target")
                    rows.append(
                        {
                            "head": r.pop("model"),
                            "nuclei_set": nuclei,
                            "surroundings_replaced": radius_label(config, R),
                            "piece_nuclei": m,
                            "threshold": t,
                            **r,
                        }
                    )
                curves[head, nuclei, cond, float(R)] = (
                    np.array([s.rec for s in summ]),
                    np.stack([s.rec_b for s in summ], 1),
                )
    return pd.DataFrame(rows), critical_sizes(config, curves), curves


def critical_sizes(config: DictConfig, curves: dict) -> pd.DataFrame:
    """The critical and the relative size of every curve of `recall_tables`, per recall level."""
    level, ms, rows = float(config.rf.ci_level), sizes(config), []
    for (head, nuclei, cond, R), (recall, reps) in curves.items():
        own, own_reps = curves[head, nuclei, "none", 0.0]
        with np.errstate(divide="ignore", invalid="ignore"):
            left, left_reps = recall / own, reps / own_reps
        for target in (float(v) for v in config.sweep.recall_levels):
            row = {
                "head": head,
                "nuclei_set": nuclei,
                "condition": cond,
                "surroundings_replaced": radius_label(config, R),
                "recall_level": target,
            }
            for name, curve, resampled in (
                ("critical_size", recall, reps),
                ("relative_size", left, left_reps),
            ):
                crossed = [crossing_size(ms, r, target) for r in resampled]
                lo, hi = crossing_interval(crossed, level)
                size = crossing_size(ms, curve, target)
                row |= {name: size, f"{name}_lo": lo, f"{name}_hi": hi}
            ends = {"recall_smallest": recall[0], "recall_largest": recall[-1]}
            rows.append(row | ends)
    return pd.DataFrame(rows)


def prefix_recall(
    hit: NDArray, slide: NDArray, rank: NDArray, ms: list[int], W: NDArray
) -> tuple[NDArray, NDArray]:
    """Share of hits among the first m nuclei of every seed, per size: values and resamples.

    `hit`, `slide` and `rank` (the position of a nucleus in the growth of its seed) are per
    piece nucleus of the largest size; `W` holds the slide weights of the resamples.
    """
    rec, reps = [], []
    for m in ms:
        sel = rank < m
        h = np.bincount(slide[sel], weights=hit[sel], minlength=W.shape[1])
        n = np.bincount(slide[sel], minlength=W.shape[1]).astype(float)
        rec.append(h.sum() / n.sum())
        reps.append((W @ h) / (W @ n))
    return np.array(rec), np.stack(reps, 1)


def reference_recall(
    config: DictConfig, data: dict, members: pd.DataFrame, W: NDArray, ref: DictConfig
) -> tuple[pd.DataFrame, NDArray, NDArray]:
    """Recall of the piece nuclei by a model without context: table, values and resamples.

    The reference scores a nucleus from its own token, so its stored test predictions of the
    piece nuclei hold for every size and every surrounding. Each of its seeds is read at its
    validation threshold with the proposed model's false-positive rate over all benign nuclei;
    values and resamples are seed means.
    """
    level, ms = float(config.rf.ci_level), sizes(config)
    runs, thresholds = list(ref.eval_runs), [float(t) for t in ref.thresholds]
    assert len(runs) == len(thresholds)
    gid, rank = members["gid"].to_numpy(), members["rank"].to_numpy()
    slide = data["slide"][gid].astype(np.int64)
    per_seed = [
        prefix_recall(z[gid] >= t, slide, rank, ms, W)
        for z, t in zip(stored_scores(config, data, runs), thresholds, strict=True)
    ]
    rec = np.mean([r for r, _ in per_seed], 0)
    reps = np.mean([b for _, b in per_seed], 0)
    bounds = [percentile_interval(reps[:, j], level) for j in range(len(ms))]
    table = pd.DataFrame(
        {
            "reference": str(ref.title),
            "piece_nuclei": ms,
            "recall": rec,
            "recall_lo": [lo for lo, _ in bounds],
            "recall_hi": [hi for _, hi in bounds],
            "recall_seed_sd": np.std([r for r, _ in per_seed], 0, ddof=1),
            "nuclei": [int((rank < m).sum()) for m in ms],
        }
    )
    return table, rec, reps


def passing_rows(
    config: DictConfig, curves: dict, rec: NDArray, reps: NDArray
) -> pd.DataFrame:
    """The piece size from which a model in benign surroundings finds as much as its reference."""
    level, ms = float(config.rf.ci_level), sizes(config)
    rows = []
    for (head, nuclei, cond, R), (r, b) in curves.items():
        if nuclei != "piece" or cond != "T2":
            continue
        lo, hi = crossing_interval([crossing_size(ms, d, 0.0) for d in b - reps], level)
        rows.append(
            {
                "head": head,
                "surroundings_replaced": radius_label(config, R),
                "passing_size": crossing_size(ms, r - rec, 0.0),
                "passing_size_lo": lo,
                "passing_size_hi": hi,
                "recall_smallest": r[0],
                "reference_recall_smallest": rec[0],
            }
        )
    return pd.DataFrame(rows)


def paired_differences(
    config: DictConfig,
    curves: dict,
    base: dict,
    refs: tuple[NDArray, NDArray] | None = None,
    base_refs: tuple[NDArray, NDArray] | None = None,
) -> pd.DataFrame:
    """A model minus the proposed model on the same pieces, over the same slide resamples.

    Critical size (difference and ratio, over the resamples in which both cross), recall and
    the donor gap (S2 - T2) per size. With the no-context references of both (values,
    resamples) also what context takes from the tokens alone in benign surroundings
    (reference - recall) and the passing size.
    """
    level, ms = float(config.rf.ci_level), sizes(config)
    target = float(config.sweep.recall_levels[0])
    rows = []

    def add(
        key: tuple, quantity: str, m: float, a: float, b: float, d: NDArray
    ) -> dict:
        ok = np.isfinite(d)
        lo, hi = crossing_interval(d[ok], level) if ok.any() else (np.nan, np.nan)
        rows.append(
            {
                "nuclei_set": key[1],
                "condition": key[2],
                "surroundings_replaced": radius_label(config, key[3]),
                "quantity": quantity,
                "piece_nuclei": m,
                "proposed": a,
                "value": b,
                "difference": b - a,
                "difference_lo": lo,
                "difference_hi": hi,
                "resamples_compared": float(ok.mean()),
            }
        )
        return rows[-1]

    def crossings(reps: NDArray, at: float) -> NDArray:
        return np.array([crossing_size(ms, r, at) for r in reps])

    for key, (r, b) in curves.items():
        r0, b0 = base[key]
        c0, c = crossings(b0, target), crossings(b, target)
        with np.errstate(invalid="ignore"):
            d, q = c - c0, c / c0
        row = add(
            key,
            "critical size",
            np.nan,
            crossing_size(ms, r0, target),
            crossing_size(ms, r, target),
            d,
        )
        ok = np.isfinite(d)
        if ok.any():
            row["ratio"] = row["value"] / row["proposed"]
            row["ratio_lo"], row["ratio_hi"] = crossing_interval(q[ok], level)
        for j, m in enumerate(ms):
            add(key, "recall", m, r0[j], r[j], b[:, j] - b0[:, j])
        if key[2] != "T2":
            continue
        s2 = (key[0], key[1], "S2", key[3])
        g0, g = base[s2][0] - r0, curves[s2][0] - r
        gb = (curves[s2][1] - b) - (base[s2][1] - b0)
        for j, m in enumerate(ms):
            add((*key[:2], "S2 - T2", key[3]), "donor gap", m, g0[j], g[j], gb[:, j])
        if refs is None or base_refs is None or key[1] != "piece":
            continue
        (f, fb), (f0, fb0) = refs, base_refs
        for j, m in enumerate(ms):
            add(
                key,
                "loss against the tokens alone",
                m,
                f0[j] - r0[j],
                f[j] - r[j],
                (fb[:, j] - b[:, j]) - (fb0[:, j] - b0[:, j]),
            )
        add(
            key,
            "passing size",
            np.nan,
            crossing_size(ms, r0 - f0, 0.0),
            crossing_size(ms, r - f, 0.0),
            crossings(b - fb, 0.0) - crossings(b0 - fb0, 0.0),
        )
    # what replacing the tissue beyond the last radius adds, in benign surroundings: the growth
    # of the critical size (as a factor) and the change of the recall per size
    near, far = radii(config)[-2:]
    for key, (r, b) in curves.items():
        if key[2] != "T2" or key[3] != far:
            continue
        inner = (*key[:3], near)
        (r0, b0), (q, u), (q0, u0) = base[key], curves[inner], base[inner]
        with np.errstate(invalid="ignore", divide="ignore"):
            growth, growth0 = (
                crossings(x, target) / crossings(y, target)
                for x, y in ((b, u), (b0, u0))
            )
            ratio = growth / growth0
        value, proposed = (
            crossing_size(ms, x, target) / crossing_size(ms, y, target)
            for x, y in ((r, q), (r0, q0))
        )
        name = "growth of the critical size"
        row = add(key, name, np.nan, proposed, value, growth - growth0)
        row["surroundings_replaced"] = beyond = (
            f"{radius_label(config, far)} against {radius_label(config, near)}"
        )
        ok = np.isfinite(ratio)
        if ok.any():
            row["ratio"] = value / proposed
            row["ratio_lo"], row["ratio_hi"] = crossing_interval(ratio[ok], level)
        for j, m in enumerate(ms):
            change = (b[:, j] - u[:, j]) - (b0[:, j] - u0[:, j])
            row = add(
                key, "change of the recall", m, r0[j] - q0[j], r[j] - q[j], change
            )
            row["surroundings_replaced"] = beyond
    return pd.DataFrame(rows)


def own_token_groups(
    config: DictConfig, data: dict, members: pd.DataFrame, refs: dict[str, DictConfig]
) -> pd.DataFrame:
    """Piece nuclei by which of two models without context recognises them.

    A reference recognises a nucleus when its margin over the seeds' thresholds, averaged
    over the seeds, is not negative. Per nucleus: the margin of each reference (`own_<key>`)
    and the group (both, only one of them, neither).
    """
    gid = np.unique(members["gid"].to_numpy())
    own = pd.DataFrame({"gid": gid})
    for key, ref in refs.items():
        scores = stored_scores(config, data, list(ref.eval_runs))
        own[f"own_{key}"] = np.mean(
            [
                np.asarray(z[gid], np.float64) - float(t)
                for z, t in zip(scores, ref.thresholds, strict=True)
            ],
            0,
        )
    (a, ra), (b, rb) = refs.items()
    own["group"] = token_group(
        own[f"own_{a}"].to_numpy(), own[f"own_{b}"].to_numpy(), ra.title, rb.title
    )
    return own


def token_group(a: NDArray, b: NDArray, title_a: str, title_b: str) -> NDArray:
    return np.select(
        [(a >= 0) & (b >= 0), a >= 0, b >= 0],
        ["both", f"only {title_a}", f"only {title_b}"],
        "neither",
    )


def group_tables(
    config: DictConfig,
    pts: dict[str, tuple[pd.DataFrame, float, str]],
    units: pd.DataFrame,
    own: pd.DataFrame,
    W: NDArray,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Recall per group of `own_token_groups`, and how far the score follows the own tokens.

    `pts`: model title -> (piece table, threshold, key of its own reference). Surroundings:
    own and all replaced. The second table is Spearman's rho between the logit with context
    and the margin of the model's own reference, over the piece nuclei of a size.
    """
    level = float(config.rf.ci_level)
    recall, rank = [], []
    for title, (pt, t, key) in pts.items():
        p = pt.merge(units[["unit", "m"]], on="unit", validate="m:1")
        p = p.merge(own, on="gid", validate="m:1")
        p["hit"] = (p["z_model"] >= t).astype(float)
        p["where"] = [radius_label(config, R) for R in p["R_um"]]
        p = p[p["where"].isin(["own", "all"])]
        for (cond, where, m), g in p.groupby(["condition", "where", "m"]):
            base = {
                "model": title,
                "condition": cond,
                "surroundings_replaced": where,
                "piece_nuclei": m,
            }
            for group, q in [*g.groupby("group"), ("all nuclei", g)]:
                row = q["row"].to_numpy()
                h = np.bincount(row, weights=q["hit"].to_numpy(), minlength=W.shape[1])
                n = np.bincount(row, minlength=W.shape[1]).astype(float)
                reps = (W @ h) / np.maximum(W @ n, 1e-9)
                lo, hi = percentile_interval(reps[(W @ n) > 0], level)
                recall.append(
                    {
                        **base,
                        "group": group,
                        "recall": h.sum() / n.sum(),
                        "recall_lo": lo,
                        "recall_hi": hi,
                        "nuclei": len(q),
                        "slides": int((n > 0).sum()),
                    }
                )
            rank.append(
                {
                    **base,
                    "spearman_logit_vs_own_tokens": spearman(
                        g[f"own_{key}"].to_numpy(), g["z_model"].to_numpy()
                    ),
                    "nuclei": len(g),
                }
            )
    return pd.DataFrame(recall), pd.DataFrame(rank)


GROUP_CONTRASTS = (  # (group, minus group, what the difference isolates)
    ("only model", "neither", "model's reference without the proposed one's"),
    ("both", "only proposed", "model's reference beside the proposed one's"),
    ("only proposed", "neither", "proposed reference without the model's"),
    ("both", "only model", "proposed reference beside the model's"),
)


def group_sums(p: pd.DataFrame, S: int) -> dict[str, dict[str, NDArray]]:
    """Per group (and all nuclei): per-slide sums of nuclei, hits, margins and shifts."""
    out = {}
    for group, q in [*p.groupby("group"), ("all nuclei", p)]:
        row = q["row"].to_numpy()
        out[str(group)] = {
            "n": np.bincount(row, minlength=S).astype(float),
            **{
                c: np.bincount(row, weights=q[c].to_numpy(np.float64), minlength=S)
                for c in ("hit", "margin", "shift")
            },
        }
    return out


def group_comparison(
    config: DictConfig,
    pts: dict[str, tuple[pd.DataFrame, float]],
    units: pd.DataFrame,
    own: pd.DataFrame,
    W: NDArray,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Both models on the same groups of `own_token_groups`, over the same slide resamples.

    `pts`: "model" and "proposed" -> (piece table, threshold); `own` has the groups "both",
    "only model", "only proposed" and "neither". Per condition, size and group: recall, mean
    margin over the threshold and mean logit change against the own surroundings of each
    model, and model minus proposed. Second table: per model, recall differences between
    groups (`GROUP_CONTRASTS`). Surroundings: all replaced and own.
    """
    level, S = float(config.rf.ci_level), W.shape[1]
    sums = {}
    for key, (pt, t) in pts.items():
        p = pt.merge(units[["unit", "m"]], on="unit", validate="m:1")
        p = p.merge(own, on="gid", validate="m:1")
        p = p[[radius_label(config, R) in ("own", "all") for R in p["R_um"]]]
        p = p.assign(
            hit=(p["z_model"] >= t).astype(float),
            margin=p["z_model"] - t,
            shift=p["z_model"] - p["z_model_unmod"],
        )
        for (cond, m), g in p.groupby(["condition", "m"]):
            sums[key, cond, m] = group_sums(g, S)
    paired, contrasts = [], []
    for (key, cond, m), by in sums.items():
        base = {"condition": cond, "piece_nuclei": m}
        for a, b, what in GROUP_CONTRASTS:
            if a not in by or b not in by:
                continue
            ra_b, rb_b = ((W @ by[g]["hit"]) / (W @ by[g]["n"]) for g in (a, b))
            lo, hi = percentile_interval(ra_b - rb_b, level)
            contrasts.append(
                {
                    "model": key,
                    **base,
                    "contrast": f"{a} minus {b}",
                    "isolates": what,
                    "difference": by[a]["hit"].sum() / by[a]["n"].sum()
                    - by[b]["hit"].sum() / by[b]["n"].sum(),
                    "difference_lo": lo,
                    "difference_hi": hi,
                }
            )
        if key != "model":
            continue
        other = sums["proposed", cond, m]
        for group, s in by.items():
            o = other[group]
            row = {**base, "group": group, "nuclei": int(s["n"].sum())}
            for c in ("hit", "margin", "shift"):
                name = "recall" if c == "hit" else c
                v, v0 = s[c].sum() / s["n"].sum(), o[c].sum() / o["n"].sum()
                d = (W @ s[c]) / (W @ s["n"]) - (W @ o[c]) / (W @ o["n"])
                lo, hi = percentile_interval(d, level)
                row |= {
                    f"{name}_model": v,
                    f"{name}_proposed": v0,
                    f"{name}_difference": v - v0,
                    f"{name}_difference_lo": lo,
                    f"{name}_difference_hi": hi,
                }
            paired.append(row)
    return pd.DataFrame(paired), pd.DataFrame(contrasts)


def piece_table(
    config: DictConfig,
    logits: pd.DataFrame,
    meta: pd.DataFrame,
    units: pd.DataFrame,
    members: pd.DataFrame,
) -> tuple[pd.DataFrame, int]:
    """`paired` with the seed of every unit and the flag of the seed's core nuclei."""
    pt, unpaired = paired(logits, meta)
    pt = pt.merge(units[["unit", "seed_index"]], on="unit", validate="m:1")
    core = members.loc[members["rank"] < int(config.sweep.core), ["seed_index", "gid"]]
    core = pd.MultiIndex.from_frame(core)
    pt["core"] = pd.MultiIndex.from_frame(pt[["seed_index", "gid"]]).isin(core)
    return pt, unpaired


def comparison_tables(
    config: DictConfig,
    data: dict,
    meta: pd.DataFrame,
    units: pd.DataFrame,
    members: pd.DataFrame,
    W: NDArray,
    proposed: dict,
) -> tuple[dict[str, pd.DataFrame], dict]:
    """Recall by size and critical sizes of the other models that read the crops.

    Seed-mean logits of the model's own head at the seed mean of its thresholds: each seed's
    validation threshold with the proposed model's false-positive rate over all benign nuclei.
    Every model is compared with the proposed one over the same resamples (`proposed`: its
    piece table `pt`, `threshold`, `curves` and the `reference` values and resamples). A
    comparison with a `reference` (the same tokens without context, as `sweep.reference`)
    also gets the reference's recall, its passing size and the recall by which of the two
    references recognises a nucleus, for both models on the same groups; with a
    `logit_tolerance` the critical sizes at the threshold moved by that much either way.
    Tables: recall, critical, reference, passing, paired, groups, rank, tolerance,
    group_pairs, group_contrasts, and paired_between: the pairs of `sweep.between` (a minus b,
    "proposed" for the proposed model) compared as each model with the proposed one. Checks
    per comparison.
    """
    scores, crit, refs, passing, checks = [], [], [], [], {}
    paired_rows, groups, rank, tolerance = [], [], [], []
    group_pairs, group_contrasts = [], []
    curves_of = {"proposed": proposed["curves"]}
    for name in comparison_runs(config):
        z, names, thresholds = comparison_logits(config, name)
        logits = seed_mean(z, names)
        variants = {"model": float(np.mean(thresholds))}
        pt, unpaired = piece_table(config, logits, meta, units, members)
        s, c, curves = recall_tables(config, pt, units, W, variants)
        curves_of[name] = curves
        title = str(config.sweep.comparisons[name].title)
        tables = [(s, scores), (c, crit)]
        ref = config.sweep.comparisons[name].get("reference")
        own_refs = None
        if ref is not None:
            table, rec, reps = reference_recall(config, data, members, W, ref)
            own_refs = (rec, reps)
            own = own_token_groups(
                config,
                data,
                members,
                {"model": ref, "proposed": config.sweep.reference},
            )
            both = {
                title: (pt, variants["model"], "model"),
                PROPOSED: (proposed["pt"], proposed["threshold"], "proposed"),
            }
            by_group, by_rank = group_tables(config, both, units, own, W)
            groups.append(by_group.assign(comparison=title))
            rank.append(by_rank.assign(comparison=title))
            short = {
                "both": "both",
                "neither": "neither",
                f"only {ref.title}": "only model",
                f"only {config.sweep.reference.title}": "only proposed",
            }
            pair = {
                "model": (pt, variants["model"]),
                "proposed": (proposed["pt"], proposed["threshold"]),
            }
            g_pair, g_con = group_comparison(
                config, pair, units, own.assign(group=own["group"].map(short)), W
            )
            group_pairs.append(g_pair.assign(comparison=title))
            group_contrasts.append(
                g_con.assign(
                    model=g_con["model"].map({"model": title, "proposed": PROPOSED}),
                    comparison=title,
                )
            )
            tables += [
                (table, refs),
                (passing_rows(config, curves, rec, reps), passing),
            ]
        diff = paired_differences(
            config, curves, proposed["curves"], own_refs, proposed["reference"]
        )
        tables.append((diff, paired_rows))
        shift = config.sweep.comparisons[name].get("logit_tolerance")
        for d in [] if shift is None else [-float(shift), float(shift)]:
            moved = {"model": variants["model"] + d}
            moved_crit = recall_tables(config, pt, units, W, moved)[1]
            moved_crit.insert(1, "threshold_shift", d)
            tables.append((moved_crit, tolerance))
        for table, rows in tables:
            table = table.drop(columns="head", errors="ignore")
            table.insert(0, "model", title)
            rows.append(table)
        checks[name] = {
            "nuclei_rows": len(logits),
            "piece_nuclei_rows_outside_the_unmodified_crop": unpaired,
            "threshold_seed_mean": variants["model"],
            "max_abs_dlogit_original_head_vs_model": {
                m: float((z[f"original@{m}"] - z[m]).abs().max())
                for m in names
                if f"original@{m}" in z
            },
        }
    parts = {
        "recall": scores,
        "critical": crit,
        "reference": refs,
        "passing": passing,
        "paired": paired_rows,
        "groups": groups,
        "rank": rank,
        "tolerance": tolerance,
        "group_pairs": group_pairs,
        "group_contrasts": group_contrasts,
    }
    tables = {
        k: pd.concat(v, ignore_index=True) if v else pd.DataFrame()
        for k, v in parts.items()
    }
    between = []
    for a, b in config.sweep.get("between") or []:
        d = paired_differences(config, curves_of[a], curves_of[b])
        d = d.rename(columns={"proposed": "base", "value": "model"})
        d.insert(0, "base_model", b)
        d.insert(0, "model_name", a)
        between.append(d)
    tables["paired_between"] = (
        pd.concat(between, ignore_index=True) if between else pd.DataFrame()
    )
    return tables, checks


def seed_mean(z: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """The keys of the stored logits `z` with the mean of the seed columns `cols` as z_model."""
    logits = z[th_mod.KEYS].copy()
    logits["z_model"] = z[cols].to_numpy(np.float64).mean(1)
    return logits


def model_logits(
    config: DictConfig, name: str, z_main: pd.DataFrame
) -> tuple[pd.DataFrame, list[str], list[float]]:
    """Stored logits, seed columns and thresholds of a comparison or of "proposed".

    The proposed model has its own predictions on PANDA (`z_main`) and is one of the
    comparisons on another cohort.
    """
    if name not in (config.sweep.get("comparisons") or {}):
        cols = list(th_mod.main_models(config)["name"])
        return z_main, cols, [float(t) for t in rf.thresholds(config)]
    return comparison_logits(config, name)


def model_names(config: DictConfig) -> list[str]:
    """All models that read the pieces, the proposed model first."""
    return ["proposed", *(n for n in comparison_runs(config) if n != "proposed")]


def model_pairs(config: DictConfig) -> list[tuple[str, str]]:
    """The pairs compared on the same pieces: with the proposed model, and `sweep.between`."""
    pairs = [(name, "proposed") for name in model_names(config)[1:]]
    return pairs + [(str(a), str(b)) for a, b in config.sweep.get("between") or []]


def per_seed_tables(
    config: DictConfig,
    z_main: pd.DataFrame,
    meta: pd.DataFrame,
    units: pd.DataFrame,
    members: pd.DataFrame,
    W: NDArray,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Recall of the piece nuclei by every seed alone of the models of `sweep.per_seed`.

    Each seed at its own threshold, next to the seed mean at the mean threshold (as the main
    tables). Also the donor gap (tumour minus benign tissue everywhere else) per seed and size.
    """
    rows = []
    for name in config.sweep.get("per_seed") or []:
        z, cols, thr = model_logits(config, str(name), z_main)
        variants = [("seed mean", cols, float(np.mean(thr)))]
        variants += [
            (f"seed {i + 1}", [c], t)
            for i, (c, t) in enumerate(zip(cols, thr, strict=True))
        ]
        for label, use, t in variants:
            pt, _ = piece_table(config, seed_mean(z, use), meta, units, members)
            s = recall_tables(config, pt, units, W, {"model": t})[0]
            s = s[s["nuclei_set"] == "piece"].drop(columns="head")
            s.insert(0, "seeds", label)
            s.insert(0, "model", str(name))
            rows.append(s)
        print(f"  per seed: {name}", flush=True)
    if not rows:
        return pd.DataFrame(), pd.DataFrame()
    table = pd.concat(rows, ignore_index=True)
    whole = table[table["surroundings_replaced"] == "all"]
    wide = whole.pivot_table(
        index=["model", "seeds", "piece_nuclei"],
        columns="condition",
        values="recall",
        sort=False,
    )
    gap = (wide["S2"] - wide["T2"]).rename("donor_gap").reset_index()
    gap = gap.merge(
        wide[["T2", "S2"]].rename(columns={"T2": "recall_T2", "S2": "recall_S2"}),
        left_on=["model", "seeds", "piece_nuclei"],
        right_index=True,
    )
    return table, gap


def piece_auroc(
    config: DictConfig,
    z_main: pd.DataFrame,
    meta: pd.DataFrame,
    units: pd.DataFrame,
    W: NDArray,
) -> pd.DataFrame:
    """Per piece: AUROC of its nuclei against the benign donor nuclei within `ct.spill_um` of it.

    Needs no threshold. The crops with donor tissue everywhere else (benign T2, tumour S2), seed-
    mean logits; the mean over the pieces of a size with an interval over the slide resamples
    (pieces weighted by their slide), for the proposed model and every comparison, and paired
    differences on the same pieces: every comparison minus the proposed model and the pairs of
    `sweep.between`. Pieces without benign nuclei near them are left out (column pieces).
    """
    level = float(config.rf.ci_level)
    y_all = ct_mod.load_array(config, "y")
    crops = meta[
        (meta["R_um"] >= float(config.sweep.all_radius_um))
        & meta["condition"].isin(CONDITIONS)
    ]
    crops = crops[["crop_id", "unit", "condition", "row"]].merge(
        units[["unit", "m"]], on="unit", validate="m:1"
    )

    def crop_auroc(g: pd.DataFrame) -> float:
        pos = (g["role"] == TARGET).to_numpy()
        neg = ((g["role"] > TARGET) & (g["y"] == 0)).to_numpy()
        if not pos.any() or not neg.any():
            return np.nan
        z = g["z_model"].to_numpy()
        return auroc(z[pos], z[neg])

    per = {}
    for name in model_names(config):
        z, cols, _ = model_logits(config, name, z_main)
        t = seed_mean(z, cols)
        t = t[t["crop_id"].isin(crops["crop_id"])]
        t["y"] = np.asarray(y_all[t["gid"].to_numpy()])
        a = t.groupby("crop_id")[["role", "y", "z_model"]].apply(crop_auroc)
        a = a.rename("auroc").reset_index()
        per[name] = crops.merge(a, on="crop_id", validate="1:1").set_index("crop_id")
        print(f"  piece AUROC: {name}", flush=True)

    def summary(values: pd.Series, rows: pd.Series) -> dict:
        ok = values.notna().to_numpy()
        v, w = values.to_numpy()[ok], W[:, rows.to_numpy()[ok]]
        lo, hi = percentile_interval((w @ v) / w.sum(1), level)
        return {"value": float(v.mean()), "lo": lo, "hi": hi, "pieces": int(ok.sum())}

    rows = []
    for name, p in per.items():
        for (cond, m), g in p.groupby(["condition", "m"]):
            rows.append(
                {"model": name, "base": "", "condition": cond, "piece_nuclei": m}
                | summary(g["auroc"], g["row"])
            )
    for a, b in model_pairs(config):
        d = per[a].copy()
        d["auroc"] = per[a]["auroc"] - per[b]["auroc"].reindex(per[a].index)
        for (cond, m), g in d.groupby(["condition", "m"]):
            rows.append(
                {"model": a, "base": b, "condition": cond, "piece_nuclei": m}
                | summary(g["auroc"], g["row"])
            )
    return pd.DataFrame(rows)


def neighbour_values(z: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Per crop: its core tumour nuclei and the benign epithelium next to the piece.

    `z` holds the logits z_model of the nuclei of the piece (`core`: those of the smallest
    piece) and of its benign neighbours (`near`). Mean logits and their difference, the shares
    at or above the threshold and the AUROC of all nuclei of the piece against the neighbours;
    crops without neighbours are left out.
    """
    crop = z["crop_id"]
    logit, called = z["z_model"], (z["z_model"] >= threshold).astype(float)
    out = pd.DataFrame(
        {
            f"{kind}{quantity}": values.where(z[column]).groupby(crop).mean()
            for kind, column in (("tumour", "core"), ("neighbour", "near"))
            for quantity, values in (("_logit", logit), ("_called", called))
        }
    )
    out["logit_difference"] = out["tumour_logit"] - out["neighbour_logit"]
    ranks = logit.groupby(crop).rank().where(~z["near"]).groupby(crop)
    n, near = ranks.count(), z["near"].groupby(crop).sum()
    out["piece_auroc"] = (ranks.sum() - n * (n + 1) / 2) / (n * near)
    return out.dropna()


def neighbour_table(
    config: DictConfig,
    z_main: pd.DataFrame,
    meta: pd.DataFrame,
    units: pd.DataFrame,
    members: pd.DataFrame,
    W: NDArray,
) -> pd.DataFrame:
    """What replacing tumour further away does to a tumour nucleus and to its benign neighbours.

    The crops with benign donor tissue. The tissue within the smallest radius of the piece is
    the same in all of them; only the tissue beyond it changes from the original tumour to
    benign as the radius grows. The core tumour nuclei and the benign epithelium within
    `ct.spill_um` of the piece (all benign nuclei of a cohort without tissue classes) are the
    same nuclei at every radius. A model that judges a
    nucleus by itself or by its nearest neighbours changes neither; a model that judges the
    region moves both together, so their levels change and their difference does not.

    Means over the pieces per model, piece size and radius, with intervals over the slide
    resamples. A row with `minus_replaced` is the change from that radius, a row with `base` the
    difference from that model on the same pieces (the pairs of `piece_auroc`). The rows of
    `sweep.neighbour_sizes` take the pieces of these sizes together.
    """
    level = float(config.rf.ci_level)
    benign = (ct_mod.load_array(config, "y") == 0) & donor_class(config)
    Rs = radii(config)
    crops = meta.loc[(meta["condition"] == "T2") & meta["R_um"].isin(Rs)]
    crops = crops[["crop_id", "unit", "R_um"]].merge(
        units[["unit", "seed_index"]], on="unit", validate="m:1"
    )
    core = members.loc[members["rank"] < int(config.sweep.core), ["seed_index", "gid"]]
    core = pd.MultiIndex.from_frame(core)
    per = {}
    for name in model_names(config):
        z, cols, thr = model_logits(config, name, z_main)
        z = seed_mean(z[z["crop_id"].isin(crops["crop_id"])], cols)
        z = z.merge(crops, on="crop_id", validate="m:1")
        piece = z["role"] == TARGET
        z["near"] = ~piece & benign[z["gid"].to_numpy()]
        z["core"] = piece & pd.MultiIndex.from_frame(z[["seed_index", "gid"]]).isin(
            core
        )
        z = z[piece | z["near"]]
        z = z[z.groupby(["unit", "gid"])["crop_id"].transform("size") == len(Rs)]
        values = neighbour_values(z, float(np.mean(thr)))
        per[name] = (
            crops.merge(values, left_on="crop_id", right_index=True)
            .pivot(index="unit", columns="R_um", values=list(values))
            .dropna()
        )
        print(f"  neighbours: {name}", flush=True)

    pooled = [int(m) for m in config.sweep.neighbour_sizes]
    groups = {str(m): [m] for m in sizes(config)}
    groups[" + ".join(map(str, pooled))] = pooled
    pairs = [(name, "") for name in per] + model_pairs(config)
    labels = {R: radius_label(config, R) for R in Rs}
    steps = [(R, None) for R in Rs]
    steps += [(R, S) for i, S in enumerate(Rs) for R in Rs[i + 1 :]]
    info = units.set_index("unit")
    rows = []
    for a, b in pairs:
        wide = (per[a] - per[b]).dropna() if b else per[a]
        pieces = info.loc[wide.index]
        for size, ms in groups.items():
            at = pieces["m"].isin(ms).to_numpy()
            if not at.any():
                continue
            w = W[:, pieces["row"].to_numpy()[at]]
            for quantity in wide.columns.unique(0):
                v = wide.loc[at, quantity]
                for R, S in steps:
                    d = (v[R] if S is None else v[R] - v[S]).to_numpy()
                    lo, hi = percentile_interval((w @ d) / w.sum(1), level)
                    rows.append(
                        {
                            "model": a,
                            "base": b,
                            "piece_nuclei": size,
                            "pieces": len(d),
                            "quantity": quantity,
                            "surroundings_replaced": labels[R],
                            "minus_replaced": "" if S is None else labels[S],
                            "value": float(d.mean()),
                            "lo": lo,
                            "hi": hi,
                        }
                    )
    return pd.DataFrame(rows)


def near_table(
    config: DictConfig,
    logits: pd.DataFrame,
    meta: pd.DataFrame,
    units: pd.DataFrame,
    variants: dict[str, float],
) -> pd.DataFrame:
    """Piece nuclei against the benign nuclei within `spill_um` of them: AUROC and their false-positive rate."""
    y = np.asarray(ct_mod.load_array(config, "y")[logits["gid"].to_numpy()])
    t = logits.assign(y=y).merge(
        meta[["crop_id", "unit", "condition", "R_um"]], on="crop_id", validate="m:1"
    )
    t = t.merge(units[["unit", "m"]], on="unit", validate="m:1")
    rows = []
    for (cond, R, m), g in t.groupby(["condition", "R_um", "m"]):
        pos, neg = g[g["role"] == TARGET], g[(g["role"] > TARGET) & (g["y"] == 0)]
        for head, thr in variants.items():
            zp, zn = pos[f"z_{head}"].to_numpy(), neg[f"z_{head}"].to_numpy()
            rows.append(
                {
                    "head": head,
                    "condition": cond,
                    "surroundings_replaced": radius_label(config, R),
                    "piece_nuclei": m,
                    "piece_nuclei_total": len(pos),
                    "benign_nuclei_near": len(neg),
                    "auroc": auroc(zp, zn) if len(neg) else np.nan,
                    "benign_near_fpr": float((zn >= thr).mean())
                    if len(neg)
                    else np.nan,
                }
            )
    return pd.DataFrame(rows)


def size_bins(ms: list[int]) -> NDArray[np.float64]:
    """Bin edges at the geometric means of neighbouring sizes; open above the largest."""
    mid = np.sqrt(np.asarray(ms[:-1], float) * np.asarray(ms[1:], float))
    return np.r_[ms[0], mid, np.sqrt(ms[-1] * ms[-1] * ms[-1] / ms[-2]), np.inf]


def natural_foci(
    config: DictConfig, data: dict, W: NDArray, threshold: float
) -> pd.DataFrame:
    """Recall of the test slides' own foci by their number of carcinoma nuclei (stored predictions)."""
    level = float(config.rf.ci_level)
    ms = sizes(config)
    y, slide, focus = data["y"], data["slide"], data["focus"]
    assert np.array_equal(ct_mod.load_array(config, "key"), data["key"])
    car = np.flatnonzero(y == 1)
    gid = slide[car].astype(np.int64) * 10_000_000 + focus[car]
    _, inv, cnt = np.unique(gid, return_inverse=True, return_counts=True)
    size = cnt[inv]
    runs = list(config.ct.models.main.eval_runs)
    z = np.mean(np.stack(stored_scores(config, data, runs)).astype(np.float64), 0)[car]
    share = np.asarray(ct_mod.load_array(config, "share_200"))[car]
    edges = size_bins(ms)
    b = np.searchsorted(edges, size, side="right") - 1
    n_s = W.shape[1]
    rows = []
    for i in range(len(edges) - 1):
        sel = b == i
        if not sel.any():
            continue
        hit = np.bincount(slide[car][sel], weights=z[sel] >= threshold, minlength=n_s)
        n = np.bincount(slide[car][sel], minlength=n_s).astype(float)
        lo, hi = percentile_interval((W @ hit) / (W @ n), level)
        rows.append(
            {
                "focus_nuclei_from": int(np.ceil(edges[i])),
                "focus_nuclei_below": edges[i + 1],
                "sweep_size": ms[i] if i < len(ms) else np.nan,
                "foci": int(np.unique(gid[sel]).size),
                "slides": int((n > 0).sum()),
                "nuclei": int(sel.sum()),
                "recall": float(hit.sum() / n.sum()),
                "recall_lo": lo,
                "recall_hi": hi,
                "carcinoma_share_200um_median": float(np.nanmedian(share[sel])),
            }
        )
    return pd.DataFrame(rows)


def figure(
    config: DictConfig,
    scores: pd.DataFrame,
    natural: pd.DataFrame,
    reference: pd.DataFrame,
    path: Path,
) -> None:
    """Recall of the piece nuclei by piece size, one panel per head."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ms = sizes(config)
    ink, muted, grid = "#191919", "#666666", "#e4e4e4"
    # benign donor: one hue, darker with the replaced radius; the two references in gray
    lines = [
        ("none", "own", "own surroundings", "#4d4d4d", "o", "-"),
        ("S2", "all", "tumour donor everywhere (control)", "#9c9c9c", "s", "-"),
        ("T2", "200 um", "benign donor within 200 µm", "#84b9f3", "o", "-"),
        ("T2", "450 um", "benign donor within 450 µm", "#257de0", "o", "-"),
        ("T2", "all", "benign donor everywhere", "#0e3d7e", "o", "-"),
    ]
    heads = list(dict.fromkeys(scores["head"]))
    titles = {str(t.head): str(t.title) for t in config.sweep.head_titles}
    fig, axes = plt.subplots(
        1, len(heads), figsize=(4.3 * len(heads), 4.1), sharey=True, squeeze=False
    )
    for ax, head in zip(axes[0], heads, strict=True):
        sub = scores[(scores["head"] == head) & (scores["nuclei_set"] == "piece")]
        for cond, rad, lab, colour, marker, style in lines:
            g = sub[
                (sub["condition"] == cond) & (sub["surroundings_replaced"] == rad)
            ].sort_values("piece_nuclei")
            ax.fill_between(
                g["piece_nuclei"],
                g["recall_lo"],
                g["recall_hi"],
                color=colour,
                alpha=0.15,
                lw=0,
            )
            ax.plot(
                g["piece_nuclei"],
                g["recall"],
                color=colour,
                marker=marker,
                ms=6,
                mec="white",
                mew=1.2,
                lw=2,
                ls=style,
                solid_capstyle="round",
                label=lab,
            )
        if head == heads[0] and len(natural):
            nat = natural.dropna(subset=["sweep_size"])
            ax.plot(
                nat["sweep_size"],
                nat["recall"],
                color="#f47230",
                marker="D",
                ms=6,
                mec="white",
                mew=1.2,
                lw=2,
                ls=(0, (4, 2)),
                label="foci of the test slides as they are, by size",
            )
        if head == heads[0] and len(reference):
            ax.plot(
                reference["piece_nuclei"],
                reference["recall"],
                color="#00b894",
                marker="^",
                ms=6,
                mec="white",
                mew=1.2,
                lw=2,
                ls=(0, (1, 1.5)),
                label=f"{reference['reference'].iloc[0]}, any surroundings",
            )
        ax.set_xscale("log")
        ax.set_xticks(ms)
        ax.set_xticklabels([f"{m:,}" for m in ms], rotation=45, ha="right")
        ax.minorticks_off()
        ax.set_ylim(0, 1.02)
        ax.set_xlabel("carcinoma nuclei in the piece", color=ink)
        ax.set_title(titles.get(head, head), fontsize=10.5, color=ink)
        ax.grid(axis="y", color=grid, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=muted, labelsize=8.5, length=3)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(grid)
    axes[0][0].set_ylabel("share of piece nuclei found", color=ink)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=3,
        frameon=False,
        fontsize=8.5,
        labelcolor=ink,
        bbox_to_anchor=(0.5, 0.0),
    )
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)


PROPOSED = "shape tokens with context (proposed)"

# One hue per model next to the proposed model's blue, per figure of the comparisons
# (`sweep.comparisons.<name>.figure`). Each set is checked as a categorical palette on white; the
# markers differ as well, so a model is never told by its hue alone. A further comparison needs
# its own checked hue. A model's reference without context shares its hue and is dotted.
MODEL_STYLES = {
    "tokens": [("#c2477a", "s"), ("#f47230", "D")],
    "attention": [
        ("#f47230", "s"),
        ("#00b894", "^"),
        ("#f2a600", "D"),
        ("#ee7fac", "v"),
    ],
}


def models_figure(
    config: DictConfig,
    scores: pd.DataFrame,
    others: pd.DataFrame,
    reference: pd.DataFrame,
    path: Path,
    kind: str = "tokens",
) -> None:
    """Recall of the piece nuclei in benign tissue everywhere, by piece size, one line per model.

    The comparisons of the figure `kind`; the reference without context is drawn with the tokens.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ms = sizes(config)
    ink, muted, grid = "#191919", "#666666", "#e4e4e4"

    def benign_everywhere(table: pd.DataFrame) -> pd.DataFrame:
        keep = (
            (table["nuclei_set"] == "piece")
            & (table["condition"] == "T2")
            & (table["surroundings_replaced"] == "all")
        )
        return table[keep].sort_values("piece_nuclei")

    main = benign_everywhere(scores[scores["head"] == "model"])
    styles = MODEL_STYLES[kind]
    titles = [
        str(c.title)
        for c in config.sweep.comparisons.values()
        if str(c.get("figure", "tokens")) == kind
    ]
    groups = [(t, others[others["model"] == t]) for t in titles]
    assert len(groups) <= len(styles), "no checked hue for a further model"
    series = [(PROPOSED, main, "#257de0", "o", "-")]
    for (colour, marker), (title, g) in zip(styles, groups, strict=False):
        series.append((title, benign_everywhere(g), colour, marker, "-"))
    if kind != "tokens":
        reference = reference.iloc[:0]
    hues = {label: colour for label, _, colour, _, _ in series}
    fig, ax = plt.subplots(figsize=(6.4, 4.3))
    for label, g, colour, marker, style in series:
        ax.fill_between(
            g["piece_nuclei"],
            g["recall_lo"],
            g["recall_hi"],
            color=colour,
            alpha=0.15,
            lw=0,
        )
        ax.plot(
            g["piece_nuclei"],
            g["recall"],
            color=colour,
            marker=marker,
            ms=6,
            mec="white",
            mew=1.2,
            lw=2,
            ls=style,
            solid_capstyle="round",
            label=label,
        )
    # a reference (the same tokens without context) is dotted, in the hue of its model
    for model, g in reference.groupby("model", sort=False):
        ax.plot(
            g["piece_nuclei"],
            g["recall"],
            color=hues[str(model)],
            marker="^",
            ms=5,
            mec="white",
            mew=1.0,
            lw=2,
            ls=(0, (1, 1.5)),
            label=str(g["reference"].iloc[0]),
        )
    ax.axhline(0.5, color=muted, lw=0.8, ls=(0, (4, 3)))
    ax.set_xscale("log")
    ax.set_xticks(ms)
    ax.set_xticklabels([f"{m:,}" for m in ms], rotation=45, ha="right")
    ax.minorticks_off()
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("carcinoma nuclei in the piece", color=ink)
    ax.set_ylabel("share of piece nuclei found", color=ink)
    ax.set_title(
        "Tumour pieces with benign tissue everywhere else",
        fontsize=10.5,
        color=ink,
        loc="left",
    )
    ax.grid(axis="y", color=grid, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=muted, labelsize=8.5, length=3)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(grid)
    # fixed axes: a tight layout would shrink them under a longer legend, into the axis title
    fig.subplots_adjust(left=0.12, right=0.98, top=0.92, bottom=0.24)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.27),
        ncol=1,
        frameon=False,
        fontsize=8.5,
        labelcolor=ink,
    )
    fig.savefig(path, dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def paired(logits: pd.DataFrame, meta: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Piece nuclei of every crop with their logits in the unmodified crop of the same unit.

    As the transplant analysis; a piece nucleus outside the unmodified crop is left out and
    counted.
    """
    t = logits[logits["role"] == TARGET].merge(
        meta[["crop_id", "unit", "target", "row", "condition", "R_um"]],
        on="crop_id",
        validate="m:1",
    )
    cols = [c for c in t.columns if c.startswith("z_")]
    base = t.loc[t["condition"] == "none", ["unit", "gid", *cols]]
    base = base.rename(columns={c: f"{c}_unmod" for c in cols})
    out = t.merge(base, on=["unit", "gid"], validate="m:1")
    return out, len(t) - len(out)


def stage_analyze(config: DictConfig, out: Path) -> None:
    sw = config.sweep
    heads = [str(h) for h in sw.heads]
    data, ix = rf.test_data(config)
    W = rf.resample_weights(config, data, ix)
    models = th_mod.main_models(config)
    names = list(models["name"])
    units_dir = sweep_dir(config, "units")
    units = pd.read_parquet(units_dir / "units.parquet")
    members = pd.read_parquet(units_dir / "members.parquet")
    meta, z = load_sweep(config)
    assert set(meta["unit"]) == set(units["unit"])

    thr = th_mod.head_thresholds(config, models)
    thr = thr[thr["head"].isin(heads)]
    thr.to_csv(out / "thresholds.csv", index=False)
    mean_thr = thr.groupby("head")[str(config.th.threshold)].mean()
    # seed-mean logits; "model" = the model's own head at the transplant analysis' thresholds
    logits = z[th_mod.KEYS].copy()
    logits["z_model"] = z[names].to_numpy(np.float64).mean(1)
    for head in heads:
        cols = [f"{head}@{n}" for n in names]
        logits[f"z_{head}"] = z[cols].to_numpy(np.float64).mean(1)
    variants = {"model": float(np.mean(rf.thresholds(config)))}
    variants |= {head: float(mean_thr[head]) for head in heads if head != "original"}
    drop = [f"z_{h}" for h in heads if f"z_{h}" not in {f"z_{v}" for v in variants}]
    checks = {
        "nuclei_rows": len(logits),
        "max_abs_dlogit_original_head_vs_model": {
            n: float((z[f"original@{n}"] - z[n]).abs().max())
            for n in names
            if f"original@{n}" in z
        },
        "thresholds_seed_mean": variants,
        "threshold_kind": {"model": "youden", "heads": str(config.th.threshold)},
    }
    logits = logits.drop(columns=drop)

    pt, unpaired = piece_table(config, logits, meta, units, members)
    checks["piece_nuclei_rows_outside_the_unmodified_crop"] = unpaired
    checks["core_nuclei_per_crop"] = float(pt.groupby("crop_id")["core"].sum().mean())

    scores, crit, curves = recall_tables(config, pt, units, W, variants)
    scores.to_csv(out / "recall_by_size.csv", index=False)
    crit.to_csv(out / "critical_size.csv", index=False)
    reference, rec, reps = reference_recall(config, data, members, W, sw.reference)
    passing = passing_rows(config, curves, rec, reps)
    reference.to_csv(out / "reference_by_size.csv", index=False)
    passing.to_csv(out / "reference_passing_size.csv", index=False)
    near_table(config, logits, meta, units, variants).to_csv(
        out / "near_by_size.csv", index=False
    )
    comp = composition_table(config, composition(config, meta), units)
    comp.to_csv(out / "crop_composition.csv", index=False)
    natural = natural_foci(config, data, W, variants["model"])
    natural.to_csv(out / "natural_foci_by_size.csv", index=False)
    figure(config, scores, natural, reference, out / "recall_by_size.png")
    proposed = {
        "pt": pt,
        "threshold": variants["model"],
        "curves": {k: v for k, v in curves.items() if k[0] == "model"},
        "reference": (rec, reps),
    }
    comparisons, checks["comparisons"] = comparison_tables(
        config, data, meta, units, members, W, proposed
    )
    others = comparisons["recall"]
    if len(others):
        others.to_csv(out / "comparison_recall_by_size.csv", index=False)
        comparisons["critical"].to_csv(
            out / "comparison_critical_size.csv", index=False
        )
        comparisons["paired"].to_csv(
            out / "comparison_paired_differences.csv", index=False
        )
        extra = {
            "paired_between": "comparison_paired_between.csv",
            "groups": "comparison_recall_by_own_tokens.csv",
            "rank": "comparison_own_token_rank_correlation.csv",
            "tolerance": "comparison_critical_size_threshold_shift.csv",
            "group_pairs": "comparison_own_token_groups_paired.csv",
            "group_contrasts": "comparison_own_token_group_contrasts.csv",
        }
        for key, file in extra.items():
            if len(comparisons[key]):
                comparisons[key].to_csv(out / file, index=False)
        references = [reference.assign(model=PROPOSED)]
        if len(comparisons["reference"]):
            comparisons["reference"].to_csv(
                out / "comparison_reference_by_size.csv", index=False
            )
            comparisons["passing"].to_csv(
                out / "comparison_passing_size.csv", index=False
            )
            references.append(comparisons["reference"])
        reference = pd.concat(references, ignore_index=True)
        models_figure(config, scores, others, reference, out / "recall_by_model.png")
        kinds = {
            str(c.get("figure", "tokens")) for c in config.sweep.comparisons.values()
        }
        if "attention" in kinds:
            models_figure(
                config,
                scores,
                others,
                reference,
                out / "recall_by_attention.png",
                kind="attention",
            )
    per_seed, gap = per_seed_tables(config, z, meta, units, members, W)
    if len(per_seed):
        per_seed.to_csv(out / "recall_per_seed.csv", index=False)
        gap.to_csv(out / "donor_gap_per_seed.csv", index=False)
    aurocs = piece_auroc(config, z, meta, units, W)
    aurocs.to_csv(out / "piece_auroc_near_benign.csv", index=False)
    neighbours = neighbour_table(config, z, meta, units, members, W)
    neighbours.to_csv(out / "piece_and_neighbours.csv", index=False)

    info = json.loads((units_dir / "units.json").read_text())
    for name in ("timing_build", "timing_predict"):
        f = sweep_dir(config) / f"{name}.json"
        info |= json.loads(f.read_text()) if f.exists() else {}
    checks["units"] = info
    (out / "checks.json").write_text(json.dumps(checks, indent=1))
    pd.set_option("display.width", 250)
    wide = scores[scores["nuclei_set"] == "piece"].pivot_table(
        index=["head", "condition", "surroundings_replaced"],
        columns="piece_nuclei",
        values="recall",
        sort=False,
    )
    print(wide.round(3).to_string())
    print(crit.round(1).to_string())
    print(reference.round(3).to_string())
    print(passing.round(1).to_string())
    print(natural.round(3).to_string())
    if len(others):
        t2 = others[(others["nuclei_set"] == "piece") & (others["condition"] == "T2")]
        print(
            t2.pivot_table(
                index=["model", "surroundings_replaced"],
                columns="piece_nuclei",
                values="recall",
                sort=False,
            )
            .round(3)
            .to_string()
        )
        critical = comparisons["critical"]
        print(critical[critical["condition"] == "T2"].round(1).to_string())


STAGES = {
    "units": stage_units,
    "build": stage_build,
    "predict": stage_predict,
}


@with_cli_args(["+postprocessing=context_paper/piece_size_sweep"])
@hydra.main(
    config_path="../../configs", config_name="postprocessing", version_base=None
)
@autolog
def main(config: DictConfig, logger: MLFlowLogger) -> None:
    with results_folder(logger, config.mlflow_parent_run_id) as out:
        for stage in config.stages:
            print(f"== {stage}", flush=True)
            if stage in STAGES:
                STAGES[stage](config, radboud(config))
            elif stage == "predict_comparisons":
                stage_predict_comparisons(config, radboud(config), out)
            else:
                stage_analyze(config, out)
        check_private(out, run_ids=ct_mod.run_ids(config) | comparison_run_ids(config))


if __name__ == "__main__":
    main()
