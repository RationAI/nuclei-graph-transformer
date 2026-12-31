r"""The averaging baseline on the neighbor lists of the arms: is learned context more than smoothing?

The logit of the model without context, averaged over the nuclei that a model with context
reads: the list of the collator (`nearest_neighbors`: the 24 nearest nuclei, or the 12 nearest
and 12 far ones), the nucleus itself among them. The average needs no training and uses the
list in the simplest way. It is taken once, and as often as the models have layers
(`neighbor_average.passes`): each layer of a model reads the list once, so its field grows with
the layers, and so does that of a repeated average. What is averaged is the logit, or the
probability (`neighbor_average.averaged`): a logit is unbounded, so the nuclei that a model is
sure of weigh more in its average than they do in an average of probabilities.

Each average is read as `model_pairs` reads a model: the same two thresholds, from its own
scores on the validation slides, the same pieces, readings and resamples of slides as the
trained models of the arms (`reach_by_token`), which are read beside it. A model without
context scores a nucleus the same in every crop, so its logits in the crops of the exchange
test are those of the untouched test slides, and only the lists differ between the crops.

Written are the averages against the trained model of the same token and reach and against
the model without context (`pairs.csv`), and what the reach, the token and both together
change among the averages, as `reach_by_token` reads it among the trained models
(`contrasts.csv`, per `models`). What an average reproduces of a trained model is explained by
smoothing of the own scores. The seeds of the stored models without context are counted from
0 in their listed order; a seed of an average and the same seed of a trained model share
nothing, so the pairs are read on the means of the seeds only.

    python -m postprocessing.context_paper.neighbor_average
"""

import json
import multiprocessing
from pathlib import Path
from tempfile import TemporaryDirectory

import hydra
import numpy as np
import pandas as pd
from mlflow.tracking import MlflowClient
from numpy.typing import NDArray
from omegaconf import DictConfig
from rationai.mlkit import autolog, with_cli_args
from rationai.mlkit.lightning.loggers import MLFlowLogger
from scipy.special import expit
from tqdm import tqdm

import postprocessing.context_paper.arm_predictions as arms
import postprocessing.context_paper.coupling_table as ctab
import postprocessing.context_paper.model_pairs as pairs_mod
import postprocessing.context_paper.piece_size_sweep as ps
import postprocessing.context_paper.reach_by_token as rbt
import postprocessing.context_paper.separation_by_distance as sbd
import postprocessing.context_paper.transplant_heads as th_mod
import postprocessing.foci.foci_radboud as fr
import postprocessing.transplants.context_transplant as ct_mod
from nuclei_graph.data.datamodules.collator import nearest_neighbors
from postprocessing.common import results_folder
from postprocessing.privacy import check_private


TRAINED = "trained"  # the models of the arms, in the column `models` of the contrasts
# what is averaged over a list (`neighbor_average.averaged`)
LOGIT, PROBABILITY = "logit", "probability"
_G: dict = {}


def trained_name(token: str, dilation: int) -> str:
    return f"{token}, dilation {dilation}"


def alone_name(token: str) -> str:
    return f"{token} without context"


def passes_name(passes: int) -> str:
    return f"averaged {passes}x"


def average_name(token: str, dilation: int, passes: int) -> str:
    return f"{token} {passes_name(passes)}, dilation {dilation}"


def on_scale(z: NDArray, scale: str) -> NDArray[np.float64]:
    """The logits `z` as what is averaged: themselves, or their probabilities."""
    assert scale in (LOGIT, PROBABILITY), scale
    z = z.astype(np.float64)
    return z if scale == LOGIT else expit(z)


def as_logits(v: NDArray, scale: str, clip: float) -> NDArray:
    """Averages on the scale they were taken on, as logits.

    The readings need only the order of the scores of a model, so an average of probabilities
    is read as its logit. An average of logits is returned as it is.
    """
    assert scale in (LOGIT, PROBABILITY), scale
    return v if scale == LOGIT else fr.to_logit(v, clip).astype(np.float64)


def averaged(
    pos: NDArray, z: NDArray, k: int, dilation: int, passes: list[int]
) -> NDArray[np.float32]:
    """(passes, nuclei, columns): `z` averaged over the neighbor list of every nucleus.

    The list is that of the collator, the nucleus itself among its `k` entries; the average of
    the averages for more than one pass.
    """
    assert passes == sorted(set(passes)) and passes[0] >= 1, passes
    lists = nearest_neighbors(pos, k, dilation)
    found, v = [], z.astype(np.float64)
    for i in range(1, passes[-1] + 1):
        v = v[lists].mean(1)
        if i in passes:
            found.append(v.astype(np.float32))
    return np.stack(found)


def _of_slide(s: int) -> NDArray[np.float32]:
    lo, hi = _G["starts"][s], _G["starts"][s + 1]
    xy, z = _G["xy"][lo:hi], _G["z"][lo:hi]
    return np.stack(
        [averaged(xy, z, _G["k"], d, _G["passes"]) for d in _G["dilations"]]
    )


def slide_averages(
    cfg: DictConfig, xy: NDArray, z: NDArray, slide: NDArray, n_slides: int
) -> NDArray[np.float32]:
    """(dilations, passes, nuclei, columns): the averages on whole slides.

    The nuclei are sorted by slide; the lists are those of all nuclei of a slide.
    """
    assert (np.diff(slide) >= 0).all()
    starts = np.searchsorted(slide, np.arange(n_slides + 1))
    _G.update(xy=xy, z=z, starts=starts, **settings(cfg))
    with multiprocessing.get_context("fork").Pool(int(cfg.workers)) as pool:
        jobs = pool.imap(_of_slide, range(n_slides), chunksize=4)
        found = list(tqdm(jobs, total=n_slides, desc="slides"))
    return np.concatenate(found, axis=2)


def settings(cfg: DictConfig) -> dict:
    return {
        "k": int(cfg.k),
        "dilations": [int(d) for d in cfg.dilations],
        "passes": [int(p) for p in cfg.passes],
    }


def column(dilation: int, passes: int, seed: int) -> str:
    return f"d{dilation}_p{passes}_s{seed}"


def _of_shard(j: int) -> pd.DataFrame:
    """The averages of the read nuclei (pieces and their neighbors) in the crops of a shard."""
    build, xy, z = _G["build"], _G["xy"], _G["z"]
    crops = pd.read_parquet(build / f"crops_{j}.parquet")
    with np.load(build / f"members_{j}.npz") as f:
        gid, src, role = f["gid"], f["src"], f["role"]
    parts = []
    for c in crops.itertuples():
        sl = slice(int(c.start), int(c.start) + int(c.length))
        g, keep = gid[sl], role[sl] > 0
        here = xy[g] + src[sl][:, None] * np.array([c.offset_x, c.offset_y])
        part = {
            "crop_id": np.full(int(keep.sum()), int(c.crop_id), np.int64),
            "gid": g[keep],
            "src": src[sl][keep],
            "role": role[sl][keep],
        }
        for dilation in _G["dilations"]:
            means = averaged(here, z[g], _G["k"], dilation, _G["passes"])
            for p, passes in enumerate(_G["passes"]):
                for seed in range(z.shape[1]):
                    part[column(dilation, passes, seed)] = means[p, keep, seed]
        parts.append(pd.DataFrame(part))
    return pd.concat(parts, ignore_index=True)


def crop_averages(config: DictConfig, xy: NDArray, z: NDArray) -> pd.DataFrame:
    """The averages in every crop of the exchange test: `transplant_heads.KEYS` and `column`s.

    `xy`, `z`: positions and logits without context of the test nuclei; a crop holds them at
    their own places, or moved by the offset of the crop (`src`).
    """
    cfg, shards = config.neighbor_average, int(config.ct.shards_cpu)
    _G.update(build=ps.sweep_dir(config, "build"), xy=xy, z=z, **settings(cfg))
    with multiprocessing.get_context("fork").Pool(int(cfg.workers)) as pool:
        jobs = pool.imap(_of_shard, range(shards))
        found = list(tqdm(jobs, total=shards, desc="crops"))
    crops = pd.concat(found, ignore_index=True)
    assert not crops.duplicated(th_mod.KEYS).any()
    return crops


def pairs_named(config: DictConfig) -> list[tuple[str, str]]:
    """(model, reference): every average and every trained model against what it is read beside.

    An average against the trained model of its token and reach and against the model without
    context; a trained model against the model without context.
    """
    cfg, pairs = config.neighbor_average, []
    for token in cfg.without_context:
        for dilation in map(int, cfg.dilations):
            trained = trained_name(token, dilation)
            pairs.append((trained, alone_name(token)))
            for passes in map(int, cfg.passes):
                average = average_name(token, dilation, passes)
                pairs += [(average, trained), (average, alone_name(token))]
    return pairs


def cells_named(config: DictConfig) -> dict[str, dict[rbt.Cell, str]]:
    """Per kind of models (`models` of the contrasts) the model of every token and dilation."""
    cfg = config.neighbor_average
    tokens, dilations = list(cfg.without_context), [int(d) for d in cfg.dilations]
    assert tokens == list(rbt.tokens_of(config)), (
        "the tokens of the arms, in their order"
    )
    assert dilations == [int(d) for d in config.reach_by_token.dilations]
    named = {TRAINED: {(t, d): trained_name(t, d) for t in tokens for d in dilations}}
    for passes in map(int, cfg.passes):
        named[passes_name(passes)] = {
            (t, d): average_name(t, d, passes) for t in tokens for d in dilations
        }
    return named


def contrasts_of(
    config: DictConfig, of_model: dict[str, dict[str, rbt.Readings]]
) -> pd.DataFrame:
    """`reach_by_token.contrasts_of` among the trained models and among each kind of averages."""
    tables = []
    for models, cells in cells_named(config).items():
        read = {
            where: {cell: of[label] for cell, label in cells.items()}
            for where, of in of_model.items()
        }
        tables.append(rbt.contrasts_of(config, read).assign(models=models))
    return pd.concat(tables, ignore_index=True)


def rule_table(
    config: DictConfig,
    pairs: pd.DataFrame,
    contrasts: pd.DataFrame,
    by_seed: pd.DataFrame,
) -> pd.DataFrame:
    """The stated expectations: those of a pair, and those among one kind of models (`models`)."""
    rules = list(config.reach_by_token.rules)
    of_pairs = [r for r in rules if r.contrast == pairs_mod.PAIR]
    tables = [rbt.rule_table(config, pairs, rules=of_pairs)]
    for models in cells_named(config):
        among = [r for r in rules if r.get("models") == models]
        chosen, seeds = (t[t["models"] == models] for t in (contrasts, by_seed))
        tables.append(rbt.rule_table(config, chosen, seeds, among))
    read = pd.concat(tables, ignore_index=True)
    assert len(read) and read["rule"].nunique() == len(rules), "a rule is not read"
    return read


def analyze(
    config: DictConfig, cells: dict[rbt.Cell, dict[int, arms.TrainingRun]], out: Path
) -> None:
    """Writes the tables of all models to `out`: models, recall, pairs, contrasts and rules."""
    assert not rbt.same_slide_kinds(config), "the crops of the own slide are not read"
    cfg, seeds = config.neighbor_average, rbt.seeds_of(config, cells)
    print(f"weights: {arms.weights_name(config)}; seeds: {seeds}", flush=True)
    on = rbt.inputs_of(config, [of[seed] for of in cells.values() for seed in seeds])
    n, val = on.nuclei, on.val["data"]
    assert n is not None, "the untouched test slides are read (kinds)"
    wheres = [rbt.STATED, rbt.NEGATIVE]
    tables, recalls = [], []
    of_seed: dict[int, dict[str, dict[str, rbt.Readings]]] = {s: {} for s in seeds}

    def read(label: str, seed: int, z_val: NDArray, logits: rbt.Logits) -> None:
        row = rbt.model_row(config, on, z_val, seed)
        tables.append(row | {"model": label})
        found = rbt.read_logits(config, on, logits, {w: row[w] for w in wheres})
        for where, (recall, readings) in found.items():
            if recall is not None:
                named = {"model": label, "seed": seed, "same_rate_on": where}
                recalls.append(recall.assign(**named))
            of_seed[seed].setdefault(where, {})[label] = readings

    keys = None
    for (token, dilation), runs in cells.items():
        for seed in seeds:
            logits = rbt.logits_of(config, on, runs[seed])
            keys = logits.pieces[th_mod.KEYS]
            z_val = rbt.validation_logits(config, val, runs[seed])
            read(trained_name(token, dilation), seed, z_val, logits)
        print(f"{trained_name(token, dilation)}: read", flush=True)
    assert keys is not None

    val_xy = sbd.positions(val["slides"], val["slide"], val["key"])
    clip, scale = float(config.logit_clip), str(cfg.averaged)
    print(f"averaged: the {scale}", flush=True)
    for token, stored in cfg.without_context.items():
        assert len(stored) == len(seeds), f"{token}: a model without context per seed"
        z_val = [ctab.validation_logits(config, val, str(run)) for run in stored]
        assert all(z is not None for z in z_val), f"{token}: no validation predictions"
        z_val = np.stack(z_val, 1)
        z_test = [sbd.probabilities(config, n, str(run)) for run in stored]
        z_test = np.stack([fr.to_logit(p, clip) for p in z_test], 1).astype(np.float64)
        v_val, v_test = on_scale(z_val, scale), on_scale(z_test, scale)
        crops = crop_averages(config, n.xy, v_test)
        # the same nuclei of the same crops as the trained models are read on
        crops = keys.merge(crops, on=th_mod.KEYS, how="left", validate="1:1")
        assert crops.notna().all(axis=None) and len(crops) == len(keys)
        gid = crops["gid"].to_numpy()
        for k, seed in enumerate(seeds):
            pieces = crops[th_mod.KEYS].assign(z_model=z_test[gid, k])
            read(
                alone_name(token),
                seed,
                z_val[:, k],
                rbt.Logits(pieces, None, z_test[:, k]),
            )
        on_val = slide_averages(cfg, val_xy, v_val, val["slide"], len(val["slides"]))
        on_test = slide_averages(cfg, n.xy, v_test, n.slide, len(n.slide_ids))
        for d, dilation in enumerate(map(int, cfg.dilations)):
            for p, passes in enumerate(map(int, cfg.passes)):
                label = average_name(token, dilation, passes)
                for k, seed in enumerate(seeds):
                    z = crops[column(dilation, passes, k)].to_numpy(np.float64)
                    logits = rbt.Logits(
                        crops[th_mod.KEYS].assign(z_model=as_logits(z, scale, clip)),
                        None,
                        as_logits(on_test[d, p, :, k].astype(np.float64), scale, clip),
                    )
                    z_val_average = as_logits(on_val[d, p, :, k], scale, clip)
                    read(label, seed, z_val_average, logits)
                print(f"{label}: read", flush=True)
        del crops, on_val, on_test

    listed = pairs_named(config)
    pairs = pairs_mod.pairs_of(config, rbt.mean_of_seeds(of_seed), listed)  # type: ignore[arg-type]
    contrasts = contrasts_of(config, rbt.mean_of_seeds(of_seed))  # type: ignore[arg-type]
    by_seed = pd.concat(
        [contrasts_of(config, of).assign(seed=seed) for seed, of in of_seed.items()],
        ignore_index=True,
    )
    rules = rule_table(config, pairs, contrasts, by_seed)
    named_thresholds = {where: f"threshold, {where}" for where in wheres}
    pd.DataFrame(tables).rename(columns=named_thresholds).to_csv(
        out / "models.csv", index=False
    )
    pd.concat(recalls).to_csv(out / "recall_by_size.csv", index=False)
    pairs.to_csv(out / "pairs.csv", index=False)
    contrasts.to_csv(out / "contrasts.csv", index=False)
    by_seed.to_csv(out / "contrasts_by_seed.csv", index=False)
    rules.to_csv(out / "rules.csv", index=False)
    read_of = rbt.predictions_read(config, cells, seeds)
    read_of.to_csv(out / "predictions_read.csv", index=False)
    checks = {
        "weights": arms.weights_name(config),
        "seeds": seeds,
        "rate_on_benign_epithelium": on.rate,
        "averaged": str(cfg.averaged),
        "without_context": {
            t: list(map(str, r)) for t, r in cfg.without_context.items()
        },
        **settings(cfg),
    }
    (out / "checks.json").write_text(json.dumps(checks, indent=1))
    pd.set_option("display.width", 250)
    size = pairs["quantity"].eq(rbt.SIZE) & pairs["replaced"].eq("all")
    print(pairs[size].round(2).to_string(index=False))
    print(rules.round(2).to_string(index=False))


@with_cli_args(["+postprocessing=context_paper/neighbor_average"])
@hydra.main(
    config_path="../../configs", config_name="postprocessing", version_base=None
)
@autolog
def main(config: DictConfig, logger: MLFlowLogger) -> None:
    with results_folder(logger) as out:
        client, listed = MlflowClient(), list(rbt.tokens_of(config).values())
        with TemporaryDirectory() as tmp:
            runs = [
                arms.read_run(client, config, str(arm), str(run), Path(tmp))
                for arm in listed
                for run in config.arms[arm].runs
            ]
        print(arms.table(runs), flush=True)
        analyze(config, rbt.cells_of(config, runs), out)
        known = {r.run_id for r in runs} | ps.comparison_run_ids(config)
        known |= {i for r in runs for made in r.predictions.values() for i in made}
        stored = config.neighbor_average.without_context.values()
        known |= {str(run) for of in stored for run in of}
        check_private(out, run_ids=known | ct_mod.run_ids(config))


if __name__ == "__main__":
    main()
