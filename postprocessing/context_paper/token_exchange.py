# ruff: noqa: N803  (W as in the transplant analysis)
"""Token exchange at fixed positions (context paper): appearance or arrangement of the neighbours?

The exchange of `piece_size_sweep` replaces the nuclei around a tumour piece, so their tokens and
their positions change together. Here the positions of a crop stay and only the tokens of some of
its nuclei are replaced by tokens of other nuclei. The crops are those of the sweep with every
nucleus outside the piece replaced: tumour (S2) or benign (T2) donor tissue around the same piece.

Surroundings, two by two: arrangement (positions of the tumour or of the benign donor) and tokens
(drawn from the tumour or from the benign donor). All four cells hold tokens in random order, so
they differ in nothing else; the two crops as they are show what the random order costs.
The same two by two a second time with the order random only inside a compartment: a nucleus of
the epithelium (benign epithelium, or annotated carcinoma, which includes the stroma between its
glands) takes the token of an epithelial nucleus, any other nucleus that of another one. The
tissue keeps where its kinds of nuclei lie, and only which nucleus of a kind sits where is lost.
Piece, two by two: surroundings as they are (tumour or benign donor) and the piece's tokens,
replaced by those of carcinoma nuclei of the tumour donor or of benign epithelium of the benign
donor.

The effect of the surroundings on the piece's mean logit is divided between arrangement and tokens
(the mean of the change over both orders, so the two shares add up to one). The shares have no
unit, so models with other tokens can be compared.

    python -m postprocessing.context_paper.token_exchange
"""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import hydra
import numpy as np
import pandas as pd
import yaml
from numpy.typing import NDArray
from omegaconf import DictConfig
from rationai.mlkit import autolog, with_cli_args
from rationai.mlkit.lightning.loggers import MLFlowLogger

import postprocessing.context_paper.piece_size_sweep as ps
import postprocessing.context_paper.transplant_heads as th_mod
import postprocessing.foci.receptive_field_radboud as rf
import postprocessing.transplants.context_transplant as ct_mod
from postprocessing.common import results_folder
from postprocessing.predictions import remap
from postprocessing.privacy import check_private
from postprocessing.run_at_commit import run_worker
from postprocessing.stats import percentile_interval


# cell -> (arrangement: whose crop, tokens of the surroundings, tokens of the piece, whether the
# surroundings' tokens stay in their compartment); "own" = as they are, else drawn at random from
# the nuclei of that donor
TUMOUR, BENIGN = "S2", "T2"
ANY_ORDER, BY_COMPARTMENT = "", ", by compartment"
CELLS = {
    "tumour as it is": (TUMOUR, "own", "own", False),
    "benign as it is": (BENIGN, "own", "own", False),
    "tumour arrangement, tumour tokens": (TUMOUR, TUMOUR, "own", False),
    "tumour arrangement, benign tokens": (TUMOUR, BENIGN, "own", False),
    "benign arrangement, tumour tokens": (BENIGN, TUMOUR, "own", False),
    "benign arrangement, benign tokens": (BENIGN, BENIGN, "own", False),
    "piece with tumour tokens in tumour": (TUMOUR, "own", TUMOUR, False),
    "piece with benign tokens in tumour": (TUMOUR, "own", BENIGN, False),
    "piece with tumour tokens in benign": (BENIGN, "own", TUMOUR, False),
    "piece with benign tokens in benign": (BENIGN, "own", BENIGN, False),
    f"tumour arrangement, tumour tokens{BY_COMPARTMENT}": (TUMOUR, TUMOUR, "own", True),
    f"tumour arrangement, benign tokens{BY_COMPARTMENT}": (TUMOUR, BENIGN, "own", True),
    f"benign arrangement, tumour tokens{BY_COMPARTMENT}": (BENIGN, TUMOUR, "own", True),
    f"benign arrangement, benign tokens{BY_COMPARTMENT}": (BENIGN, BENIGN, "own", True),
}


def draw(rng: np.random.Generator, pool: NDArray, n: int) -> NDArray:
    """`n` nuclei of `pool` in random order; every nucleus once before any is used again."""
    assert len(pool) > 0
    rounds = [rng.permutation(pool) for _ in range(-(-n // len(pool)))]
    return np.concatenate(rounds)[:n]


def exchanged_tokens(
    rng: np.random.Generator,
    crops: dict[str, tuple[NDArray, NDArray]],
    pools: dict[str, NDArray],
    cell: tuple[str, str, str, bool],
    compartment: NDArray | None = None,
) -> tuple[NDArray, int]:
    """The nucleus whose token every member of the cell's crop carries.

    `crops`: per donor the members (nucleus, whether of the piece) of the crop in its tissue;
    `pools`: per donor the nuclei whose tokens a piece may take; `compartment`: that of every
    nucleus, for the cells whose tokens stay in their compartment. Also returns how many nuclei
    took a token of any compartment because the donor has none of their own.
    """
    arrangement, around, piece, matched = cell
    gid, target = crops[arrangement]
    token, unmatched = gid.copy(), 0
    if around != "own":
        other, other_target = crops[around]
        source = other[~other_target]
        if matched:
            assert compartment is not None
            for k in np.unique(compartment[gid[~target]]):
                slots = ~target & (compartment[gid] == k)
                of_kind = source[compartment[source] == k]
                unmatched += 0 if len(of_kind) else int(slots.sum())
                pool = of_kind if len(of_kind) else source
                token[slots] = draw(rng, pool, int(slots.sum()))
        else:
            token[~target] = draw(rng, source, int((~target).sum()))
    if piece != "own":
        token[target] = draw(rng, pools[piece], int(target.sum()))
    return token, unmatched


def build(config: DictConfig, folder: Path) -> pd.DataFrame:
    """The crops of all cells in the format of the sweep's build, with the tokens' nuclei."""
    y = ct_mod.load_array(config, "y", mmap=False)
    epithelium = ps.donor_class(config)
    allowed = {TUMOUR: y == 1, BENIGN: (y == 0) & epithelium}
    compartment = ((y == 1) | epithelium).astype(np.int8)
    source = ps.sweep_dir(config, "build")
    te = config.token_exchange
    sizes = [int(m) for m in te.sizes]
    everything = float(config.sweep.all_radius_um)
    metas = []
    for j in range(int(config.ct.shards_cpu)):
        crops = pd.read_parquet(source / f"crops_{j}.parquet")
        crops = crops[
            crops["condition"].isin([TUMOUR, BENIGN])
            & (crops["R_um"] == everything)
            & crops["n_target"].isin(sizes)
        ]
        with np.load(source / f"members_{j}.npz") as z:
            stored = {k: z[k] for k in ("gid", "src", "role")}
        rows, members, start = [], [], 0
        units = np.sort(crops["unit"].unique())[: te.max_units_per_shard]
        for unit, pair in crops[crops["unit"].isin(units)].groupby("unit", sort=True):
            by = {str(c.condition): c for c in pair.itertuples()}
            assert set(by) == {TUMOUR, BENIGN} and len(pair) == 2, unit
            cut = {
                k: {
                    a: v[int(c.start) : int(c.start) + int(c.length)]
                    for a, v in stored.items()
                }
                for k, c in by.items()
            }
            nuclei = {k: (v["gid"], v["role"] == ps.TARGET) for k, v in cut.items()}
            pools = {
                k: gid[~target & allowed[k][gid]] for k, (gid, target) in nuclei.items()
            }
            for i, (name, cell) in enumerate(CELLS.items()):
                rng = np.random.default_rng([int(te.seed), int(unit), i])
                token, unmatched = exchanged_tokens(
                    rng, nuclei, pools, cell, compartment
                )
                c, m = by[cell[0]], cut[cell[0]]
                rows.append(
                    {
                        "crop_id": int(unit) * len(CELLS) + i,
                        "unit": int(unit),
                        "cell": name,
                        "row": int(c.row),
                        "n_target": int(c.n_target),
                        "offset_x": c.offset_x,
                        "offset_y": c.offset_y,
                        "start": start,
                        "length": int(c.length),
                        "pool_tumour": len(pools[TUMOUR]),
                        "pool_benign": len(pools[BENIGN]),
                        "epithelial_around": int(
                            compartment[m["gid"][~nuclei[cell[0]][1]]].sum()
                        ),
                        "without_own_compartment": unmatched,
                    }
                )
                members.append({**m, "tok": token})
                start += int(c.length)
        meta = pd.DataFrame(rows)
        meta.to_parquet(folder / f"crops_{j}.parquet")
        np.savez(
            folder / f"members_{j}.npz",
            **{k: np.concatenate([m[k] for m in members]) for k in members[0]},
        )
        metas.append(meta)
    return pd.concat(metas, ignore_index=True)


def model_runs(config: DictConfig, name: str) -> tuple[pd.DataFrame, list[float]]:
    """The seeds of a model with their thresholds (all at one validation false-positive rate)."""
    if name == "proposed":
        return th_mod.main_models(config), [float(t) for t in rf.thresholds(config)]
    runs = ps.comparison_runs(config)[name]
    return runs, [float(t) for t in runs["threshold"]]


def mounted(config: DictConfig, runs: pd.DataFrame, folder: Path) -> pd.DataFrame:
    """`runs` with configs whose paths (texture patches) are those of this machine."""
    runs = runs.copy()
    for i, r in runs.iterrows():
        path = folder / f"{r['name']}.yaml"
        stored = yaml.safe_load(Path(r["config"]).read_text())
        path.write_text(yaml.safe_dump(remap(stored, config)))
        runs.loc[i, "config"] = str(path)
    return runs


def predict(
    config: DictConfig, cohort: ps.Cohort, name: str, crops: Path, folder: Path
) -> pd.DataFrame:
    """The seed-mean logit of every piece nucleus in every cell."""
    runs, _ = model_runs(config, name)
    parts = None
    for commit, group in runs.groupby("commit", sort=True):
        work = folder / f"{name}_{commit}"
        work.mkdir()
        if "training" in group:
            group = ps.training_models(config, group, work)
        group = mounted(config, group, work)
        job = ps.predict_job(config, cohort, group, work, heads=False, work=folder)
        job["build_dir"] = str(crops)
        run_worker(
            "context_transplant_heads_at_commit",
            str(commit),
            job,
            work,
            f"token_exchange_{name}_{commit}",
            shards=int(config.ct.shards_gpu),
            threads=int(config.ct.threads_per_shard),
        )
        files = [work / f"heads_{j}.parquet" for j in range(int(config.ct.shards_cpu))]
        z = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
        z = z[z["role"] == ps.TARGET]
        parts = z if parts is None else parts.merge(z, on=th_mod.KEYS, validate="1:1")
    assert parts is not None
    logits = ps.seed_mean(parts, list(runs["name"]))
    return logits[["crop_id", "gid", "z_model"]]


def per_piece(
    logits: pd.DataFrame, meta: pd.DataFrame, threshold: float
) -> dict[str, pd.DataFrame]:
    """Mean logit and number called carcinoma of the piece's nuclei: (unit x cell) tables."""
    z = logits.assign(hit=logits["z_model"] >= threshold)
    g = z.groupby("crop_id").agg(z=("z_model", "mean"), hits=("hit", "mean"))
    t = meta.merge(g, left_on="crop_id", right_index=True, validate="1:1")
    assert len(t) == len(meta)
    return {
        k: t.pivot(index="unit", columns="cell", values=k)[list(CELLS)]
        for k in ("z", "hits")
    }


def cell_means(values: NDArray, w: NDArray) -> NDArray:
    """(1 + resamples) x cells: the mean over the pieces, first with every slide once."""
    w = np.vstack([np.ones(values.shape[0]), w])
    return (w @ values) / w.sum(1, keepdims=True)


def surroundings(c: dict[str, NDArray], order: str) -> dict[str, NDArray]:
    """The two by two of arrangement and tokens, with the tokens in any order or by compartment."""
    tt, tb = (c[f"tumour arrangement, {k} tokens{order}"] for k in ("tumour", "benign"))
    bt, bb = (c[f"benign arrangement, {k} tokens{order}"] for k in ("tumour", "benign"))
    total = tt - bb
    tokens = ((tt - tb) + (bt - bb)) / 2
    return {
        f"surroundings: total effect{order}": total,
        f"surroundings: effect of the tokens{order}": tokens,
        f"surroundings: effect of the arrangement{order}": total - tokens,
        f"surroundings: share of the tokens{order}": tokens / total,
        f"surroundings: interaction{order}": (tt - tb) - (bt - bb),
        f"cost of the random order in tumour{order}": c["tumour as it is"] - tt,
        f"cost of the random order in benign tissue{order}": c["benign as it is"] - bb,
    }


def contrasts(means: NDArray) -> dict[str, NDArray]:
    """The quantities of the two-by-two tables from the means of the cells."""
    c = dict(zip(CELLS, means.T, strict=True))
    own = {
        k: c[f"piece with tumour tokens in {k}"] - c[f"piece with benign tokens in {k}"]
        for k in ("tumour", "benign")
    }
    around = {
        k: c[f"piece with {k} tokens in tumour"] - c[f"piece with {k} tokens in benign"]
        for k in ("tumour", "benign")
    }
    own_effect = (own["tumour"] + own["benign"]) / 2
    around_effect = (around["tumour"] + around["benign"]) / 2
    return {
        **surroundings(c, ANY_ORDER),
        **surroundings(c, BY_COMPARTMENT),
        "piece: effect of its own tokens": own_effect,
        "piece: effect of the surroundings": around_effect,
        "piece: share of its own tokens": own_effect / (own_effect + around_effect),
    }


def analyze(
    config: DictConfig, meta: pd.DataFrame, logits: dict[str, pd.DataFrame], W: NDArray
) -> dict[str, pd.DataFrame]:
    level = float(config.rf.ci_level)
    pieces = meta.drop_duplicates("unit").set_index("unit")
    cells, effects, reps = [], [], {}
    for name, z in logits.items():
        threshold = float(np.mean(model_runs(config, name)[1]))
        tables = per_piece(z, meta, threshold)
        for scale, table in tables.items():
            label = {"z": "mean logit", "hits": "share called carcinoma"}[scale]
            for m in [*map(int, config.token_exchange.sizes), 0]:
                units = (
                    pieces.index if m == 0 else pieces.index[pieces["n_target"] == m]
                )
                w = W[:, pieces.loc[units, "row"].to_numpy()]
                means = cell_means(table.loc[units].to_numpy(float), w)
                info = {
                    "model": name,
                    "scale": label,
                    "piece_nuclei": "all sizes" if m == 0 else m,
                    "pieces": len(units),
                }
                for i, cell in enumerate(CELLS):
                    lo, hi = percentile_interval(means[1:, i], level)
                    cells.append(
                        {
                            **info,
                            "cell": cell,
                            "value": means[0, i],
                            "lo": lo,
                            "hi": hi,
                        }
                    )
                for quantity, v in contrasts(means).items():
                    lo, hi = percentile_interval(v[1:], level)
                    effects.append(
                        {
                            **info,
                            "quantity": quantity,
                            "value": v[0],
                            "lo": lo,
                            "hi": hi,
                        }
                    )
                    reps[name, label, info["piece_nuclei"], quantity] = v
    between = []
    for a, b in config.token_exchange.between:
        if a not in logits or b not in logits:
            continue
        for (name, label, m, quantity), v in reps.items():
            if name != a:
                continue
            d = v - reps[b, label, m, quantity]
            lo, hi = percentile_interval(d[1:], level)
            row = {"model": a, "against": b, "scale": label, "piece_nuclei": m}
            row |= {"quantity": quantity, "difference": d[0], "lo": lo, "hi": hi}
            between.append(row)
    return {
        "cells": pd.DataFrame(cells),
        "effects": pd.DataFrame(effects),
        "between_models": pd.DataFrame(between),
    }


@with_cli_args(["+postprocessing=context_paper/token_exchange"])
@hydra.main(
    config_path="../../configs", config_name="postprocessing", version_base=None
)
@autolog
def main(config: DictConfig, logger: MLFlowLogger) -> None:
    te = config.token_exchange
    with results_folder(logger) as out, TemporaryDirectory() as tmp:
        folder, crops = Path(tmp), Path(tmp) / "crops"
        crops.mkdir()
        cohort = ps.radboud(config)
        meta = build(config, crops)
        print(meta.groupby(["n_target", "cell"]).size().unstack().to_string())
        logits = {}
        for name in map(str, te.models):
            logits[name] = predict(config, cohort, name, crops, folder)
            print(f"{name}: {len(logits[name])} piece nuclei", flush=True)
            if te.keep_logits:
                logits[name].astype({"z_model": np.float32}).to_parquet(
                    out / f"logits_{name}.parquet"
                )
        meta.drop(columns=["start", "length"]).to_parquet(out / "crops.parquet")
        data, ix = rf.test_data(config)
        W = rf.resample_weights(config, data, ix)
        for name, table in analyze(config, meta, logits, W).items():
            table.to_csv(out / f"{name}.csv", index=False)
        pools = meta[["pool_tumour", "pool_benign"]].describe().to_dict()
        matched = meta[meta["cell"].str.endswith(BY_COMPARTMENT)]
        around = matched.groupby("cell")[
            ["epithelial_around", "without_own_compartment"]
        ]
        checks = {"token_pools": pools, "by_compartment": around.mean().to_dict()}
        (out / "checks.json").write_text(json.dumps(checks, indent=1))
        runs = {r for t in ps.comparison_runs(config).values() for r in t["eval_run"]}
        check_private(out, run_ids=ct_mod.run_ids(config) | runs)


if __name__ == "__main__":
    main()
