# ruff: noqa: N803  (W: resamples x slides, as in the other analyses)
r"""The exchange test with benign tissue from the slide of the piece itself (context paper).

The exchange test (`piece_size_sweep`) puts pieces of tumour into benign tissue of another slide,
which has its own stain. Around natural small tumours that hides a part of what texture gains
over outlines (`natural_foci_exchange`). Here the pieces of the exchange test get the tissue
within 450 um from another place of their own slide, and for comparison as much of it from
another slide. Read are the recall by the size of the piece and the recovery size, at which half
of a piece is found, per model and between models.

The pieces are cut from the inside of large tumours, so beyond the 450 um a crop still holds the
tumour they come from. With `same_slide.other_carcinoma` = removed that carcinoma is left out and
the crop grows over the slide's other nuclei: the piece is then its only tumour.

Two controls of these crops (`same_slide.crops` = controls), each of the same pieces as their
only tumour: in an intact field of the other slide, with everything replaced, so without the
gaps that the left-out carcinoma leaves beyond the 450 um; and with the 450 um from another
slide that holds carcinoma, far from it, which tells the tissue of another slide from the tissue
of a slide without carcinoma.

The own surroundings and the donors of the exchange test are read from its stored logits.

The arms of the paper are predicted in the same crops (stage predict_comparisons, one run per
training run, called by `arm_predictions`) and read by `reach_by_token`.

    python -m postprocessing.context_paper.same_slide_exchange
"""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import hydra
import numpy as np
import pandas as pd
from numpy.typing import NDArray
from omegaconf import DictConfig
from rationai.mlkit import autolog, with_cli_args
from rationai.mlkit.lightning.loggers import MLFlowLogger

import postprocessing.context_paper.natural_foci as nf
import postprocessing.context_paper.natural_foci_exchange as nx
import postprocessing.context_paper.piece_size_sweep as ps
import postprocessing.context_paper.token_exchange as te
import postprocessing.foci.receptive_field_radboud as rf
import postprocessing.transplants.context_transplant as ct_mod
from postprocessing.common import results_folder, work_folder
from postprocessing.privacy import check_private


STORED = "other slide, donors of the exchange test"
# the crops that are built (`same_slide.crops`)
EXCHANGE, CONTROLS = "exchange", "controls"
# added to the ids of the control crops: after those of the crops without the other carcinoma
CONTROL_OFFSET = 20
SIZE, RELATIVE = "recovery size", "recovery size, relative to the own surroundings"
Curves = dict[tuple[str, str], NDArray[np.float64]]  # (model, tissue): draws x sizes


# --------------------------------------------------------------------------
# Pieces and donors
# --------------------------------------------------------------------------


def sizes(config: DictConfig) -> list[int]:
    return [int(m) for m in config.same_slide.sizes]


def sweep_table(config: DictConfig, name: str) -> pd.DataFrame:
    return pd.read_parquet(ps.sweep_dir(config, "units") / f"{name}.parquet")


def piece_units(config: DictConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The pieces of the exchange test with the sizes read here, and their nuclei."""
    units, members = (sweep_table(config, t) for t in ("units", "target_members"))
    units = units[units["m"].isin(sizes(config))]
    return units, members[members["unit"].isin(units["unit"])]


def crops_built(config: DictConfig) -> str:
    """The crops of this config: those of the test, or its controls (of a piece alone only)."""
    kind, other = str(config.same_slide.crops), str(config.same_slide.other_carcinoma)
    assert kind in (EXCHANGE, CONTROLS), kind
    assert other in ("kept", "removed"), other
    alone = kind == EXCHANGE or other == "removed"
    assert alone, "the controls are those of a piece alone in its crop"
    return kind


def seed_donors(
    config: DictConfig, cohort: ps.Cohort, units: pd.DataFrame, members: pd.DataFrame
) -> pd.DataFrame:
    """Per seed a place on its own slide and one on another slide, the same for all its pieces.

    Drawn as around the natural tumours, for the largest piece of the seed: free of carcinoma
    within 450 um around it, so also around the smaller ones. Kept are the seeds whose two
    tissues hold a similar number of nuclei. For the controls every such seed also has a place
    on another slide that holds carcinoma, with a similar number of nuclei.
    """
    controls = crops_built(config) == CONTROLS
    largest = units.loc[units.groupby("seed_index")["m"].idxmax()]
    reach = units.groupby("seed_index")["r_target_um"].max()
    largest = largest.assign(r_target_um=largest["seed_index"].map(reach))
    donors = nx.pick_donors(config, cohort, largest, members, controls)
    off = np.abs(np.log(donors["nuclei"] / donors["wanted"]))
    alike = off <= np.log(float(config.foci_exchange.tissue_ratio))
    kept = donors.loc[alike & (donors["condition"] == nx.OTHER), "unit"]
    if controls:
        beside = donors.loc[alike & (donors["condition"] == nx.MIXED), "unit"]
        lacking = sorted(set(kept) - set(beside))
        assert not lacking, f"{len(lacking)} seeds without a place beside carcinoma"
    donors = donors[donors["unit"].isin(kept)]
    donors["seed_index"] = donors["unit"].map(largest.set_index("unit")["seed_index"])
    pieces = units[["unit", "seed_index"]]
    return pieces.merge(donors.drop(columns="unit"), on="seed_index")


def variant_folder(config: DictConfig, folder: Path) -> Path:
    """The work folder of this config: every set of crops but the first has its own."""
    if crops_built(config) == CONTROLS:
        own = folder / "controls"
    elif str(config.same_slide.other_carcinoma) == "removed":
        own = folder / "without_other_carcinoma"
    else:
        return folder
    own.mkdir(exist_ok=True)
    return own


def control_crops(config: DictConfig, meta: pd.DataFrame) -> pd.Series:
    """Which crops are the controls: the other slide's tissue everywhere, and the third tissue.

    The third tissue within the finite radii only: farther it would bring its tumour along.
    """
    everything = meta["R_um"] >= float(config.sweep.all_radius_um)
    field = everything & (meta["condition"] == nx.OTHER)
    return field | (~everything & (meta["condition"] == nx.MIXED))


def build(config: DictConfig, cohort: ps.Cohort, folder: Path) -> None:
    """The units, donors and crops in `folder`/crops, once."""
    crops = folder / "crops"
    if crops.exists():
        return
    units, members = piece_units(config)
    donors = seed_donors(config, cohort, units, members)
    controls = crops_built(config) == CONTROLS
    radii = [float(r) for r in config.same_slide.radii_um]
    with TemporaryDirectory(dir=folder) as tmp:
        kept = donors["unit"].unique()
        tables = {
            "units": units[units["unit"].isin(kept)],
            "target_members": members[members["unit"].isin(kept)],
            "donors": donors,
        }
        for name, table in tables.items():
            table.to_parquet(Path(tmp) / f"{name}.parquet", index=False)
        if controls:  # the own slide's tissue is not built again
            used = donors[donors["condition"] != nx.OWN]
            used.to_parquet(Path(tmp) / "donors.parquet", index=False)
            radii.append(float(config.sweep.all_radius_um))
        built = Path(tmp) / "crops"
        built.mkdir()
        nx.build(
            config,
            cohort,
            Path(tmp),
            built,
            radii=radii,
            other_carcinoma=str(config.same_slide.other_carcinoma),
            crop_offset=CONTROL_OFFSET if controls else 0,
        )
        for path in built.glob("crops_*.parquet"):  # the own surroundings are stored
            meta = pd.read_parquet(path)
            wanted = meta["condition"] != "none"
            if controls:
                wanted &= control_crops(config, meta)
            meta[wanted].to_parquet(path)
        for name, table in tables.items():
            table.to_parquet(built / f"{name}.parquet", index=False)
        built.rename(crops)


# --------------------------------------------------------------------------
# Recall and recovery size
# --------------------------------------------------------------------------


def stored_crops(
    config: DictConfig, crops: pd.DataFrame, unit: NDArray
) -> pd.DataFrame:
    """The stored crops of these pieces: as they are, and in the benign tissue of the exchange test."""
    benign = (crops["condition"] == "T2") & crops["R_um"].isin(
        [float(r) for r in config.same_slide.radii_um]
    )
    own = crops["condition"] == "none"
    meta = crops[crops["unit"].isin(unit) & (own | benign)]
    label = meta["R_um"].map(lambda r: ps.radius_label(config, float(r)))
    around = np.where(meta["condition"] == "none", nx.UNCHANGED, STORED + ", " + label)
    return meta.assign(around=around)


def size_curves(
    ms: list[int], recall: pd.DataFrame, units: pd.DataFrame, W: NDArray
) -> dict[str, NDArray[np.float64]]:
    """Per tissue the recall at the sizes `ms`, every piece counting once: (1 + resamples) x sizes.

    `recall`: of every piece (rows, by unit) in every tissue (columns).
    """
    units = units.set_index("unit").loc[recall.index]
    row, m = units["row"].to_numpy(), units["m"].to_numpy()
    return {
        str(c): np.stack(
            [
                nf.over_slides(recall[c].to_numpy()[m == size], row[m == size], W)
                for size in ms
            ],
            1,
        )
        for c in recall
    }


def recall_table(config: DictConfig, curves: Curves) -> pd.DataFrame:
    """Recall by size, and its mean over `mean_sizes`, per model, between models and tissues."""
    level, ms = float(config.rf.ci_level), sizes(config)
    of_mean = [ms.index(int(m)) for m in config.same_slide.mean_sizes]
    tissues = list(dict.fromkeys(t for _, t in curves))
    models = list(dict.fromkeys(m for m, _ in curves))
    of_model = {m: np.stack([curves[m, t] for t in tissues]) for m in models}
    rows = []
    for (model, minus), x in nf.with_differences(config, of_model).items():
        readings = {(t, ""): x[i] for i, t in enumerate(tissues)}
        for own, other in nx.tissue_pairs(tissues):
            readings[own, other] = readings[own, ""] - readings[other, ""]
        for (tissue, less), v in readings.items():
            base = {"model": model, "minus": minus, "tissue": tissue}
            base["minus_tissue"] = less
            for i, m in enumerate(ms):
                rows.append({**base, "nuclei": m, **nf.summary(v[:, i], level)})
            mean = f"mean of {ms[of_mean[0]]} to {ms[of_mean[-1]]}"
            x_mean = v[:, of_mean].mean(1)
            rows.append({**base, "nuclei": mean, **nf.summary(x_mean, level)})
    return pd.DataFrame(rows).rename(columns={"value": "recall"})


def ratio_row(ratio: NDArray, level: float) -> dict[str, float]:
    """A ratio of recovery sizes with its interval over the resamples in which it exists."""
    exists = ratio[1:][~np.isnan(ratio[1:])]
    lo, hi = ps.crossing_interval(exists, level)
    return {
        "value": float(ratio[0]),
        "lo": lo,
        "hi": hi,
        "resolved": len(exists) / (len(ratio) - 1),
    }


def ratios(
    size: Curves, pairs: list[tuple[str, str]]
) -> dict[tuple[str, str, str, str], NDArray[np.float64]]:
    """The sizes by model and tissue and their ratios, by (model, over, tissue, over_tissue).

    `over`: the model that the size is divided by, `over_tissue` the tissue; with both, the ratio
    of the two models in the first tissue over that in the second.
    """
    models, tissues = (list(dict.fromkeys(key[i] for key in size)) for i in (0, 1))
    out = {(m, "", t, ""): size[m, t] for t in tissues for m in models}
    out |= {(m, o, t, ""): size[m, t] / size[o, t] for t in tissues for m, o in pairs}
    for own, other in nx.tissue_pairs(tissues):
        for m, o in [*((m, "") for m in models), *pairs]:
            out[m, o, own, other] = out[m, o, own, ""] / out[m, o, other, ""]
    return out


def recovery_table(config: DictConfig, curves: Curves) -> pd.DataFrame:
    """The recovery size per model and tissue, and its `ratios` between models and tissues.

    `quantity`: where half of a piece is found, or half of what is found of it in its own
    surroundings.
    """
    level, half = float(config.rf.ci_level), float(config.sweep.recall_levels[0])
    models = {m for m, _ in curves}
    pairs = [(str(c.model), str(c.reference)) for c in config.natural.comparisons]
    pairs = [p for p in pairs if set(p) <= models]
    own = {m: recall for (m, t), recall in curves.items() if t == nx.UNCHANGED}
    left = {(m, t): c / own[m] for (m, t), c in curves.items() if m in own}
    rows = []
    for quantity, of in ((SIZE, curves), (RELATIVE, left)):
        size = {
            key: np.array([ps.crossing_size(sizes(config), r, half) for r in curve])
            for key, curve in of.items()
        }
        with np.errstate(invalid="ignore", divide="ignore"):
            values = ratios(size, pairs)
        for key, v in values.items():
            names = ("model", "over", "tissue", "over_tissue")
            row = {"quantity": quantity, **dict(zip(names, key, strict=True))}
            rows.append(row | ratio_row(v, level))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------


def write_logits(z: pd.DataFrame, name: str, out: Path) -> None:
    z.astype({"z_model": np.float32}).to_parquet(out / f"logits_{name}.parquet")


def stage_predict_comparisons(
    config: DictConfig, cohort: ps.Cohort, folder: Path, out: Path
) -> None:
    """The logits of the listed comparisons in the crops, each with the code of its commit."""
    for name in map(str, config.sweep.comparisons):
        with TemporaryDirectory(dir=folder) as tmp:
            z = te.predict(config, cohort, name, folder / "crops", Path(tmp))
        write_logits(z, name, out)


def stage_analyze(
    config: DictConfig,
    cohort: ps.Cohort,
    folder: Path,
    units: pd.DataFrame,
    meta: pd.DataFrame,
    W: NDArray,
    out: Path,
) -> None:
    """Predicts the models of `foci_exchange.models` and compares them."""
    sweep_crops, proposed = ps.load_sweep(config)
    stored = stored_crops(config, sweep_crops, units["unit"].to_numpy())
    curves: Curves = {}
    for name in map(str, config.foci_exchange.models):
        z = nx.model_logits(config, cohort, name, folder / "crops", folder)
        write_logits(z, name, out)
        of_sweep, seeds, _ = ps.model_logits(
            config, nf.sweep_names(config)[name], proposed
        )
        kept = of_sweep["crop_id"].isin(stored["crop_id"])
        kept &= of_sweep["role"] == ps.TARGET
        before = ps.seed_mean(of_sweep[kept], seeds)
        t = [float(v) for v in config.natural.models[name].thresholds]
        tables = [
            nx.focus_recall(before, stored, float(np.mean(t))),
            nx.focus_recall(z, meta, float(np.mean(t))),
        ]
        recall = pd.concat([x.drop(columns="nuclei") for x in tables], axis=1)
        assert recall.notna().all(axis=None) and len(recall) == len(units)
        of_tissue = size_curves(sizes(config), recall, units, W)
        curves |= {(name, tissue): curve for tissue, curve in of_tissue.items()}
        print(f"{name}: read", flush=True)
    recall_table(config, curves).to_csv(out / "recall_by_size.csv", index=False)
    recovery_table(config, curves).to_csv(out / "recovery_size.csv", index=False)


@with_cli_args(["+postprocessing=context_paper/same_slide_exchange"])
@hydra.main(
    config_path="../../configs", config_name="postprocessing", version_base=None
)
@autolog
def main(config: DictConfig, logger: MLFlowLogger) -> None:
    work_dir = config.foci_exchange.work_dir
    parent = config.mlflow_parent_run_id  # the training run, when an arm is predicted
    with results_folder(logger, parent) as out, work_folder(work_dir) as folder:
        folder = variant_folder(config, folder)
        data, ix = rf.test_data(config)
        cohort = ps.Cohort(
            data, np.arange(len(data["slides"])), ct_mod.dataset_params(config)
        )
        build(config, cohort, folder)
        units = pd.read_parquet(folder / "crops" / "units.parquet")
        donors = pd.read_parquet(folder / "crops" / "donors.parquet")
        meta = nx.read_crops(config, folder / "crops")
        print(meta.groupby("around", sort=False)["n_crop"].describe().to_string())
        if "predict_comparisons" in config.stages:
            stage_predict_comparisons(config, cohort, folder, out)
        if "analyze" in config.stages:
            W = rf.resample_weights(config, data, ix)
            stage_analyze(config, cohort, folder, units, meta, W, out)

        per_seed = donors.drop_duplicates(["seed_index", "condition"])
        amount = per_seed.pivot(
            index="seed_index", columns="condition", values="nuclei"
        )
        checks = {
            "seeds": int(units["seed_index"].nunique()),
            "slides": int(units["row"].nunique()),
            "seeds_of_the_exchange_test": int(
                sweep_table(config, "units")["seed_index"].nunique()
            ),
            "nuclei_in_the_zone_median": amount.median().to_dict(),
            "nuclei_replaced_median": meta.groupby("around")[
                ["n_removed", "n_inserted"]
            ]
            .median()
            .to_dict("index"),
        }
        (out / "checks.json").write_text(json.dumps(checks, indent=1))
        units.to_parquet(out / "units.parquet", index=False)
        meta.drop(columns=["start", "length"]).to_parquet(out / "crops.parquet")
        runs = {r for m in config.natural.models.values() for r in m.eval_runs}
        runs |= ct_mod.run_ids(config) | ps.comparison_run_ids(config)
        check_private(out, run_ids=runs)


if __name__ == "__main__":
    main()
