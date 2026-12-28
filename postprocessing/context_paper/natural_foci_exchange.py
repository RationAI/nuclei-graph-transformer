# ruff: noqa: N803  (W: resamples x slides, as in the other analyses)
r"""The exchange test on natural small tumours (context paper).

On untouched slides texture finds more of small tumours than outlines (`natural_foci`). The
exchange test (`piece_size_sweep`), whose pieces are cut from the inside of large tumours and put
into tissue of another slide, sees no difference. Here the isolated foci of `natural_foci` keep
their nuclei and their place, and only the tissue around them changes:

    own surroundings  the crop as it is
    own slide         benign tissue from another place of the same slide
    other slide       benign tissue of a slide without carcinoma, as in the exchange test

The gain of a token is the recall of its model minus that of a reference. A gain that stays with
both tissues comes from the nuclei of the tumour, one that stays with the own slide's tissue only
from what a slide has in common (its stain, its patient), and one that is lost with both from the
tissue around the tumour.

    python -m postprocessing.context_paper.natural_foci_exchange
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
from scipy.spatial import cKDTree
from tqdm import tqdm

import postprocessing.context_paper.natural_foci as nf
import postprocessing.context_paper.piece_size_sweep as ps
import postprocessing.context_paper.separation_by_distance as sbd
import postprocessing.context_paper.token_exchange as te
import postprocessing.foci.receptive_field_radboud as rf
import postprocessing.transplants.context_transplant as ct_mod
from postprocessing.common import results_folder, work_folder
from postprocessing.privacy import check_private
from postprocessing.run_at_commit import run_worker


OWN, OTHER = "own slide", "other slide"
MIXED = (
    "other slide with carcinoma"  # a control: its benign tissue, far from the carcinoma
)
UNCHANGED, WHOLE = "own surroundings", "whole slide (stored predictions)"
ALONE = "no other tumour"  # in the crop: the slide's other carcinoma was left out of it


# --------------------------------------------------------------------------
# Foci and donors
# --------------------------------------------------------------------------


def foci_units(
    config: DictConfig, n: sbd.Nuclei, focus: NDArray
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The isolated foci of `natural_foci`, one unit each, and their nuclei (the sweep's tables)."""
    lo, hi = (int(e) for e in config.natural.nuclei)
    foci, focus_of = nf.foci_of(n, focus, float(config.natural.alone_um))
    slide = n.slide[n.y == 1]
    g = nf.natural_groups(foci, focus_of, slide, len(n.slide_ids))[nf.ISOLATED]
    gid = np.flatnonzero(n.y == 1)
    units, members = [], []
    for unit, k in enumerate(np.flatnonzero((g.nuclei >= lo) & (g.nuclei < hi))):
        own = gid[g.member == k]
        d = np.linalg.norm(n.xy[own] - n.xy[own].mean(0), axis=1)
        units.append(
            {
                "unit": unit,
                "target": "P",
                "row": int(g.slide[k]),
                "seed": int(own[np.argmin(d)]),  # the crop grows from here
                "m": len(own),
                "r_target_um": float(d.max()),
            }
        )
        members.append(pd.DataFrame({"unit": unit, "target": "P", "gid": own}))
    return pd.DataFrame(units), pd.concat(members, ignore_index=True)


def places_without_carcinoma(
    xy: NDArray, y: NDArray, allowed: NDArray[np.bool_], radius: float
) -> NDArray[np.int64]:
    """The allowed nuclei of a slide that have no carcinoma within the radius."""
    at = np.flatnonzero(allowed)
    if not len(at) or not (y == 1).any():
        return at
    return at[cKDTree(xy[y == 1]).query(xy[at])[0] > radius]


def places_beside_carcinoma(
    shares: ct_mod.Shares, allowed: NDArray[np.bool_], radius: float
) -> NDArray[np.int64]:
    """The allowed nuclei of the slides that hold carcinoma, without any within the radius."""
    places = []
    for row in range(len(shares.starts) - 1):
        of = slice(int(shares.starts[row]), int(shares.starts[row + 1]))
        if (shares.y[of] == 1).any():
            free = places_without_carcinoma(
                shares.xy[of], shares.y[of], allowed[of], radius
            )
            places.append(of.start + free)
    return np.concatenate(places) if places else np.zeros(0, np.int64)


def pick_donors(
    config: DictConfig,
    cohort: ps.Cohort,
    units: pd.DataFrame,
    members: pd.DataFrame,
    with_carcinoma: bool = False,
) -> pd.DataFrame:
    """Per focus a place on its own slide and one on a slide without carcinoma (one row each).

    Both are benign epithelial nuclei without carcinoma within 450 um around the area that the
    focus would take. `nuclei` counts those within this radius, `wanted` the number that was
    looked for among the candidates: the focus's own other nuclei for its own slide, then the
    number found there for the other slide, so that the two tissues are alike in amount.

    `with_carcinoma`: also a place on another slide that holds carcinoma (`MIXED`), without any
    within the widest radius of the units and with the number of nuclei wanted of the other
    slide. It is drawn last, so the first two places are those drawn without it, and from
    further candidates (`foci_exchange.rounds`) until its nuclei are within `tissue_ratio`.
    """
    ex, shares = config.foci_exchange, ct_mod.Shares(config)
    epithelium = ps.donor_class(config) & (shares.y == 0)
    negative = ~cohort.data["slides"]["is_carcinoma"].to_numpy(bool)
    elsewhere = np.flatnonzero(epithelium & negative[shares.slide])
    widest = max(float(r) for r in config.sweep.radii_um) + units["r_target_um"].max()
    beside = (
        places_beside_carcinoma(shares, epithelium, float(widest))
        if with_carcinoma
        else np.zeros(0, np.int64)
    )

    def around(gid: int, radius: float) -> int:
        tree = shares.tree(int(shares.slide[gid]))
        return tree.query_ball_point(shares.xy[gid], radius, return_length=True)

    rows = []
    for u in tqdm(units.itertuples(), total=len(units), desc="donors"):
        radius = max(float(r) for r in config.sweep.radii_um) + u.r_target_um
        rng = np.random.default_rng([int(ex.seed), int(u.unit)])
        lo, hi = int(shares.starts[u.row]), int(shares.starts[u.row + 1])
        here = lo + places_without_carcinoma(
            shares.xy[lo:hi], shares.y[lo:hi], epithelium[lo:hi], radius
        )
        centre = shares.xy[members.loc[members["unit"] == u.unit, "gid"]].mean(0)
        wanted = shares.tree(int(u.row)).query_ball_point(
            centre, radius, return_length=True
        )
        wanted = max(int(wanted) - int(u.m), 1)
        tissues = [(OWN, here), (OTHER, elsewhere)]
        if with_carcinoma:
            tissues.append((MIXED, beside[shares.slide[beside] != u.row]))
        for tissue, pool in tissues:
            if not len(pool):
                break
            for _ in range(int(ex.rounds) if tissue == MIXED else 1):
                draws = rng.choice(pool, min(int(ex.draws), len(pool)), replace=False)
                count = np.array([around(int(g), radius) for g in draws])
                best = int(np.argmin(np.abs(np.log(count / wanted))))
                if abs(np.log(count[best] / wanted)) <= np.log(float(ex.tissue_ratio)):
                    break
            rows.append(
                {
                    "unit": int(u.unit),
                    "target": "P",
                    "condition": tissue,
                    "donor_gid": int(draws[best]),
                    "donor_row": int(shares.slide[draws[best]]),
                    "own_slide": tissue == OWN,
                    "places": len(pool),
                    "nuclei": int(count[best]),
                    "wanted": wanted,
                }
            )
            if tissue == OWN:  # what the places on other slides are to hold
                wanted = int(count[best])
    return pd.DataFrame(rows)


def comparable(donors: pd.DataFrame, ratio: float) -> NDArray[np.int64]:
    """The units with both donors, each within this ratio of the number of nuclei wanted."""
    off = np.abs(np.log(donors["nuclei"] / donors["wanted"]))
    fits = donors[off <= np.log(ratio)].groupby("unit").size()
    return fits.index[fits == 2].to_numpy()


# --------------------------------------------------------------------------
# Crops and logits
# --------------------------------------------------------------------------


def build(
    config: DictConfig,
    cohort: ps.Cohort,
    units: Path,
    crops: Path,
    radii: list[float] | None = None,
    other_carcinoma: str = "kept",
    crop_offset: int = 0,
) -> None:
    """The crops of the units: as they are and with the tissue around them replaced.

    `radii`: those of the sweep if not given. Farther than the finite ones the tissue of a slide
    with carcinoma would bring a tumour along, so everything is replaced with the other slide's
    only.
    `other_carcinoma`: removed leaves the slide's carcinoma beyond the replaced tissue out of the
    crops, which grow over the slide's other nuclei instead. `crop_offset`: added to the ids of
    the modified crops, for a further set of crops of the same units.
    """
    assert other_carcinoma in ("kept", "removed"), other_carcinoma
    shards = int(config.ct.shards_cpu)
    job = ps.build_job(config, cohort, units, crops, crops)
    job["radii_um"] = radii or job["radii_um"]
    if (
        other_carcinoma == "removed"
    ):  # a job without it builds the crops as they are stored
        job["other_carcinoma"] = other_carcinoma
    if crop_offset:
        job["crop_offset"] = crop_offset
    run_worker(
        "context_transplant_at_commit",
        str(config.ct.commit),
        job,
        crops,
        "build",
        shards=shards,
    )
    for j in range(shards):
        path = crops / f"crops_{j}.parquet"
        meta = pd.read_parquet(path)
        everything = meta["R_um"] >= float(config.sweep.all_radius_um)
        meta[~(everything & meta["condition"].isin([OWN, MIXED]))].to_parquet(path)


def read_crops(config: DictConfig, crops: Path) -> pd.DataFrame:
    """One row per crop, with the name of its surroundings."""
    parts = [f"crops_{j}.parquet" for j in range(int(config.ct.shards_cpu))]
    meta = pd.concat([pd.read_parquet(crops / f) for f in parts], ignore_index=True)
    of_donor = meta["condition"].isin([OWN, OTHER, MIXED])
    label = meta["R_um"].map(lambda r: ps.radius_label(config, float(r)))
    meta["around"] = np.where(of_donor, meta["condition"] + ", " + label, UNCHANGED)
    free = meta["n_inserted_carcinoma"].fillna(0) == 0
    assert free.all(), "carcinoma in the benign tissue"
    if "n_left_out" in meta:  # crops without the slide's other carcinoma
        alone = of_donor & meta["n_left_out"].notna()
        left = meta.loc[alone, "n_carcinoma_in_crop"]
        assert (left == 0).all(), "other tumour in the crop"
        meta.loc[alone, "around"] += f", {ALONE}"
    return meta


# --------------------------------------------------------------------------
# Tables
# --------------------------------------------------------------------------


def focus_recall(
    logits: pd.DataFrame, meta: pd.DataFrame, threshold: float
) -> pd.DataFrame:
    """The recall of every focus (rows) in every tissue (columns).

    Over the nuclei that all crops of the focus hold; `nuclei` counts them.
    """
    z = logits.merge(meta[["crop_id", "unit", "around"]], on="crop_id", validate="m:1")
    z["found"] = (z["z_model"] >= threshold).astype(np.float64)
    of = z.pivot(index=["unit", "gid"], columns="around", values="found").dropna()
    table = of.groupby("unit").mean()
    return table[list(dict.fromkeys(meta["around"]))].assign(
        nuclei=of.groupby("unit").size()
    )


def tissue_pairs(tissues: list[str]) -> list[tuple[str, str]]:
    """The own slide's tissue against the other slide's, at every radius."""
    pairs = [(t, t.replace(OWN, OTHER)) for t in tissues if t.startswith(f"{OWN},")]
    return [p for p in pairs if p[1] in tissues]


def recall_table(
    config: DictConfig, recall: dict[str, pd.DataFrame], slide: NDArray, W: NDArray
) -> pd.DataFrame:
    """Recall by the tissue around the foci, per model and as gains (model minus reference).

    `change`: against the own surroundings, paired. With `minus_tissue` a row holds the difference
    between two tissues. `recall`: per model the foci (rows, in the order of `slide`) by tissue
    (columns).
    """
    level = float(config.rf.ci_level)
    tissues = list(next(iter(recall.values())).columns)
    of_model = {
        name: np.stack([nf.over_slides(t[c].to_numpy(), slide, W) for c in tissues])
        for name, t in recall.items()
    }
    rows = []
    for (name, minus), x in nf.with_differences(config, of_model).items():
        base = {"model": name, "minus": minus, "foci": len(slide)}
        for tissue, v in zip(tissues, x, strict=True):
            row = {**base, "tissue_around": tissue, "minus_tissue": ""}
            row |= nf.summary(v, level)
            if tissue not in (UNCHANGED, WHOLE):
                change = nf.summary(v - x[tissues.index(UNCHANGED)], level)
                row |= {
                    {"value": "change"}.get(k, f"change_{k}"): c
                    for k, c in change.items()
                }
                row["left"] = float(v[0] / x[tissues.index(UNCHANGED)][0])
            rows.append(row)
        for own, other in tissue_pairs(tissues):
            row = {**base, "tissue_around": own, "minus_tissue": other}
            v = x[tissues.index(own)] - x[tissues.index(other)]
            rows.append(row | nf.summary(v, level))
    return pd.DataFrame(rows).rename(columns={"value": "recall"})


def stored_recall(
    config: DictConfig, n: sbd.Nuclei, units: pd.DataFrame, members: pd.DataFrame
) -> dict[str, NDArray[np.float64]]:
    """The recall of the foci in the stored predictions of the whole slides."""
    curves = nf.exchange_curves(str(config.natural.exchange_uri))
    unit = np.full(len(n.y), -1)
    unit[members["gid"]] = pd.Index(units["unit"]).get_indexer(members["unit"])
    unit = unit[n.y == 1]
    out = {}
    for name in config.foci_exchange.models:
        r = nf.read_model(config, n, config.natural.models[name], curves)
        out[name] = nf.per_group(r.found(), unit, len(units))
    return out


# --------------------------------------------------------------------------


def model_logits(
    config: DictConfig, cohort: ps.Cohort, name: str, crops: Path, folder: Path
) -> pd.DataFrame:
    """Seed-mean logits of the foci's nuclei in every crop; kept in `folder` once predicted."""
    path = folder / f"logits_{name}.parquet"
    if not path.exists():
        with TemporaryDirectory(dir=folder) as tmp:
            of_sweep = nf.sweep_names(config)[name]
            z = te.predict(config, cohort, of_sweep, crops, Path(tmp))
        z.to_parquet(path)
    return pd.read_parquet(path)


@with_cli_args(["+postprocessing=context_paper/natural_foci_exchange"])
@hydra.main(
    config_path="../../configs", config_name="postprocessing", version_base=None
)
@autolog
def main(config: DictConfig, logger: MLFlowLogger) -> None:
    ex = config.foci_exchange
    with results_folder(logger) as out, work_folder(ex.work_dir) as folder:
        test = rf.test_data(config)
        n = sbd.radboud_nuclei(config, test)
        cohort = ps.Cohort(
            test[0], np.arange(len(test[0]["slides"])), ct_mod.dataset_params(config)
        )
        crops = folder / "crops"
        if not crops.exists():
            units, members = foci_units(config, n, test[0]["focus"])
            donors = pick_donors(config, cohort, units, members)
            chosen = comparable(donors, float(ex.tissue_ratio))
            with TemporaryDirectory(dir=folder) as tmp:
                for file, t in (("units", units), ("donors", donors)):
                    t.to_parquet(folder / f"all_{file}.parquet", index=False)
                    t[t["unit"].isin(chosen)].to_parquet(Path(tmp) / f"{file}.parquet")
                members = members[members["unit"].isin(chosen)]
                members.to_parquet(Path(tmp) / "target_members.parquet")
                built = Path(tmp) / "crops"
                built.mkdir()
                build(config, cohort, Path(tmp), built)
                for file in ("units", "target_members", "donors"):
                    (Path(tmp) / f"{file}.parquet").rename(built / f"{file}.parquet")
                built.rename(crops)
        units = pd.read_parquet(crops / "units.parquet")
        members = pd.read_parquet(crops / "target_members.parquet")
        donors = pd.read_parquet(crops / "donors.parquet")
        meta = read_crops(config, crops)
        print(meta.groupby("around", sort=False)["n_crop"].describe().to_string())

        whole = stored_recall(config, n, units, members)
        recall, held = {}, {}
        for name in ex.models:
            z = model_logits(config, cohort, str(name), crops, folder)
            z.astype({"z_model": np.float32}).to_parquet(out / f"logits_{name}.parquet")
            t = float(
                np.mean([float(v) for v in config.natural.models[name].thresholds])
            )
            table = focus_recall(z, meta, t).loc[units["unit"]]
            held[name] = int(table.pop("nuclei").sum())
            recall[name] = table.assign(**{WHOLE: whole[name]})
            print(f"{name}: read", flush=True)
        slide = units["row"].to_numpy()
        table = recall_table(config, recall, slide, n.weights)
        table.to_csv(out / "recall_by_tissue.csv", index=False)
        amount = donors.pivot(index="unit", columns="condition", values="nuclei")
        first = donors[donors["condition"] == OWN].set_index("unit")
        foci = units[["unit", "m", "r_target_um"]].rename(columns={"m": "nuclei"})
        foci = foci.join(amount.add_prefix("nuclei around, "), on="unit")
        foci = foci.join(first[["wanted", "places"]], on="unit")
        foci = foci.rename(
            columns={
                "wanted": f"nuclei around, {UNCHANGED}",
                "places": "places on the slide",
            }
        )
        foci.to_csv(out / "foci.csv", index=False)
        inserted = meta.groupby("around", sort=False)[["n_removed", "n_inserted"]]
        everyone = pd.read_parquet(folder / "all_units.parquet")
        found = pd.read_parquet(folder / "all_donors.parquet")
        checks = {
            "isolated_foci": len(everyone),
            "with_a_place_on_the_own_slide": int((found["condition"] == OWN).sum()),
            "foci": len(units),
            "slides": len(np.unique(slide)),
            "nuclei": int(units["m"].sum()),
            "nuclei_in_all_crops": held,
            "nuclei_replaced_median": inserted.median().to_dict("index"),
        }
        (out / "checks.json").write_text(json.dumps(checks, indent=1))
        meta.drop(columns=["start", "length"]).to_parquet(out / "crops.parquet")
        runs = {r for m in config.natural.models.values() for r in m.eval_runs}
        runs |= ct_mod.run_ids(config) | ps.comparison_run_ids(config)
        check_private(out, run_ids=runs)


if __name__ == "__main__":
    main()
