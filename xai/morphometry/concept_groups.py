"""Morphometry and tissue context of the nuclei, grouped by the activation of each concept.

The groups of a concept are its inactive nuclei, the tertiles of its active nuclei (weak, medium,
strong) and its `top_n` most activated nuclei. Uses the outputs of `xai.morphometry.morphometry_features` and
`xai.morphometry.morphometry_context`; the attributes are listed in `configs/xai/morphometry/concept_groups.yaml`.

Logs the statistics per group (`violin_stats.csv`, `context_stats.csv`), the
difference of the top from the inactive nuclei (`*_top_vs_inactive.csv`), Spearman correlations
(`context_spearman.csv`) and a check on validation (`context_validation_check.csv`).

    python -m xai.morphometry.concept_groups
"""

from pathlib import Path
from tempfile import TemporaryDirectory

import hydra
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from numpy.typing import NDArray
from omegaconf import DictConfig
from rationai.mlkit import autolog, with_cli_args
from rationai.mlkit.lightning.loggers import MLFlowLogger
from scipy.stats import spearmanr

from xai.common import concept_letters, tag_run
from xai.morphometry.concept_morphometry import MEASUREMENTS, load_split, spearman_ci


GROUPS = ("inactive", "weak", "medium", "strong", "top")


def groups_of(
    kappa: NDArray, population: NDArray, top_n: int
) -> dict[str, NDArray[np.bool_]]:
    active = kappa > 0
    low, high = np.quantile(kappa[active], [1 / 3, 2 / 3])
    top = np.zeros(len(kappa), dtype=bool)
    order = np.argpartition(-kappa, top_n)[:top_n]
    top[order[kappa[order] > 0]] = True
    return {
        "inactive": ~active & population,
        "weak": active & (kappa <= low) & population,
        "medium": active & (kappa > low) & (kappa <= high) & population,
        "strong": active & (kappa > high) & population,
        "top": top,
    }


def measurement_stats(
    codes: NDArray, morphometry: pd.DataFrame, index: dict[str, int], config: DictConfig
) -> pd.DataFrame:
    random = morphometry["od_random_sample"].to_numpy()
    rows = []
    for letter in config.concepts:
        kappa = np.asarray(codes[:, index[letter]], dtype=np.float64)
        for column in config.measurements:
            values = morphometry[column].to_numpy(dtype=np.float64)
            is_od = MEASUREMENTS[column]
            population = random if is_od else np.ones(len(kappa), dtype=bool)
            for group, mask in groups_of(kappa, population, config.top_n).items():
                v = values[mask]
                assert group != "top" or np.isfinite(v).all(), (letter, column)
                q01, q25, q50, q75, q99 = np.quantile(v, [0.01, 0.25, 0.5, 0.75, 0.99])
                stats = {"median": q50, "q25": q25, "q75": q75, "q01": q01, "q99": q99}
                rows.append(
                    {"concept": letter, "measurement": column, "group": group}
                    | {"n": len(v)}
                    | stats
                )
    return pd.DataFrame(rows)


def population_stats(morphometry: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    random = morphometry["od_random_sample"].to_numpy()
    rows = []
    for column in columns:
        values = morphometry[column].to_numpy(dtype=np.float64)
        values = values[random] if MEASUREMENTS[column] else values
        q05, q50, q95 = np.quantile(values, [0.05, 0.5, 0.95])
        rows.append({"n": len(values), "median": q50, "q05": q05, "q95": q95})
    return pd.DataFrame(rows, index=pd.Index(columns, name="measurement"))


def group_counts(stats: pd.DataFrame, letters: list[str]) -> pd.DataFrame:
    """Nuclei per group, for the polygon measures (all nuclei) and the OD (random sample)."""
    n = stats.set_index(["concept", "measurement", "group"])["n"]
    columns = {"polygon": "area_um2", "od": "h_od_mean_norm"}
    return pd.DataFrame(
        [
            {"concept": letter}
            | {
                f"{kind}_{group}": int(n[letter, column, group])
                for kind, column in columns.items()
                for group in GROUPS
            }
            for letter in letters
        ]
    )


def attribute_values(
    context: pd.DataFrame, labels: NDArray, names: list[str]
) -> dict[str, NDArray]:
    compartment = context["compartment"].to_numpy()
    shares = {
        "stroma": compartment == 1,
        "epithelium": compartment >= 2,
        "benign_epithelium": compartment == 2,
        "cancer_epithelium": compartment >= 3,
        "carcinoma_label": labels,
    }
    return {
        name: np.asarray(
            shares[name] if name in shares else context[name], dtype=np.float64
        )
        for name in names
    }


def load_context(
    config: DictConfig, split: str
) -> tuple[NDArray, dict[str, NDArray], NDArray]:
    """The codes, the attributes and the slide of every nucleus of the split."""
    out = Path(config.morphometry_dir)
    stored_codes = {"test": Path(config.concept_dir) / "codes_test.npy"}
    codes = np.load(stored_codes.get(split, out / f"codes_{split}.npy"), mmap_mode="r")
    context = pd.read_parquet(out / f"context_{split}.parquet")
    labels = pq.read_table(
        Path(config.out_dir) / "activations" / split / "index.parquet",
        columns=["label"],
    )["label"].to_numpy()
    slides = pd.read_parquet(config.slides)
    slides = slides[slides["split"] == split].sort_values("offset")
    slide = np.repeat(np.arange(len(slides)), slides["n_nuclei"].to_numpy())
    assert len(codes) == len(context) == len(labels) == len(slide)
    return codes, attribute_values(context, labels, list(config.attributes)), slide


def slide_draws(n_slides: int, n_bootstrap: int, seed: int) -> NDArray[np.int64]:
    """How often each slide is drawn in each bootstrap resample (resamples x slides)."""
    draws = np.random.default_rng(seed).integers(0, n_slides, (n_bootstrap, n_slides))
    return np.stack([np.bincount(d, minlength=n_slides) for d in draws])


def wilson(p: float, n: int, z: float = 1.96) -> tuple[float, float]:
    centre = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return centre - half, centre + half


def stats_row(values: NDArray, kind: str, slide: NDArray, draws: NDArray) -> dict:
    """Median and quartiles, or a share (%) with its slide bootstrap and Wilson intervals."""
    defined = np.isfinite(values)
    n_total, values = len(values), values[defined]
    row = {
        "n_total": n_total,
        "n": len(values),
        "defined_share": len(values) / max(n_total, 1),
    }
    if kind == "continuous":
        low, value, high = np.quantile(values, [0.25, 0.5, 0.75])
        return row | {"value": value, "low": low, "high": high}
    p = float(values.mean())
    per_slide_n = np.bincount(slide[defined], minlength=draws.shape[1])
    per_slide_k = np.bincount(slide[defined], values, minlength=draws.shape[1])
    with np.errstate(invalid="ignore", divide="ignore"):
        resampled = (draws @ per_slide_k) / (draws @ per_slide_n)
    low, high = np.nanpercentile(resampled, [2.5, 97.5])
    wilson_low, wilson_high = wilson(p, len(values))
    return row | {
        "value": 100 * p,
        "low": 100 * low,
        "high": 100 * high,
        "wilson_low": 100 * wilson_low,
        "wilson_high": 100 * wilson_high,
    }


def context_stats(
    codes: NDArray,
    values: dict[str, NDArray],
    slide: NDArray,
    index: dict[str, int],
    config: DictConfig,
) -> pd.DataFrame:
    draws = slide_draws(int(slide.max()) + 1, config.n_bootstrap, config.seed)
    everyone = np.ones(len(codes), dtype=bool)
    rows = []
    for letter in config.concepts:
        kappa = np.asarray(codes[:, index[letter]], dtype=np.float64)
        groups = groups_of(kappa, everyone, config.top_n)
        for name, spec in config.attributes.items():
            rows += [
                {"concept": letter, "attribute": name, "group": group}
                | stats_row(values[name][mask], spec.kind, slide[mask], draws)
                for group, mask in groups.items()
            ]
    rows += [
        {"concept": "all", "attribute": name, "group": "all"}
        | stats_row(values[name], spec.kind, slide, draws)
        for name, spec in config.attributes.items()
    ]
    return pd.DataFrame(rows)


def top_vs_inactive(
    measured: pd.DataFrame, context: pd.DataFrame, config: DictConfig
) -> pd.DataFrame:
    """Difference of the top nuclei from the inactive ones, concepts x attributes."""
    keys = ["concept", "name", "group"]
    value = pd.concat(
        [
            measured.rename(columns={"measurement": "name", "median": "value"}),
            context.rename(columns={"attribute": "name"}),
        ]
    ).set_index(keys)["value"]
    units = dict.fromkeys(measured["measurement"].unique(), "%")
    units |= {name: spec.unit for name, spec in config.attributes.items()}
    letters = list(config.concepts)
    table = {}
    for name, unit in units.items():
        top = np.array([value[letter, name, "top"] for letter in letters])
        base = np.array([value[letter, name, "inactive"] for letter in letters])
        table[name] = 100 * (top / base - 1) if unit == "%" else top - base
    return pd.DataFrame(table, index=pd.Index(letters, name="concept"))


def validation_check(
    test: pd.DataFrame,
    validation: pd.DataFrame,
    rho: pd.DataFrame,
    rho_validation: pd.DataFrame,
) -> pd.DataFrame:
    keys = ["concept", "attribute"]
    check = pd.DataFrame(
        {
            "top_minus_inactive_test": test.stack(),
            "top_minus_inactive_validation": validation.stack(),
        }
    ).rename_axis(keys)
    check = check.join(rho.set_index(keys)["rho"].rename("rho_test"))
    return check.join(rho_validation.set_index(keys))


def compute(config: DictConfig, out: Path) -> None:
    index = {letter: j for j, letter in concept_letters(config.deck_key)}
    letters = list(config.concepts)

    columns = [*MEASUREMENTS, "od_random_sample"]
    codes, morphometry, _ = load_split(config, "test", columns)
    measured = measurement_stats(codes, morphometry, index, config)
    measured.to_csv(out / "violin_stats.csv", index=False)
    population_stats(morphometry, list(config.measurements)).to_csv(
        out / "population_stats.csv"
    )
    group_counts(measured, letters).to_csv(out / "group_counts.csv", index=False)

    codes, values, slide = load_context(config, "test")
    stats = context_stats(codes, values, slide, index, config)
    stats.to_csv(out / "context_stats.csv", index=False)
    differences = top_vs_inactive(measured, stats, config)
    for name, selected in config.tables.items():
        differences[list(selected)].round(3).to_csv(out / f"{name}_top_vs_inactive.csv")

    continuous = [
        n for n, spec in config.attributes.items() if spec.kind == "continuous"
    ]
    codes_v, values_v, slide_v = load_context(config, "validation")
    rng = np.random.default_rng(config.seed)
    rho, rho_validation = [], []
    for letter in letters:
        kappa = np.asarray(codes[:, index[letter]], dtype=np.float64)
        kappa_v = np.asarray(codes_v[:, index[letter]], dtype=np.float64)
        for name in continuous:
            key = {"concept": letter, "attribute": name}
            on = (kappa > 0) & np.isfinite(values[name])
            correlation = spearman_ci(
                kappa[on],
                values[name][on],
                slide[on],
                int(slide.max()) + 1,
                config.n_bootstrap,
                rng,
            )
            rho.append(key | correlation)
            on = (kappa_v > 0) & np.isfinite(values_v[name])
            rho_v = float(spearmanr(kappa_v[on], values_v[name][on])[0])
            rho_validation.append(key | {"rho_validation": rho_v})
    pd.DataFrame(rho).to_csv(out / "context_spearman.csv", index=False)

    stats_v = context_stats(codes_v, values_v, slide_v, index, config)
    stats_v.to_csv(out / "context_stats_validation.csv", index=False)
    names = list(config.attributes)
    validation_check(
        differences[names],
        top_vs_inactive(measured, stats_v, config)[names],
        pd.DataFrame(rho),
        pd.DataFrame(rho_validation),
    ).to_csv(out / "context_validation_check.csv")


@with_cli_args(["+xai=morphometry/concept_groups"])
@hydra.main(config_path="../../configs", config_name="xai", version_base=None)
@autolog
def main(config: DictConfig, logger: MLFlowLogger) -> None:
    tag_run(config, logger)
    with TemporaryDirectory() as tmp:
        compute(config, Path(tmp))
        logger.log_artifacts(tmp)


if __name__ == "__main__":
    main()
