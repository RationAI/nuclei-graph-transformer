"""Morphometry of the concepts against their activation.

For every concept and every measurement of `xai.morphometry.morphometry_features`: the median over
quantile bins of the activation, over the most activated and over the inactive nuclei, and the
Spearman correlation with the activation (slide-bootstrap intervals). With `validation`, the
polygon features are repeated on the validation nuclei.

Logs `activation_curves.csv`, `spearman.csv` and `summary_table.csv`, and with `validation` also
their validation counterparts and the differences in `checks.json`.

Concepts are named only by their letter in the blinded review (`deck_key`).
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
from scipy.stats import rankdata

from xai.common import concept_letters, tag_run


# column -> whether it was measured only on the OD subsample
MEASUREMENTS = {
    "area_um2": False,
    "perimeter_um": False,
    "long_axis_um": False,
    "short_axis_um": False,
    "axis_ratio": False,
    "circularity": False,
    "h_od_mean_norm": True,
    "h_od_integrated_norm": True,  # normalised OD x um^2
}


def bin_curve(
    kappa: NDArray, values: NDArray, bins: NDArray, n_bins: int
) -> list[dict]:
    order = np.argsort(bins, kind="stable")
    bounds = np.searchsorted(bins[order], np.arange(n_bins + 1))
    rows = []
    for b in range(n_bins):
        part = order[bounds[b] : bounds[b + 1]]
        rows.append(summary_row(str(b + 1), kappa[part], values[part]))
    return rows


def summary_row(name: str, kappa: NDArray, values: NDArray) -> dict:
    q25, q50, q75 = (
        np.quantile(values, [0.25, 0.5, 0.75]) if len(values) else (np.nan,) * 3
    )
    return {
        "bin": name,
        "n": len(values),
        "kappa_min": float(kappa.min()),
        "kappa_max": float(kappa.max()),
        "kappa_median": float(np.median(kappa)),
        "median": q50,
        "q25": q25,
        "q75": q75,
    }


def spearman_ci(
    kappa: NDArray,
    values: NDArray,
    slide: NDArray,
    n_slides: int,
    n_bootstrap: int,
    rng: np.random.Generator,
) -> dict:
    """Exact Spearman rho and a slide-bootstrap 95 % CI (fixed ranks, per-slide sums)."""
    rx, ry = rankdata(kappa), rankdata(values)
    rx -= rx.mean()
    ry -= ry.mean()
    rho = float((rx * ry).sum() / np.sqrt((rx**2).sum() * (ry**2).sum()))
    stats = np.stack(
        [
            np.bincount(slide, weights=w, minlength=n_slides)
            for w in (np.ones_like(rx), rx, ry, rx**2, ry**2, rx * ry)
        ],
        axis=1,
    )
    draws = rng.integers(0, n_slides, size=(n_bootstrap, n_slides))
    counts = np.stack([np.bincount(d, minlength=n_slides) for d in draws])
    n, sx, sy, sxx, syy, sxy = (counts @ stats).T
    boot = (sxy - sx * sy / n) / np.sqrt((sxx - sx**2 / n) * (syy - sy**2 / n))
    low, high = np.percentile(boot, [2.5, 97.5])
    return {
        "rho": rho,
        "ci_low": float(low),
        "ci_high": float(high),
        "n_active": len(kappa),
        "n_slides": int(np.unique(slide).size),
    }


def analyse(
    codes: NDArray,
    morphometry: pd.DataFrame,
    slide: NDArray,
    concepts: list[tuple[int, str]],
    measurements: list[str],
    config: DictConfig,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Curves, Spearman rho and medians (active / inactive / all) of every concept x measurement."""
    rng = np.random.default_rng(config.seed)
    n_slides = int(slide.max()) + 1
    random = (
        morphometry["od_random_sample"].to_numpy()
        if "od_random_sample" in morphometry
        else None
    )
    curves, spearman, medians = [], [], []
    for j, letter in concepts:
        kappa = np.asarray(codes[:, j], dtype=np.float64)
        active = kappa > 0
        edges = np.quantile(kappa[active], np.linspace(0, 1, config.n_bins + 1)[1:-1])
        bins = np.searchsorted(edges, kappa, side="right")
        top = np.argpartition(-kappa, config.top_n)[: config.top_n]
        top = top[kappa[top] > 0]
        for column in measurements:
            values = morphometry[column].to_numpy(dtype=np.float64)
            od = MEASUREMENTS[column]
            population = random if od else np.ones(len(kappa), dtype=bool)
            on = active & population
            off = ~active & population
            rows = [
                summary_row("inactive", kappa[off], values[off]),
                *bin_curve(kappa[on], values[on], bins[on], config.n_bins),
            ]
            assert np.isfinite(values[top]).all(), (letter, column)
            rows.append(summary_row("top", kappa[top], values[top]))
            curves += [{"concept": letter, "measurement": column, **r} for r in rows]
            spearman.append(
                {
                    "concept": letter,
                    "measurement": column,
                    "population": "random sample" if od else "all",
                    **spearman_ci(
                        kappa[on],
                        values[on],
                        slide[on],
                        n_slides,
                        config.n_bootstrap,
                        rng,
                    ),
                }
            )
            medians.append(
                {
                    "concept": letter,
                    "measurement": column,
                    "frequency": float(active.mean()),
                    "median_active": float(np.median(values[on])),
                    "median_inactive": float(np.median(values[~active & population])),
                    "median_all": float(np.median(values[population])),
                }
            )
    return pd.DataFrame(curves), pd.DataFrame(spearman), pd.DataFrame(medians)


def summary_table(
    spearman: pd.DataFrame,
    medians: pd.DataFrame,
    letters: list[str],
    sections: dict[str, str],
    size_min_rho: float,
) -> pd.DataFrame:
    table = medians.merge(spearman, on=["concept", "measurement"])
    rows = []
    for letter in letters:
        t = table[table["concept"] == letter].set_index("measurement")
        row = {
            "concept": letter,
            "section": sections[letter],
            "frequency": t["frequency"].iloc[0],
        }
        for column in MEASUREMENTS:
            for field in ("median_active", "median_all", "rho", "ci_low", "ci_high"):
                row[f"{column}_{field}"] = t.loc[column, field]
        dominant = t["rho"].abs().idxmax()
        row |= {
            "dominant_measurement": dominant,
            "dominant_rho": t.loc[dominant, "rho"],
            "tracks_size": abs(t.loc["area_um2", "rho"]) >= size_min_rho,
        }
        rows.append(row)
    return pd.DataFrame(rows)


def load_split(
    config: DictConfig, split: str, columns: list[str]
) -> tuple[NDArray, pd.DataFrame, NDArray]:
    slides = pd.read_parquet(config.slides)
    slides = slides[slides["split"] == split].sort_values("offset")
    out = Path(config.morphometry_dir)
    codes_path = (
        Path(config.concept_dir) / "codes_test.npy"
        if split == "test"
        else out / f"codes_{split}.npy"
    )
    codes = np.load(codes_path, mmap_mode="r")
    morphometry = pd.read_parquet(out / f"morphometry_{split}.parquet", columns=columns)
    slide = np.repeat(np.arange(len(slides)), slides["n_nuclei"].to_numpy())
    assert len(codes) == len(morphometry) == len(slide)
    return codes, morphometry, slide


def compute(config: DictConfig, out: Path) -> None:
    concepts = concept_letters(config.deck_key)
    letters = [letter for _, letter in concepts]
    sections = pd.read_csv(config.deck_key).set_index("letter")["section"].to_dict()

    codes, morphometry, slide = load_split(
        config, "test", [*MEASUREMENTS, "od_random_sample"]
    )
    curves, spearman, medians = analyse(
        codes, morphometry, slide, concepts, list(MEASUREMENTS), config
    )
    curves.to_csv(out / "activation_curves.csv", index=False)
    spearman.to_csv(out / "spearman.csv", index=False)
    summary = summary_table(spearman, medians, letters, sections, config.size_min_rho)
    summary.to_csv(out / "summary_table.csv", index=False)
    if not config.validation:
        return

    polygon = [c for c, od in MEASUREMENTS.items() if not od]
    codes, morphometry, slide = load_split(config, "validation", polygon)
    curves, spearman_v, _ = analyse(
        codes, morphometry, slide, concepts, polygon, config
    )
    curves.to_csv(out / "activation_curves_validation.csv", index=False)
    spearman_v.to_csv(out / "spearman_validation.csv", index=False)
    both = spearman.merge(
        spearman_v, on=["concept", "measurement"], suffixes=("_test", "_validation")
    )
    both.to_csv(out / "spearman_test_vs_validation.csv", index=False)
    diff = (both["rho_test"] - both["rho_validation"]).abs()
    same_sign = np.sign(both["rho_test"]) == np.sign(both["rho_validation"])
    checks = {
        "n_pairs": len(both),
        "max_abs_diff": float(diff.max()),
        "median_abs_diff": float(diff.median()),
        "sign_agreement": float(same_sign.mean()),
        "sign_agreement_large": float(same_sign[both["rho_test"].abs() >= 0.1].mean()),
    }
    (out / "checks.json").write_text(json.dumps(checks, indent=2))


@with_cli_args(["+xai=morphometry/concept_morphometry"])
@hydra.main(config_path="../../configs", config_name="xai", version_base=None)
@autolog
def main(config: DictConfig, logger: MLFlowLogger) -> None:
    tag_run(config, logger)
    with TemporaryDirectory() as tmp:
        compute(config, Path(tmp))
        logger.log_artifacts(tmp)


if __name__ == "__main__":
    main()
