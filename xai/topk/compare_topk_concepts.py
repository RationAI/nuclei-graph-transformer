"""Compares the concepts of the TopK SAEs with those of the analysed SAE.

- TopK SAEs with the same number of latents: matched by decoder direction (Hungarian), with
  their stability over seeds and contribution shares (`undercomplete_*.csv`).
- Overcomplete TopK SAEs: importance and concentration of the latents, the latents matching or
  splitting each concept (`matching.csv`), the concepts matching the most important latents
  (`matching_latents.csv`) and the morphometry of these latents (`morphometry/`).
"""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NamedTuple

import hydra
import numpy as np
import pandas as pd
import scipy.sparse
import torch
from numpy.typing import NDArray
from omegaconf import DictConfig, OmegaConf
from rationai.mlkit import autolog, with_cli_args
from rationai.mlkit.lightning.loggers import MLFlowLogger

from nuclei_graph.xai.activations import load_activations
from nuclei_graph.xai.metrics import LinearHead, concept_logit_weights
from nuclei_graph.xai.runtime import setup_precision
from nuclei_graph.xai.sae import load_autoencoder
from nuclei_graph.xai.stability import cosine_similarity, matched_cosines
from nuclei_graph.xai.topk import TopKAutoencoder, encode_topk, load_topk
from xai.common import tag_run
from xai.morphometry.concept_morphometry import (
    MEASUREMENTS,
    bin_curve,
    spearman_ci,
    summary_row,
)


SHARES = (0.5, 0.8, 0.9)
# columns printed to the log
MATCHING_SUMMARY = [
    "seed",
    "letter",
    "sae_index",
    "best_cosine",
    "best_correlation",
    "n_contained",
    "contained_summed_phi_correlation",
    "category",
]
LATENT_SUMMARY = [
    "seed",
    "rank",
    "latent",
    "share_abs_phi",
    "best_cosine_letter",
    "best_cosine",
    "best_correlation_letter",
    "best_correlation",
    "new_pattern",
]


def unit_rows(weight: torch.Tensor) -> NDArray[np.float64]:
    w = weight.detach().double().numpy()
    return w / np.linalg.norm(w, axis=1, keepdims=True)


def concentration(mean_abs_phi: NDArray) -> dict[str, int]:
    """Number of latents carrying 50 / 80 / 90 % of the total mean |φ|."""
    cumulative = np.cumsum(np.sort(mean_abs_phi)[::-1]) / mean_abs_phi.sum()
    return {
        f"latents_{int(q * 100)}pct": int(np.searchsorted(cumulative, q) + 1)
        for q in SHARES
    }


def sparse_importance(
    indices: NDArray, values: NDArray, logit_weights: NDArray
) -> pd.DataFrame:
    """Per latent: mean z, frequency, wᵀu, mean |φ| = |wᵀu| · mean z (z ≥ 0)."""
    m, n = len(logit_weights), len(indices)
    flat_i, flat_v = indices.ravel().astype(np.int64), values.ravel().astype(np.float64)
    mean_z = np.bincount(flat_i, weights=flat_v, minlength=m) / n
    frequency = np.bincount(flat_i[flat_v > 0], minlength=m) / n
    mean_abs_phi = np.abs(logit_weights) * mean_z
    df = pd.DataFrame(
        {
            "latent": np.arange(m),
            "logit_weight": logit_weights,
            "sign": np.sign(logit_weights).astype(int),
            "frequency": frequency,
            "mean_z": mean_z,
            "mean_abs_phi": mean_abs_phi,
            "share_abs_phi": mean_abs_phi / mean_abs_phi.sum(),
        }
    )
    df["rank"] = df["mean_abs_phi"].rank(ascending=False, method="first").astype(int)
    return df


def cross_seed_stability(
    directions: dict[int, NDArray], thresholds: list[float], model: str
) -> pd.DataFrame:
    rows = []
    for a, reference in directions.items():
        cosines = {}
        for b, other in directions.items():
            if b != a:
                cosines[b] = matched_cosines(reference, other)[1]
        for j in range(len(reference)):
            row = {"model": model, "seed": a, "latent": j}
            row |= {f"cosine_seed{b}": float(c[j]) for b, c in cosines.items()}
            worst = min(c[j] for c in cosines.values())
            row |= {f"stable_{t:g}": bool(worst >= t) for t in thresholds}
            rows.append(row)
    return pd.DataFrame(rows)


def subsample_matrix(
    indices: NDArray, values: NDArray, rows: NDArray, m: int
) -> scipy.sparse.csr_matrix:
    idx, val = indices[rows].astype(np.int64), values[rows].astype(np.float64)
    n, k = idx.shape
    return scipy.sparse.csr_matrix(
        (val.ravel(), idx.ravel(), np.arange(0, n * k + 1, k)), shape=(n, m)
    )


def correlation(z: scipy.sparse.csr_matrix, kappa: NDArray) -> NDArray[np.float64]:
    """Pearson correlation of every column of z with every column of kappa, (m, k)."""
    n = z.shape[0]
    mean_z = np.asarray(z.mean(0)).ravel()
    std_z = np.sqrt(np.asarray(z.multiply(z).mean(0)).ravel() - mean_z**2)
    mean_k, std_k = kappa.mean(0), kappa.std(0)
    cov = (z.T @ kappa) / n - np.outer(mean_z, mean_k)
    with np.errstate(invalid="ignore", divide="ignore"):
        return cov / np.outer(std_z, std_k)


def containment_matrix(
    z: scipy.sparse.csr_matrix, kappa: NDArray, min_active: int
) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    """P(κ_j > 0 | z_l > 0), (m, k), NaN for latents active on < `min_active` nuclei."""
    active = z.copy()
    active.data = (active.data > 0).astype(np.float64)
    active.eliminate_zeros()
    counts = active.T @ (kappa > 0).astype(np.float64)
    n_active = np.asarray(active.sum(0)).ravel().astype(np.int64)
    with np.errstate(invalid="ignore", divide="ignore"):
        share = counts / n_active[:, None]
    share[n_active < min_active] = np.nan
    return share, n_active


def match_concepts(
    seed: int,
    concepts: pd.DataFrame,
    cosine: NDArray,
    corr: NDArray,
    contained: NDArray,
    z: scipy.sparse.csr_matrix,
    phi_concepts: NDArray,
    importance: pd.DataFrame,
    config: DictConfig,
) -> list[dict]:
    logit_weights = importance["logit_weight"].to_numpy()
    rows = []
    for c in concepts.itertuples(index=False):
        j = c.concept
        best_cos, best_corr = (
            int(np.nanargmax(cosine[:, j])),
            int(np.nanargmax(corr[:, j])),
        )
        group = np.flatnonzero(contained[:, j] >= config.containment)
        group = group[np.argsort(importance["rank"].to_numpy()[group])]
        group_corr = np.nan
        if len(group):
            phi_group = z[:, group] @ logit_weights[group]
            group_corr = float(np.corrcoef(phi_group, phi_concepts[:, j])[0, 1])
        if (
            cosine[best_cos, j] > config.match_cosine
            or corr[best_corr, j] > config.match_correlation
        ):
            category = "match"
        elif len(group):
            category = "split"
        else:
            category = "none"
        rows.append(
            {
                "model": f"topk_m{config.main.num_latents}_k{config.main.k}_seed{seed}",
                "seed": seed,
                "letter": c.letter,
                "sae_index": j,
                "stable_k16": c.stable,
                "k16_share_abs_phi": c.share_abs_phi,
                "best_cosine_latent": best_cos,
                "best_cosine": float(cosine[best_cos, j]),
                "best_cosine_latent_correlation": float(corr[best_cos, j]),
                "best_correlation_latent": best_corr,
                "best_correlation": float(corr[best_corr, j]),
                "best_correlation_latent_cosine": float(cosine[best_corr, j]),
                "n_contained": len(group),
                "contained_latents_by_importance": ";".join(map(str, group[:10])),
                "contained_share_abs_phi": float(
                    importance["share_abs_phi"].to_numpy()[group].sum()
                ),
                "contained_summed_phi_correlation": group_corr,
                "category": category,
            }
        )
    return rows


def match_latents(
    seed: int,
    concepts: pd.DataFrame,
    cosine: NDArray,
    corr: NDArray,
    contained: NDArray,
    n_active: NDArray,
    importance: pd.DataFrame,
    config: DictConfig,
) -> list[dict]:
    letters = concepts.set_index("concept")["letter"]
    top = importance.nsmallest(config.top_latents, "rank")
    rows = []
    for latent in top.itertuples(index=False):
        l = latent.latent
        j_cos, j_corr = int(np.nanargmax(cosine[l])), int(np.nanargmax(corr[l]))
        has_containment = np.isfinite(contained[l]).any()
        j_cont = int(np.nanargmax(contained[l])) if has_containment else -1
        rows.append(
            {
                "model": f"topk_m{config.main.num_latents}_k{config.main.k}_seed{seed}",
                "seed": seed,
                "rank": latent.rank,
                "latent": l,
                "share_abs_phi": latent.share_abs_phi,
                "frequency": latent.frequency,
                "logit_weight": latent.logit_weight,
                "best_cosine_letter": letters[j_cos],
                "best_cosine_sae_index": j_cos,
                "best_cosine": float(cosine[l, j_cos]),
                "best_correlation_letter": letters[j_corr],
                "best_correlation_sae_index": j_corr,
                "best_correlation": float(corr[l, j_corr]),
                "max_containment_letter": letters[j_cont] if has_containment else "",
                "max_containment": float(contained[l, j_cont])
                if has_containment
                else np.nan,
                "active_subsample": int(n_active[l]),
                "match": bool(
                    cosine[l, j_cos] > config.match_cosine
                    or corr[l, j_corr] > config.match_correlation
                ),
                "new_pattern": bool(
                    cosine[l, j_cos] < config.new_cosine
                    and corr[l, j_corr] < config.new_correlation
                ),
            }
        )
    return rows


def latent_morphometry(
    codes: NDArray,
    names: list[str],
    morphometry: pd.DataFrame,
    slide: NDArray,
    measurements: list[str],
    config: DictConfig,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """`xai.morphometry.concept_morphometry.analyse` for latents; OD only where measured."""
    m = config.morphometry
    rng = np.random.default_rng(config.seed)
    n_slides = int(slide.max()) + 1
    random = (
        morphometry["od_random_sample"].to_numpy()
        if "od_random_sample" in morphometry
        else None
    )
    curves, spearman, medians = [], [], []
    for j, name in enumerate(names):
        kappa = np.asarray(codes[:, j], dtype=np.float64)
        active = kappa > 0
        edges = np.quantile(kappa[active], np.linspace(0, 1, m.n_bins + 1)[1:-1])
        bins = np.searchsorted(edges, kappa, side="right")
        top = np.argpartition(-kappa, m.top_n)[: m.top_n]
        top = top[kappa[top] > 0]
        for column in measurements:
            values = morphometry[column].to_numpy(dtype=np.float64)
            od = MEASUREMENTS[column]
            population = random if od else np.ones(len(kappa), dtype=bool)
            on, off = active & population, ~active & population
            top_measured = top[population[top]]
            assert np.isfinite(values[top_measured]).all(), (name, column)
            rows = [
                summary_row("inactive", kappa[off], values[off]),
                *bin_curve(kappa[on], values[on], bins[on], m.n_bins),
            ]
            if len(top_measured):
                rows.append(
                    summary_row("top", kappa[top_measured], values[top_measured])
                )
            else:
                rows.append(
                    {
                        "bin": "top",
                        "n": 0,
                        "median": np.nan,
                        "q25": np.nan,
                        "q75": np.nan,
                    }
                )
            # OD of the top point: the random-sample members of the top nuclei only
            rows[-1]["reliable"] = not od or len(top_measured) >= m.min_od_top_n
            curves += [{"latent": name, "measurement": column, **r} for r in rows]
            spearman.append(
                {
                    "latent": name,
                    "measurement": column,
                    "population": "random sample" if od else "all",
                    **spearman_ci(
                        kappa[on], values[on], slide[on], n_slides, m.n_bootstrap, rng
                    ),
                }
            )
            medians.append(
                {
                    "latent": name,
                    "measurement": column,
                    "frequency": float(active.mean()),
                    "median_active": float(np.median(values[on])),
                    "median_inactive": float(np.median(values[off])),
                    "median_all": float(np.median(values[population])),
                }
            )
    return pd.DataFrame(curves), pd.DataFrame(spearman), pd.DataFrame(medians)


def morphometry_split(
    config: DictConfig, split: str, columns: list[str]
) -> tuple[pd.DataFrame, NDArray]:
    slides = pd.read_parquet(config.slides)
    slides = slides[slides["split"] == split].sort_values("offset")
    path = Path(config.morphometry.features_dir) / f"morphometry_{split}.parquet"
    morphometry = pd.read_parquet(path, columns=columns)
    slide = np.repeat(np.arange(len(slides)), slides["n_nuclei"].to_numpy())
    assert len(morphometry) == len(slide)
    return morphometry, slide


def dense_columns(indices: NDArray, values: NDArray, latents: list[int]) -> NDArray:
    out = np.zeros((len(indices), len(latents)), dtype=np.float32)
    for j, latent in enumerate(latents):
        rows, slots = np.nonzero(indices == latent)
        out[rows, j] = values[rows, slots]
    return out


# --------------------------------------------------------------------------
# Inputs
# --------------------------------------------------------------------------


class AnalysedSae(NamedTuple):
    """The k = 16 SAE: every seed's directions, the analysed seed's codes and concepts."""

    directions: dict[int, NDArray[np.float64]]  # unit rows, per seed
    decoder: NDArray[np.float64]
    logit_weights: NDArray[np.float64]
    codes: NDArray  # (test nuclei, concepts)
    mean_abs_phi: NDArray[np.float64]
    concepts: pd.DataFrame  # concept, letter, stable, share_abs_phi, frequency
    share_deviation: float  # of share_abs_phi from the review key


def load_analysed_sae(config: DictConfig, head: LinearHead) -> AnalysedSae:
    models = {s: load_autoencoder(p)[0] for s, p in config.reference_models.items()}
    decoder = models[config.reference_seed].decoder_weight.detach().double().numpy()
    logit_weights = concept_logit_weights(decoder, head)
    codes = np.load(config.reference_codes, mmap_mode="r")
    assert codes.shape[1] == len(decoder) == 16
    mean_abs_phi = np.abs(logit_weights) * np.asarray(codes.mean(0, dtype=np.float64))

    key = pd.read_csv(config.deck_key).sort_values("concept", ignore_index=True)
    assert key["concept"].tolist() == list(range(16))
    stable = key["concept"].isin(list(config.stable_concepts))
    assert (key.loc[stable, "stability"] == "stable").all()
    concepts = pd.DataFrame(
        {
            "concept": key["concept"].astype(int),
            "letter": key["letter"].astype(str),
            "stable": stable,
            "share_abs_phi": mean_abs_phi / mean_abs_phi.sum(),
            "frequency": np.asarray((codes > 0).mean(0)),
        }
    )
    deviation = float(np.abs(concepts["share_abs_phi"] - key["share_abs_phi"]).max())
    print(f"k = 16 |φ| shares vs. the review key: max deviation {deviation:.2e}")
    assert deviation < 1e-6
    return AnalysedSae(
        {s: unit_rows(model.decoder_weight) for s, model in models.items()},
        decoder,
        logit_weights,
        codes,
        mean_abs_phi,
        concepts,
        deviation,
    )


def topk_name(sae: DictConfig, seed: int) -> str:
    return f"topk_m{sae.num_latents}_k{sae.k}_seed{seed}"


def load_topk_seeds(config: DictConfig, sae: DictConfig) -> dict[int, TopKAutoencoder]:
    models = Path(config.topk_dir) / "models"
    return {s: load_topk(str(models / f"{topk_name(sae, s)}.pt"))[0] for s in sae.seeds}


# --------------------------------------------------------------------------
# Undercomplete TopK (m = 16, K = 4)
# --------------------------------------------------------------------------


def undercomplete_matching(
    config: DictConfig, analysed: AnalysedSae, directions: dict[int, NDArray]
) -> pd.DataFrame:
    """The latent of every TopK seed matched to each concept of every k = 16 seed."""
    letters = analysed.concepts["letter"]
    rows = []
    for b, reference in analysed.directions.items():
        analysed_seed = b == config.reference_seed
        for a, dirs in directions.items():
            match, cosine = matched_cosines(reference, dirs)
            rows += [
                {
                    "k16_seed": b,
                    "k16_concept": j,
                    "letter": letters[j] if analysed_seed else "",
                    "stable_k16": analysed_seed and j in config.stable_concepts,
                    "m16_seed": a,
                    "m16_latent": int(match[j]),
                    "cosine": float(cosine[j]),
                }
                for j in range(len(reference))
            ]
    return pd.DataFrame(rows)


def stable_concept_matches(matching: pd.DataFrame) -> pd.DataFrame:
    """The decision table: the analysed seed's stable concepts against every TopK seed."""
    table = matching[matching["stable_k16"]].pivot(
        index=["letter", "k16_concept"],
        columns="m16_seed",
        values=["cosine", "m16_latent"],
    )
    table.columns = [f"{v}_m16_seed{seed}" for v, seed in table.columns]
    latents = table.filter(like="m16_latent_").columns
    table[latents] = table[latents].astype(int)
    cosines = table.filter(like="cosine_")
    table["cosine_mean"], table["cosine_min"] = (
        cosines.mean(axis=1),
        cosines.min(axis=1),
    )
    table = table.reset_index().rename(columns={"k16_concept": "sae_index"})
    return table.sort_values("letter")


def undercomplete_stability(
    config: DictConfig, analysed: AnalysedSae, directions: dict[int, NDArray]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The stability of both SAEs' latents over seeds, and the stable latents per seed."""
    thresholds = list(config.stability_thresholds)
    table = pd.concat(
        [
            cross_seed_stability(directions, thresholds, "topk_m16_k4"),
            cross_seed_stability(analysed.directions, thresholds, "sae_l1_k16"),
        ],
        ignore_index=True,
    )
    own = table[
        (table["model"] == "sae_l1_k16") & (table["seed"] == config.reference_seed)
    ]
    stable = own.loc[own["stable_0.8"], "latent"]
    assert sorted(stable) == sorted(config.stable_concepts)
    columns = [f"stable_{t:g}" for t in thresholds]
    return table, table.groupby(["model", "seed"])[columns].sum()


def undercomplete_shares(
    analysed: AnalysedSae,
    models: dict[int, TopKAutoencoder],
    directions: dict[int, NDArray],
    h: NDArray,
    head: LinearHead,
    reference_seed: int,
) -> pd.DataFrame:
    """Contribution share, weight and frequency of each concept and its matched latents."""
    rows = []
    for a, model in models.items():
        weights = concept_logit_weights(
            model.decoder_weight.detach().double().numpy(), head
        )
        latents = sparse_importance(*encode_topk(model, h), weights)
        match, cosine = matched_cosines(
            analysed.directions[reference_seed], directions[a]
        )
        for c in analysed.concepts.itertuples():
            latent = latents.loc[int(match[c.concept])]
            rows.append(
                {
                    "m16_seed": a,
                    "letter": c.letter,
                    "sae_index": c.concept,
                    "stable_k16": c.stable,
                    "k16_share_abs_phi": c.share_abs_phi,
                    "k16_logit_weight": float(analysed.logit_weights[c.concept]),
                    "m16_latent": int(match[c.concept]),
                    "cosine": float(cosine[c.concept]),
                    "m16_share_abs_phi": float(latent["share_abs_phi"]),
                    "m16_logit_weight": float(latent["logit_weight"]),
                    "m16_frequency": float(latent["frequency"]),
                    "k16_frequency": c.frequency,
                }
            )
    return pd.DataFrame(rows)


def compare_undercomplete(
    config: DictConfig, analysed: AnalysedSae, h: NDArray, head: LinearHead, out: Path
) -> pd.DataFrame:
    """Writes the `undercomplete_*.csv` tables; returns the stable latents per seed."""
    models = load_topk_seeds(config, config.undercomplete)
    directions = {s: unit_rows(model.w_dec) for s, model in models.items()}
    matching = undercomplete_matching(config, analysed, directions)
    stable = stable_concept_matches(matching)
    stability, stable_counts = undercomplete_stability(config, analysed, directions)
    shares = undercomplete_shares(
        analysed, models, directions, h, head, config.reference_seed
    )
    for name, table in {
        "matching": matching,
        "stable_eight": stable,
        "stability": stability,
        "shares": shares,
    }.items():
        table.to_csv(out / f"undercomplete_{name}.csv", index=False)
    print(stable.round(3).to_string(index=False))
    print(stable_counts.to_string())
    return stable_counts


# --------------------------------------------------------------------------
# Overcomplete TopK
# --------------------------------------------------------------------------


class SparseCodes(NamedTuple):
    """A TopK seed with its test codes and most important latents."""

    model: TopKAutoencoder
    indices: NDArray
    values: NDArray
    top_latents: list[int]


def compare_overcomplete(
    config: DictConfig, analysed: AnalysedSae, head: LinearHead, out: Path
) -> dict[int, SparseCodes]:
    """Writes the importance, concentration and matching tables of the main configuration."""
    rng = np.random.default_rng(config.seed)
    n = len(analysed.codes)
    sub = np.sort(rng.choice(n, config.subsample, replace=False))
    kappa = np.asarray(analysed.codes[sub], dtype=np.float64)
    phi = kappa * analysed.logit_weights
    concepts = analysed.concepts

    codes, importance, matching, matching_latents = {}, [], [], []
    concentrations = [
        {
            "model": f"sae_l1_k16_seed{config.reference_seed}",
            **concentration(analysed.mean_abs_phi),
        }
    ]
    for s, model in load_topk_seeds(config, config.main).items():
        name = topk_name(config.main, s)
        folder = Path(config.topk_dir) / "codes" / name
        indices = np.load(folder / "codes_test_indices.npy", mmap_mode="r")
        values = np.load(folder / "codes_test_values.npy", mmap_mode="r")
        assert len(indices) == n
        decoder = model.decoder_weight.detach().double().numpy()
        latents = sparse_importance(
            np.asarray(indices),
            np.asarray(values),
            concept_logit_weights(decoder, head),
        )
        importance.append(latents.assign(model=name, seed=s))
        concentrations.append(
            {"model": name, **concentration(latents["mean_abs_phi"].to_numpy())}
        )
        top = latents.nsmallest(config.top_latents, "rank")["latent"].tolist()
        codes[s] = SparseCodes(model, indices, values, top)

        z = subsample_matrix(indices, values, sub, config.main.num_latents)
        cosine = cosine_similarity(decoder, analysed.decoder)
        corr = correlation(z, kappa)
        contained, n_active = containment_matrix(z, kappa, config.min_active)
        matching += match_concepts(
            s, concepts, cosine, corr, contained, z, phi, latents, config
        )
        matching_latents += match_latents(
            s, concepts, cosine, corr, contained, n_active, latents, config
        )

    pd.concat(importance, ignore_index=True).to_csv(out / "importance.csv", index=False)
    pd.DataFrame(concentrations).to_csv(out / "concentration.csv", index=False)
    pd.DataFrame(matching).to_csv(out / "matching.csv", index=False)
    pd.DataFrame(matching_latents).to_csv(out / "matching_latents.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(pd.DataFrame(concentrations).to_string(index=False))
        print(pd.DataFrame(matching)[MATCHING_SUMMARY].to_string(index=False))
        print(pd.DataFrame(matching_latents)[LATENT_SUMMARY].to_string(index=False))
    return codes


# --------------------------------------------------------------------------
# Morphometry of the top latents
# --------------------------------------------------------------------------


def spearman_consistency(both: pd.DataFrame) -> dict:
    """Agreement of the test and validation correlations."""
    test, validation = both["rho_test"], both["rho_validation"]
    difference, large = (test - validation).abs(), test.abs() >= 0.1
    return {
        "n_pairs": len(both),
        "max_abs_diff": float(difference.max()),
        "median_abs_diff": float(difference.median()),
        "sign_agreement_large": float(
            (np.sign(test[large]) == np.sign(validation[large])).mean()
        ),
    }


def compare_morphometry(
    config: DictConfig, codes: dict[int, SparseCodes], out: Path
) -> None:
    """Writes the activation curves and correlations of the top latents, per seed."""
    morph, slide = morphometry_split(
        config, "test", [*MEASUREMENTS, "od_random_sample"]
    )
    od = [c for c, is_od in MEASUREMENTS.items() if is_od]
    polygon = [c for c, is_od in MEASUREMENTS.items() if not is_od]
    if config.morphometry.validation:
        validation = load_activations(config.activations_dir, "validation")
        val_morph, val_slide = morphometry_split(config, "validation", polygon)
    consistency = {}
    for s, seed in codes.items():
        name = topk_name(config.main, s)
        folder = out / "morphometry" / name
        folder.mkdir(parents=True)
        latents, names = seed.top_latents, [f"L{i}" for i in seed.top_latents]
        active = dense_columns(
            np.asarray(seed.indices), np.asarray(seed.values), latents
        )
        curves, spearman, medians = latent_morphometry(
            active, names, morph, slide, list(MEASUREMENTS), config
        )
        top = curves[(curves["bin"] == "top") & curves["measurement"].isin(od)]
        top = top[["latent", "measurement", "n", "reliable"]]
        for file, table in {
            "activation_curves": curves,
            "od_top_n": top,
            "spearman": spearman,
            "medians": medians,
        }.items():
            table.to_csv(folder / f"{file}.csv", index=False)
        n_top = top.drop_duplicates("latent").set_index("latent")["n"].to_dict()
        print(name, "OD top n:", n_top)
        if not config.morphometry.validation:
            continue
        active = dense_columns(*encode_topk(seed.model, validation.h), latents)
        curves, val_spearman, _ = latent_morphometry(
            active, names, val_morph, val_slide, polygon, config
        )
        curves.to_csv(folder / "activation_curves_validation.csv", index=False)
        both = spearman.merge(
            val_spearman,
            on=["latent", "measurement"],
            suffixes=("_test", "_validation"),
        )
        both.to_csv(folder / "spearman_test_vs_validation.csv", index=False)
        consistency[name] = spearman_consistency(both)
    (out / "morphometry" / "validation_consistency.json").write_text(
        json.dumps(consistency, indent=2)
    )
    print(json.dumps(consistency, indent=2))


def compare(config: DictConfig, out: Path) -> pd.DataFrame:
    """Writes the tables to `out`; returns the number of stable latents per seed."""
    head = LinearHead.from_npz(str(Path(config.activations_dir) / "head.npz"))
    test = load_activations(config.activations_dir, "test")
    analysed = load_analysed_sae(config, head)
    assert len(analysed.codes) == len(test)
    stable_counts = compare_undercomplete(config, analysed, test.h, head, out)
    codes = compare_overcomplete(config, analysed, head, out)
    compare_morphometry(config, codes, out)

    concepts = analysed.concepts
    summary = {
        "k16_share_deviation_from_key": analysed.share_deviation,
        "stable_letters": sorted(concepts.loc[concepts["stable"], "letter"]),
        "stable_counts": {
            f"{model}/seed{seed}": row.to_dict()
            for (model, seed), row in stable_counts.iterrows()
        },
    }
    (out / "comparison_summary.json").write_text(
        json.dumps(summary, indent=2, default=int)
    )
    return stable_counts


@with_cli_args(["+xai=topk/compare_topk_concepts"])
@hydra.main(config_path="../../configs", config_name="xai", version_base=None)
@autolog(
    log_config=False, log_stream=False
)  # attached to the TopK run: keep its configs/ and console.log
def main(config: DictConfig, logger: MLFlowLogger) -> None:
    tag_run(config, logger, prefix="comparison_")
    for key, value in setup_precision(config.matmul_precision).items():
        logger.experiment.set_tag(logger.run_id, key, value)
    torch.set_num_threads(config.num_threads)
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "compare_topk_concepts_config.yaml"
        path.write_text(OmegaConf.to_yaml(config, resolve=True))
        logger.log_artifact(str(path), "configs_comparison")
    with TemporaryDirectory() as tmp:
        stable_counts = compare(config, Path(tmp))
        logger.log_artifacts(tmp, "comparison")
    for (model, seed), row in stable_counts.iterrows():
        logger.log_metrics(
            {f"comparison/{model}/seed{seed}/{k}": float(v) for k, v in row.items()}
        )


if __name__ == "__main__":
    main()
