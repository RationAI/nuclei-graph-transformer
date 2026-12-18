"""Tissue context of the concepts' nuclei, controlled for the shape of the nuclei.

Matches each of the `top_n` most activated nuclei of a concept to the most similar inactive
nucleus of the same slide, by morphometry (`match_features`) or by the model's shape input (PCA of
the standardized descriptor). Compares the tissue context of the two sets, with intervals from a
bootstrap over the slides of the top nuclei.

Logs `context_shape_matched.csv`, the balance of the matching (`*_balance.csv`) and the PCA
summary (`*_pca.json`).

    python -m xai.morphometry.concept_shape_matched
"""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import hydra
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from numpy.typing import NDArray
from omegaconf import DictConfig
from rationai.mlkit import autolog, with_cli_args
from rationai.mlkit.lightning.loggers import MLFlowLogger
from scipy.spatial import cKDTree

from nuclei_graph.data.datasets.nuclei_features import NucleiFeatureExtractor
from xai.common import concept_letters, ids_checksum, tag_run


OUTCOMES = {  # name -> (unit, kind)
    "stroma": ("%", "share"),
    "epithelium": ("%", "share"),  # benign and cancerous
    "knn8_mean_dist_um": ("um", "median"),
    "boundary_dist_um": (
        "um",
        "median",
    ),  # positive in stroma, negative inside epithelium
}


def statistic(values: NDArray, kind: str) -> float:
    values = values[np.isfinite(values)]
    return float(100 * values.mean() if kind == "share" else np.median(values))


def slide_inputs(slide: dict, efd_order: int) -> NDArray[np.float32]:
    """The model's 67-d shape input of all of the slide's nuclei, in index order."""
    nuclei = pd.read_parquet(
        slide["slide_nuclei_path"], columns=["id", "polygon"]
    ).sort_values("id")
    assert ids_checksum(nuclei["id"].to_numpy()) == slide["ids_crc32"], slide[
        "slide_id"
    ]
    polygons = np.array(nuclei["polygon"].tolist(), dtype=np.float32).reshape(
        len(nuclei), -1, 2
    )
    extractor = NucleiFeatureExtractor()
    extractor.efd_order = efd_order
    return extractor.get_efd_features(
        polygons, float(slide["mpp_x"]), float(slide["mpp_y"])
    )


def fit_sample(
    slide: dict, settings: DictConfig, seed: int
) -> tuple[NDArray[np.int64], NDArray[np.float32]]:
    """A random sample of the slide's nuclei: global rows and their 67-d inputs."""
    rng = np.random.default_rng([seed, int(slide["offset"])])
    inputs = slide_inputs(slide, settings.efd_order)
    local = np.sort(
        rng.choice(
            len(inputs), size=min(len(inputs), settings.fit_per_slide), replace=False
        )
    )
    return local + int(slide["offset"]), inputs[local]


def match_slide(
    slide: dict,
    tops: dict[str, NDArray],
    inactive: dict[str, NDArray],
    mean: NDArray,
    scale: NDArray,
    keep: NDArray,
    components: NDArray,
    extra: dict[str, NDArray],
    efd_order: int,
) -> dict:
    """Model-input matches (global rows) of the slide's top nuclei per concept.

    Also the standardised inputs of the top, the matched and the `extra` (morphometry-matched) rows.
    """
    inputs = (slide_inputs(slide, efd_order)[:, keep] - mean) / scale
    projected = inputs @ components
    offset = int(slide["offset"])
    matched, needed = {}, set()
    for letter, top in tops.items():
        pool = np.flatnonzero(inactive[letter])
        needed.update(top.tolist(), extra[letter].tolist())
        if len(pool) == 0:
            matched[letter] = np.full(len(top), -1)
            continue
        _, k = cKDTree(projected[pool]).query(projected[top - offset])
        matched[letter] = pool[k] + offset
        needed.update(matched[letter].tolist())
    rows = np.array(sorted(needed), dtype=np.int64)
    return {
        "matched": matched,
        "rows": rows,
        "inputs": inputs[rows - offset].astype(np.float32),
    }


def bootstrap(
    top_values: NDArray,
    matched_values: NDArray,
    slide: NDArray,
    inactive_value: float,
    kind: str,
    n_bootstrap: int,
    rng: np.random.Generator,
) -> dict:
    slides, pair_slide = np.unique(slide, return_inverse=True)
    members = [np.flatnonzero(pair_slide == i) for i in range(len(slides))]
    diff_matched, diff_inactive = [], []
    for _ in range(n_bootstrap):
        rows = np.concatenate(
            [members[i] for i in rng.integers(0, len(slides), len(slides))]
        )
        top_stat = statistic(top_values[rows], kind)
        diff_matched.append(top_stat - statistic(matched_values[rows], kind))
        diff_inactive.append(top_stat - inactive_value)
    return {
        "ci_low_matched": np.percentile(diff_matched, 2.5),
        "ci_high_matched": np.percentile(diff_matched, 97.5),
        "ci_low_inactive": np.percentile(diff_inactive, 2.5),
        "ci_high_inactive": np.percentile(diff_inactive, 97.5),
    }


def smd(a: NDArray, b: NDArray) -> NDArray:
    return (a.mean(axis=0) - b.mean(axis=0)) / np.sqrt(
        (a.var(axis=0) + b.var(axis=0)) / 2
    )


def morphometry_match(
    z: NDArray, top: NDArray, inactive: NDArray, slides: pd.DataFrame, slide: NDArray
) -> NDArray[np.int64]:
    """Nearest inactive nucleus on the standardised morphometric features.

    Of the same slide, otherwise (no inactive nucleus there) of all inactive nuclei.
    """
    matched = np.full(len(top), -1, dtype=np.int64)
    for s in np.unique(slide[top]):
        rows = np.flatnonzero(slide[top] == s)
        lo = int(slides.loc[s, "offset"])
        pool = lo + np.flatnonzero(inactive[lo : lo + int(slides.loc[s, "n_nuclei"])])
        if len(pool):
            _, k = cKDTree(z[pool]).query(z[top[rows]])
            matched[rows] = pool[k]
    if (matched < 0).any():
        pool = np.flatnonzero(inactive)
        _, k = cKDTree(z[pool]).query(z[top[matched < 0]])
        matched[matched < 0] = pool[k]
    return matched


def compute(config: DictConfig, out: Path) -> None:
    morphometry_dir = Path(config.morphometry_dir)
    concepts = {letter: j for j, letter in concept_letters(config.deck_key)}
    letters = list(config.concepts)
    match_features = list(config.match_features)
    settings = config.model_input
    codes = np.load(Path(config.concept_dir) / "codes_test.npy", mmap_mode="r")
    morphometry = pd.read_parquet(
        morphometry_dir / "morphometry_test.parquet", columns=match_features
    )
    context = pd.read_parquet(
        morphometry_dir / "context_test.parquet",
        columns=["compartment", "knn8_mean_dist_um", "boundary_dist_um"],
    )
    slides = pd.read_parquet(config.slides)
    slides = (
        slides[slides["split"] == "test"].sort_values("offset").reset_index(drop=True)
    )
    slide = np.repeat(np.arange(len(slides)), slides["n_nuclei"].to_numpy())
    assert len(codes) == len(morphometry) == len(context) == len(slide)

    features = morphometry.to_numpy(dtype=np.float64)
    z = (features - features.mean(axis=0)) / features.std(axis=0)
    outcomes = {
        "stroma": (context["compartment"].to_numpy() == 1).astype(np.float64),
        "epithelium": (context["compartment"].to_numpy() >= 2).astype(np.float64),
        "knn8_mean_dist_um": context["knn8_mean_dist_um"].to_numpy(dtype=np.float64),
        "boundary_dist_um": context["boundary_dist_um"].to_numpy(dtype=np.float64),
    }
    kappa = {
        letter: np.asarray(codes[:, concepts[letter]], dtype=np.float64)
        for letter in letters
    }
    tops = {}
    for letter in letters:
        top = np.argpartition(-kappa[letter], config.top_n)[: config.top_n]
        tops[letter] = np.sort(top[kappa[letter][top] > 0])

    # 1. morphometry match
    matched = {
        "morphometry": {
            letter: morphometry_match(
                z, tops[letter], kappa[letter] == 0, slides, slide
            )
            for letter in letters
        }
    }

    # 2. model-input match: standardisation and PCA on a random sample, then per slide
    records = slides.to_dict("records")
    fitted = Parallel(n_jobs=config.num_jobs)(
        delayed(fit_sample)(s, settings, config.seed) for s in records
    )
    sample_rows = np.concatenate([rows for rows, _ in fitted])
    sample = np.concatenate([inputs for _, inputs in fitted])
    keep = sample.std(axis=0) > 1e-6
    mean, scale = sample[:, keep].mean(axis=0), sample[:, keep].std(axis=0)
    _, singular, vt = np.linalg.svd(
        (sample[:, keep] - mean) / scale, full_matrices=False
    )
    explained = singular**2 / (singular**2).sum()
    n_components = int(np.searchsorted(np.cumsum(explained), settings.pca_variance) + 1)
    components = vt[:n_components].T
    pca = {
        "n_inputs": int(keep.size),
        "n_constant_inputs": int((~keep).sum()),
        "n_fit": len(sample),
        "n_components": n_components,
        "explained_variance": float(np.cumsum(explained)[n_components - 1]),
    }

    jobs = []
    for s in np.unique(np.concatenate([slide[t] for t in tops.values()])):
        lo, hi = (
            int(slides.loc[s, "offset"]),
            int(slides.loc[s, "offset"] + slides.loc[s, "n_nuclei"]),
        )
        in_slide = {
            letter: tops[letter][slide[tops[letter]] == s] for letter in letters
        }
        in_slide = {letter: t for letter, t in in_slide.items() if len(t)}
        extra = {
            letter: matched["morphometry"][letter][slide[tops[letter]] == s]
            for letter in in_slide
        }
        extra = {
            letter: e[(e >= lo) & (e < hi)] for letter, e in extra.items()
        }  # in this slide
        jobs.append(
            (
                records[s],
                in_slide,
                {letter: kappa[letter][lo:hi] == 0 for letter in in_slide},
                extra,
            )
        )
    results = Parallel(n_jobs=config.num_jobs, verbose=2)(
        delayed(match_slide)(
            s, t, i, mean, scale, keep, components, e, settings.efd_order
        )
        for s, t, i, e in jobs
    )
    matched["model_input"] = {
        letter: np.full(len(tops[letter]), -1, dtype=np.int64) for letter in letters
    }
    for (record, in_slide, _, _), r in zip(jobs, results, strict=True):
        s = slide[int(record["offset"])]
        for letter in in_slide:
            matched["model_input"][letter][slide[tops[letter]] == s] = r["matched"][
                letter
            ]
    input_rows = np.concatenate([r["rows"] for r in results])
    input_values = np.concatenate([r["inputs"] for r in results])
    input_of = {row: i for i, row in enumerate(input_rows.tolist())}

    # slides without an inactive nucleus: the nearest inactive nucleus of the random sample
    standardised_sample = ((sample[:, keep] - mean) / scale).astype(np.float32)
    for letter in letters:
        missing = matched["model_input"][letter] < 0
        if missing.any():
            pool = np.flatnonzero(kappa[letter][sample_rows] == 0)
            top_inputs = input_values[
                [input_of[r] for r in tops[letter][missing].tolist()]
            ]
            _, k = cKDTree(standardised_sample[pool] @ components).query(
                top_inputs @ components
            )
            matched["model_input"][letter][missing] = sample_rows[pool[k]]
            for row, value in zip(
                sample_rows[pool[k]].tolist(), standardised_sample[pool[k]], strict=True
            ):
                if row not in input_of:
                    input_of[row] = len(input_values)
                    input_values = np.vstack([input_values, value[None]])

    # inputs of morphometry matches from other slides (global fallback)
    elsewhere = sorted(
        {
            r
            for m in matched["morphometry"].values()
            for r in m.tolist()
            if r not in input_of
        }
    )
    for s in np.unique(slide[elsewhere]) if elsewhere else []:
        lo = int(slides.loc[s, "offset"])
        local = np.array([r for r in elsewhere if slide[r] == s]) - lo
        values = (
            (slide_inputs(records[s], settings.efd_order)[local][:, keep] - mean)
            / scale
        ).astype(np.float32)
        for row, value in zip((local + lo).tolist(), values, strict=True):
            input_of[row] = len(input_values)
            input_values = np.vstack([input_values, value[None]])

    rng = np.random.default_rng(config.seed)
    rows, balance = [], []
    for letter in letters:
        top, inactive = tops[letter], kappa[letter] == 0
        for match_on, pairs in matched.items():
            ok = pairs[letter] >= 0
            t, m = top[ok], pairs[letter][ok]
            inputs_top = input_values[[input_of[r] for r in t.tolist()]]
            inputs_matched = input_values[[input_of[r] for r in m.tolist()]]
            balance.append(
                {
                    "concept": letter,
                    "match_on": match_on,
                    "n_unmatched": int((~ok).sum()),
                    "same_slide_share": float(
                        (slide[pairs[letter][ok]] == slide[t]).mean()
                    ),
                    **{
                        f"smd_{name}": float(smd(features[t, k], features[m, k]))
                        for k, name in enumerate(match_features)
                    },
                    **{
                        f"smd_{name}_vs_all_inactive": float(
                            smd(features[t, k], features[inactive, k])
                        )
                        for k, name in enumerate(match_features)
                    },
                    "max_abs_smd_model_inputs": float(
                        np.abs(smd(inputs_top, inputs_matched)).max()
                    ),
                }
            )
            for name, (unit, kind) in OUTCOMES.items():
                values = outcomes[name]
                top_stat, matched_stat = (
                    statistic(values[t], kind),
                    statistic(values[m], kind),
                )
                inactive_stat = statistic(values[inactive], kind)
                rows.append(
                    {
                        "concept": letter,
                        "match_on": match_on,
                        "outcome": name,
                        "unit": unit,
                        "n_top": len(t),
                        "n_slides": int(np.unique(slide[t]).size),
                        "unique_controls": int(np.unique(m).size),
                        "top": top_stat,
                        "matched": matched_stat,
                        "inactive": inactive_stat,
                        "diff_matched": top_stat - matched_stat,
                        "diff_inactive": top_stat - inactive_stat,
                        **bootstrap(
                            values[t],
                            values[m],
                            slide[t],
                            inactive_stat,
                            kind,
                            config.n_bootstrap,
                            rng,
                        ),
                    }
                )
    table = pd.DataFrame(rows)
    table.to_csv(out / "context_shape_matched.csv", index=False)
    pd.DataFrame(balance).to_csv(out / "context_shape_matched_balance.csv", index=False)
    (out / "context_shape_matched_pca.json").write_text(json.dumps(pca, indent=2))


@with_cli_args(["+xai=morphometry/concept_shape_matched"])
@hydra.main(config_path="../../configs", config_name="xai", version_base=None)
@autolog
def main(config: DictConfig, logger: MLFlowLogger) -> None:
    tag_run(config, logger)
    with TemporaryDirectory() as tmp:
        compute(config, Path(tmp))
        logger.log_artifacts(tmp)


if __name__ == "__main__":
    main()
