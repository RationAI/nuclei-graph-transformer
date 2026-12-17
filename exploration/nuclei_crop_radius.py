"""Physical size of the neighbourhood that a nucleus sees in a training crop.

For random nuclei of random slides, measures the distance to the k-th nearest nucleus in µm,
for k = the smallest and the largest crop size. This is a lower bound on the extent of a crop:
crops grow along the Delaunay graph, so they reach further than a ball of k nuclei.

    python -m exploration.nuclei_crop_radius
"""

import hydra
import numpy as np
import pandas as pd
from mlflow.artifacts import download_artifacts
from omegaconf import DictConfig
from rationai.mlkit import with_cli_args
from scipy.spatial import cKDTree


def get_centroids_um(nuclei: pd.DataFrame, mpp_x: float, mpp_y: float) -> np.ndarray:
    """Nuclei centroids in µm."""
    mpps = np.array([mpp_x, mpp_y], dtype=np.float64)
    return np.stack(nuclei["centroid"].tolist()) * mpps


def knn_radii(
    centroids: np.ndarray,
    k_values: list[int],
    rng: np.random.Generator,
    max_queries: int,
) -> dict[int, np.ndarray]:
    """Distances in µm from random nuclei to their k-th nearest neighbour."""
    n = len(centroids)
    tree = cKDTree(centroids)

    n_queries = min(max_queries, n)
    query_idx = rng.choice(n, size=n_queries, replace=False)
    query_points = centroids[query_idx]

    radii: dict[int, np.ndarray] = {}
    for k in k_values:
        k_eff = min(k, n - 1)  # can't have more neighbors than other nuclei exist
        dists, _ = tree.query(
            query_points, k=k_eff + 1
        )  # +1: self (distance 0) is included
        radii[k] = dists[:, -1]
    return radii


def process_dataset(
    name: str, uri: str, config: DictConfig, rng: np.random.Generator
) -> None:
    print(f"\n=== {name} ===")
    slides = pd.read_parquet(
        download_artifacts(uri),
        columns=["slide_id", "slide_nuclei_path", "mpp_x", "mpp_y"],
    )
    if config.max_slides is not None and len(slides) > config.max_slides:
        chosen = rng.choice(len(slides), size=config.max_slides, replace=False)
        slides = slides.iloc[chosen]

    radii: dict[int, list[np.ndarray]] = {k: [] for k in config.crop_sizes}
    for row in slides.itertuples(index=False):
        nuclei = pd.read_parquet(row.slide_nuclei_path, columns=["centroid"])
        if len(nuclei) < 2:
            continue
        centroids = get_centroids_um(nuclei, row.mpp_x, row.mpp_y)
        slide_radii = knn_radii(
            centroids, config.crop_sizes, rng, config.queries_per_slide
        )
        for k, r in slide_radii.items():
            radii[k].append(r)
        print(f"  {row.slide_id}: {len(nuclei)} nuclei")

    for k, per_slide in radii.items():
        r = np.concatenate(per_slide)
        print(
            f"  k={k:>5}: mean radius = {r.mean():.1f} um "
            f"(median {np.median(r):.1f}, std {r.std():.1f}, n_queries={len(r)})"
        )


@with_cli_args(["+exploration=nuclei_crop_radius"])
@hydra.main(config_path="../configs", config_name="exploration", version_base=None)
def main(config: DictConfig) -> None:
    rng = np.random.default_rng(config.seed)
    for name, uri in config.train_metadata_uris.items():
        process_dataset(name, uri, config, rng)


if __name__ == "__main__":
    main()
