"""Ignore labels of the MMCI slides: nuclei of Another pathology and Exclude regions.

These nuclei are left out of the loss and the metrics in every split (`ignore_dir`), as their
tiles are at the tile level, but stay in the model input as context. Another pathology comes
from the pipeline's ignore files, Exclude from the annotation polygons (by nucleus centroid).

Writes `<output_path>/<slide_id>.parquet` for every slide with an ignored nucleus and counts
per slide in `_summary.csv`; logs the counts per split.
"""

from pathlib import Path
from tempfile import TemporaryDirectory

import hydra
import numpy as np
import pandas as pd
import shapely
from mlflow.artifacts import download_artifacts
from omegaconf import DictConfig
from rationai.mlkit import autolog, with_cli_args
from rationai.mlkit.lightning.loggers import MLFlowLogger
from ratiopath.parsers import ASAPParser
from shapely import MultiPolygon
from shapely.ops import unary_union


def exclude_mask(xml: Path, centroids: np.ndarray) -> np.ndarray:
    """Centroids inside the slide's "Exclude" polygons."""
    if not xml.exists():
        return np.zeros(len(centroids), bool)
    g = MultiPolygon(list(ASAPParser(xml).get_polygons(part_of_group="Exclude")))
    if g.is_empty:
        return np.zeros(len(centroids), bool)
    g = unary_union(shapely.make_valid(g))
    return shapely.contains_xy(g, centroids[:, 0], centroids[:, 1])


def id_mask(path: Path, ids: np.ndarray, column: str) -> np.ndarray:
    """Nuclei with `column` = 1 in a per-slide file (none if the file is missing)."""
    if not path.exists():
        return np.zeros(len(ids), bool)
    d = pd.read_parquet(path, columns=["id", column]).set_index("id")[column]
    assert set(d.unique()) <= {0, 1}
    assert set(d.index) <= set(ids), f"{path.name}: ids without a nucleus"
    return d.reindex(ids).fillna(0).to_numpy() == 1


@with_cli_args(["+preprocessing=labels/ignore_mmci"])
@hydra.main(config_path="../../configs", config_name="preprocessing", version_base=None)
@autolog
def main(config: DictConfig, logger: MLFlowLogger) -> None:
    meta = pd.concat(
        [
            pd.read_parquet(download_artifacts(uri)).assign(split=split)
            for split, uri in config.metadata_uris.items()
        ],
        ignore_index=True,
    ).sort_values("slide_id", ignore_index=True)
    assert meta["slide_id"].is_unique, "a slide in two tables"
    out = Path(config.output_path)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for r in meta.itertuples():
        nuclei = pd.read_parquet(r.slide_nuclei_path, columns=["id", "centroid"])
        nuclei = nuclei.sort_values("id", ignore_index=True)
        ids, centroids = nuclei["id"].to_numpy(), np.stack(nuclei["centroid"])
        another = id_mask(
            Path(config.another_pathology_dir) / f"{r.slide_id}.parquet",
            ids,
            "ignore_label",
        )
        exclude = exclude_mask(
            Path(r.slide_path).with_suffix(config.annotation_suffix), centroids
        )
        positive = id_mask(
            Path(config.supervision_dir) / f"{r.slide_id}.parquet",
            ids,
            config.label_column,
        )
        ignore = another | exclude
        rows.append(
            {
                "slide_id": r.slide_id,
                "split": r.split,
                "nuclei": len(ids),
                "another_pathology": int(another.sum()),
                "exclude": int(exclude.sum()),
                "both": int((another & exclude).sum()),
                "ignored": int(ignore.sum()),
                "ignored_labelled_1": int((ignore & positive).sum()),
                "another_pathology_labelled_1": int((another & positive).sum()),
                "exclude_labelled_1": int((exclude & positive).sum()),
            }
        )
        path = out / f"{r.slide_id}.parquet"
        if ignore.any():
            pd.DataFrame(
                {
                    "slide_id": r.slide_id,
                    "id": ids,
                    "another_pathology": another.astype(np.int8),
                    "exclude": exclude.astype(np.int8),
                    "ignore_label": ignore.astype(np.int8),
                }
            ).to_parquet(path, index=False)
        elif path.exists():
            path.unlink()  # a stale file of an earlier rule
    summary = pd.DataFrame(rows)
    summary.to_csv(out / "_summary.csv", index=False)
    assert summary["exclude_labelled_1"].sum() == 0, "an Exclude nucleus is labelled 1"
    test = summary[summary["split"] == "test"]
    assert test["ignored_labelled_1"].sum() == 0, (
        "an ignored test nucleus is labelled 1"
    )
    counts = summary.drop(columns="slide_id").groupby("split").sum()
    for name in ("another_pathology", "exclude", "ignored"):
        counts[f"slides_with_{name}"] = (
            (summary[name] > 0).groupby(summary["split"]).sum()
        )
    counts.insert(0, "slides", summary.groupby("split").size())
    print(counts.T.to_string())
    with TemporaryDirectory() as tmp:
        counts.to_csv(Path(tmp) / "ignored_by_split.csv")
        logger.log_artifacts(tmp)


if __name__ == "__main__":
    main()
