"""Nuclei per slide of MMCI, PANDA Radboud and iCAIRD (thesis table `tab:data-nuclei`).

The slides are those of the thesis dataset tables, split as training splits them: each dataset's
nuclei-level training config is composed and its `CropDataModule` gives the training and
validation slides (`load_train_val_dfs`: the fixed split of the training table, or iCAIRD's own
validation table) and the test table. The nuclei of a slide are the rows of its
`slide_nuclei_path`, which the datasets read whole: the counts are after segmentation, tile
de-duplication, the tissue filter and (iCAIRD) the Cellpose clean-up, as the model receives them.

Before counting, the slides per split are checked against the thesis tables
(`expected_slides`, `expected_negative`); the script stops when they differ.

Logged (no slide identifiers): `nuclei_counts.csv` (one row per dataset x split and per dataset),
`nuclei_counts_by_class.csv` (positive / negative slides), `nuclei_counts_table.tex` (the compact
table) and `nuclei_counts_rows.tex` (per-split rows for the three dataset tables).
"""

import os
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

import hydra
import mlflow
import numpy as np
import pandas as pd
import pyarrow.dataset as ds
from hydra import compose
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
from rationai.mlkit import autolog, with_cli_args
from rationai.mlkit.lightning.loggers import MLFlowLogger


if TYPE_CHECKING:
    from nuclei_graph.data.datamodules.base import BaseDataModule


SPLITS = ["train", "valid", "test"]

# the training configs' interpolations (registered in nuclei_graph/__main__.py)
for name, fn in {"mul": lambda a, b: a * b, "add": lambda a, b: a + b}.items():
    if not OmegaConf.has_resolver(name):
        OmegaConf.register_new_resolver(name, fn)


@contextmanager
def tracking_uri(uri: str) -> Iterator[None]:
    """Reads `mlflow-artifacts:/` URIs from `uri` (they resolve against the env variable)."""
    previous = os.environ.get("MLFLOW_TRACKING_URI")
    os.environ["MLFLOW_TRACKING_URI"] = uri
    mlflow.set_tracking_uri(uri)
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop("MLFLOW_TRACKING_URI")
        else:
            os.environ["MLFLOW_TRACKING_URI"] = previous
        mlflow.set_tracking_uri(previous)


def load_splits(experiment: str, uri: str) -> dict[str, pd.DataFrame]:
    """The training, validation and test slides of the nuclei-level training config."""
    cfg = compose(
        config_name="base",
        overrides=[f"+experiment/modeling/training={experiment}"],
    )
    datamodule: BaseDataModule = instantiate(
        cfg.data, _recursive_=False, num_workers=0, eval_num_workers=0
    )
    with tracking_uri(uri):
        train_df, valid_df = datamodule.load_train_val_dfs()
        test_df = datamodule.load_df(cfg.data.metadata["test"])
    return {"train": train_df, "valid": valid_df, "test": test_df}


def check_slides(
    name: str, splits: dict[str, pd.DataFrame], ds_cfg: DictConfig
) -> None:
    """Stops when the slides per split differ from the thesis tables."""
    found = {s: len(df) for s, df in splits.items()}
    negative = {s: int((~df["is_carcinoma"]).sum()) for s, df in splits.items()}
    print(f"{name}: slides {found}, negative {negative}")
    problems = []
    if found != dict(ds_cfg.expected_slides):
        problems.append(f"slides {found} != {dict(ds_cfg.expected_slides)}")
    expected_negative = ds_cfg.get("expected_negative")
    if expected_negative is not None and negative != dict(expected_negative):
        problems.append(f"negative {negative} != {dict(expected_negative)}")
    if problems:
        raise SystemExit(f"{name}: the slide tables differ from the thesis: {problems}")


def remap(path: str, path_remap: DictConfig) -> str:
    for src, dst in path_remap.items():
        if path.startswith(str(src)):
            return str(dst) + path[len(str(src)) :]
    return path


def count_rows(path: str) -> int:
    """The nuclei a dataset reads from `path` (a Parquet file or a directory of them)."""
    return ds.dataset(path, format="parquet").count_rows()


def summarize(counts: np.ndarray, threshold: int) -> dict[str, float]:
    q1, median, q3 = np.percentile(counts, [25, 50, 75])
    return {
        "slides": len(counts),
        "nuclei_total": int(counts.sum()),
        "nuclei_median": float(median),
        "nuclei_q1": float(q1),
        "nuclei_q3": float(q3),
        "nuclei_min": int(counts.min()),
        "nuclei_max": int(counts.max()),
        "nuclei_mean": float(counts.mean()),
        f"share_over_{threshold}": float((counts > threshold).mean()),
    }


def integer(x: float) -> str:
    """`{,}` as the thousands separator (52{,}300)."""
    return f"{int(x):,}".replace(",", "{,}")


def thousands(x: float) -> str:
    """Rounded to the nearest hundred, `{,}` as the thousands separator (52{,}300)."""
    return integer(round(x / 100) * 100)


def millions(x: float) -> str:
    return f"{x / 1e6:.1f}"


def compact_table(stats: pd.DataFrame, macros: dict[str, str], caption: str) -> str:
    rows = []
    for key, macro in macros.items():
        r = stats[(stats["dataset_key"] == key) & (stats["split"] == "all")].iloc[0]
        rows.append(
            f"    {macro} & {integer(r.slides)} & {millions(r.nuclei_total)}\\,M & "
            f"{thousands(r.nuclei_median)} [{thousands(r.nuclei_q1)}, "
            f"{thousands(r.nuclei_q3)}] & {thousands(r.nuclei_max)} \\\\"
        )
    return "\n".join(
        [
            r"\begin{table}[t]",
            r"  \centering",
            r"  \small",
            f"  \\caption{{{caption}}}",
            r"  \label{tab:data-nuclei}",
            r"  \begin{tabular}{lrrcr}",
            r"    \toprule",
            (
                r"    Dataset & Slides & Nuclei & Nuclei per slide, median [Q1, Q3] "
                r"& Maximum per slide \\"
            ),
            r"    \midrule",
            *rows,
            r"    \bottomrule",
            r"  \end{tabular}",
            r"\end{table}",
            "",
        ]
    )


def split_rows(
    stats: pd.DataFrame, macros: dict[str, str], labels: dict[str, str]
) -> str:
    out = [
        "% Rows for the dataset tables (tab:data-mmci, tab:data-panda, tab:data-icaird).",
        "% Columns: training & validation & test & all; reorder to the table's columns.",
    ]
    for key, macro in macros.items():
        by_split = stats[stats["dataset_key"] == key].set_index("split")
        cols = ["train", "valid", "test", "all"]
        out += [
            "",
            f"% {labels[key]} ({macro})",
            "Nuclei (M) & "
            + " & ".join(millions(by_split.at[c, "nuclei_total"]) for c in cols)
            + r" \\",
            "Nuclei per slide, median & "
            + " & ".join(thousands(by_split.at[c, "nuclei_median"]) for c in cols)
            + r" \\",
        ]
    return "\n".join(out) + "\n"


@with_cli_args(["+exploration=nuclei_counts"])
@hydra.main(config_path="../configs", config_name="exploration", version_base=None)
@autolog
def main(config: DictConfig, logger: MLFlowLogger) -> None:
    threshold = int(config.large_slide_threshold)

    # slides of each split, checked against the thesis tables before any count
    tables = {}
    for key, ds_cfg in config.datasets.items():
        splits = load_splits(ds_cfg.experiment, ds_cfg.tracking_uri)
        check_slides(ds_cfg.label, splits, ds_cfg)
        tables[key] = splits

    stats_rows, class_rows = [], []
    for key, ds_cfg in config.datasets.items():
        slides = pd.concat(
            [df.assign(split=s) for s, df in tables[key].items()], ignore_index=True
        )
        assert slides["slide_id"].is_unique, f"{key}: a slide is in two splits"
        paths = [remap(p, ds_cfg.path_remap) for p in slides["slide_nuclei_path"]]
        with ThreadPoolExecutor(config.max_workers) as pool:
            slides["n"] = list(pool.map(count_rows, paths))

        stale = int((slides["n"] != slides["nuclei_count"]).sum())
        print(
            f"{ds_cfg.label}: {len(slides)} slides; {stale} with a nucleus file whose row "
            "count differs from the table's nuclei_count"
        )
        groups = {s: slides[slides["split"] == s] for s in SPLITS} | {"all": slides}
        for split, df in groups.items():
            stats_rows.append(
                {
                    "dataset_key": key,
                    "dataset": ds_cfg.label,
                    "split": split,
                    **summarize(df["n"].to_numpy(), threshold),
                    "slides_count_differs_from_table": int(
                        (df["n"] != df["nuclei_count"]).sum()
                    ),
                }
            )
            for positive, part in df.groupby("is_carcinoma"):
                class_rows.append(
                    {
                        "dataset": ds_cfg.label,
                        "split": split,
                        "slides_class": "positive" if positive else "negative",
                        **summarize(part["n"].to_numpy(), threshold),
                    }
                )

    stats = pd.DataFrame(stats_rows)
    by_class = pd.DataFrame(class_rows)
    macros = {k: d.macro for k, d in config.datasets.items()}
    labels = {k: d.label for k, d in config.datasets.items()}

    with TemporaryDirectory() as out:
        stats.drop(columns="dataset_key").to_csv(
            Path(out, "nuclei_counts.csv"), index=False
        )
        by_class.to_csv(Path(out, "nuclei_counts_by_class.csv"), index=False)
        Path(out, "nuclei_counts_table.tex").write_text(
            compact_table(stats, macros, " ".join(config.caption.split()))
        )
        Path(out, "nuclei_counts_rows.tex").write_text(
            split_rows(stats, macros, labels)
        )
        logger.log_artifacts(local_dir=out, artifact_path="nuclei_counts")

    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(stats.drop(columns="dataset_key").round(3).to_string(index=False))
        print(by_class[by_class["split"] == "all"].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
