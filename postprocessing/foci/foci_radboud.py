"""Carcinoma foci of the PANDA Radboud test slides: nuclei, labels, focus sizes and stored scores.

Shared by the analyses of small foci; not run on its own. Foci are the components of the Gleason 3-5
mask after a 50 µm closing (`postprocessing.foci.focus_geometry_radboud`), their size is the area of the
closed component. Settings: `configs/postprocessing/foci/foci_radboud.yaml`.
"""

from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from omegaconf import DictConfig
from tqdm import tqdm

from postprocessing.predictions import (
    label_predictions,
    load_labels,
    load_run,
    read_slides,
)


# --------------------------------------------------------------------------
# Test nuclei (slide row, then key), labels, foci
# --------------------------------------------------------------------------


def load_test(config: DictConfig) -> dict:
    """Nuclei of the test slides (sorted by slide row, then key) with labels and foci."""
    slides = read_slides(config.test_metadata_uri, config)
    gdir = Path(config.geometry.test_dir)
    d = int(config.geometry.closing_um)
    nuc, foci = [], []
    for s, sid in enumerate(tqdm(slides["slide_id"], desc="test geometry")):
        n = pd.read_parquet(
            gdir / "nuclei" / f"{sid}.parquet",
            columns=["key", "cls", "y_rule", f"focus_{d}"],
        )
        n.insert(0, "slide", np.int16(s))
        nuc.append(n)
        f = pd.read_parquet(gdir / "foci" / f"{sid}.parquet")
        f = f[f["closing_um"] == d]
        foci.append(
            pd.DataFrame({"slide": s, "focus": f["focus"], "area_mm2": f["area_mm2"]})
        )
    nuclei = pd.concat(nuc, ignore_index=True).sort_values(
        ["slide", "key"], ignore_index=True
    )
    labels = load_labels(slides, Path(config.supervision_dir), config.label_column)
    carcinoma = slides["is_carcinoma"].to_numpy(bool)
    y, _ = label_predictions(nuclei[["slide", "key"]], labels, carcinoma)
    slide = nuclei["slide"].to_numpy()
    mismatch = int(((nuclei["y_rule"].to_numpy() != y) & carcinoma[slide]).sum())
    assert mismatch == 0, f"vertex rule != {config.label_column} on {mismatch} nuclei"
    return {
        "slides": slides,
        "slide": slide,
        "key": nuclei["key"].to_numpy(),
        "y": y.astype(np.int8),
        "focus": nuclei[f"focus_{d}"].to_numpy(),
        "cls": nuclei["cls"].to_numpy(),
        "foci": pd.concat(foci, ignore_index=True),
    }


def focus_index(config: DictConfig, data: dict) -> dict:
    """Per nucleus: focus-size bin (-1: benign, or focus with too few nuclei); slide classes."""
    ev = config.evaluation
    y, slide, focus = data["y"], data["slide"], data["focus"]
    car = np.flatnonzero(y == 1)
    gid = slide[car].astype(np.int64) * 10_000_000 + focus[car]
    assert (focus[car] >= 1).all(), "carcinoma nucleus without a focus"
    uniq, inv, cnt = np.unique(gid, return_inverse=True, return_counts=True)
    f = data["foci"]
    area = pd.Series(
        f["area_mm2"].to_numpy(),
        index=f["slide"].to_numpy().astype(np.int64) * 10_000_000
        + f["focus"].to_numpy(),
    )
    focus_area = area.reindex(uniq).to_numpy()
    assert np.isfinite(focus_area).all(), "focus without an area"
    edges = np.asarray(ev.area_bins_mm2, float)
    fbin = np.searchsorted(edges, focus_area, side="right") - 1  # [lo, hi)
    fbin[cnt < int(ev.min_focus_nuclei)] = -1
    nbin = np.full(len(y), -1, np.int16)
    nbin[car] = fbin[inv]
    negative = ~data["slides"]["is_carcinoma"].to_numpy(bool)
    assert not (y[negative[slide]] == 1).any(), "carcinoma nucleus on a negative slide"
    labels = [f"{lo:g}-{hi:g}" for lo, hi in pairwise(edges)]
    return {
        "bin": nbin,
        "small_bins": list(range(int(ev.small_bins))),
        "large_bin": labels.index(str(ev.large_bin)),
        "positive_slides": np.bincount(
            slide, weights=(y == 1), minlength=len(data["slides"])
        )
        > 0,
        "negative_slide_nuclei": negative[slide],
    }


# --------------------------------------------------------------------------
# Stored test predictions of the proposed model
# --------------------------------------------------------------------------


def to_logit(p: NDArray, clip: float) -> NDArray[np.float32]:
    p64 = np.clip(p.astype(np.float64), 1e-300, 1.0)
    with np.errstate(divide="ignore"):
        z = np.log(p64) - np.log1p(-p64)
    return np.clip(z, -clip, clip).astype(np.float32)


def stored_scores(
    config: DictConfig, data: dict, eval_runs: list[str] | None = None
) -> list[NDArray[np.float32]]:
    """Logits of the evaluation runs' stored test predictions per seed, in `load_test` order.

    Default runs: the proposed model's.
    """
    slide_ids = data["slides"]["slide_id"].tolist()
    dirs = [Path(d) for d in config.test_cache_dirs]
    out = []
    for run in eval_runs or config.proposed_model.eval_runs:
        cache = next(
            (
                d
                for d in dirs
                if (d / f"{run}.parquet").exists() and (d / f"{run}.json").exists()
            ),
            dirs[-1],
        )
        df = load_run(run, slide_ids, cache, config.predictions_artifact)[0]
        df = df.sort_values(["slide", "key"], ignore_index=True)
        assert np.array_equal(df["slide"].to_numpy(), data["slide"]), f"{run[:8]}"
        assert np.array_equal(df["key"].to_numpy(), data["key"]), f"{run[:8]}"
        out.append(to_logit(df["p"].to_numpy(), float(config.logit_clip)))
    return out


# --------------------------------------------------------------------------
# Statistics and output checks
# --------------------------------------------------------------------------
