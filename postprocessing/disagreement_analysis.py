# ruff: noqa: RUF001, RUF002, RUF003, ISC004  (mathematical symbols in text are intended)
r"""Where two model configurations disagree: profiles of the disagreement sets (part A).

PANDA Radboud test set, all 14.7 M test nuclei. Stored outputs only: seed-mean probabilities
(three seeds each) of the with-context models of tab:res-sources (Q4: shape, texture and position
only, k-NN + RoVE) and of the context models of tab:res-context (Q3: self-only, k-NN and dense,
no positions in attention); the epithelial classes and Gleason patterns of the PANDA label masks
(vertex rule); the morphometry of the thesis concept analysis. No training, no inference.

Operating point. Each configuration is classified at its OWN Youden threshold (seed-mean
validation probability; `thresholds.csv` of run f666d5c2, as fig:res-groups-sources). A
configuration is correct on a nucleus if (p ≥ t) equals the label. For a pair (X, Y), "X > Y" =
X correct and Y wrong, "Y > X" the reverse. The former common threshold 0.40 (the shape model's
Youden value) is kept as a sensitivity check (`operating_point = fixed` rows).

Model-independent groups (as fig:res-groups-sources, run f666d5c2): carcinoma nuclei of
Gleason pattern 5 (mask value at the centroid, vertex majority if the centroid lies outside
G3-5) and of slides below 5 % carcinoma nuclei; benign epithelium and stroma (≥ 50 % of the
polygon vertices). The per-slide caches of those runs are rebuilt from the label masks when they
are not mounted (`label_caches`); every group size, Gleason pattern count and the epithelial
count are asserted equal to the earlier runs, and the number of X > Y and Y > X nuclei of every
(pair, group) to f666d5c2's `deltas.csv` (so the sets are those of the thesis figure).

Main output: direction contrast (`contrasts.csv`). For a pair, group and morphometric feature,
d = (median of X > Y − median of Y > X) / robust SD of the group (IQR / 1.349, all nuclei of the
group with a value). Nuclei that either model gets wrong are harder in general, so a feature that
shifts in both directions against the group marks difficulty, not what a source adds; the
contrast compares the two directions with each other. References in the same units: each set
(X > Y, Y > X, both correct, both wrong) against the group median, and both wrong − both
correct (the general difficulty direction). 95 % percentile CIs from the shared stratified slide
bootstrap (seed 20261108, B = 2,000; saved resamples, not redrawn): in each resample, medians and
quartiles are those of the multiplicity-weighted per-slide histograms (`contrast.n_bins`
quantile bins of the group's values, each represented by the median of its values; the point
values use the same estimator with unit weights and are checked against the exact medians). p = 2 × the smaller tail fraction,
unadjusted (descriptive). Hypotheses (`hypotheses`, from external feedback) are judged per
component: supported = CI on the predicted side of 0 and |d| ≥ `contrast.min_effect`;
contradicted = CI on the other side and |d| ≥ min_effect; negligible = CI within ±min_effect;
else inconclusive. A hypothesis (per group, and overall) is supported if every component is,
not supported if any component is contradicted or negligible, else inconclusive.

H-OD spread (`od_spread`, optional): on the random per-slide OD sample (500 nuclei per slide),
the SD and the 95th − 50th percentile of the hematoxylin OD of the pixels inside the polygon,
level 0, divided by the slide's reference (median mean OD of its random sample, as
`h_od_mean_norm`); the recomputed mean OD is asserted equal to the stored one. A proxy for
chromatin texture only.

Class-level profiles (as before, now at the own Youden thresholds): per pair × direction × class
(all / strong |p_X − p_Y| ≥ 0.5): size, dominant-concept composition (only if the per-nucleus
concept file of run 3c6e64a5 is mounted; the concepts come from the shape model and are not used
to explain the contrasts), epithelial share, set median vs class median per feature.

Outputs in `out_dir` (no slide ids): `contrast_sets.csv`, `contrasts.csv`, `hypotheses.csv`,
`appendix_table.tex`, `contrasts.md`, `sets.csv`, `epithelium.csv`, `morphometry.csv`,
(`concepts.csv`), `tables.md`, `thresholds.csv`, `checks.json`,
(`figures/res_disagreement_{context,sources}.{pdf,png}`, with the concepts only). `cache/` and
`reference/` are not logged.
"""

import json
import multiprocessing as mp
import os
import subprocess
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

import hydra
import numpy as np
import pandas as pd
from mlflow.artifacts import download_artifacts
from numpy.typing import NDArray
from omegaconf import DictConfig, OmegaConf
from rationai.mlkit import autolog, with_cli_args
from rationai.mlkit.lightning.loggers import MLFlowLogger
from tqdm import tqdm

from nuclei_graph.mlflow_utils import tag_parent_run
from postprocessing.bootstrap_sources import (
    bootstrap_p,
    label_predictions,
    load_labels,
    load_run,
    nucleus_keys,
)
from postprocessing.context_concepts import xai_order
from postprocessing.results_context import REPO, epithelium_classes


CLASSES = (("carcinoma", 1), ("benign", 0))
SUBSETS = ("all", "strong")
STROMA, BENIGN_EPI = 1, 2
SOURCES = (
    "postprocessing/disagreement_analysis.py",
    "postprocessing/bootstrap_sources.py",
    "postprocessing/context_concepts.py",
    "postprocessing/results_context.py",
    "postprocessing/disagreement_groups.py",
    "postprocessing/focus_geometry_radboud.py",
    "visualization/disagreement_figure.py",
    "configs/postprocessing/disagreement_analysis.yaml",
    "configs/postprocessing/results_context.yaml",
    "configs/postprocessing/results_sources.yaml",
)


def code_commit() -> str:
    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=REPO, capture_output=True, text=True, check=True
        ).stdout.strip()

    dirty = git("status", "--porcelain", "--untracked-files=no", "--", *SOURCES)
    return f"{git('rev-parse', 'HEAD')}{' (dirty)' if dirty else ''}"


THREAD_VARS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")


def run_jobs(func: Callable, jobs: list[dict], workers: int, desc: str, rounds: int = 5) -> list:
    """func(job) for every job in spawned worker processes; results in job order.

    Workers use one BLAS / OpenMP thread each (the environment is set while the executor runs;
    the parent's threads are kept). A worker that dies (e.g. it cannot start a thread under the
    container's process cap) breaks the executor instead of hanging it: the unfinished jobs are
    resubmitted to a new one, at most `rounds` times. Jobs must be idempotent.
    """
    results: dict[int, object] = {}
    saved = {k: os.environ.get(k) for k in THREAD_VARS}
    os.environ.update(dict.fromkeys(THREAD_VARS, "1"))
    try:
        with tqdm(total=len(jobs), desc=desc) as bar:
            for attempt in range(rounds):
                todo = [i for i in range(len(jobs)) if i not in results]
                if not todo:
                    break
                try:
                    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as ex:
                        futures = {ex.submit(func, jobs[i]): i for i in todo}
                        for f in as_completed(futures):
                            results[futures[f]] = f.result()
                            bar.update()
                except BrokenProcessPool:
                    print(f"{desc}: worker died (round {attempt + 1}); resubmitting", flush=True)
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    assert len(results) == len(jobs), f"{desc}: {len(jobs) - len(results)} jobs unfinished"
    return [results[i] for i in range(len(jobs))]


# --------------------------------------------------------------------------
# Inputs
# --------------------------------------------------------------------------


def configurations(config: DictConfig) -> dict[str, list[str]]:
    """Eval runs of every configuration in a pair; Q4 runs checked against tab:res-sources."""
    reference = OmegaConf.load(REPO / config.sources_config).configurations
    runs = {}
    for name, c in config.q4_configurations.items():
        assert list(c.eval_runs) == list(reference[name].eval_runs), f"{name}: runs differ"
        runs[name] = list(c.eval_runs)
    for name in ("self", "knn", "dense"):
        runs[name] = list(config.configurations[name].eval_runs)
    for pair in config.pairs:
        assert pair.x in runs and pair.y in runs, pair.name
    assert all(len(r) == 3 for r in runs.values()), "three seeds each"
    return runs


def test_slides(config: DictConfig) -> pd.DataFrame:
    """Test slides sorted by id (the predictions' slide index), from the XAI slide table.

    The slide list must equal that of the saved resamples (which fixes the order); the
    carcinoma flags and nucleus counts are checked against the predictions and the grouping.
    """
    slides = pd.read_parquet(config.epithelium.slides)
    slides = slides[slides["split"] == "test"][["slide_id", "is_carcinoma"]]
    slides = slides.sort_values("slide_id", ignore_index=True)
    saved = np.load(config.resamples)
    assert saved["slide_ids"].tolist() == slides["slide_id"].tolist(), "slides differ"
    return slides


def fetch_references(config: DictConfig) -> None:
    """Artifacts of earlier runs (checks, thresholds) to `reference_dir/<run[:8]>/`."""
    for run, artifact in config.get("references", []):
        out = Path(config.reference_dir) / run[:8]
        if not (out / artifact).exists():
            out.mkdir(parents=True, exist_ok=True)
            download_artifacts(run_id=run, artifact_path=artifact, dst_path=str(out))


def operating_thresholds(config: DictConfig, names: list[str]) -> dict[str, dict[str, float]]:
    """{operating point: {configuration: threshold}}: own Youden (f666d5c2) and fixed."""
    th = pd.read_csv(config.youden_thresholds).set_index("configuration")["threshold"]
    youden = {n: float(th[n]) for n in names}
    fixed = {n: float(config.threshold) for n in names}
    return {"youden": youden, "fixed": fixed}


def read_mask_single_thread(path: Path) -> NDArray[np.uint8]:
    """Channel 0 of level 0, as focus_geometry_radboud.read_mask, decoded in one thread.

    (read_mask decodes through zarr's thread pool, ~20 threads per process.)
    """
    import tifffile

    with tifffile.TiffFile(path) as tf:
        level = tf.series[0].levels[0]
        if len(level.shape) == 3:
            out = np.empty(level.shape[:2], np.uint8)
            for i, page in enumerate(level.pages):
                assert i == 0, "multi-page level 0"
                out[:] = page.asarray(maxworkers=1)[..., 0]
            return out
        return level.asarray(maxworkers=1)


def slide_label_cache(job: dict) -> int:
    """Vertex-rule class of every nucleus (id order) and, on carcinoma slides, the pattern cache.

    Same files as xai.epithelium_separation (`<slide>.npy`) and gleason_concepts (`<slide>.npz`:
    key, centroid mask value, y_rule, vertex-majority pattern), from one read of the mask.
    """
    from openslide import OpenSlide

    from postprocessing.focus_geometry_radboud import vertex_classes
    from xai.prepare_nuclei import ids_checksum

    cls_path, pat_path = Path(job["classes"]), Path(job["gleason"])
    if cls_path.exists() and (pat_path.exists() or not job["carcinoma"]):
        return 0
    nuclei = pd.read_parquet(
        job["nuclei_path"], columns=["id", "polygon", "centroid"]
    ).sort_values("id", ignore_index=True)
    ids = nuclei["id"].to_numpy()
    assert len(ids) == job["n_nuclei"] and ids_checksum(ids) == job["ids_crc32"], (
        "nuclei do not match the XAI index"
    )
    mask_path = Path(job["mask_path"])
    if not mask_path.exists():
        assert not job["carcinoma"], "carcinoma slide without a label mask"
        cls = np.zeros(len(ids), np.int8)
    else:
        mask = read_mask_single_thread(mask_path)
        my, mx = mask.shape
        with OpenSlide(job["slide_path"]) as slide:
            wx, wy = slide.dimensions
        sx, sy = mx / wx, my / wy
        y_rule, cls = vertex_classes(
            nuclei["polygon"].tolist(), mask, (sx, sy), float(job["overlap_threshold"])
        )
        if job["carcinoma"]:
            cent = np.stack(nuclei["centroid"].to_numpy())
            cx = np.clip(np.floor(cent[:, 0] * sx).astype(int), 0, mx - 1)
            cy = np.clip(np.floor(cent[:, 1] * sy).astype(int), 0, my - 1)
            pat_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = pat_path.with_suffix(".tmp.npz")
            np.savez(
                tmp,
                key=nucleus_keys(nuclei["id"]),
                centroid=mask[cy, cx].astype(np.uint8),
                y_rule=y_rule,
                vertex_pattern=np.where(y_rule == 1, cls, 0).astype(np.int8),
            )
            tmp.rename(pat_path)
    cls_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(cls_path.with_suffix(".mask.npy"), np.array(mask_path.exists()))
    tmp = cls_path.with_suffix(".tmp.npy")
    np.save(tmp, cls)
    tmp.rename(cls_path)
    return 1


def build_label_caches(config: DictConfig) -> dict:
    """Rebuilds the epithelium-class and Gleason-pattern caches of the test slides if missing."""
    lc = config.label_caches
    xai = pd.read_parquet(config.epithelium.slides)
    xai = xai[xai["split"] == "test"]
    jobs = [
        {
            "classes": str(Path(config.epithelium.classes_dir) / f"{r.slide_id}.npy"),
            "gleason": str(Path(config.gleason.cache_dir) / f"{r.slide_id}.npz"),
            "carcinoma": bool(r.is_carcinoma),
            "nuclei_path": r.slide_nuclei_path,
            "slide_path": r.slide_path,
            "mask_path": str(Path(lc.label_masks_dir) / f"{r.slide_id}_mask.tiff"),
            "n_nuclei": int(r.n_nuclei),
            "ids_crc32": int(r.ids_crc32),
            "overlap_threshold": float(lc.overlap_threshold),
        }
        for r in xai.itertuples(index=False)
    ]
    built = 0
    if lc.rebuild:
        built = sum(run_jobs(slide_label_cache, jobs, int(lc.workers), "label caches"))
    no_mask = sum(
        not bool(np.load(Path(j["classes"]).with_suffix(".mask.npy"))) for j in jobs
    )
    return {"slides": len(jobs), "built_now": built, "slides_without_label_mask": no_mask}


def load_inputs(config: DictConfig) -> dict:
    fetch_references(config)
    label_cache_checks = build_label_caches(config)
    slides = test_slides(config)
    slide_ids = slides["slide_id"].tolist()
    carcinoma = slides["is_carcinoma"].to_numpy(bool)
    labels = load_labels(slides, Path(config.supervision_dir), config.label_column)

    reference, y, p_mean = None, None, {}
    for name, runs in configurations(config).items():
        total = None
        for run_id in runs:
            df, _ = load_run(
                run_id, slide_ids, Path(config.cache_dir), config.predictions_artifact
            )
            if reference is None:
                reference = df[["slide", "key"]].copy()
                y, missing = label_predictions(df, labels, carcinoma)
            assert np.array_equal(df["slide"].to_numpy(), reference["slide"].to_numpy())
            assert np.array_equal(df["key"].to_numpy(), reference["key"].to_numpy())
            p = df["p"].to_numpy(np.float64)
            total = p if total is None else total + p
        p_mean[name] = total / len(runs)
        print(f"{name}: loaded", flush=True)
    assert reference is not None and y is not None
    slide = reference["slide"].to_numpy().astype(np.int64)
    key = reference["key"].to_numpy()

    # dominant concept (run 3c6e64a5), counts asserted against its groups.csv; optional
    cdir = Path(config.concepts.dir)
    if (cdir / "dominant_group.npy").exists():
        group = np.load(cdir / "dominant_group.npy")
        group_names = json.loads((cdir / "checks.json").read_text())["groups"]
        assert len(group) == len(y)
        ref = pd.read_csv(cdir / "groups.csv").set_index("group")
        for g, name in enumerate(group_names):
            assert int((group == g).sum()) == ref.loc[name, "n_nuclei"], name
            assert int(((group == g) & (y == 1)).sum()) == ref.loc[name, "n_carcinoma"], name
        have_concepts = True
    else:
        print("dominant concepts not mounted: concept composition skipped", flush=True)
        group, group_names, have_concepts = np.zeros(len(y), np.int64), ["all"], False

    # epithelium (vertex rule): carcinoma ∪ benign epithelium, count asserted (run 44ffd165)
    cls, _ = epithelium_classes(config, slides, slide, y)
    epithelial = (y == 1) | (cls == BENIGN_EPI)
    ref_epi = pd.read_csv(config.epithelium_counts_reference).set_index("subset")
    assert int(epithelial.sum()) == ref_epi.loc["epithelium", "nuclei"], "epithelium"

    # Gleason pattern per carcinoma nucleus, counts asserted (run fa36b112)
    from postprocessing.disagreement_groups import (
        gleason_patterns,  # (imports this module)
    )

    pattern, gleason_checks = gleason_patterns(config, slides, slide, key, y)

    # morphometry, in the predictions' order
    order = xai_order(config, slide_ids, reference, y)
    m = config.morphometry
    import pyarrow.parquet as pq

    poly_names = set(pq.ParquetFile(m.polygons).schema_arrow.names)
    poly_cols = [c for c in m.features if c in poly_names]
    ctx_cols = [c for c in m.features if c not in poly_names and c not in m.od_spread_features]
    poly = pd.read_parquet(m.polygons, columns=[*poly_cols, "od_random_sample"])
    ctx = pd.read_parquet(m.context, columns=ctx_cols)
    random_od = poly["od_random_sample"].to_numpy(bool)
    features = {}
    for c in poly_cols:
        v = poly[c].to_numpy(np.float64)
        if c in m.od_features:
            v = np.where(random_od, v, np.nan)
        features[c] = v[order]
    for c in ctx_cols:
        features[c] = ctx[c].to_numpy(np.float64)[order]
    od_checks = None
    if config.od_spread.enabled:
        spread, od_checks = od_spread(config, random_od)
        for c in m.od_spread_features:
            features[c] = spread[c][order]
    features = {c: features[c] for c in m.features if c in features}  # config order

    return {
        "slide_ids": slide_ids,
        "slides": slides,
        "carcinoma_slide": carcinoma,
        "slide": slide,
        "key": key,
        "y": y,
        "p_mean": p_mean,
        "group": group.astype(np.int64),
        "group_names": group_names,
        "have_concepts": have_concepts,
        "epithelial": epithelial,
        "cls": cls,
        "pattern": pattern,
        "features": features,
        "labels_missing": missing,
        "checks": {
            "label_caches": label_cache_checks,
            "gleason": gleason_checks,
            "od_spread": od_checks,
        },
    }


# --------------------------------------------------------------------------
# H-OD spread within the nucleus (random OD sample)
# --------------------------------------------------------------------------


def slide_od_stats(job: dict) -> NDArray[np.float64]:
    """Per row: mean, SD, 50th and 95th percentile of H-OD over the polygon's pixels (level 0).

    Pixels and deconvolution exactly as xai.morphometry_features.hematoxylin_means.
    """
    from ratiopath.openslide import OpenSlide
    from skimage.color import rgb2hed
    from skimage.draw import polygon2mask

    from xai.prepare_nuclei import ids_checksum

    nuclei = pd.read_parquet(job["nuclei_path"], columns=["id", "polygon"])
    nuclei = nuclei.sort_values("id").reset_index(drop=True)
    ids = nuclei["id"].to_numpy()
    assert len(ids) == job["n_nuclei"] and ids_checksum(ids) == job["ids_crc32"]
    polygons = np.array(nuclei["polygon"].tolist(), dtype=np.float32).reshape(len(ids), -1, 2)
    polygons = polygons[np.asarray(job["rows"])]
    out = np.full((len(polygons), 4), np.nan)
    with OpenSlide(job["slide_path"]) as wsi:
        for i, polygon in enumerate(polygons):
            lx, ly = np.floor(polygon.min(axis=0)).astype(int) - 1
            rx, ry = np.ceil(polygon.max(axis=0)).astype(int) + 2
            rgb = np.asarray(
                wsi.read_region((int(lx), int(ly)), 0, (int(rx - lx), int(ry - ly))).convert("RGB")
            )
            local = polygon.astype(np.float64) - [lx, ly]
            inside = polygon2mask(rgb.shape[:2], local[:, ::-1])
            if inside.any():
                h = rgb2hed(rgb)[..., 0][inside]
                out[i] = [h.mean(), h.std(), *np.percentile(h, [50, 95])]
    return out


def od_spread(config: DictConfig, random_od: NDArray) -> tuple[dict[str, NDArray], dict]:
    """SD and p95 − p50 of H-OD within the polygon, normalised per slide, XAI index order."""
    cache = Path(config.od_spread.cache)
    xai = pd.read_parquet(config.epithelium.slides)
    xai = xai[xai["split"] == "test"].sort_values("offset", ignore_index=True)
    n = int(xai["n_nuclei"].sum())
    assert len(random_od) == n
    if not cache.exists():
        jobs = [
            {
                "nuclei_path": r.slide_nuclei_path,
                "slide_path": r.slide_path,
                "n_nuclei": int(r.n_nuclei),
                "ids_crc32": int(r.ids_crc32),
                "rows": np.flatnonzero(random_od[r.offset : r.offset + r.n_nuclei]),
            }
            for r in xai.itertuples(index=False)
        ]
        stats = run_jobs(slide_od_stats, jobs, int(config.od_spread.workers), "H-OD")
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache, np.concatenate(stats))
    stats = np.load(cache)
    assert len(stats) == int(random_od.sum())

    stored = pd.read_parquet(
        config.morphometry.polygons, columns=["h_od_mean", "h_od_mean_norm"]
    )
    od_mean = stored["h_od_mean"].to_numpy(np.float64)[random_od]
    diff = np.abs(stats[:, 0] - od_mean)
    ok = np.isfinite(od_mean)
    assert np.array_equal(np.isfinite(stats[:, 0]), ok), "measured nuclei differ"
    assert diff[ok].max() < 1e-5, f"recomputed mean H-OD differs ({diff[ok].max():.2e})"

    # per-slide reference: median mean OD of the slide's random sample (as h_od_mean_norm)
    slide_of_row = np.repeat(np.arange(len(xai)), xai["n_nuclei"])[random_od]
    reference = pd.Series(od_mean).groupby(slide_of_row).median()
    ref = reference.reindex(range(len(xai))).to_numpy()[slide_of_row]
    norm = stored["h_od_mean_norm"].to_numpy(np.float64)[random_od]
    rel = np.abs(od_mean / ref - norm)[ok]
    assert rel.max() < 1e-5, f"reference differs from h_od_mean_norm ({rel.max():.2e})"

    out = {}
    for name, v in (("h_od_sd_norm", stats[:, 1] / ref),
                    ("h_od_p95_p50_norm", (stats[:, 3] - stats[:, 2]) / ref)):
        full = np.full(n, np.nan)
        full[random_od] = v
        out[name] = full
    checks = {
        "nuclei": int(random_od.sum()),
        "measured": int(ok.sum()),
        "max_abs_diff_mean_vs_stored": float(diff[ok].max()),
        "max_abs_diff_norm_vs_stored": float(rel.max()),
    }
    return out, checks


# --------------------------------------------------------------------------
# Groups and their check against fig:res-groups-sources
# --------------------------------------------------------------------------


def model_free_groups(config: DictConfig, data: dict) -> dict[str, dict]:
    """Groups of run f666d5c2 (without the distance groups): name -> class, mask."""
    y, slide, cls, pattern = data["y"], data["slide"], data["cls"], data["pattern"]
    n_slides = len(data["slide_ids"])
    carc, ben = y == 1, y == 0
    per_n = np.bincount(slide, minlength=n_slides)
    per_c = np.bincount(slide, weights=carc, minlength=n_slides)
    edges = np.asarray(config.groups.share_edges, float)
    share_bin = np.clip(np.searchsorted(edges, per_c / per_n, side="right") - 1, 0, len(edges) - 2)
    groups = {f"G{p}": {"true_class": "carcinoma", "mask": pattern == p} for p in (3, 4, 5)}
    for b, label in enumerate(config.groups.share_labels):
        groups[label] = {"true_class": "carcinoma", "mask": carc & (share_bin[slide] == b)}
    groups["benign epithelium"] = {"true_class": "benign", "mask": ben & (cls == BENIGN_EPI)}
    groups["stroma"] = {"true_class": "benign", "mask": ben & (cls == STROMA)}
    groups["all carcinoma"] = {"true_class": "carcinoma", "mask": carc}
    groups["all benign"] = {"true_class": "benign", "mask": ben}
    return groups


def correctness(data: dict, thresholds: dict[str, float]) -> dict[str, NDArray]:
    y = data["y"]
    return {n: (p >= thresholds[n]) == (y == 1) for n, p in data["p_mean"].items()}


def check_groups(
    config: DictConfig, groups: dict[str, dict], correct: dict[str, NDArray]
) -> dict:
    """Group sizes and the X > Y / Y > X counts of f666d5c2, exactly (own Youden thresholds)."""
    sizes = pd.read_csv(config.groups_reference.sizes).set_index("group")
    for name, g in groups.items():
        assert int(g["mask"].sum()) == int(sizes.loc[name, "n"]), f"{name}: size differs"
    deltas = pd.read_csv(config.groups_reference.deltas)
    checked = 0
    for r in deltas.itertuples():
        if r.group not in groups:
            continue
        pair = next(p for p in config.groups_reference.pairs if p.name == r.pair)
        mask = groups[r.group]["mask"]
        cx, cy = correct[pair.x], correct[pair.y]
        assert int((mask & cx & ~cy).sum()) == r.n_x_correct_y_wrong, (r.pair, r.group)
        assert int((mask & cy & ~cx).sum()) == r.n_y_correct_x_wrong, (r.pair, r.group)
        checked += 1
    return {
        "group_sizes_identical_to": config.groups_reference.run,
        "disagreement_counts_identical_to": config.groups_reference.run,
        "pair_groups_checked": checked,
    }


# --------------------------------------------------------------------------
# Direction contrast
# --------------------------------------------------------------------------


class HistBootstrap:
    """Weighted quantiles of per-slide histograms under the saved slide resamples."""

    def __init__(self, config: DictConfig, slide: NDArray, n_slides: int) -> None:
        saved = np.load(config.resamples)
        self.w = saved["multiplicities"].astype(np.float64)
        assert self.w.shape[1] == n_slides
        self.slide, self.n_slides = slide, n_slides
        self.pct = (1 - config.bootstrap.ci_level) / 2 * 100

    def hist(self, mask: NDArray, bins: NDArray, nb: int) -> NDArray:
        """Slides x bins counts of the nuclei in `mask` (bins: bin index per nucleus, −1 = none)."""
        m = mask & (bins >= 0)
        idx = self.slide[m] * nb + bins[m].astype(np.int64)
        return np.bincount(idx, minlength=self.n_slides * nb).reshape(self.n_slides, nb).astype(
            np.float64
        )

    @staticmethod
    def quantiles(counts: NDArray, rep: NDArray, qs: tuple[float, ...]) -> NDArray:
        """Quantiles of histograms (rows of `counts`): rows x len(qs).

        The q-quantile is the representative value (median of the values in the bin) of the
        first bin whose cumulative count reaches q x total; exact for features with few distinct
        values (one bin each), within one bin (1 / n_bins of the group) otherwise.
        """
        counts = np.atleast_2d(counts)
        cum = np.cumsum(counts, axis=1)
        total = cum[:, -1:]
        out = np.full((len(counts), len(qs)), np.nan)
        ok = total[:, 0] > 0
        for j, q in enumerate(qs):
            i = np.argmax(cum >= q * total, axis=1)
            out[ok, j] = rep[i][ok]
        return out

    def ci(self, reps: NDArray) -> tuple[float, float, int]:
        ok = np.isfinite(reps)
        if not ok.any():
            return np.nan, np.nan, int((~ok).sum())
        lo, hi = np.percentile(reps[ok], [self.pct, 100 - self.pct])
        return float(lo), float(hi), int((~ok).sum())


SET_NAMES = ("x_gt_y", "y_gt_x", "both_correct", "both_wrong")


def contrast_tables(
    config: DictConfig, data: dict, groups: dict[str, dict], thresholds: dict[str, dict]
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Set sizes and direction contrasts per operating point, pair, group and feature."""
    c = config.contrast
    nb = int(c.n_bins)
    boot = HistBootstrap(config, data["slide"], len(data["slide_ids"]))
    pairs = {p.name: p for p in config.pairs}
    wanted = {g for item in c.pairs for g in item.groups}

    # per group and feature: bin edges, bin index, group histogram (shared by all pairs)
    grid = {}
    for gname in wanted:
        gmask = groups[gname]["mask"]
        for f, v in data["features"].items():
            vals = v[gmask]
            vals = vals[np.isfinite(vals)]
            fin = gmask & np.isfinite(v)
            bins = np.full(len(v), -1, np.int32)
            unique = np.unique(vals)
            if len(unique) <= int(c.max_unique_bins):  # discrete: one bin per value (exact)
                rep = unique
                bins[fin] = np.searchsorted(unique, v[fin])
            else:  # quantile bins, each represented by the median of its values
                edges = np.unique(np.quantile(vals, np.linspace(0, 1, nb + 1)))
                bins[fin] = np.clip(np.searchsorted(edges, v[fin], side="right") - 1, 0,
                                    len(edges) - 2)
                rep = (pd.Series(v[fin]).groupby(bins[fin]).median()
                       .reindex(range(len(edges) - 1)).to_numpy())
            g_hist = boot.hist(gmask, bins, len(rep))
            q25, q50, q75 = np.quantile(vals, [0.25, 0.5, 0.75], method="inverted_cdf")
            grid[gname, f] = {
                "rep": rep, "bins": bins, "nb": len(rep), "discrete": len(unique) <= int(c.max_unique_bins),
                "rep_q": boot.quantiles(boot.w @ g_hist, rep, (0.25, 0.5, 0.75)),
                "hist_q": boot.quantiles(g_hist.sum(0), rep, (0.25, 0.5, 0.75))[0],
                "exact": (float(q25), float(q50), float(q75)), "n": len(vals),
            }
        print(f"{gname}: grid", flush=True)

    set_rows, rows, hist_err = [], [], 0.0
    for op, th in thresholds.items():
        correct = correctness(data, th)
        for item in c.pairs:
            pair = pairs[item.pair]
            cx, cy = correct[pair.x], correct[pair.y]
            for gname in item.groups:
                g = groups[gname]
                gmask = g["mask"]
                sets = {
                    "x_gt_y": gmask & cx & ~cy,
                    "y_gt_x": gmask & cy & ~cx,
                    "both_correct": gmask & cx & cy,
                    "both_wrong": gmask & ~cx & ~cy,
                }
                n_group = int(gmask.sum())
                key = {"operating_point": op, "pair": pair.name, "x": pair.x_short,
                       "y": pair.y_short, "group": gname, "true_class": g["true_class"],
                       "threshold_x": th[pair.x], "threshold_y": th[pair.y]}
                set_rows.append(key | {"n_group": n_group, **{
                    f"n_{s}": int(m.sum()) for s, m in sets.items()}, **{
                    f"n_slides_{s}": len(np.unique(data["slide"][m])) for s, m in sets.items()}})
                for f, v in data["features"].items():
                    gd = grid[gname, f]
                    # point values and resamples use the same (histogram) estimator; the exact
                    # medians are reported alongside and their distance is checked
                    e25, e50, e75 = gd["exact"]
                    q25, q50, q75 = gd["hist_q"]
                    rsd = (q75 - q25) / 1.349
                    rep_rsd = (gd["rep_q"][:, 2] - gd["rep_q"][:, 0]) / 1.349
                    rep_med_g = gd["rep_q"][:, 1]
                    hist_err = max(hist_err, float(np.max(np.abs(gd["hist_q"] - gd["exact"])) / rsd))
                    med, exact, rep_med, n_meas = {}, {}, {}, {}
                    for s, m in sets.items():
                        vals = v[m]
                        vals = vals[np.isfinite(vals)]
                        n_meas[s] = len(vals)
                        exact[s] = float(np.median(vals)) if len(vals) else np.nan
                        h = boot.hist(m, gd["bins"], gd["nb"])
                        med[s] = float(boot.quantiles(h.sum(0), gd["rep"], (0.5,))[0, 0])
                        if len(vals):  # same quantile definition (first value reaching 50 %)
                            ref = float(np.quantile(vals, 0.5, method="inverted_cdf"))
                            hist_err = max(hist_err, abs(med[s] - ref) / rsd)
                        rep_med[s] = boot.quantiles(boot.w @ h, gd["rep"], (0.5,))[:, 0]
                    with np.errstate(invalid="ignore", divide="ignore"):
                        d = (med["x_gt_y"] - med["y_gt_x"]) / rsd
                        rep_d = (rep_med["x_gt_y"] - rep_med["y_gt_x"]) / rep_rsd
                        dw = (med["both_wrong"] - med["both_correct"]) / rsd
                        rep_dw = (rep_med["both_wrong"] - rep_med["both_correct"]) / rep_rsd
                    lo, hi, und = boot.ci(rep_d)
                    wlo, whi, _ = boot.ci(rep_dw)
                    row = key | {
                        "feature": f,
                        "label": config.morphometry.features[f],
                        "n_group_measured": gd["n"],
                        **{f"n_measured_{s}": n_meas[s] for s in SET_NAMES},
                        "median_group": q50,
                        "robust_sd_group": rsd,
                        **{f"median_{s}": med[s] for s in SET_NAMES},
                        "median_group_exact": e50,
                        "robust_sd_group_exact": (e75 - e25) / 1.349,
                        **{f"median_{s}_exact": exact[s] for s in SET_NAMES},
                        "contrast": d,
                        "contrast_ci_lo": lo,
                        "contrast_ci_hi": hi,
                        "contrast_p": bootstrap_p(rep_d[np.isfinite(rep_d)]),
                        "resamples_undefined": und,
                        "difficulty": dw,
                        "difficulty_ci_lo": wlo,
                        "difficulty_ci_hi": whi,
                    }
                    for s in SET_NAMES:
                        with np.errstate(invalid="ignore", divide="ignore"):
                            rep = (rep_med[s] - rep_med_g) / rep_rsd
                        slo, shi, _ = boot.ci(rep)
                        row |= {f"{s}_vs_group": (med[s] - q50) / rsd,
                                f"{s}_vs_group_ci_lo": slo, f"{s}_vs_group_ci_hi": shi}
                    # both directions shifted the same way against the group (CIs excluding 0)
                    sx = np.sign(row["x_gt_y_vs_group"]) if row["x_gt_y_vs_group_ci_lo"] > 0 or row["x_gt_y_vs_group_ci_hi"] < 0 else 0
                    sy = np.sign(row["y_gt_x_vs_group"]) if row["y_gt_x_vs_group_ci_lo"] > 0 or row["y_gt_x_vs_group_ci_hi"] < 0 else 0
                    row["shared_shift"] = bool(sx != 0 and sx == sy)
                    rows.append(row)
                print(f"{op} {pair.name} {gname}: contrasts", flush=True)

    out = pd.DataFrame(rows)
    out["rank"] = (
        out.assign(a=-out["contrast"].abs())
        .groupby(["operating_point", "pair", "group"])["a"]
        .rank(method="first")
        .astype(int)
    )
    out["top"] = out["rank"] <= int(c.top_n)
    assert hist_err < float(c.max_histogram_error), f"histogram quantiles off by {hist_err:.3f} robust SD"
    return pd.DataFrame(set_rows), out, {
        "histogram_vs_exact_max_abs_error_in_robust_sd": hist_err,
        "reference_quantile_definition": "inverted_cdf (first value reaching q)",
        "one_bin_per_value": {g: sorted(f for (gg, f), gd in grid.items() if gg == g and gd["discrete"])
                              for g in sorted(wanted)},
    }


def component_verdict(row: pd.Series, sign: int, min_effect: float) -> str:
    d, lo, hi = sign * row["contrast"], sign * row["contrast_ci_lo"], sign * row["contrast_ci_hi"]
    lo, hi = min(lo, hi), max(lo, hi)
    if lo > 0 and d >= min_effect:
        return "supported"
    if hi < 0 and -d >= min_effect:
        return "contradicted"
    if lo > -min_effect and hi < min_effect:
        return "negligible"
    return "inconclusive"


def combine(verdicts: list[str]) -> str:
    if all(v == "supported" for v in verdicts):
        return "supported"
    if any(v in ("contradicted", "negligible") for v in verdicts):
        return "not supported"
    return "inconclusive"


def hypotheses(config: DictConfig, contrasts: pd.DataFrame) -> pd.DataFrame:
    rows = []
    min_effect = float(config.contrast.min_effect)
    for op in contrasts["operating_point"].unique():
        cop = contrasts[contrasts["operating_point"] == op]
        for h in config.hypotheses:
            per_group = []
            for gname in h.groups:
                comps = []
                for f, sign in h.expect.items():
                    r = cop[(cop["pair"] == h.pair) & (cop["group"] == gname) & (cop["feature"] == f)]
                    assert len(r) == 1, (h.id, gname, f)
                    r = r.iloc[0]
                    v = component_verdict(r, int(sign), min_effect)
                    comps.append(v)
                    rows.append({
                        "operating_point": op, "hypothesis": h.id, "statement": h.statement,
                        "pair": h.pair, "group": gname, "feature": f,
                        "label": r["label"], "predicted_sign": int(sign),
                        "contrast": r["contrast"], "ci_lo": r["contrast_ci_lo"],
                        "ci_hi": r["contrast_ci_hi"],
                        "n_x_gt_y": int(r["n_measured_x_gt_y"]),
                        "n_y_gt_x": int(r["n_measured_y_gt_x"]),
                        "shared_shift": bool(r["shared_shift"]),
                        "difficulty": r["difficulty"],
                        "component_verdict": v,
                    })
                per_group.append(combine(comps))
                for row in rows:
                    if row["operating_point"] == op and row["hypothesis"] == h.id and row["group"] == gname:
                        row["group_verdict"] = per_group[-1]
            overall = combine([
                {"supported": "supported", "not supported": "contradicted"}.get(v, v)
                for v in per_group
            ])
            for row in rows:
                if row["operating_point"] == op and row["hypothesis"] == h.id:
                    row["verdict"] = overall
    return pd.DataFrame(rows)


def fmt_ci(v: float, lo: float, hi: float, d: int = 2) -> str:
    if not np.isfinite(v):
        return "–"
    return f"{v:+.{d}f} [{lo:+.{d}f}, {hi:+.{d}f}]"


def contrast_markdown(
    config: DictConfig, sets: pd.DataFrame, con: pd.DataFrame, hyp: pd.DataFrame,
    th: dict[str, dict],
) -> str:
    lines = [
        "# Direction contrasts (PANDA Radboud test, model-independent groups)",
        "",
        "d = (median X>Y − median Y>X) / robust SD of the group (IQR / 1.349). X>Y = X correct, "
        "Y wrong, each model at its own Youden threshold (validation; run "
        f"{config.groups_reference.run[:8]}); `fixed` = {config.threshold} for every model "
        "(sensitivity). 95 % CI: stratified slide bootstrap (B = 2,000, seed 20261108). "
        "Difficulty = (median both wrong − median both correct) / robust SD. shared = X>Y and "
        "Y>X both shifted the same way against the group (CIs excluding 0).",
        "",
        "Thresholds: " + ", ".join(f"{k} {v:.4f}" for k, v in th["youden"].items()),
        "",
    ]
    for op in ("youden", "fixed"):
        lines += [f"## Operating point: {op}", ""]
        s = sets[sets["operating_point"] == op]
        lines += ["| pair | group | n group | n X>Y | n Y>X | n both correct | n both wrong |",
                  "|---|---|---:|---:|---:|---:|---:|"]
        for r in s.itertuples():
            lines.append(f"| {r.x} vs {r.y} | {r.group} | {r.n_group:,} | {r.n_x_gt_y:,} | "
                         f"{r.n_y_gt_x:,} | {r.n_both_correct:,} | {r.n_both_wrong:,} |")
        lines.append("")
        c = con[(con["operating_point"] == op) & con["top"]]
        lines += [f"### Top {config.contrast.top_n} features by |d|", "",
                  "| pair | group | feature | n X>Y / Y>X | d (X>Y − Y>X) [95 % CI] | X>Y vs group | "
                  "Y>X vs group | difficulty | shared |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for (_, _), part in c.groupby(["pair", "group"], sort=False):
            for r in part.sort_values("rank").itertuples():
                lines.append(
                    f"| {r.x} vs {r.y} | {r.group} | {r.label} | "
                    f"{r.n_measured_x_gt_y:,} / {r.n_measured_y_gt_x:,} | "
                    f"{fmt_ci(r.contrast, r.contrast_ci_lo, r.contrast_ci_hi)} | "
                    f"{r.x_gt_y_vs_group:+.2f} | {r.y_gt_x_vs_group:+.2f} | "
                    f"{fmt_ci(r.difficulty, r.difficulty_ci_lo, r.difficulty_ci_hi)} | "
                    f"{'yes' if r.shared_shift else ''} |")
        lines.append("")
        h = hyp[hyp["operating_point"] == op]
        lines += ["### Hypotheses", "",
                  "| H | group | feature | predicted | d [95 % CI] | n X>Y / Y>X | component | group | overall |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for r in h.itertuples():
            lines.append(
                f"| {r.hypothesis} | {r.group} | {r.label} | {'+' if r.predicted_sign > 0 else '−'} | "
                f"{fmt_ci(r.contrast, r.ci_lo, r.ci_hi)} | {r.n_x_gt_y:,} / {r.n_y_gt_x:,} | "
                f"{r.component_verdict} | {r.group_verdict} | {r.verdict} |")
        lines.append("")
    return "\n".join(lines)


def latex_num(v: float, d: int = 2) -> str:
    s = f"{v:+.{d}f}"
    return s.replace("-", "$-$").replace("+", "$+$")


def appendix_table(config: DictConfig, sets: pd.DataFrame, con: pd.DataFrame) -> str:
    """Draft booktabs table: one row per pair × group (at most 8), the two largest |d|.

    Features in `contrast.table.exclude` (coarse) and features measured on fewer than
    `contrast.table.min_measured` nuclei in either direction are left out of the cells.
    """
    t_cfg = config.contrast.table
    c = con[(con["operating_point"] == "youden")]
    c = c[~c["feature"].isin(list(t_cfg.exclude))
          & (c["n_measured_x_gt_y"] >= int(t_cfg.min_measured))
          & (c["n_measured_y_gt_x"] >= int(t_cfg.min_measured))]
    s = sets[sets["operating_point"] == "youden"].set_index(["pair", "group"])
    rows = []
    for (pair, group), part in c.groupby(["pair", "group"], sort=False):
        r0 = part.iloc[0]
        top = part.assign(a=-part["contrast"].abs()).sort_values("a").head(2)
        cells = [
            f"{t_cfg.labels.get(t.feature, t.label)} {latex_num(t.contrast)} "
            f"[{latex_num(t.contrast_ci_lo)}, {latex_num(t.contrast_ci_hi)}]"
            for t in top.itertuples()
        ]
        n = s.loc[(pair, group)]
        abbrev = {"shape": "S", "position only": "P", "texture": "T"}
        xy = f"{abbrev.get(r0.x, r0.x)}$>${abbrev.get(r0.y, r0.y)}"
        yx = f"{abbrev.get(r0.y, r0.y)}$>${abbrev.get(r0.x, r0.x)}"
        rows.append(
            f"{xy} vs {yx} & {group.replace('%', chr(92) + '%').replace('<', '$<$')} & "
            f"{int(n.n_x_gt_y):,} / {int(n.n_y_gt_x):,} & {cells[0]} & {cells[1]} \\\\"
        )
    assert len(rows) <= 8
    return "\n".join([
        "% Generated by postprocessing.disagreement_analysis from contrasts.csv / contrast_sets.csv",
        "% (operating_point = youden); d = (median X>Y - median Y>X) / robust SD of the group.",
        r"\begin{table}[htbp]",
        r"\centering\small",
        r"\begin{tabular}{llrll}",
        r"\toprule",
        r"Directions & Group & $n$ & Largest $|d|$ [95\,\% CI] & Second [95\,\% CI] \\",
        r"\midrule",
        *rows,
        r"\bottomrule",
        r"\end{tabular}",
        r"\caption{Direction contrasts between the information sources (PANDA Radboud test). "
        r"X$>$Y: nuclei that X classifies correctly and Y does not, each model at its own "
        r"validation Youden threshold; $n$: nuclei in X$>$Y / Y$>$X. "
        r"$d$ = (median of X$>$Y $-$ median of Y$>$X) / robust SD (IQR/1.349) of the group; "
        r"95\,\% percentile intervals from the stratified slide bootstrap ($B$ = 2{,}000). "
        r"Cells: the two features with the largest $|d|$ among those measured on at least "
        f"{int(t_cfg.min_measured)} nuclei in each direction (hematoxylin OD: random per-slide "
        r"sample only); the distance to the epithelium--stroma boundary (quantised at "
        r"1.94\,\textmu m) is not ranked.}",
        r"\label{tab:app-disagreement-contrasts}",
        r"\end{table}",
        "",
    ])


# --------------------------------------------------------------------------
# Class-level profiles (as before; own Youden thresholds)
# --------------------------------------------------------------------------


def disagreement_sets(config: DictConfig, data: dict, thresholds: dict[str, float]) -> list[dict]:
    """One entry per pair x direction: masks of the sets (all classes together)."""
    correct = correctness(data, thresholds)
    out = []
    for pair in config.pairs:
        px, py = data["p_mean"][pair.x], data["p_mean"][pair.y]
        cx, cy = correct[pair.x], correct[pair.y]
        strong = np.abs(px - py) >= config.strong_disagreement
        for first, second, mask in (
            (pair.x_short, pair.y_short, cx & ~cy),
            (pair.y_short, pair.x_short, cy & ~cx),
        ):
            out.append({
                "pair": pair.name,
                "question": pair.question,
                "direction": f"{first} > {second}",
                "forward": first == pair.x_short,
                "masks": {"all": mask, "strong": mask & strong},
            })
    return out


class Bootstrap:
    """Ratios of per-slide sums under the saved slide resamples."""

    def __init__(self, config: DictConfig, slide: NDArray, n_slides: int) -> None:
        saved = np.load(config.resamples)
        self.w = saved["multiplicities"].astype(np.float64)
        self.slide = slide
        self.n_slides = n_slides
        self.pct = (1 - config.bootstrap.ci_level) / 2 * 100

    def per_slide(self, mask: NDArray, cell: NDArray | None = None, n_cells: int = 1) -> NDArray:
        """Per-slide (x cell) counts of `mask`: n_slides x n_cells."""
        idx = self.slide[mask] * n_cells + (0 if cell is None else cell[mask])
        return np.bincount(idx, minlength=self.n_slides * n_cells).reshape(
            self.n_slides, n_cells
        ).astype(np.float64)

    def reps(self, counts: NDArray) -> NDArray:
        return self.w @ counts

    def ci(self, reps: NDArray) -> tuple[float, float]:
        lo, hi = np.nanpercentile(reps, [self.pct, 100 - self.pct])
        return float(lo), float(hi)


def profile(config: DictConfig, data: dict, thresholds: dict[str, float]) -> tuple[pd.DataFrame, ...]:
    y, group, epi = data["y"], data["group"], data["epithelial"]
    names = data["group_names"]
    n_groups = len(names)
    boot = Bootstrap(config, data["slide"], len(data["slide_ids"]))
    sets = disagreement_sets(config, data, thresholds)

    set_rows, concept_rows, epi_rows, morph_rows = [], [], [], []
    for cname, cval in CLASSES:
        in_class = y == cval
        class_g = boot.per_slide(in_class, group, n_groups)  # slides x groups
        class_n = class_g.sum(1, keepdims=True)
        class_epi = boot.per_slide(in_class & epi)
        rep_class_g, rep_class_n = boot.reps(class_g), boot.reps(class_n)
        rep_class_epi = boot.reps(class_epi)
        class_share_g = class_g.sum(0) / class_n.sum()
        with np.errstate(invalid="ignore", divide="ignore"):
            rep_class_share_g = rep_class_g / rep_class_n
            rep_class_epi_share = (rep_class_epi / rep_class_n)[:, 0]
        class_epi_share = class_epi.sum() / class_n.sum()

        # morphometry of the class: median and robust SD (IQR / 1.349), non-missing values
        class_stats = {}
        for f, v in data["features"].items():
            vals = v[in_class]
            vals = vals[~np.isnan(vals)]
            q25, q50, q75 = np.quantile(vals, [0.25, 0.5, 0.75])
            class_stats[f] = (float(q50), float((q75 - q25) / 1.349), len(vals))

        for s in sets:
            for subset in SUBSETS:
                mask = s["masks"][subset] & in_class
                key = {"pair": s["pair"], "question": s["question"],
                       "direction": s["direction"], "forward": s["forward"],
                       "true_class": cname, "subset": subset}
                set_g = boot.per_slide(mask, group, n_groups)
                set_n = set_g.sum(1, keepdims=True)
                n = int(set_n.sum())
                rep_n = boot.reps(set_n)[:, 0]
                with np.errstate(invalid="ignore", divide="ignore"):
                    rep_share = rep_n / rep_class_n[:, 0]
                set_rows.append(key | {
                    "n": n,
                    "n_class": int(class_n.sum()),
                    "share_of_class": n / float(class_n.sum()),
                    **dict(zip(("share_ci_lo", "share_ci_hi"), boot.ci(rep_share), strict=True)),
                    "n_slides": int((set_n[:, 0] > 0).sum()),
                })

                # 2. concept composition (only with the concept file)
                if data["have_concepts"]:
                    rep_set_g = boot.reps(set_g)
                    with np.errstate(invalid="ignore", divide="ignore"):
                        rep_set_share = rep_set_g / rep_n[:, None]
                        rep_enrich = rep_set_share / rep_class_share_g
                    for g, gname in enumerate(names):
                        share = set_g[:, g].sum() / n if n else np.nan
                        enrich = share / class_share_g[g] if class_share_g[g] > 0 else np.nan
                        r = rep_enrich[:, g]
                        log_r = np.log(r[np.isfinite(r) & (r > 0)])
                        concept_rows.append(key | {
                            "group": gname,
                            "n_in_set": int(set_g[:, g].sum()),
                            "share_set": share,
                            "share_class": float(class_share_g[g]),
                            "enrichment": enrich,
                            **dict(zip(("ci_lo", "ci_hi"), boot.ci(r), strict=True)),
                            "p": bootstrap_p(log_r) if len(log_r) else np.nan,
                            "resamples_undefined": int((~np.isfinite(r) | (r <= 0)).sum()),
                        })

                # 3. epithelial share
                set_epi = boot.per_slide(mask & epi)
                rep_set_epi = boot.reps(set_epi)[:, 0]
                with np.errstate(invalid="ignore", divide="ignore"):
                    rep_epi_share = rep_set_epi / rep_n
                diff = rep_epi_share - rep_class_epi_share
                ok = ~np.isnan(diff)
                epi_share = set_epi.sum() / n if n else np.nan
                epi_rows.append(key | {
                    "n": n,
                    "epithelial_share_set": epi_share,
                    **dict(zip(("set_ci_lo", "set_ci_hi"), boot.ci(rep_epi_share), strict=True)),
                    "epithelial_share_class": float(class_epi_share),
                    **dict(zip(("class_ci_lo", "class_ci_hi"),
                               boot.ci(rep_class_epi_share), strict=True)),
                    "difference": epi_share - class_epi_share,
                    **dict(zip(("diff_ci_lo", "diff_ci_hi"), boot.ci(diff), strict=True)),
                    "p": bootstrap_p(diff[ok]) if ok.any() and cval == 0 else np.nan,
                })

                # 4. morphometry
                rows = []
                for f, v in data["features"].items():
                    vals = v[mask]
                    vals = vals[~np.isnan(vals)]
                    med_c, sd_c, _ = class_stats[f]
                    med_s = float(np.median(vals)) if len(vals) else np.nan
                    rows.append(key | {
                        "feature": f,
                        "label": config.morphometry.features[f],
                        "n_measured": len(vals),
                        "median_set": med_s,
                        "median_class": med_c,
                        "robust_sd_class": sd_c,
                        "std_difference": (med_s - med_c) / sd_c,
                    })
                order = np.argsort([-abs(r["std_difference"]) if np.isfinite(r["std_difference"])
                                    else 0 for r in rows], kind="stable")
                for rank, i in enumerate(order, 1):
                    rows[i]["rank"] = rank
                    rows[i]["top"] = rank <= config.morphometry.top_n
                morph_rows += rows
        print(f"{cname}: profiled", flush=True)

    return (pd.DataFrame(set_rows), pd.DataFrame(concept_rows), pd.DataFrame(epi_rows),
            pd.DataFrame(morph_rows))


def fmt_ci_plain(v: float, lo: float, hi: float, d: int = 2) -> str:
    if not np.isfinite(v):
        return "–"
    return f"{v:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]"


def markdown(config: DictConfig, sets: pd.DataFrame, concepts: pd.DataFrame,
             epi: pd.DataFrame, morph: pd.DataFrame) -> str:
    lines = [
        "# Disagreement profiles (PANDA Radboud test, all nuclei)",
        "",
        "Each configuration at its own Youden threshold (seed-mean validation probability, run "
        f"{config.groups_reference.run[:8]}); seed-mean test probabilities (3 seeds). X > Y = X "
        f"correct, Y wrong. Strong = |p_X − p_Y| ≥ {config.strong_disagreement}. 95 % CIs: "
        "stratified slide bootstrap (B = 2,000, seed 20261108). Enrichment = share in the set / "
        "share in the class. Morphometry: (median_set − median_class) / (IQR_class / 1.349).",
        "",
    ]
    for pair in config.pairs:
        lines += [f"## {pair.x_short} vs {pair.y_short} ({pair.question})", ""]
        s = sets[sets["pair"] == pair.name]
        lines += ["### Set sizes", "",
                  "| set | class | subset | n | share of class [95 % CI] | slides |",
                  "|---|---|---|---:|---|---:|"]
        for r in s.itertuples():
            lines.append(f"| {r.direction} | {r.true_class} | {r.subset} | {r.n:,} | "
                         f"{fmt_ci_plain(100 * r.share_of_class, 100 * r.share_ci_lo, 100 * r.share_ci_hi)} % | {r.n_slides} |")
        lines.append("")
        if len(concepts):
            for subset in SUBSETS:
                c = concepts[(concepts["pair"] == pair.name) & (concepts["subset"] == subset)]
                lines += [f"### Dominant-concept enrichment ({subset})", "",
                          "Cells: share in set % / share in class % / enrichment [95 % CI].", ""]
                cols = list(c[["direction", "true_class"]].drop_duplicates().itertuples(index=False))
                lines.append("| concept | " + " | ".join(f"{d}, {k}" for d, k in cols) + " |")
                lines.append("|---|" + "---|" * len(cols))
                for g in c["group"].unique():
                    cells = []
                    for d, k in cols:
                        r = c[(c["group"] == g) & (c["direction"] == d) & (c["true_class"] == k)].iloc[0]
                        cells.append(f"{100 * r.share_set:.1f} / {100 * r.share_class:.1f} / "
                                     f"{fmt_ci_plain(r.enrichment, r.ci_lo, r.ci_hi)}")
                    lines.append(f"| {g} | " + " | ".join(cells) + " |")
                lines.append("")
        e = epi[epi["pair"] == pair.name]
        lines += ["### Epithelial share", "",
                  "| set | class | subset | n | set % [95 % CI] | class % [95 % CI] | difference pp [95 % CI] |",
                  "|---|---|---|---:|---|---|---|"]
        for r in e.itertuples():
            lines.append(
                f"| {r.direction} | {r.true_class} | {r.subset} | {r.n:,} | "
                f"{fmt_ci_plain(100 * r.epithelial_share_set, 100 * r.set_ci_lo, 100 * r.set_ci_hi, 1)} | "
                f"{fmt_ci_plain(100 * r.epithelial_share_class, 100 * r.class_ci_lo, 100 * r.class_ci_hi, 1)} | "
                f"{fmt_ci_plain(100 * r.difference, 100 * r.diff_ci_lo, 100 * r.diff_ci_hi, 1)} |")
        lines.append("")
        m = morph[(morph["pair"] == pair.name) & morph["top"]]
        lines += ["### Morphometry: top 5 standardized median differences", "",
                  "| set | class | subset | top 5 (standardized difference) |",
                  "|---|---|---|---|"]
        for (d, k, sub), part in m.groupby(["direction", "true_class", "subset"], sort=False):
            part = part.sort_values("rank")
            cells = ", ".join(f"{r.label} {r.std_difference:+.2f}" for r in part.itertuples())
            lines.append(f"| {d} | {k} | {sub} | {cells} |")
        lines.append("")
    return "\n".join(lines)


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------


def compute(config: DictConfig) -> tuple[Path, dict]:
    out = Path(config.out_dir)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    data = load_inputs(config)
    th = operating_thresholds(config, list(data["p_mean"]))
    pd.DataFrame(
        [{"configuration": n, "youden": th["youden"][n], "fixed": th["fixed"][n]} for n in th["youden"]]
    ).to_csv(out / "thresholds.csv", index=False)

    groups = model_free_groups(config, data)
    group_checks = check_groups(config, groups, correctness(data, th["youden"]))

    c_sets, con, hist_checks = contrast_tables(config, data, groups, th)
    hyp = hypotheses(config, con)
    c_sets.to_csv(out / "contrast_sets.csv", index=False)
    con.to_csv(out / "contrasts.csv", index=False)
    hyp.to_csv(out / "hypotheses.csv", index=False)
    (out / "contrasts.md").write_text(contrast_markdown(config, c_sets, con, hyp, th))
    (out / "appendix_table.tex").write_text(appendix_table(config, c_sets, con))

    sets, concepts, epi, morph = profile(config, data, th["youden"])
    sets.to_csv(out / "sets.csv", index=False)
    if len(concepts):
        concepts.to_csv(out / "concepts.csv", index=False)
    epi.to_csv(out / "epithelium.csv", index=False)
    morph.to_csv(out / "morphometry.csv", index=False)
    (out / "tables.md").write_text(markdown(config, sets, concepts, epi, morph))

    checks = {
        "nuclei": len(data["y"]),
        "slides": len(data["slide_ids"]),
        "carcinoma_nuclei": int(data["y"].sum()),
        "carcinoma_slide_nuclei_without_label_row": data["labels_missing"],
        "concepts": data["group_names"] if data["have_concepts"] else "not mounted; skipped",
        "epithelial_nuclei": int(data["epithelial"].sum()),
        "epithelial_count_identical_to": config.epithelium_run,
        **data["checks"],
        "groups": group_checks,
        "group_sizes": {g: int(v["mask"].sum()) for g, v in groups.items()},
        "contrast_histogram": hist_checks,
        "morphometry_rows_matched": "XAI index rows matched to the predictions by (slide, "
        "nucleus key); labels identical on every nucleus",
        "morphometry_measured": {f: int((~np.isnan(v)).sum()) for f, v in data["features"].items()},
        "thresholds": th,
        "strong_disagreement": float(config.strong_disagreement),
        "configurations": configurations(config),
        "resamples": str(config.resamples),
        "accuracy_at_operating_point": {
            op: {n: float(((p >= t[n]) == (data["y"] == 1)).mean()) for n, p in data["p_mean"].items()}
            for op, t in th.items()
        },
    }
    (out / "checks.json").write_text(json.dumps(checks, indent=1, default=str))

    if len(concepts):
        from visualization.disagreement_figure import save_disagreement_figures

        figure_dirs = [out / "figures"]
        if config.get("repo_figures_dir"):
            figure_dirs.append(Path(config.repo_figures_dir))
        save_disagreement_figures(out, figure_dirs)
    return out, checks


OUTPUTS = ("contrast_sets.csv", "contrasts.csv", "hypotheses.csv", "contrasts.md",
           "appendix_table.tex", "thresholds.csv", "sets.csv", "concepts.csv", "epithelium.csv",
           "morphometry.csv", "tables.md", "checks.json")


@autolog
def logged(config: DictConfig, logger: MLFlowLogger) -> None:
    tag_parent_run(logger.run_id, config.parent_run_id)
    client = logger.experiment
    client.set_tag(logger.run_id, "code_commit", code_commit())
    for key, value in config.links.items():
        client.set_tag(logger.run_id, key, value)
    out, _ = compute(config)

    metrics = {}
    for r in pd.read_csv(out / "contrast_sets.csv").itertuples():
        stem = f"{r.operating_point}/{r.pair}/{metric_slug(r.group)}"
        metrics[f"{stem}/n_x_gt_y"] = float(r.n_x_gt_y)
        metrics[f"{stem}/n_y_gt_x"] = float(r.n_y_gt_x)
    for r in pd.read_csv(out / "hypotheses.csv").itertuples():
        if r.operating_point == "youden":
            metrics[f"hypothesis/{r.hypothesis}/{metric_slug(r.group)}/{r.feature}/d"] = float(r.contrast)
    logger.log_metrics(metrics)
    for name in OUTPUTS:
        if (out / name).exists():
            logger.log_artifact(str(out / name))
    for f in sorted((out / "figures").glob("res_disagreement_*")):
        logger.log_artifact(str(f), "figures")
    for source in SOURCES:
        logger.log_artifact(str(REPO / source), "code")
    (out / "config-resolved.yaml").write_text(OmegaConf.to_yaml(config, resolve=True))
    logger.log_artifact(str(out / "config-resolved.yaml"), "code")


def metric_slug(text: str) -> str:
    return (text.replace("< ", "lt").replace("> ", "gt").replace(" %", "pct")
            .replace("–", "-").replace(" ", "_"))


@with_cli_args(["+postprocessing=disagreement_analysis"])
@hydra.main(config_path="../configs", config_name="postprocessing", version_base=None)
def main(config: DictConfig) -> None:
    if config.compute_only:
        compute(config)
    else:
        logged(config)


if __name__ == "__main__":
    main()
