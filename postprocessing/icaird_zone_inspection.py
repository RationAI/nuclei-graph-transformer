# ruff: noqa: RUF001, RUF002, RUF003, ISC004  (µ, ≥, × and dashes in text are intended)
"""Where does the iCAIRD nucleus model call carcinoma? Zones, operating point and boundary distance.

Model: Shape + RoVE + k-NN (k = 24), the seed mean of the three seeds' probabilities (stored test
predictions of tab:res-nucleus, run b973c17b; seed 2 at epoch 687). Operating point: the Youden
threshold of the seed-mean probability on the validation nuclei (checks.json of b973c17b).

Zones per positive test slide (the 60 re-annotated slides), with the inside rule of the
re-annotation labels (≥ `inside_fraction` of the 64 polygon vertices inside a region):
    zone 1 = inside the pathologist's regions (must reproduce annot_label = 1 exactly);
    zone 2 = inside the coarse dataset annotation (high grade ∪ malignant, the regions the training
             labels come from), not zone 1;
    zone 3 = neither, and the centroid inside the tissue mask (others are counted, not used).
Negative test slides (normal / inflammation): zone N, every nucleus. Low-grade test slides (CIN 1,
HPV; no table holds them): predicted with the three checkpoints by `lowgrade_job` + a GPU; analysed
separately when the predictions exist.

Outputs in `out_dir` (slides named by subcategory and index, no slide ids): zone_counts.csv,
score_distribution.csv, positive_share.csv, negative_slides.csv, lowgrade_slides.csv,
per_slide.csv, distance_curve.csv, heatmap_selection.csv, report.md, checks.json,
figures/icaird_zone_distance.{pdf,png}. Not logged: cache/ (per nucleus) and private/ (index ->
slide id, for the heatmap report).

Bootstrap: slide resampling with the saved resamples of b973c17b (B = 2,000, seed 20261108,
stratified positive / negative) for iCAIRD test, those of the Radboud Q2 run for Radboud, and
fresh resamples (same seed) for the low-grade slides; percentile CIs. Distance curve: median of the
pooled nucleus scores per 25 µm bin of the signed centroid distance to the regions' boundary
(negative inside); the band is the bootstrap percentile interval of that median, computed on a
score grid. Radboud reference: the same model type (shape k-NN + RoVE, seed mean of three seeds)
around the carcinoma regions of the PANDA gland masks (G3–5 after a 50 µm closing; signed distances
of focus_size_analysis_radboud).

Follow-up (stages=[followup], appended to the zone-inspection run under followup/): the validation
Youden threshold recomputed; a second threshold t2 = 95th percentile of the validation negative-slide
nuclei, with the zone shares at both thresholds; per positive slide the lesion extent (nuclei in the
coarse annotation, their share of the slide) against zone-1 detection, Spearman ρ with slide-bootstrap
CIs (all 60 and per subcategory); figure figures/icaird_scores.{pdf,png} (lesional scores by subcategory
and extent bin, negative slides).

Usage: uv run -m postprocessing.icaird_zone_inspection [stages=[lowgrade_job]] [compute_only=true]
       uv run -m postprocessing.icaird_zone_inspection "stages=[followup]"
"""

import hashlib
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import hydra
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import shapely
import tifffile
from mlflow.artifacts import download_artifacts
from numpy.typing import NDArray
from omegaconf import DictConfig, OmegaConf
from openslide import OpenSlide
from rationai.mlkit import autolog, with_cli_args
from rationai.mlkit.lightning.loggers import MLFlowLogger
from ratiopath.parsers import GeoJSONParser
from tqdm import tqdm

from nuclei_graph.mlflow_utils import tag_parent_run
from postprocessing.bootstrap_sources import nucleus_keys
from preprocessing.reannotation_labels_icaird_cervix import load_regions


REPO = Path(__file__).resolve().parents[1]
SOURCES = (
    "postprocessing/icaird_zone_inspection.py",
    "configs/postprocessing/icaird_zone_inspection.yaml",
    "visualization/icaird_zone_distance_figure.py",
)
SUBTYPES = {  # subcategory -> display name, page order
    "cin2": "CIN 2",
    "cin3": "CIN 3",
    "squamous_carcinoma": "SCC",
    "adenocarcinoma": "Adenocarcinoma",
    "cgin": "CGIN",
    "other": "Other",
}
LOW_GRADE = {"cin1": "CIN 1", "hpv": "HPV"}
ZONES = {
    1: "1: pathologist's regions",
    2: "2: coarse annotation only",
    3: "3: outside the coarse annotation",
    4: "N: negative slides",
}
EXCLUDED = 0  # zone-3 candidate outside the tissue mask


def code_commit() -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True, cwd=REPO
    ).stdout.strip()


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# --------------------------------------------------------------------------
# Slides
# --------------------------------------------------------------------------


def test_slides(config: DictConfig) -> pd.DataFrame:
    """The 245 test slides sorted by id (= the row order of predictions and resamples), named."""
    slides = pd.read_parquet(config.test_slides).sort_values("slide_id", ignore_index=True)
    assert len(slides) == 245 and slides["is_carcinoma"].sum() == 60
    assert set(slides.loc[slides["is_carcinoma"], "subcategory"]) == set(SUBTYPES)
    return name_slides(slides)


def name_slides(slides: pd.DataFrame) -> pd.DataFrame:
    """`name` = display subcategory + index within it (slide-id order), e.g. "CIN 3 #4"."""
    labels = {**SUBTYPES, **LOW_GRADE, "normal_inflammation": "Negative"}
    idx = slides.groupby("subcategory").cumcount() + 1
    slides = slides.copy()
    slides["name"] = slides["subcategory"].map(labels) + " #" + idx.astype(str)
    return slides


def read_tiff_level0(path: Path) -> NDArray:
    with tifffile.TiffFile(path) as tf:
        return tf.pages[0].asarray()


# --------------------------------------------------------------------------
# Stage lowgrade_job
# --------------------------------------------------------------------------


def lowgrade_job(config: DictConfig) -> Path:
    """Slide table (as the mapping's test table) and inference job of the low-grade test slides."""
    lg = config.lowgrade
    excluded = pd.read_csv(download_artifacts(lg.mapping_excluded_uri))
    rows = excluded[(excluded["split"] == "test") & (excluded["category"] == "low_grade")]
    blurred = rows["reason"].str.contains("qc: blur|no nuclei")
    ids = sorted(rows.loc[~blurred, "slide_id"])
    index = pd.read_csv(lg.index_csv)
    index["slide_id"] = index["slide"].str.removesuffix(".isyntax")
    index = index.set_index("slide_id")
    test = pd.read_parquet(config.test_slides)
    nuclei_dir = Path(test["slide_nuclei_path"].iloc[0]).parent
    slides_dir = Path(test["slide_path"].iloc[0]).parent

    def row(sid: str) -> dict:
        path = nuclei_dir / f"slide_id={sid}"
        with OpenSlide(slides_dir / f"{sid}.tiff") as s:
            mpp_x, mpp_y = (float(s.properties[f"openslide.mpp-{a}"]) for a in "xy")
        return {
            "slide_id": sid,
            "slide_path": str(slides_dir / f"{sid}.tiff"),
            "slide_nuclei_path": str(path),
            "nuclei_count": sum(pq.ParquetFile(f).metadata.num_rows for f in path.glob("*.parquet")),
            "is_carcinoma": False,
            "category": "low_grade",
            "subcategory": index.at[sid, "subcategory"],
            "mpp_x": mpp_x,
            "mpp_y": mpp_y,
        }

    with ThreadPoolExecutor(config.workers) as pool:
        table = pd.DataFrame(list(pool.map(row, ids)))
    table["nuclei_count"] = table["nuclei_count"].astype("Int64")
    assert (table["nuclei_count"] > 0).all() and set(table["subcategory"]) <= set(LOW_GRADE)
    out = Path(lg.inference_dir)
    slides_path = out / "lowgrade_test_slides.parquet"
    table.to_parquet(slides_path, index=False)
    job = {
        "slides": str(slides_path),
        "runs": [
            {
                "checkpoint": str(
                    Path(lg.checkpoints_dir) / r.run / "checkpoints" / r.checkpoint / "checkpoint.ckpt"
                ),
                "config": str(Path(lg.configs_dir) / r.run / "config-resolved.yaml"),
            }
            for r in lg.training_runs
        ],
        "outputs": [str(out / f"{r.run}_lowgrade_test.parquet") for r in lg.training_runs],
        "device": "cuda",
    }
    for r in job["runs"]:
        assert Path(r["checkpoint"]).exists() and Path(r["config"]).exists(), r
    job_path = out / "lowgrade_test_job.json"
    job_path.write_text(json.dumps(job, indent=1))
    print(
        f"{len(table)} low-grade test slides ({table['subcategory'].value_counts().to_dict()}), "
        f"{int(table['nuclei_count'].sum()):,} nuclei; {int(blurred.sum())} blur-excluded -> {job_path}"
    )
    return job_path


def lowgrade_outputs(config: DictConfig) -> list[Path]:
    d = Path(config.lowgrade.inference_dir)
    return [d / f"{r.run}_lowgrade_test.parquet" for r in config.lowgrade.training_runs]


# --------------------------------------------------------------------------
# Stage zones
# --------------------------------------------------------------------------


def vertex_fraction(geom: shapely.Geometry, vertices: NDArray) -> NDArray:
    """Share of each nucleus's vertices inside `geom` (vertices: (n, 64, 2), level-0 px)."""
    if geom.is_empty:
        return np.zeros(len(vertices))
    shapely.prepare(geom)
    inside = shapely.contains_xy(geom, vertices[..., 0].ravel(), vertices[..., 1].ravel())
    return inside.reshape(vertices.shape[:2]).mean(1)


def slide_zones(job: dict) -> dict:
    """Zone and signed distance of every nucleus of one positive slide -> cache/<row>.parquet."""
    s = job["row"]
    done = Path(job["out"]).with_suffix(".json")  # resumable: checks written last
    if done.exists() and Path(job["out"]).exists():
        return json.loads(done.read_text())
    nuclei = pd.read_parquet(job["nuclei_path"], columns=["id", "polygon", "centroid"])
    nuclei = nuclei.sort_values("id", ignore_index=True)
    vertices = np.stack(nuclei["polygon"].to_numpy()).reshape(len(nuclei), -1, 2)
    cent = np.stack(nuclei["centroid"].to_numpy())

    regions = load_regions(Path(job["regions_path"]))
    parser = GeoJSONParser(job["annotation_path"])
    polygons = list(parser.get_polygons(classification_name=job["coarse_classes"]))
    coarse = shapely.union_all(polygons) if polygons else shapely.Polygon()

    thr = job["inside_fraction"]
    in_regions = vertex_fraction(regions, vertices) >= thr
    in_coarse = vertex_fraction(coarse, vertices) >= thr
    labels = pd.read_parquet(job["labels_path"], columns=["id", "annot_label"])
    labels = labels.sort_values("id", ignore_index=True)
    assert np.array_equal(labels["id"].to_numpy(), nuclei["id"].to_numpy()), "label ids != nuclei"
    label_mismatch = int((in_regions != (labels["annot_label"].to_numpy() == 1)).sum())

    tissue = read_tiff_level0(Path(job["tissue_path"])) > 0
    with OpenSlide(job["slide_path"]) as slide:
        w, h = slide.dimensions
    ty = np.clip((cent[:, 1] * tissue.shape[0] / h).astype(int), 0, tissue.shape[0] - 1)
    tx = np.clip((cent[:, 0] * tissue.shape[1] / w).astype(int), 0, tissue.shape[1] - 1)
    in_tissue = tissue[ty, tx]

    zone = np.where(in_regions, 1, np.where(in_coarse, 2, np.where(in_tissue, 3, EXCLUDED)))

    # signed centroid distance to the regions' boundary, µm (negative inside); NaN beyond range
    mpp = job["mpp"]
    reach = (job["max_um"] + job["bin_um"]) / mpp
    x0, y0, x1, y1 = regions.bounds
    near = (cent[:, 0] > x0 - reach) & (cent[:, 0] < x1 + reach)
    near &= (cent[:, 1] > y0 - reach) & (cent[:, 1] < y1 + reach)
    sd = np.full(len(nuclei), np.nan, np.float32)
    pts = shapely.points(cent[near])
    dist = shapely.distance(regions.boundary, pts)
    inside = shapely.contains_xy(regions, cent[near, 0], cent[near, 1])
    sd[near] = np.where(inside, -dist, dist) * mpp

    pd.DataFrame(
        {"key": nucleus_keys(nuclei["id"]), "zone": zone.astype(np.int8), "sd_um": sd,
         "in_coarse": in_coarse, "in_tissue": in_tissue}
    ).to_parquet(Path(job["out"]), index=False)
    checks = {
        "row": s,
        "nuclei": len(nuclei),
        "label_mismatch": label_mismatch,
        "zone1": int((zone == 1).sum()),
        "zone1_outside_coarse": int((in_regions & ~in_coarse).sum()),
        "zone2": int((zone == 2).sum()),
        "zone3": int((zone == 3).sum()),
        "outside_tissue_excluded": int((zone == EXCLUDED).sum()),
        "outside_tissue_all": int((~in_tissue).sum()),
        "coarse_polygons": len(polygons),
        "coarse_area_mm2": coarse.area * mpp**2 / 1e6,
        "regions_area_mm2": regions.area * mpp**2 / 1e6,
        "regions_outside_coarse_mm2": shapely.difference(regions, coarse).area * mpp**2 / 1e6,
    }
    done.write_text(json.dumps(checks))
    return checks


def compute_zones(config: DictConfig, slides: pd.DataFrame) -> pd.DataFrame:
    cache = Path(config.out_dir) / "cache" / "zones"
    cache.mkdir(parents=True, exist_ok=True)
    tissue_dir = Path(config.out_dir) / "cache" / "tissue"
    pos = slides[slides["is_carcinoma"]]
    jobs = []
    for s, r in pos.iterrows():
        tissue = Path(
            download_artifacts(f"{config.tissue_masks}/{r.slide_id}.tiff", dst_path=str(tissue_dir))
        )
        jobs.append(
            {
                "row": int(s),
                "nuclei_path": r.slide_nuclei_path,
                "slide_path": r.slide_path,
                "regions_path": str(Path(config.regions_dir) / f"{r.slide_id}.tiff.json"),
                "annotation_path": str(Path(config.annotations_dir) / f"{r.slide_id}.txt"),
                "labels_path": str(Path(config.reannotation_labels) / f"{r.slide_id}.parquet"),
                "tissue_path": str(tissue),
                "coarse_classes": config.coarse_classes,
                "inside_fraction": float(config.inside_fraction),
                "mpp": float(r.mpp_x),
                "max_um": float(config.distance.max_um),
                "bin_um": float(config.distance.bin_um),
                "out": str(cache / f"{s}.parquet"),
            }
        )
        assert abs(r.mpp_x - r.mpp_y) < 1e-9
    with ProcessPoolExecutor(config.workers) as pool:
        checks = list(tqdm(pool.map(slide_zones, jobs), total=len(jobs), desc="zones"))
    table = pd.DataFrame(checks).sort_values("row", ignore_index=True)
    table.to_csv(Path(config.out_dir) / "cache" / "zone_checks.csv", index=False)
    assert (table["label_mismatch"] == 0).all(), "zone 1 != annot_label on some slide"
    return table


# --------------------------------------------------------------------------
# Stage analysis
# --------------------------------------------------------------------------


def seed_mean(frames: list[pd.DataFrame]) -> tuple[NDArray, NDArray, NDArray]:
    """(slide, key, mean p) of seed frames with identical (slide, key) rows."""
    first = frames[0]
    for f in frames[1:]:
        assert np.array_equal(f["slide"].to_numpy(), first["slide"].to_numpy())
        assert np.array_equal(f["key"].to_numpy(), first["key"].to_numpy())
    p = np.stack([f["p"].to_numpy() for f in frames]).astype(np.float64).mean(0)
    return first["slide"].to_numpy().astype(np.int64), first["key"].to_numpy(), p


def quantile_row(p: NDArray) -> dict:
    q = np.quantile(p, [0.05, 0.25, 0.5, 0.75, 0.95]) if len(p) else [np.nan] * 5
    return {"nuclei": len(p), "p05": q[0], "q25": q[1], "median": q[2], "q75": q[3], "p95": q[4]}


def ratio_ci(k: NDArray, n: NDArray, weights: NDArray, level: float) -> tuple[float, float, float]:
    """Pooled share sum(k) / sum(n) and its bootstrap percentile CI (weights: resamples × slides)."""
    with np.errstate(invalid="ignore"):
        rep = (weights @ k) / (weights @ n)
    a = (1 - level) / 2 * 100
    lo, hi = np.nanpercentile(rep, [a, 100 - a])
    return float(k.sum() / n.sum()), float(lo), float(hi)


def binned_medians(
    sd: NDArray, p: NDArray, slide: NDArray, n_slides: int, weights: NDArray, cfg: DictConfig, level: float
) -> pd.DataFrame:
    """Median score per distance bin: exact pooled point estimate, bootstrap band on a score grid."""
    edges = np.arange(-cfg.max_um, cfg.max_um + cfg.bin_um / 2, cfg.bin_um)
    nb, g = len(edges) - 1, int(cfg.score_bins)
    keep = np.isfinite(sd) & (sd >= edges[0]) & (sd < edges[-1])
    b = np.digitize(sd[keep], edges) - 1
    ps, ss = p[keep], slide[keep]
    gi = np.clip((ps * g).astype(np.int64), 0, g - 1)
    hist = np.zeros((n_slides, nb * g), np.float32)
    np.add.at(hist, (ss, b * g + gi), 1)
    a = (1 - level) / 2 * 100
    lo, hi = np.full(nb, np.nan), np.full(nb, np.nan)
    meds = np.empty((len(weights), nb))
    for c in range(0, len(weights), 100):
        counts = (weights[c : c + 100].astype(np.float32) @ hist).reshape(-1, nb, g)
        cum = np.cumsum(counts, axis=2)
        total = cum[:, :, -1:]
        idx = (cum >= total / 2).argmax(axis=2)
        meds[c : c + 100] = np.where(total[:, :, 0] > 0, (idx + 0.5) / g, np.nan)
    with np.errstate(invalid="ignore"):
        lo, hi = np.nanpercentile(meds, [a, 100 - a], axis=0)
    rows = []
    for i in range(nb):
        m = b == i
        rows.append(
            {
                "bin_lo_um": edges[i],
                "bin_hi_um": edges[i + 1],
                "nuclei": int(m.sum()),
                "slides": len(np.unique(ss[m])),
                "median": float(np.median(ps[m])) if m.any() else np.nan,
                "ci_lo": float(lo[i]),
                "ci_hi": float(hi[i]),
            }
        )
    return pd.DataFrame(rows)


def radboud_curve(config: DictConfig, level: float) -> tuple[pd.DataFrame, dict]:
    rb = config.radboud
    slides = pd.read_parquet(download_artifacts(rb.slides_uri))
    slides = slides.sort_values("slide_id", ignore_index=True)
    frames = [pd.read_parquet(Path(rb.predictions_dir) / f"{r}.parquet") for r in rb.eval_runs]
    slide, key, p = seed_mean(frames)
    geo = pd.concat(
        [
            pd.read_parquet(Path(rb.geometry_dir) / f"{sid}.parquet", columns=["slide", "key", rb.sd_column])
            for sid in tqdm(slides["slide_id"], desc="radboud geometry")
        ],
        ignore_index=True,
    )
    assert np.array_equal(geo["slide"].to_numpy(), slide) and np.array_equal(geo["key"].to_numpy(), key)
    sd = -geo[rb.sd_column].to_numpy(np.float64)  # focus geometry: + inside; here negative inside
    has_carcinoma = np.zeros(len(slides), bool)
    has_carcinoma[np.unique(slide[np.isfinite(sd)])] = True
    z = np.load(rb.resamples, allow_pickle=True)
    assert np.array_equal(z["slide_ids"], slides["slide_id"].to_numpy())
    weights = z["multiplicities"][:, has_carcinoma]
    remap = np.cumsum(has_carcinoma) - 1
    m = has_carcinoma[slide]
    curve = binned_medians(sd[m], p[m], remap[slide[m]], int(has_carcinoma.sum()), weights, config.distance, level)
    info = {"slides": len(slides), "slides_with_carcinoma": int(has_carcinoma.sum()),
            "nuclei_on_carcinoma_slides": int(m.sum())}
    return curve, info


def share_table(
    groups: dict[str, NDArray], zones: tuple[int, ...], k: NDArray, n: NDArray, weights: NDArray, level: float
) -> pd.DataFrame:
    """Share >= t per (group, zone): k, n are (slides, 4) counts; groups map name -> slide mask."""
    rows = []
    for gname, sel in groups.items():
        for z in zones:
            zname = ZONES[z]
            nz = n[:, z - 1] * sel
            if nz.sum() == 0:
                continue
            share, lo, hi = ratio_ci(k[:, z - 1] * sel, nz, weights, level)
            rows.append({"group": gname, "zone": zname, "slides": int((nz > 0).sum()),
                         "nuclei": int(nz.sum()), "share": share, "ci_lo": lo, "ci_hi": hi})
    return pd.DataFrame(rows)


def per_slide_shares(names: NDArray, k: NDArray, n: NDArray) -> pd.DataFrame:
    d = pd.DataFrame({"slide": names, "nuclei": n, "called": k})
    d["share"] = d["called"] / d["nuclei"]
    return d


def summary_of_shares(d: pd.DataFrame, weights: NDArray, level: float, group: str) -> dict:
    share, lo, hi = ratio_ci(d["called"].to_numpy(float), d["nuclei"].to_numpy(float), weights, level)
    s = d["share"]
    return {"group": group, "slides": len(d), "nuclei": int(d["nuclei"].sum()),
            "pooled_share": share, "ci_lo": lo, "ci_hi": hi,
            "median_slide": s.median(), "q25_slide": s.quantile(0.25), "q75_slide": s.quantile(0.75),
            "p90_slide": s.quantile(0.9), "max_slide": s.max(),
            "slides_gt_5pct": int((s > 0.05).sum()), "slides_gt_20pct": int((s > 0.2).sum())}


def youden_t(config: DictConfig) -> float:
    node = json.loads((Path(config.results_dir) / "checks.json").read_text())
    for part in config.threshold_key.split("."):
        node = node[part]
    return float(node)


def load_test(config: DictConfig, slides: pd.DataFrame) -> dict[str, NDArray]:
    """Seed-mean test predictions with zone, signed distance and in_coarse per nucleus."""
    out = Path(config.out_dir)
    slide, key, p = seed_mean([pd.read_parquet(f) for f in config.test_predictions])
    zone = np.full(len(p), 4, np.int8)  # negative slides = 4 (N)
    sd = np.full(len(p), np.nan)
    in_coarse = np.zeros(len(p), bool)
    bounds = np.searchsorted(slide, np.arange(len(slides) + 1))
    for s in np.flatnonzero(slides["is_carcinoma"].to_numpy()):
        c = pd.read_parquet(out / "cache" / "zones" / f"{s}.parquet")
        lo, hi = bounds[s], bounds[s + 1]
        assert np.array_equal(np.sort(c["key"].to_numpy()), key[lo:hi]), f"row {s}: keys != predictions"
        c = c.sort_values("key")
        zone[lo:hi] = c["zone"].to_numpy()
        sd[lo:hi] = c["sd_um"].to_numpy()
        in_coarse[lo:hi] = c["in_coarse"].to_numpy()
    return {"slide": slide, "key": key, "p": p, "zone": zone, "sd": sd, "in_coarse": in_coarse}


def zone_counts(slide: NDArray, zone: NDArray, called: NDArray, n_slides: int) -> tuple[NDArray, NDArray]:
    """(n, k): nuclei and nuclei called per slide and zone (slides × 4; excluded nuclei left out)."""
    use = zone != EXCLUDED
    n = np.zeros((n_slides, 4))
    k = np.zeros((n_slides, 4))
    np.add.at(n, (slide[use], zone[use] - 1), 1)
    np.add.at(k, (slide[use], zone[use] - 1), called[use])
    return n, k


def analysis(config: DictConfig, slides: pd.DataFrame, zone_checks: pd.DataFrame) -> dict:
    out = Path(config.out_dir)
    level = float(config.ci_level)
    t = youden_t(config)
    test = load_test(config, slides)
    slide, p, zone, sd = test["slide"], test["p"], test["zone"], test["sd"]
    n_slides = len(slides)
    pos_rows = np.flatnonzero(slides["is_carcinoma"].to_numpy())
    use = zone != EXCLUDED
    n, k = zone_counts(slide, zone, p >= t, n_slides)
    weights = np.load(config.resamples)["multiplicities"].astype(np.float64)
    assert weights.shape[1] == n_slides

    sub = slides["subcategory"].to_numpy()
    groups = {"All positive slides": slides["is_carcinoma"].to_numpy()}
    groups |= {label: sub == code for code, label in SUBTYPES.items()}
    neg = ~slides["is_carcinoma"].to_numpy()

    # 1. score distributions and counts
    dist_rows = []
    for gname, sel in groups.items():
        for z, zname in ZONES.items():
            if z == 4 and gname != "All positive slides":
                continue
            m = use & (zone == z) & (sel[slide] if z != 4 else neg[slide])
            row = {"group": gname if z != 4 else "Negative slides", "zone": zname,
                   "slides": len(np.unique(slide[m]))} | quantile_row(p[m])
            dist_rows.append(row)
    dist = pd.DataFrame(dist_rows)
    dist.to_csv(out / "score_distribution.csv", index=False)

    # 2. share called positive at t
    shares = pd.concat(
        [share_table(groups, (1, 2, 3), k, n, weights, level),
         share_table({"Negative slides": neg}, (4,), k, n, weights, level)],
        ignore_index=True,
    )
    shares.to_csv(out / "positive_share.csv", index=False)

    names = slides["name"].to_numpy()
    neg_d = per_slide_shares(names[neg], k[neg, 3], n[neg, 3])
    neg_d.sort_values("share", ascending=False).to_csv(out / "negative_slides.csv", index=False)
    share_summary = [summary_of_shares(neg_d, weights[:, neg], level, "Negative (normal / inflammation)")]

    # low grade (separately; when the GPU inference has run)
    lowgrade_info: dict = {"status": "pending: predictions missing (run stage lowgrade_job's job on a GPU)"}
    outputs = lowgrade_outputs(config)
    if all(f.exists() for f in outputs):
        lg_slides = name_slides(pd.read_parquet(Path(config.lowgrade.inference_dir) / "lowgrade_test_slides.parquet"))
        ls, _, lp = seed_mean([pd.read_parquet(f) for f in outputs])
        nn_ = np.bincount(ls, minlength=len(lg_slides)).astype(float)
        assert np.array_equal(nn_, lg_slides["nuclei_count"].to_numpy(float)), "low-grade nuclei != table"
        kk = np.bincount(ls, weights=lp >= t, minlength=len(lg_slides))
        rng = np.random.default_rng(int(config.lowgrade.bootstrap_seed))
        lw = rng.multinomial(len(lg_slides), np.full(len(lg_slides), 1 / len(lg_slides)),
                             size=int(config.lowgrade.n_resamples)).astype(np.float64)
        lg_d = per_slide_shares(lg_slides["name"].to_numpy(), kk, nn_)
        lg_d["subcategory"] = lg_slides["subcategory"].map(LOW_GRADE).to_numpy()
        lg_d.sort_values("share", ascending=False).to_csv(out / "lowgrade_slides.csv", index=False)
        share_summary.append(summary_of_shares(lg_d, lw, level, "Low grade (all)"))
        for code, label in LOW_GRADE.items():
            m = (lg_slides["subcategory"] == code).to_numpy()
            share_summary.append(summary_of_shares(lg_d[m], lw[:, m], level, f"Low grade: {label}"))
        lowgrade_info = {"status": "done", "slides": len(lg_slides), "nuclei": int(nn_.sum()),
                         "resamples": "fresh, multinomial over the low-grade slides",
                         "inputs": [str(f) for f in outputs]}
    pd.DataFrame(share_summary).to_csv(out / "slide_share_summary.csv", index=False)

    # per positive slide (named, no ids)
    per = slides.loc[pos_rows, ["name", "subcategory"]].copy()
    per["subcategory"] = per["subcategory"].map(SUBTYPES)
    for z in (1, 2, 3):
        per[f"nuclei_z{z}"] = n[pos_rows, z - 1].astype(int)
        with np.errstate(invalid="ignore", divide="ignore"):
            per[f"share_z{z}"] = k[pos_rows, z - 1] / n[pos_rows, z - 1]
    for z in (1, 2, 3):
        med = []
        for s in pos_rows:
            m = (slide == s) & (zone == z)
            med.append(float(np.median(p[m])) if m.any() else np.nan)
        per[f"median_z{z}"] = med
    zc = zone_checks.set_index("row").loc[pos_rows]
    per["coarse_area_mm2"] = zc["coarse_area_mm2"].to_numpy()
    per["regions_area_mm2"] = zc["regions_area_mm2"].to_numpy()
    order = {label: i for i, label in enumerate(SUBTYPES.values())}
    per["_o"] = per["subcategory"].map(order)
    per["_i"] = per["name"].str.split("#").str[1].astype(int)
    per = per.sort_values(["_o", "_i"]).drop(columns=["_o", "_i"]).reset_index(drop=True)
    per.to_csv(out / "per_slide.csv", index=False)

    # 3. distance curves
    pos_mask = slides["is_carcinoma"].to_numpy()[slide] & use
    remap = np.cumsum(slides["is_carcinoma"].to_numpy()) - 1
    icaird = binned_medians(sd[pos_mask], p[pos_mask], remap[slide[pos_mask]], 60,
                            weights[:, pos_rows], config.distance, level)
    radboud, rinfo = radboud_curve(config, level)
    curve = pd.concat([icaird.assign(dataset="iCAIRD"), radboud.assign(dataset="PANDA Radboud")],
                      ignore_index=True)
    curve.to_csv(out / "distance_curve.csv", index=False)

    # 4. heatmap selection, among slides where the model finds the regions (zone-1 share >= min_zone1)
    # and zone 3 is substantial (>= min_zone3_nuclei): follows = lowest zone-3 share called;
    # spreads = highest zone-3 share called, one per subcategory
    hm = config.heatmaps
    cand = per[(per["share_z1"] >= hm.min_zone1) & (per["nuclei_z3"] >= hm.min_zone3_nuclei)]
    follow = cand.sort_values(["share_z3", "share_z1"], ascending=[True, False]).head(int(hm.n_follow))
    spread = cand[~cand["name"].isin(follow["name"])].sort_values("share_z3", ascending=False)
    spread = spread.drop_duplicates("subcategory").head(int(hm.n_spread))
    chosen = pd.concat([follow.assign(kind="follows the regions"), spread.assign(kind="spreads")])
    cols = ["name", "subcategory", "kind", "share_z1", "share_z2", "share_z3", "nuclei_z1", "nuclei_z2", "nuclei_z3"]
    chosen[cols].to_csv(out / "heatmap_selection.csv", index=False)
    private = out / "private"
    private.mkdir(exist_ok=True)
    slides[["name", "slide_id", "slide_path", "subcategory"]].to_csv(private / "slide_index.csv", index=False)

    counts = {
        "threshold": t,
        "test_slides": n_slides,
        "positive_slides": len(pos_rows),
        "negative_slides": int(neg.sum()),
        "zone_nuclei": {ZONES[z]: int(n[:, z - 1].sum()) for z in ZONES},
        "zone3_candidates_outside_tissue": int((zone == EXCLUDED).sum()),
        "zone1_outside_coarse": int(zone_checks["zone1_outside_coarse"].sum()),
        "zone1_equals_annot_label": bool((zone_checks["label_mismatch"] == 0).all()),
        "slides_without_coarse_polygons": int((zone_checks["coarse_polygons"] == 0).sum()),
        "regions_outside_coarse_mm2_total": float(zone_checks["regions_outside_coarse_mm2"].sum()),
        "negative_nuclei_outside_tissue": "not filtered (zone N = every nucleus, as the test evaluation)",
        "radboud": rinfo,
        "lowgrade": lowgrade_info,
        # sha256 over the sorted per-file sha256 of the region exports (file names are slide ids)
        "regions_dir_sha256": hashlib.sha256(
            "".join(sha256(f) for f in sorted(Path(config.regions_dir).glob("*.tiff.json"))).encode()
        ).hexdigest(),
        "regions_dir_files": len(list(Path(config.regions_dir).glob("*.tiff.json"))),
    }
    (out / "checks.json").write_text(json.dumps(counts, indent=1, default=float))

    from visualization.icaird_zone_distance_figure import save_distance_figure

    dirs = [out / "figures"] + ([REPO / config.repo_figures_dir] if config.get("repo_figures_dir") else [])
    for d in dirs:
        save_distance_figure(curve, d, int(config.distance.min_slides))
    (out / "report.md").write_text(markdown(config, dist, shares, pd.DataFrame(share_summary), per, curve, chosen, counts))
    return counts


# --------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------


def pct(v: float) -> str:
    return "–" if not np.isfinite(v) else f"{100 * v:.1f}"


def f3(v: float) -> str:
    return "–" if not np.isfinite(v) else f"{v:.3f}"


def md_table(df: pd.DataFrame) -> str:
    head = "| " + " | ".join(df.columns) + " |"
    sep = "|" + "|".join("---" for _ in df.columns) + "|"
    return "\n".join([head, sep, *("| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False))])


def markdown(config, dist, shares, summary, per, curve, chosen, counts) -> str:
    t = counts["threshold"]
    zn = counts["zone_nuclei"]
    lines = [
        "# iCAIRD zone inspection: where the nucleus model calls carcinoma",
        "",
        "Model: Shape + RoVE + k-NN (k = 24), seed mean of three seeds (stored test predictions of run "
        f"b973c17b; seed 2 at epoch 687). Operating point: validation Youden threshold t = {t:.3f}. "
        f"Zones (≥ {100 * config.inside_fraction:.0f} % of the 64 polygon vertices inside, the rule of the "
        "test labels): 1 = pathologist's regions, 2 = coarse dataset annotation (high grade ∪ malignant) "
        "only, 3 = outside the coarse annotation (centroid in the tissue mask), N = negative slides "
        "(every nucleus). Zone 1 reproduces the test labels exactly on all 60 slides.",
        "",
        "## Nucleus counts per zone",
        "",
        md_table(pd.DataFrame({"zone": list(zn), "nuclei": [f"{v:,}" for v in zn.values()]})),
        "",
        f"Zone-1 nuclei outside the coarse annotation: {counts['zone1_outside_coarse']:,}. "
        f"Zone-3 candidates outside the tissue mask (not used): {counts['zone3_candidates_outside_tissue']:,}.",
        "",
        "## 1. Score distributions (seed-mean probability)",
        "",
    ]
    d = dist.copy()
    d["nuclei"] = d["nuclei"].map(lambda v: f"{v:,}")
    for c in ("p05", "q25", "median", "q75", "p95"):
        d[c] = d[c].map(f3)
    d = d.rename(columns={"p05": "5 %", "q25": "25 %", "q75": "75 %", "p95": "95 %"})
    lines += [md_table(d), ""]
    lines += [f"## 2. Share of nuclei called carcinoma at t = {t:.3f} (95 % slide-bootstrap CI)", ""]
    s = shares.copy()
    s["share (%)"] = [f"{pct(a)} [{pct(b)}, {pct(c)}]" for a, b, c in zip(s["share"], s["ci_lo"], s["ci_hi"], strict=True)]
    s["nuclei"] = s["nuclei"].map(lambda v: f"{v:,}")
    lines += [md_table(s[["group", "zone", "slides", "nuclei", "share (%)"]]), ""]
    lines += ["Per-slide share called carcinoma, negative and low-grade slides (pooled share with CI; "
              "per-slide quantiles):", ""]
    m = summary.copy()
    m["pooled (%)"] = [f"{pct(a)} [{pct(b)}, {pct(c)}]" for a, b, c in zip(m["pooled_share"], m["ci_lo"], m["ci_hi"], strict=True)]
    for c in ("median_slide", "q25_slide", "q75_slide", "p90_slide", "max_slide"):
        m[c] = m[c].map(pct)
    m["nuclei"] = m["nuclei"].map(lambda v: f"{v:,}")
    m = m.rename(columns={"median_slide": "median (%)", "q25_slide": "25 %", "q75_slide": "75 %",
                          "p90_slide": "90 %", "max_slide": "max (%)", "slides_gt_5pct": "slides > 5 %",
                          "slides_gt_20pct": "slides > 20 %"})
    lines += [md_table(m[["group", "slides", "nuclei", "pooled (%)", "median (%)", "25 %", "75 %", "90 %",
                          "max (%)", "slides > 5 %", "slides > 20 %"]]), ""]
    if counts["lowgrade"]["status"] != "done":
        lines += [f"Low-grade test slides: {counts['lowgrade']['status']}.", ""]
    lines += ["## 3. Median score vs signed distance to the boundary (negative inside)", "",
              "Pooled median per 25 µm bin; band = 95 % slide-bootstrap interval. iCAIRD: the "
              "pathologist's regions (60 slides). PANDA Radboud: G3–5 of the gland masks after a 50 µm "
              f"closing ({counts['radboud']['slides_with_carcinoma']} slides with carcinoma), shape k-NN + RoVE, "
              "seed mean. Figure: figures/icaird_zone_distance.pdf.", ""]
    c = curve[curve["slides"] >= config.distance.min_slides].copy()
    c = c[(c["bin_lo_um"] % 100 == 0) | (c["bin_lo_um"].abs() <= 100)]
    c["bin (µm)"] = [f"[{a:.0f}, {b:.0f})" for a, b in zip(c["bin_lo_um"], c["bin_hi_um"], strict=True)]
    c["median [CI]"] = [f"{f3(a)} [{f3(b)}, {f3(cc)}]" for a, b, cc in zip(c["median"], c["ci_lo"], c["ci_hi"], strict=True)]
    piv = c.pivot(index="bin (µm)", columns="dataset", values="median [CI]")
    piv = piv.loc[sorted(piv.index, key=lambda x: float(x[1:].split(",")[0]))].reset_index()
    lines += ["Selected bins (every 100 µm, and every bin within ±100 µm; full table distance_curve.csv):", "",
              md_table(piv.fillna("–")), ""]
    lines += ["## Per positive slide", "",
              "Share called carcinoma (%) and nuclei per zone; slides by subcategory and index.", ""]
    p_ = per.copy()
    for z in (1, 2, 3):
        p_[f"zone {z} (%)"] = p_[f"share_z{z}"].map(pct)
        p_[f"n{z}"] = p_[f"nuclei_z{z}"].map(lambda v: f"{v:,}")
    lines += [md_table(p_[["name", "zone 1 (%)", "n1", "zone 2 (%)", "n2", "zone 3 (%)", "n3"]]), ""]
    lines += ["## Heatmap slides", "", md_table(chosen.assign(
        **{f"share_z{z}": chosen[f"share_z{z}"].map(pct) for z in (1, 2, 3)})[
        ["name", "kind", "share_z1", "share_z2", "share_z3"]]), ""]
    return "\n".join(lines)


# --------------------------------------------------------------------------
# Stage followup (appended to the zone-inspection run)
# --------------------------------------------------------------------------


def validation_thresholds(config: DictConfig) -> dict:
    """Recompute the validation Youden threshold and the negative-slide quantile threshold.

    Validation set, labels and seed mean as icaird_test_results (run b973c17b): the 392 validation
    slides, the training supervision (label-1 nuclei of positive slides = inside the coarse dataset
    annotation; label-0 nuclei of positive slides ignored; every nucleus of a negative slide = 0),
    the mean p of the three shape checkpoints. t2 = the `quantile` of the scores of all nuclei of
    the validation negative slides (pooled over nuclei).
    """
    from postprocessing.icaird_test_results import sparse_labels, valid_predictions
    from postprocessing.patient_score_quantiles_mmci import youden_threshold

    v = config.validation
    vslides = pd.read_parquet(download_artifacts(v.metadata_uri)).sort_values("slide_id", ignore_index=True)
    frames = valid_predictions(v, vslides)
    ref = frames[0][["slide", "key"]]
    vy, _ = sparse_labels(vslides, ref, Path(v.supervision_dir), v.label_column)
    _, _, vp = seed_mean(frames)
    del frames
    keep = vy >= 0
    t, j = youden_threshold(vy[keep], vp[keep])
    neg = vy == 0
    assert (neg == ~vslides["is_carcinoma"].to_numpy()[ref["slide"].to_numpy()]).all()
    t2 = float(np.quantile(vp[neg], float(v.negative_quantile)))
    pos = vy == 1
    stored = json.loads((Path(config.results_dir) / "checks.json").read_text())["threshold"]
    info = {
        "youden_recomputed": t,
        "youden_stored": stored["youden_threshold"],
        "youden_J": j,
        "negative_quantile": float(v.negative_quantile),
        "negative_quantile_threshold": t2,
        "validation_slides": len(vslides),
        "validation_positive_slides": int(vslides["is_carcinoma"].sum()),
        "validation_negative_slides": int((~vslides["is_carcinoma"]).sum()),
        "validation_negative_nuclei": int(neg.sum()),
        "validation_positive_nuclei": int(pos.sum()),
        "validation_ignored_nuclei": int((~keep).sum()),
        "validation_recall_youden": float((vp[pos] >= t).mean()),
        "validation_FPR_youden": float((vp[neg] >= t).mean()),
        "validation_recall_t2": float((vp[pos] >= t2).mean()),
        "validation_FPR_t2": float((vp[neg] >= t2).mean()),
    }
    assert t == info["youden_stored"], "recomputed Youden threshold != b973c17b"
    assert info["validation_positive_nuclei"] == stored["validation_positive_nuclei"]
    return info


def spearman_ci(x: NDArray, v: NDArray, weights: NDArray, level: float) -> dict:
    """Spearman rho of (x, v) and its slide-bootstrap percentile CI (weights: resamples × slides)."""
    from postprocessing.icaird_test_results import spearman

    def rho(a: NDArray, b: NDArray) -> float:
        return np.nan if np.ptp(a) == 0 or np.ptp(b) == 0 else spearman(a, b)

    w = weights.astype(np.int64)
    reps = np.array([rho(np.repeat(x, r), np.repeat(v, r)) for r in w])
    reps = reps[np.isfinite(reps)]
    a = (1 - level) / 2 * 100
    lo, hi = np.percentile(reps, [a, 100 - a]) if len(reps) else (np.nan, np.nan)
    return {"slides": len(x), "rho": rho(x, v), "ci_lo": float(lo), "ci_hi": float(hi),
            "valid_resamples": len(reps)}


def weighted_quantiles(v: NDArray, w: NDArray, qs: tuple[float, ...]) -> NDArray:
    """Quantiles of v with weights w (midpoint rule on the cumulative weights)."""
    o = np.argsort(v, kind="stable")
    v, w = v[o], w[o]
    cw = (np.cumsum(w) - w / 2) / w.sum()
    return np.interp(qs, cw, v)


BOX_QS = (0.05, 0.25, 0.5, 0.75, 0.95)


def box_stats(
    slides: pd.DataFrame, slide: NDArray, p: NDArray, zone: NDArray, coarse: NDArray, edges: list[float]
) -> pd.DataFrame:
    """Score quantiles per (panel, group, kind), every slide weighted equally (nucleus weight 1 / n).

    Panels: "subcategory" (the six subcategories) and "extent" (bins of the nuclei inside the coarse
    annotation; `edges` inner edges). Kinds: zone 1 (pathologist's regions) and zone 3 (outside the
    coarse annotation) of the group's positive slides; one "negative" group (zone N) per panel.
    """
    is_pos = slides["is_carcinoma"].to_numpy()
    sub = slides["subcategory"].map(SUBTYPES).to_numpy()
    ebin = np.digitize(coarse, edges)
    bounds = [0, *edges, np.inf]
    keys = [f"{bounds[i]:g}-{bounds[i + 1]:g}" for i in range(len(bounds) - 1)]
    groups = [("subcategory", label, is_pos & (sub == label)) for label in SUBTYPES.values()]
    groups += [("extent", keys[i], is_pos & (ebin == i)) for i in range(len(keys))]
    rows = []
    for panel, gname, sel in groups:
        for kind, z in (("zone 1", 1), ("zone 3", 3)):
            m = sel[slide] & (zone == z)
            n = np.bincount(slide[m], minlength=len(slides))
            w = 1.0 / n[slide[m]]
            q = weighted_quantiles(p[m], w, BOX_QS)
            rows.append({"panel": panel, "group": gname, "kind": kind, "slides": int((n > 0).sum()),
                         "nuclei": int(m.sum()), "median_extent": float(np.median(coarse[sel])),
                         **dict(zip(("q05", "q25", "q50", "q75", "q95"), q, strict=True))})
    m = (~is_pos)[slide]
    n = np.bincount(slide[m], minlength=len(slides))
    q = weighted_quantiles(p[m], 1.0 / n[slide[m]], BOX_QS)
    neg = {"group": "Negative slides", "kind": "negative", "slides": int((~is_pos).sum()), "nuclei": int(m.sum()),
           "median_extent": 0.0, **dict(zip(("q05", "q25", "q50", "q75", "q95"), q, strict=True))}
    rows += [{"panel": panel} | neg for panel in ("subcategory", "extent")]
    return pd.DataFrame(rows)


EXTENTS = {"coarse_nuclei": "nuclei in the coarse annotation", "coarse_share": "their share of the slide"}
DETECTIONS = {"share_z1_t": "zone 1 called (t)", "share_z1_t2": "zone 1 called (t2)", "median_z1": "zone 1 median"}


def followup(config: DictConfig) -> dict:
    out = Path(config.out_dir)
    fdir = out / "followup"
    fdir.mkdir(exist_ok=True)
    level = float(config.ci_level)
    slides = test_slides(config)
    n_slides = len(slides)
    pos_rows = np.flatnonzero(slides["is_carcinoma"].to_numpy())
    neg = ~slides["is_carcinoma"].to_numpy()
    t = youden_t(config)
    cache = fdir / "validation_thresholds.json"
    if not cache.exists():
        cache.write_text(json.dumps(validation_thresholds(config), indent=1))
    vt = json.loads(cache.read_text())
    t2 = vt["negative_quantile_threshold"]

    test = load_test(config, slides)
    slide, p, zone = test["slide"], test["p"], test["zone"]
    weights = np.load(config.resamples)["multiplicities"].astype(np.float64)
    n, k = zone_counts(slide, zone, p >= t, n_slides)
    _, k2 = zone_counts(slide, zone, p >= t2, n_slides)
    sub = slides["subcategory"].to_numpy()
    groups = {"All positive slides": slides["is_carcinoma"].to_numpy()}
    groups |= {label: sub == code for code, label in SUBTYPES.items()}

    # second threshold: share per zone, next to t
    tables = []
    for kk in (k, k2):
        tables.append(pd.concat(
            [share_table(groups, (1, 2, 3), kk, n, weights, level),
             share_table({"Negative slides": neg}, (4,), kk, n, weights, level)], ignore_index=True))
    both = tables[0].merge(tables[1], on=["group", "zone", "slides", "nuclei"], suffixes=("_t", "_t2"))
    both.to_csv(fdir / "positive_share_two_thresholds.csv", index=False)

    # lesion extent vs detection, per positive slide
    total = np.bincount(slide, minlength=n_slides)
    coarse = np.bincount(slide, weights=test["in_coarse"], minlength=n_slides)
    z1 = zone == 1
    med = np.full(n_slides, np.nan)
    bounds = np.searchsorted(slide, np.arange(n_slides + 1))
    for s in pos_rows:
        ps, zs = p[bounds[s] : bounds[s + 1]], z1[bounds[s] : bounds[s + 1]]
        med[s] = np.median(ps[zs])
    per = pd.DataFrame({
        "name": slides["name"].to_numpy()[pos_rows],
        "subcategory": slides["subcategory"].map(SUBTYPES).to_numpy()[pos_rows],
        "nuclei": total[pos_rows],
        "coarse_nuclei": coarse[pos_rows].astype(int),
        "coarse_share": coarse[pos_rows] / total[pos_rows],
        "nuclei_z1": n[pos_rows, 0].astype(int),
        "share_z1_t": k[pos_rows, 0] / n[pos_rows, 0],
        "share_z1_t2": k2[pos_rows, 0] / n[pos_rows, 0],
        "median_z1": med[pos_rows],
    })
    assert (per["nuclei_z1"] > 0).all()

    # Spearman: all 60 with the positive stratum of the shared resamples; within a subcategory
    # (10 slides) fresh resamples of its slides (same seed)
    rng = np.random.default_rng(int(config.followup.bootstrap_seed))
    b = int(config.followup.n_resamples)
    rows = []
    for gname in groups:
        if gname == "All positive slides":
            m, w = np.ones(len(per), bool), weights[:, pos_rows]
        else:
            m = (per["subcategory"] == gname).to_numpy()
            draws = rng.integers(0, m.sum(), size=(b, m.sum()))
            w = np.stack([np.bincount(d, minlength=m.sum()) for d in draws])
        for e in EXTENTS:
            for d in DETECTIONS:
                r = spearman_ci(per.loc[m, e].to_numpy(float), per.loc[m, d].to_numpy(float), w, level)
                rows.append({"group": gname, "extent": e, "detection": d} | r)
    rho = pd.DataFrame(rows)
    order = {label: i for i, label in enumerate(SUBTYPES.values())}
    per["_o"] = per["subcategory"].map(order)
    per["_i"] = per["name"].str.split("#").str[1].astype(int)
    per = per.sort_values(["_o", "_i"]).drop(columns=["_o", "_i"]).reset_index(drop=True)
    per.to_csv(fdir / "extent_detection.csv", index=False)
    rho.to_csv(fdir / "extent_detection_spearman.csv", index=False)

    coarse_row = np.zeros(n_slides)
    coarse_row[pos_rows] = coarse[pos_rows]
    boxes = box_stats(slides, slide, p, zone, coarse_row, list(config.followup.extent_edges))
    boxes.to_csv(fdir / "box_stats.csv", index=False)

    from visualization.icaird_scores_figure import save_scores_figure

    for dd in [fdir / "figures"] + ([REPO / config.repo_figures_dir] if config.get("repo_figures_dir") else []):
        save_scores_figure(boxes, dd)
    (fdir / "report_followup.md").write_text(followup_markdown(vt, t, both, per, rho))
    return {"t": t, "t2": t2, "validation": vt, "shares": both, "rho": rho}


def ci_cell(a: float, lo: float, hi: float, fmt=pct) -> str:
    return "–" if not np.isfinite(a) else f"{fmt(a)} [{fmt(lo)}, {fmt(hi)}]"


def rho_fmt(v: float) -> str:
    return "–" if not np.isfinite(v) else f"{v:+.2f}"


def followup_markdown(vt: dict, t: float, both: pd.DataFrame, per: pd.DataFrame, rho: pd.DataFrame) -> str:
    t2 = vt["negative_quantile_threshold"]
    q = 100 * vt["negative_quantile"]
    lines = [
        "# iCAIRD zone inspection, follow-up: thresholds, lesion extent vs detection",
        "",
        "## Operating points",
        "",
        f"- **t = {t:.4f} (validation Youden).** Youden J = TPR − FPR maximised over the distinct scores "
        "(highest t on ties) of the seed-mean probability (three shape + RoVE checkpoints) on the "
        f"labelled nuclei of the {vt['validation_slides']} validation slides "
        f"({vt['validation_positive_slides']} positive, {vt['validation_negative_slides']} negative). "
        "Labels are the training supervision, not the pathologist's re-annotation: label 1 = nuclei of "
        "positive slides inside the coarse dataset annotation "
        f"({vt['validation_positive_nuclei']:,}); label 0 = every nucleus of a negative slide "
        f"({vt['validation_negative_nuclei']:,}); the other nuclei of positive slides are ignored "
        f"({vt['validation_ignored_nuclei']:,}). J = {vt['youden_J']:.3f}; validation recall "
        f"{100 * vt['validation_recall_youden']:.1f} %, FPR {100 * vt['validation_FPR_youden']:.2f} %. "
        "Recomputed here from the validation predictions: identical to the stored value of b973c17b.",
        f"- **t2 = {t2:.4f}**: the {q:.0f}th percentile of the seed-mean scores of all "
        f"{vt['validation_negative_nuclei']:,} nuclei of the {vt['validation_negative_slides']} validation "
        f"negative slides (pooled over nuclei). Validation FPR {100 * vt['validation_FPR_t2']:.2f} %, "
        f"recall {100 * vt['validation_recall_t2']:.1f} %. t2 < t: the Youden point already has a "
        "validation FPR below 5 %.",
        "",
        "## Share of nuclei called carcinoma at both thresholds (%, 95 % slide-bootstrap CI)",
        "",
    ]
    s = both.copy()
    s["nuclei"] = s["nuclei"].map(lambda v: f"{v:,}")
    s[f"t = {t:.3f}"] = [ci_cell(a, b, c) for a, b, c in zip(s["share_t"], s["ci_lo_t"], s["ci_hi_t"], strict=True)]
    s[f"t2 = {t2:.3f}"] = [ci_cell(a, b, c) for a, b, c in zip(s["share_t2"], s["ci_lo_t2"], s["ci_hi_t2"], strict=True)]
    lines += [md_table(s[["group", "zone", "slides", "nuclei", f"t = {t:.3f}", f"t2 = {t2:.3f}"]]), "",
              "Same resamples as the main tables (b973c17b, B = 2,000, stratified positive / negative).", ""]

    lines += [
        "## Lesion extent vs detection (60 re-annotated slides)",
        "",
        "Extent: nuclei inside the coarse annotation (≥ 75 % of the vertices) and their share of the "
        "slide's nuclei. Detection: share of zone-1 nuclei called carcinoma at t and t2, median "
        "zone-1 score. Spearman ρ with a 95 % slide-bootstrap CI: all 60 slides with the positive "
        "stratum of the shared resamples; within a subcategory (10 slides) 2,000 fresh resamples of its "
        "slides. No tests. – = undefined (a variable is constant, e.g. every SCC slide has 100 % of "
        "zone 1 called); `valid` = resamples where ρ is defined.",
        "",
    ]
    hit, miss = per["share_z1_t"] >= 0.99, per["share_z1_t"] <= 0.01
    missed = per[miss]
    lines += [
        f"Zone-1 detection at t is mostly all-or-nothing: {int(hit.sum())} slides ≥ 99 %, "
        f"{int(miss.sum())} ≤ 1 %, {int((~hit & ~miss).sum())} in between, so within a subcategory ρ "
        "mostly reflects where the one or two missed slides fall in the extent ranking. Missed slides "
        "(≤ 1 %): " + ", ".join(f"{r.name} ({r.coarse_nuclei:,} nuclei, {pct(r.coarse_share)} %)"
                                for r in missed.itertuples()) + ".",
        "",
    ]
    for e, elabel in EXTENTS.items():
        r = rho[rho["extent"] == e]
        rows = []
        for g, d in r.groupby("group", sort=False):
            row = {"group": g, "slides": int(d["slides"].iloc[0])}
            for dname, dlabel in DETECTIONS.items():
                x = d[d["detection"] == dname].iloc[0]
                row[dlabel.replace("(t)", f"(t = {t:.3f})").replace("(t2)", f"(t2 = {t2:.3f})")] = (
                    ci_cell(x["rho"], x["ci_lo"], x["ci_hi"], rho_fmt) + f" ({x['valid_resamples']})"
                )
            rows.append(row)
        lines += [f"### ρ with the extent = {elabel} (valid resamples in brackets)", "", md_table(pd.DataFrame(rows)), ""]

    p_ = per.copy()
    p_["coarse_nuclei"] = p_["coarse_nuclei"].map(lambda v: f"{v:,}")
    p_["nuclei_z1"] = p_["nuclei_z1"].map(lambda v: f"{v:,}")
    p_["coarse_share"] = p_["coarse_share"].map(pct)
    for c in ("share_z1_t", "share_z1_t2"):
        p_[c] = p_[c].map(pct)
    p_["median_z1"] = p_["median_z1"].map(f3)
    p_ = p_.rename(columns={"coarse_nuclei": "coarse nuclei", "coarse_share": "coarse share (%)",
                            "nuclei_z1": "zone-1 nuclei", "share_z1_t": "zone 1 called at t (%)",
                            "share_z1_t2": "zone 1 called at t2 (%)", "median_z1": "zone-1 median"})
    lines += ["## Per slide", "",
              "Figure: figures/icaird_scores.pdf: predicted probability (logit axis) of the lesional nuclei "
              "(zone 1) per subcategory (a) and per extent bin (b), and of the nuclei of the negative slides "
              "(b); box = quartiles, whiskers = 5th–95th percentile, every slide weighted equally "
              "(box_stats.csv; its zone-3 rows are not plotted).", "",
              md_table(p_.drop(columns=["subcategory", "nuclei"])), ""]
    return "\n".join(lines)


def followup_note(res: dict) -> str:
    s = res["shares"]
    s = s[s["group"].isin(["All positive slides", "Negative slides"])]
    share = "; ".join(
        f"zone {r.zone.split(':')[0]} {100 * r.share_t2:.1f} %" for r in s.itertuples()
    )
    r = res["rho"]
    r = r[(r["group"] == "All positive slides") & (r["extent"] == "coarse_nuclei") & (r["detection"] == "share_z1_t")].iloc[0]
    return (
        f"\n\nFollow-up (followup/): t = {res['t']:.3f} = validation Youden on the training supervision "
        f"(recomputed, identical). Second threshold t2 = {res['t2']:.3f} = 95th percentile of the "
        f"validation negative-slide nuclei; share called at t2: {share}. Lesion extent vs detection: "
        f"Spearman rho (coarse-annotation nuclei vs zone-1 share called at t, 60 slides) = {r.rho:+.2f} "
        f"[{r.ci_lo:+.2f}, {r.ci_hi:+.2f}]; per subcategory in followup/report_followup.md."
    )


def append_followup(config: DictConfig) -> None:
    """Run the follow-up and log it to the existing zone-inspection run (followup/)."""
    from mlflow.tracking import MlflowClient

    out = Path(config.out_dir)
    run_id = config.followup.run_id or (out / "run_id.txt").read_text().strip()
    res = followup(config)
    client = MlflowClient()
    run = client.get_run(run_id)
    fdir = out / "followup"
    for name in ("validation_thresholds.json", "positive_share_two_thresholds.csv", "extent_detection.csv",
                 "extent_detection_spearman.csv", "box_stats.csv", "report_followup.md"):
        client.log_artifact(run_id, str(fdir / name), "followup")
    for ext in ("pdf", "png"):
        client.log_artifact(run_id, str(fdir / "figures" / f"icaird_scores.{ext}"), "followup/figures")
    for source in (*SOURCES, "visualization/icaird_scores_figure.py"):
        client.log_artifact(run_id, str(REPO / source), "followup/code")
    client.set_tag(run_id, "code_commit_followup", code_commit())
    client.log_metric(run_id, "threshold_negative_p95", res["t2"])
    for r in res["shares"].itertuples():
        if r.group in ("All positive slides", "Negative slides"):
            client.log_metric(run_id, f"share_called_t2/zone_{r.zone.split(':')[0]}", r.share_t2)
    note = run.data.tags.get("mlflow.note.content", "")
    marker = "\n\nFollow-up (followup/)"
    note = note.split(marker)[0] + followup_note(res)
    client.set_tag(run_id, "mlflow.note.content", note)
    print("appended follow-up to run", run_id)


# --------------------------------------------------------------------------


def compute(config: DictConfig) -> dict:
    out = Path(config.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if "lowgrade_job" in config.stages:
        lowgrade_job(config)
    slides = test_slides(config)
    if "zones" in config.stages:
        compute_zones(config, slides)
    if "analysis" not in config.stages:
        return {}
    zone_checks = pd.read_csv(out / "cache" / "zone_checks.csv")
    return analysis(config, slides, zone_checks)


def run_note(out: Path, counts: dict) -> str:
    """Short MLflow note: what was run and the headline numbers."""
    s = pd.read_csv(out / "positive_share.csv")
    s = s[s["group"].isin(["All positive slides", "Negative slides"])]
    share = "; ".join(
        f"zone {r.zone.split(':')[0]} {100 * r.share:.1f} % [{100 * r.ci_lo:.1f}, {100 * r.ci_hi:.1f}]"
        for r in s.itertuples()
    )
    return (
        "iCAIRD nucleus model (shape + RoVE + k-NN, seed mean of 3 seeds) on the 60 re-annotated positive "
        "and 185 negative test slides. Zones (>= 75 % of the vertices inside): 1 pathologist's regions, "
        "2 coarse annotation only, 3 outside the coarse annotation (tissue), N negative slides. "
        f"Share called carcinoma at the validation Youden t = {counts['threshold']:.3f}: {share}. "
        "Median score vs signed distance to the regions' boundary against PANDA Radboud (gland masks, "
        "50 um closing): figures/icaird_zone_distance. Heatmaps of 4 slides: report/report.html. "
        f"Low grade: {counts['lowgrade']['status']}. No slide ids in the artifacts; tables in report.md."
    )


@autolog
def logged(config: DictConfig, logger: MLFlowLogger) -> None:
    tag_parent_run(logger.run_id, config.parent_run_id)
    client = logger.experiment
    client.set_tag(logger.run_id, "code_commit", code_commit())
    counts = compute(config)
    out = Path(config.out_dir)
    client.set_tag(logger.run_id, "mlflow.note.content", run_note(out, counts))
    metrics = {"threshold": counts["threshold"]}
    for r in pd.read_csv(out / "positive_share.csv").itertuples():
        if r.group in ("All positive slides", "Negative slides"):
            metrics[f"share_called/zone_{r.zone.split(':')[0]}"] = r.share
    logger.log_metrics(metrics)
    for name in ("score_distribution.csv", "positive_share.csv", "slide_share_summary.csv",
                 "negative_slides.csv", "per_slide.csv", "distance_curve.csv", "heatmap_selection.csv",
                 "report.md", "checks.json", "lowgrade_slides.csv"):
        if (out / name).exists():
            logger.log_artifact(str(out / name))
    for ext in ("pdf", "png"):
        logger.log_artifact(str(out / "figures" / f"icaird_zone_distance.{ext}"), "figures")
    for source in SOURCES:
        logger.log_artifact(str(REPO / source), "code")
    (out / "config-resolved.yaml").write_text(OmegaConf.to_yaml(config, resolve=True))
    logger.log_artifact(str(out / "config-resolved.yaml"), "code")
    (out / "run_id.txt").write_text(logger.run_id)


@with_cli_args(["+postprocessing=icaird_zone_inspection"])
@hydra.main(config_path="../configs", config_name="postprocessing", version_base=None)
def main(config: DictConfig) -> None:
    if list(config.stages) == ["followup"]:
        followup(config) if config.compute_only else append_followup(config)
    elif config.compute_only or "analysis" not in config.stages:
        compute(config)
    else:
        logged(config)


if __name__ == "__main__":
    main()
