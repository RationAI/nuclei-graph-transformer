# ruff: noqa: RUF002  (Greek letters / minus signs in text are intended)
r"""small_foci Wave 2, step 0: realised loss weights of A2 and A4 over training batches.

The first `--batches` training batches of the A2 run (17c151b7: its config, seed 0, the real model,
sampler, 10 loader workers, Lightning `fit`), drawn exactly as in training: the training step only
records the batch (no forward pass), so the data RNG streams are those of training. The draws are
checked against the `train/pos_ratio` logged by the A2 and control runs (identical in Wave 1). The
dataset is a subclass that also returns, per crop nucleus, the closed area of its focus (mm², from
the train-table focus geometry, as the Wave 1 evaluation bins) and whether it is a benign-epithelium
negative (A5); no RNG is drawn for these.

Weights over the supervised nuclei of a batch (as `NucleiModelMetaArch.training_loss`):
- A2: positives (focus size n in carcinoma nuclei)^−0.5, renormalised to mean 1 over the batch's
  positives; negatives 1.
- A4: positives clamp((N0 / n)^0.35, 1, 4), N0 = 2,000; no renormalisation; negatives 1.
- A5: A4, and benign-epithelium negatives 2.5 (carcinoma slides: mask class 2 and not carcinoma by
  the vertex rule; negative slides: mask class 2).
- control: all 1.
Per area bin (the Wave 1 evaluation bins; foci with < 5 carcinoma nuclei apart, as unbinned there):
median, 10th / 90th percentile of the positive weights, shares below 0.5 / 0.8, and the quantiles of
the focus size n (per positive nucleus and per distinct focus). Per batch: total positive weight /
total negative weight for control, A2, A4 and A5.

Outputs (no slide ids) in `--out`: weights_by_bin.csv, focus_size_by_bin.csv, batch_ratios.csv,
batch_ratio_summary.csv, checks.json.
"""

import argparse
import contextlib
import json
import sys
from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd
import torch


REPO = Path(__file__).parents[2]
sys.path.insert(0, str(REPO))

from nuclei_graph.data.datamodules import collator as collator_module
from nuclei_graph.data.datasets.crop.nuclei_classification import (
    NucleiClassificationDataset,
)


N0, EXPONENT, CAP, BENIGN_WEIGHT = 2000.0, 0.35, 4.0, 2.5
A2_POWER = 0.5
CLOSING = 50
AREA_BINS = [0.0, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 1000.0]
MIN_FOCUS_NUCLEI = 5
A2_RUN = "17c151b78875422383793c8b1b4aa175"
CONTROL_RUN = "1fcc9be8d4af49ddaa2bd366241a0080"


# --------------------------------------------------------------------------
# Weights (the formulas of the arms)
# --------------------------------------------------------------------------


def a2_weights(sizes: np.ndarray) -> np.ndarray:
    w = sizes.astype(np.float64) ** -A2_POWER
    return w / w.mean()


def a4_weights(sizes: np.ndarray) -> np.ndarray:
    return np.clip((N0 / sizes.astype(np.float64)) ** EXPONENT, 1.0, CAP)


# --------------------------------------------------------------------------
# Recording dataset and collator (module level: inherited / imported by the loader workers)
# --------------------------------------------------------------------------


class Step0Dataset(NucleiClassificationDataset):
    """NucleiClassificationDataset that also returns per crop nucleus its focus area and A5 flag."""

    def __init__(self, *args, geometry_dir: str, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.geometry_dir = Path(geometry_dir)
        self._crop: np.ndarray | None = None

    def get_crop_indices(self, *args, **kwargs):
        out = super().get_crop_indices(*args, **kwargs)
        self._crop = out
        return out

    def slide_extras(self, slide_id: str, is_carcinoma: bool):
        g = pd.read_parquet(
            self.geometry_dir / "nuclei" / f"{slide_id}.parquet",
            columns=["cls", "y_rule", f"focus_{CLOSING}"],
        )
        n = len(g)  # geometry rows: the slide's nuclei in id order (= get_nuclei order)
        f = pd.read_parquet(self.geometry_dir / "foci" / f"{slide_id}.parquet")
        f = f[f["closing_um"] == CLOSING].set_index("focus")["area_mm2"]
        y_rule = g["y_rule"].to_numpy()
        focus = g[f"focus_{CLOSING}"].to_numpy()
        area = np.full(n, np.nan)
        geo_size = np.zeros(n, np.int64)
        if is_carcinoma:
            car = y_rule == 1
            area[car] = f.reindex(focus[car]).to_numpy()
            _, inv, cnt = np.unique(focus[car], return_inverse=True, return_counts=True)
            geo_size[car] = cnt[inv]
            benign = (g["cls"].to_numpy() == 2) & (y_rule == 0)
        else:
            benign = g["cls"].to_numpy() == 2
        return area, benign, geo_size, y_rule.astype(np.int8)

    def __getitem__(self, idx: int):
        self._crop = None
        sample = super().__getitem__(idx)
        if self.full_slide:
            return sample
        assert self._crop is not None
        slide = self.metadata.iloc[idx]
        area, benign, geo_size, y_rule = self.slide_extras(
            slide.slide_id, bool(slide.is_carcinoma)
        )
        c = self._crop
        assert int(c.max()) < len(area)
        sample["labels"]["diag"] = {
            "area": area[c],
            "benign": benign[c],
            "geo_size": geo_size[c],
            "y_rule": y_rule[c] if slide.is_carcinoma else np.zeros(len(c), np.int8),
            "carcinoma_slide": bool(slide.is_carcinoma),
        }
        return sample


_original_call = collator_module.GraphCollator.__call__


def _recording_call(self, batch):
    out = _original_call(self, batch)
    kept = [b for b in batch if len(b["pos"]) > 0]
    if not self.predict and kept and "diag" in kept[0]["labels"]:
        out["diag"] = [
            {
                "target": b["labels"]["nuclei"].numpy(),
                "sup": b["sup_mask"].numpy(),
                "focus_nuclei": b["labels"]["focus_nuclei"].numpy(),
                **b["labels"]["diag"],
            }
            for b in kept
        ]
    return out


collator_module.GraphCollator.__call__ = _recording_call


# --------------------------------------------------------------------------
# Run
# --------------------------------------------------------------------------


def record(n_batches: int, geometry_dir: str) -> list[list[dict]]:
    from hydra import compose, initialize_config_dir
    from hydra.utils import instantiate
    from lightning import seed_everything
    from rationai.mlkit import Trainer

    import nuclei_graph.__main__  # noqa: F401  (registers the config resolvers)

    with initialize_config_dir(str(REPO / "configs"), version_base=None):
        config = compose(
            "ml",
            overrides=[
                "experiment/modeling/training=nuclei_level/small_foci/a2_focus_weight",
                "seed=0",
                f"data.dataset._target_={__name__}.Step0Dataset",
                f"+data.dataset.geometry_dir={geometry_dir}",
            ],
        )
    torch.set_float32_matmul_precision("high")
    seed_everything(config.seed, workers=True)
    data = instantiate(config.data, _recursive_=False)
    model = instantiate(config.model)
    batches: list[list[dict]] = []

    def training_step(batch, batch_idx=None):
        batches.append(batch["diag"])
        if len(batches) >= n_batches:
            raise RecordingDoneError
        return sum(p.sum() for p in model.parameters()) * 0.0

    model.training_step = training_step  # type: ignore[method-assign]
    # as training (same sanity check, loaders and RNG use); no logger, no checkpoints
    trainer = instantiate(
        config.trainer,
        _target_=Trainer,
        logger=False,
        enable_checkpointing=False,
        callbacks=[],
    )
    with contextlib.suppress(RecordingDoneError):
        trainer.fit(model, datamodule=data)
    assert len(batches) == n_batches, len(batches)
    return batches


class RecordingDoneError(Exception):
    pass


def logged_pos_ratio(run_id: str) -> dict[int, float]:
    from mlflow.tracking import MlflowClient

    hist = MlflowClient().get_metric_history(run_id, "train/pos_ratio")
    return {m.step: m.value for m in hist}


def bin_of(area: np.ndarray, size: np.ndarray) -> np.ndarray:
    labels = np.array([f"{lo:g}-{hi:g}" for lo, hi in pairwise(AREA_BINS)])
    b = np.searchsorted(np.asarray(AREA_BINS), area, side="right") - 1
    out = labels[np.clip(b, 0, len(labels) - 1)].astype(object)
    out[size < MIN_FOCUS_NUCLEI] = f"<{MIN_FOCUS_NUCLEI} nuclei"
    return out


def analyse(batches: list[list[dict]], out: Path) -> dict:
    pos_rows, ratio_rows, checks = [], [], {"batches": len(batches)}
    mismatched_sizes = 0
    for i, batch in enumerate(batches):
        t = np.concatenate([s["target"][s["sup"]] for s in batch])
        size = np.concatenate([s["focus_nuclei"][s["sup"]] for s in batch])
        geo = np.concatenate([s["geo_size"][s["sup"]] for s in batch])
        area = np.concatenate([s["area"][s["sup"]] for s in batch])
        benign = np.concatenate([s["benign"][s["sup"]] for s in batch])
        pos = t > 0.5
        y_rule = np.concatenate([s["y_rule"][s["sup"]] for s in batch])
        assert np.array_equal(pos, y_rule == 1), "label != vertex rule of the geometry"
        mismatched_sizes += int((size[pos] != geo[pos]).sum())
        assert np.isfinite(area[pos]).all(), "positive nucleus without a focus area"
        assert not (benign & pos).any(), "benign-epithelium flag on a positive"
        w2, w4 = a2_weights(size[pos]), a4_weights(size[pos])
        n_neg = int((~pos).sum())
        n_benign = int((benign & ~pos).sum())
        ratio_rows.append(
            {
                "batch": i,
                "pos_ratio": float(pos.mean()),
                "positives": int(pos.sum()),
                "negatives": n_neg,
                "benign_epithelium_negatives": n_benign,
                "control": pos.sum() / n_neg,
                "A2": w2.sum() / n_neg,
                "A4": w4.sum() / n_neg,
                "A5": w4.sum() / (n_neg + (BENIGN_WEIGHT - 1) * n_benign),
            }
        )
        pos_rows.append(
            pd.DataFrame(
                {"batch": i, "size": size[pos], "area": area[pos], "A2": w2, "A4": w4}
            )
        )
    checks["positive_focus_size_table_vs_geometry_mismatches"] = mismatched_sizes
    p = pd.concat(pos_rows, ignore_index=True)
    p["bin"] = bin_of(p["area"].to_numpy(), p["size"].to_numpy())
    # counts of the positive nuclei per batch, area bin and focus size (no identifiers): the
    # fixture of the A4 / A5 weight test (tests/test_small_foci.py)
    counts = p.assign(size=p["size"].astype(np.int32))
    counts = counts.groupby(["batch", "bin", "size"]).size().rename("count")
    out.mkdir(parents=True, exist_ok=True)
    counts.reset_index().to_parquet(out / "positive_size_counts.parquet", index=False)
    order = [f"{lo:g}-{hi:g}" for lo, hi in pairwise(AREA_BINS)]
    order = [f"<{MIN_FOCUS_NUCLEI} nuclei", *order]
    rows, srows = [], []
    for b in order:
        q = p[p["bin"] == b]
        if q.empty:
            continue
        for arm in ("A2", "A4"):
            w = q[arm].to_numpy()
            rows.append(
                {
                    "bin_mm2": b,
                    "arm": arm,
                    "positive_nuclei": len(w),
                    "median": float(np.median(w)),
                    "p10": float(np.quantile(w, 0.1)),
                    "p90": float(np.quantile(w, 0.9)),
                    "share_below_0.5": float((w < 0.5).mean()),
                    "share_below_0.8": float((w < 0.8).mean()),
                    "mean": float(w.mean()),
                }
            )
        foci = q.drop_duplicates(["batch", "size", "area"])  # distinct foci per batch
        for unit, s in (
            ("per positive nucleus", q["size"]),
            ("per focus (batch, distinct)", foci["size"]),
        ):
            qs = np.quantile(s.to_numpy(), [0.1, 0.25, 0.5, 0.75, 0.9])
            srows.append(
                {
                    "bin_mm2": b,
                    "unit": unit,
                    "count": len(s),
                    **{
                        f"q{int(k * 100)}": float(v)
                        for k, v in zip([0.1, 0.25, 0.5, 0.75, 0.9], qs, strict=True)
                    },
                    "share_above_N0": float((s.to_numpy() > N0).mean()),
                }
            )
    weights = pd.DataFrame(rows)
    sizes = pd.DataFrame(srows)
    ratios = pd.DataFrame(ratio_rows)
    summ = (
        ratios[["control", "A2", "A4", "A5"]]
        .describe(percentiles=[0.1, 0.5, 0.9])
        .T.reset_index()
        .rename(columns={"index": "arm"})
    )
    summ["pooled"] = [
        ratios["positives"].sum() / ratios["negatives"].sum(),
        float((p["A2"]).sum() / ratios["negatives"].sum()),
        float((p["A4"]).sum() / ratios["negatives"].sum()),
        float(
            p["A4"].sum()
            / (
                ratios["negatives"].sum()
                + (BENIGN_WEIGHT - 1) * ratios["benign_epithelium_negatives"].sum()
            )
        ),
    ]
    out.mkdir(parents=True, exist_ok=True)
    weights.to_csv(out / "weights_by_bin.csv", index=False)
    sizes.to_csv(out / "focus_size_by_bin.csv", index=False)
    ratios.to_csv(out / "batch_ratios.csv", index=False)
    summ.to_csv(out / "batch_ratio_summary.csv", index=False)
    a2 = weights[(weights.arm == "A2") & (weights.bin_mm2 == "1-3")]
    checks["a2_median_weight_1-3mm2"] = float(a2["median"].iloc[0]) if len(a2) else None
    checks["stop_rule_a2_median_1-3_at_least_0.8"] = bool(
        len(a2) and a2["median"].iloc[0] >= 0.8
    )
    checks["positive_nuclei"] = len(p)
    checks["benign_epithelium_negative_share"] = float(
        ratios["benign_epithelium_negatives"].sum() / ratios["negatives"].sum()
    )
    return checks, ratios


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--geometry-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batches", type=int, default=200)
    args = ap.parse_args()
    out = Path(args.out)
    batches = record(args.batches, args.geometry_dir)
    checks, ratios = analyse(batches, out)
    # the draws are those of training: pos_ratio at the logged steps of A2 and control
    for name, run in (("A2", A2_RUN), ("control", CONTROL_RUN)):
        logged = logged_pos_ratio(run)
        steps = [s for s in sorted(logged) if s < len(ratios)]
        diff = [abs(logged[s] - ratios["pos_ratio"].iloc[s]) for s in steps]
        checks[f"pos_ratio_vs_{name}_logged"] = {
            "steps_compared": len(steps),
            "max_abs_diff": float(max(diff)) if diff else None,
        }
    (out / "checks.json").write_text(json.dumps(checks, indent=1))
    print(json.dumps(checks, indent=1))


if __name__ == "__main__":
    main()
