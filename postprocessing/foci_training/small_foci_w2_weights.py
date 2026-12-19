"""Realised loss weights of the second-wave small-foci arms over training batches.

Draws the first training batches as training does (same config, seed, sampler and workers) and
computes the weights that A2, A4 and A5 give to the supervised nuclei of each batch. Checks the
draws against the share of positives logged by the training runs.

Writes the weights and focus sizes by focus area (weights_by_bin.csv, focus_size_by_bin.csv),
the ratio of positive to negative weight per batch (batch_ratios.csv, batch_ratio_summary.csv),
the focus sizes of the positives (positive_size_counts.parquet, used by the tests) and checks.json.

    python -m postprocessing.foci_training.small_foci_w2_weights
"""

import contextlib
import json
from itertools import pairwise
from pathlib import Path
from tempfile import TemporaryDirectory

import hydra
import numpy as np
import pandas as pd
import torch
from hydra import compose
from hydra.utils import instantiate
from lightning import seed_everything
from mlflow.tracking import MlflowClient
from omegaconf import DictConfig
from rationai.mlkit import Trainer, autolog, with_cli_args
from rationai.mlkit.lightning.loggers import MLFlowLogger

import nuclei_graph.__main__  # noqa: F401  (registers the config resolvers)
from nuclei_graph.data.datamodules import collator as collator_module
from nuclei_graph.data.datasets.crop.nuclei_classification import (
    NucleiClassificationDataset,
)


# --------------------------------------------------------------------------
# Weights (the formulas of the arms)
# --------------------------------------------------------------------------


def a2_weights(sizes: np.ndarray, rule: DictConfig) -> np.ndarray:
    w = sizes.astype(np.float64) ** -rule.a2_power
    return w / w.mean()


def a4_weights(sizes: np.ndarray, rule: DictConfig) -> np.ndarray:
    ratio = rule.a4.n0 / sizes.astype(np.float64)
    return np.clip(ratio**rule.a4.exponent, 1.0, rule.a4.cap)


# --------------------------------------------------------------------------
# Recording dataset and collator (module level: inherited / imported by the loader workers)
# --------------------------------------------------------------------------


class Step0Dataset(NucleiClassificationDataset):
    """NucleiClassificationDataset that also returns per crop nucleus its focus area and A5 flag."""

    def __init__(self, *args, geometry_dir: str, closing_um: int, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.geometry_dir = Path(geometry_dir)
        self.closing_um = closing_um
        self._crop: np.ndarray | None = None

    def get_crop_indices(self, *args, **kwargs):
        out = super().get_crop_indices(*args, **kwargs)
        self._crop = out
        return out

    def slide_extras(self, slide_id: str, is_carcinoma: bool):
        g = pd.read_parquet(
            self.geometry_dir / "nuclei" / f"{slide_id}.parquet",
            columns=["cls", "y_rule", f"focus_{self.closing_um}"],
        )
        n = len(g)  # geometry rows: the slide's nuclei in id order (= get_nuclei order)
        f = pd.read_parquet(self.geometry_dir / "foci" / f"{slide_id}.parquet")
        f = f[f["closing_um"] == self.closing_um].set_index("focus")["area_mm2"]
        y_rule = g["y_rule"].to_numpy()
        focus = g[f"focus_{self.closing_um}"].to_numpy()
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


def record(config: DictConfig) -> list[list[dict]]:
    """The supervised nuclei of the first training batches."""
    step0 = config.step0
    training = compose(
        "ml",
        overrides=[
            f"experiment/modeling/training={step0.training_experiment}",
            "seed=0",
            f"data.dataset._target_={__name__}.Step0Dataset",
            f"+data.dataset.geometry_dir={step0.geometry_dir}",
            f"+data.dataset.closing_um={config.geometry.closing_um}",
        ],
    )
    torch.set_float32_matmul_precision("high")
    seed_everything(training.seed, workers=True)
    data = instantiate(training.data, _recursive_=False)
    model = instantiate(training.model)
    batches: list[list[dict]] = []

    def training_step(batch, batch_idx=None):
        batches.append(batch["diag"])
        if len(batches) >= step0.batches:
            raise RecordingDoneError
        return sum(p.sum() for p in model.parameters()) * 0.0

    model.training_step = training_step  # type: ignore[method-assign]
    # as training (same sanity check, loaders and RNG use); no logger, no checkpoints
    trainer = instantiate(
        training.trainer,
        _target_=Trainer,
        logger=False,
        enable_checkpointing=False,
        callbacks=[],
    )
    with contextlib.suppress(RecordingDoneError):
        trainer.fit(model, datamodule=data)
    assert len(batches) == step0.batches, len(batches)
    return batches


class RecordingDoneError(Exception):
    pass


def logged_pos_ratio(run_id: str) -> dict[int, float]:
    hist = MlflowClient().get_metric_history(run_id, "train/pos_ratio")
    return {m.step: m.value for m in hist}


def bin_labels(edges: list[float]) -> list[str]:
    return [f"{lo:g}-{hi:g}" for lo, hi in pairwise(edges)]


def bin_of(area: np.ndarray, size: np.ndarray, rule: DictConfig) -> np.ndarray:
    """Area bin of each nucleus's focus; foci with few nuclei in a bin of their own."""
    edges, min_nuclei = list(rule.area_bins_mm2), rule.min_focus_nuclei
    labels = np.array(bin_labels(edges))
    b = np.searchsorted(np.asarray(edges), area, side="right") - 1
    out = labels[np.clip(b, 0, len(labels) - 1)].astype(object)
    out[size < min_nuclei] = f"<{min_nuclei} nuclei"
    return out


def analyse(
    batches: list[list[dict]], out: Path, config: DictConfig
) -> tuple[dict, pd.DataFrame]:
    step0, rule = config.step0, config.step0.weights
    n0, benign_weight = rule.a4.n0, rule.benign_epithelium
    min_nuclei = config.evaluation.min_focus_nuclei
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
        w2, w4 = a2_weights(size[pos], rule), a4_weights(size[pos], rule)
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
                "A5": w4.sum() / (n_neg + (benign_weight - 1) * n_benign),
            }
        )
        pos_rows.append(
            pd.DataFrame(
                {"batch": i, "size": size[pos], "area": area[pos], "A2": w2, "A4": w4}
            )
        )
    checks["positive_focus_size_table_vs_geometry_mismatches"] = mismatched_sizes
    p = pd.concat(pos_rows, ignore_index=True)
    p["bin"] = bin_of(p["area"].to_numpy(), p["size"].to_numpy(), config.evaluation)
    # counts of the positive nuclei per batch, area bin and focus size (no identifiers): the
    # fixture of the A4 / A5 weight test (tests/test_small_foci.py)
    counts = p.assign(size=p["size"].astype(np.int32))
    counts = counts.groupby(["batch", "bin", "size"]).size().rename("count")
    counts.reset_index().to_parquet(out / "positive_size_counts.parquet", index=False)
    order = [f"<{min_nuclei} nuclei", *bin_labels(config.evaluation.area_bins_mm2)]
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
                    "share_above_N0": float((s.to_numpy() > n0).mean()),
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
                + (benign_weight - 1) * ratios["benign_epithelium_negatives"].sum()
            )
        ),
    ]
    weights.to_csv(out / "weights_by_bin.csv", index=False)
    sizes.to_csv(out / "focus_size_by_bin.csv", index=False)
    ratios.to_csv(out / "batch_ratios.csv", index=False)
    summ.to_csv(out / "batch_ratio_summary.csv", index=False)
    a2 = weights[(weights.arm == "A2") & (weights.bin_mm2 == step0.large_bin)]
    checks["a2_median_weight_1-3mm2"] = float(a2["median"].iloc[0]) if len(a2) else None
    checks["stop_rule_a2_median_1-3_at_least_0.8"] = bool(
        len(a2) and a2["median"].iloc[0] >= step0.min_large_median
    )
    checks["positive_nuclei"] = len(p)
    checks["benign_epithelium_negative_share"] = float(
        ratios["benign_epithelium_negatives"].sum() / ratios["negatives"].sum()
    )
    return checks, ratios


@with_cli_args(["+postprocessing=foci_training/small_foci_w2_weights"])
@hydra.main(
    config_path="../../configs", config_name="postprocessing", version_base=None
)
@autolog
def main(config: DictConfig, logger: MLFlowLogger) -> None:
    with TemporaryDirectory() as tmp:
        out = Path(tmp)
        checks, ratios = analyse(record(config), out, config)
        for name, run in config.step0.logged_runs.items():
            logged = logged_pos_ratio(run)
            steps = [s for s in sorted(logged) if s < len(ratios)]
            diff = [abs(logged[s] - ratios["pos_ratio"].iloc[s]) for s in steps]
            checks[f"pos_ratio_vs_{name}_logged"] = {
                "steps_compared": len(steps),
                "max_abs_diff": float(max(diff)) if diff else None,
            }
        (out / "checks.json").write_text(json.dumps(checks, indent=1))
        logger.log_artifacts(tmp)


if __name__ == "__main__":
    main()
