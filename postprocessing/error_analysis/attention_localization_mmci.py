# ruff: noqa: RUF002  (mathematical symbols in text are intended)
"""Does the attention of the slide-supervised nuclei model localize carcinoma (MMCI test)?

The slide logit is Σ α_i z_i with α a softmax over the nuclei, so the slide label does not constrain
z_i where α_i is small. Compares α, z and α · sigmoid(z) as scores of the nuclei by
    - the AUROC within carcinoma slides and the AUROC and AUPRC over all slides,
    - the carcinoma share among the top nuclei by α and the attention mass on carcinoma.
Labels and ignored nuclei are those of `source_run`, whose AUROC must be reproduced first.

Logs `per_seed.csv`, `summary.csv` and `checks.json` (aggregates only).

    python -m postprocessing.error_analysis.attention_localization_mmci
"""

import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import hydra
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from mlflow.artifacts import download_artifacts
from mlflow.tracking import MlflowClient
from numpy.typing import NDArray
from omegaconf import DictConfig
from rationai.mlkit import autolog, with_cli_args
from rationai.mlkit.lightning.loggers import MLFlowLogger
from sklearn.metrics import average_precision_score, roc_auc_score

from postprocessing.common import code_commit, preflight
from postprocessing.comparisons.bootstrap_sources import (
    label_predictions,
    load_labels,
    nucleus_keys,
    to_logits,
)
from postprocessing.main_results.nucleus_results_mmci import (
    exact_metrics,
    load_ignore,
)


CODE = (
    "postprocessing/error_analysis/attention_localization_mmci.py",
    "configs/postprocessing/error_analysis/attention_localization_mmci.yaml",
)


def read_run(
    client: MlflowClient, run: str, slides: list[str], artifact: str
) -> tuple[pd.DataFrame, NDArray[np.float64]]:
    """(slide, key, p, alpha) of every nucleus sorted by (slide, key), and the slide scores."""
    frames, scores = [], []
    with TemporaryDirectory() as tmp:
        local = Path(client.download_artifacts(run, artifact, tmp))
        for s, slide_id in enumerate(slides):
            d = pq.read_table(local / f"{slide_id}.parquet").to_pandas()
            assert {"nuclei_prediction", "attention_score"} <= set(d.columns)
            assert d["id"].is_unique
            assert d["graph_prediction"].nunique() == 1
            scores.append(float(d["graph_prediction"].iloc[0]))
            frames.append(
                pd.DataFrame(
                    {
                        "slide": np.full(len(d), s, np.int16),
                        "key": nucleus_keys(d["id"]),
                        "p": d["nuclei_prediction"].to_numpy(np.float32),
                        "alpha": d["attention_score"].to_numpy(np.float64),
                    }
                )
            )
    nuclei = pd.concat(frames, ignore_index=True).sort_values(
        ["slide", "key"], ignore_index=True
    )
    return nuclei, np.array(scores)


def check_attention(df: pd.DataFrame, scores: NDArray, n_slide: NDArray) -> dict:
    """Alpha is the softmax over the whole slide and pools z to the stored slide score."""
    slide = df["slide"].to_numpy()
    alpha = df["alpha"].to_numpy()
    total = np.bincount(slide, alpha, len(n_slide))
    z = to_logits(df["p"].to_numpy())
    finite = np.isfinite(z)
    pooled = np.bincount(
        slide, alpha * np.where(finite, z, np.sign(z) * 17), len(n_slide)
    )
    out = {
        "max_abs_attention_sum_minus_1": float(np.abs(total - 1).max()),
        "max_abs_slide_score_from_alpha_and_z_minus_stored": float(
            np.abs(1 / (1 + np.exp(-pooled)) - scores).max()
        ),
        "nuclei_with_saturated_sigmoid": int((~finite).sum()),
        "nuclei_with_alpha_0": int((alpha == 0).sum()),
    }
    assert out["max_abs_attention_sum_minus_1"] < 1e-3, "alpha is not a slide softmax"
    return out


def evaluate(
    y: NDArray, slide: NDArray, p: NDArray, alpha: NDArray, total: NDArray, **kw
) -> list[dict]:
    """The numbers of one seed; all arrays hold labelled nuclei, sorted by slide."""
    n_slide, share, carcinoma = kw["n_slide"], kw["share"], kw["carcinoma"]
    small, top_fraction = kw["small"], kw["top_fraction"]
    rows: list[dict] = []

    def add(part: str, score: str, group: str, n: int, stat: str, value: float) -> None:
        rows.append(
            {
                "part": part,
                "score": score,
                "group": group,
                "slides": n,
                "statistic": stat,
                "value": float(value),
            }
        )

    # pooled --------------------------------------------------------------------------------------
    rel = n_slide[slide] * alpha
    for name, s in {"z": p, "n_alpha": rel, "n_alpha_x_p": rel * p}.items():
        add("pooled", name, "all", len(n_slide), "AUROC", roc_auc_score(y, s))
        add("pooled", name, "all", len(n_slide), "AUPRC", average_precision_score(y, s))

    # attention relative to uniform by kind of nucleus (why the pooled and within-slide AUROC differ)
    on_carcinoma = carcinoma[slide]
    for name, sel in {
        "carcinoma nuclei": y == 1,
        "benign nuclei, carcinoma slides": (y == 0) & on_carcinoma,
        "benign nuclei, benign slides": ~on_carcinoma,
    }.items():
        n = int((carcinoma if "benign slides" not in name else ~carcinoma).sum())
        add("relative_attention", "n_alpha", name, n, "median", np.median(rel[sel]))
        add("relative_attention", "n_alpha", name, n, "mean", rel[sel].mean())

    # carcinoma slides ----------------------------------------------------------------------------
    bounds = np.searchsorted(slide, np.arange(len(n_slide) + 1))
    per: list[dict] = []
    for s in np.flatnonzero(carcinoma):
        i = slice(bounds[s], bounds[s + 1])
        ys, ps, a = y[i], p[i], alpha[i]
        k = math.ceil(top_fraction * len(ys))
        top = np.argsort(-a, kind="stable")[:k]
        mass = a[ys == 1].sum()
        per.append(
            {
                "share": share[s],
                "alpha": roc_auc_score(ys, a),
                "z": roc_auc_score(ys, ps),
                "alpha_x_p": roc_auc_score(ys, a * ps),
                "top_share": ys[top].mean(),
                "top_ratio": ys[top].mean() / share[s],
                "mass_labelled": mass / a.sum(),
                "mass_total": mass / total[s],
                "mass_ratio": mass / a.sum() / share[s],
                "mass_top": a[top].sum() / a.sum(),
            }
        )
    d = pd.DataFrame(per)
    groups = {
        "all": np.ones(len(d), bool),
        f"share < {small:g}": (d["share"] < small).to_numpy(),
        f"share >= {small:g}": (d["share"] >= small).to_numpy(),
    }
    for g, mask in groups.items():
        e, n = d[mask], int(mask.sum())
        for name in ("alpha", "z", "alpha_x_p"):
            q1, med, q3 = np.percentile(e[name], [25, 50, 75])
            add("within_slide_AUROC", name, g, n, "median", med)
            add("within_slide_AUROC", name, g, n, "q1", q1)
            add("within_slide_AUROC", name, g, n, "q3", q3)
            add(
                "within_slide_AUROC",
                name,
                g,
                n,
                "slides_above_0.5",
                (e[name] > 0.5).sum(),
            )
        for col, part, stat in (
            ("share", "reference", "median_carcinoma_share"),
            ("top_share", "top_attention", "median_carcinoma_share_of_top"),
            ("top_ratio", "top_attention", "median_ratio_to_slide_share"),
            ("mass_top", "top_attention", "median_attention_mass_of_top"),
            (
                "mass_labelled",
                "attention_mass",
                "median_on_carcinoma_of_labelled_mass",
            ),
            ("mass_total", "attention_mass", "median_on_carcinoma_of_total_mass"),
            ("mass_ratio", "attention_mass", "median_ratio_to_slide_share"),
        ):
            add(part, "alpha", g, n, stat, e[col].median())
    return rows


def compute(config: DictConfig, client: MlflowClient, out: Path) -> list[str]:
    meta = pd.read_parquet(download_artifacts(config.metadata_uri)).sort_values(
        "slide_id", ignore_index=True
    )
    slides = meta["slide_id"].tolist()
    carcinoma = meta["is_carcinoma"].to_numpy(bool)

    runs = [
        read_run(client, run, slides, config.predictions_artifact)
        for run in config.eval_runs
    ]
    keys = runs[0][0][["slide", "key"]]
    for f, _ in runs[1:]:
        assert np.array_equal(f["slide"].to_numpy(), keys["slide"].to_numpy())
        assert np.array_equal(f["key"].to_numpy(), keys["key"].to_numpy())
    n_slide = np.bincount(keys["slide"].to_numpy(), minlength=len(meta))

    # labels and ignored nuclei, as in the source run ----------------------------------------------
    labels = load_labels(meta, Path(config.supervision_dir), config.label_column)
    y, unmatched = label_predictions(keys, labels, carcinoma)
    ign = load_ignore(meta, Path(config.ignore_dir))
    ignored = (
        keys.merge(
            ign[["slide", "key", "ignore"]],
            on=["slide", "key"],
            how="left",
            validate="1:1",
        )["ignore"]
        .eq(True)
        .to_numpy()
    )
    assert int(ignored.sum()) == len(ign) and int(y[ignored].sum()) == 0
    keep = ~ignored
    slide, y = keys["slide"].to_numpy()[keep], y[keep]
    n_labelled = np.bincount(slide, minlength=len(meta))
    n_carcinoma = np.bincount(slide, y, len(meta))
    share = n_carcinoma / n_labelled
    assert ((n_carcinoma > 0) == carcinoma).all()
    assert (n_carcinoma < n_labelled).all(), "a slide without benign labelled nuclei"

    # sanity check: the nucleus AUROC / AUPRC of z of the source run --------------------------------
    with TemporaryDirectory() as tmp:
        source = pd.read_csv(
            client.download_artifacts(
                config.source_run, config.source_nucleus_table, tmp
            )
        ).set_index("metric")
    sanity = []
    for i, (f, _) in enumerate(runs, start=1):
        m = exact_metrics(y, f["p"].to_numpy()[keep])
        sanity.append(
            {
                "seed": i,
                **m,
                **{
                    f"source_{k}": float(source.loc[f"nucleus {k}", f"seed_{i}"])
                    for k in m
                },
            }
        )
    print("sanity check, nucleus metrics of z:\n" + pd.DataFrame(sanity).to_string())
    worst = max(
        abs(r[k] - r[f"source_{k}"]) for r in sanity for k in ("AUROC", "AUPRC")
    )
    if worst > config.sanity_tolerance:
        raise SystemExit(f"STOP: source run not reproduced (max difference {worst:g})")

    # the new numbers ------------------------------------------------------------------------------
    rows, attention_checks = [], []
    for i, (f, scores) in enumerate(runs, start=1):
        attention_checks.append(check_attention(f, scores, n_slide))
        alpha = f["alpha"].to_numpy()
        rows += [
            {"seed": i, "eval_run": config.eval_runs[i - 1], **r}
            for r in evaluate(
                y,
                slide,
                f["p"].to_numpy(np.float64)[keep],
                alpha[keep],
                np.bincount(keys["slide"].to_numpy(), alpha, len(meta)),
                n_slide=n_slide,
                share=share,
                carcinoma=carcinoma,
                small=float(config.small_share),
                top_fraction=float(config.top_fraction),
            )
        ]
    per_seed = pd.DataFrame(rows)
    summary = (
        per_seed.groupby(["part", "score", "group", "slides", "statistic"], sort=False)[
            "value"
        ]
        .agg(["mean", "min", "max"])
        .reset_index()
    )
    per_seed.to_csv(out / "per_seed.csv", index=False)
    summary.to_csv(out / "summary.csv", index=False)

    on_carcinoma = carcinoma[keys["slide"].to_numpy()]
    small = carcinoma & (share < config.small_share)
    checks = {
        "source_run": config.source_run,
        "sanity_nucleus_metrics_of_z": sanity,
        "sanity_mean_AUROC": float(np.mean([r["AUROC"] for r in sanity])),
        "sanity_max_abs_difference": worst,
        "attention": attention_checks,
        "slides": len(meta),
        "carcinoma_slides": int(carcinoma.sum()),
        "benign_slides": int((~carcinoma).sum()),
        "carcinoma_slides_small_share": int(small.sum()),
        "carcinoma_slides_other": int(carcinoma.sum() - small.sum()),
        "nuclei": len(keys),
        "n_slide_equals_metadata_nuclei_count": bool(
            (n_slide == meta["nuclei_count"].astype(int).to_numpy()).all()
        ),
        "ignored": int(ignored.sum()),
        "ignored_on_carcinoma_slides": int((ignored & on_carcinoma).sum()),
        "labelled": len(y),
        "carcinoma": int(y.sum()),
        "prevalence (AUPRC of a random score)": float(y.mean()),
        "carcinoma_slide_nuclei_without_supervision_row": unmatched,
    }
    (out / "checks.json").write_text(json.dumps(checks, indent=1))
    mapping = pd.read_csv(config.patient_label_mapping, dtype=str)
    return [*mapping["patient_id"], *mapping["case_id"], *slides]


@with_cli_args(["+postprocessing=error_analysis/attention_localization_mmci"])
@hydra.main(
    config_path="../../configs", config_name="postprocessing", version_base=None
)
@autolog
def main(config: DictConfig, logger: MLFlowLogger) -> None:
    logger.experiment.set_tag(logger.run_id, "code_commit", code_commit(*CODE))
    with TemporaryDirectory() as tmp:
        out = Path(tmp)
        preflight(out, compute(config, logger.experiment, out))
        logger.log_artifacts(tmp)
        summary = pd.read_csv(out / "summary.csv")
    group = (
        summary["group"]
        .str.replace(">=", "ge")
        .str.replace("<", "lt")
        .str.replace(",", "")
        .str.replace(" ", "_")
    )
    names = (
        summary["part"]
        + "/"
        + summary["score"]
        + "/"
        + group
        + "/"
        + summary["statistic"]
    )
    logger.log_metrics(dict(zip(names, summary["mean"], strict=True)))


if __name__ == "__main__":
    main()
