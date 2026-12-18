"""Per-patient breakdown of the comparison of pixel-based and nuclei-based models on MMCI.

From the outputs of `bootstrap_pixel_vs_nuclei.py` (`bootstrap_run`): metrics and differences per
patient and with one patient left out, their correlation with the number of positive, empty and
sparse tiles, and details of the bootstrap intervals.

Patients are labelled P1..Pn. The mapping to the real ids is written only to
`private_mapping_file`, never to MLflow.
"""

from pathlib import Path
from tempfile import TemporaryDirectory

import hydra
import numpy as np
import pandas as pd
from mlflow.artifacts import download_artifacts
from omegaconf import DictConfig
from rationai.mlkit import autolog, with_cli_args
from rationai.mlkit.lightning.loggers import MLFlowLogger
from scipy.stats import spearmanr

from nuclei_graph.mlflow_utils import tag_parent_run
from postprocessing.common import code_commit, preflight
from postprocessing.tile.bootstrap_pixel_vs_nuclei import (
    METRICS,
    bootstrap_p,
    tm_metrics,
)


CODE = (
    "postprocessing/tile/per_patient_breakdown.py",
    "configs/postprocessing/tile/per_patient_breakdown.yaml",
)


def model_metrics(df: pd.DataFrame, config: DictConfig) -> dict[str, float]:
    """Metrics of every model (nucleus: per seed and mean of seeds) and every difference."""
    y = df["label"].to_numpy()
    out: dict[str, float] = {}
    for name in config.pixel_models:
        for m, v in tm_metrics(y, df[name].to_numpy()).items():
            out[f"{m}_{name}"] = v
    for name in config.nucleus_models:
        seeds = [
            tm_metrics(y, df[f"{name}_seed{i}"].to_numpy())
            for i in range(1, config.n_seeds + 1)
        ]
        for m in METRICS:
            for i, s in enumerate(seeds, start=1):
                out[f"{m}_{name}_seed{i}"] = s[m]
            out[f"{m}_{name}"] = float(np.mean([s[m] for s in seeds]))
    for a, b in config.comparisons:
        for m in METRICS:
            out[f"d{m}_{a}_minus_{b}"] = out[f"{m}_{a}"] - out[f"{m}_{b}"]
    return out


def counts(df: pd.DataFrame, few_max: int) -> dict[str, float]:
    n, pos = len(df), int(df["label"].sum())
    empty = df["empty_roi"].to_numpy()
    few = (df["roi_nuclei"] >= 1) & (df["roi_nuclei"] <= few_max)
    return {
        "n_slides": df["slide_id"].nunique(),
        "n_tiles": n,
        "n_pos": pos,
        "n_neg": n - pos,
        "prevalence": pos / n,
        "n_empty_roi": int(empty.sum()),
        "n_empty_roi_pos": int((empty & (df["label"] == 1)).sum()),
        "n_empty_roi_neg": int((empty & (df["label"] == 0)).sum()),
        "share_empty_roi": float(empty.mean()),
        f"share_few_nuclei_1to{few_max}": float(few.mean()),
        "median_roi_nuclei": float(df["roi_nuclei"].median()),
    }


def spearman_rows(pp: pd.DataFrame, xs: list[str], deltas: list[str]) -> pd.DataFrame:
    rows = []
    for x in xs:
        for d in deltas:
            rho, p = spearmanr(pp[x], pp[d])
            rows.append(
                {"x": x, "delta": d, "rho": float(rho), "p": float(p), "n": len(pp)}
            )
    return pd.DataFrame(rows)


def verdict(sp: pd.DataFrame) -> str:
    rhos, ps = sp["rho"].to_numpy(), sp["p"].to_numpy()
    if (rhos > 0).all() and (ps < 0.05).all():
        return "supported"
    if (rhos < 0).all() and (ps < 0.05).all():
        return "contradicted"
    return "inconclusive"


def compute(config: DictConfig, out: Path) -> dict:
    run = config.bootstrap_run
    df = pd.read_parquet(
        download_artifacts(run_id=run, artifact_path="aligned_tiles.parquet")
    )
    reps = np.load(download_artifacts(run_id=run, artifact_path="replicates.npz"))
    boot_comps = pd.read_csv(
        download_artifacts(run_id=run, artifact_path="comparisons.csv")
    )
    df["patient_id"] = df["patient_id"].astype(str)

    # ---- patient labels P1..Pn
    per = df.groupby("patient_id").agg(
        n_pos=("label", "sum"), n_tiles=("label", "size")
    )
    per["key"] = per.index.astype(int)
    per = per.sort_values(["n_pos", "n_tiles", "key"], ascending=[False, True, True])
    labels = {pid: f"P{i}" for i, pid in enumerate(per.index, start=1)}
    df["patient"] = df["patient_id"].map(labels)
    case_of = (
        df.groupby("patient_id")["slide_id"].first().str.extract(r"TP-(\d{4}_\d+)-")[0]
    )
    mapping = pd.DataFrame(
        {
            "patient": [labels[p] for p in per.index],
            "patient_id": per.index,
            "case_id": [case_of[p] for p in per.index],
            "n_pos": per["n_pos"].to_numpy(),
        }
    )
    private = Path(config.private_mapping_file)
    private.parent.mkdir(parents=True, exist_ok=True)
    mapping.to_csv(private, index=False)
    order = list(mapping["patient"])

    # ---- 1. per patient
    rows = []
    for p in order:
        g = df[df["patient"] == p]
        assert 0 < g["label"].sum() < len(g), f"{p}: needs both classes"
        rows.append(
            {
                "patient": p,
                **counts(g, config.few_nuclei_max),
                **model_metrics(g, config),
            }
        )
    pp = pd.DataFrame(rows)
    pp.to_csv(out / "per_patient.csv", index=False)

    # ---- 2. leave one patient out
    rows = [
        {
            "left_out": "none",
            **counts(df, config.few_nuclei_max),
            **model_metrics(df, config),
        }
    ]
    for p in order:
        g = df[df["patient"] != p]
        rows.append(
            {
                "left_out": p,
                **counts(g, config.few_nuclei_max),
                **model_metrics(g, config),
            }
        )
    lopo = pd.DataFrame(rows)
    lopo.to_csv(out / "leave_one_patient_out.csv", index=False)

    # ---- 3. correlations
    few_col = f"share_few_nuclei_1to{config.few_nuclei_max}"
    shape_deltas = ["dAUPRC_shape_minus_virchow2", "dAUPRC_shape_minus_vgg16"]
    sp_pos = spearman_rows(pp, ["n_pos"], shape_deltas)
    sp_other = spearman_rows(
        pp,
        ["prevalence", "share_empty_roi", few_col, "median_roi_nuclei"],
        shape_deltas,
    )
    # AUROC does not depend on prevalence: control for the AUPRC scale effect
    sp_auroc = spearman_rows(
        pp, ["n_pos"], [d.replace("AUPRC", "AUROC") for d in shape_deltas]
    )
    spear = pd.concat([sp_pos, sp_auroc, sp_other], ignore_index=True)
    spear.to_csv(out / "spearman.csv", index=False)

    # ---- 4. bootstrap detail from the stored replicates
    def rep(name: str, m: str) -> np.ndarray:
        if name in config.pixel_models:
            return reps[f"{name}__{m}"]
        return np.mean(
            [reps[f"{name}_seed{i}__{m}"] for i in range(1, config.n_seeds + 1)], axis=0
        )

    lo_q, hi_q = 100 * (1 - config.ci_level) / 2, 100 * (1 + config.ci_level) / 2
    detail = []
    for a, b in config.bootstrap_comparisons:
        for m in METRICS:
            d = rep(a, m) - rep(b, m)
            lo, hi = np.percentile(d, [lo_q, hi_q])
            row = {
                "comparison": f"{a} - {b}",
                "metric": m,
                "n_resamples": len(d),
                "ci_lo": lo,
                "ci_hi": hi,
                "n_ge_0": int((d >= 0).sum()),
                "n_le_0": int((d <= 0).sum()),
                "n_eq_0": int((d == 0).sum()),
                "p_raw": bootstrap_p(d),
            }
            logged = boot_comps.set_index("comparison").loc[f"{a} - {b}"]
            assert np.isclose(row["p_raw"], logged[f"d{m}_p_raw"]), (a, b, m)
            assert np.isclose(lo, logged[f"d{m}_ci_lo"]) and np.isclose(
                hi, logged[f"d{m}_ci_hi"]
            )
            detail.append(row)
    detail = pd.DataFrame(detail)
    detail.to_csv(out / "bootstrap_detail.csv", index=False)

    preflight(out, [*mapping["patient_id"], *mapping["case_id"]])
    return {
        "verdict_auprc": verdict(sp_pos),
        "verdict_auroc": verdict(sp_auroc),
    }


@with_cli_args(["+postprocessing=tile/per_patient_breakdown"])
@hydra.main(
    config_path="../../configs", config_name="postprocessing", version_base=None
)
@autolog
def main(config: DictConfig, logger: MLFlowLogger) -> None:
    tag_parent_run(logger.run_id, config.bootstrap_run)
    logger.experiment.set_tag(logger.run_id, "code_commit", code_commit(*CODE))
    with TemporaryDirectory() as tmp:
        out = Path(tmp)
        verdicts = compute(config, out)
        logger.log_artifacts(tmp)
    for name, value in verdicts.items():
        logger.experiment.set_tag(logger.run_id, name, value)


if __name__ == "__main__":
    main()
