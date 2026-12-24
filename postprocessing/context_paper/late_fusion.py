"""Pilot of the own-texture arm: a nucleus's own score added to a frozen model with context.

The logit of a stored model with context and the logit of a stored model without context are
joined by a logistic regression, fitted per seed on the validation nuclei. The second logit does
not depend on the surroundings, so in the exchange test only the first one moves. With outlines
in the context and texture in the own score, no nucleus sees the texture of another one. The
fused scores are read on the stored pieces of `piece_size_sweep` at one false-positive rate on
benign epithelium, and paired with each other.

    python -m postprocessing.context_paper.late_fusion
"""

import json

import hydra
import numpy as np
import pandas as pd
from numpy.typing import NDArray
from omegaconf import DictConfig
from rationai.mlkit import autolog, with_cli_args
from rationai.mlkit.lightning.loggers import MLFlowLogger
from scipy.optimize import minimize
from scipy.special import expit

import postprocessing.context_paper.coupling_table as coupling
import postprocessing.context_paper.piece_size_sweep as ps
import postprocessing.context_paper.transplant_heads as th_mod
import postprocessing.foci.receptive_field_radboud as rf
from postprocessing.common import results_folder
from postprocessing.context_paper.local_prior_posthoc import auroc, threshold_at_fpr
from postprocessing.foci.foci_radboud import stored_scores
from postprocessing.privacy import check_private
from postprocessing.transplants.context_transplant import run_ids


def fit(x: NDArray, y: NDArray) -> NDArray[np.float64]:
    """Weights of the columns of `x` and the intercept (last), both classes weighing alike."""
    mu, sd = x.mean(0), x.std(0)
    z = np.c_[(x - mu) / sd, np.ones(len(x))].astype(np.float64)
    w = np.where(y == 1, 0.5 / (y == 1).sum(), 0.5 / (y == 0).sum())

    def loss(beta: NDArray) -> tuple[float, NDArray]:
        t = z @ beta
        value = (w * (np.logaddexp(0, t) - y * t)).sum()
        return float(value), z.T @ (w * (expit(t) - y))

    beta = minimize(loss, np.zeros(z.shape[1]), jac=True, method="L-BFGS-B").x
    weights = beta[:-1] / sd
    return np.r_[weights, beta[-1] - weights @ mu]


def fuse(beta: NDArray, *scores: NDArray) -> NDArray[np.float64]:
    return sum(b * z for b, z in zip(beta, scores, strict=False)) + beta[-1]


def fitted(config: DictConfig) -> pd.DataFrame:
    """Per fusion and seed: the weights, the threshold and the validation AUROCs."""
    val = coupling.split_inputs(config, "validation")
    rate, _ = coupling.baseline_fpr(config, val)
    y, epithelium = val["data"]["y"], val["g"]["benign_epi"]
    models = config.coupling.configurations
    rows = []
    for name, f in config.late_fusion.fusions.items():
        used = [m for m in (f.context, f.own) if m is not None]
        for k, runs in enumerate(
            zip(*(models[m].eval_runs for m in used), strict=True), start=1
        ):
            found = [coupling.validation_logits(config, val["data"], r) for r in runs]
            assert all(z is not None for z in found), (name, k)
            beta = (
                fit(np.stack(found, 1), y) if len(used) == 2 else np.array([1.0, 0.0])
            )
            z = fuse(beta, *found)
            rows.append(
                {
                    "model": name,
                    "seed": k,
                    "weight_context": beta[0],
                    "weight_own": beta[1] if len(used) == 2 else 0.0,
                    "intercept": beta[-1],
                    "threshold": threshold_at_fpr(z[epithelium], rate),
                    "benign_epithelium_called": rate,
                    "auroc_validation": auroc(z[y == 1], z[y == 0]),
                    "auroc_validation_benign_epithelium": auroc(
                        z[y == 1], z[epithelium]
                    ),
                }
            )
    return pd.DataFrame(rows)


def exchange(config: DictConfig, fits: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Recall by size and critical sizes of every fusion, and their paired differences."""
    models = config.coupling.configurations
    data, ix = rf.test_data(config)
    W = rf.resample_weights(config, data, ix)
    units_dir = ps.sweep_dir(config, "units")
    units = pd.read_parquet(units_dir / "units.parquet")
    members = pd.read_parquet(units_dir / "members.parquet")
    meta, z_main = ps.load_sweep(config)
    main = z_main[z_main["role"] == ps.TARGET]
    logits = main[th_mod.KEYS].reset_index(drop=True)
    gid = logits["gid"].to_numpy()
    own = {}
    thresholds = {}
    for name, f in config.late_fusion.fusions.items():
        z, cols, _ = ps.model_logits(config, str(f.sweep), z_main)
        z = logits.merge(z[th_mod.KEYS + cols], on=th_mod.KEYS, validate="1:1")
        assert len(z) == len(logits)
        if f.own is not None and f.own not in own:
            scores = stored_scores(config, data, list(models[f.own].eval_runs))
            own[f.own] = [s[gid] for s in scores]
        rows = fits[fits["model"] == name]
        seeds = []
        for r, col in zip(rows.itertuples(), cols, strict=True):
            beta = np.array([r.weight_context, r.weight_own, r.intercept])
            alone = own[f.own][r.seed - 1] if f.own is not None else 0.0
            seeds.append(fuse(beta, z[col].to_numpy(np.float64), alone))
        logits[f"z_{name}"] = np.mean(seeds, 0)
        thresholds[str(name)] = float(rows["threshold"].mean())
    pt, _ = ps.piece_table(config, logits, meta, units, members)
    recall, critical, curves = ps.recall_tables(config, pt, units, W, thresholds)
    paired = []
    for a, b in config.late_fusion.between:
        one, base = (
            {("model", *k[1:]): v for k, v in curves.items() if k[0] == name}
            for name in (a, b)
        )
        t = ps.paired_differences(config, one, base)
        t = t.rename(columns={"proposed": "base", "value": "model"})
        t.insert(0, "base_model", b)
        t.insert(0, "model_name", a)
        paired.append(t)
    return {
        "recall_by_size": recall.rename(columns={"head": "model"}),
        "critical_size": critical.rename(columns={"head": "model"}),
        "paired_between": pd.concat(paired, ignore_index=True),
    }


@with_cli_args(["+postprocessing=context_paper/late_fusion"])
@hydra.main(
    config_path="../../configs", config_name="postprocessing", version_base=None
)
@autolog
def main(config: DictConfig, logger: MLFlowLogger) -> None:
    with results_folder(logger) as out:
        fits = fitted(config)
        fits.to_csv(out / "fits.csv", index=False)
        for name, table in exchange(config, fits).items():
            table.to_csv(out / f"{name}.csv", index=False)
        fusions = {k: dict(v) for k, v in config.late_fusion.fusions.items()}
        (out / "fusions.json").write_text(json.dumps(fusions, indent=1))
        runs = {r for c in config.coupling.configurations.values() for r in c.eval_runs}
        check_private(out, run_ids=run_ids(config) | runs)


if __name__ == "__main__":
    main()
