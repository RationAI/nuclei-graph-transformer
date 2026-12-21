"""Pooled AUROC split by negative population (context paper, source level).

The pooled test AUROC of carcinoma against all benign nuclei is the weighted mean of two
comparisons: carcinoma against benign epithelium, and carcinoma against all other negatives,
weighted by the share of each among the negatives. Splitting the AUROC of every configuration
this way shows where the gain of a step (adding outlines, texture or context) comes from. From
the stored PANDA Radboud test predictions of the configurations of the coupling table; the
counts are checked against those of the thesis.

    python -m postprocessing.context_paper.negative_split
"""

import json
from pathlib import Path

import hydra
import numpy as np
import pandas as pd
from mlflow.artifacts import download_artifacts
from numpy.typing import NDArray
from omegaconf import DictConfig, OmegaConf
from rationai.mlkit import autolog, with_cli_args
from rationai.mlkit.lightning.loggers import MLFlowLogger
from scipy.stats import rankdata

import postprocessing.context_paper.coupling_table as ctab
import postprocessing.foci_training.small_foci_radboud as w1
from postprocessing.common import results_folder
from postprocessing.privacy import check_private


POPULATIONS = ("all", "benign_epithelium", "other_negatives")


def populations(
    y: NDArray, cls: NDArray, epithelium_class: int
) -> dict[str, NDArray[np.bool_]]:
    """Carcinoma and the negative populations (benign epithelium: vertex class `epithelium_class`)."""
    neg = y == 0
    be = neg & (cls == epithelium_class)
    return {
        "carcinoma": y == 1,
        "all": neg,
        "benign_epithelium": be,
        "other_negatives": neg & ~be,
    }


def auroc_by_population(z: NDArray, pops: dict[str, NDArray]) -> dict[str, float]:
    """Rank AUROC of carcinoma against each negative population (ties count half)."""
    pos, out = pops["carcinoma"], {}
    for name in POPULATIONS:
        sel = pos | pops[name]
        r = rankdata(z[sel])
        p = pos[sel]
        n1, n0 = int(p.sum()), int((~p).sum())
        out[name] = float((r[p].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
    return out


def split_gain(
    a: dict[str, float], b: dict[str, float], w_other: float
) -> dict[str, float]:
    """Gain from a to b, pooled and per population, and the parts of the pooled gain."""
    d = {k: b[k] - a[k] for k in POPULATIONS}
    part_be = (1 - w_other) * d["benign_epithelium"]
    part_other = w_other * d["other_negatives"]
    return {
        "gain_all": d["all"],
        "gain_benign_epithelium": d["benign_epithelium"],
        "gain_other_negatives": d["other_negatives"],
        "part_from_benign_epithelium": part_be,
        "part_from_other_negatives": part_other,
        "share_from_other_negatives": part_other / d["all"],
        "identity_error": d["all"] - part_be - part_other,
    }


def counts_check(config: DictConfig, pops: dict[str, NDArray]) -> dict:
    s = config.negative_split
    uri = f"mlflow-artifacts:/37/{s.counts_run}/artifacts/counts.csv"
    expected = pd.read_csv(download_artifacts(uri))
    expected = expected.set_index("split").loc["test"]
    out = {
        "nuclei": len(pops["carcinoma"]),
        "carcinoma": int(pops["carcinoma"].sum()),
        "benign_epithelium": int(pops["benign_epithelium"].sum()),
        "other_negatives": int(pops["other_negatives"].sum()),
        "expected_carcinoma": int(expected["n_carcinoma"]),
        "expected_epithelial": int(expected["n_epithelial"]),
    }
    out["share_of_negatives_outside_epithelium"] = out["other_negatives"] / int(
        pops["all"].sum()
    )
    assert out["carcinoma"] == out["expected_carcinoma"], out
    assert out["carcinoma"] + out["benign_epithelium"] == out["expected_epithelial"], (
        out
    )
    return out


def stage_analyze(config: DictConfig, out: Path) -> None:
    s = config.negative_split
    data = w1.load_split(config, "test")
    y, cls = data["y"].astype(np.int8), data["cls"]
    pops = populations(y, cls, int(s.epithelium_class))
    check = counts_check(config, pops)
    print(check, flush=True)
    w_other = check["share_of_negatives_outside_epithelium"]
    confs = config.coupling.configurations
    rows = []
    for name in s.configurations:
        for seed, run in enumerate(confs[name].eval_runs, 1):
            a = auroc_by_population(ctab.test_logits(config, data, run), pops)
            rows.append(
                {
                    "configuration": name,
                    "label": confs[name].label,
                    "seed": seed,
                    "eval_run": run[:8],
                    **a,
                }
            )
            print(rows[-1], flush=True)
    per = pd.DataFrame(rows)
    per["identity_error"] = per["all"] - (
        (1 - w_other) * per["benign_epithelium"] + w_other * per["other_negatives"]
    )
    per.to_csv(out / "auroc_by_negative_population_per_seed.csv", index=False)
    mean = per.groupby(["configuration", "label"], sort=False)[list(POPULATIONS)].mean()
    mean.reset_index().to_csv(out / "auroc_by_negative_population.csv", index=False)
    gains = []
    for a, b in s.steps:
        pa = per[per["configuration"] == a].reset_index(drop=True)
        pb = per[per["configuration"] == b].reset_index(drop=True)
        for k in range(len(pa)):
            g = split_gain(pa.loc[k].to_dict(), pb.loc[k].to_dict(), w_other)
            gains.append({"from": a, "to": b, "seed_pair": k + 1, **g})
    g = pd.DataFrame(gains)
    g.to_csv(out / "gain_split_per_seed_pair.csv", index=False)
    gm = g.groupby(["from", "to"], sort=False).agg(
        gain_all=("gain_all", "mean"),
        gain_benign_epithelium=("gain_benign_epithelium", "mean"),
        gain_other_negatives=("gain_other_negatives", "mean"),
        part_from_benign_epithelium=("part_from_benign_epithelium", "mean"),
        part_from_other_negatives=("part_from_other_negatives", "mean"),
        share_min=("share_from_other_negatives", "min"),
        share_max=("share_from_other_negatives", "max"),
    )
    gm["share_from_other_negatives"] = gm["part_from_other_negatives"] / gm["gain_all"]
    gm.reset_index().to_csv(out / "gain_split.csv", index=False)
    check["max_identity_error"] = float(
        max(per["identity_error"].abs().max(), g["identity_error"].abs().max())
    )
    assert check["max_identity_error"] < 1e-5, check
    (out / "checks.json").write_text(
        json.dumps(
            {**check, "settings": OmegaConf.to_container(s, resolve=True)}, indent=1
        )
    )
    pd.set_option("display.width", 250)
    print(mean.round(4).to_string())
    print(gm.round(4).to_string())


@with_cli_args(["+postprocessing=context_paper/negative_split"])
@hydra.main(
    config_path="../../configs", config_name="postprocessing", version_base=None
)
@autolog
def main(config: DictConfig, logger: MLFlowLogger) -> None:
    with results_folder(logger) as out:
        stage_analyze(config, out)
        confs = config.coupling.configurations
        runs = {
            r for n in config.negative_split.configurations for r in confs[n].eval_runs
        }
        check_private(out, run_ids=runs | {str(config.negative_split.counts_run)})


if __name__ == "__main__":
    main()
