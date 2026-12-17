"""Check: slide AUROC by carcinoma share on the MMCI test set.

Checks the thesis numbers: slide AUROC of the carcinoma slides with < 5 % carcinoma nuclei against
the benign slides is 0.78 for the slide-label nuclei model and 0.99 for MIL on Virchow2; with
>= 5 % it is 0.94 and 0.99. Shares and nuclei-model scores (mean of the seeds) come from
`checks.mmci_missed_slides`, MIL scores from `tables/sl_predictions.json` of the MIL runs.
95 % percentile intervals from a patient bootstrap stratified by class, shared by all models.

Writes `auroc_share.csv`, `note.md`, `checks.json` and `bootstrap_resamples.npz` (multiplicities
per patient index, no patient ids) to `out_dir`.
"""

import json
import tempfile
from pathlib import Path

import hydra
import mlflow
import numpy as np
import pandas as pd
from mlflow.tracking import MlflowClient
from omegaconf import DictConfig
from rationai.mlkit import with_cli_args
from sklearn.metrics import roc_auc_score

from postprocessing.checks.mmci_missed_slides import SEEDS, slide_table


LEVEL = 0.95


def mil_scores(client: MlflowClient, run: str, slides: list[str]) -> np.ndarray:
    with tempfile.TemporaryDirectory() as tmp:
        path = client.download_artifacts(run, "tables/sl_predictions.json", tmp)
        j = json.loads(Path(path).read_text())
    sl = (
        pd.DataFrame(j["data"], columns=j["columns"])
        if "columns" in j
        else pd.DataFrame(j)
    )
    sl = sl.set_index("slide")["sl_prediction"]
    assert set(sl.index) == set(slides), f"{run}: slides != test slides"
    return sl.reindex(slides).to_numpy(np.float64)


def draw(rng: np.random.Generator, n: int, n_boot: int) -> np.ndarray:
    """(n_boot, n) multiplicities of n patients drawn with replacement."""
    d = rng.integers(0, n, size=(n_boot, n))
    return np.stack([np.bincount(r, minlength=n) for r in d])


def note(res: pd.DataFrame, pools: dict, per_seed: dict, config: DictConfig) -> str:
    b = config.bootstrap
    lines = [
        "# MMCI test: slide AUROC by carcinoma share (check)",
        "",
        (
            f"Carcinoma slides < 5 %: 5 from {len(pools['< 5 %'])} patients; >= 5 %: 32 from "
            f"{len(pools['>= 5 %'])} patients; benign: 50 from {len(pools['benign'])} patients. "
            f"Bootstrap: B = {b.n_resamples:,}, seed {b.seed}, patients stratified by class, "
            "shared across models."
        ),
        "",
    ]
    for r in res.itertuples():
        t = "" if pd.isna(r.thesis) else f" (thesis {r.thesis:.2f})"
        lines.append(
            f"- {r.model}, {r.group}: {r.AUROC:.3f} [{r.ci_lo:.3f}, {r.ci_hi:.3f}]{t}"
        )
    lines += [
        "",
        "Nuclei model, mean of the per-seed AUROCs (as run cd46b68f): "
        + ", ".join(f"{g} {np.mean(v):.3f}" for g, v in per_seed.items()),
        "",
    ]
    return "\n".join(lines)


@with_cli_args(["+postprocessing=checks/mmci_slide_auroc_share"])
@hydra.main(
    config_path="../../configs", config_name="postprocessing", version_base=None
)
def main(config: DictConfig) -> None:
    out = Path(config.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(config.mlflow_tracking_uri)
    client = MlflowClient()
    n_boot = int(config.bootstrap.n_resamples)

    meta, _ = slide_table(config, client, out)
    slides = meta["slide_id"].tolist()
    meta["patient_id"] = meta["patient_id"].astype(str)
    scores = {config.nuclei_label: meta["score_mean"].to_numpy()}
    for name, run in config.mil_runs.items():
        scores[f"MIL ({name})"] = mil_scores(client, run, slides)

    y = meta["is_carcinoma"].to_numpy(bool)
    share = meta["share"].to_numpy()
    neg = np.flatnonzero(~y)
    groups = {
        "< 5 %": np.flatnonzero(y & (share < config.small_share)),
        ">= 5 %": np.flatnonzero(y & (share >= config.small_share)),
    }
    assert len(neg) == config.expected_benign_slides
    assert [len(v) for v in groups.values()] == list(config.expected_group_slides)

    # stratified patient resamples: benign, < 5 %, >= 5 %
    rng = np.random.default_rng(int(config.bootstrap.seed))
    pools = {"benign": np.array(sorted(meta["patient_id"].iloc[neg].unique()))}
    for g, idx in groups.items():
        pools[g] = np.array(sorted(meta["patient_id"].iloc[idx].unique()))
    mult = {k: draw(rng, len(p), n_boot) for k, p in pools.items()}

    def weights(idx: np.ndarray, pool: str) -> np.ndarray:
        """(n_boot, len(idx)) weight of each slide = multiplicity of its patient."""
        col = {p: i for i, p in enumerate(pools[pool])}
        return mult[pool][:, [col[p] for p in meta["patient_id"].iloc[idx]]]

    thesis = {(t.model, t.group): t.auroc for t in config.thesis_auroc}
    w_neg = weights(neg, "benign")
    rows, q = [], (1 - LEVEL) / 2 * 100
    for g, idx in groups.items():
        sel = np.r_[idx, neg]
        yy = np.r_[np.ones(len(idx), bool), np.zeros(len(neg), bool)]
        w = np.hstack([weights(idx, g), w_neg])
        for name, s in scores.items():
            rep = np.empty(n_boot)
            for b in range(n_boot):
                keep = w[b] > 0
                rep[b] = roc_auc_score(yy[keep], s[sel][keep], sample_weight=w[b][keep])
            lo, hi = np.percentile(rep, [q, 100 - q])
            rows.append(
                {
                    "model": name,
                    "group": g,
                    "carcinoma_slides": len(idx),
                    "carcinoma_patients": len(pools[g]),
                    "benign_slides": len(neg),
                    "benign_patients": len(pools["benign"]),
                    "AUROC": float(roc_auc_score(yy, s[sel])),
                    "ci_lo": float(lo),
                    "ci_hi": float(hi),
                    "thesis": thesis.get((name, g)),
                }
            )
    res = pd.DataFrame(rows)
    res.to_csv(out / "auroc_share.csv", index=False)
    np.savez_compressed(
        out / "bootstrap_resamples.npz",
        seed=int(config.bootstrap.seed),
        **{f"multiplicities_{k}": v for k, v in mult.items()},
    )

    # nuclei model per-seed AUROCs, as run cd46b68f (mean of seeds 0.776 / 0.941)
    per_seed = {
        g: [
            float(
                roc_auc_score(
                    np.r_[np.ones(len(idx)), np.zeros(len(neg))],
                    meta[f"score_seed_{i}"].to_numpy()[np.r_[idx, neg]],
                )
            )
            for i in SEEDS
        ]
        for g, idx in groups.items()
    }
    point = res.set_index(["model", "group"])["AUROC"]
    checks = {
        "seed": int(config.bootstrap.seed),
        "n_resamples": n_boot,
        "pool_sizes": {k: len(v) for k, v in pools.items()},
        "nuclei_per_seed_auroc": per_seed,
        "nuclei_mean_of_seed_aurocs": {
            g: float(np.mean(v)) for g, v in per_seed.items()
        },
        "reproduces_thesis_at_2_decimals": {
            f"{m} {g}": round(float(point[m, g]), 2) == v
            for (m, g), v in thesis.items()
        },
    }
    (out / "checks.json").write_text(json.dumps(checks, indent=1))
    text = note(res, pools, per_seed, config)
    (out / "note.md").write_text(text)
    print(text)
    print(json.dumps(checks, indent=1))


if __name__ == "__main__":
    main()
