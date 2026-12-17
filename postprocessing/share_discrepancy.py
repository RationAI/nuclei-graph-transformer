"""Why the |φ| shares of tab:res-concepts and of the logit-gap run differ (POST HOC, diagnostic).

Recomputes the share of each concept in Σ |φ| on PANDA Radboud test from the stored codes of the
analysed autoencoder, for the encoder's codes (l1) and the refitted ones (refit), over all nuclei
and over those with a mask class (annotated), and marks the definitions that reproduce the two
published sets of shares. The difference comes from the codes, not from the nuclei.

Writes share_discrepancy.csv (shares, active share and carcinoma share per concept), checks.json
and share_discrepancy.md, and logs them to one MLflow run.

    python -m postprocessing.share_discrepancy
"""

import json
from pathlib import Path

import hydra
import mlflow
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from omegaconf import DictConfig, OmegaConf
from rationai.mlkit import with_cli_args

from nuclei_graph.xai.metrics import LinearHead, concept_logit_weights
from nuclei_graph.xai.sae import load_autoencoder
from postprocessing.foci_radboud import preflight
from postprocessing.tile.bootstrap_pixel_vs_nuclei import git_info
from xai.concept_morphometry import concept_letters


CODE = (
    "postprocessing/share_discrepancy.py",
    "configs/postprocessing/share_discrepancy.yaml",
)


def nuclei_classes(config: DictConfig) -> tuple[np.ndarray, np.ndarray]:
    """Label and mask class of every test nucleus, in the order of the XAI index."""
    table = pq.read_table(config.paths.index, columns=["label"])
    labels = table["label"].to_numpy().astype(np.int8)
    foci, order = np.load(config.paths.foci), np.load(config.paths.xai_order)
    assert np.isin(labels, (0, 1)).all(), "unlabelled nuclei"
    assert np.array_equal(labels[order], foci["y"]), "index and foci differ"
    classes = np.empty(len(labels), np.int8)
    classes[order] = foci["cls"]
    return labels, classes


def code_sums(
    codes: np.ndarray, labels: np.ndarray, nuclei: np.ndarray, chunk_size: int
) -> pd.DataFrame:
    """Per latent: sum of the codes, active nuclei and active carcinoma nuclei."""
    sums = np.zeros((3, codes.shape[1]))
    for start in range(0, len(codes), chunk_size):
        part = slice(start, start + chunk_size)
        c = np.asarray(codes[part], np.float64)[nuclei[part]]
        active = c > 0
        carcinoma = labels[part][nuclei[part]] == 1
        sums += c.sum(0), active.sum(0), active[carcinoma].sum(0)
    return pd.DataFrame(sums.T, columns=["sum", "active", "active_carcinoma"])


def zeroed_entries(codes: dict[str, np.ndarray], chunk_size: int) -> int:
    """Active codes that the refit sets to zero; it must not activate any other."""
    zeroed = 0
    for start in range(0, len(codes["l1"]), chunk_size):
        part = slice(start, start + chunk_size)
        l1, refit = codes["l1"][part] > 0, codes["refit"][part] > 0
        assert not (refit & ~l1).any(), "refit active outside the encoder's support"
        zeroed += int((l1 & ~refit).sum())
    return zeroed


def shares_row(
    sums: pd.DataFrame, weights: np.ndarray, latents: dict[str, int], n: int
) -> dict:
    """Shares (%) of Σ |φ|, and active and carcinoma shares (%), per stable concept."""
    phi = np.abs(weights) * sums["sum"].to_numpy()
    share = 100 * phi / phi.sum()
    stable = {c: share[j] for c, j in latents.items()}
    row = {f"share_{c}": v for c, v in stable.items()}
    row["share_unstable"] = share.sum() - sum(stable.values())
    for c, j in latents.items():
        row[f"active_{c}"] = 100 * sums["active"][j] / n
        row[f"carcinoma_{c}"] = 100 * sums["active_carcinoma"][j] / sums["active"][j]
    return row


def compute(config: DictConfig) -> tuple[pd.DataFrame, dict]:
    autoencoder, _ = load_autoencoder(config.paths.sae)
    directions = autoencoder.decoder_weight.detach().double().numpy()
    weights = concept_logit_weights(directions, LinearHead.from_npz(config.paths.head))
    latent_of = {letter: j for j, letter in concept_letters(config.paths.letters)}
    latents = {c: latent_of[c] for c in config.concepts}
    for c, j in latents.items():
        assert (weights[j] < 0) == (c in config.negative), c

    labels, classes = nuclei_classes(config)
    codes = {v: np.load(p, mmap_mode="r") for v, p in config.paths.codes.items()}
    subsets = {"all": np.ones(len(labels), bool), "annotated": classes >= 1}
    rows = []
    for version, values in codes.items():
        for name, nuclei in subsets.items():
            n = int(nuclei.sum())
            sums = code_sums(values, labels, nuclei, config.chunk_size)
            row = shares_row(sums, weights, latents, n)
            for reference, shares in config.references.items():
                largest = max(abs(row[f"share_{c}"] - s) for c, s in shares.items())
                row[f"max_abs_diff_pp_vs_{reference}"] = largest
                row[f"reproduces_{reference}"] = largest <= config.tolerance_pp
            rows.append({"version": version, "nuclei": name, "n": n, **row})
    table = pd.DataFrame(rows)

    zeroed = zeroed_entries(codes, config.chunk_size)
    assert zeroed == config.refit_zeroed_entries, zeroed
    logged = pd.read_csv(config.paths.importance)
    logged = logged[logged["split"] == "test"].set_index("letter")
    over_all = table[table["nuclei"] == "all"].set_index("version")
    checks = {
        "nuclei": len(labels),
        "carcinoma_nuclei": int((labels == 1).sum()),
        "nuclei_without_mask_class": int((classes == 0).sum()),
        "active_entries_set_to_zero_by_refit": zeroed,
        **{
            f"{v}_vs_refit_run_max_abs_diff_pp": max(
                abs(over_all[f"share_{c}"][v] - 100 * logged[f"share_abs_phi_{v}"][c])
                for c in config.concepts
            )
            for v in codes
        },
    }
    return table, checks


def report(table: pd.DataFrame, checks: dict, config: DictConfig) -> str:
    names = [*config.concepts, "unstable"]
    runs = config.runs
    about = (
        "Shares in % of Σ |φ| over the 16 concepts, PANDA Radboud test; SAE training run "
        f"{runs.sae_training}, refit {runs.refit}. A definition reproduces a reference when "
        f"every share is within {config.tolerance_pp} pp."
    )
    lines = [
        "# |φ| shares of tab:res-concepts and of the logit-gap run (POST HOC, diagnostic)",
        "",
        about,
        "",
        "| Codes | Nuclei | n | " + " | ".join(names) + " | reproduces |",
        "|" + "---|" * (len(names) + 4),
    ]
    for _, r in table.iterrows():
        cells = " | ".join(f"{r[f'share_{c}']:.1f}" for c in names)
        found = [k for k in config.references if r[f"reproduces_{k}"]]
        lines.append(
            f"| {r['version']} | {r['nuclei']} | {r['n']:,} | {cells} | "
            f"{', '.join(found) or '-'} |"
        )
    for name, shares in config.references.items():
        cells = " | ".join(f"{shares[c]:.1f}" for c in names)
        lines.append(f"| *{name}* | | | {cells} | |")
    lines += ["", "```json", json.dumps(checks, indent=2), "```", ""]
    return "\n".join(lines)


@with_cli_args(["+postprocessing=share_discrepancy"])
@hydra.main(config_path="../configs", config_name="postprocessing", version_base=None)
def main(config: DictConfig) -> None:
    OmegaConf.resolve(config)
    out = Path(config.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    table, checks = compute(config)
    table.to_csv(out / "share_discrepancy.csv", index=False)
    (out / "checks.json").write_text(json.dumps(checks, indent=2))
    text = report(table, checks, config)
    (out / "share_discrepancy.md").write_text(text)
    print(text)
    preflight(out, set(config.runs.values()))
    if not config.log_mlflow:
        return

    git = git_info(*CODE)
    assert "dirty" not in git["code_commit"], "commit the code first"
    mlflow.set_tracking_uri(config.mlflow_tracking_uri)
    with mlflow.start_run(
        experiment_id=config.metadata.experiment_id,
        run_name=config.metadata.run_name,
        tags={
            "study": "share_discrepancy",
            "post_hoc": "true",
            **{f"{k}_run": v for k, v in config.runs.items()},
            "mlflow.note.content": config.metadata.description,
            **git,
        },
    ):
        mlflow.log_param("tolerance_pp", config.tolerance_pp)
        mlflow.log_artifacts(str(out))


if __name__ == "__main__":
    main()
