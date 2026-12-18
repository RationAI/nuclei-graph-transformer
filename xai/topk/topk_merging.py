"""Dominant latents of the TopK autoencoders against the concepts of the L1 autoencoder.

Writes `merging.csv`: per TopK model and seed, the latent with the largest share of |φ| on test, its
decoder cosine and activation correlation with the concepts `merge_concepts`, and the correlation of
its φ with the summed φ of the concepts in each set of `merge_sums`.

    python -m xai.topk.topk_merging
"""

from pathlib import Path

import hydra
import numpy as np
import pandas as pd
import torch
from numpy.typing import NDArray
from omegaconf import DictConfig
from rationai.mlkit import autolog, with_cli_args
from rationai.mlkit.lightning.loggers import MLFlowLogger

from nuclei_graph.mlflow_utils import tag_parent_run
from nuclei_graph.xai.activations import load_activations
from nuclei_graph.xai.metrics import LinearHead, concept_logit_weights
from nuclei_graph.xai.sae import load_autoencoder
from nuclei_graph.xai.topk import encode_topk, load_topk
from xai.common import REPO, code_commit
from xai.topk.compare_topk_concepts import dense_columns, sparse_importance, unit_rows


def pearson(x: NDArray, y: NDArray) -> float:
    return float(
        np.corrcoef(np.asarray(x, np.float64), np.asarray(y, np.float64))[0, 1]
    )


def merging_rows(
    model_name: str,
    seed: int,
    importance: pd.DataFrame,
    z: NDArray,
    direction: NDArray,
    kappa: NDArray,
    w_ref: NDArray,
    dirs_ref: NDArray,
    letters: pd.Series,
    config: DictConfig,
) -> list[dict]:
    top = importance.nsmallest(1, "rank").iloc[0]
    base = {
        "model": model_name,
        "seed": seed,
        "latent": int(top["latent"]),
        "share_abs_phi": float(top["share_abs_phi"]),
        "logit_weight": float(top["logit_weight"]),
        "frequency": float(top["frequency"]),
    }
    rows = [
        {
            **base,
            "concept": letters[j],
            "sae_index": j,
            "cosine": float(direction @ dirs_ref[j]),
            "correlation": pearson(z, kappa[:, j]),
        }
        for j in config.merge_concepts
    ]
    phi = z * top["logit_weight"]
    for group in config.merge_sums:
        summed = sum(kappa[:, j].astype(np.float64) * w_ref[j] for j in group)
        rows.append(
            {
                **base,
                "concept": "+".join(letters[j] for j in group),
                "sae_index": "+".join(map(str, group)),
                "cosine": np.nan,
                "correlation_phi": pearson(phi, summed),
            }
        )
    return rows


@with_cli_args(["+xai=topk/topk_merging"])
@hydra.main(config_path="../../configs", config_name="xai", version_base=None)
@autolog(
    log_config=False, log_stream=False
)  # attached to the TopK run: keep its configs/ and console.log
def main(config: DictConfig, logger: MLFlowLogger) -> None:
    tag_parent_run(logger.run_id, config.parent_run_id)
    commit, dirty = code_commit("xai", "nuclei_graph", "configs")
    logger.experiment.set_tag(
        logger.run_id,
        "xai.merging_code_commit",
        f"{commit}{' (dirty)' if dirty else ''}",
    )
    torch.set_num_threads(config.num_threads)
    out = Path(config.output_dir)
    for source in (__file__, "configs/xai/topk/topk_merging.yaml"):
        logger.log_artifact(str(REPO / source), "code")

    head = LinearHead.from_npz(str(Path(config.activations_dir) / "head.npz"))
    test = load_activations(config.activations_dir, "test")
    key = pd.read_csv(config.deck_key)
    letters = key.set_index("concept")["letter"].astype(str)
    reference = load_autoencoder(config.reference_models[config.reference_seed])[0]
    dirs_ref = unit_rows(reference.decoder_weight)
    w_ref = concept_logit_weights(
        reference.decoder_weight.detach().double().numpy(), head
    )
    kappa = np.load(config.reference_codes)
    topk_dir = Path(config.topk_dir)

    rows = []
    for spec, stored in ((config.undercomplete, False), (config.main, True)):
        for s in spec.seeds:
            name = f"topk_m{spec.num_latents}_k{spec.k}_seed{s}"
            model = load_topk(str(topk_dir / "models" / f"{name}.pt"))[0]
            if stored:
                indices = np.load(topk_dir / "codes" / name / "codes_test_indices.npy")
                values = np.load(topk_dir / "codes" / name / "codes_test_values.npy")
            else:
                indices, values = encode_topk(model, test.h)
            U = model.decoder_weight.detach().double().numpy()
            importance = sparse_importance(
                indices, values, concept_logit_weights(U, head)
            )
            latent = int(importance.nsmallest(1, "rank")["latent"].iloc[0])
            z = dense_columns(indices, values, [latent])[:, 0]
            rows += merging_rows(
                name,
                s,
                importance,
                z,
                unit_rows(model.w_dec)[latent],
                kappa,
                w_ref,
                dirs_ref,
                letters,
                config,
            )
    merging = pd.DataFrame(rows)
    merging.to_csv(out / "merging.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(merging.round(3).to_string(index=False))

    logger.log_artifact(str(out / "merging.csv"), "comparison")


if __name__ == "__main__":
    main()
