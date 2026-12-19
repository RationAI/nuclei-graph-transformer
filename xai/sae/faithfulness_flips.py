"""Decision flips of the concept reconstruction on the test nuclei (tab:res-faithfulness).

A nucleus flips when the model's logit and the logit reconstructed from the concepts lie on
different sides of a threshold: 0 (probability 0.5) or the Youden threshold of the validation
nuclei. Rates are reported for all nuclei and for those near the threshold, per label, for the
SAE codes, the refitted codes and a PCA baseline. Only stored activations and codes are used.

    python -m xai.sae.faithfulness_flips +experiment=xai/radboud
"""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import hydra
import numpy as np
import pandas as pd
from mlflow.artifacts import download_artifacts
from numpy.typing import NDArray
from omegaconf import DictConfig
from rationai.mlkit import autolog, with_cli_args
from rationai.mlkit.lightning.loggers import MLFlowLogger

from nuclei_graph.xai.activations import Activations, load_activations
from nuclei_graph.xai.metrics import LinearHead
from nuclei_graph.xai.runtime import setup_precision
from nuclei_graph.xai.sae import encode, load_autoencoder
from postprocessing.error_analysis.patient_score_quantiles_mmci import youden_threshold
from xai.common import tag_run


ALL = "all"
KEYS = ["variant", "threshold", "band", "label"]


def logit(p: float) -> float:
    return float(np.log(p) - np.log1p(-p))


def margin_name(margin: float) -> str:
    return f"|z-t|<{margin:g}"


def head_logits(
    head: LinearHead, activations: Activations, chunk_size: int
) -> NDArray[np.float64]:
    """The logits z = wᵀh + β of every nucleus."""
    return np.concatenate(
        [head(activations.z(r)) for r in activations.chunks(chunk_size)]
    )


def reconstructed_logits(
    variant: DictConfig,
    head: LinearHead,
    test: Activations,
    chunk_size: int,
    device: str,
) -> NDArray[np.float64]:
    """The reconstructed logits ẑ = wᵀD(κ) + β of every test nucleus."""
    model = load_autoencoder(variant.model)[0]
    decoder = model.decoder_weight.detach().double().cpu().numpy()
    bias = model.decoder_bias.detach().double().cpu().numpy()
    if variant.codes is None:
        codes = encode(model.to(device), test.h, device=device).numpy()
    else:
        codes = np.load(variant.codes, mmap_mode="r")
    assert codes.shape == (len(test.labels), len(decoder)), codes.shape
    return np.concatenate(
        [
            head(np.asarray(codes[r], np.float64) @ decoder + bias)
            for r in test.chunks(chunk_size)
        ]
    )


def flip_rows(
    z: NDArray,
    z_hat: NDArray,
    labels: NDArray,
    t: float,
    strict: bool,
    margins: list[float],
) -> list[dict]:
    """Flips at `t` (z > t if `strict`, else z ≥ t) per margin and label."""
    above, above_hat = (z > t, z_hat > t) if strict else (z >= t, z_hat >= t)
    flip = above != above_hat
    bands = {ALL: np.ones_like(flip)}
    bands |= {margin_name(m): np.abs(z - t) < m for m in margins}
    rows = []
    for band, near in bands.items():
        for label, selected in (
            (ALL, near),
            ("carcinoma", near & (labels == 1)),
            ("benign", near & (labels == 0)),
        ):
            n, flips = int(selected.sum()), int((flip & selected).sum())
            to_benign = int((flip & selected & above).sum())
            rows.append(
                {
                    "band": band,
                    "label": label,
                    "n": n,
                    "flips": flips,
                    "flip_rate": flips / n if n else np.nan,
                    "flips_to_benign": to_benign,
                    "flips_to_carcinoma": flips - to_benign,
                }
            )
    return rows


def compare_with_refit(table: pd.DataFrame, config: DictConfig) -> dict:
    """[stored, recomputed] flip rates at t = 0 of the variants of `xai.sae.refit_magnitudes`."""
    stored = pd.read_csv(download_artifacts(config.refit_metrics)).query(
        "split == 'test'"
    )
    stored = stored.set_index("variant")
    mine = table.query("threshold == 'zero' and z == 'head_h' and label == 'all'")
    mine = mine.set_index(["variant", "band"])
    result = {}
    for stored_name, name in config.refit_variants.items():
        reference = stored.loc[stored_name]
        overall = mine.loc[(name, ALL)]
        near = mine.loc[(name, margin_name(config.flip_margin))]
        recomputed = {
            "flip_rate": overall["flip_rate"],
            "flip_rate_small_logit": near["flip_rate"],
            "share_small_logit": near["n"] / overall["n"],
        }
        result[stored_name] = {
            key: [float(reference[key]), float(value)]
            for key, value in recomputed.items()
        }
    return result


def evaluate(config: DictConfig) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """All flip counts, the flip rates as a table (one column per variant) and the checks."""
    activations_dir = Path(config.activations_dir)
    head = LinearHead.from_npz(str(activations_dir / "head.npz"))
    validation = load_activations(activations_dir, "validation")
    test = load_activations(activations_dir, "test")
    labels = test.labels
    assert set(np.unique(labels)) <= {0, 1}

    logits = {
        "head_h": head_logits(head, test, config.chunk_size),
        "stored_logits": np.asarray(test.logits, np.float64),
    }
    youden = json.loads(Path(download_artifacts(config.youden_thresholds)).read_text())
    youden = youden["thresholds"]["youden"]
    p_youden = float(youden["threshold"])
    thresholds = {
        "zero": {"logit": 0.0, "probability": 0.5, "strict": True},
        "youden": {"logit": logit(p_youden), "probability": p_youden, "strict": False},
    }

    rows = []
    for variant, variant_config in config.variants.items():
        z_hat = reconstructed_logits(
            variant_config, head, test, config.chunk_size, config.device
        )
        for threshold, t in thresholds.items():
            ties = (logits["head_h"] == t["logit"]) | (z_hat == t["logit"])
            for reference, z in logits.items():
                rows += [
                    {
                        "variant": variant,
                        "threshold": threshold,
                        "t_logit": t["logit"],
                        "t_probability": t["probability"],
                        "z": reference,
                        **row,
                        "ties_at_t": int(ties.sum()),
                    }
                    for row in flip_rows(
                        z,
                        z_hat,
                        labels,
                        t["logit"],
                        t["strict"],
                        list(config.margins),
                    )
                ]
    table = pd.DataFrame(rows)

    main_rows = table.query("z == 'head_h'")
    rates = main_rows.pivot_table(
        index=KEYS[1:], columns="variant", values="flip_rate", sort=False
    )
    first = main_rows[main_rows["variant"] == next(iter(config.variants))]
    rates.insert(0, "n", first.set_index(KEYS[1:])["n"])

    own_threshold, own_j = youden_threshold(
        validation.labels, head_logits(head, validation, config.chunk_size)
    )
    by_reference = table.set_index(KEYS).groupby("z")["flip_rate"]
    difference = by_reference.get_group("stored_logits") - by_reference.get_group(
        "head_h"
    )
    info = {
        "n_test": len(labels),
        "n_carcinoma": int(labels.sum()),
        "youden": {
            "probability": p_youden,
            "logit": logit(p_youden),
            "J": youden["J"],
            "validation": youden["validation"],
        },
        "youden_this_seed_validation": {
            "logit": own_threshold,
            "probability": float(1 / (1 + np.exp(-own_threshold))),
            "J": own_j,
        },
        "max_abs_head_vs_stored_logits": float(
            np.abs(logits["head_h"] - logits["stored_logits"]).max()
        ),
        "max_abs_flip_rate_head_vs_stored_logits": float(difference.abs().max()),
        "refit_run_stored_vs_recomputed": compare_with_refit(table, config),
    }
    return table, rates, info


@with_cli_args(["+xai=sae/faithfulness_flips"])
@hydra.main(config_path="../../configs", config_name="xai", version_base=None)
@autolog
def main(config: DictConfig, logger: MLFlowLogger) -> None:
    tag_run(config, logger)
    for key, value in setup_precision(config.matmul_precision).items():
        logger.experiment.set_tag(logger.run_id, key, value)

    table, rates, info = evaluate(config)
    print(rates.to_string(float_format=lambda x: f"{x:.4f}"))
    print(json.dumps(info, indent=2))

    with TemporaryDirectory() as tmp:
        out = Path(tmp)
        table.to_csv(out / "faithfulness_flips.csv", index=False)
        rates.to_csv(out / "faithfulness_flips_table.csv")
        (out / "faithfulness_flips_info.json").write_text(json.dumps(info, indent=2))
        logger.log_artifacts(tmp, "faithfulness_flips")


if __name__ == "__main__":
    main()
