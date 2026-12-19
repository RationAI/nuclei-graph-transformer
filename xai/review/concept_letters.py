"""Random letters that name the concepts of one SAE in a blinded review.

Stable concepts come first (A-H for the analysed SAE), then the unstable ones; one unstable
concept is set aside as the worked example. The key (`key_path`) maps the letters back to the
concepts and is read by all later analyses, so an existing key is never overwritten.
"""

import string
from pathlib import Path

import hydra
import numpy as np
import pandas as pd
from mlflow.artifacts import download_artifacts
from omegaconf import DictConfig
from rationai.mlkit import autolog, with_cli_args
from rationai.mlkit.lightning.loggers import MLFlowLogger

from xai.common import tag_run


def assign_letters(
    summary: pd.DataFrame,
    seed: int,
    example_concept: int | None,
    include_unstable: bool,
) -> pd.DataFrame:
    """Letter, section and concept, the example first; the order of the draws fixes the letters."""
    rng = np.random.default_rng(seed)
    stable = summary.loc[~summary["unstable"], "concept"].to_numpy()
    unstable = summary.loc[summary["unstable"], "concept"].to_numpy()
    example = rng.choice(unstable) if example_concept is None else example_concept

    rows = [("Example", "example", example)]
    main = rng.permutation(stable)
    additional = rng.permutation(unstable[unstable != example])
    concepts = [("main", concept) for concept in main]
    if include_unstable:
        concepts += [("additional", concept) for concept in additional]
    rows += [
        (letter, section, concept)
        for letter, (section, concept) in zip(
            string.ascii_uppercase[: len(concepts)], concepts, strict=True
        )
    ]
    return pd.DataFrame(rows, columns=["letter", "section", "concept"])


def letter_key(letters: pd.DataFrame, summary: pd.DataFrame) -> pd.DataFrame:
    """The letters with the statistics of their concepts."""
    stats = summary.set_index("concept").loc[letters["concept"]].reset_index(drop=True)
    columns = ["carcinoma_share_active", "activation_frequency", "share_abs_phi"]
    return pd.concat(
        [
            letters,
            stats["logit_weight"],
            stats["logit_weight_sign"].rename("sign"),
            stats[columns],
            stats["unstable"]
            .map({True: "unstable", False: "stable"})
            .rename("stability"),
            stats.filter(regex="^best_match_cosine"),
        ],
        axis=1,
    )


@with_cli_args(["+xai=review/concept_letters"])
@hydra.main(config_path="../../configs", config_name="xai", version_base=None)
@autolog
def main(config: DictConfig, logger: MLFlowLogger) -> None:
    tag_run(config, logger)
    summary = pd.read_csv(download_artifacts(config.concept_summary))
    letters = assign_letters(
        summary,
        config.letter_seed,
        config.example_concept,
        config.include_unstable,
    )

    key_path = Path(config.key_path)
    key_path.parent.mkdir(parents=True, exist_ok=True)
    letter_key(letters, summary).to_csv(key_path, index=False, mode="x")
    logger.log_artifact(str(key_path), "session")


if __name__ == "__main__":
    main()
