"""Checks the iCAIRD training and testing configs against the slide tables and the labels.

Training: no low grade in the training and validation slides; the validation slides are
supervised as in training (positive slides: the nuclei inside the annotations as 1, the rest
ignored; negative slides: every nucleus as 0). Testing: the same with the pathologist's regions,
no slide shared with training, and the dense `annotation` mode must refuse these labels.
Prints the composition of the splits and stops at the first failed check.

    python -m preprocessing.metadata.mapping.check_icaird_cervix
"""

from pathlib import Path
from types import SimpleNamespace

import hydra
import pandas as pd
from hydra import compose
from hydra.utils import instantiate
from mlflow.artifacts import download_artifacts
from omegaconf import DictConfig, OmegaConf
from rationai.mlkit import with_cli_args

from nuclei_graph.data.datamodules.base import BaseDataModule
from nuclei_graph.data.supervision import SupervisionStrategy


POSITIVE = {"high_grade", "malignant"}


def data_config(config: DictConfig, overrides: list[str]) -> DictConfig:
    """The data section of the composed ml config, with the tables to check."""
    uris = [f"dataset.mlflow_uris.metadata.{s}={u}" for s, u in config.tables.items()]
    data = compose("ml", overrides=[*overrides, *uris]).data
    for key in ("metadata", "supervision"):
        section = OmegaConf.to_container(data[key], resolve=True)
        print(OmegaConf.to_yaml({key: section}))
    return data


def data_module(data: DictConfig) -> SimpleNamespace:
    """The part of the data module that reads the tables and the labels."""
    module = SimpleNamespace(
        metadata_uris_cfg=data.metadata,
        split_size=data.get("split_size"),
        load_df=lambda uri, cols=None: pd.read_parquet(
            download_artifacts(uri), columns=cols
        ),
        get_train_val_dfs=None,
    )
    module.get_carcinoma_map = lambda df: BaseDataModule.get_carcinoma_map(module, df)
    return module


def check_table(name: str, df: pd.DataFrame) -> None:
    groups = df.groupby(["category", "is_carcinoma"])
    counts = groups.agg(slides=("slide_id", "size"), nuclei=("nuclei_count", "sum"))
    print(f"{name}: {len(df)} slides\n{counts.to_string()}\n")
    assert not df["category"].eq("low_grade").any(), f"low grade in {name}"
    assert (df["is_carcinoma"] == df["category"].isin(POSITIVE)).all(), name


def check_supervision(
    module: SimpleNamespace, strategy_config: DictConfig, df: pd.DataFrame
) -> pd.DataFrame:
    """Checks every slide of `df`; its numbers of nuclei and supervised nuclei."""
    assert strategy_config.mode == "annotation_sparse"
    assert strategy_config.get("ignore_dir") is None
    strategy = instantiate(strategy_config)
    supervision = BaseDataModule.prepare_supervision(
        module, df, strategy.paths, strategy
    )
    rows = []
    for row in df.itertuples():
        nuclei = supervision.supervision_map[row.slide_id].nuclei_supervision
        n = int(row.nuclei_count)
        mask, targets = nuclei.get_sup_mask(n), nuclei.get_targets(n)
        if row.is_carcinoma:
            path = Path(strategy.paths["annot_dir"]) / f"{row.slide_id}.parquet"
            labels = pd.read_parquet(path)["annot_label"].to_numpy()
            assert len(labels) == n, f"{row.slide_id}: labels differ from the nuclei"
            assert (mask.numpy() == (labels == 1)).all(), row.slide_id
            assert (targets[mask] == 1).all(), row.slide_id
        else:
            assert mask.all() and (targets == 0).all(), row.slide_id
        rows.append({"nuclei": n, "supervised": int(mask.sum())})
    return pd.DataFrame(rows, index=df.index)


@with_cli_args(["+preprocessing=metadata/mapping/check_icaird_cervix"])
@hydra.main(
    config_path="../../../configs", config_name="preprocessing", version_base=None
)
def main(config: DictConfig) -> None:
    train_data = data_config(config, ["mode=fit"])
    module = data_module(train_data)
    train, valid = BaseDataModule.load_train_val_dfs(module)
    check_table("train", train)
    check_table("valid", valid)
    supervision = train_data.supervision
    assert supervision.eval_strategy == supervision.train_strategy
    counts = check_supervision(module, supervision.eval_strategy, valid)
    print(counts.groupby(valid["category"]).sum().to_string(), "\n")

    test_data = data_config(
        config,
        [
            "~experiment/modeling/training",
            f"+experiment/modeling/testing={config.testing_experiment}",
            "checkpoint=unused",
        ],
    )
    strategy = test_data.supervision.eval_strategy
    module = data_module(test_data)
    test = module.load_df(test_data.metadata.test)
    check_table("test", test)
    assert not set(test["slide_id"]) & {*train["slide_id"], *valid["slide_id"]}
    try:
        SupervisionStrategy("annotation", annot_dir=strategy.annot_dir)
    except ValueError:
        pass
    else:
        raise AssertionError("dense annotation mode accepted the sparse labels")

    # slides whose regions are not exported yet have no labels
    labelled = {p.stem for p in Path(strategy.annot_dir).glob("*.parquet")}
    ready = test[~test["is_carcinoma"] | test["slide_id"].isin(labelled)]
    counts = check_supervision(module, strategy, ready)
    groups = [ready["category"], ready["subcategory"].where(ready["is_carcinoma"], "")]
    print(counts.groupby(groups).sum().assign(slides=counts.groupby(groups).size()))
    print(f"\nall checks passed; {len(test) - len(ready)} slides without labels")


if __name__ == "__main__":
    main()
