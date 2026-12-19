from hydra.utils import instantiate

from nuclei_graph.data.datamodules.base import BaseDataModule


class TileDataModule(BaseDataModule):
    """The tiles of the validation slides, for selecting the nuclei-to-tile thresholds.

    Models are not trained on tiles; the predictions of nucleus-level models are pooled
    to tiles (`postprocessing/tile`).
    """

    def setup(self, stage: str) -> None:
        assert stage == "validate", f"tiles are for validation only, not {stage}"
        assert self.split_size is not None
        assert self.eval_strategy is not None

        slides_df = self.load_df(self.metadata_uris_cfg["train"])
        _, validation_df = self.get_train_val_dfs(slides_df)
        self.validation_dataset = instantiate(
            self.dataset_cfg,
            metadata=validation_df,
            supervision=self.prepare_supervision(
                validation_df, self.eval_strategy.paths, self.eval_strategy
            ),
            carcinoma_filter=False,
        )
