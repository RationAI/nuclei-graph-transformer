"""EpochWeights: the weights after the chosen epochs and at the end, usable for a prediction."""

from pathlib import Path
from shutil import copy

import torch
from lightning import Trainer
from lightning.pytorch.loggers import CSVLogger
from test_resumable_checkpoint import Tiny, loader

from nuclei_graph.callbacks import EpochWeights, ResumableModelCheckpoint


class Store(CSVLogger):
    """Keeps the logged artifacts in a folder."""

    def log_artifact(self, local_path: str, artifact_path: str) -> None:
        folder = Path(self.log_dir) / artifact_path
        folder.mkdir(parents=True)
        copy(local_path, folder)


class Recording(Tiny):
    def on_train_epoch_end(self) -> None:
        self.weights = [*getattr(self, "weights", []), self.net.weight.detach().clone()]


def test_weights_after_the_chosen_epochs_and_at_the_end(tmp_path: Path) -> None:
    model, logger = Recording(), Store(tmp_path)
    best = ResumableModelCheckpoint(
        dirpath=tmp_path / "best",
        save_top_k=1,
        monitor="val_loss",
        last_every_n_epochs=1,
    )
    trainer = Trainer(
        max_epochs=5,
        accelerator="cpu",
        logger=logger,
        callbacks=[best, EpochWeights([2, 9])],
        enable_progress_bar=False,
        enable_model_summary=False,
        num_sanity_val_steps=0,
    )
    trainer.fit(model, loader(), loader())
    root = Path(logger.log_dir) / "epoch_weights"
    assert sorted(p.name for p in root.iterdir()) == ["epoch=1", "epoch=4"]
    for epoch in (1, 4):
        path = root / f"epoch={epoch}" / "checkpoint.ckpt"
        state = torch.load(path, weights_only=False)
        assert torch.equal(state["state_dict"]["net.weight"], model.weights[epoch])
        assert "optimizer_states" not in state
        fresh = Recording()
        trainer.validate(fresh, loader(), ckpt_path=str(path), verbose=False)
        assert torch.equal(fresh.net.weight, model.weights[epoch])
    assert [p.name for p in (tmp_path / "best").iterdir()] == ["epoch=0-step=2.ckpt"]
