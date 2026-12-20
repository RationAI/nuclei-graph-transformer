"""ResumableModelCheckpoint: the best checkpoint, and a last.ckpt only while training runs."""

from pathlib import Path

import pytest
import torch
from lightning import Callback, LightningModule, Trainer
from lightning.pytorch.loggers import Logger
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from nuclei_graph.callbacks import ResumableModelCheckpoint


class Tiny(LightningModule):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Linear(2, 1)

    def training_step(self, batch, batch_idx):
        x, y = batch
        return nn.functional.mse_loss(self.net(x), y)

    def validation_step(self, batch, batch_idx):
        x, _ = batch
        # rises with the epoch: only epoch 0 is the best
        self.log("val_loss", float(self.current_epoch) + 0.0 * self.net(x).sum())

    def configure_optimizers(self):
        return torch.optim.SGD(self.parameters(), lr=0.01)


def loader() -> DataLoader:
    g = torch.Generator().manual_seed(0)
    return DataLoader(
        TensorDataset(torch.randn(8, 2, generator=g), torch.randn(8, 1, generator=g)),
        batch_size=4,
    )


class Held(Logger):
    """Records the checkpoints the callback holds whenever it notifies the loggers."""

    def __init__(self) -> None:
        super().__init__()
        self.held = []

    name = "held"
    version = 0

    def log_metrics(self, metrics, step=None) -> None:
        pass

    def log_hyperparams(self, params, *args, **kwargs) -> None:
        pass

    def after_save_checkpoint(self, checkpoint_callback) -> None:
        self.held.append(
            (
                Path(checkpoint_callback.best_model_path).name,
                Path(checkpoint_callback.last_model_path).name
                if checkpoint_callback.last_model_path
                else "",
            )
        )


def fit(tmp_path: Path, max_epochs: int, every: int, ckpt_path: str | None = None):
    ckpt = ResumableModelCheckpoint(
        dirpath=tmp_path,
        monitor="val_loss",
        mode="min",
        save_top_k=1,
        last_every_n_epochs=every,
    )
    logger = Held()
    trainer = Trainer(
        max_epochs=max_epochs,
        callbacks=[ckpt],
        logger=logger,
        enable_progress_bar=False,
        enable_model_summary=False,
        num_sanity_val_steps=0,
    )
    trainer.fit(Tiny(), loader(), loader(), ckpt_path=ckpt_path)
    return trainer, ckpt, logger


def test_last_every_n_epochs_and_removed_at_the_end(tmp_path: Path) -> None:
    _, ckpt, logger = fit(tmp_path, max_epochs=6, every=2)
    best = "epoch=0-step=2.ckpt"
    assert sorted(p.name for p in tmp_path.glob("*.ckpt")) == [best]
    assert ckpt.last_model_path == ""
    assert ckpt.best_model_path.endswith(best)
    # notifications: the best (epoch 0, no last.ckpt with it), last.ckpt after epochs 1, 3 and 5,
    # and at the end only the best, so the MLflow logger deletes last.ckpt
    assert logger.held == [(best, "")] + [(best, "last.ckpt")] * 3 + [(best, "")]


def test_resume_from_last(tmp_path: Path) -> None:
    first = tmp_path / "first"

    class Stop(Callback):
        def on_train_epoch_start(self, trainer, pl_module) -> None:
            if trainer.current_epoch == 4:
                raise RuntimeError("stopped")  # on_train_end does not run

    ckpt = ResumableModelCheckpoint(
        dirpath=first, monitor="val_loss", mode="min", last_every_n_epochs=2
    )
    trainer = Trainer(
        max_epochs=6,
        callbacks=[ckpt, Stop()],
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        num_sanity_val_steps=0,
    )
    with pytest.raises(RuntimeError, match="stopped"):
        trainer.fit(Tiny(), loader(), loader())
    last = first / "last.ckpt"
    assert last.exists()
    assert torch.load(last, weights_only=False)["epoch"] == 3
    trainer, _, _ = fit(tmp_path / "second", max_epochs=6, every=2, ckpt_path=str(last))
    assert trainer.current_epoch == 6
