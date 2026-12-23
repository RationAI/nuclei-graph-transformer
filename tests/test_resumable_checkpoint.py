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
    """A linear model whose validation loss depends only on the epoch.

    With `falling` it falls with the epoch (every epoch is the best so far); otherwise it
    rises (only epoch 0 is the best).
    """

    def __init__(self, falling: bool = False) -> None:
        super().__init__()
        torch.manual_seed(0)
        self.net = nn.Linear(2, 1)
        self.sign = -1.0 if falling else 1.0
        self.trained_epochs: list[int] = []
        self.validated_epochs: list[int] = []

    def training_step(self, batch, batch_idx):
        x, y = batch
        return nn.functional.mse_loss(self.net(x), y)

    def on_train_epoch_start(self) -> None:
        self.trained_epochs.append(self.current_epoch)

    def validation_step(self, batch, batch_idx):
        x, _ = batch
        loss = self.sign * float(self.current_epoch) + 0.0 * self.net(x).sum()
        self.log("val_loss", loss)

    def on_validation_epoch_end(self) -> None:
        self.validated_epochs.append(self.current_epoch)

    def configure_optimizers(self):
        optimizer = torch.optim.SGD(self.parameters(), lr=0.1)
        # a schedule per step, as the models have: a resumed run has to continue it
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.9)
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "step"},
        }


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


def fit(
    tmp_path: Path,
    max_epochs: int,
    every: int,
    ckpt_path: str | None = None,
    falling: bool = False,
    **trainer_options,
):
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
        **trainer_options,
    )
    trainer.fit(Tiny(falling), loader(), loader(), ckpt_path=ckpt_path)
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


def test_best_checkpoint_of_an_epoch_that_writes_last(tmp_path: Path) -> None:
    """An epoch that writes last.ckpt can also be the best one.

    Lightning skips the decision on the best checkpoint when a checkpoint was already saved at
    the same step, so last.ckpt has to be written after it.
    """
    _, ckpt, logger = fit(tmp_path, max_epochs=6, every=2, falling=True)
    best = [f"epoch={e}-step={2 * (e + 1)}.ckpt" for e in range(6)]
    assert sorted(p.name for p in tmp_path.glob("*.ckpt")) == [best[5]]
    assert ckpt.best_model_path.endswith(best[5])
    assert float(ckpt.best_model_score) == -5.0
    # every epoch stores its checkpoint; epochs 1, 3 and 5 then write last.ckpt, which
    # holds the decision of its own epoch (a resumed run starts from it)
    assert logger.held == [
        (best[0], ""),
        (best[1], ""),
        (best[1], "last.ckpt"),
        (best[2], "last.ckpt"),
        (best[3], "last.ckpt"),
        (best[3], "last.ckpt"),
        (best[4], "last.ckpt"),
        (best[5], "last.ckpt"),
        (best[5], "last.ckpt"),
        (best[5], ""),
    ]


def test_validation_every_second_epoch(tmp_path: Path) -> None:
    """Lightning then decides on the best checkpoint at the end of the validation."""
    _, ckpt, logger = fit(
        tmp_path, max_epochs=6, every=2, falling=True, check_val_every_n_epoch=2
    )
    best = {e: f"epoch={e}-step={2 * (e + 1)}.ckpt" for e in (1, 3, 5)}
    assert sorted(p.name for p in tmp_path.glob("*.ckpt")) == [best[5]]
    assert float(ckpt.best_model_score) == -5.0
    assert logger.held == [
        (best[1], ""),
        (best[1], "last.ckpt"),
        (best[3], "last.ckpt"),
        (best[3], "last.ckpt"),
        (best[5], "last.ckpt"),
        (best[5], "last.ckpt"),
        (best[5], ""),
    ]


def interrupted(folder: Path, falling: bool) -> Path:
    """A training of six epochs stopped from outside at the start of epoch 4; its last.ckpt."""

    class Stop(Callback):
        def on_train_epoch_start(self, trainer, pl_module) -> None:
            if trainer.current_epoch == 4:
                raise RuntimeError("stopped")  # on_train_end does not run

    ckpt = ResumableModelCheckpoint(
        dirpath=folder, monitor="val_loss", mode="min", last_every_n_epochs=2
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
        trainer.fit(Tiny(falling), loader(), loader())
    return folder / "last.ckpt"


@pytest.mark.parametrize("falling", [False, True])
def test_resume_from_last(tmp_path: Path, falling: bool) -> None:
    last = interrupted(tmp_path / "first", falling)
    assert last.exists()
    stored = torch.load(last, weights_only=False)
    assert (stored["epoch"], stored["global_step"]) == (3, 8)
    state = next(
        v for k, v in stored["callbacks"].items() if "ResumableModelCheckpoint" in k
    )
    # last.ckpt knows the best checkpoint up to and including its own epoch
    best_so_far = "epoch=3-step=8.ckpt" if falling else "epoch=0-step=2.ckpt"
    assert state["best_model_path"].endswith(best_so_far)

    resumed, ckpt, _ = fit(
        tmp_path / "first", max_epochs=6, every=2, ckpt_path=str(last), falling=falling
    )
    whole, _, _ = fit(tmp_path / "whole", max_epochs=6, every=2, falling=falling)
    # the resumed run trains and validates the two missing epochs, nothing twice
    assert resumed.lightning_module.trained_epochs == [4, 5]
    assert resumed.lightning_module.validated_epochs == [4, 5]
    assert (resumed.current_epoch, resumed.global_step) == (6, 12)
    assert (whole.current_epoch, whole.global_step) == (6, 12)
    # and ends where the uninterrupted training ends: weights and learning rate
    for a, b in zip(
        resumed.lightning_module.net.parameters(),
        whole.lightning_module.net.parameters(),
        strict=True,
    ):
        assert torch.equal(a, b)
    rates = [t.optimizers[0].param_groups[0]["lr"] for t in (resumed, whole)]
    assert rates[0] == rates[1] == pytest.approx(0.1 * 0.9**12)
    best = "epoch=5-step=12.ckpt" if falling else "epoch=0-step=2.ckpt"
    assert ckpt.best_model_path.endswith(best)
    assert sorted(p.name for p in (tmp_path / "first").glob("*.ckpt")) == [best]
