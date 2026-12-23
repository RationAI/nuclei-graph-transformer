"""Best checkpoint plus a rolling `last.ckpt` to resume an interrupted run.

The best checkpoint is kept as before. `last.ckpt` is rewritten every `last_every_n_epochs`
epochs, so a run stopped from outside can resume from where it stopped (`checkpoint=` the
last.ckpt) instead of from its best epoch. It is written at the end of the training epoch,
after the decision on the best checkpoint of that epoch: Lightning skips that decision when
a checkpoint was already saved at the same step. When training ends normally, `last.ckpt` is
deleted, locally and from MLflow, so a finished run keeps only its best checkpoint.
"""

from weakref import proxy

from lightning import LightningModule, Trainer
from lightning.pytorch.callbacks import ModelCheckpoint
from torch import Tensor


class ResumableModelCheckpoint(ModelCheckpoint):
    def __init__(self, *args, last_every_n_epochs: int = 1, **kwargs) -> None:
        assert last_every_n_epochs >= 1, "last_every_n_epochs must be at least 1"
        kwargs.pop("save_last", None)
        super().__init__(*args, save_last=True, **kwargs)
        self.last_every_n_epochs = last_every_n_epochs
        self._last_due = False

    def _save_last_checkpoint(
        self, trainer: Trainer, monitor_candidates: dict[str, Tensor]
    ) -> None:
        # Lightning would also write last.ckpt with every new best checkpoint; only the
        # epoch interval below writes it
        if self._last_due:
            super()._save_last_checkpoint(trainer, monitor_candidates)

    def on_train_epoch_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        # the best checkpoint of this epoch first: decided here, or at the end of the
        # validation that ran before this hook
        super().on_train_epoch_end(trainer, pl_module)
        if (
            trainer.fast_dev_run
            or (trainer.current_epoch + 1) % self.last_every_n_epochs
        ):
            return
        self._last_due = True
        try:
            self._save_last_checkpoint(trainer, self._monitor_candidates(trainer))
        finally:
            self._last_due = False

    def on_train_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        super().on_train_end(trainer, pl_module)
        if not self.last_model_path:
            return
        self._remove_checkpoint(trainer, self.last_model_path)
        self.last_model_path = ""
        # the loggers drop the checkpoints the callback no longer holds (MLflow's last.ckpt)
        if trainer.is_global_zero:
            for logger in trainer.loggers:
                logger.after_save_checkpoint(proxy(self))
