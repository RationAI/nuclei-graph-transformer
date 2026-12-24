"""The weights of a training at chosen epochs, next to its best checkpoint.

The best epoch differs between configurations, so a comparison of best checkpoints also compares
trainings of different length. With the weights at common epochs the comparison can be repeated
at equal length. They are logged to MLflow under `epoch_weights/epoch=<E>/checkpoint.ckpt` (E from
0, as in the names of the best checkpoints), outside `checkpoints/`: the logger deletes from that
folder what the checkpoint callback does not hold. A file holds the weights and no optimizer; it
can be predicted with (`checkpoint=`), not resumed from.
"""

from collections.abc import Sequence
from pathlib import Path
from tempfile import TemporaryDirectory

from lightning import Callback, LightningModule, Trainer


class EpochWeights(Callback):
    """Logs the weights after each of `epochs` trained epochs; `last` adds the final one."""

    def __init__(self, epochs: Sequence[int], last: bool = True) -> None:
        self.epochs = {int(e) for e in epochs}
        self.last = last

    def on_train_epoch_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        done = trainer.current_epoch + 1
        final = self.last and done == trainer.max_epochs
        if trainer.fast_dev_run or not (done in self.epochs or final):
            return
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "checkpoint.ckpt"
            trainer.save_checkpoint(path, weights_only=True)
            for logger in trainer.loggers if trainer.is_global_zero else []:
                logger.log_artifact(str(path), f"epoch_weights/epoch={done - 1}")
