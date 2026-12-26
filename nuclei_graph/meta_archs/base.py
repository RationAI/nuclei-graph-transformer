from typing import Any

from lightning import LightningModule
from lightning.pytorch.utilities.types import OptimizerLRScheduler
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torchmetrics import MetricCollection
from torchmetrics.classification import (
    BinaryAUROC,
    BinaryAveragePrecision,
    BinaryPrecision,
    BinaryRecall,
)

from nuclei_graph.data.datamodules.collator import (
    ensure_block_mask,
    ensure_neighbors,
)
from nuclei_graph.nuclei_graph_typing import Batch, Outputs


def binary_metrics(prefix: str) -> MetricCollection:
    return MetricCollection(
        {
            "precision": BinaryPrecision(),
            "recall": BinaryRecall(),
            "AUROC": BinaryAUROC(),
            "AUPRC": BinaryAveragePrecision(),
        },
        prefix=prefix,
    )


class BaseMetaArch(LightningModule):
    """The network, its forward pass and its optimization, shared by the training levels."""

    def __init__(self, lr: float, warmup_epochs: int, net: nn.Module) -> None:
        super().__init__()
        self.lr = lr
        self.warmup_epochs = warmup_epochs
        self.net = net
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, inputs: Batch) -> Outputs:
        ensure_neighbors(inputs)
        ensure_block_mask(inputs)
        return self.net(
            x=inputs["features"],
            pos=inputs["pos"],
            block_mask=inputs["block_mask"],
            seq_lens=inputs["seq_lens"],
            neighbor_idx=inputs["global_neighbor_idx"],
            bboxes=inputs.get("bboxes"),
        )

    def predict_step(self, batch: Batch) -> Outputs:
        return self(batch)

    def _get_optimizer_params(self) -> list[dict[str, Any]]:
        decay_params = []
        no_decay_params = []

        for n, w in self.net.named_parameters():
            if not w.requires_grad:
                continue
            if w.ndim <= 1 or ".rope." in n:
                no_decay_params.append(w)
            else:
                decay_params.append(w)

        return [
            {"params": decay_params, "weight_decay": 1e-3},
            {"params": no_decay_params, "weight_decay": 0.0},
        ]

    def configure_optimizers(self) -> OptimizerLRScheduler:
        optimizer = AdamW(self._get_optimizer_params(), lr=self.lr)

        total_steps = self.trainer.estimated_stepping_batches
        assert self.trainer.max_epochs is not None  # set in config
        steps_per_epoch = total_steps // self.trainer.max_epochs
        warmup_steps = max(1, self.warmup_epochs * steps_per_epoch)

        scheduler = SequentialLR(
            optimizer,
            schedulers=[
                LinearLR(
                    optimizer,
                    start_factor=1e-2,
                    end_factor=1.0,
                    total_iters=int(warmup_steps),
                ),
                CosineAnnealingLR(
                    optimizer, T_max=int(total_steps - warmup_steps), eta_min=1e-6
                ),
            ],
            milestones=[int(warmup_steps)],
        )

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "step",
            },
        }
