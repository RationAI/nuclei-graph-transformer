import torch
from torch import Tensor, nn

from nuclei_graph.meta_archs.base import BaseMetaArch, binary_metrics
from nuclei_graph.nuclei_graph_typing import Batch, Outputs


class CropModelMetaArch(BaseMetaArch):
    def __init__(
        self,
        lr: float,
        warmup_epochs: int,
        net: nn.Module,
        selection_metric: str = "loss",
    ) -> None:
        super().__init__(lr, warmup_epochs, net)
        assert selection_metric in {"loss", "AUROC"}, selection_metric
        self.selection_metric = selection_metric

        self.val_graph_metrics = binary_metrics("validation/graph/")
        self.test_graph_metrics = binary_metrics("test/graph/")

        self.val_nuclei_metrics = binary_metrics("validation/nuclei/")
        self.test_nuclei_metrics = binary_metrics("test/nuclei/")

        self.best_val_graph_loss = float("inf")
        self.best_val_graph_auroc = float("-inf")
        self.best_val_graph_metrics: dict[str, Tensor] = {}
        self.val_step_graph_losses: list[Tensor] = []
        self.val_step_graph_sizes: list[int] = []

    def training_step(self, batch: Batch) -> Tensor:
        targets_graph = batch["labels"]["graph"]
        assert targets_graph is not None
        targets_graph = targets_graph.view(-1)

        outputs = self(batch)
        logits_graph = outputs["graph"].view(-1)
        loss_graph = self.bce(logits_graph, targets_graph)

        self.log(
            "train/graph/loss",
            loss_graph,
            on_step=True,
            on_epoch=True,
            prog_bar=True,
            batch_size=targets_graph.size(0),
        )

        return loss_graph

    def validation_step(self, batch: Batch) -> Outputs | None:
        logits = self(batch)

        # graph-level metrics
        targets_graph = batch["labels"]["graph"]
        assert targets_graph is not None
        targets_graph = targets_graph.view(-1)

        logits_graph = logits["graph"].view(-1)

        loss_graph = self.bce(logits_graph, targets_graph)
        self.log(
            "validation/graph/loss",
            loss_graph,
            on_epoch=True,
            prog_bar=True,
            batch_size=targets_graph.size(0),
        )
        if batch["sup_mask"].any():
            self.val_graph_metrics.update(
                torch.sigmoid(logits_graph), targets_graph.long()
            )

        batch_size = targets_graph.size(0)
        self.val_step_graph_losses.append(loss_graph.detach() * batch_size)
        self.val_step_graph_sizes.append(batch_size)

        # nuclei-level metrics
        seq_len = int(batch["seq_lens"].sum().item())
        sup_mask = batch["sup_mask"][:seq_len]

        targets_sup = batch["labels"]["nuclei"]
        assert targets_sup is not None
        targets_sup = targets_sup[:seq_len][sup_mask]

        logits_sup = logits["nuclei"][sup_mask].squeeze(-1)

        # a slide without supervised nuclei would log a NaN loss (mean of nothing)
        if logits_sup.numel() > 0:
            loss_sup = self.bce(logits_sup, targets_sup)
            self.log(
                "validation/nuclei/loss",
                loss_sup,
                on_epoch=True,
                prog_bar=True,
                batch_size=targets_sup.numel(),
            )
            self.val_nuclei_metrics.update(
                torch.sigmoid(logits_sup), targets_sup.long()
            )
        return logits

    def on_validation_epoch_end(self) -> None:
        # compute and reset nuclei-level metrics
        nuclei_metrics = self.val_nuclei_metrics.compute()
        self.log_dict(nuclei_metrics, on_epoch=True, prog_bar=True)
        self.val_nuclei_metrics.reset()

        # compute and reset graph-level metrics
        graph_metrics = self.val_graph_metrics.compute()
        self.log_dict(graph_metrics, on_epoch=True, prog_bar=True)
        self.val_graph_metrics.reset()

        if not self.val_step_graph_losses:
            return

        # compute the best validation graph loss
        total_loss = torch.stack(self.val_step_graph_losses).sum()
        total_size = sum(self.val_step_graph_sizes)
        val_loss = (total_loss / total_size).item()

        self.val_step_graph_losses.clear()
        self.val_step_graph_sizes.clear()

        # the sanity check sees only a few slides
        if self.trainer.sanity_checking:
            return

        val_auroc = float(graph_metrics["validation/graph/AUROC"])
        improved = (
            val_loss < self.best_val_graph_loss
            if self.selection_metric == "loss"
            else val_auroc > self.best_val_graph_auroc
        )
        self.best_val_graph_loss = min(self.best_val_graph_loss, val_loss)
        self.best_val_graph_auroc = max(self.best_val_graph_auroc, val_auroc)

        if improved:
            val_loss_name = "best/validation/graph/loss"
            best_metrics: dict[str, Tensor] = {
                val_loss_name: torch.tensor(val_loss, dtype=torch.float32),
                "best/graph/epoch": torch.tensor(
                    self.current_epoch, dtype=torch.float32
                ),
            }
            for k, v in graph_metrics.items():
                clean_key = k.replace("validation/", "best/")
                best_metrics[clean_key] = v

            self.best_val_graph_metrics = best_metrics
            self.log_dict(best_metrics, prog_bar=False)

    def test_step(self, batch: Batch) -> None:
        logits = self(batch)

        # graph-level metrics
        targets_graph = batch["labels"]["graph"]
        assert targets_graph is not None
        targets_graph = targets_graph.view(-1)

        logits_graph = logits["graph"].view(-1)

        loss_graph = self.bce(logits_graph, targets_graph)
        self.log(
            "test/graph/loss",
            loss_graph,
            on_epoch=True,
            prog_bar=True,
            batch_size=targets_graph.size(0),
        )
        if batch["sup_mask"].any():
            self.test_graph_metrics.update(
                torch.sigmoid(logits_graph), targets_graph.long()
            )

        # nuclei-level metrics
        seq_len = int(batch["seq_lens"].sum().item())
        sup_mask = batch["sup_mask"][:seq_len]

        targets_sup = batch["labels"]["nuclei"]
        assert targets_sup is not None
        targets_sup = targets_sup[:seq_len][sup_mask]

        logits_nuclei = logits["nuclei"]
        logits_sup = logits_nuclei[sup_mask].squeeze(-1)

        if logits_sup.numel() > 0:  # as in validation_step
            loss_sup = self.bce(logits_sup, targets_sup)
            self.log(
                "test/nuclei/loss",
                loss_sup,
                on_epoch=True,
                prog_bar=True,
                batch_size=targets_sup.numel(),
            )
            self.test_nuclei_metrics.update(
                torch.sigmoid(logits_sup), targets_sup.long()
            )

    def on_test_epoch_end(self) -> None:
        # compute and reset graph-level metrics
        graph_metrics = self.test_graph_metrics.compute()
        self.log_dict(graph_metrics, on_epoch=True, prog_bar=True)
        self.test_graph_metrics.reset()

        # compute and reset nuclei-level metrics
        nuclei_metrics = self.test_nuclei_metrics.compute()
        self.log_dict(nuclei_metrics, on_epoch=True, prog_bar=True)
        self.test_nuclei_metrics.reset()
