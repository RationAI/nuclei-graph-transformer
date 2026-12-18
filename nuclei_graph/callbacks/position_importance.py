import tempfile
from pathlib import Path
from typing import Any

import mlflow
import pandas as pd
import torch
from lightning import Callback, LightningModule, Trainer
from mlflow.tracking import MlflowClient
from torchmetrics import MetricCollection
from torchmetrics.classification import (
    BinaryAccuracy,
    BinaryAUROC,
    BinaryAveragePrecision,
    BinaryPrecision,
    BinaryPrecisionRecallCurve,
    BinaryRecall,
    BinarySpecificity,
)
from tqdm import tqdm

from nuclei_graph.callbacks.curves import curve_table
from nuclei_graph.nuclei_graph_typing import Batch


class PositionImportanceCallback(Callback):
    """Logs the drop of the test metrics when the positions of the nuclei are shuffled."""

    def __init__(self, mlflow_run_id: str | None = None) -> None:
        super().__init__()
        self.mlflow_run_id = mlflow_run_id
        self.cached_batches: list[Batch] = []

    def on_test_batch_end(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        outputs: Any,
        batch: Batch,
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> None:
        if trainer.sanity_checking:
            return
        self.cached_batches.append(batch)

    @torch.no_grad()
    def on_test_epoch_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        if trainer.sanity_checking or not self.cached_batches:
            return
        device = pl_module.device

        metric_collection = MetricCollection(
            {
                "AUROC": BinaryAUROC(),
                "AUPRC": BinaryAveragePrecision(),
                "Accuracy": BinaryAccuracy(),
                "Precision": BinaryPrecision(),
                "Recall": BinaryRecall(),
                "Specificity": BinarySpecificity(),
            }
        ).to(device)

        pr_curve = BinaryPrecisionRecallCurve().to(device)

        base_logits, base_targets = [], []
        perm_logits, perm_targets = [], []

        baseline_metrics = metric_collection.clone()
        perm_metrics = metric_collection.clone()

        for batch in tqdm(self.cached_batches, desc="Baseline Metrics"):
            seq_len = int(batch["seq_lens"].sum().item())
            sup_mask = batch["sup_mask"][:seq_len]

            assert batch["labels"] is not None and batch["labels"]["nuclei"] is not None
            targets = batch["labels"]["nuclei"][:seq_len][sup_mask].long()

            with torch.autocast(
                device_type=device.type, enabled=(device.type == "cuda")
            ):
                logits = pl_module(batch)["nuclei"][sup_mask].squeeze(-1)

            baseline_metrics.update(logits, targets)
            base_logits.append(logits.sigmoid())
            base_targets.append(targets)

        base_scores = baseline_metrics.compute()
        base_logits_t, base_targets_t = torch.cat(base_logits), torch.cat(base_targets)

        for batch in tqdm(
            self.cached_batches, desc="Permuting Spatial Positions", leave=False
        ):
            seq_len = int(batch["seq_lens"].sum().item())
            sup_mask = batch["sup_mask"][:seq_len]

            assert batch["labels"] is not None and batch["labels"]["nuclei"] is not None
            targets = batch["labels"]["nuclei"][:seq_len][sup_mask].long()

            pos_perm = batch["pos"].clone()
            idx = torch.randperm(seq_len, device=device)
            pos_perm[:seq_len] = pos_perm[idx]

            permuted_batch = dict(batch)
            permuted_batch["pos"] = pos_perm

            with torch.autocast(
                device_type=device.type, enabled=(device.type == "cuda")
            ):
                logits = pl_module(permuted_batch)["nuclei"][sup_mask].squeeze(-1)

            perm_metrics.update(logits, targets)
            perm_logits.append(logits.sigmoid())
            perm_targets.append(targets)

        perm_scores = perm_metrics.compute()
        perm_logits_t, perm_targets_t = torch.cat(perm_logits), torch.cat(perm_targets)

        metrics = pd.DataFrame(
            {
                "metric": list(base_scores),
                "baseline": [v.item() for v in base_scores.values()],
                "permuted": [perm_scores[k].item() for k in base_scores],
            }
        )
        metrics["drop"] = metrics["baseline"] - metrics["permuted"]

        curves = []
        for positions, logits, targets in (
            ("original", base_logits_t, base_targets_t),
            ("permuted", perm_logits_t, perm_targets_t),
        ):
            precision, recall, _ = pr_curve(logits, targets)
            curve = curve_table(
                recall=recall.cpu().numpy(), precision=precision.cpu().numpy()
            )
            curves.append(curve.assign(positions=positions))

        self._log_results(metrics, pd.concat(curves, ignore_index=True))
        self.cached_batches.clear()

    def _log_results(self, metrics: pd.DataFrame, pr_curves: pd.DataFrame) -> None:
        with tempfile.TemporaryDirectory() as output_dir:
            metrics.to_csv(Path(output_dir, "metrics.csv"), index=False)
            pr_curves.to_csv(Path(output_dir, "pr_curve.csv"), index=False)

            mlflow_run_id = self.mlflow_run_id

            if mlflow_run_id is None:
                active_run = mlflow.active_run()
                if active_run is not None:
                    mlflow_run_id = active_run.info.run_id

            if mlflow_run_id is not None:
                client = MlflowClient()
                client.log_artifacts(
                    run_id=mlflow_run_id,
                    local_dir=output_dir,
                    artifact_path="position_permutation_importance",
                )
