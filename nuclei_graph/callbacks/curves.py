import tempfile
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import pandas as pd
import torch
from lightning import Callback, LightningModule, Trainer
from mlflow.tracking import MlflowClient
from sklearn.metrics import precision_recall_curve, roc_curve

from nuclei_graph.nuclei_graph_typing import Batch


MAX_CURVE_POINTS = 2000


def select_roc_thresholds(
    fpr: np.ndarray, tpr: np.ndarray, thresholds: np.ndarray
) -> tuple[float, float]:
    """Picks the TPR = 1.0 (lowest FPR) and Youden-J thresholds off an ROC curve."""
    idx = np.where(np.isclose(tpr, 1.0))[0]
    tpr_threshold = (
        float(thresholds[idx[np.argmin(fpr[idx])]]) if len(idx) > 0 else float("nan")
    )
    return tpr_threshold, float(thresholds[np.argmax(tpr - fpr)])


def select_f1_threshold(
    precision: np.ndarray, recall: np.ndarray, thresholds: np.ndarray
) -> tuple[float, float]:
    """Picks the F1-maximizing threshold off a PR curve; returns it with its F1."""
    p, r = precision[:-1], recall[:-1]
    if len(p) == 0:
        return float("nan"), float("nan")

    f1 = 2 * (p * r) / (p + r + 1e-8)
    best_idx = int(np.argmax(f1))
    return float(thresholds[best_idx]), float(f1[best_idx])


def curve_table(**columns: np.ndarray) -> pd.DataFrame:
    """Tabulates a curve, uniformly subsampled to at most `MAX_CURVE_POINTS` points."""
    df = pd.DataFrame(columns)
    if len(df) <= MAX_CURVE_POINTS:
        return df
    idx = np.unique(np.linspace(0, len(df) - 1, MAX_CURVE_POINTS, dtype=np.int64))
    return df.iloc[idx]


def compute_roc(
    y_true: np.ndarray, y_pred: np.ndarray
) -> tuple[pd.DataFrame, float, float]:
    """Computes the ROC curve and its TPR = 1.0 and Youden-J thresholds."""
    fpr, tpr, thresholds = roc_curve(y_true, y_pred)
    return (
        curve_table(fpr=fpr, tpr=tpr, threshold=thresholds),
        *select_roc_thresholds(fpr, tpr, thresholds),
    )


def compute_pr(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[pd.DataFrame, float]:
    """Computes the PR curve and its F1 threshold; the last point has no threshold."""
    precision, recall, thresholds = precision_recall_curve(y_true, y_pred)
    curve = curve_table(
        recall=recall, precision=precision, threshold=np.append(thresholds, np.nan)
    )
    return curve, select_f1_threshold(precision, recall, thresholds)[0]


class BaseCurvesCallback(Callback):
    def __init__(self, mlflow_run_id: str | None = None) -> None:
        super().__init__()
        self.mlflow_run_id = mlflow_run_id

    def _log_and_clear_curves(
        self,
        preds_list: list[torch.Tensor],
        targets_list: list[torch.Tensor],
        level_name: str,
    ) -> None:
        """Computes and logs ROC and PR curves."""
        if not preds_list:
            return

        y_pred = torch.cat(preds_list).numpy()
        y_true = torch.cat(targets_list).numpy()

        roc, roc_t, j_t = compute_roc(y_true, y_pred)
        pr, pr_t = compute_pr(y_true, y_pred)

        mlflow_run_id = self.mlflow_run_id

        if mlflow_run_id is None:
            active_run = mlflow.active_run()
            if active_run is not None:
                mlflow_run_id = active_run.info.run_id

        if mlflow_run_id is not None:
            client = MlflowClient()

            with tempfile.TemporaryDirectory() as tmp_dir:
                roc_path = Path(tmp_dir, f"{level_name}_roc.csv")
                pr_path = Path(tmp_dir, f"{level_name}_precision_recall.csv")
                roc.to_csv(roc_path, index=False)
                pr.to_csv(pr_path, index=False)
                client.log_artifact(mlflow_run_id, str(roc_path), "curves")
                client.log_artifact(mlflow_run_id, str(pr_path), "curves")

            client.log_metric(mlflow_run_id, f"thresholds/{level_name}_tpr", roc_t)
            client.log_metric(mlflow_run_id, f"thresholds/{level_name}_j", j_t)
            client.log_metric(mlflow_run_id, f"thresholds/{level_name}_f1", pr_t)

        preds_list.clear()
        targets_list.clear()


class CropCurvesCallback(BaseCurvesCallback):
    """Logs ROC and Precision-Recall curves for graph and nuclei-level validation set."""

    def __init__(self, mlflow_run_id: str | None = None) -> None:
        super().__init__(mlflow_run_id=mlflow_run_id)
        self.graph_preds: list[torch.Tensor] = []
        self.graph_targets: list[torch.Tensor] = []
        self.nuclei_preds: list[torch.Tensor] = []
        self.nuclei_targets: list[torch.Tensor] = []

    def on_validation_batch_end(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        outputs: Any,
        batch: Batch,
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> None:
        if trainer.sanity_checking or outputs is None:
            return

        targets_graph = batch["labels"]["graph"]
        if targets_graph is not None:
            graph_outputs = outputs["graph"].view(-1)
            self.graph_preds.append(torch.sigmoid(graph_outputs).detach().cpu())
            self.graph_targets.append(targets_graph.view(-1).detach().cpu())

        seq_len = int(batch["seq_lens"].sum().item())
        sup_mask = batch["sup_mask"][:seq_len]

        targets_sup = batch["labels"]["nuclei"]
        if targets_sup is not None:
            targets_sup = targets_sup[:seq_len]
            if targets_sup.numel() > 0:
                nuclei_outputs = outputs["nuclei"][sup_mask].squeeze(-1)
                self.nuclei_preds.append(torch.sigmoid(nuclei_outputs).detach().cpu())
                self.nuclei_targets.append(targets_sup[sup_mask].detach().cpu())

    def on_validation_epoch_end(
        self, trainer: Trainer, pl_module: LightningModule
    ) -> None:
        if trainer.sanity_checking:
            return
        self._log_and_clear_curves(self.graph_preds, self.graph_targets, "val_graph")
        self._log_and_clear_curves(self.nuclei_preds, self.nuclei_targets, "val_nuclei")


class NucleiCurvesCallback(BaseCurvesCallback):
    """Logs ROC and Precision-Recall curves for nuclei-level validation set."""

    def __init__(self, mlflow_run_id: str | None = None) -> None:
        super().__init__(mlflow_run_id=mlflow_run_id)
        self.nuclei_preds: list[torch.Tensor] = []
        self.nuclei_targets: list[torch.Tensor] = []

    def on_validation_batch_end(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        outputs: Any,
        batch: Batch,
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> None:
        if trainer.sanity_checking or outputs is None:
            return

        seq_len = int(batch["seq_lens"].sum().item())
        sup_mask = batch["sup_mask"][:seq_len]

        targets_sup = batch["labels"]["nuclei"]
        if targets_sup is not None:
            targets_sup = targets_sup[:seq_len]
            if targets_sup.numel() > 0:
                nuclei_outputs = outputs["nuclei"][sup_mask].squeeze(-1)
                self.nuclei_preds.append(torch.sigmoid(nuclei_outputs).detach().cpu())
                self.nuclei_targets.append(targets_sup[sup_mask].detach().cpu())

    def on_validation_epoch_end(
        self, trainer: Trainer, pl_module: LightningModule
    ) -> None:
        if trainer.sanity_checking:
            return
        self._log_and_clear_curves(self.nuclei_preds, self.nuclei_targets, "val_nuclei")
