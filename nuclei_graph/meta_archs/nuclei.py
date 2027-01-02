from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torchvision.ops import sigmoid_focal_loss

from nuclei_graph.meta_archs.base import BaseMetaArch, binary_metrics
from nuclei_graph.nuclei_graph_typing import Batch, Outputs


TRAIN_LOSSES = (
    "bce",
    "focus_weighted",
    "crop_balanced",
    "focal",
    "floored_focus_weighted",
    "surroundings_balanced",
    "surroundings_prior",
)


def focus_weighted_bce(
    logits: Tensor, targets: Tensor, focus_nuclei: Tensor, power: float
) -> Tensor:
    """BCE with positive nuclei weighted by (focus size)^(-power), negatives by 1.

    The positive weights are renormalized to a mean of 1 over the positives of the batch;
    the loss is the weighted mean over all nuclei.
    """
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    pos = targets > 0.5
    weights = torch.ones_like(bce)
    if pos.any():
        sizes = focus_nuclei[pos].to(bce.dtype)
        assert bool((sizes > 0).all()), "positive nucleus without a focus size"
        w = sizes.pow(-power)
        weights[pos] = w / w.mean()
    return (weights * bce).mean()


def floored_focus_weights(
    targets: Tensor,
    focus_nuclei: Tensor,
    n0: float,
    exponent: float,
    cap: float,
    benign: Tensor | None = None,
    benign_weight: float = 1.0,
) -> Tensor:
    """Per-nucleus weights of `floored_focus_weighted_bce`.

    Positives: clamp((n0 / focus size)^exponent, 1, cap), so foci of at least n0 carcinoma nuclei
    keep weight 1 and small foci are capped; negatives 1, benign-epithelium negatives
    (`benign`) `benign_weight`. No renormalization of positives or negatives.
    """
    pos = targets > 0.5
    weights = torch.ones_like(targets)
    if pos.any():
        sizes = focus_nuclei[pos].to(weights.dtype)
        assert bool((sizes > 0).all()), "positive nucleus without a focus size"
        weights[pos] = (n0 / sizes).pow(exponent).clamp(1.0, cap)
    if benign is not None:
        benign = benign.bool()
        assert not bool((benign & pos).any()), "benign-epithelium flag on a positive"
        weights[benign] = benign_weight
    return weights


def floored_focus_weighted_bce(
    logits: Tensor,
    targets: Tensor,
    focus_nuclei: Tensor,
    n0: float,
    exponent: float,
    cap: float,
    benign: Tensor | None = None,
    benign_weight: float = 1.0,
) -> Tensor:
    """BCE weighted by `floored_focus_weights`, the mean over all nuclei (sum / count)."""
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    weights = floored_focus_weights(
        targets, focus_nuclei, n0, exponent, cap, benign, benign_weight
    )
    return (weights * bce).mean()


def crop_balanced_bce(
    logits: Tensor, targets: Tensor, crop_ids: Tensor, n_crops: int
) -> Tensor:
    """Per crop, mean BCE of its positives + mean BCE of its negatives; mean over crops.

    A class absent from a crop contributes 0; crops without nuclei are left out.
    """
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    pos = targets > 0.5
    per_crop = bce.new_zeros(n_crops)
    for cls in (pos, ~pos):
        total = bce.new_zeros(n_crops).index_add(0, crop_ids[cls], bce[cls])
        count = torch.bincount(crop_ids[cls], minlength=n_crops)
        per_crop = per_crop + torch.where(count > 0, total / count.clamp(min=1), 0.0)
    has_nuclei = torch.bincount(crop_ids, minlength=n_crops) > 0
    return per_crop[has_nuclei].mean()


def tissue_groups(
    targets: Tensor, benign_epithelium: Tensor, surroundings: Tensor, edges: Tensor
) -> tuple[Tensor, Tensor]:
    """Kind of each nucleus and the bin of its surroundings, for `surroundings_weights`.

    Kinds: other benign nuclei 0, benign epithelium 1, carcinoma 2. Bins of the carcinoma
    share, cut at `edges`; nuclei with nothing around them (share below 0) have bin 0.
    """
    pos = targets > 0.5
    benign = benign_epithelium.bool()
    assert not bool((benign & pos).any()), "benign-epithelium flag on a positive"
    kind = torch.where(pos, 2, benign.long())
    share_bin = 1 + torch.bucketize(surroundings, edges, right=True)
    return kind, torch.where(surroundings >= 0, share_bin, 0)


def surroundings_weights(counts: Tensor, cap: float) -> Tensor:
    """(kinds, bins): the weight that makes the kind of a nucleus independent of its bin.

    Reweighing of Kamiran and Calders (2012): the count that independence expects in a cell
    over the count found, at most `cap`. Every kind then keeps its total weight, so the cap
    moves no weight between the kinds (and the largest weight can exceed it). Below the cap the
    bins keep theirs too. A cell without nuclei has weight 1.
    """
    expected = counts.sum(1, keepdim=True) * counts.sum(0, keepdim=True)
    expected = expected / counts.sum().clamp(min=1)
    weights = torch.where(counts > 0, expected / counts.clamp(min=1), 1.0)
    weights = weights.clamp(max=cap)
    of_kind = counts.sum(1, keepdim=True)
    kept = torch.where(
        of_kind > 0,
        of_kind / (weights * counts).sum(1, keepdim=True).clamp(min=1e-9),
        1.0,
    )
    return weights * kept


def surroundings_log_odds(counts: Tensor) -> Tensor:
    """(benign kinds, bins): what the surroundings alone say about a nucleus, in log odds.

    The odds of carcinoma against a benign kind (other benign nuclei 0, benign epithelium 1)
    in a bin over those in all bins, so a bin that says nothing has 0. One nucleus, split over
    the kinds as all nuclei are, is added to each bin, so an empty one says nothing.
    """
    kinds = counts.sum(1, keepdim=True).clamp(min=1)
    smooth = counts + kinds / kinds.sum()
    odds = smooth.log() - smooth.sum(1, keepdim=True).log()
    return odds[2:] - odds[:2]


class NucleiModelMetaArch(BaseMetaArch):
    """Nucleus-level classification.

    Args:
        train_loss: Training loss over the supervised nuclei: "bce" (mean BCE), "focus_weighted"
            (`focus_weighted_bce`; needs the `focus_nuclei` labels of the dataset's `foci`) or
            "crop_balanced" (`crop_balanced_bce`) or "focal" (sigmoid focal loss, Lin et al. 2017,
            `torchvision.ops.sigmoid_focal_loss` without alpha class weighting, mean over the nuclei)
            or "floored_focus_weighted" (`floored_focus_weighted_bce`; needs `focus_nuclei`)
            or "surroundings_balanced" (`surroundings_weights` of the nuclei seen in training so
            far, this batch included; needs the dataset's `benign_epithelium` and
            `surroundings_um`)
            or "surroundings_prior" (the mean BCE of the logit plus the `surroundings_log_odds`
            of those nuclei, so the loss itself knows what the surroundings say and the logit
            is left with the rest; same labels).
            Validation and test use the mean BCE, except the validation of "surroundings_prior",
            which uses that loss too (the data module's `validation_surroundings`).
        focus_weight_power: The exponent of "focus_weighted".
        focal_gamma: The focusing parameter gamma of "focal".
        focus_weight_n0, focus_weight_exponent, focus_weight_cap: n0, exponent and cap of
            "floored_focus_weighted".
        benign_epithelium_weight: Weight of the benign-epithelium negatives in
            "floored_focus_weighted" (1: none; otherwise needs the dataset's `benign_epithelium`
            labels).
        surroundings_edges: Inner edges of the bins of the carcinoma share of both.
        surroundings_cap: The cap of the weights of "surroundings_balanced".
    """

    def __init__(
        self,
        lr: float,
        warmup_epochs: int,
        net: nn.Module,
        train_loss: str = "bce",
        focus_weight_power: float = 0.5,
        focal_gamma: float = 2.0,
        focus_weight_n0: float = 2000.0,
        focus_weight_exponent: float = 0.35,
        focus_weight_cap: float = 4.0,
        benign_epithelium_weight: float = 1.0,
        surroundings_edges: Sequence[float] = (0.05, 0.2, 0.5, 0.8, 0.95),
        surroundings_cap: float = 10.0,
    ) -> None:
        super().__init__(lr, warmup_epochs, net)
        assert train_loss in TRAIN_LOSSES, f"Invalid train_loss: {train_loss}"
        assert (
            benign_epithelium_weight == 1.0 or train_loss == "floored_focus_weighted"
        ), "benign_epithelium_weight needs train_loss='floored_focus_weighted'"
        self.train_loss = train_loss
        self.focus_weight_power = focus_weight_power
        self.focal_gamma = focal_gamma
        self.focus_weight_n0 = focus_weight_n0
        self.focus_weight_exponent = focus_weight_exponent
        self.focus_weight_cap = focus_weight_cap
        self.benign_epithelium_weight = benign_epithelium_weight
        self.surroundings_cap = surroundings_cap
        if train_loss in ("surroundings_balanced", "surroundings_prior"):
            edges = torch.tensor(list(surroundings_edges), dtype=torch.float32)
            assert bool((edges.diff() > 0).all()), "edges in rising order"
            self.register_buffer("surroundings_edges", edges, persistent=False)
            # kept in the checkpoint: a resumed training goes on with the same weights, and
            # "surroundings_prior" can give back what it took out
            counts = torch.zeros(3, len(edges) + 2, dtype=torch.float64)
            self.register_buffer("surroundings_counts", counts)

        self.val_metrics = binary_metrics("validation/")
        self.test_metrics = binary_metrics("test/")

        self.best_val_loss = float("inf")
        self.best_val_metrics: dict[str, Tensor] = {}
        self.val_step_losses: list[Tensor] = []
        self.val_step_sizes: list[int] = []

    def training_step(self, batch: Batch) -> Tensor:
        seq_len = int(batch["seq_lens"].sum().item())
        sup_mask = batch["sup_mask"][:seq_len]

        assert batch["labels"]["nuclei"] is not None
        targets_sup = batch["labels"]["nuclei"][:seq_len][sup_mask]

        logits = self(batch)
        logits_sup = logits["nuclei"][sup_mask].squeeze(-1)

        sup_size = targets_sup.numel()
        if sup_size == 0:
            return logits_sup.sum() * 0.0

        # log the ratio of positive and negative nuclei in the batch
        n_pos = (targets_sup == 1).sum().float()
        pos_ratio = n_pos / sup_size if sup_size > 0 else 0.0
        self.log("train/pos_ratio", pos_ratio, on_step=True, prog_bar=True)

        loss_sup = self.training_loss(batch, logits_sup, targets_sup, sup_mask)
        self.log(
            "train/loss",
            loss_sup,
            on_step=True,
            on_epoch=True,
            prog_bar=True,
            batch_size=int(sup_size),
        )
        return loss_sup

    def training_loss(
        self, batch: Batch, logits_sup: Tensor, targets_sup: Tensor, sup_mask: Tensor
    ) -> Tensor:
        """The `train_loss` of the supervised nuclei (`sup_mask` over the real nuclei)."""
        if self.train_loss == "bce":
            return self.bce(logits_sup, targets_sup)
        if self.train_loss == "focal":
            return sigmoid_focal_loss(
                logits_sup,
                targets_sup,
                alpha=-1,
                gamma=self.focal_gamma,
                reduction="mean",
            )
        if self.train_loss == "focus_weighted":
            focus_nuclei = batch["labels"].get("focus_nuclei")
            assert focus_nuclei is not None, "focus_weighted needs the dataset's foci"
            return focus_weighted_bce(
                logits_sup,
                targets_sup,
                focus_nuclei[: len(sup_mask)][sup_mask],
                self.focus_weight_power,
            )
        if self.train_loss == "floored_focus_weighted":
            focus_nuclei = batch["labels"].get("focus_nuclei")
            assert focus_nuclei is not None, (
                "floored_focus_weighted needs the dataset's foci"
            )
            benign = None
            if self.benign_epithelium_weight != 1.0:
                benign = batch["labels"].get("benign_epithelium")
                assert benign is not None, (
                    "benign_epithelium_weight needs the dataset's benign_epithelium"
                )
                benign = benign[: len(sup_mask)][sup_mask]
            return floored_focus_weighted_bce(
                logits_sup,
                targets_sup,
                focus_nuclei[: len(sup_mask)][sup_mask],
                self.focus_weight_n0,
                self.focus_weight_exponent,
                self.focus_weight_cap,
                benign,
                self.benign_epithelium_weight,
            )
        if self.train_loss in ("surroundings_balanced", "surroundings_prior"):
            kind, where = self.tissue_cells(batch, targets_sup, sup_mask)
            counts = self.surroundings_counts
            cell = kind * counts.shape[1] + where
            counts += torch.bincount(cell, minlength=counts.numel()).view_as(counts)
            if self.train_loss == "surroundings_prior":
                return self.surroundings_prior_bce(logits_sup, targets_sup, kind, where)
            weights = surroundings_weights(counts, self.surroundings_cap)
            bce = F.binary_cross_entropy_with_logits(
                logits_sup, targets_sup, reduction="none"
            )
            return (weights.to(bce.dtype)[kind, where] * bce).mean()
        seq_lens = batch["seq_lens"]
        crop_ids = torch.repeat_interleave(
            torch.arange(len(seq_lens), device=seq_lens.device), seq_lens.long()
        )
        return crop_balanced_bce(
            logits_sup, targets_sup, crop_ids[sup_mask], len(seq_lens)
        )

    def tissue_cells(
        self, batch: Batch, targets_sup: Tensor, sup_mask: Tensor
    ) -> tuple[Tensor, Tensor]:
        """The `tissue_groups` of the supervised nuclei of a batch."""
        benign = batch["labels"].get("benign_epithelium")
        share = batch["labels"].get("surroundings")
        assert benign is not None and share is not None, (
            f"{self.train_loss} needs benign_epithelium and surroundings_um"
        )
        n = len(sup_mask)
        return tissue_groups(
            targets_sup,
            benign[:n][sup_mask],
            share[:n][sup_mask],
            self.surroundings_edges,
        )

    def surroundings_prior_bce(
        self, logits: Tensor, targets: Tensor, kind: Tensor, where: Tensor
    ) -> Tensor:
        """The mean BCE of the logits plus what the surroundings say (`surroundings_log_odds`).

        A carcinoma nucleus is set against benign epithelium, which it can be mistaken for.
        """
        known = surroundings_log_odds(self.surroundings_counts).to(logits.dtype)
        return F.binary_cross_entropy_with_logits(
            logits + known[kind.clamp(max=1), where], targets
        )

    def validation_step(self, batch: Batch) -> Outputs | None:
        seq_len = int(batch["seq_lens"].sum().item())
        sup_mask = batch["sup_mask"][:seq_len]

        assert batch["labels"]["nuclei"] is not None
        targets_sup = batch["labels"]["nuclei"][:seq_len][sup_mask]

        logits = self(batch)
        logits_nuclei_sup = logits["nuclei"][sup_mask].squeeze(-1)

        sup_size = targets_sup.numel()
        if sup_size == 0:
            return None

        if self.train_loss == "surroundings_prior":
            # the logit alone is not meant to match the labels' frequencies
            kind, where = self.tissue_cells(batch, targets_sup, sup_mask)
            loss_sup = self.surroundings_prior_bce(
                logits_nuclei_sup, targets_sup, kind, where
            )
        else:
            loss_sup = self.bce(logits_nuclei_sup, targets_sup)
        self.log(
            "validation/loss",
            loss_sup,
            on_epoch=True,
            prog_bar=True,
            batch_size=sup_size,
        )
        self.val_metrics.update(torch.sigmoid(logits_nuclei_sup), targets_sup.long())
        self.val_step_losses.append(loss_sup.detach() * sup_size)
        self.val_step_sizes.append(sup_size)
        return logits

    def on_validation_epoch_end(self) -> None:
        metrics = self.val_metrics.compute()
        self.log_dict(metrics, on_epoch=True, prog_bar=True)
        self.val_metrics.reset()

        if not self.val_step_losses:
            return

        total_loss = torch.stack(self.val_step_losses).sum()
        total_size = sum(self.val_step_sizes)
        val_loss = (total_loss / total_size).item()

        self.val_step_losses.clear()
        self.val_step_sizes.clear()

        # the sanity check sees only a few slides
        if self.trainer.sanity_checking:
            return

        if val_loss < self.best_val_loss:
            self.best_val_loss = val_loss
            best_metrics: dict[str, Tensor] = {
                "best/validation/loss": torch.tensor(val_loss, dtype=torch.float32),
                "best/epoch": torch.tensor(self.current_epoch, dtype=torch.float32),
            }
            for k, v in metrics.items():
                best_metrics[f"best/{k}"] = v

            self.best_val_metrics = best_metrics
            self.log_dict(best_metrics, prog_bar=False)

    def test_step(self, batch: Batch) -> None:
        seq_len = int(batch["seq_lens"].sum().item())

        sup_mask = batch["sup_mask"][:seq_len]

        assert batch["labels"]["nuclei"] is not None
        targets_sup = batch["labels"]["nuclei"][:seq_len][sup_mask]

        logits = self(batch)
        logits_nuclei_sup = logits["nuclei"][sup_mask].squeeze(-1)

        sup_size = targets_sup.numel()
        if sup_size == 0:
            return

        loss_sup = self.bce(logits_nuclei_sup, targets_sup)
        self.log(
            "test/loss",
            loss_sup,
            on_epoch=True,
            prog_bar=True,
            batch_size=sup_size,
        )
        self.test_metrics.update(torch.sigmoid(logits_nuclei_sup), targets_sup.long())

    def on_test_epoch_end(self) -> None:
        metrics = self.test_metrics.compute()
        self.log_dict(metrics, on_epoch=True, prog_bar=True)
        self.test_metrics.reset()
