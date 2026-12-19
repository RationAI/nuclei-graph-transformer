import pytest
import torch
from lightning import Trainer
from lightning.pytorch.callbacks import Callback
from torch import Tensor, nn
from torch.utils.data import DataLoader

from nuclei_graph.meta_archs.crop import CropModelMetaArch
from nuclei_graph.meta_archs.nuclei import NucleiModelMetaArch


class Net(nn.Module):
    """Logits that do not depend on the inputs' order or on any context."""

    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(2, 1)

    def forward(self, x: Tensor, seq_lens: Tensor, **_: object) -> dict[str, Tensor]:
        nuclei = self.linear(x)
        graph = torch.stack([s.mean(0) for s in nuclei.split(seq_lens.tolist())])
        return {"nuclei": nuclei, "graph": graph, "attn_weights": nuclei}


def batch(easy: bool) -> dict:
    """Two slides; with `easy` the untrained and the trained model agree with the labels."""
    labels = torch.tensor([1.0, 1.0, 0.0, 0.0])
    x = torch.stack([labels * 2 - 1, torch.ones(4)], 1) * (20 if easy else -20)
    return {
        "features": x,
        "pos": x,
        "block_mask": torch.ones(1),
        "seq_lens": torch.tensor([2, 2]),
        "global_neighbor_idx": None,
        "sup_mask": torch.ones(4, dtype=torch.bool),
        "labels": {"nuclei": labels, "graph": torch.tensor([1.0, 0.0])},
    }


class BestAfterSanityCheck(Callback):
    best: float | None = None

    def __init__(self, attribute: str) -> None:
        self.attribute = attribute

    def on_sanity_check_end(self, trainer: Trainer, pl_module: nn.Module) -> None:
        self.best = getattr(pl_module, self.attribute)


@pytest.mark.parametrize(
    ("arch", "attribute"),
    [
        (NucleiModelMetaArch, "best_val_loss"),
        (CropModelMetaArch, "best_val_graph_loss"),
    ],
)
def test_sanity_check_is_not_a_best_epoch(arch: type, attribute: str) -> None:
    net = Net()
    nn.init.constant_(net.linear.weight, 1.0)
    model = arch(lr=1e-6, warmup_epochs=0, net=net)
    callback = BestAfterSanityCheck(attribute)
    trainer = Trainer(
        max_epochs=1,
        accelerator="cpu",
        devices=1,
        num_sanity_val_steps=1,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        callbacks=[callback],
    )
    train = DataLoader([batch(True)] * 4, batch_size=None)
    trainer.fit(model, train, DataLoader([batch(True), batch(False)], batch_size=None))
    assert callback.best == float("inf")
    # the epoch holds the hard batch, which the sanity check did not see
    assert 1 < getattr(model, attribute) < float("inf")


def test_validation_and_test_metrics_are_separate() -> None:
    model = NucleiModelMetaArch(lr=1e-3, warmup_epochs=1, net=Net())
    model.val_metrics.update(torch.tensor([0.9, 0.1]), torch.tensor([1, 0]))
    assert model.val_metrics["AUROC"] is not model.test_metrics["AUROC"]
    assert not model.test_metrics["AUROC"].update_called
