"""The share of carcinoma around a nucleus and the loss that balances it, on small cases."""

import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from omegaconf import OmegaConf
from torch import nn

import nuclei_graph.__main__  # noqa: F401 (the resolvers of the configs)
from nuclei_graph.data.surroundings import NO_NEIGHBORS, carcinoma_share
from nuclei_graph.meta_archs.nuclei import (
    NucleiModelMetaArch,
    surroundings_weights,
    tissue_groups,
)
from postprocessing.common import REPO
from postprocessing.context_paper.arm_predictions import flat


EDGES = (0.05, 0.2, 0.5, 0.8, 0.95)


def test_the_share_leaves_out_the_nucleus_itself_and_unsupervised_ones() -> None:
    pos = np.array([[0, 0], [10, 0], [20, 0], [30, 0], [500, 0]], np.float32)
    targets = np.array([1, 0, 1, 1, 1], np.float32)
    sup = np.array([True, True, True, False, True])
    share = carcinoma_share(pos, targets, sup, np.array([0, 1, 3, 4]), 100)
    # of 1 and 2; of 0 and 2; of 0, 1 and 2 (itself unsupervised); nothing around
    assert share.tolist() == pytest.approx([0.5, 1.0, 2 / 3, NO_NEIGHBORS])
    assert share.dtype == np.float32


def test_the_share_against_all_distances() -> None:
    rng = np.random.default_rng(0)
    pos = rng.uniform(0, 1500, (900, 2)).astype(np.float32)
    targets, sup = (rng.random(900) < 0.3).astype(np.float32), rng.random(900) < 0.8
    chosen = rng.choice(900, 200, replace=False)
    near = np.linalg.norm(pos[chosen, None] - pos[None], axis=2) <= 200
    near &= sup & (np.arange(900) != chosen[:, None])
    expected = (near & (targets == 1)).sum(1) / near.sum(1)
    share = carcinoma_share(pos, targets, sup, chosen, 200)
    assert share == pytest.approx(expected, abs=1e-6)


def test_a_slide_without_carcinoma_has_shares_of_zero() -> None:
    pos = np.array([[0, 0], [10, 0]], np.float32)
    sup = np.ones(2, bool)
    assert carcinoma_share(pos, np.zeros(2), sup, np.arange(2), 50).tolist() == [0, 0]


def test_kinds_and_bins() -> None:
    kind, where = tissue_groups(
        torch.tensor([1.0, 0.0, 0.0, 1.0]),
        torch.tensor([False, True, False, False]),
        torch.tensor([-1.0, 0.0, 0.05, 1.0]),
        torch.tensor(EDGES),
    )
    assert kind.tolist() == [2, 1, 0, 2]
    assert where.tolist() == [0, 1, 2, 6]


def test_the_weights_make_kind_and_surroundings_independent() -> None:
    counts = torch.tensor(
        [[50.0, 10, 5], [30, 10, 2], [1, 20, 90]], dtype=torch.float64
    )
    weighted = counts * surroundings_weights(counts, cap=1e9)
    total = counts.sum()
    assert weighted.sum(1).tolist() == pytest.approx(counts.sum(1).tolist())
    assert weighted.sum(0).tolist() == pytest.approx(counts.sum(0).tolist())
    product = counts.sum(1, keepdim=True) * counts.sum(0, keepdim=True) / total
    assert torch.allclose(weighted, product)
    # with the cap every kind still keeps its total, and the rare cell weighs less than without
    capped = surroundings_weights(counts, cap=3.0)
    assert (counts * capped).sum(1).tolist() == pytest.approx(counts.sum(1).tolist())
    assert 3.0 < capped[1, 2] < surroundings_weights(counts, cap=1e9)[1, 2]
    empty = surroundings_weights(torch.zeros(3, 4, dtype=torch.float64), cap=3.0)
    assert empty.eq(1).all()


class Net(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.w = nn.Parameter(torch.zeros(1))


def module(**kwargs: object) -> NucleiModelMetaArch:
    return NucleiModelMetaArch(lr=1e-4, warmup_epochs=1, net=Net(), **kwargs)  # type: ignore[arg-type]


def test_the_loss_counts_what_it_has_seen() -> None:
    model = module(train_loss="surroundings_balanced", surroundings_cap=10.0)
    y = torch.tensor([1.0, 1, 1, 0, 0, 0])
    benign = torch.tensor([False, False, False, True, True, True])
    share = torch.tensor([0.9, 0.9, 0.1, 0.1, 0.1, 0.9])
    z = torch.zeros(6)
    batch = {
        "labels": {"nuclei": y, "benign_epithelium": benign, "surroundings": share},
        "seq_lens": torch.tensor([6]),
    }
    loss = model.training_loss(batch, z, y, torch.ones(6, dtype=torch.bool))  # type: ignore[arg-type]
    # cells of 2 and 1 where 1.5 are expected: the weights keep the total of 6
    assert loss.item() == pytest.approx(np.log(2))
    assert model.surroundings_counts.sum() == 6
    weights = surroundings_weights(model.surroundings_counts, 10.0)
    assert weights[2, 5] == pytest.approx(0.75) and weights[2, 2] == pytest.approx(1.5)
    model.training_loss(batch, z, y, torch.ones(6, dtype=torch.bool))  # type: ignore[arg-type]
    assert model.surroundings_counts.sum() == 12
    assert "surroundings_counts" in model.state_dict()
    with pytest.raises(AssertionError, match="needs"):
        plain = {"labels": {"nuclei": y}, "seq_lens": torch.tensor([6])}
        model.training_loss(plain, z, y, torch.ones(6, dtype=torch.bool))  # type: ignore[arg-type]


def test_other_losses_keep_no_counts() -> None:
    assert not [k for k in module().state_dict() if "surroundings" in k]


@pytest.mark.parametrize("dilation", [1, 85])
def test_the_config_changes_the_loss_alone(dilation: int) -> None:
    def composed(name: str) -> dict:
        folder = "experiment/modeling/training=nuclei_level/context_paper"
        with initialize_config_dir(str(REPO / "configs"), version_base=None):
            cfg = compose("ml", [f"{folder}/{name}", f"data.dilation={dilation}"])
        return {
            k: v
            for part in ("model", "data", "trainer")
            for k, v in flat(OmegaConf.to_container(cfg[part]), f"{part}.").items()
        }

    plain, balanced = composed("radboud_rpv"), composed("radboud_rpv_surroundings")
    changed = {k for k in plain | balanced if plain.get(k) != balanced.get(k)}
    assert changed == {
        "model.train_loss",
        "model.surroundings_edges",
        "model.surroundings_cap",
        "data.dataset.benign_epithelium",
        "data.dataset.surroundings_um",
    }


def test_the_prediction_config_loads_the_weights_of_the_training() -> None:
    def model(kind: str) -> NucleiModelMetaArch:
        name = f"experiment/modeling/{kind}=nuclei_level/context_paper/radboud_rpv_surroundings"
        overrides = ["data.dilation=85"]
        if kind == "prediction":
            overrides += ["~experiment/modeling/training", f"+{name}", "checkpoint=x"]
        else:
            overrides.append(name)
        with initialize_config_dir(str(REPO / "configs"), version_base=None):
            return instantiate(compose("ml", overrides).model)

    trained, predicting = model("training"), model("prediction")
    trained.surroundings_counts += 1
    predicting.load_state_dict(trained.state_dict())  # strict
    assert predicting.surroundings_counts.eq(1).all()
