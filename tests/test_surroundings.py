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
    surroundings_log_odds,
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


def test_the_log_odds_of_the_surroundings() -> None:
    # other benign, benign epithelium, carcinoma by bin; a nucleus per kind is added
    counts = torch.tensor([[400, 400], [300, 100], [100, 300]], dtype=torch.float64)
    counts *= 1e6
    known = surroundings_log_odds(counts)
    assert known.shape == (2, 2)
    # against benign epithelium the odds are 1:3 and 3:1, overall 1:1
    assert known[1].tolist() == pytest.approx([-np.log(3), np.log(3)], abs=1e-5)
    assert known[0].tolist() == pytest.approx([np.log(0.5), np.log(1.5)], abs=1e-5)
    # surroundings that say nothing, and bins without any nucleus, have log odds of 0
    even = torch.tensor([[10.0, 20, 0], [5, 10, 0], [2, 4, 0]], dtype=torch.float64)
    assert surroundings_log_odds(even).abs().max() < 1e-9


def test_the_loss_adds_what_the_surroundings_say() -> None:
    model = module(train_loss="surroundings_prior")
    model.surroundings_counts += torch.randint(1, 1000, (3, 7))
    y = torch.tensor([1.0, 0, 0])
    benign, share = torch.tensor([False, True, False]), torch.tensor([0.9, 0.9, 0.1])
    batch = {
        "labels": {"nuclei": y, "benign_epithelium": benign, "surroundings": share},
        "seq_lens": torch.tensor([3]),
    }
    z = torch.tensor([0.3, -0.2, 0.1])
    loss = model.training_loss(batch, z, y, torch.ones(3, dtype=torch.bool))  # type: ignore[arg-type]
    known = surroundings_log_odds(model.surroundings_counts)
    # the carcinoma nucleus is set against benign epithelium
    added = z + torch.stack([known[1, 5], known[1, 5], known[0, 2]])
    expected = nn.functional.binary_cross_entropy_with_logits(added, y.double())
    assert loss.item() == pytest.approx(expected.item(), abs=1e-6)


def test_the_logit_is_left_without_the_surroundings() -> None:
    """A score of local evidence and surroundings, fitted to simulated nuclei.

    Every nucleus has the same kind of local evidence wherever it lies, so the right score
    does not change with the surroundings. The mean loss makes it follow them, the capped
    weights less so, and the loss that knows them leaves nearly nothing.
    """
    torch.manual_seed(0)
    n, edges = 60000, torch.tensor([0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95])
    share = torch.rand(n)
    y = (torch.rand(n) < 0.02 + 0.96 * share).float()
    benign = y == 0
    x = torch.randn(n, dtype=torch.float64) + 2 * y - 1
    far = torch.logit(0.02 + 0.96 * share.double())
    kind, where = tissue_groups(y, benign, share, edges)
    counts = torch.bincount(kind * 11 + where, minlength=33).view(3, 11).double()

    def follows(offset: torch.Tensor, weight: torch.Tensor) -> float:
        """The coefficient of the surroundings beside that of the local evidence."""
        b = torch.zeros(3, dtype=torch.float64, requires_grad=True)
        fit = torch.optim.LBFGS([b], max_iter=50)
        features = torch.stack([x, far, torch.ones_like(x)], 1)

        def closure() -> torch.Tensor:
            fit.zero_grad()
            bce = nn.functional.binary_cross_entropy_with_logits(
                features @ b + offset, y.double(), weight=weight
            )
            bce.backward()
            return bce

        fit.step(closure)
        assert b[0].item() == pytest.approx(2, abs=0.1)
        return b[1].item()

    none, one = torch.zeros(n, dtype=torch.float64), torch.ones(n, dtype=torch.float64)
    plain = follows(none, one)
    capped = follows(none, surroundings_weights(counts, 3.0)[kind, where])
    known = follows(surroundings_log_odds(counts)[kind.clamp(max=1), where], one)
    assert plain == pytest.approx(1, abs=0.05)
    assert 0.1 < capped < 0.6 * plain
    assert abs(known) < 0.05


def test_the_validation_of_the_prior_loss_uses_that_loss() -> None:
    seen: dict[str, float] = {}
    labels = {
        "nuclei": torch.tensor([1.0, 0, 0]),
        "benign_epithelium": torch.tensor([False, True, False]),
        "surroundings": torch.tensor([0.9, 0.9, 0.1]),
    }
    batch = {
        "labels": labels,
        "seq_lens": torch.tensor([3]),
        "sup_mask": torch.ones(3, dtype=torch.bool),
    }
    z = torch.tensor([0.3, -0.2, 0.1])
    for loss in ("surroundings_prior", "surroundings_balanced"):
        model = module(train_loss=loss)
        model.surroundings_counts += torch.randint(1, 1000, (3, 7))
        before = model.surroundings_counts.clone()
        model.forward = lambda _: {"nuclei": z[:, None]}  # type: ignore[assignment,misc]
        model.log = lambda name, value, **_: seen.update({name: value.item()})  # type: ignore[assignment,misc]
        model.val_step_losses, model.val_step_sizes = [], []
        model.validation_step(batch)  # type: ignore[arg-type]
        assert torch.equal(model.surroundings_counts, before)
        mean = nn.functional.binary_cross_entropy_with_logits(z, labels["nuclei"])
        known = model.surroundings_prior_bce(
            z, labels["nuclei"], torch.tensor([2, 1, 0]), torch.tensor([5, 5, 2])
        )
        expected = known if loss == "surroundings_prior" else mean
        assert seen["validation/loss"] == pytest.approx(expected.item())


def test_other_losses_keep_no_counts() -> None:
    assert not [k for k in module().state_dict() if "surroundings" in k]


OWN_KEYS = {
    "radboud_rpv_surroundings": {"model.surroundings_cap"},
    "radboud_rpv_surroundings_prior": {"data.validation_surroundings"},
}


@pytest.mark.parametrize("dilation", [1, 85])
@pytest.mark.parametrize("name", OWN_KEYS)
def test_the_config_changes_the_loss_alone(name: str, dilation: int) -> None:
    def composed(name: str) -> dict:
        folder = "experiment/modeling/training=nuclei_level/context_paper"
        with initialize_config_dir(str(REPO / "configs"), version_base=None):
            cfg = compose("ml", [f"{folder}/{name}", f"data.dilation={dilation}"])
        return {
            k: v
            for part in ("model", "data", "trainer")
            for k, v in flat(OmegaConf.to_container(cfg[part]), f"{part}.").items()
        }

    plain, balanced = composed("radboud_rpv"), composed(name)
    changed = {k for k in plain | balanced if plain.get(k) != balanced.get(k)}
    assert changed == {
        "model.train_loss",
        "model.surroundings_edges",
        *OWN_KEYS[name],
        "data.dataset.benign_epithelium",
        "data.dataset.surroundings_um",
    }


@pytest.mark.parametrize("config", OWN_KEYS)
def test_the_prediction_config_loads_the_weights_of_the_training(config: str) -> None:
    def model(kind: str) -> NucleiModelMetaArch:
        name = f"experiment/modeling/{kind}=nuclei_level/context_paper/{config}"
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
