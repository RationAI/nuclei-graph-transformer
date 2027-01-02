"""The last layer that adds to a local logit what was called around the nucleus."""

import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from omegaconf import OmegaConf
from torch import Tensor, nn

import nuclei_graph.__main__  # noqa: F401 (the resolvers of the configs)
from nuclei_graph.meta_archs.nuclei import NucleiModelMetaArch
from nuclei_graph.modeling.layers.surroundings import CalledSurroundings, sums_around
from postprocessing.common import REPO
from postprocessing.context_paper.explicit_surroundings import surroundings_term


NAME = "nuclei_level/context_paper/radboud_rpv_local_first"


def composed(kind: str, *more: str) -> OmegaConf:
    """The config of the training, or that of its predictions."""
    overrides = [f"experiment/modeling/{kind}={NAME}"]
    if kind == "prediction":
        overrides = ["~experiment/modeling/training", f"+{overrides[0]}"]
        overrides.append("checkpoint=x")
    with initialize_config_dir(str(REPO / "configs"), version_base=None):
        return compose("ml", [*overrides, *more])


@pytest.mark.parametrize(("n", "width"), [(300, 900.0), (40, 150.0), (1, 1.0)])
def test_the_sums_against_all_pairs_of_cells(n: int, width: float) -> None:
    torch.manual_seed(0)
    pos, values = torch.rand(n, 2).double() * width - 70, torch.rand(n)
    total, count = sums_around(values, pos, (50, 200), 10)
    at = ((pos - pos.amin(0)) / 10).floor() * 10
    apart = torch.cdist(at, at)
    for i, radius in enumerate((50, 200)):
        near = (apart <= radius).fill_diagonal_(False).double()
        assert torch.equal(count[i], near.sum(1))
        assert torch.allclose(total[i], near @ values.double(), atol=1e-9)


def test_packed_samples_do_not_see_each_other() -> None:
    torch.manual_seed(0)
    layer = CalledSurroundings([100, 300])
    z, pos = torch.randn(50, 1), torch.rand(50, 2) * 200
    both = layer(z, pos, [20, 30])
    assert torch.allclose(both[:20], layer(z[:20], pos[:20], [20]))
    assert torch.allclose(both[20:], layer(z[20:], pos[20:], [30]))


def test_the_surroundings_have_as_much_say_as_the_nucleus() -> None:
    """Two nuclei 50 um apart and one far away, by hand."""
    z = torch.tensor([[1.0], [-2.0], [3.0]])
    pos = torch.tensor([[0.0, 0], [50, 0], [5000, 0]])
    got = CalledSurroundings([20, 100])(z, pos, [3]).squeeze(1)
    prior = np.log(0.3 / 0.7)
    for i, other in ((0, -2.0), (1, 1.0)):
        p = (1 / (1 + np.exp(-other)) + 0.15) / 1.5
        around = (prior + np.log(p / (1 - p))) / 2  # nothing within 20 um
        assert got[i].item() == pytest.approx(z[i].item() + around, abs=1e-5)
    assert got[2].item() == pytest.approx(3 + prior, abs=1e-5)


def test_it_is_the_term_of_the_analysis() -> None:
    """`explicit_surroundings` adds the same to stored scores."""
    torch.manual_seed(0)
    with initialize_config_dir(str(REPO / "configs"), version_base=None):
        config = compose(
            "postprocessing",
            ["+postprocessing=context_paper/explicit_surroundings"],
        )
    z, pos = torch.randn(200, 1).double(), torch.rand(200, 2).double() * 900
    slide = np.zeros(200, int)
    term = surroundings_term(config, slide, pos.numpy(), z[:, 0].numpy(), 200)
    layer = CalledSurroundings([200], learned_scale=False)
    added = (layer(z, pos, [200]) - z).squeeze(1)
    assert added.numpy() == pytest.approx(term, abs=1e-5)
    assert not list(layer.parameters())


def test_the_learned_scale_changes_no_order() -> None:
    z, pos = torch.randn(40, 1), torch.rand(40, 2) * 300
    layer = CalledSurroundings([100])
    before = layer(z, pos, [40]).squeeze(1)
    with torch.no_grad():
        layer.log_scale += 1
        layer.offset -= 2
    assert torch.equal(layer(z, pos, [40]).squeeze(1).argsort(), before.argsort())
    layer.strength = 0.0
    assert torch.equal(layer(z, pos, [40]).argsort(0), z.argsort(0))


def test_other_nuclei_count_but_get_no_gradient() -> None:
    torch.manual_seed(0)
    layer = CalledSurroundings([500])
    z, pos = torch.randn(30, 1, requires_grad=True), torch.rand(30, 2) * 200
    layer(z, pos, [30])[0].sum().backward()
    assert z.grad is not None
    assert z.grad[0] == 1 and not z.grad[1:].any()
    with torch.no_grad():
        other = z.clone()
        other[1:] += 3
        assert layer(other, pos, [30])[0] > layer(z, pos, [30])[0]


def sample(n: int) -> dict[str, Tensor | None]:
    k = 24
    pos = torch.rand(n, 2) * 400
    return {
        "x": torch.randn(n, 67),
        "pos": pos,
        "block_mask": None,
        "seq_lens": torch.tensor([n]),
        "neighbor_idx": torch.cdist(pos, pos).topk(k, largest=False).indices,
    }


def test_the_network_of_the_config_judges_locally_first() -> None:
    """The local logit is that of `radboud_rpv`, and the last layer adds only its own weights."""
    torch.manual_seed(0)
    net = instantiate(composed("training").model).net.eval()
    given = sample(60)
    given["x"] = torch.randn(60, net.input_proj.in_features)
    with torch.no_grad():
        out = net(**given)
    assert not torch.allclose(out["local"], out["nuclei"])
    own = {k for k in net.state_dict() if k.startswith("called_surroundings.")}
    with initialize_config_dir(str(REPO / "configs"), version_base=None):
        plain = compose(
            "ml",
            [
                "experiment/modeling/training=nuclei_level/context_paper/radboud_rpv",
                "data.dilation=1",
            ],
        )
    assert set(net.state_dict()) - own == set(instantiate(plain.model).net.state_dict())
    assert len(own) == 2


def test_the_prediction_config_loads_the_weights_of_the_training() -> None:
    trained = instantiate(composed("training").model)
    predicting = instantiate(composed("prediction").model)
    predicting.load_state_dict(trained.state_dict())  # strict
    off = "model.net.config.called_surroundings.strength=0"
    assert (
        instantiate(composed("prediction", off).model).net.called_surroundings.strength
        == 0
    )


def test_both_scores_are_trained() -> None:
    class Net(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.z = nn.Parameter(torch.tensor([[0.3], [-0.2]]))

        def forward(self, **_: object) -> dict[str, Tensor]:
            return {"nuclei": 2 * self.z, "local": self.z}

    model = NucleiModelMetaArch(lr=1e-4, warmup_epochs=1, net=Net())
    model.log = lambda *_, **__: None  # type: ignore[assignment,misc]
    y = torch.tensor([1.0, 0])
    batch = {
        "features": None,
        "pos": None,
        "block_mask": torch.ones(1),
        "global_neighbor_idx": torch.zeros(1),
        "seq_lens": torch.tensor([2]),
        "sup_mask": torch.ones(2, dtype=torch.bool),
        "labels": {"nuclei": y},
    }
    z = model.net.z.detach().squeeze(-1)
    bce = nn.functional.binary_cross_entropy_with_logits
    loss = model.training_step(batch)  # type: ignore[arg-type]
    assert loss.item() == pytest.approx((bce(2 * z, y) + bce(z, y)).item())
