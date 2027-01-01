"""The influence of nuclei on each other's logits (context paper)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

import postprocessing.context_paper.jacobian_range as jr
import postprocessing.context_paper.piece_size_sweep as ps
from postprocessing.common import REPO


sys.path.insert(0, str(Path(jr.__file__).parents[1] / "workers"))
from jacobian_range_at_commit import distances, influences


class Net(torch.nn.Module):
    """The logit of i is the sum over j of w[i, j] times the token of j, plus v times pos of i."""

    def __init__(self, w: torch.Tensor) -> None:
        super().__init__()
        self.w = w

    def prepare_features(self, x: torch.Tensor) -> torch.Tensor:
        return 2 * x

    def forward(self, x: torch.Tensor, pos: torch.Tensor) -> dict:
        h = self.prepare_features(x)
        return {"nuclei": (self.w @ h).sum(-1, keepdim=True) + 3 * pos[:, :1]}


class Model(torch.nn.Module):
    def __init__(self, w: torch.Tensor) -> None:
        super().__init__()
        self.net = Net(w)

    def forward(self, inputs: dict) -> dict:
        return self.net(**inputs)


def test_influence_is_the_norm_at_the_token_embedding() -> None:
    w = torch.rand(6, 6)
    model = Model(w)
    inputs = {"x": torch.rand(6, 4), "pos": torch.rand(6, 2)}
    tokens, positions = influences(model, inputs, [1, 4])
    torch.testing.assert_close(tokens, w[[1, 4]] * 2.0)  # norm of (w, w, w, w)
    torch.testing.assert_close(positions, 3 * torch.eye(6)[[1, 4]])
    assert model.net.prepare_features(torch.ones(1)).item() == 2  # restored


def far_points(offset: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Nuclei of a crop that lies `offset` um from the origin of its slide, and their distances."""
    xy = np.random.default_rng(0).uniform(0, 1200, (3000, 2)) + offset
    targets = np.arange(5)
    exact = np.linalg.norm(xy[targets][:, None] - xy[None], axis=-1)
    return xy, targets, exact


def test_distances_are_exact_far_from_the_origin_of_a_slide() -> None:
    xy, targets, exact = far_points(50_000.0)
    d = distances(xy, targets, "cpu")
    assert d.dtype == torch.float64 and d.shape == (5, 3000)
    assert np.abs(d.numpy() - exact).max() < 1e-6
    # what the function replaces: the product form in single precision is micrometres off
    single = torch.as_tensor(xy, dtype=torch.float32)
    product = torch.cdist(single[targets], single).double().numpy()
    assert np.abs(product - exact).max() > 5


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_distances_do_not_depend_on_the_precision_of_matrix_products() -> None:
    xy, targets, exact = far_points(20_000.0)
    before = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")  # as the workers set it
    try:
        d = distances(xy, targets, "cuda").cpu().numpy()
    finally:
        torch.set_float32_matmul_precision(before)
    assert np.abs(d - exact).max() < 1e-6


def test_tables_average_seeds_and_pieces() -> None:
    edges = [0, 200, 450, 1e6]
    config = OmegaConf.create(
        {
            "rf": {"ci_level": 0.5},
            "jacobian": {"distance_bins_um": edges, "between": [["b", "a"]]},
        }
    )
    meta = pd.DataFrame(
        {
            "crop_id": [0, 1],
            "unit": [5, 6],
            "condition": ["none", "none"],
            "row": [0, 1],
        }
    )

    def found(value: float) -> pd.DataFrame:
        z = pd.DataFrame(
            [(c, s, value + c + k) for c in (0, 1) for k, s in enumerate(("s1", "s2"))],
            columns=["crop_id", "name", "range_others_um"],
        )
        z = z.assign(influence_of="tokens", own_share=0.5, mean_distance_um=500.0)
        return z.assign(bin_0=0.7, bin_1=0.2, bin_2=0.1)

    out = jr.tables(config, meta, {"a": found(100), "b": found(201)}, np.ones((8, 2)))
    r = out["ranges"].set_index(["model", "quantity"])["value"]
    assert r["a", "range of the influence of others (um)"] == 101
    assert np.isclose(r["a", "share of the influence of others beyond 200 um"], 0.3)
    assert np.isclose(r["a", "share of the influence of others beyond 450 um"], 0.1)
    assert np.isclose(r["a", jr.RELATIVE], 101 / 500)
    b = out["between_models"].set_index(["quantity", "comparison"])["value"]
    assert np.isclose(b["range of the influence of others (um)", "ratio"], 2.0)
    assert len(out["per_seed"]) == 4
    assert len(out["per_piece"]) == 4  # two pieces of two models
    assert out["per_piece"]["piece"].tolist() == [5, 6, 5, 6]
    assert out["between_surroundings"].empty  # one kind of surroundings


def test_changes_between_surroundings_and_models() -> None:
    q, tokens = "range", "tokens"
    own, benign, other = (jr.SURROUNDINGS[c] for c in ("none", "T2", "S2"))
    reps = {
        ("a", tokens, own, q): np.array([100.0, 100.0, 200.0]),
        ("a", tokens, benign, q): np.array([200.0, 100.0, 200.0]),
        ("a", tokens, other, q): np.array([100.0, 100.0, 100.0]),
        ("b", tokens, own, q): np.array([100.0, 50.0, 100.0]),
        ("b", tokens, benign, q): np.array([150.0, 100.0, 100.0]),
    }
    out = jr.between_surroundings(reps, [["b", "a"]], 0.5)
    t = out.set_index(["model", "against", "surroundings"])["value"]
    assert t["a", "", f"{benign} / {own}"] == 2.0
    assert t["a", "", f"{benign} / {other}"] == 2.0
    assert t["b", "", f"{benign} / {own}"] == 1.5
    assert t["b", "a", f"{benign} / {own}"] == 0.75  # 1.5 / 2
    assert len(out) == 5  # b has no crops in the tumour of another slide
    row = out[(out["model"] == "b") & (out["against"] == "a")].iloc[0]
    assert row["lo"] <= row["hi"]


ARM_OF = {
    "outlines": "radboud_rpv",
    "texture": "radboud_rpv_texture",
    "mask": "radboud_rpv_mask",
    "sage": "radboud_sage",
    "sage_texture": "radboud_sage_texture",
    "mpnn": "radboud_mpnn",
    "mpnn_texture": "radboud_mpnn_texture",
}


@pytest.mark.parametrize(
    ("name", "dilations"),
    [
        ("jacobian_range_reach", {"1", "85"}),
        ("jacobian_range_reach_seeds", {"1", "85"}),
        ("jacobian_range_between", {"1", "9", "20", "40", "85"}),
    ],
)
def test_the_reach_models_are_runs_of_their_arms(
    name: str, dilations: set[str]
) -> None:
    with initialize_config_dir(str(REPO / "configs"), version_base=None):
        config, arms = (
            compose("postprocessing", overrides=[f"+postprocessing=context_paper/{n}"])
            for n in (name, "arm_predictions")
        )
    runs = ps.comparison_runs(config)
    for model in config.jacobian.models:
        token, dilation = model.partition("_seed_")[0].rsplit("_", 1)
        arm = arms.arms[ARM_OF[token]]
        assert dilation in dilations, model
        assert runs[model]["training"].all()
        assert set(runs[model]["eval_run"]) <= set(arm.runs)
    assert {m for pair in config.jacobian.between for m in pair} == set(
        config.jacobian.models
    )
    of_models = {
        m.partition("_seed_")[0].rsplit("_", 1)[1] for m in config.jacobian.models
    }
    assert of_models == dilations
