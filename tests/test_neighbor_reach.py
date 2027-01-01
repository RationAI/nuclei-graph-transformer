"""The neighbor lists of growing reach and the models that read them (context paper)."""

import numpy as np
import pytest
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf
from test_mmci_attention_arms import composed, flat, strip_of_nuclei

from nuclei_graph.data.datamodules import collator
from nuclei_graph.data.datamodules.collator import (
    GraphCollator,
    ensure_block_mask,
    ensure_neighbors,
    nearest_neighbors,
    nearest_neighbors_on_device,
    neighbor_ranks,
)


TRAIN = "experiment/modeling/training=nuclei_level/context_paper"


def test_dilation_keeps_the_near_half_and_the_number_of_neighbors() -> None:
    assert neighbor_ranks(24, 1, 5000).tolist() == list(range(24))
    for dilation, last in ((9, 119), (85, 1031)):
        ranks = neighbor_ranks(24, dilation, 5000)
        assert ranks[:12].tolist() == list(range(12))
        assert set(np.diff(ranks[11:])) == {dilation} and ranks[-1] == last
    for n in (24, 25, 40, 512, 1031, 1032):  # small graphs: as far as they allow
        ranks = neighbor_ranks(24, 85, n)
        assert len(set(ranks)) == 24 and ranks[-1] < n <= ranks[-1] + 12 + 1


@pytest.mark.parametrize("dilation", [1, 9, 85])
def test_neighbors_have_the_wanted_ranks(dilation: int) -> None:
    pos = np.random.default_rng(0).random((1500, 2)) * 1000
    order = np.argsort(((pos[:, None] - pos[None]) ** 2).sum(-1), axis=1)
    expected = order[:, neighbor_ranks(24, dilation, len(pos))]
    assert np.array_equal(nearest_neighbors(pos, 24, dilation), expected)
    assert nearest_neighbors(pos[:10], 24, dilation).shape == (10, 10)


@pytest.mark.parametrize("dilation", [1, 9, 85])
@pytest.mark.parametrize("n", [10, 24, 25, 40, 600, 1032, 3000])
def test_neighbors_found_on_the_device_are_those_of_the_tree(
    n: int, dilation: int
) -> None:
    # float32 positions centred on the crop, in um, as the collator passes them
    pos = (np.random.default_rng(n).random((n, 2)) * 700 - 350).astype(np.float32)
    found = nearest_neighbors_on_device(torch.from_numpy(pos), 24, dilation)
    assert np.array_equal(found.numpy(), nearest_neighbors(pos, 24, dilation))


def test_neighbors_found_in_parts_are_the_same(monkeypatch: pytest.MonkeyPatch) -> None:
    pos = torch.from_numpy(np.random.default_rng(0).random((1500, 2)) * 700).float()
    whole = nearest_neighbors_on_device(pos, 24, 85)
    monkeypatch.setattr(collator, "ROWS_AT_ONCE", 1500 * 64)  # 64 nuclei at a time
    assert torch.equal(nearest_neighbors_on_device(pos, 24, 85), whole)


@pytest.mark.parametrize("context", ["knn", "none"])
def test_batch_without_neighbors_gets_the_same_ones_later(context: str) -> None:
    # crops of unequal size, one of them smaller than its number of neighbors
    samples = [strip_of_nuclei(n, 4) for n in (1500, 20, 700)]
    kwargs = {"k": 24, "dilation": 85, "build_block_mask": False, "context": context}
    built = GraphCollator(**kwargs)(samples)
    left_out = GraphCollator(**kwargs, build_neighbors=False)(samples)
    assert left_out["global_neighbor_idx"] is None and left_out["all_knns"] is None
    assert "neighbors" not in built
    for batch in (built, left_out):
        ensure_block_mask(ensure_neighbors(batch))
    assert torch.equal(left_out["global_neighbor_idx"], built["global_neighbor_idx"])
    assert len(left_out["all_knns"]) == 3
    for ours, theirs in zip(left_out["all_knns"], built["all_knns"], strict=True):
        assert torch.equal(ours, theirs)
    if context == "knn":
        mask, expected = left_out["block_mask"], built["block_mask"]
        assert torch.equal(mask.to_dense(), expected.to_dense())
    for key in ("pos", "features", "seq_lens", "sup_mask"):
        assert torch.equal(left_out[key], built[key])


def test_arms_differ_only_in_the_reach() -> None:
    near, far = (
        flat(composed(f"{TRAIN}/radboud_rpv", f"data.dilation={d}", "seed=0"))
        for d in (1, 85)
    )
    changed = {k for k in near if near[k] != far[k]}
    assert changed == {
        "data.dilation",
        "model.net.config.offset_scale",  # keeps the size of the offsets alike
        "metadata.hyperparams.dilation",
        "metadata.run_name",
        "logger.run_name",
    }
    control = flat(
        composed(
            "experiment/modeling/training=nuclei_level/small_foci/control", "seed=0"
        )
    )
    changed = {
        k
        for k in near
        if near[k] != control.get(k, "<absent>")
        and not k.startswith(("logger.", "metadata."))
    }
    assert changed == {
        "data.num_workers",
        "data.eval_num_workers",
        "model.net.config.attention_variant",
        "model.net.config.offset_scale",
        *(f"offset_scales.{d}" for d in (1, 9, 20, 40, 85)),
        "foci_table",
        "trainer.callbacks",
    }
    best, weights = near["trainer.callbacks"]
    assert near["model.net.config.offset_scale"] == 1.0  # the stored runs of dilation 1
    assert [best] == control["trainer.callbacks"]
    assert weights["_target_"].endswith("EpochWeights") and weights["epochs"] == [200]


TEXTURE = {
    "data.dataset.embedding_mode",
    "data.dataset.patch_size",
    "data.dataset.patches_path",
    "model.net.config.embedding_mode",
}
WITHOUT_CONTEXT = {
    "data.context",
    "model.net.config.context",
    "model.net.config.attention_variant",
}
BLANK = {"data.dataset.embedding_mode", "model.net.config.embedding_mode"}
SAGE = {"model.net.config.attention_variant", "model.net.config.use_rope"}
# arm with another token or without context: the arm it repeats, and what may differ
TOKENS = {
    "radboud_rpv_mask": ("radboud_rpv_texture", {"model.net.config.patch_content"}),
    "radboud_self_mask": ("radboud_rpv_mask", WITHOUT_CONTEXT),
    "mmci_self": ("mmci_rpv", WITHOUT_CONTEXT),
    "mmci_self_texture": ("mmci_self", TEXTURE - {"data.dataset.patch_size"}),
    "radboud_rpv_texture": ("radboud_rpv", TEXTURE),
    "radboud_rpv_own_texture": ("radboud_rpv", TEXTURE),
    "radboud_sage_texture": ("radboud_sage", TEXTURE),
    "radboud_mpnn_texture": ("radboud_mpnn", TEXTURE),
    "radboud_mpnn_apart": ("radboud_mpnn", {"model.net.config.attention_variant"}),
    "radboud_mpnn_apart_texture": ("radboud_mpnn_apart", TEXTURE),
    "mmci_rpv_texture": ("mmci_rpv", TEXTURE - {"data.dataset.patch_size"}),
    "radboud_rpv_positions": (
        "radboud_rpv",
        {
            "data.dataset.embedding_mode",
            "model.net.config.embedding_mode",
            "trainer.max_epochs",
        },
    ),
    "radboud_sage_positions": (
        "radboud_sage",
        {
            "data.dataset.embedding_mode",
            "model.net.config.embedding_mode",
            "trainer.max_epochs",
        },
    ),
    "mmci_rpv_positions": ("mmci_rpv", BLANK),
    "mmci_sage": ("mmci_rpv", SAGE),
    "mmci_sage_positions": ("mmci_sage", BLANK),
    "mmci_sage_texture": ("mmci_sage", TEXTURE - {"data.dataset.patch_size"}),
}


@pytest.mark.parametrize("arm", TOKENS)
def test_token_arms_differ_from_outlines_only_in_the_token(arm: str) -> None:
    base, expected = TOKENS[arm]
    outlines, token = (
        flat(composed(f"{TRAIN}/{a}", "data.dilation=85", "seed=0"))
        for a in (base, arm)
    )
    changed = {
        k
        for k in outlines.keys() | token.keys()
        if outlines.get(k, "<absent>") != token.get(k, "<absent>")
        and not k.startswith(("logger.", "metadata."))
    }
    assert changed == expected


@pytest.mark.parametrize(
    "arm", ["radboud_rpv", "radboud_sage", "radboud_mpnn", "mmci_rpv", *TOKENS]
)
def test_prediction_repeats_the_training(arm: str) -> None:
    train = flat(composed(f"{TRAIN}/{arm}", "data.dilation=85", "seed=0"))
    pred = flat(
        composed(
            "~experiment/modeling/training",
            f"+experiment/modeling/prediction=nuclei_level/context_paper/{arm}",
            "data.dilation=85",
            "checkpoint=x",
            "mlflow_parent_run_id=y",
            "~trainer.callbacks.nuclei_masks",
        )
    )
    repeated = [k for k in train if k.startswith("model.net.")] + [
        "data.k",
        "data.dilation",
        "data.context",
        "data.block_size",
        "data.dataset.efd_order",
        "data.dataset.embedding_mode",
    ]
    assert {k: pred.get(k) for k in repeated} == {k: train[k] for k in repeated}
    assert train["data.dilation"] == 85
    assert train["model.net.config.offset_scale"] in (7.3, 8.0)


@pytest.mark.parametrize(
    ("dilation", "scale"), [(1, 1.0), (9, 1.95), (20, 2.9), (40, 4.4)]
)
def test_every_reach_of_the_arm_has_its_scale_at_training_and_prediction(
    dilation: int, scale: float
) -> None:
    train = flat(
        composed(f"{TRAIN}/radboud_rpv", f"data.dilation={dilation}", "seed=0")
    )
    pred = flat(
        composed(
            "~experiment/modeling/training",
            "+experiment/modeling/prediction=nuclei_level/context_paper/radboud_rpv",
            f"data.dilation={dilation}",
            "checkpoint=x",
            "mlflow_parent_run_id=y",
            "~trainer.callbacks.nuclei_masks",
        )
    )
    key = "model.net.config.offset_scale"
    assert train[key] == pred[key] == scale


MESSAGES = ["radboud_rpv", "radboud_sage", "radboud_mpnn", "radboud_mpnn_apart"]


@pytest.mark.parametrize("arm", MESSAGES)
def test_model_sees_its_neighbors_and_no_other_sample(arm: str) -> None:
    config = composed(f"{TRAIN}/{arm}", "data.dilation=9", "seed=0")["model"]["net"]
    config["config"]["num_layers"] = 1
    torch.manual_seed(0)
    net = instantiate(OmegaConf.create(config)).eval()
    n = 400
    samples = [strip_of_nuclei(n, config["config"]["node_features"]) for _ in range(2)]
    collate = GraphCollator(k=24, dilation=9, build_block_mask=False)
    batch = collate(samples)
    links = batch["global_neighbor_idx"]

    def logits(features: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            out = net(
                x=features,
                pos=batch["pos"],
                block_mask=None,
                seq_lens=batch["seq_lens"],
                neighbor_idx=links,
            )
        return out["nuclei"].squeeze(-1)

    source = n // 2
    features = batch["features"].clone()
    features[source] += 3.0
    difference = (logits(features) - logits(batch["features"])).abs()
    sees = (links[: 2 * n] == source).any(dim=1)
    assert bool(sees[source]) and 12 < int(sees.sum()) < 60
    assert float(difference[~sees].max()) == 0.0
    assert float(difference[sees].min()) > 1e-6


@pytest.mark.parametrize("arm", MESSAGES)
def test_offsets_enter_the_messages_on_the_scale_of_the_reach(arm: str) -> None:
    config = composed(f"{TRAIN}/{arm}", "data.dilation=85", "seed=0")["model"]["net"]
    assert config["config"]["offset_scale"] == 7.3
    torch.manual_seed(0)
    layer = instantiate(OmegaConf.create(config)).layers[0].self_attn
    if hasattr(layer, "rope"):  # the attention weights read the unscaled positions
        torch.nn.init.zeros_(layer.rope.freqs)
    n = 60
    x = torch.ones(1, n, config["config"]["dim"])  # tokens without content
    pos = torch.rand(1, n, 2) * 400
    links = torch.as_tensor(nearest_neighbors(pos[0].numpy(), 24)).long()
    valid = torch.ones_like(links, dtype=torch.bool)
    with torch.no_grad():
        far = layer(x, pos, links, valid)
        assert float(far.std(dim=1).max()) > 1e-3  # it sees where the neighbors lie
        layer.offset_scale = 1.0
        torch.testing.assert_close(
            layer(x, pos / 7.3, links, valid), far, atol=1e-4, rtol=1e-3
        )


@pytest.mark.parametrize(
    ("arm", "pairs"),
    [("radboud_sage", False), ("radboud_mpnn", True), ("radboud_mpnn_apart", False)],
)
def test_only_the_messages_tell_which_neighbor_lies_where(
    arm: str, pairs: bool
) -> None:
    config = composed(f"{TRAIN}/{arm}", "data.dilation=1", "seed=0")["model"]["net"]
    torch.manual_seed(0)
    layer = instantiate(OmegaConf.create(config)).layers[0].self_attn
    n = 60
    x = torch.randn(1, n, config["config"]["dim"])
    pos = torch.rand(1, n, 2) * 100
    links = torch.as_tensor(nearest_neighbors(pos[0].numpy(), 24)).long()
    valid = torch.ones_like(links, dtype=torch.bool)
    first, second = links[0, 1].item(), links[0, 2].item()  # two neighbors of nucleus 0
    swapped = x.clone()
    swapped[0, [first, second]] = x[0, [second, first]]
    with torch.no_grad():
        change = (layer(swapped, pos, links, valid) - layer(x, pos, links, valid))[0, 0]
    # the mean of (features + offset code) is the same when two neighbors trade features
    assert (float(change.abs().max()) > 1e-3) == pairs
    if not pairs:
        assert float(change.abs().max()) < 1e-5


def test_equal_tokens_see_the_arrangement_only_by_the_offsets() -> None:
    config = composed(f"{TRAIN}/radboud_sage_positions", "data.dilation=1", "seed=0")
    net = instantiate(OmegaConf.create(config["model"]["net"])).eval()
    nodes = config["model"]["net"]["config"]["node_features"]
    batch = GraphCollator(k=24, build_block_mask=False)([strip_of_nuclei(400, nodes)])

    def spread() -> float:
        with torch.no_grad():
            out = net(
                x=batch["features"],
                pos=batch["pos"],
                block_mask=None,
                seq_lens=batch["seq_lens"],
                neighbor_idx=batch["global_neighbor_idx"],
            )
        return float(out["nuclei"].squeeze(-1)[:400].std())

    assert spread() > 1e-3
    for layer in net.layers:
        layer.self_attn.offset_scale = 1e12  # no offsets: every nucleus looks the same
    assert spread() < 1e-5


def test_silhouette_token_ignores_the_stain() -> None:
    config = composed(f"{TRAIN}/radboud_rpv_mask", "data.dilation=1", "seed=0")
    net = instantiate(OmegaConf.create(config["model"]["net"])).eval()
    patches = torch.full((2, 3, 40, 40), 255, dtype=torch.uint8)
    inside = (slice(None), slice(10, 30), slice(12, 28))
    patches[0][inside] = torch.randint(0, 250, (3, 20, 16), dtype=torch.uint8)
    patches[1][inside] = 90
    with torch.no_grad():
        silhouette = net.embed_patches(patches)
        net.patch_content = "stain"
        stain = net.embed_patches(patches)
        patches[:, :, 10:30, 12:28] = 0  # black on white: what the silhouette is
        expected = net.embed_patches(patches)
    torch.testing.assert_close(silhouette, expected)
    assert float((stain[0] - stain[1]).abs().max()) > 1e-3


def test_own_texture_reaches_no_other_nucleus() -> None:
    config = composed(f"{TRAIN}/radboud_rpv_own_texture", "data.dilation=1", "seed=0")
    torch.manual_seed(0)
    net = instantiate(OmegaConf.create(config["model"]["net"])).eval()
    n, source = 400, 200
    batch = GraphCollator(k=24, build_block_mask=False)(
        [strip_of_nuclei(n, config["model"]["net"]["config"]["node_features"])]
    )
    padded = len(batch["pos"])
    patches = torch.randint(0, 256, (padded, 3, 40, 40), dtype=torch.uint8)

    def logits(features: torch.Tensor, bboxes: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            out = net(
                x=features,
                pos=batch["pos"],
                block_mask=None,
                seq_lens=batch["seq_lens"],
                neighbor_idx=batch["global_neighbor_idx"],
                bboxes=bboxes,
            )
        return out["nuclei"].squeeze(-1)

    base = logits(batch["features"], patches)
    others = torch.arange(n) != source
    changed = patches.clone()
    changed[source] = 0
    difference = (logits(batch["features"], changed) - base).abs()
    assert float(difference[source]) > 1e-4
    assert float(difference[others].max()) < 1e-6
    outline = batch["features"].clone()
    outline[source] += 3.0
    difference = (logits(outline, patches) - base).abs()
    assert float(difference[others].max()) > 1e-4  # its outline does


def test_the_control_of_the_pairing_keeps_the_weights_and_the_nonlinearity() -> None:
    paired, apart = (
        instantiate(
            OmegaConf.create(
                composed(f"{TRAIN}/{arm}", "data.dilation=1", "seed=0")["model"]["net"]
            )
        )
        for arm in ("radboud_mpnn", "radboud_mpnn_apart")
    )
    shapes = [
        {k: tuple(v.shape) for k, v in m.state_dict().items()} for m in (paired, apart)
    ]
    assert shapes[0] == shapes[1]
    layer = apart.layers[0].self_attn
    assert not layer.paired and paired.layers[0].self_attn.paired
    torch.manual_seed(0)
    n = 60
    x = torch.randn(1, n, layer.features.in_features)
    pos = torch.rand(1, n, 2) * 100
    links = torch.as_tensor(nearest_neighbors(pos[0].numpy(), 24)).long()
    valid = torch.ones_like(links, dtype=torch.bool)
    with torch.no_grad():
        out = layer(x, pos, links, valid)
        # the mean of the messages is that of the features plus that of the offsets
        others = links[:, 1:]
        of_features = layer.activation(layer.features(x))[0][others].mean(1)
        offsets = pos[0][others] - pos[0][:, None]
        of_offsets = layer.activation(layer.pos_mlp(offsets)).mean(1)
        expected = layer.own(x)[0] + layer.neighbors(of_features + of_offsets)
        torch.testing.assert_close(out[0], expected, atol=1e-5, rtol=1e-4)
        # not linear in the features of a neighbor, unlike the plain mean
        doubled = x.clone()
        doubled[0, links[0, 1]] *= 2
        tripled = x.clone()
        tripled[0, links[0, 1]] *= 3
        step = layer(doubled, pos, links, valid)[0, 0] - out[0, 0]
        steps = layer(tripled, pos, links, valid)[0, 0] - out[0, 0]
    assert float((steps - 2 * step).abs().max()) > 1e-4
