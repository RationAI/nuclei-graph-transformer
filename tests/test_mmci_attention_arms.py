"""The MMCI arms of the context paper: the thesis configuration and the exact-neighbor attention."""

from pathlib import Path

import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

from nuclei_graph.data.datamodules.collator import GraphCollator
from nuclei_graph.modeling.layers.attention import RelativePositionValueAttention


TRAINING_RUN = "0123456789abcdef" * 2
CHECKPOINT = (
    f"mlflow-artifacts:/97/{TRAINING_RUN}/artifacts/checkpoints/"
    "epoch=281-step=12690/checkpoint.ckpt"
)


def composed(*overrides: str) -> dict:
    from hydra import compose, initialize_config_dir

    import nuclei_graph.__main__  # noqa: F401  (resolvers)

    with initialize_config_dir(
        str(Path(__file__).parents[1] / "configs"), version_base=None, job_name="ml"
    ):
        c = compose("ml", overrides=list(overrides))
    return OmegaConf.to_container(c, resolve=True)  # type: ignore[return-value]


def resolved(arm: str) -> dict:
    return composed(
        f"experiment/modeling/training=nuclei_level/context_paper/{arm}", "seed=0"
    )


def resolved_prediction(arm: str) -> dict:
    """The test predictions of a training run, with the overrides of its command line."""
    return composed(
        "~experiment/modeling/training",
        f"+experiment/modeling/prediction=nuclei_level/context_paper/{arm}",
        # the checkpoint folder holds equals signs: the value has to be quoted
        f'checkpoint="{CHECKPOINT}"',
        f"mlflow_parent_run_id={TRAINING_RUN}",
        "~trainer.callbacks.nuclei_masks",
    )


def flat(d: dict, prefix: str = "") -> dict:
    out: dict = {}
    for k, v in d.items():
        out |= flat(v, f"{prefix}{k}.") if isinstance(v, dict) else {f"{prefix}{k}": v}
    return out


def test_mmci_rove_is_the_thesis_configuration() -> None:
    c = flat(resolved("mmci_rove"))
    expected = {
        "mode": "fit",
        "checkpoint": None,
        "init_checkpoint": None,
        "monitor": "validation/loss",
        "checkpoint_mode": "min",
        "trainer.max_epochs": 1000,
        "trainer.gradient_clip_val": 0.7,
        "trainer.accumulate_grad_batches": 1,
        "data.batch_size": 16,
        "data.block_size": 128,
        "data.k": 44,
        "data.context": "knn",
        "data.split_size": 0.1,
        "data.split_stratify_col": "is_carcinoma",
        "data.split_group_col": "patient_id",
        "data.dataset.crop_size_min": 512,
        "data.dataset.crop_size_max": 8192,
        "data.dataset.alpha": 0.8,
        "data.dataset.efd_order": 16,
        "data.dataset.embedding_mode": "efd",
        "data.dataset.foci": None,
        "data.dataset.context_swap": None,
        "data.supervision.train_strategy.mode": "agreement",
        "data.supervision.eval_strategy.mode": "agreement",
        "data.sampler.positivity_thr": 0.05,
        "data.sampler.pos_slide_ratio": 0.75,
        "data.sampler.replacement": True,
        "model.lr": 1e-4,
        "model.warmup_epochs": 8,
        "model.train_loss": "bce",
        "model.net.config.dim": 256,
        "model.net.config.hidden_dim": 1024,
        "model.net.config.num_heads": 8,
        "model.net.config.num_layers": 8,
        "model.net.config.drop_path_rate": 0.15,
        "model.net.config.embedding_mode": "efd",
        "model.net.config.context": "knn",
        "model.net.config.use_rope": True,
        "model.net.config.attention_variant": "vrope",
        "logger.tags.study": "context_paper",
        "logger.tags.intervention": "mmci_rove",
    }
    assert {k: c[k] for k in expected} == expected
    # Another pathology and Exclude nuclei are left out of the supervision in every split
    for strategy in ("train_strategy", "eval_strategy"):
        ignore = c[f"data.supervision.{strategy}.ignore_dir"]
        assert ignore.endswith("MMCI-TL-Data/another_exclude")
    assert c["dataset.name"] == "MMCI Tile-Level Annotations Data"


def test_mmci_rpv_changes_only_the_attention_and_its_k() -> None:
    rove, rpv = flat(resolved("mmci_rove")), flat(resolved("mmci_rpv"))
    changed = {
        k
        for k in set(rove) | set(rpv)
        if rove.get(k, "<absent>") != rpv.get(k, "<absent>")
        and not k.startswith(("logger.", "metadata."))
    }
    # the loader workers differ for the speed of the long-reach arm; the callbacks also keep
    # the weights of a common epoch
    same_training = {"data.num_workers", "data.eval_num_workers", "trainer.callbacks"}
    assert rpv["trainer.callbacks"][0] == rove["trainer.callbacks"][0]
    assert changed - same_training == {
        "data.k",
        "model.net.config.attention_variant",
        "model.net.config.offset_scale",  # 1 at the dilation of these arms: no effect
        "offset_scales.1",
        "offset_scales.85",
    }
    assert rpv["model.net.config.offset_scale"] == 1.0
    assert rpv["data.k"] == 24
    assert rpv["model.net.config.attention_variant"] == "rel_value"
    assert rpv["logger.tags.intervention"] == "mmci_rpv"
    assert rpv["metadata.hyperparams.k"] == 24
    assert rpv["metadata.hyperparams.attention_variant"] == "rel_value"
    assert rpv["metadata.run_name"] != rove["metadata.run_name"]


def test_prediction_repeats_the_model_of_its_training_arm() -> None:
    for arm in (
        "mmci_rove",
        "mmci_rpv",
        "mmci_rpv_positions",
        "mmci_sage",
        "mmci_sage_texture",
    ):
        train, pred = flat(resolved(arm)), flat(resolved_prediction(arm))
        repeated = [k for k in train if k.startswith("model.net.")] + [
            "data.k",
            "data.context",
            "data.block_size",
            "data.dataset.efd_order",
            "data.dataset.embedding_mode",
        ]
        assert len(repeated) > 15
        assert {k: pred.get(k) for k in repeated} == {k: train[k] for k in repeated}
        assert (pred["mode"], pred["data.batch_size"]) == ("predict", 1)
        assert pred["checkpoint"] == CHECKPOINT
        assert pred["mlflow_parent_run_id"] == TRAINING_RUN
        # every nucleus of the test slides; labels and ignored nuclei come with the comparison
        assert pred["data.metadata.predict"] == train["data.metadata.test"]
        assert pred["data.supervision.eval_strategy.ignore_dir"] is None
        callbacks = {
            k.split(".")[2] for k in pred if k.startswith("trainer.callbacks.")
        }
        assert callbacks == {"parent_run_tag", "predictions"}
        assert (
            pred["trainer.callbacks.predictions.mlflow_artifact_path"] == "predictions"
        )
        assert pred["logger.tags.intervention"] == arm


def test_mmci_token_and_architecture_arms_change_one_thing() -> None:
    def changes(a: str, b: str) -> set[str]:
        x, y = flat(resolved(a)), flat(resolved(b))
        keys = {
            k for k in set(x) | set(y) if x.get(k, "<absent>") != y.get(k, "<absent>")
        }
        return {k for k in keys if not k.startswith(("logger.", "metadata."))}

    sage = {"model.net.config.attention_variant", "model.net.config.use_rope"}
    assert changes("mmci_rpv", "mmci_sage") == sage
    assert changes("mmci_rpv_texture", "mmci_sage_texture") == sage
    assert changes("mmci_rpv", "mmci_rpv_positions") >= {"data.dataset.embedding_mode"}
    assert not changes("mmci_rpv", "mmci_rpv_positions") & sage


def strip_of_nuclei(n: int, node_features: int) -> dict:
    """A long strip of nuclei, so that eight layers of 24 neighbors do not span it."""
    generator = torch.Generator().manual_seed(0)
    pos = torch.stack(
        [
            torch.arange(n, dtype=torch.float32) * 10.0,
            torch.rand(n, generator=generator) * 5.0,
        ],
        dim=1,
    )
    return {
        "pos": pos,
        "features": torch.randn(n, node_features, generator=generator),
        "bboxes": None,
        "labels": {"nuclei": None, "graph": None},
        "sup_mask": torch.ones(n, dtype=torch.bool),
        "seq_len": torch.tensor(n, dtype=torch.int32),
        "metadata": None,
    }


def test_exact_neighbor_model_sees_only_what_its_neighbor_links_reach() -> None:
    arm = resolved("mmci_rpv")
    k, n = arm["data"]["k"], 700
    config = arm["model"]["net"]["config"]
    torch.manual_seed(0)
    net = instantiate(OmegaConf.create(arm["model"]["net"])).eval()
    assert len(net.layers) == config["num_layers"] == 8
    assert all(
        isinstance(layer.self_attn, RelativePositionValueAttention)
        for layer in net.layers
    )

    collate = GraphCollator(
        block_size=arm["data"]["block_size"],
        k=k,
        predict=True,
        context=arm["data"]["context"],
        build_block_mask=False,
    )
    batch = collate([strip_of_nuclei(n, config["node_features"])])
    neighbors = batch["global_neighbor_idx"]
    assert neighbors.shape == (len(batch["pos"]), k)
    real = neighbors[:n]
    # the exact k nearest nuclei of every nucleus, itself among them
    assert bool((real >= 0).all()) and bool((neighbors[n:] == -1).all())
    assert bool((real == torch.arange(n)[:, None]).any(dim=1).all())
    positions = batch["pos"][:n].double()  # float32 distances are off by up to 0.4 here
    distances = torch.cdist(positions, positions)
    nearest = distances.topk(k, largest=False).values[:, -1]
    assert bool((distances.gather(1, real) <= nearest[:, None] + 1e-6).all())

    def logits(features: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            out = net(
                x=features,
                pos=batch["pos"],
                block_mask=None,
                seq_lens=batch["seq_lens"],
                neighbor_idx=neighbors,
            )
        return out["nuclei"].squeeze(-1)

    # nuclei a nucleus can depend on: those its neighbor links reach within the eight layers
    links = torch.zeros(n, n)
    links[torch.arange(n)[:, None], real] = 1.0
    reach = torch.eye(n)
    for _ in range(config["num_layers"]):
        reach = ((reach @ links) > 0).float()

    changed_nucleus = n // 2
    features = batch["features"].clone()
    features[changed_nucleus] += 3.0
    difference = (logits(features) - logits(batch["features"])).abs()
    depends = reach[:, changed_nucleus] > 0
    # a local part of the strip, not all of it
    assert 2 * k < int(depends.sum()) < n // 2
    assert float(difference[~depends].max()) == 0.0
    assert float(difference[links[:, changed_nucleus] > 0].min()) > 1e-6

    # the learned offset of every layer takes part in the output (in evaluation mode: in
    # training the stochastic depth drops a layer for the whole packed batch)
    out = net(
        x=batch["features"],
        pos=batch["pos"],
        block_mask=None,
        seq_lens=batch["seq_lens"],
        neighbor_idx=neighbors,
    )
    out["nuclei"].sum().backward()
    for layer in net.layers:
        attention = layer.self_attn
        assert float(attention.gate.weight.grad.abs().sum()) > 0
        assert float(attention.pos_mlp[0].weight.grad.abs().sum()) > 0
