import subprocess
from pathlib import Path
from random import randint

import hydra
import torch
from hydra.utils import instantiate
from lightning import LightningModule, seed_everything
from lightning.pytorch.loggers import Logger
from mlflow.artifacts import download_artifacts
from omegaconf import DictConfig, OmegaConf
from rationai.mlkit import Trainer, autolog


OmegaConf.register_new_resolver(
    "random_seed", lambda: randint(0, 2**31), use_cache=True
)
OmegaConf.register_new_resolver("mul", lambda a, b: a * b)
OmegaConf.register_new_resolver("add", lambda a, b: a + b)


def _git(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", *args],
        cwd=Path(__file__).parents[1],
        capture_output=True,
        text=True,
        check=False,
    )


def code_commit() -> str:
    """HEAD of the repository the run starts from ("unknown" outside a git checkout)."""
    head = _git("rev-parse", "HEAD")
    return head.stdout.strip() if head.returncode == 0 else "unknown"


def code_dirty() -> bool:
    """Whether tracked files differ from HEAD."""
    return _git("diff", "--quiet", "HEAD", "--").returncode != 0


# run parameters (e.g. small_foci Wave 2); mlflow also tags the commit as mlflow.source.git.commit
OmegaConf.register_new_resolver("code_commit", code_commit, use_cache=True)
OmegaConf.register_new_resolver("code_dirty", code_dirty, use_cache=True)


def load_weights(model: LightningModule, checkpoint: str) -> None:
    """Sets the model's weights to those of a checkpoint (a path or an MLflow artifact URI).

    Unlike resuming (`checkpoint`), the optimizer, the schedule and the epoch start anew.
    """
    path = download_artifacts(checkpoint) if ":/" in checkpoint else checkpoint
    state = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(state["state_dict"])


@hydra.main(config_path="../configs", config_name="ml", version_base=None)
@autolog
def main(config: DictConfig, logger: Logger) -> None:
    torch.set_float32_matmul_precision("high")
    seed_everything(config.seed, workers=True)
    data = instantiate(config.data, _recursive_=False)
    model = instantiate(config.model)
    if config.get("init_checkpoint") is not None:
        assert config.checkpoint is None, "init_checkpoint starts a new training"
        load_weights(model, config.init_checkpoint)
    trainer = instantiate(config.trainer, _target_=Trainer, logger=logger)
    getattr(trainer, config.mode)(model, datamodule=data, ckpt_path=config.checkpoint)


if __name__ == "__main__":
    main()  # pylint: disable=no-value-for-parameter
