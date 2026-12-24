"""Logs a local file or directory and metrics to an MLflow run, a new one or `run_id`.

python -m postprocessing.log_artifact path=<file> run_name=<name> +metrics.<key>=<value>
"""

import hydra
import mlflow
from omegaconf import DictConfig
from rationai.mlkit import with_cli_args


@with_cli_args(["+postprocessing=log_artifact"])
@hydra.main(config_path="../configs", config_name="postprocessing", version_base=None)
def main(config: DictConfig) -> None:
    if config.experiment is not None:
        mlflow.set_experiment(config.experiment)
    with mlflow.start_run(run_id=config.run_id, run_name=config.run_name) as run:
        if config.parent_run_id is not None:
            mlflow.set_tag("mlflow.parentRunId", config.parent_run_id)
        mlflow.log_metrics({k: float(v) for k, v in config.metrics.items()})
        if config.path is not None:
            mlflow.log_artifact(config.path, artifact_path=config.artifact_path)
        print("Run ID:", run.info.run_id)


if __name__ == "__main__":
    main()
