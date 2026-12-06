"""small_foci Wave 2: validation predictions of the existing main model (seed units).

The Wave 1 evaluation reads the main model's validation predictions from an inference cache of
another machine (`existing_inference_cache`, 7287d498). Here they are re-predicted with the
evaluation runs' own commit (96860cec), config and checkpoint (`predict_at_commit` of
postprocessing.small_foci_radboud: whole slides, TF32), into
`<write_path>/existing_inference_cache/96860cec/<training run>_validation.parquet` (slide, key, p,
logit), the layout the evaluation reads. Checkpoints and configs: the evaluation runs' (as
scripts/reporting/context_probes_extract.py prepare). Checked afterwards against Wave 1's per-seed
validation metrics of `main`.

    python scripts/reporting/small_foci_w2_existing_validation.py <write_path> <models_dir>
"""

import sys
from pathlib import Path

import yaml


REPO = Path(__file__).parents[2]
sys.path.insert(0, str(REPO))

from hydra import compose, initialize_config_dir

from postprocessing.small_foci_radboud import (
    predict_at_commit,
    validation_slides,
)


COMMIT = "96860cec"


def main() -> None:
    write_path, models_dir = Path(sys.argv[1]), Path(sys.argv[2])
    with initialize_config_dir(str(REPO / "configs"), version_base=None):
        config = compose(
            "postprocessing",
            overrides=[
                "+postprocessing=small_foci_radboud",
                f"write_path={write_path}",
                "local_project_path=/mnt/projects/nuclei_based_wsi_analysis",
            ],
        )
    m = config.existing_models.main
    assert list(m.eval_commits) == [COMMIT] * 3
    slides = validation_slides(config)
    out_dir = write_path / "existing_inference_cache" / COMMIT
    out_dir.mkdir(parents=True, exist_ok=True)
    runs, outputs = [], []
    for train, eval_run in zip(m.training_runs, m.eval_runs, strict=True):
        model_dir = models_dir / eval_run
        cfg = yaml.safe_load((model_dir / "config.yaml").read_text())
        assert cfg["checkpoint"].startswith(f"mlflow-artifacts:/37/{train}/"), train
        runs.append(
            {
                "checkpoint": str(model_dir / "checkpoint.ckpt"),
                "config": str(model_dir / "config.yaml"),
            }
        )
        outputs.append(out_dir / f"{train}_validation.parquet")
    Path(config.tmp_dir).mkdir(parents=True, exist_ok=True)
    predict_at_commit(config, COMMIT, slides, runs, outputs, "main_validation")
    print(f"{len(slides)} validation slides -> {out_dir}")


if __name__ == "__main__":
    main()
