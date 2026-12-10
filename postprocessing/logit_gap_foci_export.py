"""Focus identity and area of the test nuclei for postprocessing.logit_gap_concepts.

The same composition as postprocessing.homophily_foci_export (receptive-field configuration: test
geometry of Wave 2, 50 um closing, focus-size bins, >= 5 carcinoma nuclei), run in its own
process. Writes one .npz in small_foci order (slides of the canonical resamples, then key):

    slide, key, focus (slide-local focus id, 0 for benign nuclei), area_mm2 (closed focus area,
    NaN for benign nuclei), bin (focus-size bin, as eval_index)

    python -m postprocessing.logit_gap_foci_export <out.npz>
"""

import sys
from pathlib import Path

import mlflow
import numpy as np
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

import postprocessing.receptive_field_radboud as rf


REPO = Path(__file__).parents[1]


def main() -> None:
    out = Path(sys.argv[1])
    with initialize_config_dir(str(REPO / "configs"), version_base=None, job_name="ml"):
        config = compose(
            "postprocessing", overrides=["+postprocessing=receptive_field_radboud"]
        )
    OmegaConf.resolve(config)
    mlflow.set_tracking_uri(config.mlflow_tracking_uri)
    data, ix = rf.test_data(config)
    focus = np.where(data["y"] == 1, data["focus"], 0).astype(np.int32)
    area = rf.focus_area(data)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out,
        slide=data["slide"].astype(np.int64),
        key=data["key"],
        focus=focus,
        area_mm2=area,
        bin=ix["bin"],
    )
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
