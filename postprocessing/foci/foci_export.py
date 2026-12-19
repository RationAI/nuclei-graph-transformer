"""Focus identity and area of the test nuclei for postprocessing.concepts.logit_gap_concepts.

Uses the receptive-field configuration (foci_radboud: 50 um closing, focus-size bins, >= 5
carcinoma nuclei), which does not compose with that of the logit-gap analysis: its stage
`export` therefore runs this module in a separate process. Writes one .npz with the test nuclei
in foci_radboud order (slides of the canonical resamples, then key):

    slide_ids, slide, key, y, cls (mask class), focus (slide-local focus id, 0 for benign
    nuclei), area_mm2 (closed focus area, NaN for benign nuclei), bin, small_bins, large_bin

`bin` is the focus-size bin of each carcinoma nucleus (-1: foci with < 5 carcinoma nuclei, and
every benign nucleus), exactly `foci_radboud.focus_index`.

    python -m postprocessing.foci.foci_export [output_path=<out.npz>]
"""

from pathlib import Path

import hydra
import mlflow
import numpy as np
from omegaconf import DictConfig, OmegaConf
from rationai.mlkit import with_cli_args

import postprocessing.foci.receptive_field_radboud as rf


@with_cli_args(["+postprocessing=foci/foci_export"])
@hydra.main(
    config_path="../../configs", config_name="postprocessing", version_base=None
)
def main(config: DictConfig) -> None:
    OmegaConf.resolve(config)
    mlflow.set_tracking_uri(config.logger.tracking_uri)
    out = Path(config.output_path)
    data, ix = rf.test_data(config)
    focus = np.where(data["y"] == 1, data["focus"], 0).astype(np.int32)
    area = rf.focus_area(data)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out,
        slide_ids=np.asarray(data["slides"]["slide_id"].tolist()),
        slide=data["slide"].astype(np.int64),
        key=data["key"],
        y=data["y"],
        cls=data["cls"],
        focus=focus,
        area_mm2=area,
        bin=ix["bin"],
        small_bins=np.asarray(ix["small_bins"]),
        large_bin=np.int64(ix["large_bin"]),
        xy=rf.centroids(config, data),
    )
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
