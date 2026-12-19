# ruff: noqa: RUF002  (mathematical symbols in text are intended)
"""Net disagreement between configurations per concept and compartment (PANDA Radboud test).

Same inputs and sets as `postprocessing.comparisons.disagreement_analysis`, at its common threshold. For a pair
(X, Y), a group g and a true class c:

    Δ = (n(X > Y, g, c) − n(Y > X, g, c)) / n(g, c),

i.e. the difference in recall (carcinoma) or specificity (benign), with percentile intervals over
the shared slide resamples. Logs `net.csv`; `mlflow_run_id` adds it to an existing run.

    python -m postprocessing.comparisons.disagreement_net
"""

from pathlib import Path
from tempfile import TemporaryDirectory

import hydra
import numpy as np
import pandas as pd
from mlflow.artifacts import download_artifacts
from omegaconf import DictConfig
from rationai.mlkit import autolog, with_cli_args
from rationai.mlkit.lightning.loggers import MLFlowLogger

from postprocessing.common import code_commit
from postprocessing.comparisons.bootstrap_sources import bootstrap_p
from postprocessing.comparisons.disagreement_analysis import load_inputs


CLASSES = (("carcinoma", 1), ("benign", 0))
SOURCES = (
    "postprocessing/comparisons/disagreement_net.py",
    "postprocessing/comparisons/disagreement_analysis.py",
    "configs/postprocessing/comparisons/disagreement_analysis.yaml",
)


def cells(data: dict) -> list[tuple[str, str, np.ndarray]]:
    """(column, class, mask) in table order."""
    y, group, epi = data["y"], data["group"], data["epithelial"]
    out = []
    for g, name in enumerate(data["group_names"]):
        for cname, cval in CLASSES:
            out.append((name, cname, (group == g) & (y == cval)))
    out.append(("benign epithelial", "benign", (y == 0) & epi))
    out.append(("benign non-epithelial", "benign", (y == 0) & ~epi))
    for cname, cval in CLASSES:
        out.append(("all", cname, y == cval))
    return out


def net_table(config: DictConfig, data: dict) -> pd.DataFrame:
    t = float(config.threshold)
    y, slide = data["y"], data["slide"]
    n_slides = len(data["slide_ids"])
    w = np.load(download_artifacts(config.resamples))["multiplicities"].astype(
        np.float64
    )
    pct = (1 - config.bootstrap.ci_level) / 2 * 100
    cell_list = cells(data)
    rows = []
    for pair in config.pairs:
        px, py = data["p_mean"][pair.x], data["p_mean"][pair.y]
        cx, cy = (px >= t) == (y == 1), (py >= t) == (y == 1)
        x_wins, y_wins = cx & ~cy, cy & ~cx
        for col, cname, mask in cell_list:
            per = np.stack(
                [
                    np.bincount(slide[mask & m], minlength=n_slides).astype(np.float64)
                    for m in (x_wins, y_wins, np.ones_like(mask))
                ],
                axis=1,
            )  # slides x (X>Y, Y>X, n)
            nx, ny, n = per.sum(0)
            rep = w @ per
            with np.errstate(invalid="ignore", divide="ignore"):
                reps = 100 * (rep[:, 0] - rep[:, 1]) / rep[:, 2]
            ok = np.isfinite(reps)
            lo, hi = np.percentile(reps[ok], [pct, 100 - pct])
            rows.append(
                {
                    "pair": pair.name,
                    "question": pair.question,
                    "x": pair.x_short,
                    "y": pair.y_short,
                    "column": col,
                    "true_class": cname,
                    "metric": "recall" if cname == "carcinoma" else "specificity",
                    "n": int(n),
                    "n_x_better": int(nx),
                    "n_y_better": int(ny),
                    "delta_pp": 100 * (nx - ny) / n,
                    "ci_lo": float(lo),
                    "ci_hi": float(hi),
                    "p": bootstrap_p(reps[ok]),
                    "resamples_undefined": int((~ok).sum()),
                }
            )
    return pd.DataFrame(rows)


@with_cli_args(["+postprocessing=comparisons/disagreement_analysis"])
@hydra.main(
    config_path="../../configs", config_name="postprocessing", version_base=None
)
@autolog
def main(config: DictConfig, logger: MLFlowLogger) -> None:
    logger.experiment.set_tag(logger.run_id, "net_commit", code_commit(*SOURCES))
    with TemporaryDirectory() as tmp:
        table = net_table(config, load_inputs(config))
        table.to_csv(Path(tmp, "net.csv"), index=False)
        logger.log_artifacts(tmp)


if __name__ == "__main__":
    main()
