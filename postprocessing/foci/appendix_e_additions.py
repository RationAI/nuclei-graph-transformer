"""Seed spread of the small-foci results (post hoc).

The test results of `postprocessing.foci_training.small_foci_radboud` in seed units, Δ / (√2 · SD).

    python -m postprocessing.foci.appendix_e_additions
"""

import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import hydra
import numpy as np
import pandas as pd
from mlflow.artifacts import download_artifacts
from omegaconf import DictConfig
from rationai.mlkit import autolog, with_cli_args
from rationai.mlkit.lightning.loggers import MLFlowLogger

import postprocessing.foci_training.small_foci_radboud as w1
from postprocessing.common import code_commit
from postprocessing.foci.foci_radboud import preflight


CODE = (
    "postprocessing/foci/appendix_e_additions.py",
    "configs/postprocessing/foci/appendix_e_additions.yaml",
    "postprocessing/foci_training/small_foci_radboud.py",
    "configs/postprocessing/foci_training/small_foci_radboud.yaml",
)


def logged(config: DictConfig, wave: str, name: str) -> pd.DataFrame:
    """A table of a test evaluation run."""
    uri = config.appendix_e[f"{wave}_test_uri"]
    return pd.read_csv(download_artifacts(f"{uri}/{name}"))


def seed_tables(
    config: DictConfig,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    ap = config.appendix_e
    metrics = list(ap.metrics)
    per_seed = {w: logged(config, w, "per_seed.csv") for w in ("wave1", "wave2")}
    comp = {w: logged(config, w, "bootstrap_vs_control.csv") for w in per_seed}
    main = per_seed["wave1"][per_seed["wave1"]["model"] == ap.spread_model]
    assert len(main) == 3
    sd = w1.seed_spread(per_seed["wave1"]).set_index("model").loc[ap.spread_model]
    stored = logged(config, "wave1", "seed_spread.csv").set_index("model")
    spread = pd.DataFrame(
        [
            {
                "metric": k,
                "description": ap.metrics[k],
                **{f"seed{i}": float(v) for i, v in enumerate(main[k])},
                "sd": float(sd[k]),
                "range": float(np.ptp(main[k])),
                "seed_unit": math.sqrt(2) * float(sd[k]),
            }
            for k in metrics
        ]
    )
    for k in metrics:
        assert abs(float(sd[k]) - float(stored.loc[ap.spread_model, k])) < 1e-9, k
    unit = spread.set_index("metric")["seed_unit"]

    rows = []
    for model, (label, wave) in ap.interventions.items():
        c = comp[wave]
        c = c[(c["model"] == model) & (c["reference"] == "control")].set_index("metric")
        for k in metrics:
            r = c.loc[k]
            d = float(r["difference"])
            rows.append(
                {
                    "model": model,
                    "label": label,
                    "test_run": wave,
                    "metric": k,
                    "difference": d,
                    "ci_lo": float(r["ci_lo"]),
                    "ci_hi": float(r["ci_hi"]),
                    "seed_units": d / unit[k],
                }
            )
    units = pd.DataFrame(rows)
    b1 = units[units["model"] == "b1_self_head"].set_index("metric")
    for k, (d, u) in ap.expected_b1.items():
        got = (f"{b1.loc[k, 'difference']:.3f}", f"{b1.loc[k, 'seed_units']:.1f}")
        assert got == (f"{d:.3f}", f"{u:.1f}"), f"B1 {k}: {got}"

    k = str(ap.epithelium_share)
    shares = []
    for model, wave, label in (
        ("control", "wave1", "Control"),
        *((m, w, lab) for m, (lab, w) in ap.interventions.items()),
    ):
        v = per_seed[wave].set_index("model").loc[model, k]
        shares.append({"model": model, "label": label, "test_run": wave, "share": v})
    shares = pd.DataFrame(shares)
    s = shares.set_index("model")["share"]
    for m, v in ap.expected_epithelium_share.items():
        assert abs(s[m] - v) <= 1e-3, f"epithelium share of {m}: {s[m]}"
    info = {
        "epithelium_share_main_seeds": [float(v) for v in main[k]],
        "epithelium_share_control_wave2": float(
            per_seed["wave2"].set_index("model").loc["control", k]
        ),
    }
    return spread, units, shares, info


@with_cli_args(["+postprocessing=foci/appendix_e_additions"])
@hydra.main(
    config_path="../../configs", config_name="postprocessing", version_base=None
)
@autolog
def main(config: DictConfig, logger: MLFlowLogger) -> None:
    logger.experiment.set_tag(logger.run_id, "code_commit", code_commit(*CODE))
    spread, units, shares, info = seed_tables(config)
    with TemporaryDirectory() as tmp:
        out = Path(tmp)
        for name, df in (
            ("seed_spread.csv", spread),
            ("seed_units.csv", units),
            ("epithelium_share.csv", shares),
        ):
            df.to_csv(out / name, index=False)
        (out / "checks.json").write_text(json.dumps(info, indent=1))
        preflight(out, set())
        logger.log_artifacts(tmp)


if __name__ == "__main__":
    main()
