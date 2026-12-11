"""Redraw the context-transplant figures from the logged tables (no recomputation).

Figure fixes of 2026-12-11: American spelling ("tumor"), the k-NN model labelled
"k-NN (no positions)", the unmodified-pieces line drawn above S2. Inputs: the transplant run's
results (scores.csv, o3_dose_response.csv, checks.json examples) and stored example crops, and the
addendum's results (seams_radial_profile.csv, seams_inner_gap.csv, sham_dose_response_pooled.csv)
with its per-unit sham table (cache).
"""

import json

import pandas as pd
from omegaconf import DictConfig

import postprocessing.context_transplant as ct_mod


def stage_figures(config: DictConfig) -> None:
    import postprocessing.context_transplant_seams as cs
    from visualization.context_transplant_figure import (
        examples_figure,
        main_figure,
        o3_figure,
    )
    from visualization.context_transplant_seams_figure import (
        dose_response_figure,
        profile_figure,
    )

    style = str(config.ct.style_dir)
    th = ct_mod.thresholds(config)["mean"]["main"]
    mres, sres = cs.main_dir(config, "results"), cs.seams_dir(config, "results")

    main_figure(style, pd.read_csv(mres / "scores.csv"), th, mres / "context_transplant.pdf")

    o3 = pd.read_csv(mres / "o3_dose_response.csv")
    labels = o3.loc[o3["class"] == "carcinoma", "local_share_200um"].tolist()
    o3_figure(style, o3, mres / "context_transplant_o3.pdf", labels)

    chosen = json.loads((mres / "checks.json").read_text())["examples"]
    pred = cs.main_dir(config, "predictions")
    ex = pd.concat([pd.read_parquet(f) for f in sorted(pred.glob("examples_*.parquet"))])
    examples = {
        cond: v | {"nuclei": ex[ex["crop_id"] == v["crop_id"]]} for cond, v in chosen.items()
    }
    assert all(len(v["nuclei"]) for v in examples.values())
    examples_figure(config, examples, th, mres / "context_transplant_examples.pdf")

    profile_figure(
        style,
        pd.read_csv(sres / "seams_radial_profile.csv"),
        [float(r) for r in config.seams.figure_radii_um],
        pd.read_csv(sres / "seams_inner_gap.csv"),
        sres / "context_transplant_seams_density.pdf",
    )
    dose_response_figure(
        style,
        pd.read_parquet(cs.seams_dir(config, "cache") / "sham_units.parquet"),
        pd.read_csv(sres / "sham_dose_response_pooled.csv"),
        [200.0, 450.0],
        sres / "context_transplant_dose_response.pdf",
    )
