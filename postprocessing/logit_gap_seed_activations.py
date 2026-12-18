r"""Re-extracted test activations h of the other two training seeds (for postprocessing.logit_gap_seeds).

The h of the recurrence analysis (xai.seeds.cross_model_seed1) were not kept. They are extracted again here, test nuclei
only, with the same pipeline: `xai.seeds.cross_model_prepare` (identical model/data/trainer configs, the
single checkpoint, the analysed model's slide table and index), then the activations callback
(`+experiment/modeling/prediction=nuclei_level/radboud_activations`). A forward pass, no training.

Before use, the re-extraction is checked against the logged recurrence analysis (run fa32960b,
tab:res-model-seeds): the Pearson correlation over all test nuclei between the analysed SAE's
activation of A and B (stored codes) and that of its partner in the other model's SAE seed 1
(encoded from the re-extracted h) must reproduce the logged r.

    python -m postprocessing.logit_gap_seed_activations ['stages=[prepare,extract,verify]']
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import hydra
import mlflow
import numpy as np
import pandas as pd
import torch
from omegaconf import DictConfig, OmegaConf
from rationai.mlkit import with_cli_args

from nuclei_graph.xai.sae import encode, load_autoencoder
from postprocessing.logit_gap_seeds import fetch
from xai.common import concept_letters
from xai.seeds.cross_model_prepare import prepare as prepare_model


REPO = Path(__file__).parents[1]


def prepare(c: DictConfig, model: DictConfig) -> None:
    out = Path(c.seeds.other_root) / model.run
    if not (out / "source.json").exists():
        prepare_model(
            model.run, Path(c.gap.xai_dir), out, list(c.seeds.checked_sections)
        )
    # test nuclei only: the callback sizes its arrays per split from slides.parquet
    for name in ("slides.parquet", "slides_predict.parquet"):
        df = pd.read_parquet(out / name)
        if (df["split"] != "test").any():
            df.to_parquet(out / name.replace(".parquet", "_all.parquet"), index=False)
            df[df["split"] == "test"].to_parquet(out / name, index=False)
    print(json.loads((out / "source.json").read_text()))


def extract(c: DictConfig, model: DictConfig) -> None:
    run = model.run
    out = Path(c.seeds.other_root) / run
    source = json.loads((out / "source.json").read_text())
    cmd = [
        sys.executable,
        "-m",
        "nuclei_graph",
        "~experiment/modeling/training",
        "+experiment/modeling/prediction=nuclei_level/radboud_activations",
        f"checkpoint='{source['checkpoint']}'",
        f"mlflow_parent_run_id={c.gap.logged_run}",
        f"xai_out_dir={out}",
        f"data.metadata.predict={out / 'slides_predict.parquet'}",
        f"metadata.run_name='Re-extracted test activations {run[:8]} (logit-gap seeds, POST HOC)'",
    ]
    subprocess.run(cmd, cwd=REPO, check=True)


def verify(c: DictConfig, m: DictConfig) -> None:
    out = Path(c.seeds.other_root) / m.run
    s = c.seeds
    cache = Path(str(s.cache_dir))
    match = pd.read_csv(fetch(str(s.matching_run), str(s.matching_artifact), cache))
    match = match[match.model == m.name].set_index("letter")
    sae_path = cache / m.name / "sae" / s.sae_file
    if not sae_path.exists():
        mlflow.artifacts.download_artifacts(
            run_id=str(m.sae_run),
            artifact_path=f"sae/{s.sae_file}",
            dst_path=str(cache / m.name),
        )
    sae, meta = load_autoencoder(str(sae_path))
    assert (meta["k"], meta["seed"]) == (16, 1), meta
    torch.set_float32_matmul_precision(str(c.gap.matmul_precision))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    sae = sae.to(device).eval()
    h = np.load(out / "activations" / "test" / "h.npy", mmap_mode="r")
    ref = np.load(str(c.gap.codes), mmap_mode="r")
    assert len(h) == len(ref)
    idx = {letter: j for j, letter in concept_letters(str(c.gap.deck_key))}
    pairs = {L: (idx[L], int(match.loc[L, "partner"])) for L in ("A", "B")}
    acc = {L: np.zeros(5) for L in pairs}  # n, Σx, Σy, Σxx, Σyy ... and Σxy below
    sxy = dict.fromkeys(pairs, 0.0)
    batch = int(c.gap.encode_batch)
    with torch.no_grad():
        for i in range(0, len(h), batch):
            k_new = encode(
                sae, np.asarray(h[i : i + batch]), batch_size=batch, device=device
            ).numpy()
            k_ref = np.asarray(ref[i : i + batch])
            for L, (jr, jn) in pairs.items():
                x, y = k_ref[:, jr].astype(np.float64), k_new[:, jn].astype(np.float64)
                acc[L] += [len(x), x.sum(), y.sum(), (x * x).sum(), (y * y).sum()]
                sxy[L] += float((x * y).sum())
    result = {}
    for L in pairs:
        n, sx, sy, sxx, syy = acc[L]
        r = (sxy[L] - sx * sy / n) / np.sqrt((sxx - sx * sx / n) * (syy - sy * sy / n))
        logged = float(match.loc[L, "r"])
        result[L] = {
            "partner": pairs[L][1],
            "r_reextracted": float(r),
            "r_logged": logged,
            "abs_diff": abs(float(r) - logged),
        }
    summary = json.loads((out / "activations" / "activations_summary.json").read_text())
    report = {
        "model": m.name,
        "correlations": result,
        "activations_summary": summary,
        "tolerance": s.max_r_difference,
    }
    (out / "verify.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    assert all(v["abs_diff"] < s.max_r_difference for v in result.values()), (
        "re-extracted h do not reproduce the logged r"
    )


STAGES = {"prepare": prepare, "extract": extract, "verify": verify}


@with_cli_args(["+postprocessing=logit_gap_seed_activations"])
@hydra.main(config_path="../configs", config_name="postprocessing", version_base=None)
def main(config: DictConfig) -> None:
    OmegaConf.resolve(config)
    os.environ["MLFLOW_TRACKING_URI"] = config.mlflow_tracking_uri  # also for `extract`
    mlflow.set_tracking_uri(config.mlflow_tracking_uri)
    for model in config.seeds.models:
        if model.role != "other":
            continue
        for stage in config.stages:
            print(f"== {model.name} {stage}")
            STAGES[stage](config, model)


if __name__ == "__main__":
    main()
