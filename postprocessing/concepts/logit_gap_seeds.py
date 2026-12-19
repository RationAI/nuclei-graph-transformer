r"""C1 of the logit-gap analysis for the three training seeds of the thesis model (POST HOC, exploratory).

Same nuclei, foci, strata (all carcinoma, Gleason pattern 3 and 4) and slide resamples as
postprocessing.concepts.logit_gap_concepts C1. Each model with its own SAE (k = 16, L1, SAE seed 1, λ = 3: the
autoencoders of the recurrence analysis, tab:res-model-seeds). Only the analysed model has an NNLS
refit, so all three seeds use the L1 magnitudes κ (the analysed model's stored codes; the other
models' codes encoded from their stored test h with their SAE, as the stored codes were).

Terms: analysed model — A-H individually, the eight unstable concepts pooled, the residual. Other
models — their concepts mapped to A-H by the matching of the recurrence analysis (run fa32960b;
recurs: κ correlation ≥ 0.7 and the same sign of wᵀu): G, B, A, E, D individually; every other
concept pooled as "unmatched"; the residual. Output: each seed's full decomposition. Only the small- and large-focus nuclei are read.
"""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import hydra
import numpy as np
import pandas as pd
import torch
from mlflow.artifacts import download_artifacts
from mlflow.tracking import MlflowClient
from numpy.typing import NDArray
from omegaconf import DictConfig
from rationai.mlkit import autolog, with_cli_args
from rationai.mlkit.lightning.loggers import MLFlowLogger

import postprocessing.comparisons.disagreement_groups as dg
import postprocessing.concepts.logit_gap_concepts as lg
from nuclei_graph.mlflow_utils import tag_parent_run
from nuclei_graph.xai.metrics import LinearHead, baseline, concept_logit_weights
from nuclei_graph.xai.sae import encode, load_autoencoder
from postprocessing.common import code_commit
from postprocessing.foci.foci_radboud import preflight


CODE = (
    "postprocessing/concepts/logit_gap_seeds.py",
    "configs/postprocessing/concepts/logit_gap_seeds.yaml",
    *lg.CODE,
)
UNMATCHED = "unmatched"


def child_run(experiment_id: str, parent: str, name: str) -> str:
    runs = MlflowClient().search_runs(
        [experiment_id],
        f"tags.mlflow.parentRunId = '{parent}' and attributes.run_name = '{name}'",
    )
    assert len(runs) == 1, (parent, name, len(runs))
    return runs[0].info.run_id


def check_same_rows(config: DictConfig, xai_dir: Path) -> None:
    """The other model's test index equals the analysed model's, row by row (batched)."""
    import pyarrow.parquet as pq

    a = pq.ParquetFile(Path(str(config.gap.activations)) / "test" / "index.parquet")
    b = pq.ParquetFile(xai_dir / "activations" / "test" / "index.parquet")
    assert a.metadata.num_rows == b.metadata.num_rows
    cols = ["slide_id", "nucleus_id"]
    for x, y in zip(
        a.iter_batches(500_000, columns=cols),
        b.iter_batches(500_000, columns=cols),
        strict=True,
    ):
        assert x.equals(y), f"{xai_dir}: test index differs from the analysed model's"


def model_terms(
    config: DictConfig, model: DictConfig, base: dict, src: NDArray
) -> tuple:
    """(z, z_hat, terms, term_names, active, negative, positive, info) on the kept nuclei."""
    s = config.seeds
    if model.role == "analysed":
        names = [*config.gap.concepts, lg.UNSTABLE, lg.RESID]
        return (
            base["z"],
            base["z_hat"],
            base["terms"],
            names,
            base["active"],
            list(config.gap.negative),
            list(config.gap.positive),
            {"codes": "stored codes (L1)", "terms": "A-H, unstable (8), residual"},
        )
    sae_path = download_artifacts(
        run_id=model.sae_run, artifact_path=f"sae/{s.sae_file}"
    )
    head_path = download_artifacts(
        run_id=child_run(
            config.mlflow_public_experiment_id,
            str(model.run),
            "Radboud: XAI Activations",
        ),
        artifact_path="activations/head.npz",
    )
    xai_dir = Path(str(s.other_root)) / str(model.run)
    h_file = xai_dir / "activations" / "test" / "h.npy"
    if not h_file.exists():
        raise FileNotFoundError(
            f"{h_file} is not on this machine: the test activations h of model {model.name} are "
            "needed (seeds.other_root)"
        )
    check_same_rows(config, xai_dir)
    sae, meta = load_autoencoder(str(sae_path))
    assert (meta["k"], meta["seed"]) == (16, 1), meta
    head = LinearHead.from_npz(str(head_path))
    wu = concept_logit_weights(sae.decoder_weight.detach().double().numpy(), head)
    b0 = baseline(sae.decoder_bias.detach().double().numpy(), head)
    h = lg.take(np.load(h_file, mmap_mode="r"), src)
    z = head(h.astype(np.float64))
    torch.set_float32_matmul_precision(str(config.gap.matmul_precision))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    with torch.no_grad():
        kappa = encode(
            sae.to(device).eval(),
            h,
            batch_size=int(config.gap.encode_batch),
            device=device,
        ).numpy()
    del h
    phi = kappa.astype(np.float64) * wu

    m = pd.read_csv(download_artifacts(s.matching_uri))
    m = m[(m.model == model.name) & m.matched.astype(bool)]
    letter_of = {int(r.partner): str(r.letter) for r in m.itertuples()}
    recurring = [c for c in s.recurring if c in letter_of.values()]
    assert recurring == list(s.recurring), (model.name, sorted(letter_of.values()))
    for j, c in letter_of.items():  # the sign of wᵀu of each match equals A-H's
        assert (wu[j] > 0) == (c in config.gap.positive), (model.name, c, wu[j])
    idx = {c: j for j, c in letter_of.items()}
    cols = [idx[c] for c in recurring]
    rest = [j for j in range(16) if j not in cols]
    z_hat = b0 + phi.sum(1)
    terms = np.column_stack([phi[:, cols], phi[:, rest].sum(1), z - z_hat])
    assert float(np.abs(b0 + terms.sum(1) - z).max()) < 1e-9
    names = [*recurring, UNMATCHED, lg.RESID]
    info = {
        "codes": f"encoded from h ({device}, matmul precision {config.gap.matmul_precision})",
        "sae_training_run": str(model.sae_run),
        "partners": {c: int(j) for c, j in idx.items()},
        "unmatched_latents": rest,
        "b0": b0,
    }
    return (
        z,
        z_hat,
        terms,
        names,
        kappa[:, cols] > 0,
        [c for c in recurring if c in config.gap.negative],
        [c for c in recurring if c in config.gap.positive],
        info,
    )


def compute(config: DictConfig, out: Path) -> None:
    s = config.seeds
    keep = lg.c1_rows(config)
    base = lg.load_data(config, "l1", keep=keep)
    order = np.load(lg.out_dir(config, "cache") / "xai_order.npy")
    src = order[np.flatnonzero(keep)]
    boot = dg.Bootstrap(config, base["slide"], base["n_slides"])
    sums = lg.Sums(boot, base["slide"], base["n_slides"])
    gaps, acts, infos = [], [], {}
    for model in s.models:
        z, z_hat, terms, names, active, neg, pos, info = model_terms(
            config, model, base, src
        )
        d = {
            **base,
            "z": z,
            "z_hat": z_hat,
            "terms": terms,
            "term_names": names,
            "active": active,
        }
        lg.NEG, lg.POS = neg, pos
        gap, act, strata, _ = lg.c1(config, d, sums, boot)
        gaps.append(gap.assign(model=model.name, role=model.role))
        acts.append(act.assign(model=model.name, role=model.role))
        infos[model.name] = {**info, "strata": strata}
        print(f"{model.name}: done", flush=True)
    pd.concat(gaps).to_csv(out / "c1_seeds_gap_decomposition.csv", index=False)
    pd.concat(acts).to_csv(out / "c1_seeds_concept_activity.csv", index=False)
    (out / "checks_seeds.json").write_text(json.dumps(infos, indent=2, default=float))
    preflight(out, {m.sae_run for m in s.models if m.get("sae_run")})


@with_cli_args(["+postprocessing=concepts/logit_gap_seeds"])
@hydra.main(
    config_path="../../configs", config_name="postprocessing", version_base=None
)
@autolog
def main(config: DictConfig, logger: MLFlowLogger) -> None:
    tag_parent_run(logger.run_id, config.gap.logged_run)
    logger.experiment.set_tag(logger.run_id, "code_commit", code_commit(*CODE))
    with TemporaryDirectory() as tmp:
        compute(config, Path(tmp))
        logger.log_artifacts(tmp)


if __name__ == "__main__":
    main()
