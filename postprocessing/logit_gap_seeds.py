# ruff: noqa: RUF001  (mathematical symbols in text are intended)
r"""C1 of the logit-gap analysis for the three training seeds of the thesis model (POST HOC, exploratory).

Same nuclei, foci, strata (all carcinoma, Gleason pattern 3 and 4) and slide resamples as
postprocessing.logit_gap_concepts C1. Each model with its own SAE (k = 16, L1, SAE seed 1, λ = 3: the
autoencoders of the recurrence analysis, tab:res-model-seeds). Only the analysed model has an NNLS
refit, so all three seeds use the L1 magnitudes κ (the analysed model's stored codes; the other
models' codes encoded from their stored test h with their SAE, as the stored codes were).

Terms: analysed model — A-H individually, the eight unstable concepts pooled, the residual. Other
models — their concepts mapped to A-H by the matching of the recurrence analysis (run fa32960b;
recurs: κ correlation ≥ 0.7 and the same sign of wᵀu): G, B, A, E, D individually; every other
concept pooled as "unmatched"; the residual. Output: the A and B shares of the gap per seed side by
side, and each seed's full decomposition. Only the small- and large-focus nuclei are read.
"""

import json
from pathlib import Path

import hydra
import mlflow
import numpy as np
import pandas as pd
import torch
from mlflow.tracking import MlflowClient
from numpy.typing import NDArray
from omegaconf import DictConfig, OmegaConf
from rationai.mlkit import with_cli_args

import postprocessing.disagreement_groups as dg
import postprocessing.logit_gap_concepts as lg
from nuclei_graph.xai.metrics import LinearHead, baseline, concept_logit_weights
from nuclei_graph.xai.sae import encode, load_autoencoder
from postprocessing.foci_radboud import HEX32
from postprocessing.tile.bootstrap_pixel_vs_nuclei import git_info


REPO = Path(__file__).parents[1]
CODE = (
    "postprocessing/logit_gap_seeds.py",
    "configs/postprocessing/logit_gap_seeds.yaml",
    *lg.CODE,
)
UNMATCHED = "unmatched"


def fetch(run: str, artifact: str, dst: Path) -> Path:
    path = dst / artifact
    if not path.exists():
        mlflow.artifacts.download_artifacts(
            run_id=run, artifact_path=artifact, dst_path=str(dst)
        )
    return path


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
    cache = Path(str(s.cache_dir)) / model.name
    sae_path = fetch(str(model.sae_run), f"sae/{s.sae_file}", cache)
    head_path = fetch(
        child_run(
            config.mlflow_public_experiment_id,
            str(model.run),
            "Radboud: XAI Activations",
        ),
        "activations/head.npz",
        cache,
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

    m = pd.read_csv(
        fetch(str(s.matching_run), str(s.matching_artifact), Path(str(s.cache_dir)))
    )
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


def run(config: DictConfig) -> None:
    s = config.seeds
    out = Path(str(s.out_dir))
    out.mkdir(parents=True, exist_ok=True)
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
    gap, act = pd.concat(gaps), pd.concat(acts)
    gap.to_csv(out / "c1_seeds_gap_decomposition.csv", index=False)
    act.to_csv(out / "c1_seeds_concept_activity.csv", index=False)
    side = (
        gap[gap.term.isin(["A", "B"])]
        .assign(
            value=lambda x: [
                f"{r.diff_small_minus_large:+.3f} [{r.ci_lo:.3f}, {r.ci_hi:.3f}] ({r.share_of_gap_pct:.0f}%)"
                for r in x.itertuples()
            ]
        )
        .pivot_table(
            index=["stratum", "term"], columns="model", values="value", aggfunc="first"
        )
        .reset_index()
    )
    side = side[["stratum", "term", *[m.name for m in s.models]]]
    side.to_csv(out / "c1_seeds_A_B_side_by_side.csv", index=False)
    git = git_info(*CODE)
    (out / "checks_seeds.json").write_text(
        json.dumps({"models": infos, "git": git}, indent=2, default=float)
    )
    L = [
        "# Seed replication of C1 — POST HOC, EXPLORATORY",
        "",
        (
            "C1 (mean z(small) − mean z(large); small = binned foci < 0.003 mm², large = the 1–3 mm² "
            "bin) for the three training seeds of the thesis model, each with its own SAE (k = 16, L1, "
            "SAE seed 1, λ = 3). Only the analysed model has an NNLS refit, so all three use the L1 "
            "magnitudes (for the analysed model these are the L1 sensitivity numbers, not the refit "
            "primary). Concepts of the other two models are mapped to A–H by the matching of the "
            f"recurrence analysis (tab:res-model-seeds, run {s.matching_run}): G, B, A, E and D recur "
            "in both; all other concepts of those models (including the best partners of H, F and C, "
            "which are not recurring across model seeds) are pooled as 'unmatched'. Same nuclei, "
            "strata and slide resamples (seed 20261108, B = 2,000); 95% percentile intervals. "
            f"Code commit: {git.get('code_commit', '')}."
        ),
        "",
        "Shares of A and B in the gap (difference small − large [95% CI] (share of the gap)):",
        "",
        lg.md(side),
        "",
    ]
    for model in s.models:
        sub = gap[gap.model == model.name]
        for name in sub.stratum.unique():
            t = sub[sub.stratum == name]
            L += [
                f"**{model.name} ({model.role}) — {name}**",
                "",
                lg.md(
                    pd.DataFrame(
                        {
                            "term": t.term,
                            "small − large [95% CI]": [
                                lg.fi(r.diff_small_minus_large, r.ci_lo, r.ci_hi)
                                for r in t.itertuples()
                            ],
                            "share of gap": t.share_of_gap_pct.map(
                                lambda v: f"{v:.0f}%"
                            ),
                        }
                    )
                ),
                "",
            ]
    text = "\n".join(L)
    (out / "report_seeds.md").write_text(text)
    allowed = (
        {str(m.run) for m in s.models}
        | {str(s.matching_run)}
        | {str(m.sae_run) for m in s.models if m.get("sae_run")}
    )
    for p in out.rglob("*"):
        if p.suffix in {".csv", ".json", ".md"}:
            assert not set(HEX32.findall(p.read_text())) - allowed, p
    print(text)
    if bool(s.log_mlflow) and bool(config.gap.get("log_mlflow", True)):
        client = MlflowClient()
        run_id = str(config.gap.logged_run)
        client.log_artifacts(run_id, str(out), "seeds")
        for p in CODE[:2]:
            client.log_artifact(run_id, str(REPO / p), "seeds/code")
        client.set_tag(run_id, "seeds_code_commit", git.get("code_commit", ""))
        print(f"logged to MLflow run {run_id} under seeds/")


@with_cli_args(["+postprocessing=logit_gap_seeds"])
@hydra.main(config_path="../configs", config_name="postprocessing", version_base=None)
def main(config: DictConfig) -> None:
    OmegaConf.resolve(config)
    mlflow.set_tracking_uri(config.mlflow_tracking_uri)
    run(config)


if __name__ == "__main__":
    main()
