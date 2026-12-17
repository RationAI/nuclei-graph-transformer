# ruff: noqa: RUF001, RUF002  (Greek letters / dashes in report text are intended)
"""Check: the MMCI carcinoma test slides that the slide-label nuclei model misses.

Checks the thesis numbers: the seven carcinoma slides missed by all three seeds have 1.7–6.3 %
carcinoma nuclei; Spearman ρ(slide score, carcinoma share) = 0.85 over the 37 carcinoma slides;
slide AUROC 0.78 for the slides with < 5 % carcinoma nuclei against the benign slides. Missed =
slide score below the seed's validation threshold. Nucleus labels as the nucleus-level evaluation
(Another pathology and Exclude ignored). Recomputed independently of run cd46b68f, then checked
against it and against the nucleus-level evaluation.

Writes `mmci_missed_slides.csv` (S1–S37 by carcinoma share), `note.md`, `checks.json` and
`private_slide_key.csv` (S-number -> slide id, never logged or copied) to `out_dir`.
"""

import json
import tempfile
from pathlib import Path

import hydra
import mlflow
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from mlflow.artifacts import download_artifacts
from mlflow.tracking import MlflowClient
from omegaconf import DictConfig, OmegaConf
from rationai.mlkit import with_cli_args
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score


SEEDS = (1, 2, 3)


def read_predictions(
    client: MlflowClient, run: str, slides: list[str], tmp: Path
) -> tuple[pd.Series, dict[str, pd.Index]]:
    """Slide score and nucleus ids per slide of one evaluation run."""
    (tmp / run).mkdir(parents=True, exist_ok=True)
    local = Path(client.download_artifacts(run, "predictions", str(tmp / run)))
    scores, ids = {}, {}
    for slide_id in slides:
        d = pq.read_table(
            local / f"{slide_id}.parquet", columns=["id", "graph_prediction"]
        ).to_pandas()
        g = d["graph_prediction"].unique()
        assert len(g) == 1, f"{run}: several slide scores on one slide"
        assert d["id"].is_unique, f"{run}: duplicate nucleus ids"
        scores[slide_id] = float(g[0])
        ids[slide_id] = pd.Index(d["id"])
    return pd.Series(scores), ids


def nucleus_counts(
    config: DictConfig, slide_id: str, carcinoma: bool, ids: pd.Index
) -> tuple[int, int, int]:
    """(labelled, carcinoma, ignored) nuclei of one slide."""
    f = Path(config.ignore_dir) / f"{slide_id}.parquet"
    ignored = pd.Index([])
    if f.exists():
        d = pd.read_parquet(f, columns=["id", "ignore_label"])
        ignored = pd.Index(d.loc[d["ignore_label"] == 1, "id"])
    assert ignored.isin(ids).all(), "ignored nuclei missing from the predictions"
    keep = ids[~ids.isin(ignored)]
    if not carcinoma:
        return len(keep), 0, len(ignored)
    label = config.label_column
    sup = pd.read_parquet(
        Path(config.supervision_dir) / f"{slide_id}.parquet", columns=["id", label]
    )
    assert set(sup[label].unique()) <= {0, 1}
    pos = pd.Index(sup.loc[sup[label] == 1, "id"])
    assert not pos.isin(ignored).any(), "an ignored nucleus is labelled 1"
    return len(keep), int(keep.isin(pos).sum()), len(ignored)


def slide_table(
    config: DictConfig, client: MlflowClient, tmp_parent: Path
) -> tuple[pd.DataFrame, list[float]]:
    """Per test slide (by slide id): labels, nucleus counts, carcinoma share, seed scores, misses."""
    meta = pd.read_parquet(download_artifacts(config.metadata_uri))
    meta = meta.sort_values("slide_id", ignore_index=True)
    slides = meta["slide_id"].tolist()
    y = meta["is_carcinoma"].to_numpy(bool)
    assert len(slides) == config.expected.slides
    assert y.sum() == config.expected.carcinoma_slides

    scores, thresholds, ids0 = [], [], None
    with tempfile.TemporaryDirectory(dir=tmp_parent) as tmp:
        for run in config.eval_runs:
            s, ids = read_predictions(client, run, slides, Path(tmp))
            if ids0 is None:
                ids0 = ids
            else:  # same nuclei in every seed
                assert all(
                    ids[k].sort_values().equals(ids0[k].sort_values()) for k in slides
                )
            scores.append(s.reindex(slides).to_numpy())
            metrics = client.get_run(run).data.metrics
            thresholds.append(float(metrics[config.threshold_metric]))
    assert ids0 is not None
    scores = np.stack(scores)  # (seed, slide)
    missed = (scores < np.array(thresholds)[:, None]) & y[None, :]

    counts = [
        nucleus_counts(config, s, bool(c), ids0[s])
        for s, c in zip(slides, y, strict=True)
    ]
    meta["labelled"], meta["carcinoma"], meta["ignored"] = map(
        list, zip(*counts, strict=True)
    )
    meta["share"] = meta["carcinoma"] / meta["labelled"]
    meta["n_predicted"] = [len(ids0[s]) for s in slides]
    for i in SEEDS:
        meta[f"score_seed_{i}"] = scores[i - 1]
        meta[f"missed_seed_{i}"] = missed[i - 1]
    meta["score_mean"] = scores.mean(0)
    meta["missed"] = missed.sum(0)
    return meta, thresholds


def cross_check(
    config: DictConfig, client: MlflowClient, meta: pd.DataFrame
) -> tuple[dict, dict, dict]:
    """Totals against the nucleus-level evaluation, slides against run cd46b68f."""
    ne = json.loads(Path(config.nucleus_eval_checks).read_text())["counts"]
    totals = {
        "labeled_nuclei": int(meta["labelled"].sum()),
        "positive_nuclei": int(meta["carcinoma"].sum()),
        "ignored_nuclei": int(meta["ignored"].sum()),
    }
    match = {k: v == ne[k] for k, v in totals.items()}
    assert all(match.values()), (totals, ne)
    assert (meta["n_predicted"] == meta["nuclei_count"].astype(int)).all()

    with tempfile.TemporaryDirectory() as tmp:
        path = client.download_artifacts(config.analysis_run, "slides_mmci.csv", tmp)
        ref = pd.read_csv(path)
    # cd46b68f names slides "<thesis patient> s<k>" in slide-id order within the patient
    mapping = pd.read_csv(config.patient_label_mapping, dtype=str)
    label_of = dict(zip(mapping["patient_id"], mapping["thesis_label"], strict=True))
    m = meta.assign(patient=meta["patient_id"].astype(str).map(label_of))
    m["ref_name"] = (
        m["patient"] + " s" + (m.groupby("patient").cumcount() + 1).astype(str)
    )
    j = m.merge(ref, left_on="ref_name", right_on="slide", validate="1:1")
    diff = {
        "labelled_nuclei": int((j["labelled"] != j["labelled_nuclei"]).sum()),
        "carcinoma_nuclei": int((j["carcinoma"] != j["carcinoma_nuclei"]).sum()),
        "score_seed_mean_max_abs": float(
            (j["score_mean"] - j["score_nuclei_model_seed_mean"]).abs().max()
        ),
    }
    assert len(j) == config.expected.slides
    assert diff["labelled_nuclei"] == 0 and diff["carcinoma_nuclei"] == 0
    assert diff["score_seed_mean_max_abs"] < 1e-6
    return totals, match, diff


def note(config: DictConfig, res: dict, totals: dict) -> str:
    a3 = res["missed_by_all_three"]
    auroc = res["auroc_small_vs_benign_per_seed"]
    return f"""# MMCI test: carcinoma slides missed by the slide-label nuclei model (check)

Evaluation runs {", ".join(r[:8] for r in config.eval_runs)}; thresholds (validation F1):
{", ".join(f"{t:.4f}" for t in res["thresholds"])}. Missed per seed: {res["missed_per_seed"]} of 37.

- Missed by all three seeds: **{a3["n"]}** slides ({", ".join(a3["slides"])}),
  carcinoma share **{100 * a3["share_min"]:.1f}–{100 * a3["share_max"]:.1f} %** (thesis: 7 slides, 1.7–6.3 %).
- Missed by at least one seed: {res["missed_by_at_least_one"]}.
- Spearman ρ (mean slide score vs carcinoma share, 37 slides): {res["spearman_rho_share_vs_mean_score"]:.3f}
  (p = {res["spearman_p"]:.1e}; thesis 0.85).
- Slide AUROC, {res["small_share_slides"]} carcinoma slides with < 5 % carcinoma nuclei vs {res["benign_slides"]} benign:
  {np.mean(auroc):.3f} (mean of seeds {", ".join(f"{a:.3f}" for a in auroc)};
  AUROC of the seed-mean score {res["auroc_small_vs_benign_of_mean_score"]:.3f}; thesis 0.78).

Counts reproduce the nucleus-level evaluation (labelled {totals["labeled_nuclei"]:,}, carcinoma
{totals["positive_nuclei"]:,}, ignored {totals["ignored_nuclei"]:,}) and run cd46b68f slide by slide.
"""


@with_cli_args(["+postprocessing=checks/mmci_missed_slides"])
@hydra.main(
    config_path="../../configs", config_name="postprocessing", version_base=None
)
def main(config: DictConfig) -> None:
    out = Path(config.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(config.mlflow_tracking_uri)
    client = MlflowClient()
    meta, thresholds = slide_table(config, client, out)
    totals, match, ref_diff = cross_check(config, client, meta)

    pos = meta[meta["is_carcinoma"]].sort_values(
        ["share", "slide_id"], ignore_index=True
    )
    pos["name"] = [f"S{i}" for i in range(1, len(pos) + 1)]
    neg = meta[~meta["is_carcinoma"]]
    all3 = pos[pos["missed"] == 3]
    rho = spearmanr(pos["share"], pos["score_mean"])
    small = pos[pos["share"] < config.small_share]
    y = np.r_[np.ones(len(small)), np.zeros(len(neg))].astype(bool)
    auroc = [
        float(roc_auc_score(y, np.r_[small[f"score_seed_{i}"], neg[f"score_seed_{i}"]]))
        for i in SEEDS
    ]
    res = {
        "thresholds": thresholds,
        "missed_per_seed": [int(meta[f"missed_seed_{i}"].sum()) for i in SEEDS],
        "missed_by_all_three": {
            "n": len(all3),
            "slides": all3["name"].tolist(),
            "share_min": float(all3["share"].min()),
            "share_max": float(all3["share"].max()),
        },
        "missed_by_at_least_one": int((pos["missed"] > 0).sum()),
        "spearman_rho_share_vs_mean_score": float(rho.statistic),
        "spearman_p": float(rho.pvalue),
        "small_share": config.small_share,
        "small_share_slides": len(small),
        "benign_slides": len(neg),
        "auroc_small_vs_benign_mean_of_seeds": float(np.mean(auroc)),
        "auroc_small_vs_benign_per_seed": auroc,
        "auroc_small_vs_benign_of_mean_score": float(
            roc_auc_score(y, np.r_[small["score_mean"], neg["score_mean"]])
        ),
        "checks": {
            "totals_vs_nucleus_level_evaluation": {"ours": totals, "match": match},
            "vs_analysis_run_cd46b68f": ref_diff,
        },
        "thesis": OmegaConf.to_container(config.thesis),
    }
    (out / "checks.json").write_text(json.dumps(res, indent=1))

    cols = ["name", "share", "carcinoma", "labelled", "ignored"]
    cols += [f"score_seed_{i}" for i in SEEDS] + ["score_mean"]
    cols += [f"missed_seed_{i}" for i in SEEDS] + ["missed"]
    pos[cols].to_csv(out / "mmci_missed_slides.csv", index=False)
    pos[["name", "slide_id"]].to_csv(out / "private_slide_key.csv", index=False)
    text = note(config, res, totals)
    (out / "note.md").write_text(text)
    print(text)
    print(f"outputs in {out}")


if __name__ == "__main__":
    main()
