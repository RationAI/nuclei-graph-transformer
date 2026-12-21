# ruff: noqa: N803  (W and R as in the transplant analysis)
"""Context transplants read by the burden-balanced heads (context paper).

The crops of `postprocessing.transplants.context_transplant` (small foci and size-matched tumour
pieces whose surroundings are replaced) are predicted again with the proposed model, and the
input of its classification head is also read by the stored linear heads of `balanced_head`.
Recall and median logit per condition and radius are those of the transplant analysis, per head,
each head at the threshold with the original head's validation false-positive rate over all
benign nuclei; intervals come from the same slide resamples, also for the differences to the
original head. A table without thresholds gives the AUROC of the target nuclei against the benign
nuclei next to them.

Stages: predict (GPU, per-nucleus logits on disk), analyze (tables to MLflow); h and probe keep
the representations of a few conditions and ask whether any linear readout of them separates the
target from the benign nuclei next to it.

    python -m postprocessing.context_paper.transplant_heads
"""

import json
from pathlib import Path

import hydra
import numpy as np
import pandas as pd
import torch
from numpy.typing import NDArray
from omegaconf import DictConfig
from rationai.mlkit import autolog, with_cli_args
from rationai.mlkit.lightning.loggers import MLFlowLogger

import postprocessing.foci.receptive_field_radboud as rf
import postprocessing.transplants.context_transplant as ct_mod
import postprocessing.transplants.context_transplant_analysis as cta
from postprocessing.common import results_folder
from postprocessing.context_paper.balanced_head import fit_linear
from postprocessing.context_paper.local_prior_posthoc import auroc
from postprocessing.privacy import check_private
from postprocessing.stats import percentile_interval


KEYS = ["crop_id", "gid", "src", "role"]
CONDITIONS = {"F": ("none", "T1", "S1"), "P": ("none", "T2", "S2")}
THRESHOLDS = ("youden", "m1", "all_benign")


def out_dir(config: DictConfig) -> Path:
    return ct_mod.run_dir(config, str(config.th.out))


def main_models(config: DictConfig) -> pd.DataFrame:
    models = ct_mod.model_table(config)
    main = models[models["configuration"] == "main"].reset_index(drop=True)
    assert set(main["commit"]) == {str(config.ct.commit)}
    return main


def heads_file(config: DictConfig, eval_run: str) -> Path:
    return Path(config.th.heads_dir) / f"{eval_run}.npz"


def probe_dir(config: DictConfig) -> Path:
    return ct_mod.run_dir(config, str(config.th.probe.out))


def probe_sets(config: DictConfig) -> list:
    """The (target, condition, R) sets whose representations are kept for the probes."""
    return list(config.th.probe.sets)


# --------------------------------------------------------------------------
# predict
# --------------------------------------------------------------------------


def stage_predict(config: DictConfig, store_h: bool = False) -> None:
    """Head logits of every crop; with `store_h`, the h of the probe's conditions instead."""
    ct = config.ct
    data, _ = rf.test_data(config)
    out = probe_dir(config) if store_h else out_dir(config)
    job = {
        "slides": ct_mod.slides_table(config, data),
        "arrays": str(ct_mod.arrays_dir(config)),
        "build_dir": str(ct_mod.run_dir(config, "build")),
        "build_shards": int(ct.shards_cpu),
        "runs": [
            {
                "checkpoint": r.checkpoint,
                "config": r.config,
                "name": r.name,
                "heads": str(heads_file(config, r.eval_run)),
            }
            for r in main_models(config).itertuples()
        ],
        "heads": [str(h) for h in config.th.heads],
        "feature_check": ct_mod.feature_check_file(config, data),
        "out_dir": str(out),
        **ct_mod.dataset_params(config),
    }
    if store_h:
        job["store_h"] = [
            [c.target, c.condition, float(c.R_um)] for c in probe_sets(config)
        ]
    secs = ct_mod.run_shards(
        config,
        str(ct.commit),
        job,
        "predict_h" if store_h else "predict_heads",
        int(ct.shards_gpu),
        worker="context_transplant_heads_at_commit",
    )
    (out / "timing.json").write_text(json.dumps({"predict_s": secs}))
    print(f"predict: {secs:.0f} s")


# --------------------------------------------------------------------------
# analyze
# --------------------------------------------------------------------------


def load_head_logits(config: DictConfig) -> pd.DataFrame:
    d = out_dir(config)
    z = pd.concat(
        [
            pd.read_parquet(d / f"heads_{j}.parquet")
            for j in range(int(config.ct.shards_cpu))
        ],
        ignore_index=True,
    )
    assert not z.duplicated(KEYS).any()
    return z


def head_thresholds(config: DictConfig, models: pd.DataFrame) -> pd.DataFrame:
    """The stored validation thresholds of every head, per seed."""
    rows = []
    for r in models.itertuples():
        with np.load(heads_file(config, r.eval_run)) as z:
            for i, name in enumerate(z["names"]):
                rows.append(
                    {
                        "head": str(name),
                        "seed": int(r.seed),
                        **{k: float(z[k][i]) for k in THRESHOLDS},
                    }
                )
    return pd.DataFrame(rows)


def checks_table(config: DictConfig, z: pd.DataFrame, names: list[str]) -> dict:
    """The new forward pass against the stored transplant logits and the model's own head."""
    stored = cta.load_logits(config, ct_mod.model_table(config))[KEYS + names]
    both = z[KEYS + names].merge(
        stored, on=KEYS, how="left", validate="1:1", suffixes=("", "_stored")
    )
    assert both[[f"{n}_stored" for n in names]].notna().all().all(), "stored logits"
    d = out_dir(config)
    worker = [
        json.loads((d / f"check_{j}.json").read_text())["class_head_max_abs_diff"]
        for j in range(int(config.ct.shards_cpu))
    ]
    out = {
        "nuclei_rows": len(z),
        "max_abs_dlogit_vs_stored_transplant_logits": {
            n: float((both[n] - both[f"{n}_stored"]).abs().max()) for n in names
        },
        "max_abs_dlogit_original_head_vs_model": {
            n: float((z[f"original@{n}"] - z[n]).abs().max()) for n in names
        },
        "max_abs_dlogit_class_head_on_captured_h": {
            n: float(max(w[n] for w in worker)) for n in names
        },
    }
    tol = float(config.th.identity_tolerance)
    worst = max(max(v.values()) for v in out.values() if isinstance(v, dict))
    assert worst <= tol, f"forward pass differs from the stored one: {out}"
    return out


def summaries(
    config: DictConfig, pt: pd.DataFrame, W: NDArray, variants: dict[str, float]
) -> tuple[pd.DataFrame, dict]:
    """Per head, target, condition and radius: the summaries of the transplant analysis."""
    level = float(config.rf.ci_level)
    radii = [float(r) for r in config.ct.radii_um]
    rows, summ = [], {}
    for head, t in variants.items():
        st = cta.target_stats(pt, head, t)
        for tgt, conds in CONDITIONS.items():
            for cond in conds:
                for R in [0.0] if cond == "none" else radii:
                    sel = (st["target"] == tgt) & (st["condition"] == cond)
                    if cond != "none":
                        sel &= st["R_um"] == R
                    s = cta.Summ(st[sel], W)
                    summ[(head, tgt, cond, R)] = s
                    row = cta.row_of(head, tgt, cond, R, s, level)
                    rows.append({"head": row.pop("model"), "threshold": t, **row})
    return pd.DataFrame(rows), summ


def content_effects(config: DictConfig, summ: dict, heads: list[str]) -> pd.DataFrame:
    """T1 - S1 and T2 - S2 per head and radius (paired changes against the unmodified crop)."""
    level = float(config.rf.ci_level)
    rows = []
    for head in heads:
        for R in [float(r) for r in config.ct.radii_um]:
            for tgt, a, b in (("F", "T1", "S1"), ("P", "T2", "S2")):
                sa, sb = summ[(head, tgt, a, R)], summ[(head, tgt, b, R)]
                e = {"head": head, "contrast": f"{a} - {b}", "R_um": R}
                e["drecall"] = sa.drec - sb.drec
                e["drecall_lo"], e["drecall_hi"] = percentile_interval(
                    sa.drec_b - sb.drec_b, level
                )
                e["dmedian_logit"] = sa.dmed - sb.dmed
                e["dmedian_logit_lo"], e["dmedian_logit_hi"] = percentile_interval(
                    sa.dmed_b - sb.dmed_b, level
                )
                rows.append(e)
    return pd.DataFrame(rows)


def head_differences(
    config: DictConfig, summ: dict, heads: list[str], base: str
) -> pd.DataFrame:
    """Recall, and its change under the transplant, of every head minus the base head's."""
    level = float(config.rf.ci_level)
    rows = []
    for (head, tgt, cond, R), s in summ.items():
        if head not in heads or head == base:
            continue
        s0 = summ[(base, tgt, cond, R)]
        d = {
            "head": head,
            "minus": base,
            "target": "small focus" if tgt == "F" else "tumour piece",
            "condition": cond,
            "R_um": R,
            "recall": s.rec,
            "recall_base": s0.rec,
            "recall_diff": s.rec - s0.rec,
        }
        d["recall_diff_lo"], d["recall_diff_hi"] = percentile_interval(
            s.rec_b - s0.rec_b, level
        )
        if cond != "none":  # the change against the unmodified crop: head minus base
            d["drecall_diff"] = s.drec - s0.drec
            d["drecall_diff_lo"], d["drecall_diff_hi"] = percentile_interval(
                s.drec_b - s0.drec_b, level
            )
        rows.append(d)
    return pd.DataFrame(rows)


def per_seed_table(
    z: pd.DataFrame, meta: pd.DataFrame, thr: pd.DataFrame, heads: list, names: list
) -> pd.DataFrame:
    """Recall per head and seed, each seed at its own threshold; no intervals."""
    t = z[z["role"] == 1].merge(
        meta[["crop_id", "target", "condition", "R_um"]], on="crop_id", validate="m:1"
    )
    by = [t["target"], t["condition"], t["R_um"]]
    own = thr.set_index(["head", "seed"])
    rows = []
    for head in heads:
        for seed, name in enumerate(names):
            for kind in THRESHOLDS:
                hit = t[f"{head}@{name}"] >= own.loc[(head, seed), kind]
                for (tgt, cond, R), v in hit.groupby(by).mean().items():
                    rows.append(
                        {
                            "head": head,
                            "seed": seed,
                            "threshold": kind,
                            "target": tgt,
                            "condition": cond,
                            "R_um": R,
                            "recall": float(v),
                        }
                    )
    return pd.DataFrame(rows)


def local_auroc(
    config: DictConfig, logits: pd.DataFrame, meta: pd.DataFrame, variants: list[str]
) -> pd.DataFrame:
    """AUROC of the target nuclei against the benign nuclei within `spill_um` of them, pooled.

    Needs no threshold: whether a head still ranks the focus or piece above the benign nuclei
    next to it (inserted donor nuclei, or host nuclei in the unmodified crop).
    """
    y = np.asarray(ct_mod.load_array(config, "y")[logits["gid"].to_numpy()])
    t = logits.assign(y=y).merge(
        meta[["crop_id", "target", "condition", "R_um"]], on="crop_id", validate="m:1"
    )
    rows = []
    for (tgt, cond, R), g in t.groupby(["target", "condition", "R_um"]):
        pos, neg = g[g["role"] == 1], g[(g["role"] > 1) & (g["y"] == 0)]
        for head in variants:
            zp, zn = pos[f"z_{head}"].to_numpy(), neg[f"z_{head}"].to_numpy()
            rows.append(
                {
                    "head": head,
                    "target": "small focus" if tgt == "F" else "tumour piece",
                    "condition": cond,
                    "R_um": R,
                    "target_nuclei": len(pos),
                    "benign_nuclei_near": len(neg),
                    "auroc": auroc(zp, zn),
                    "median_logit_target": float(np.median(zp)),
                    "median_logit_benign_near": float(np.median(zn)),
                }
            )
    return pd.DataFrame(rows)


def stage_analyze(config: DictConfig, out: Path) -> None:
    th = config.th
    heads = [str(h) for h in th.heads]
    data, ix = rf.test_data(config)
    W = rf.resample_weights(config, data, ix)
    models = main_models(config)
    names = list(models["name"])
    meta = cta.load_crops(config)
    z = load_head_logits(config)
    checks = checks_table(config, z, names)

    thr = head_thresholds(config, models)
    thr = thr[thr["head"].isin(heads)]
    thr.to_csv(out / "thresholds.csv", index=False)
    mean_thr = thr.groupby("head")[str(th.threshold)].mean()
    # seed-mean logits; "model" = the model's own head at the transplant analysis' thresholds
    logits = z[KEYS].copy()
    logits["z_model"] = z[names].to_numpy(np.float64).mean(1)
    for head in heads:
        cols = [f"{head}@{n}" for n in names]
        logits[f"z_{head}"] = z[cols].to_numpy(np.float64).mean(1)
    pt = cta.paired(logits, meta)
    variants = {"model": float(np.mean(rf.thresholds(config)))}
    variants |= {head: float(mean_thr[head]) for head in heads}
    checks["thresholds_seed_mean"] = variants
    checks["threshold_kind"] = str(th.threshold)

    scores, summ = summaries(config, pt, W, variants)
    effects = content_effects(config, summ, list(variants))
    diffs = head_differences(config, summ, heads, "original")
    scores.to_csv(out / "scores.csv", index=False)
    effects.to_csv(out / "content_effects.csv", index=False)
    diffs.to_csv(out / "head_differences.csv", index=False)
    near = local_auroc(config, logits, meta, list(variants))
    near.to_csv(out / "local_auroc.csv", index=False)
    per_seed_table(z, meta, thr, heads, names).to_csv(
        out / "scores_per_seed.csv", index=False
    )
    timing = out_dir(config) / "timing.json"
    checks["timing_s"] = json.loads(timing.read_text()) if timing.exists() else None
    (out / "checks.json").write_text(json.dumps(checks, indent=1))
    print(json.dumps(checks, indent=1))
    pd.set_option("display.width", 250)
    wide = scores[scores["R_um"].isin([0.0, max(float(r) for r in config.ct.radii_um)])]
    print(
        wide.pivot_table(
            index="head", columns=["target", "condition"], values="recall", sort=False
        )
        .round(3)
        .to_string()
    )
    print(effects[effects["R_um"] == effects["R_um"].max()].round(3).to_string())
    print(
        near[near["R_um"].isin(wide["R_um"].unique())]
        .pivot_table(
            index="head", columns=["target", "condition"], values="auroc", sort=False
        )
        .round(3)
        .to_string()
    )


# --------------------------------------------------------------------------
# probes on the representations of the transplanted crops
# --------------------------------------------------------------------------


def probe_data(config: DictConfig) -> tuple[pd.DataFrame, NDArray]:
    """The kept nuclei (targets and those within `spill_um`) with labels and folds, and their h."""
    pr = config.th.probe
    d = probe_dir(config)
    shards = range(int(config.ct.shards_cpu))
    rows = pd.concat(
        [pd.read_parquet(d / f"heads_{j}.parquet", columns=KEYS) for j in shards],
        ignore_index=True,
    )
    h = np.concatenate([np.load(d / f"h_{j}.npy") for j in shards])
    assert len(h) == len(rows), "h rows"
    meta = cta.load_crops(config)[["crop_id", "target", "condition", "R_um", "row"]]
    rows = rows.merge(meta, on="crop_id", validate="m:1")
    rows["y"] = np.asarray(ct_mod.load_array(config, "y")[rows["gid"].to_numpy()])
    folds = np.random.default_rng(int(pr.seed)).permutation(int(rows["row"].max()) + 1)
    rows["fold"] = folds[rows["row"].to_numpy()] % int(
        pr.folds
    )  # by the target's slide
    return rows, h


def fit_probe(x: torch.Tensor, pos: torch.Tensor, l2: float) -> tuple:
    """Class-balanced logistic probe on standardised h: (mean, SD, weights, bias)."""
    mu, sd = x.mean(0), x.std(0).clamp_min(1e-8)
    w = torch.where(pos, 0.5 / pos.sum(), 0.5 / (~pos).sum())
    beta, bias = fit_linear((x - mu) / sd, pos.double(), w, l2)
    return mu, sd, beta, bias


def out_of_fold_auroc(
    x: torch.Tensor,
    pos: NDArray,
    fold: NDArray,
    train: NDArray,
    test: NDArray,
    l2: float,
) -> float:
    """AUROC on rows `test` of probes fitted on rows `train` of the other folds' slides."""
    score = np.full(len(test), np.nan)
    for f in np.unique(fold):
        a, b = train[fold[train] != f], test[fold[test] == f]
        mu, sd, beta, bias = fit_probe(
            x[a], torch.as_tensor(pos[a], device=x.device), l2
        )
        score[fold[test] == f] = (((x[b] - mu) / sd) @ beta + bias).cpu().numpy()
    return auroc(score[pos[test]], score[~pos[test]])


def stage_probe(config: DictConfig, out: Path) -> None:
    """Whether a linear readout of h separates the target from the benign nuclei next to it.

    Per seed, probes are fitted on the slides of four folds and scored on the fifth, on the same
    set (cross-validated) or on another set (transfer; the same folds). The seam control asks
    for the piece against carcinoma donor nuclei instead: host against donor, the same class.
    """
    pr = config.th.probe
    rows, h = probe_data(config)
    key = lambda c: (str(c.target), str(c.condition), float(c.R_um))
    name = {"F": "small focus", "P": "tumour piece"}
    label = lambda k: f"{name[k[0]]} {k[1]} {k[2]:g}"
    in_set = lambda k: (
        (rows["target"] == k[0]) & (rows["condition"] == k[1]) & (rows["R_um"] == k[2])
    ).to_numpy()
    target = (rows["role"] == 1).to_numpy()
    benign, donor_carcinoma = (
        ((rows["role"] > 1) & (rows["y"] == 0)).to_numpy(),
        ((rows["role"] == 2) & (rows["y"] == 1)).to_numpy(),
    )
    sets = [key(c) for c in probe_sets(config)]
    tasks = [("cross-validated", k, k, benign) for k in sets]
    tasks += [("transfer", key(a), key(b), benign) for a, b in pr.transfer]
    tasks += [
        ("seam control: host against carcinoma donor", key(c), key(c), donor_carcinoma)
        for c in pr.seam
    ]
    fold = rows["fold"].to_numpy()
    per_seed = []
    for m in range(h.shape[1]):
        x = torch.as_tensor(
            h[:, m].astype(np.float32), device=str(config.inference.device)
        ).double()
        for kind, train, test, negatives in tasks:
            use = target | negatives
            itr, ite = (
                np.flatnonzero(in_set(train) & use),
                np.flatnonzero(in_set(test) & use),
            )
            per_seed.append(
                {
                    "seed": m,
                    "kind": kind,
                    "train": label(train),
                    "test": label(test),
                    "target_nuclei": int(target[ite].sum()),
                    "other_nuclei": int((~target[ite]).sum()),
                    "auroc": out_of_fold_auroc(x, target, fold, itr, ite, float(pr.l2)),
                }
            )
        del x
    per_seed = pd.DataFrame(per_seed)
    per_seed.to_csv(out / "probe_per_seed.csv", index=False)
    summary = (
        per_seed.groupby(["kind", "train", "test"], sort=False)
        .agg(
            auroc_mean=("auroc", "mean"),
            auroc_std=("auroc", "std"),
            target_nuclei=("target_nuclei", "first"),
            other_nuclei=("other_nuclei", "first"),
        )
        .reset_index()
    )
    summary.to_csv(out / "probe.csv", index=False)
    pd.set_option("display.width", 250)
    print(summary.round(4).to_string())


@with_cli_args(["+postprocessing=context_paper/transplant_heads"])
@hydra.main(
    config_path="../../configs", config_name="postprocessing", version_base=None
)
@autolog
def main(config: DictConfig, logger: MLFlowLogger) -> None:
    with results_folder(logger) as out:
        for stage in config.stages:
            print(f"== {stage}", flush=True)
            if stage in ("predict", "h"):
                stage_predict(config, store_h=stage == "h")
            else:
                {"analyze": stage_analyze, "probe": stage_probe}[stage](config, out)
        check_private(out, run_ids=ct_mod.run_ids(config))


if __name__ == "__main__":
    main()
