# ruff: noqa: RUF001, RUF002  (mathematical symbols in text are intended)
r"""Q4 sources: what each input source makes linearly decodable from the final representation h.

Models: the k-NN + RoVE models (k = 24) of tab:res-sources with position only, shape and texture
input, three seeds each (evaluation runs of q4_configurations). h = the output of `final_norm`
(256 dims, float16), extracted with each evaluation run's code and mask
(scripts/reporting/context_probes_extract.py --set sources; `check_sources.csv` compares the
re-predicted test probabilities with the stored ones). The analysed model of the concept analysis
(c8f26853) is shape seed 3: a reference row only, from its stored XAI h (as context_probes and
gleason_concepts); the source comparison uses shape seeds 1-2, because the concepts are defined on
the analysed model's h. Its re-extracted h is probed as well, as a check.

Nuclei: fitted on the fixed sample of 2,000,000 validation nuclei of tab:res-context-probes (seed
20261119, at most 1 % of it from any slide), evaluated on every test nucleus (14,730,504), except
H-OD (below). No network is trained.

Targets and probes (per model; a source's value is the mean over its seeds, with the SD):
1a epithelium vs stroma: nucleus class from the label mask by the vertex rule
   (`xai.epithelium_separation.split_classes`): epithelium = classes 2-5 (benign epithelium,
   Gleason 3-5), stroma = class 1; other nuclei (background, mixed) are left out. L2 logistic
   regression on standardised h with the protocol of 1b (`gleason_concepts.probe_splits` on this
   population and target); test AUROC.
1b Gleason pattern 4 and 5 vs 3 among carcinoma nuclei: the probe of tab:res-gleason
   (`gleason_concepts`: `load_split`, `probe_splits`, `Probe`, the C selection on held-out
   validation slides, unchanged); test AUROC on every carcinoma test nucleus.
1c log nuclear area (µm², xai.concept_morphometry): OLS with intercept; test R².
1d normalised hematoxylin OD (`h_od_mean_norm`) on the random per-slide OD sample of the test set
   (≤ 500 nuclei per slide; OD was not measured on validation): OLS cross-fitted within the sample
   over `od_probe.folds` folds of whole slides; R² of the pooled out-of-fold predictions.
2  activations κ of the stable concepts A-H of the analysed SAE (k = 16, L1, seed 1): OLS; test
   R² (as context_probes).
R² = 1 − Σ(y − ŷ)² / Σ(y − ȳ)², ȳ the mean over the evaluated nuclei.

Intervals (1a, 1b): the shared stratified slide bootstrap (Q2 resamples, seed 20261108,
B = 2,000; read, not redrawn) as gleason_concepts: per resample, AUROC of each seed from per-slide
histograms; a source's replicate is its seed mean; differences between sources are paired (same
resamples), 95 % percentile intervals, p = 2 × the smaller tail fraction.

Outputs in `out_dir` (no slide ids): `probes.csv` (model x target: test score, validation /
held-out score, C), `concepts.csv` (model x concept R²), `sources.csv` (source x target: mean, SD,
per seed, CI), `contrasts.csv`, `tab_source_probes.tex`, `report.md`, `checks.json`,
`replicates.npz`, `probe_selection.csv`.
"""

import json
import subprocess
from pathlib import Path

import hydra
import numpy as np
import pandas as pd
import torch
from numpy.typing import NDArray
from omegaconf import DictConfig, OmegaConf
from rationai.mlkit import autolog, with_cli_args
from rationai.mlkit.lightning.loggers import MLFlowLogger
from sklearn.metrics import roc_auc_score

from nuclei_graph.mlflow_utils import tag_parent_run
from nuclei_graph.xai.sae import encode, load_autoencoder
from postprocessing.bootstrap_sources import bootstrap_p
from postprocessing.context_probes import ols_fit, r2
from postprocessing.gleason_concepts import (
    H_TAG,
    Probe,
    Resamples,
    load_split,
    probe_splits,
    read_rows,
    stable_order,
)
from xai.epithelium_separation import split_classes


REPO = Path(__file__).parents[1]
SOURCES = (
    "postprocessing/source_probes.py",
    "postprocessing/context_probes.py",
    "postprocessing/gleason_concepts.py",
    "postprocessing/nucleus_inference_at_commit.py",
    "scripts/reporting/context_probes_extract.py",
    "configs/postprocessing/source_probes.yaml",
)
BINARY = ("epithelium", "gleason")
TARGETS = ("epithelium", "gleason", "area", "od", "concepts_mean")
REFERENCE = "shape_analysed"
REEXTRACTED = "shape_analysed_reextracted"


def code_commit() -> str:
    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=REPO, capture_output=True, text=True, check=True
        ).stdout.strip()

    dirty = git("status", "--porcelain", "--untracked-files=no", "--", *SOURCES)
    return f"{git('rev-parse', 'HEAD')}{' (dirty)' if dirty else ''}"


# --------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------


def model_entries(config: DictConfig) -> list[dict]:
    """(group, source, seed, run): the comparison rows, the reference and its check."""
    entries = []
    for source, s in config.sources.items():
        for seed, run in enumerate(s.runs, start=1):
            analysed = run == config.analysed.eval_run
            entries.append(
                {
                    "group": REEXTRACTED if analysed else source,
                    "source": source,
                    "seed": seed,
                    "run": run,
                    "h": "extracted",
                }
            )
    seed = list(config.sources.shape.runs).index(config.analysed.eval_run) + 1
    entries.insert(
        0,
        {
            "group": REFERENCE,
            "source": "shape",
            "seed": seed,
            "run": config.analysed.model_run,
            "h": "stored",
        },
    )
    return entries


def load_h(config: DictConfig, entry: dict, split: str, xai_row: NDArray) -> NDArray:
    """H of every row of the split's row table (validation sample / all test nuclei)."""
    if entry["h"] == "stored":
        return read_rows(config.xai.h[split], xai_row)
    path = (
        Path(config.probe_inputs_dir)
        / "outputs"
        / f"{entry['run']}_{H_TAG[split]}_h.npy"
    )
    h = np.load(path)
    assert len(h) == len(xai_row), (entry["run"], split)
    return h


# --------------------------------------------------------------------------
# Probes
# --------------------------------------------------------------------------


def binary_probe(
    config: DictConfig,
    xv: NDArray,
    sp: dict,
    xt: NDArray,
    positive: NDArray,
    slide_test: NDArray,
    boot: Resamples,
) -> tuple[dict, list[dict], NDArray]:
    """The C selection and refit of gleason_concepts.probes, for one model; test AUROC."""
    t = sp["target"]
    max_iter = int(config.probe.max_iter)
    tol = float(config.probe.selection_tolerance)
    assert list(config.probe.C_grid) == sorted(config.probe.C_grid)
    curve, sel = [], []
    for C in config.probe.C_grid:
        pr = Probe(xv[sp["fit"]], t[sp["fit"]], float(C), max_iter)
        auc = float(roc_auc_score(t[sp["heldout"]], pr.score(xv[sp["heldout"]])))
        curve.append((float(C), auc))
        sel.append({"C": float(C), "heldout_auroc": auc, "n_iter": pr.n_iter})
    top = max(a for _, a in curve)
    best = next((c, a) for c, a in curve if a >= top - tol)  # smallest C near the best
    final = Probe(xv[sp["final"]], t[sp["final"]], best[0], max_iter)
    r = boot.auroc(final.score(xt), positive, slide_test, config.histogram)
    row = {
        "C": best[0],
        "heldout": best[1],
        "final_fit": float(roc_auc_score(t[sp["final"]], final.score(xv[sp["final"]]))),
        "n_iter": final.n_iter,
        "test": r["exact"],
        "hist_bins": r["bins"],
        "hist_error": r["hist_error"],
    }
    return row, sel, r["reps"]


def od_crossfit(
    h: NDArray, y: NDArray, slide: NDArray, folds: int, seed: int
) -> tuple[float, float]:
    """R² of OLS predictions out of fold (folds of whole slides), pooled; mean in-fold R²."""
    rng = np.random.default_rng(seed)
    slides = rng.permutation(np.unique(slide))
    fold_of = dict(zip(slides, np.arange(len(slides)) % folds, strict=True))
    fold = np.array([fold_of[s] for s in slide])
    pred = np.empty(len(y))
    fit_r2 = []
    for f in range(folds):
        train = fold != f
        coef = ols_fit(h[train], y[train, None])
        pred[~train] = coef[0, 0] + h[~train].astype(np.float64) @ coef[1:, 0]
        fit_r2.append(float(r2(h[train], y[train, None], coef)[0]))
    r2_oof = 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    return float(r2_oof), float(np.mean(fit_r2))


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------


def targets(config: DictConfig) -> tuple[dict, dict, dict]:
    """Rows, labels and every target of both splits; the binary probe splits."""
    order, names = stable_order(config)
    test = load_split(config, "test")
    val = load_split(config, "validation")
    checks: dict = {
        "concepts": names,
        "test": test["checks"],
        "validation": val["checks"],
    }
    share = float(np.bincount(val["slide"]).max() / len(val["slide"]))
    assert share <= config.max_slide_share, share
    checks["validation"]["max_slide_share"] = share
    assert test["checks"]["nuclei"] == test["checks"]["nuclei_in_split"], (
        "test: not all"
    )

    xai_slides = pd.read_parquet(config.xai.slides)
    for d, split in ((val, "validation"), (test, "test")):
        part = xai_slides[xai_slides.split == split].sort_values("offset")
        assert (
            part["offset"].to_numpy() == np.r_[0, part["n_nuclei"].cumsum()[:-1]]
        ).all()
        cls_all, cls_checks = split_classes(
            config, xai_slides, split, Path(config.class_cache_dir)
        )
        assert len(cls_all) == d["checks"]["nuclei_in_split"]
        d["cls"] = cls_all[d["xai_row"]]
        # vertex rule of the classes = the evaluation label
        mismatch = int(((d["cls"] >= 3) != (d["y"] == 1)).sum())
        assert mismatch == 0, f"{split}: class vs label on {mismatch} nuclei"
        checks[split]["classes"] = {
            **cls_checks,
            "counts": {
                str(c): int(n) for c, n in enumerate(np.bincount(d["cls"], minlength=6))
            },
        }
        morph = pd.read_parquet(
            config.morphometry[split],
            columns=["nucleus_id", config.morphometry.area]
            + (["od_random_sample", config.morphometry.od] if split == "test" else []),
        )
        assert len(morph) == d["checks"]["nuclei_in_split"]
        idx = pd.read_parquet(config.xai.index[split], columns=["nucleus_id"])
        assert np.array_equal(
            idx["nucleus_id"].to_numpy(), morph["nucleus_id"].to_numpy()
        )
        del idx
        area = morph[config.morphometry.area].to_numpy(np.float64)[d["xai_row"]]
        assert (area > 0).all()
        d["log_area"] = np.log(area)
        if split == "test":
            od_rows = np.flatnonzero(morph["od_random_sample"].to_numpy()[d["xai_row"]])
            d["od_rows"] = od_rows
            d["od"] = morph[config.morphometry.od].to_numpy(np.float64)[d["xai_row"]][
                od_rows
            ]
            assert np.isfinite(d["od"]).all()
            checks["test"]["od_sample"] = {
                "nuclei": len(od_rows),
                "slides": len(np.unique(d["slide"][od_rows])),
                "max_per_slide": int(np.bincount(d["slide"][od_rows]).max()),
            }
        del morph
        codes = np.load(config.xai.codes[split], mmap_mode="r")
        assert len(codes) == d["checks"]["nuclei_in_split"]
        d["kappa"] = read_rows(config.xai.codes[split], d["xai_row"])[:, order]
        # stored κ vs encoding the stored h
        sae, meta = load_autoencoder(config.xai.sae_model)
        assert (meta["k"], meta["seed"]) == (16, 1), meta
        check = np.linspace(0, len(d["y"]) - 1, int(config.xai.code_check_rows)).astype(
            int
        )
        h_check = read_rows(config.xai.h[split], d["xai_row"][check])
        with torch.no_grad():
            enc = encode(sae, torch.as_tensor(h_check).float()).numpy()[:, order]
        dev = float(np.abs(enc - d["kappa"][check]).max())
        assert dev <= config.xai.code_tolerance, dev
        checks[split]["stored_codes_vs_encoded_max_abs_diff"] = dev

    # binary probe splits: G4+5 vs G3 (gleason_concepts, unchanged) and epithelium vs stroma
    # (the same function on the population class ≥ 1 with target class ≥ 2)
    splits = {"gleason": probe_splits(config, val)}
    epi_val = {
        "y": (val["cls"] >= 1).astype(np.int8),
        "pattern": np.where(val["cls"] >= 2, 4, 3).astype(np.int8),
        "slide": val["slide"],
    }
    splits["epithelium"] = probe_splits(config, epi_val)
    for task, sp in splits.items():
        # population: carcinoma / class ≥ 1; positive: G4+5 / class ≥ 2
        checks[f"probe_{task}"] = {
            k.replace("carcinoma_", "population_").replace("g45", "positive"): v
            for k, v in sp["checks"].items()
        }
    pop_test = {
        "gleason": np.flatnonzero(test["y"] == 1),
        "epithelium": np.flatnonzero(test["cls"] >= 1),
    }
    positive = {
        "gleason": test["pattern"][pop_test["gleason"]] >= 4,
        "epithelium": test["cls"][pop_test["epithelium"]] >= 2,
    }
    for task in BINARY:
        checks[f"probe_{task}"]["test_population"] = len(pop_test[task])
        checks[f"probe_{task}"]["test_positive_share"] = float(positive[task].mean())
    return (
        {"val": val, "test": test, "names": names},
        {"splits": splits, "pop_test": pop_test, "positive": positive},
        checks,
    )


def compute(config: DictConfig) -> tuple[Path, dict]:
    out = Path(config.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    data, bin_, checks = targets(config)
    val, test, names = data["val"], data["test"], data["names"]
    boot = Resamples(config, test["slides"], test["slide"], test["y"])
    checks["resamples"] = {
        "file": str(config.resamples),
        "n": len(boot.weights),
        "seed": boot.seed,
    }

    work = Path(config.probe_inputs_dir)
    extraction = pd.read_csv(work / "check_sources.csv").set_index("eval_run")
    entries = model_entries(config)
    assert set(extraction.index) == {e["run"] for e in entries if e["h"] == "extracted"}

    y_reg_val = np.column_stack([val["log_area"], val["kappa"]])
    y_reg_test = np.column_stack([test["log_area"], test["kappa"]])
    rows, concept_rows, sel_rows, reps = [], [], [], {}
    h_ref_test = None
    for e in entries:
        hv = load_h(config, e, "validation", val["xai_row"])
        ht = load_h(config, e, "test", test["xai_row"])
        if e["h"] == "stored":
            h_ref_val, h_ref_test = hv, ht
        if e["group"] == REEXTRACTED:  # stored vs re-extracted h of the analysed model
            checks["analysed_h_stored_vs_reextracted"] = {
                split: {
                    "max_abs_diff": float(
                        np.abs(a.astype(np.float32) - b.astype(np.float32)).max()
                    ),
                    "mean_abs_diff": float(
                        np.abs(a.astype(np.float32) - b.astype(np.float32)).mean()
                    ),
                }
                for split, a, b in (
                    ("validation", hv, h_ref_val),
                    ("test", ht, h_ref_test),
                )
            }
        key = f"{e['group']}/{e['seed']}"
        base = {k: e[k] for k in ("group", "source", "seed", "run", "h")}
        for task in BINARY:
            sp = bin_["splits"][task]
            res, sel, rep = binary_probe(
                config,
                hv[sp["carc"]],
                sp,
                ht[bin_["pop_test"][task]],
                bin_["positive"][task],
                test["slide"][bin_["pop_test"][task]],
                boot,
            )
            reps[f"{task}/{key}"] = rep
            rows.append({**base, "target": task, "metric": "AUROC", **res})
            sel_rows += [{**base, "target": task, **s} for s in sel]
            print(
                f"{key} {task}: C={res['C']:g} test AUROC {res['test']:.4f}", flush=True
            )
        coef = ols_fit(hv, y_reg_val)
        r2_test = r2(ht, y_reg_test, coef)
        r2_val = r2(hv, y_reg_val, coef)
        rows.append(
            {
                **base,
                "target": "area",
                "metric": "R2",
                "test": float(r2_test[0]),
                "final_fit": float(r2_val[0]),
            }
        )
        for j, c in enumerate(names, start=1):
            concept_rows.append(
                {
                    **base,
                    "concept": c,
                    "r2_test": float(r2_test[j]),
                    "r2_validation": float(r2_val[j]),
                }
            )
        rows.append(
            {
                **base,
                "target": "concepts_mean",
                "metric": "R2",
                "test": float(np.mean(r2_test[1:])),
                "final_fit": float(np.mean(r2_val[1:])),
            }
        )
        od_r2, od_fit = od_crossfit(
            ht[test["od_rows"]],
            test["od"],
            test["slide"][test["od_rows"]],
            int(config.od_probe.folds),
            int(config.od_probe.seed),
        )
        rows.append(
            {**base, "target": "od", "metric": "R2", "test": od_r2, "final_fit": od_fit}
        )
        print(
            f"{key}: area R2 {r2_test[0]:.3f}, OD R2 {od_r2:.3f}, concepts mean R2 "
            f"{np.mean(r2_test[1:]):.3f}",
            flush=True,
        )
        del hv, ht
    del h_ref_val, h_ref_test
    probes = pd.DataFrame(rows)
    concepts = pd.DataFrame(concept_rows)
    sel = pd.DataFrame(sel_rows)

    # per source: seed mean, SD, per seed, bootstrap CI of the seed mean (1a, 1b)
    groups = ["position", "shape", "texture", REFERENCE, REEXTRACTED]
    summ, mean_reps = [], {}
    for g in groups:
        for t in TARGETS:
            q = probes[(probes.group == g) & (probes.target == t)].sort_values("seed")
            r = {
                "group": g,
                "target": t,
                "metric": q["metric"].iloc[0],
                "n_seeds": len(q),
                "seeds": " ".join(map(str, q["seed"])),
                "mean": float(q["test"].mean()),
                "sd": float(q["test"].std(ddof=1)) if len(q) > 1 else np.nan,
                **{f"seed_{s}": v for s, v in zip(q["seed"], q["test"], strict=True)},
            }
            if t in BINARY:
                mean_reps[(g, t)] = np.mean(
                    [reps[f"{t}/{g}/{s}"] for s in q["seed"]], axis=0
                )
                r["ci_lo"], r["ci_hi"] = boot.ci(mean_reps[(g, t)])
            summ.append(r)
    sources = pd.DataFrame(summ)
    per_concept = (
        concepts.groupby(["group", "concept"])["r2_test"]
        .agg(["mean", "std", "count"])
        .reset_index()
    )
    con = []
    for x, y in config.contrasts:
        for t in BINARY:
            diff = mean_reps[(x, t)] - mean_reps[(y, t)]
            reps[f"difference/{t}/{x}-{y}"] = diff
            lo, hi = boot.ci(diff)
            point = float(
                sources.query("group == @x and target == @t")["mean"].iloc[0]
                - sources.query("group == @y and target == @t")["mean"].iloc[0]
            )
            con.append(
                {
                    "target": t,
                    "contrast": f"{x} − {y}",
                    "difference": point,
                    "ci_lo": lo,
                    "ci_hi": hi,
                    "p": bootstrap_p(diff),
                }
            )
    contrasts = pd.DataFrame(con)

    checks["extraction"] = {
        "models": len(extraction),
        "max_abs_p_diff": float(extraction["max_abs_p_diff"].max()),
        "mean_abs_p_diff_max": float(extraction["mean_abs_p_diff"].max()),
        "class_head_max_abs_diff": float(
            extraction[
                [c for c in extraction if c.startswith("class_head_max_abs_diff")]
            ]
            .to_numpy()
            .max()
        ),
    }
    probes.to_csv(out / "probes.csv", index=False)
    concepts.to_csv(out / "concepts.csv", index=False)
    per_concept.to_csv(out / "concepts_by_source.csv", index=False)
    sel.to_csv(out / "probe_selection.csv", index=False)
    sources.to_csv(out / "sources.csv", index=False)
    contrasts.to_csv(out / "contrasts.csv", index=False)
    np.savez_compressed(out / "replicates.npz", **reps)  # type: ignore[arg-type]
    (out / "checks.json").write_text(json.dumps(checks, indent=1, default=str))
    (out / "tab_source_probes.tex").write_text(latex(config, sources, checks))
    (out / "report.md").write_text(
        report(config, sources, contrasts, per_concept, names, checks)
    )
    return out, checks


ROW_LABELS = {
    "position": "position only",
    "shape": "shape (seeds 1--2)",
    REFERENCE: "shape (analysed model, reference)",
    "texture": "texture",
}


def cell(s: pd.DataFrame, g: str, t: str) -> str:
    r = s[(s.group == g) & (s.target == t)].iloc[0]
    return (
        f"{r['mean']:.3f}"
        if np.isnan(r["sd"])
        else f"{r['mean']:.3f} $\\pm$ {r['sd']:.3f}"
    )


def latex(config: DictConfig, s: pd.DataFrame, checks: dict) -> str:
    lines = [
        "% Generated by postprocessing/source_probes.py (PANDA Radboud). Linear probes from the final",
        "% representation h of the k-NN + RoVE models (k = 24); mean $\\pm$ SD over seeds.",
        "\\begin{table}[htbp]",
        "  \\centering",
        "  \\small",
        "  \\caption{What each input source makes linearly decodable from the final nucleus",
        "    representation $h$. Probes are fitted on 2,000,000 validation nuclei and evaluated on",
        f"    all {checks['test']['nuclei']:,} test nuclei (H-OD: cross-fitted within the random",
        f"    per-slide OD sample of {checks['test']['od_sample']['nuclei']:,} test nuclei). Epithelium",
        "    vs stroma and Gleason pattern 4--5 vs 3 (among carcinoma nuclei): AUROC of an L2",
        "    logistic regression on standardised $h$; log nuclear area, normalised hematoxylin OD and",
        "    the concept activations A--H: $R^2$ of ordinary least squares. Mean $\\pm$ SD over seeds;",
        "    the shape row omits the analysed model, whose $h$ defines the concepts and which is",
        "    shown separately. A probe shows that information is linearly decodable, not that the",
        "    classifier uses it.}",
        "  \\label{tab:app-source-probes}",
        "  \\begin{tabular}{lccccc}",
        "    \\toprule",
        "    input & epithelium & Gleason 4--5 & log area & H-OD & concepts \\\\",
        "          & AUROC & AUROC & $R^2$ & $R^2$ & mean $R^2$ \\\\",
        "    \\midrule",
    ]
    for g in ("position", "shape", REFERENCE, "texture"):
        lines.append(
            f"    {ROW_LABELS[g]} & "
            + " & ".join(cell(s, g, t) for t in TARGETS)
            + " \\\\"
        )
    lines += ["    \\bottomrule", "  \\end{tabular}", "\\end{table}", ""]
    return "\n".join(lines)


def report(
    config: DictConfig,
    s: pd.DataFrame,
    con: pd.DataFrame,
    per_concept: pd.DataFrame,
    names: list[str],
    checks: dict,
) -> str:
    lines = [
        "# Q4 sources: linear probes of h (PANDA Radboud test)",
        "",
        (
            "Mean ± SD over seeds (shape: seeds 1-2; the analysed model c8f26853 = shape seed 3 is"
            " a reference row from its stored h). Brackets: 95 % slide-bootstrap interval of the"
            " seed mean."
        ),
        "",
        "| input | epithelium AUROC | Gleason AUROC | log area R² | H-OD R² | mean concept R² |",
        "|---|---|---|---|---|---|",
    ]
    for g in ("position", "shape", REFERENCE, "texture", REEXTRACTED):
        cells = []
        for t in TARGETS:
            r = s[(s.group == g) & (s.target == t)].iloc[0]
            c = f"{r['mean']:.3f}" + ("" if np.isnan(r["sd"]) else f" ± {r['sd']:.3f}")
            if t in BINARY:
                c += f" [{r['ci_lo']:.3f}, {r['ci_hi']:.3f}]"
            cells.append(c)
        label = ROW_LABELS.get(g, "check: analysed model, re-extracted h")
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "## Paired differences of seed means",
        "",
        "| target | contrast | difference [95 % CI] | p |",
        "|---|---|---|---|",
    ]
    b = checks["resamples"]["n"]
    for r in con.itertuples():
        p = f"< {2 / b:.4f}" if r.p == 0 else f"{r.p:.4f}"
        lines.append(
            f"| {r.target} | {r.contrast} | {r.difference:+.4f} [{r.ci_lo:+.4f}, {r.ci_hi:+.4f}] | {p} |"
        )
    pc = per_concept.pivot(index="group", columns="concept", values="mean")[names]
    lines += [
        "",
        "## Concept R² (seed mean)",
        "",
        "| input | " + " | ".join(names) + " |",
        "|---|" + "---:|" * len(names),
    ]
    for g in ("position", "shape", REFERENCE, "texture", REEXTRACTED):
        lines.append(
            f"| {ROW_LABELS.get(g, g)} | "
            + " | ".join(f"{pc.loc[g, c]:.3f}" for c in names)
            + " |"
        )
    return "\n".join(lines) + "\n"


OUTPUTS = (
    "probes.csv",
    "concepts.csv",
    "concepts_by_source.csv",
    "probe_selection.csv",
    "sources.csv",
    "contrasts.csv",
    "tab_source_probes.tex",
    "report.md",
    "checks.json",
    "replicates.npz",
)


@autolog
def logged(config: DictConfig, logger: MLFlowLogger) -> None:
    tag_parent_run(logger.run_id, config.parent_run_id)
    client = logger.experiment
    parent = client.get_run(config.analysed.eval_run).data.tags["mlflow.parentRunId"]
    assert parent == config.analysed.model_run, parent
    client.set_tag(logger.run_id, "code_commit", code_commit())
    for key, value in config.links.items():
        client.set_tag(logger.run_id, key, value)
    out, _ = compute(config)
    s = pd.read_csv(out / "sources.csv")
    metrics = {f"{r.target}/{r.group}": r.mean for r in s.itertuples()}
    for r in pd.read_csv(out / "contrasts.csv").itertuples():
        name = r.contrast.replace(" − ", "_minus_")
        metrics[f"difference/{r.target}/{name}"] = r.difference
    logger.log_metrics(metrics)
    for name in OUTPUTS:
        logger.log_artifact(str(out / name))
    work = Path(config.probe_inputs_dir)
    for name in ("models_sources.csv", "check_sources.csv", "sample.json"):
        logger.log_artifact(str(work / name), "extraction")
    for source in SOURCES:
        logger.log_artifact(str(REPO / source), "code")
    (out / "config-resolved.yaml").write_text(OmegaConf.to_yaml(config, resolve=True))
    logger.log_artifact(str(out / "config-resolved.yaml"), "code")


@with_cli_args(["+postprocessing=source_probes"])
@hydra.main(config_path="../configs", config_name="postprocessing", version_base=None)
def main(config: DictConfig) -> None:
    if config.compute_only:
        compute(config)
    else:
        logged(config)


if __name__ == "__main__":
    main()
