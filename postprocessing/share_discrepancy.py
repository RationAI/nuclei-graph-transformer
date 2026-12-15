# ruff: noqa: RUF001  (mathematical symbols in text are intended)
r"""Why the |φ| shares of tab:res-concepts and of the logit-gap run 1d300fde differ (POST HOC, diagnostic).

No new analysis: the stored test codes of the analysed SAE (k = 16, L1, seed 1; SAE training run
4cf1db8f) of the thesis model c8f26853 are summed once more under four (plus two) definitions:

    magnitudes: κ (stored encoder codes, `codes_test.npy`) or κ̃ (NNLS refit 6532785d,
                `codes_refit_test.npy`, same rows, support ⊆ that of κ);
    nuclei:     all rows of the XAI test arrays (PANDA Radboud test, 978 slides);
                labeled = nucleus label ∈ {0, 1} (every row: the index asserts dense labels);
                annotated = mask class 1-5 of the focus export (stroma, benign epithelium,
                Gleason 3-5), i.e. without the benign nuclei on background / mixed mask
                regions (class 0) — the only non-trivial "labeled" subset on Radboud.

φ_ij = κ_ij wᵀu_j; share_j = Σ_i |φ_ij| / Σ_{j'=1..16} Σ_i |φ_ij'| (no residual, no b_0). Active_j =
share of the nuclei with κ_ij > 0, carcinoma_j = share of label 1 among them.

    .venv/bin/python -m postprocessing.share_discrepancy compute
    .venv/bin/python -m postprocessing.share_discrepancy log      # new run in experiment 37
"""

import argparse
import json
import re
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from nuclei_graph.xai.metrics import LinearHead, concept_logit_weights
from nuclei_graph.xai.sae import load_autoencoder
from xai.concept_morphometry import concept_letters


REPO = Path(__file__).parents[1]
MODEL_RUN = "c8f268536be8416f9fe395eea95c458e"
SAE_RUN = "4cf1db8f2cff4fef844426e57a387b99"
REFIT_RUN = "6532785defde40c7a9669fa4ff6c5774"
SUBSETS_RUN = "571ede3adf42451a9d83e8ef27eab307"
GAP_RUN = "1d300fded0684fababe95259de259a65"
ALLOWED_HEX = {MODEL_RUN, SAE_RUN, REFIT_RUN, SUBSETS_RUN, GAP_RUN}
HEX32 = re.compile(r"\b[0-9a-f]{32}\b")

ROOT = Path("/mnt/projects/nuclei_based_wsi_analysis")
XAI = ROOT / "xai" / MODEL_RUN
K16 = XAI / "concepts" / "k16_seed1"
PATHS = {
    "sae": XAI / "sae" / "sae_k16_seed1_l13.pt",
    "head": XAI / "activations" / "head.npz",
    "index": XAI / "activations" / "test" / "index.parquet",
    "codes": K16 / "codes_test.npy",
    "refit": K16 / "refit_nnls" / "codes_refit_test.npy",
    "importance": K16 / "refit_nnls" / "importance.csv",
    "deck_key": XAI / "session" / "key.csv",
    # mask classes (export order) and the export-row -> XAI-row map of the logit-gap analysis
    # (postprocessing.logit_gap_concepts, stage export)
    "foci": ROOT / "evaluation/radboud_test/logit_gap_concepts/cache/foci_test.npz",
    "xai_order": ROOT
    / "evaluation/radboud_test/logit_gap_concepts/cache/xai_order.npy",
}
OUT = ROOT / "evaluation" / "radboud_test" / "share_discrepancy"

CONCEPTS = ["G", "B", "H", "A", "F", "E", "D", "C"]  # tab:res-concepts order
NEGATIVE = ["G", "B", "H", "F", "D"]
UNSTABLE = "unstable (8)"
# the two sets to explain (%)
THESIS = {
    "G": 41.4,
    "B": 20.1,
    "H": 7.9,
    "A": 6.7,
    "F": 4.1,
    "E": 2.0,
    "D": 1.3,
    "C": 0.1,
}
THESIS[UNSTABLE] = 16.3
GAP = {"G": 35.3, "B": 19.6, "H": 8.1, "A": 7.2, "F": 5.3, "E": 2.6, "D": 1.7, "C": 0.2}
GAP[UNSTABLE] = 20.0
THESIS_ACTIVE = {
    "G": 36.2,
    "B": 34.7,
    "H": 30.2,
    "A": 22.5,
    "F": 27.5,
    "E": 14.9,
    "D": 21.2,
    "C": 18.6,
}
THESIS_CARC = {
    "G": 2.1,
    "B": 7.0,
    "H": 11.4,
    "A": 88.3,
    "F": 10.6,
    "E": 81.9,
    "D": 29.4,
    "C": 45.0,
}
TOL_PP = 0.2
CHUNK = 1 << 20

VERSIONS = {"l1": "ℓ1 κ", "refit": "refit κ̃"}
NUCLEI = {
    "all": "all test nuclei",
    "labeled": "labeled (label ∈ {0, 1})",
    "annotated": "mask class 1-5 (without class 0)",
}


def git_info() -> dict[str, str]:
    def run(*args: str) -> str:
        return subprocess.run(
            args, cwd=REPO, capture_output=True, text=True, check=True
        ).stdout.strip()

    dirty = run(
        "git", "status", "--porcelain", "--", "postprocessing/share_discrepancy.py"
    )
    return {
        "code_commit": run("git", "rev-parse", "HEAD") + (" (dirty)" if dirty else ""),
        "git.repo_url": re.sub(
            r"//[^/@]*@", "//", run("git", "remote", "get-url", "origin")
        ),
        "git.branch": run("git", "rev-parse", "--abbrev-ref", "HEAD"),
    }


def per_nucleus() -> tuple[np.ndarray, np.ndarray]:
    """Labels and mask classes in XAI row order."""
    labels = (
        pq.read_table(PATHS["index"], columns=["label"])["label"]
        .to_numpy()
        .astype(np.int8)
    )
    foci = np.load(PATHS["foci"])
    order = np.load(PATHS["xai_order"])
    assert len(order) == len(labels) == len(foci["y"])
    assert np.array_equal(labels[order], foci["y"]), (
        "labels differ between index and export"
    )
    cls = np.empty(len(labels), np.int8)
    cls[order] = foci["cls"]
    return labels, cls


def compute() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    model, meta = load_autoencoder(str(PATHS["sae"]))
    assert (meta["k"], meta["seed"]) == (16, 1), meta
    head = LinearHead.from_npz(str(PATHS["head"]))
    wu = concept_logit_weights(model.decoder_weight.detach().double().numpy(), head)
    letters = dict(concept_letters(str(PATHS["deck_key"])))
    idx = {letters[j]: j for j in letters}
    stable = [idx[c] for c in CONCEPTS]
    unstable = [j for j in range(16) if j not in stable]
    for c in CONCEPTS:
        assert (wu[idx[c]] < 0) == (c in NEGATIVE), c

    labels, cls = per_nucleus()
    masks = {"all": None, "labeled": np.isin(labels, (0, 1)), "annotated": cls >= 1}
    kap = {
        "l1": np.load(PATHS["codes"], mmap_mode="r"),
        "refit": np.load(PATHS["refit"], mmap_mode="r"),
    }
    n = len(labels)
    assert kap["l1"].shape == kap["refit"].shape == (n, 16)

    acc = {
        (v, s): {
            "sum": np.zeros(16),
            "act": np.zeros(16),
            "act_carc": np.zeros(16),
            "n": 0,
            "n_carc": 0,
        }
        for v in VERSIONS
        for s in NUCLEI
    }
    zeroed, active_l1, outside = np.zeros(16, np.int64), np.zeros(16, np.int64), 0
    for i in range(0, n, CHUNK):
        sl = slice(i, min(i + CHUNK, n))
        y = labels[sl] == 1
        k_l1 = np.asarray(kap["l1"][sl], np.float64)
        k_rf = np.asarray(kap["refit"][sl], np.float64)
        outside += int(((k_rf > 0) & (k_l1 <= 0)).sum())
        zeroed += ((k_l1 > 0) & (k_rf == 0)).sum(0)
        active_l1 += (k_l1 > 0).sum(0)
        for v, k in (("l1", k_l1), ("refit", k_rf)):
            assert (k >= 0).all()
            for s, m in masks.items():
                keep = slice(None) if m is None else m[sl]
                kk, yy = k[keep], y[keep]
                a = acc[(v, s)]
                a["sum"] += kk.sum(0)
                on = kk > 0
                a["act"] += on.sum(0)
                a["act_carc"] += (on & yy[:, None]).sum(0)
                a["n"] += len(kk)
                a["n_carc"] += int(yy.sum())
    assert outside == 0, "refit active outside the encoder's support"

    rows = []
    for (v, s), a in acc.items():
        abs_phi = np.abs(wu) * a["sum"]  # Σ_i |φ_ij| (κ ≥ 0)
        share = 100 * abs_phi / abs_phi.sum()
        row: dict[str, object] = {
            "version": v,
            "nuclei": s,
            "n": a["n"],
            "n_carcinoma": a["n_carc"],
        }
        for c in CONCEPTS:
            row[f"share_{c}"] = share[idx[c]]
        row[f"share_{UNSTABLE}"] = share[unstable].sum()
        row["share_stable"] = share[stable].sum()
        row["share_stable_negative"] = sum(share[idx[c]] for c in NEGATIVE)
        for c in CONCEPTS:
            row[f"active_{c}"] = 100 * a["act"][idx[c]] / a["n"]
        for c in CONCEPTS:
            row[f"carcinoma_{c}"] = 100 * a["act_carc"][idx[c]] / a["act"][idx[c]]
        keys = [*CONCEPTS, UNSTABLE]
        for name, ref in (("thesis", THESIS), ("gap_1d300fde", GAP)):
            d = max(abs(float(row[f"share_{c}"]) - ref[c]) for c in keys)
            row[f"max_abs_diff_pp_vs_{name}"] = d
            row[f"reproduces_{name}"] = d <= TOL_PP
        row["max_abs_diff_pp_active_vs_thesis"] = max(
            abs(float(row[f"active_{c}"]) - THESIS_ACTIVE[c]) for c in CONCEPTS
        )
        row["max_abs_diff_pp_carcinoma_vs_thesis"] = max(
            abs(float(row[f"carcinoma_{c}"]) - THESIS_CARC[c]) for c in CONCEPTS
        )
        rows.append(row)
    table = pd.DataFrame(rows)

    # the logged importance.csv of the refit run (test, all nuclei), both versions
    imp = pd.read_csv(PATHS["importance"]).query("split == 'test'").set_index("letter")
    checks: dict[str, object] = {
        "n_test": n,
        "n_test_carcinoma": int((labels == 1).sum()),
        "n_class0_benign": int((cls == 0).sum()),
        "class0_all_benign": bool((labels[cls == 0] == 0).all()),
        "labeled_equals_all": bool(masks["labeled"].all()),
        "refit_active_entries_set_to_zero": int(zeroed.sum()),
        "refit_share_active_entries_set_to_zero": float(zeroed.sum() / active_l1.sum()),
        "refit_entries_set_to_zero_by_concept": {
            c: int(zeroed[idx[c]]) for c in CONCEPTS
        },
    }
    for v, col in (("l1", "share_abs_phi_l1"), ("refit", "share_abs_phi_refit")):
        r = table.query("version == @v and nuclei == 'all'").iloc[0]
        checks[f"{v}_all_vs_refit_run_importance_max_abs_diff_pp"] = max(
            abs(float(r[f"share_{c}"]) - 100 * float(imp.loc[c, col])) for c in CONCEPTS
        )
    assert checks["refit_active_entries_set_to_zero"] == 271_316, checks
    table.to_csv(OUT / "share_discrepancy.csv", index=False)
    (OUT / "checks.json").write_text(json.dumps(checks, indent=2))
    print(json.dumps(checks, indent=2))
    with pd.option_context("display.width", 250, "display.max_columns", 60):
        print(table.round(2).to_string(index=False))


def fmt_row(r: pd.Series, prefix: str, keys: list[str]) -> str:
    return " | ".join(f"{float(r[f'{prefix}_{c}']):.1f}" for c in keys)


def report() -> str:
    t = pd.read_csv(OUT / "share_discrepancy.csv")
    checks = json.loads((OUT / "checks.json").read_text())
    keys = [*CONCEPTS, UNSTABLE]
    head = (
        "| Magnitudes | Nuclei | n | "
        + " | ".join(CONCEPTS)
        + f" | {UNSTABLE} | reproduces |"
    )
    sep = "|" + "---|" * (len(keys) + 4)
    L = [
        "# |φ| shares of tab:res-concepts vs the logit-gap run: definitions (POST HOC, diagnostic)",
        "",
        (
            f"Model {MODEL_RUN}, SAE k = 16, L1, seed 1 (training run {SAE_RUN}), NNLS refit "
            f"{REFIT_RUN}. Read-only: stored test codes κ and κ̃, no retraining, no forward pass."
        ),
        "",
        "## Answer",
        "",
        (
            "Both sets are computed from the same nuclei (all 14,730,504 Radboud test nuclei of the XAI "
            "arrays), the same SAE, the same representations h, and the same denominator (the 16 "
            "concepts; no residual, no b₀). The only difference is the magnitudes: the thesis "
            "table uses the stored ℓ1 encoder codes κ, the logit-gap run's `refit_primary/report.md` "
            f"the NNLS-refitted κ̃ of {REFIT_RUN}. Both sets are already logged as test metrics "
            f"of {REFIT_RUN} (`test/concept_*/share_abs_phi_l1` and `…_refit`, from its `importance.csv`). "
            "Restricting to labeled or annotated nuclei does not explain the difference (≤ 0.2 pp)."
        ),
        "",
        "## Per run (code at the commit of each run)",
        "",
        "| | (a) magnitudes | (b) nuclei | (c) denominator | (d) other |",
        "|---|---|---|---|---|",
        (
            f"| thesis table (`recompute 8aabc982`) | κ (ℓ1, stored GPU codes `codes_test.npy`) | all "
            "test nuclei, Radboud test, 978 slides; no exclusion | Σ over 16 concepts | 8aabc982 is a git "
            "commit (small_foci figure fix, HEAD when the table was filled on 2026-11-17), not an MLflow "
            "run (no run in exp 37 has this prefix); the values equal the deck key `session/key.csv` "
            f"and {REFIT_RUN}'s `importance.csv` (split test, `share_abs_phi_l1`) |"
        ),
        (
            f"| {REFIT_RUN[:8]} (refit) | logs both κ and κ̃ | all test nuclei (and all validation) | "
            "Σ over 16 | `xai/refit_magnitudes.py` L220-240 (importance), L419-437 (both versions, per split) |"
        ),
        (
            f"| {SUBSETS_RUN[:8]} (subsets) | ranking from κ (`ranking_variant: l1`); κ̃ reported | "
            "**validation** nuclei (6,118,936), not test | Σ over 16 | source of the deletion order only; "
            "its validation shares (G 41.8, B 19.2, …) are not the table's |"
        ),
        (
            f"| {GAP_RUN[:8]} `refit_primary/` | κ̃ (`gap.version: refit`) | all test nuclei | Σ over 16 | "
            "same h, SAE, head as the thesis; logged param `contribution_version = l1 (tab:res-concepts)` "
            "dates from the first (ℓ1) logging and is stale for `refit_primary/` (tag "
            "`primary_contribution_version = refit`) |"
        ),
        "",
        "## Recomputed shares (% of Σ_j Σ_i |φ_ij|)",
        "",
        head,
        sep,
    ]
    for r in t.itertuples():
        r = t.loc[r.Index]
        mark = []
        if r["reproduces_thesis"]:
            mark.append("thesis")
        if r["reproduces_gap_1d300fde"]:
            mark.append(GAP_RUN[:8])
        L.append(
            f"| {VERSIONS[r['version']]} | {NUCLEI[r['nuclei']]} | {int(r['n']):,} | "
            f"{fmt_row(r, 'share', keys)} | {', '.join(mark) or '—'} |"
        )
    L += [
        "| *thesis table* | | | "
        + " | ".join(f"{THESIS[c]:.1f}" for c in keys)
        + " | |",
        f"| *{GAP_RUN[:8]} report* | | | "
        + " | ".join(f"{GAP[c]:.1f}" for c in keys)
        + " | |",
        "",
        (
            f"Reproduces = every one of the 9 values within {TOL_PP} pp (max abs differences in the CSV). "
            f"Labeled = label ∈ {{0, 1}}: every test nucleus (`xai/prepare_nuclei.py` asserts dense labels), "
            'so it equals all. Radboud has no QC or "Another pathology" class at nucleus level (thesis '
            "tab. of label mappings: ignored = —); the nearest non-trivial subset is mask class 1-5, "
            f"which drops the {checks['n_class0_benign']:,} benign nuclei on background / mixed mask regions "
            "(class 0 of the focus export)."
        ),
        "",
        "## Columns that depend on the basis",
        "",
        (
            "Active = share of nuclei with κ_j > 0 (κ̃_j > 0); carcinoma = share of label 1 among them. The "
            f"refit sets {checks['refit_active_entries_set_to_zero']:,} active test entries to 0 "
            f"({100 * checks['refit_share_active_entries_set_to_zero']:.2f}% of the active entries; by "
            f"concept: {checks['refit_entries_set_to_zero_by_concept']})."
        ),
        "",
        "| Magnitudes | Nuclei | | " + " | ".join(CONCEPTS) + " |",
        "|" + "---|" * (len(CONCEPTS) + 3),
    ]
    for r in t.itertuples():
        r = t.loc[r.Index]
        for prefix, name in (("active", "Active (%)"), ("carcinoma", "Carcinoma (%)")):
            L.append(
                f"| {VERSIONS[r['version']]} | {NUCLEI[r['nuclei']]} | {name} | "
                f"{fmt_row(r, prefix, CONCEPTS)} |"
            )
    L += [
        "| *thesis table* | | Active (%) | "
        + " | ".join(f"{THESIS_ACTIVE[c]:.1f}" for c in CONCEPTS)
        + " |",
        "| *thesis table* | | Carcinoma (%) | "
        + " | ".join(f"{THESIS_CARC[c]:.1f}" for c in CONCEPTS)
        + " |",
        "",
        (
            'Derived main-text numbers (thesis: stable "almost 84%", "80% with the refitted '
            'activations"; negative stable 75%):'
        ),
        "",
        "| Magnitudes | Nuclei | stable (%) | negative stable (%) |",
        "|---|---|---|---|",
    ]
    for r in t.itertuples():
        r = t.loc[r.Index]
        L.append(
            f"| {VERSIONS[r['version']]} | {NUCLEI[r['nuclei']]} | {r['share_stable']:.1f} | "
            f"{r['share_stable_negative']:.1f} |"
        )
    L += [
        "",
        "## Where it is decided",
        "",
        (
            "- Thesis table, (a)-(c): `xai/refit_magnitudes.py` L220-240 `importance()` (mean |φ_j| = "
            "|wᵀu_j| · mean κ_j over all rows of the split, share over the 16 concepts) and L419-421 "
            "(`codes[split]` = stored `codes_test.npy`, L329; the logged code of the refit run is "
            "identical to this file); the same definition as `xai/concept_material.py` L102 and L116 "
            "(deck key `share_abs_phi`), Active L108, Carcinoma L117-120. Nuclei: "
            "`xai/prepare_nuclei.py` L87-90 (every nucleus of every test slide, dense labels asserted)."
        ),
        (
            f"- {GAP_RUN[:8]} (file at code 7b805c3f), (a): `configs/postprocessing/logit_gap_concepts.yaml` "
            "L33 (`version: refit`) and L29 (`refit_codes`); `postprocessing/logit_gap_concepts.py` L255 "
            "(κ̃ loaded), L280 (|κ̃ wᵀu_j| summed), L303-313 (`refit_shares_pct`, the report line). (b): "
            "L257 and the loop L266 over all n rows of the test arrays (n = the focus export = all test "
            "nuclei; no label, class or QC filter). (c): L303 `abs_ref / abs_ref.sum()` over the 16 "
            "columns. The ℓ1 line on the same rows (L288-292) asserts the thesis values."
        ),
        f"- {SUBSETS_RUN[:8]}: `xai/concept_subsets.py` L94-98 and L477-499 (validation codes).",
        "",
        "## Checks",
        "",
        "```json",
        json.dumps(checks, indent=2),
        "```",
    ]
    return "\n".join(L) + "\n"


def log() -> None:
    import mlflow

    text = report()
    (OUT / "share_discrepancy.md").write_text(text)
    for p in OUT.iterdir():
        if p.suffix in {".csv", ".json", ".md"}:
            assert not set(HEX32.findall(p.read_text())) - ALLOWED_HEX, p
    git = git_info()
    assert "dirty" not in git["code_commit"], git
    mlflow.set_tracking_uri("https://mlflow.rationai.cloud.e-infra.cz")
    with mlflow.start_run(
        experiment_id="37",
        run_name="|φ| share discrepancy: tab:res-concepts vs logit gap (POST HOC, diagnostic)",
        tags={
            "study": "share_discrepancy",
            "post_hoc": "true",
            "role": "post_hoc_diagnostic",
            "model_run": MODEL_RUN,
            "sae_training_run": SAE_RUN,
            "refit_run": REFIT_RUN,
            "subsets_run": SUBSETS_RUN,
            "logit_gap_run": GAP_RUN,
            "mlflow.note.content": (
                "POST HOC diagnostic, no new analysis: the |φ| shares of tab:res-concepts (ℓ1 κ) "
                "and of the logit-gap run's refit_primary report (NNLS κ̃) recomputed from the stored "
                "test codes under ℓ1/refit × all/labeled/annotated nuclei."
            ),
            **git,
        },
    ) as run:
        mlflow.log_params(
            {
                "tolerance_pp": TOL_PP,
                "nuclei_sets": ",".join(NUCLEI),
                "versions": ",".join(VERSIONS),
            }
        )
        for name in ("share_discrepancy.md", "share_discrepancy.csv", "checks.json"):
            mlflow.log_artifact(str(OUT / name))
        mlflow.log_artifact(str(REPO / "postprocessing/share_discrepancy.py"), "code")
        print(f"MLflow run {run.info.run_id}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["compute", "report", "log"])
    stage = ap.parse_args().stage
    if stage == "compute":
        compute()
    elif stage == "report":
        print(report())
    else:
        log()
