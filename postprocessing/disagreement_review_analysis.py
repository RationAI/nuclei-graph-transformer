"""Analysis of the returned blinded review of the texture vs shape disagreements.

Joins the filled review form with the answer key of disagreement_review_material. Writes to
`review.output_dir` (private, not logged):
    items.csv            every item with its answers and key;
    basis_interior.csv   how often the nucleus interior was the basis of the call, per pair of
                         item sets, with slide-bootstrap intervals, Wilcoxon and Fisher tests;
    agreement.csv        the reviewer's calls against the labels, and the certainty, per set;
    repeats.csv          each repeated item against its original;
    summary.md           these tables.

    python -m postprocessing.disagreement_review_analysis review.form_csv=<filled form>
"""

from pathlib import Path

import hydra
import numpy as np
import pandas as pd
from omegaconf import DictConfig, OmegaConf
from rationai.mlkit import with_cli_args
from scipy.stats import fisher_exact, wilcoxon


BASIS = ("basis_interior", "basis_geometry", "basis_arrangement")


def normalize(form: pd.DataFrame) -> pd.DataFrame:
    """Short column names, parsed answers."""
    rename = {}
    for c in form.columns:
        base = c.split(" (")[0].strip().lower().replace(" ", "_")
        rename[c] = base
    f = form.rename(columns=rename)
    call = f["carcinoma"].fillna("").astype(str).str.strip().str.lower()
    f["call"] = call.replace(
        {"y": "yes", "n": "no", "cannot": "cannot tell", "ct": "cannot tell"}
    )
    bad = ~f["call"].isin(["", "yes", "no", "cannot tell"])
    assert not bad.any(), (
        f"unreadable carcinoma answers: {f.loc[bad, 'carcinoma'].tolist()}"
    )
    f["reviewed"] = f["call"] != ""
    f["certainty"] = pd.to_numeric(f["certainty"], errors="coerce")
    for b in BASIS:
        v = f[b].fillna("").astype(str).str.strip().str.lower()
        f[b] = ~v.isin(["", "0", "no", "false", "n"])
    return f


def slide_bootstrap(
    items: pd.DataFrame, a: str, b: str, resamples: int, rng: np.random.Generator
) -> dict:
    """basis_interior share a - b: pooled and paired within slide, CIs over slides."""
    sub = items[items["set"].isin([a, b])]
    slides = sorted(sub["slide"].unique())
    per = (
        sub.groupby(["slide", "set"])["basis_interior"]
        .agg(["sum", "count"])
        .unstack("set")
        .reindex(slides)
        .fillna(0)
    )
    xa, na = per[("sum", a)].to_numpy(), per[("count", a)].to_numpy()
    xb, nb = per[("sum", b)].to_numpy(), per[("count", b)].to_numpy()
    point = xa.sum() / na.sum() - xb.sum() / nb.sum()
    both = (na > 0) & (nb > 0)
    d = xa[both] / na[both] - xb[both] / nb[both]
    idx = rng.integers(0, len(slides), size=(resamples, len(slides)))
    with np.errstate(invalid="ignore", divide="ignore"):
        pooled = xa[idx].sum(1) / na[idx].sum(1) - xb[idx].sum(1) / nb[idx].sum(1)
    pidx = rng.integers(0, len(d), size=(resamples, len(d))) if len(d) else None
    paired = d[pidx].mean(1) if pidx is not None else np.array([np.nan])
    table = [
        [int(xa.sum()), int(na.sum() - xa.sum())],
        [int(xb.sum()), int(nb.sum() - xb.sum())],
    ]
    _, fisher_p = fisher_exact(table)
    nonzero = d[d != 0]
    wil_p = float(wilcoxon(d).pvalue) if len(nonzero) else 1.0
    return {
        "comparison": f"{a} vs {b}",
        "n_items_a": int(na.sum()),
        "n_items_b": int(nb.sum()),
        "share_a": xa.sum() / na.sum() if na.sum() else np.nan,
        "share_b": xb.sum() / nb.sum() if nb.sum() else np.nan,
        "difference": point,
        "ci_lo": float(np.nanpercentile(pooled, 2.5)),
        "ci_hi": float(np.nanpercentile(pooled, 97.5)),
        "paired_slides": int(both.sum()),
        "paired_mean_difference": float(d.mean()) if len(d) else np.nan,
        "paired_ci_lo": float(np.nanpercentile(paired, 2.5)),
        "paired_ci_hi": float(np.nanpercentile(paired, 97.5)),
        "wilcoxon_p": wil_p,
        "fisher_table": str(table),
        "fisher_p": float(fisher_p),
    }


def analyse(
    form: pd.DataFrame, key: pd.DataFrame, config: DictConfig
) -> dict[str, pd.DataFrame]:
    f = normalize(form)
    key = key.rename(columns={"alias": "slide"})
    items = key.merge(
        f.drop(columns=["carcinoma"]), on=["slide", "item"], how="left", validate="1:1"
    )
    assert len(items) == len(key) == len(f), "form and key differ in items"
    items["repeat"] = items["repeat_of_item"].notna()
    truth = np.where(items["true_class"] == "carcinoma", "yes", "no")
    items["agrees"] = np.where(
        items["call"].isin(["yes", "no"]), items["call"] == truth, np.nan
    )

    originals = items[~items["repeat"] & items["reviewed"]]
    rng = np.random.default_rng(config.seed)
    basis = pd.DataFrame(
        [
            slide_bootstrap(originals, a, b, config.resamples, rng)
            for a, b in config.comparisons
        ]
    )

    agree_rows = []
    for s, part in originals.groupby("set"):
        decided = part[part["call"].isin(["yes", "no"])]
        agree_rows.append(
            {
                "set": s,
                "reviewed": len(part),
                "yes": int((part["call"] == "yes").sum()),
                "no": int((part["call"] == "no").sum()),
                "cannot_tell": int((part["call"] == "cannot tell").sum()),
                "agree_with_label": int(decided["agrees"].sum()),
                "agreement_share": decided["agrees"].mean() if len(decided) else np.nan,
                "certainty_mean": part["certainty"].mean(),
                "certainty_median": part["certainty"].median(),
                **{f"{b}_share": part[b].mean() for b in BASIS},
                "annotation_plausible_no": int(
                    (
                        part["annotation_plausible"]
                        .fillna("")
                        .astype(str)
                        .str.strip()
                        .str.lower()
                        == "no"
                    ).sum()
                ),
            }
        )
    agreement = pd.DataFrame(agree_rows)

    rep = items[items["repeat"]].merge(
        items[~items["repeat"]],
        left_on=["slide", "repeat_of_item"],
        right_on=["slide", "item"],
        suffixes=("", "_original"),
        validate="1:1",
    )
    repeats = pd.DataFrame(
        {
            "slide": rep["slide"],
            "item": rep["item"],
            "original_item": rep["item_original"],
            "call": rep["call"],
            "call_original": rep["call_original"],
            "same_call": rep["call"] == rep["call_original"],
            "certainty_difference": rep["certainty"] - rep["certainty_original"],
            **{f"same_{b}": rep[b] == rep[f"{b}_original"] for b in BASIS},
        }
    )
    return {
        "items": items,
        "basis_interior": basis,
        "agreement": agreement,
        "repeats": repeats,
    }


def md_table(df: pd.DataFrame) -> str:
    def cell(v: object) -> str:
        return f"{v:.3f}" if isinstance(v, float) else str(v)

    lines = [
        "| " + " | ".join(map(str, df.columns)) + " |",
        "|" + "---|" * len(df.columns),
    ]
    lines += [
        "| " + " | ".join(cell(v) for v in row) + " |"
        for row in df.itertuples(index=False)
    ]
    return "\n".join(lines)


def markdown(res: dict[str, pd.DataFrame]) -> str:
    out = ["# Blinded review: texture vs shape disagreements", ""]
    for name in ("basis_interior", "agreement", "repeats"):
        out += [f"## {name}", "", md_table(res[name]), ""]
    rep = res["repeats"]
    if len(rep):
        out.append(
            f"Repeat consistency: same carcinoma call on {int(rep['same_call'].sum())} of "
            f"{len(rep)} repeat items."
        )
    out += [
        "",
        "## All items",
        "",
        md_table(res["items"].drop(columns=["slide_id", "x", "y"])),
        "",
    ]
    return "\n".join(out)


@with_cli_args(["+postprocessing=disagreement_review_analysis"])
@hydra.main(config_path="../configs", config_name="postprocessing", version_base=None)
def main(config: DictConfig) -> None:
    OmegaConf.resolve(config)
    review = config.review
    form = pd.read_csv(review.form_csv, dtype=str, keep_default_na=False)
    key = pd.read_csv(review.key_csv)
    results = analyse(form.astype({"item": int}), key, review)
    out = Path(review.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, table in results.items():
        table.to_csv(out / f"{name}.csv", index=False)
    (out / "summary.md").write_text(markdown(results))
    print(out / "summary.md")


if __name__ == "__main__":
    main()
