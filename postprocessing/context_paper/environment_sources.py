# ruff: noqa: N803  (W as in environment_auroc)
"""Information sources in the same surroundings: the position-only model (context paper).

Adds the position-only model to the environment AUROC analysis and compares representations
(positions, outlines, texture) under two evaluations of carcinoma against benign epithelium:
over all pairs, and over the pairs whose two nuclei lie in the same surroundings bin.

Per model: the tables of environment_auroc. Per two models: their paired difference under
both evaluations and the change of that difference between them, on the AUROC scale and on d'.
Stored test predictions only; nuclei, bins, thresholds and slide resamples as environment_auroc.

    python -m postprocessing.context_paper.environment_sources
"""

import json
from itertools import combinations
from pathlib import Path

import hydra
import numpy as np
import pandas as pd
from mlflow.artifacts import download_artifacts
from numpy.typing import NDArray
from omegaconf import DictConfig, OmegaConf
from rationai.mlkit import autolog, with_cli_args
from rationai.mlkit.lightning.loggers import MLFlowLogger
from scipy.special import ndtri

import postprocessing.context_paper.environment_auroc as em
import postprocessing.context_paper.untouched_concepts as uc
from postprocessing.common import results_folder
from postprocessing.context_paper.transplant_concepts import md_table
from postprocessing.privacy import check_private


D_PRIME = "d'"
POOLED, SAME, CHANGE = "pooled", "same surroundings", "same surroundings - pooled"
CONTRAST = "contrast"
SEED_SAME = "same bin, {} bins"
KEYS = {
    "calls": ["population", "grouping", "group", "quantity"],
    "matrix": ["grouping", "carcinoma_group", "benign_group", "quantity"],
    "parts": ["part", "quantity"],
    "matched": ["matching", "target", "grouping", "group", "quantity"],
    "narrow": ["bins", "quantity"],
}
FILES = {
    "calls": "calls_by_surroundings.csv",
    "matrix": "auroc_matrix.csv",
    "parts": "pooled_auroc_parts.csv",
    "matched": "matched_false_positive_rate.csv",
    "narrow": "same_bin_auroc_by_bin_width.csv",
    "levels": "auroc_pooled_and_same_surroundings.csv",
    "advantage": "advantage_pooled_and_same_surroundings.csv",
    "order": "order_of_the_models.csv",
    "seeds": "seeds.csv",
}


# --------------------------------------------------------------------------
# the two evaluations on the two scales
# --------------------------------------------------------------------------


def on_scale(auroc: NDArray, scale: str) -> NDArray:
    """An AUROC on a scale: itself, or d' = sqrt(2) * probit(AUROC)."""
    assert scale in (em.AUROC, D_PRIME), scale
    return auroc if scale == em.AUROC else np.sqrt(2.0) * ndtri(auroc)


def part_vector(stats: list[em.Stat], pair: dict, part: str) -> NDArray:
    """The AUROC of one part of the pooled AUROC of a pair (point value, then the resamples)."""
    hits = [
        v
        for d, v in stats
        if d["part"] == part
        and d["quantity"] == em.AUROC
        and (d["positives"], d["negatives"]) == (pair["positives"], pair["negatives"])
    ]
    assert len(hits) == 1, (part, len(hits))
    return hits[0]


def evaluation_rows(
    info: dict, pooled: NDArray, same: NDArray, level: float
) -> list[dict]:
    """Rows of a quantity under the two evaluations and of its change between them."""
    values = {POOLED: pooled, SAME: same, CHANGE: same - pooled}
    return [
        uc.row({**info, "evaluation": k}, v[0], v[1:], level) for k, v in values.items()
    ]


def scale_rows(
    config: DictConfig,
    info: dict,
    labels: dict[str, str],
    pooled: dict[str, NDArray],
    same: dict[str, NDArray],
) -> dict[str, list[dict]]:
    """Levels of every model, advantages of the contrasts and all pairwise differences."""
    es, level = config.es, float(config.rf.ci_level)
    out: dict[str, list[dict]] = {"levels": [], "advantage": [], "order": []}
    for scale in map(str, es.scales):
        p = {n: on_scale(v, scale) for n, v in pooled.items()}
        s = {n: on_scale(v, scale) for n, v in same.items()}
        base = {**info, "scale": scale}
        for n, label in labels.items():
            out["levels"] += evaluation_rows(
                {**base, "model": label}, p[n], s[n], level
            )
        for c in es.contrasts:
            head = {**base, "contrast": str(c.name), "contrast_role": str(c.role)}
            head |= {"model_a": labels[c.a], "model_b": labels[c.b]}
            out["advantage"] += evaluation_rows(
                head, p[c.a] - p[c.b], s[c.a] - s[c.b], level
            )
        for a, b in combinations(list(es.expected_order), 2):
            head = {**base, "higher_expected": labels[a], "lower_expected": labels[b]}
            out["order"] += evaluation_rows(head, p[a] - p[b], s[a] - s[b], level)
    return out


# --------------------------------------------------------------------------
# checks and sensitivities
# --------------------------------------------------------------------------


def reproduce_check(
    config: DictConfig, t: dict, shared: list[str], resamples: int
) -> dict:
    """The tables of the shared models against the logged run of environment_auroc.

    The intervals are compared only when both runs use the same number of slide resamples.
    """
    es, out = config.es, {}
    first = json.loads(
        Path(download_artifacts(f"{es.first_run_uri}/checks.json")).read_text()
    )
    columns = ["value", "lo", "hi"] if first["resamples"] == resamples else ["value"]
    base = ["radius_um", "model", "positives", "negatives"]
    for table, extra in KEYS.items():
        ref = pd.read_csv(download_artifacts(f"{es.first_run_uri}/{FILES[table]}"))
        keys = [k for k in base if k in ref.columns] + extra
        new = t[table][t[table]["model"].isin(shared)]
        ref = ref[ref["model"].isin(shared)]
        if table == "matched":
            # there the texture models were matched to the texture model with context
            new = new[~((new["regime"] == "texture") & (new["target"] == em.OWN_POINT))]
        both = new.merge(ref, on=keys, suffixes=("", "_ref"))
        assert not new.duplicated(keys).any() and not ref.duplicated(keys).any(), table
        if table == "narrow":
            primary = config.ea.pairs[0]
            expected = int(
                (
                    (new["positives"] == primary.positives)
                    & (new["negatives"] == primary.negatives)
                ).sum()
            )
        else:
            expected = len(new)
        assert len(both) == expected > 0, (table, len(both), expected)
        diffs = {}
        for c in columns:
            x, y = both[c].to_numpy(float), both[f"{c}_ref"].to_numpy(float)
            assert (np.isnan(x) == np.isnan(y)).all(), (table, c)
            diffs[c] = float(np.nanmax(np.abs(x - y)))
        assert max(diffs.values()) <= float(es.reproduce_tolerance), (table, diffs)
        out[table] = {"rows": len(both), "max_abs_diff": diffs}
    return out


def seed_same_bin(
    config: DictConfig, nuc: dict, pops: dict, W: NDArray, models: dict
) -> list[dict]:
    """Each seed alone: the same-bin AUROC of the primary pair with the primary bins."""
    ea, es = config.ea, config.es
    pair = OmegaConf.to_container(ea.pairs[0], resolve=True)
    n_bins, nq = int(es.primary_bins), int(ea.narrow_score_bins)
    part, rows = SEED_SAME.format(n_bins), []
    for r in map(float, config.ut.radii_um):
        for m in models.values():
            scores = {s: p.astype(np.float64) for s, p in m["seeds"].items()}
            vectors = em.same_bin_vectors(nuc, pops, W[:0], r, n_bins, pair, scores, nq)
            values = {s: float(v[em.SAME_BIN_AUROC][0]) for s, v in vectors.items()}
            v = np.array(list(values.values()))
            values |= {
                "mean of the seeds": float(v.mean()),
                "SD of the seeds": float(v.std(ddof=1)),
            }
            rows += [
                {"seed": seed, "part": part, "value": value}
                | {"radius_um": r, "model": m["label"], "regime": m["regime"]}
                for seed, value in values.items()
            ]
        print(f"{r:g} um: same-bin AUROC of the seeds done", flush=True)
    return rows


# --------------------------------------------------------------------------
# the hypotheses and the summary
# --------------------------------------------------------------------------


def pick(frame: pd.DataFrame, r: float, pair: dict, **where: object) -> pd.Series:
    return em.one(em.of_pair(frame, r, pair), **where)


def judge(config: DictConfig, t: dict) -> dict:
    """The stated hypotheses against the tables."""
    ea, es = config.ea, config.es
    r0, radii = float(config.ut.radius_um), list(map(float, config.ut.radii_um))
    primary, foci = (OmegaConf.to_container(p, resolve=True) for p in ea.pairs)
    bins, scales = int(es.primary_bins), list(map(str, es.scales))
    first = str(es.contrasts[0].name)
    labels = {n: str(ea.models[n].label) for n in es.order}

    def adv(r: float, pair: dict, scale: str, evaluation: str) -> list[float]:
        where = {"contrast": first, "scale": scale, "evaluation": evaluation}
        return em.span(pick(t["advantage"], r, pair, bins=bins, **where))

    def same_and_change(r: float, pair: dict) -> dict:
        same = adv(r, pair, em.AUROC, SAME)
        change = {s: adv(r, pair, s, CHANGE) for s in scales}
        return {
            "same_surroundings_difference": same,
            "pooled_difference": adv(r, pair, em.AUROC, POOLED),
            "change": change,
            "same_holds": same[1] > 0,
            "change_holds": all(v[1] > 0 for v in change.values()),
        }

    main = same_and_change(r0, primary)
    out = {
        "same": {k: main[k] for k in ("same_surroundings_difference", "same_holds")},
        "change": {k: main[k] for k in ("pooled_difference", "change", "change_holds")},
    }
    out["same"]["holds"] = out["same"].pop("same_holds")
    out["change"]["holds"] = out["change"].pop("change_holds")

    order = em.of_pair(t["order"], r0, primary)
    order = order[(order["bins"] == bins) & (order["scale"] == em.AUROC)]
    pairs_of_models, reversed_, undecided = [], [], []
    for a, b in combinations(list(es.expected_order), 2):
        where = {"higher_expected": labels[a], "lower_expected": labels[b]}
        p = em.span(em.one(order, evaluation=POOLED, **where))
        s = em.span(em.one(order, evaluation=SAME, **where))
        name = f"{labels[a]} - {labels[b]}"
        pairs_of_models.append({"pair": name, "pooled": p, "same_surroundings": s})
        decided = [v[1] > 0 or v[2] < 0 for v in (p, s)]
        if all(decided) and (p[0] > 0) != (s[0] > 0):
            reversed_.append(name)
        elif not (p[1] > 0 and s[1] > 0):
            undecided.append(name)
    out["order"] = {
        "differences": pairs_of_models,
        "reversed": reversed_,
        "not_above_zero_under_both": undecided,
        "holds": not reversed_ and not undecided,
    }

    parts = em.of_pair(t["parts"], r0, primary)
    n_g = len(config.ut.bins) - 1
    offsets, not_judged = {}, {}
    for d in range(int(es.contradict_offset), n_g):
        row = em.one(parts, model=first, part=em.OFFSET.format(d), quantity=em.AUROC)
        if not np.isfinite(row["value"]):
            continue
        read = row["sparse_pair_share"] <= float(es.contradict_max_sparse_share)
        (offsets if read else not_judged)[f"{d:+d}"] = em.span(row)
    out["contradict"] = {
        "outlines_minus_positions_by_offset": offsets,
        "offsets_with_mostly_sparse_cells_not_judged": not_judged,
        "holds": all(v[2] >= 0 for v in offsets.values()),
    }
    other = [r for r in radii if r != r0]
    out["radius"] = {f"{r:g}": same_and_change(r, primary) for r in other}
    out["radius"]["holds"] = all(
        v["same_holds"] and v["change_holds"] for v in out["radius"].values()
    )
    out["foci"] = same_and_change(r0, foci)
    out["foci"]["holds"] = out["foci"]["same_holds"] and out["foci"]["change_holds"]
    row = em.one(
        em.of_pair(t["levels"], r0, primary),
        bins=bins,
        scale=em.AUROC,
        evaluation=SAME,
        model=labels[str(es.order[0])],
    )
    guess = em.span(row)
    out["guess"] = {
        "position_only_same_surroundings_auroc": guess,
        "inside_0.64_to_0.70": 0.64 <= guess[0] <= 0.70,
    }
    return out


def clean(v: object) -> str:
    return " ".join(str(v).split())


def f3(v: list[float], sign: str = "") -> str:
    return f"{v[0]:{sign}.3f} [{v[1]:{sign}.3f}, {v[2]:{sign}.3f}]"


def verdict(holds: bool) -> str:
    return "held" if holds else "did not hold"


def judged_lines(config: DictConfig, j: dict) -> list[str]:
    es = config.es
    bins = int(es.primary_bins)
    change = j["change"]["change"]
    lines = [
        (
            f"- `same`: {verdict(j['same']['holds'])}. Outlines with context minus positions only "
            f"in the same surroundings ({bins} bins): "
            f"{f3(j['same']['same_surroundings_difference'], '+')}."
        ),
        (
            f"- `change`: {verdict(j['change']['holds'])}. Pooled difference "
            f"{f3(j['change']['pooled_difference'], '+')}; change from pooled to the same "
            "surroundings: "
            + "; ".join(f"{s} {f3(v, '+')}" for s, v in change.items())
            + "."
        ),
    ]
    o = j["order"]
    text = f"- `order`: {verdict(o['holds'])}."
    if o["reversed"]:
        text += (
            " Reversed between the two evaluations: " + "; ".join(o["reversed"]) + "."
        )
    if o["not_above_zero_under_both"]:
        text += (
            " Not above zero under both evaluations: "
            + "; ".join(o["not_above_zero_under_both"])
            + "."
        )
    lines.append(text)
    offsets = j["contradict"]["outlines_minus_positions_by_offset"]
    lines.append(
        f"- `contradict` (secondary): {verdict(j['contradict']['holds'])}. Outlines with context "
        "minus positions only by offset (benign bin - carcinoma bin): "
        + "; ".join(f"{k}: {f3(v, '+')}" for k, v in offsets.items())
        + "."
    )
    for r, v in j["radius"].items():
        if r == "holds":
            continue
        lines.append(
            f"- `radius` (secondary), {r} um: {verdict(j['radius']['holds'])}. Same surroundings "
            f"{f3(v['same_surroundings_difference'], '+')}, pooled "
            f"{f3(v['pooled_difference'], '+')}; change: "
            + "; ".join(f"{s} {f3(c, '+')}" for s, c in v["change"].items())
            + "."
        )
    v = j["foci"]
    lines.append(
        f"- `foci` (secondary): {verdict(v['holds'])}. Same surroundings "
        f"{f3(v['same_surroundings_difference'], '+')}, pooled {f3(v['pooled_difference'], '+')}; "
        "change: "
        + "; ".join(f"{s} {f3(c, '+')}" for s, c in v["change"].items())
        + "."
    )
    g = j["guess"]
    inside = "inside" if g["inside_0.64_to_0.70"] else "outside"
    lines.append(
        "- Guess (not a criterion): the same-bin AUROC of the position-only model is "
        f"{f3(g['position_only_same_surroundings_auroc'])}, {inside} the guessed range of 0.64 "
        "to 0.70."
    )
    return lines


def levels_table(
    t: dict, r: float, pair: dict, labels: list[str], bins: list[int], primary: int
) -> str:
    """Per model: pooled and same-surroundings AUROC, and both on d'."""
    lv = em.of_pair(t["levels"], r, pair)
    narrow = em.of_pair(t["narrow"], r, pair)

    def cell(model: str, scale: str, evaluation: str, n_bins: int) -> pd.Series:
        return em.one(lv, model=model, scale=scale, evaluation=evaluation, bins=n_bins)

    table: dict[str, list] = {"model": [*labels, em.SHARE_SCORE]}
    table["pooled AUROC"] = [
        em.fmt(cell(m, em.AUROC, POOLED, primary)) for m in labels
    ] + ["n/a"]
    for n_bins in bins:
        table[f"same surroundings, {n_bins} bins"] = [
            em.fmt(cell(m, em.AUROC, SAME, n_bins)) for m in labels
        ] + [
            em.fmt(
                em.one(
                    narrow,
                    model=em.SHARE_SCORE,
                    bins=n_bins,
                    quantity=em.SAME_BIN_AUROC,
                )
            )
        ]
    table["d', pooled"] = [
        f"{cell(m, D_PRIME, POOLED, primary)['value']:.2f}" for m in labels
    ] + ["n/a"]
    table[f"d', same surroundings ({primary} bins)"] = [
        f"{cell(m, D_PRIME, SAME, primary)['value']:.2f}" for m in labels
    ] + ["n/a"]
    return md_table(pd.DataFrame(table))


def advantage_table(
    config: DictConfig, t: dict, r: float, pair: dict, n_bins: int
) -> str:
    """Per contrast: pooled advantage, advantage in the same surroundings and the change."""
    adv = em.of_pair(t["advantage"], r, pair)
    adv = adv[adv["bins"] == n_bins]
    rows = []
    for c in config.es.contrasts:
        for scale in map(str, config.es.scales):
            g = adv[(adv["contrast"] == str(c.name)) & (adv["scale"] == scale)]
            rows.append(
                {
                    "advantage of": f"{c.name} [{c.role}]",
                    "scale": scale,
                    "pooled": em.fmt(em.one(g, evaluation=POOLED), "+"),
                    "same surroundings": em.fmt(em.one(g, evaluation=SAME), "+"),
                    "change": em.fmt(em.one(g, evaluation=CHANGE), "+"),
                }
            )
    return md_table(pd.DataFrame(rows))


def offset_table(t: dict, r: float, pair: dict, columns: list[str], n_g: int) -> str:
    parts = em.of_pair(t["parts"], r, pair)
    rows = []
    for d in range(1 - n_g, n_g):
        part = em.OFFSET.format(d)
        share = em.one(parts, model=columns[0], part=part, quantity=em.PAIR_SHARE)
        if not share["value"] > 0:
            continue
        row = {
            "benign bin - carcinoma bin": f"{d:+d}",
            "share of all pairs": f"{100 * share['value']:.4f}%",
            "pairs in sparse cells": f"{100 * share['sparse_pair_share']:.0f}%",
        }
        for m in columns:
            sign = "+" if " over " in m else ""
            row[m] = em.fmt(em.one(parts, model=m, part=part, quantity=em.AUROC), sign)
        rows.append(row)
    return md_table(pd.DataFrame(rows))


def inside_table(t: dict, r: float, pair: dict, columns: list[str]) -> str:
    """The AUROC inside each ten-bin group (the diagonal of the matrix)."""
    matrix = em.of_pair(t["matrix"], r, pair)
    matrix = matrix[(matrix["grouping"] == em.TEN) & (matrix["quantity"] == em.AUROC)]
    matrix = matrix[matrix["carcinoma_group"] == matrix["benign_group"]]
    rows = []
    for g in dict.fromkeys(matrix["carcinoma_group"]):
        sel = matrix[matrix["carcinoma_group"] == g]
        first = em.one(sel, model=columns[0])
        row = {
            "surroundings bin": g,
            "carcinoma nuclei": f"{int(first['nuclei_carcinoma']):,}",
            "benign nuclei": f"{int(first['nuclei_benign']):,}",
            "slides with benign nuclei": int(first["slides_benign"]),
            "read": "no (sparse)" if bool(first["sparse"]) else "yes",
        }
        for m in columns:
            sign = "+" if " over " in m else ""
            row[m] = em.fmt(em.one(sel, model=m), sign)
        rows.append(row)
    return md_table(pd.DataFrame(rows))


def three_table(t: dict, r: float, pair: dict, model: str, groups: list[str]) -> str:
    matrix = em.of_pair(t["matrix"], r, pair)
    matrix = matrix[(matrix["model"] == model) & (matrix["grouping"] == em.THREE)]
    rows = []
    for a in groups:
        row = {"carcinoma in": a}
        for b in groups:
            where = {"carcinoma_group": a, "benign_group": b, "quantity": em.AUROC}
            sign = "+" if " over " in model else ""
            row[f"benign in {b}"] = em.fmt(em.one(matrix, **where), sign)
        rows.append(row)
    return md_table(pd.DataFrame(rows))


def operating_table(
    t: dict, r: float, pair: dict, labels: list[str], groups: list[str], grouping: str
) -> str:
    """Recall and false-positive rate at the own threshold and at the reference model's rate."""
    matched = em.of_pair(t["matched"], r, pair)
    matched = matched[matched["grouping"] == grouping]
    rows = []
    for g in groups:
        for m in labels:
            sel = matched[(matched["model"] == m) & (matched["group"] == g)]

            def pct(
                matching: str, target: str, quantity: str, sel: pd.DataFrame = sel
            ) -> str:
                row = em.one(sel, matching=matching, target=target, quantity=quantity)
                if not np.isfinite(row["value"]):
                    return "n/a"
                return f"{100 * row['value']:.1f}%"

            first = sel.iloc[0]
            rows.append(
                {
                    "surroundings": g,
                    "model": m,
                    "carcinoma nuclei": f"{int(first['nuclei_carcinoma']):,}",
                    "benign nuclei": f"{int(first['nuclei_benign']):,}",
                    "recall, own threshold": pct(em.OWN, "none", em.RECALL),
                    "false-positive rate, own threshold": pct(em.OWN, "none", em.FPR),
                    "recall, one threshold for all benign epithelium": pct(
                        em.WHOLE, em.OWN_POINT, em.RECALL
                    ),
                    "recall, one threshold inside the group": (
                        pct(em.INSIDE, em.OWN_POINT, em.RECALL)
                        if grouping != em.ALL
                        else "as left"
                    ),
                }
            )
    return md_table(pd.DataFrame(rows))


def matched_contrast_table(
    config: DictConfig, t: dict, r: float, pair: dict, bin_labels: list[str]
) -> str:
    """The primary contrast in recall at common false-positive rates inside each bin."""
    first = str(config.es.contrasts[0].name)
    matched = em.of_pair(t["matched"], r, pair)
    matched = matched[
        (matched["model"] == first)
        & (matched["grouping"] == em.TEN)
        & (matched["matching"] == em.INSIDE)
        & (matched["quantity"] == em.RECALL)
    ]
    targets = [em.OWN_POINT, *[f"{float(a):g}" for a in config.ea.fpr_targets]]
    rows = []
    for g in bin_labels:
        sel = matched[matched["group"] == g]
        if bool(sel["sparse"].iloc[0]):
            continue
        row = {"surroundings bin": g}
        for target in targets:
            v = em.one(sel, target=target)
            name = "rate of the reference model" if target == em.OWN_POINT else target
            row[f"at {name}"] = (
                f"{100 * v['value']:+.1f} [{100 * v['lo']:+.1f}, {100 * v['hi']:+.1f}]"
            )
        rows.append(row)
    return md_table(pd.DataFrame(rows))


def seed_table(t: dict, r: float, labels: list[str], parts: list[str]) -> str:
    seeds = t["seeds"][t["seeds"]["radius_um"] == r]
    rows = []
    for m in labels:
        g = seeds[seeds["model"] == m]
        for seed in dict.fromkeys(g["seed"]):
            if str(seed).startswith("SD"):
                continue
            row = {"model": m, "seed": seed}
            for part in parts:
                row[part] = f"{em.one(g, seed=seed, part=part)['value']:.3f}"
            rows.append(row)
    return md_table(pd.DataFrame(rows))


def summary(config: DictConfig, t: dict, checks: dict, nuc: dict) -> str:
    ea, es, ut = config.ea, config.es, config.ut
    r0 = float(ut.radius_um)
    others = [r for r in map(float, ut.radii_um) if r != r0]
    primary, foci = (OmegaConf.to_container(p, resolve=True) for p in ea.pairs)
    labels = [str(ea.models[n].label) for n in es.order]
    bins, pb = list(map(int, es.bins)), int(es.primary_bins)
    shown = [b for b in bins if b in (bins[0], pb)]
    first = str(es.contrasts[0].name)
    position, outline = labels[0], str(ea.models[str(es.reference_model)].label)
    n_g, coarse = len(ut.bins) - 1, list(ea.coarse)
    counts = checks["counts"][f"{r0:g}"]
    lines = [
        "# Information sources in the same surroundings: the position-only model (PANDA Radboud test)",
        "",
        clean(config.metadata.description),
        "",
        "## Stated before the results",
        "",
        *[f"- `{k}`: {clean(v)}" for k, v in es.hypotheses.items()],
        f"- {clean(es.guess)}",
        f"- {clean(es.not_predictions)}",
        *[f"- Reading: {clean(v)}" for v in es.readings],
        f"- {clean(es.decision_rule)}",
        "",
        "## The hypotheses against the results",
        "",
        (
            f"Primary pair ({primary['positives']} against {primary['negatives']}), surroundings "
            f"within {r0:g} um, {pb} bins unless stated."
        ),
        "",
        *judged_lines(config, checks["hypotheses"]),
        "",
        "## 1. Every model under the two evaluations",
        "",
        (
            f"{counts[primary['positives']]['with_surroundings']:,} carcinoma nuclei against "
            f"{counts[primary['negatives']]['with_surroundings']:,} benign epithelial nuclei. "
            "Pooled: all pairs. Same surroundings: only the pairs whose two nuclei lie in the same "
            "bin of the carcinoma share among the other nuclei within the radius. The last row "
            "shows how much the share itself still separates the classes inside a bin. d' = "
            "sqrt(2) probit(AUROC). Intervals: 95 % over the slide resamples."
        ),
        "",
        f"Surroundings within {r0:g} um:",
        "",
        levels_table(t, r0, primary, labels, shown, pb),
        "",
        *[
            line
            for r in others
            for line in (
                f"Surroundings within {r:g} um:",
                "",
                levels_table(t, r, primary, labels, shown, pb),
                "",
            )
        ],
        "## 2. Advantages between representations, pooled and in the same surroundings",
        "",
        (
            "Advantage = value of the first model minus value of the second; change = advantage in "
            "the same surroundings minus pooled advantage; all paired on nuclei and slide "
            "resamples. The two contrasts marked exploratory are not predictions (their point "
            "values were seen before)."
        ),
        "",
        f"Surroundings within {r0:g} um, {pb} bins:",
        "",
        advantage_table(config, t, r0, primary, pb),
        "",
        f"Surroundings within {r0:g} um, {bins[0]} bins:",
        "",
        advantage_table(config, t, r0, primary, bins[0]),
        "",
        *[
            line
            for r in others
            for line in (
                f"Surroundings within {r:g} um, {pb} bins:",
                "",
                advantage_table(config, t, r, primary, pb),
                "",
            )
        ],
        f"## 3. The same with {foci['positives']} as positives",
        "",
        (
            f"{counts[foci['positives']]['with_surroundings']:,} carcinoma nuclei. Surroundings "
            f"within {r0:g} um."
        ),
        "",
        levels_table(t, r0, foci, labels, shown, pb),
        "",
        advantage_table(config, t, r0, foci, pb),
        "",
        "## 4. Across surroundings: by the offset of the two bins",
        "",
        (
            "Ten bins. A negative offset: the carcinoma nucleus lies in the more tumor-rich "
            "surroundings (the surroundings agree with the labels); positive: the surroundings "
            f"contradict the labels. Primary pair, {r0:g} um."
        ),
        "",
        offset_table(t, r0, primary, [position, outline, first], n_g),
        "",
        "Inside each of the ten bins (the pairs of offset 0, bin by bin):",
        "",
        inside_table(t, r0, primary, [position, outline, first]),
        "",
        (
            "Three groups of surroundings (low: share below 0.3; medium; high: 0.7 and above), "
            f"{position}:"
        ),
        "",
        three_table(t, r0, primary, position, coarse),
        "",
        f"{first} (difference of the two matrices):",
        "",
        three_table(t, r0, primary, first, coarse),
        "",
        "## 5. Operating points",
        "",
        (
            "Each model at its own validation threshold, then with its threshold moved so that "
            f"its false-positive rate equals that of the reference model ({outline}) at the "
            "reference model's validation threshold: once over all benign epithelium, once "
            f"inside the group. Primary pair, {r0:g} um."
        ),
        "",
        operating_table(t, r0, primary, labels, [em.ALL], em.ALL),
        "",
        operating_table(t, r0, primary, labels, coarse, em.THREE),
        "",
        (
            f"{first}: difference in recall (percentage points) at a common false-positive rate "
            "inside each bin that holds enough nuclei."
        ),
        "",
        matched_contrast_table(config, t, r0, primary, list(nuc["bin_labels"])),
        "",
        "## 6. Each seed alone",
        "",
        f"Primary pair, {r0:g} um; no intervals.",
        "",
        seed_table(
            t,
            r0,
            labels,
            [em.POOLED, em.SAME, SEED_SAME.format(pb), em.HIGHER, em.LOWER],
        ),
        "",
        "## Checks",
        "",
        *check_lines(config, checks),
        "",
    ]
    return "\n".join(lines)


def check_lines(config: DictConfig, checks: dict) -> list[str]:
    exact = checks["binned_against_exact_auroc"].values()
    rep = checks["reproduces_the_first_run"]
    models = checks["models"]
    position = models[str(config.es.order[0])]
    return [
        (
            "- The four models of run c82a7f81 reproduce its tables: "
            + "; ".join(
                f"{FILES[k]} {v['rows']:,} rows, largest difference "
                f"{max(v['max_abs_diff'].values()):.1e}"
                for k, v in rep.items()
            )
            + ". In that run the texture models were matched to the texture model with context, "
            "so those rows are not compared."
        ),
        (
            "- Binned against exact AUROC (sorted scores), primary pair, all models and radii: "
            f"largest difference {max(v['max_abs_diff_cells_read'] for v in exact):.1e} over the "
            f"cells read, {max(v['pooled_abs_diff'] for v in exact):.1e} for the pooled AUROC."
        ),
        (
            "- Position-only model: validation threshold of the seed-mean probability "
            f"{position['threshold_seed_mean_probability']:.6f} (equal to the thesis groups run); "
            f"overall recall {position['recall_pct']:.2f}% and specificity "
            f"{position['specificity_pct']:.2f}% on all test nuclei reproduce that run within "
            f"{position['max_abs_diff_to_groups_run_pct']:.1e} points."
        ),
        (
            "- The same-bin routine with ten bins against the same-bin part of the ten-bin "
            "matrix: largest difference "
            f"{max(v['max_abs_diff'] for v in checks['narrow_bins_against_the_ten_bins'].values()):.1e}."
        ),
        f"- Nuclei: {checks['nuclei']:,}; slide resamples: {checks['resamples']:,}.",
    ]


# --------------------------------------------------------------------------
# stage
# --------------------------------------------------------------------------


def stage_analyze(config: DictConfig, out: Path) -> None:
    ea, es, ut = config.ea, config.es, config.ut
    level, n_bins = float(config.rf.ci_level), int(ea.score_bins)
    nuc, W = uc.load_nuclei(config)
    pops = em.populations(nuc)
    pairs = OmegaConf.to_container(ea.pairs, resolve=True)
    names = dict.fromkeys(p[k] for p in pairs for k in ("positives", "negatives"))
    checks: dict = {
        "nuclei": len(nuc["slide"]),
        "resamples": int(W.shape[0]),
        "counts": {
            f"{r:g}": {
                "without_surroundings": int((b < 0).sum()),
                **{
                    n: {
                        "nuclei": int(pops[n].sum()),
                        "with_surroundings": int((pops[n] & (b >= 0)).sum()),
                    }
                    for n in names
                },
            }
            for r, b in nuc["bin"].items()
        },
        "settings": {
            "ea": OmegaConf.to_container(ea, resolve=True),
            "es": OmegaConf.to_container(es, resolve=True),
        },
        "binned_against_exact_auroc": {},
    }
    loaded = em.load_models(config, nuc, checks)
    order, ref_name = list(map(str, es.order)), str(es.reference_model)
    assert set(order) == set(loaded) and set(es.expected_order) == set(order)
    models = {n: loaded[n] for n in order}
    labels = {n: m["label"] for n, m in models.items()}
    rows: dict[str, list[dict]] = {k: [] for k in FILES if k != "seeds"}
    pooled: dict[tuple, dict[str, NDArray]] = {}
    for r in map(float, ut.radii_um):
        base = {"radius_um": r}
        stats: dict[str, dict] = {}
        for name in [ref_name, *[n for n in order if n != ref_name]]:
            m = models[name]
            sb, edges = em.score_bins(m["p"], n_bins, [m["threshold"]])
            cut = int(np.searchsorted(edges, m["threshold"])) + 1
            assert edges[cut - 1] == m["threshold"]
            reference = None if name == ref_name else stats[ref_name]["own"]
            stats[name] = em.model_stats(
                config, nuc, pops, W, r, sb, len(edges) + 1, cut, reference
            )
            checks["binned_against_exact_auroc"][f"{name}, {r:g} um"] = em.exact_check(
                config, nuc, pops, r, m["p"], stats[name]
            )
            print(f"{r:g} um, {m['label']}: done", flush=True)
        for name in order:
            info = {**base, "model": labels[name], "regime": models[name]["regime"]}
            for table in em.TABLES:
                em.emit(rows[table], stats[name][table], info, level)
        for c in es.contrasts:
            info = {**base, "model": str(c.name), "regime": CONTRAST}
            for table in em.TABLES:
                em.emit_difference(
                    rows[table], stats[c.a][table], stats[c.b][table], info, level
                )
        info = {**base, "regime": "none"}
        em.emit(
            rows["parts"], stats[ref_name]["rule"], {**info, "model": em.RULE}, level
        )
        inner = [float(v) for v in ut.bins][1:-1]
        sb, edges = em.score_bins(nuc["share"][r].astype(np.float64), n_bins, inner)
        s = em.model_stats(config, nuc, pops, W, r, sb, len(edges) + 1, None)
        for table in ("matrix", "parts"):
            em.emit(rows[table], s[table], {**info, "model": em.SHARE_SCORE}, level)
        del s
        for pair in pairs:
            key = (r, pair["positives"], pair["negatives"])
            pooled[key] = {
                n: part_vector(stats[n]["parts"], pair, em.POOLED) for n in order
            }
        del stats

    nq = int(ea.narrow_score_bins)
    for r in map(float, ut.radii_um):
        share = nuc["share"][r].astype(np.float64)
        scores = {labels[n]: models[n]["p"] for n in order} | {em.SHARE_SCORE: share}
        regime = {labels[n]: models[n]["regime"] for n in order}
        regime[em.SHARE_SCORE] = "none"
        for pair in pairs:
            for nb in map(int, es.bins):
                vectors = em.same_bin_vectors(nuc, pops, W, r, nb, pair, scores, nq)
                info = {"radius_um": r, **pair, "bins": nb, "bin_width": 1 / nb}
                for label, by_quantity in vectors.items():
                    head = {**info, "model": label, "regime": regime[label]}
                    rows["narrow"] += [
                        uc.row({**head, "quantity": q}, v[0], v[1:], level)
                        for q, v in by_quantity.items()
                    ]
                same = {n: vectors[labels[n]][em.SAME_BIN_AUROC] for n in order}
                for c in es.contrasts:
                    d = same[c.a] - same[c.b]
                    head = {**info, "model": str(c.name), "regime": CONTRAST}
                    head["quantity"] = em.SAME_BIN_AUROC
                    rows["narrow"].append(uc.row(head, d[0], d[1:], level))
                key = (r, pair["positives"], pair["negatives"])
                for table, new in scale_rows(
                    config, info, labels, pooled[key], same
                ).items():
                    rows[table] += new
                print(
                    f"{r:g} um, {pair['positives']}, {nb} bins: same surroundings done",
                    flush=True,
                )

    t = {k: pd.DataFrame(v) for k, v in rows.items()}
    seeds = em.seed_rows(config, nuc, pops, models)
    seeds += seed_same_bin(config, nuc, pops, W, models)
    t["seeds"] = pd.DataFrame(seeds)
    checks["narrow_bins_against_the_ten_bins"] = em.narrow_check(config, t)
    shared = [labels[n] for n in order if n in es.shared_models]
    checks["reproduces_the_first_run"] = reproduce_check(
        config, t, shared, int(W.shape[0])
    )
    checks["hypotheses"] = judge(config, t)
    for key, name in FILES.items():
        t[key].to_csv(out / name, index=False)
    (out / "checks.json").write_text(json.dumps(checks, indent=1))
    (out / "summary.md").write_text(summary(config, t, checks, nuc))
    print(json.dumps({k: v for k, v in checks.items() if k != "settings"}, indent=1))


def run_ids(config: DictConfig) -> set[str]:
    """The run ids that may appear in the logged files."""
    return em.run_ids(config) | {str(r) for r in config.es.source_runs}


@with_cli_args(["+postprocessing=context_paper/environment_sources"])
@hydra.main(
    config_path="../../configs", config_name="postprocessing", version_base=None
)
@autolog
def main(config: DictConfig, logger: MLFlowLogger) -> None:
    with results_folder(logger) as out:
        stage_analyze(config, out)
        g = config.gap
        runs = {str(g.model_run), str(g.sae_training_run), str(g.refit_run)}
        runs |= {str(r) for r in config.ut.source_runs}
        check_private(out, run_ids=run_ids(config) | runs)


if __name__ == "__main__":
    main()
