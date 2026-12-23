"""Score level across slides, the same local surroundings and attention variants (context paper).

Per slide of the Radboud test set: where the scores of carcinoma and of benign epithelium lie,
how well they are ranked inside the slide, and what one threshold for all slides gives. Slides
are grouped by their carcinoma share as in the thesis. The richer groups are then reweighted to
the local surroundings of the slides with little carcinoma, and to the tissue up to 1,600 um, to
see how much of the difference between the groups is left, for nine models that differ in their
tokens and in their attention.

Stored test predictions only; nuclei, validation thresholds and slide resamples as
environment_sources. The tables are built in slide_score_tables; only group-level tables are
written.

    python -m postprocessing.context_paper.slide_score_level
"""

import json
from itertools import pairwise
from pathlib import Path

import hydra
import numpy as np
import pandas as pd
from omegaconf import DictConfig, OmegaConf
from rationai.mlkit import autolog, with_cli_args
from rationai.mlkit.lightning.loggers import MLFlowLogger

import postprocessing.context_paper.environment_auroc as em
import postprocessing.context_paper.environment_sources as es
import postprocessing.context_paper.slide_score_tables as tb
import postprocessing.context_paper.untouched_concepts as uc
from postprocessing.common import results_folder
from postprocessing.context_paper.transplant_concepts import md_table
from postprocessing.privacy import check_private


FILES = {
    "slides": "per_slide_by_group.csv",
    "spearman": "spearman_with_slide_share.csv",
    "across": "auroc_across_slide_groups.csv",
    "matched": "matched_local_surroundings.csv",
    "classes": "carcinoma_minus_benign.csv",
    "contrasts": "contrasts_between_models.csv",
    "quality": "matching_quality.csv",
    "seeds": "seeds_point_values.csv",
    "bins": "by_local_bin_and_slide_group.csv",
    "rings": "ring_matching.csv",
    "ring_balance": "ring_balance_and_weights.csv",
    "ring_contrasts": "ring_contrasts_to_the_control.csv",
}
POPULATIONS = (tb.CARCINOMA, tb.BENIGN)


# --------------------------------------------------------------------------
# the predictions
# --------------------------------------------------------------------------


def at_median(frame: pd.DataFrame) -> pd.DataFrame:
    """Rows of the median logit and rows without a quantile (shares called)."""
    return frame[frame["quantile"].isna() | (frame["quantile"] == 0.5)]


def primary_matching(config: DictConfig) -> str:
    return next(str(m.name) for m in config.sl.matchings if m.role == "primary")


def of_groups(frame: pd.DataFrame, ref: str, g: str) -> pd.DataFrame:
    return frame[(frame["reference_group"] == ref) & (frame["richer_group"] == g)]


def judge_matched(config: DictConfig, t: dict, label: dict) -> dict:
    """P1 to P4: the pair (low_group, high_group) at the primary matching."""
    sl, jd = config.sl, config.sl.judged
    low, high, primary = str(sl.low_group), str(sl.high_group), primary_matching(config)
    ref, exact = str(sl.reference_model), str(jd.exact_neighbors)
    called = tb.CALLED.format(tb.COMMON)
    c = of_groups(at_median(t["contrasts"]), low, high)
    c = c[(c["matching"] == primary)]
    c = c[c["model"] == tb.MINUS.format(label[exact], label[ref])]
    cells = {
        f"{population}, {name}": em.span(
            em.one(c, population=population, measure=measure)
        )
        for population in POPULATIONS
        for name, measure in ((tb.SEPARATIONS, tb.LOGIT), ("share called", called))
    }
    out = {
        "P1": {
            "exact_neighbors_minus_proposed": cells,
            "holds": all(v[2] < 0 for v in cells.values()),
        }
    }
    k = of_groups(t["classes"], low, high)
    k = k[k["matching"] == primary]
    mean = {
        n: em.span(
            em.one(k, model=label[n], statistic=tb.CLASS_MEAN, unit=tb.SEPARATIONS)
        )
        for n in label
    }
    plain = mean[str(jd.without_context)]
    out["P2"] = {"mean_shift_left_class_separations": plain, "holds": plain[1] <= 0}
    order, strict = list(map(str, jd.reach_order)), list(map(bool, jd.strict))
    a = t["across"]
    a = a[(a["carcinoma_group"] == low) & (a["benign_group"] == tb.DROP)]
    left = [mean[n][0] for n in order]
    drop = [float(em.one(a, model=label[n])["value"]) for n in order]

    def ordered(values: list[float]) -> bool:
        steps = zip(values[:-1], values[1:], strict, strict=True)
        return all((x < y) if s else (x <= y) for x, y, s in steps)

    out["P3"] = {
        "order": [label[n] for n in order],
        "mean_shift_left_class_separations": left,
        "auroc_drop": drop,
        "left_in_order": ordered(left),
        "drop_in_reverse_order": ordered([-v for v in drop]),
    }
    out["P3"]["holds"] = bool(
        out["P3"]["left_in_order"] and out["P3"]["drop_in_reverse_order"]
    )
    where = {"statistic": tb.CLASSES.format(tb.LEFT), "quantile": 0.5}
    d = em.span(em.one(k, model=label[ref], unit=tb.LOGIT, **where))
    bound = float(jd.same_shift_logits)
    out["P4"] = {
        "carcinoma_minus_benign_left_logits": d,
        "holds": abs(d[0]) <= bound,
        "interval_inside_the_bound": bool(-bound <= d[1] and d[2] <= bound),
    }
    return out


def judge_rings(config: DictConfig, t: dict, label: dict, levels: list[str]) -> dict:
    """R1 to R5: each reference group against high_group, where a statement is allowed."""
    sl, jd = config.sl, config.sl.judged
    high, ref, control = (
        str(sl.high_group),
        str(sl.reference_model),
        str(sl.rings.control),
    )
    lefts = [tb.LEFT_AT.format(name) for name in levels]
    change = tb.CHANGE.format(levels[-1], levels[0])
    share = f"{tb.SHARE_LEFT} after {levels[-1]}"
    minus = tb.MINUS.format(label[ref], label[control])
    r, rc = (
        t[k][t[k]["richer_group"] == high].copy() for k in ("rings", "ring_contrasts")
    )
    stated = r[(r["model"] == label[ref]) & (r["statistic"] == lefts[0])]
    stated = stated[(stated["unit"] == tb.SEPARATIONS) & stated["statement"]]
    cells = [
        (str(x["population"]), str(x["reference_group"])) for _, x in stated.iterrows()
    ]

    def name_of(cell: tuple[str, str]) -> str:
        return f"{cell[0]}, {high} against {cell[1]}"

    def read(frame: pd.DataFrame, model: str, cell: tuple, statistic: str) -> list:
        d = frame[(frame["model"] == model) & (frame["population"] == cell[0])]
        d = d[(d["reference_group"] == cell[1]) & (d["statistic"] == statistic)]
        unit = tb.SHARE if statistic == share else tb.SEPARATIONS
        return em.span(em.one(d, unit=unit))

    def levels_of(model: str, cell: tuple, frame: pd.DataFrame = r) -> dict:
        values = [read(frame, model, cell, s) for s in lefts]
        return {"levels": values, "change": read(frame, model, cell, change)}

    out: dict = {"cells": [name_of(c) for c in cells], "levels": levels}
    by = {c: levels_of(label[ref], c) for c in cells}
    for v in by.values():
        points = [x[0] for x in v["levels"]]
        v["holds"] = all(a > b for a, b in pairwise(points))
    out["R1"] = {"proposed": {name_of(c): v for c, v in by.items()}}
    bound = float(jd.control_bound)
    by = {c: levels_of(label[control], c) for c in cells}
    for v in by.values():
        v["holds"] = all(abs(x[0]) <= bound for x in v["levels"])
        v["control_moves"] = bool(v["change"][1] > 0 or v["change"][2] < 0)
    out["R2"] = {"control": {name_of(c): v for c, v in by.items()}}
    by = {c: levels_of(label[str(jd.without_context)], c) for c in cells}
    for v in by.values():
        v["holds"] = bool(v["change"][1] <= 0 <= v["change"][2])
    out["R3"] = {"without_context": {name_of(c): v for c, v in by.items()}}
    last = {c: {n: read(r, label[n], c, lefts[-1])[0] for n in label} for c in cells}
    most = str(jd.keeps_most)
    by = {}
    for c in cells:
        models = {n: levels_of(label[n], c) for n in map(str, jd.decrease_like)}
        decrease = {
            label[n]: v["levels"][-1][0] < v["levels"][0][0] for n, v in models.items()
        }
        others = [v for n, v in last[c].items() if n != most]
        by[name_of(c)] = {
            "decrease": decrease,
            "last_level": {label[n]: v for n, v in last[c].items()},
            "most_at_the_last_level": bool(last[c][most] > max(others)),
        }
        by[name_of(c)]["holds"] = bool(
            all(decrease.values()) and by[name_of(c)]["most_at_the_last_level"]
        )
    out["R4"] = {"by_cell": by}
    # R5: the mean of both classes where both allow a statement, else the class that does
    by, limit = {}, float(jd.share_left_max)
    for g in dict.fromkeys(c[1] for c in cells):
        populations = [c[0] for c in cells if c[1] == g]
        population = tb.BOTH if tb.BOTH in populations else populations[0]
        cell = (population, g)
        v = {
            "share_left": read(r, label[ref], cell, share),
            "share_left_minus_control": read(rc, minus, cell, share),
            "levels_minus_control": levels_of(minus, cell, rc),
        }
        v["holds"] = bool(v["share_left"][0] <= limit)
        by[name_of(cell)] = v
    out["R5"] = {"proposed": by}
    for key in ("R1", "R2", "R3", "R4", "R5"):
        (cells_of,) = out[key].values()
        out[key]["holds"] = bool(cells_of) and all(
            v["holds"] for v in cells_of.values()
        )
    return out


def judge(config: DictConfig, t: dict, models: dict, checks: dict) -> dict:
    """The predictions written before the checks, judged from the tables by the stated rules."""
    label = {n: m["label"] for n, m in models.items()}
    out = judge_matched(config, t, label)
    return out | {"rings": judge_rings(config, t, label, checks["rings"]["levels"])}


# --------------------------------------------------------------------------
# summary
# --------------------------------------------------------------------------


def clean(v: object) -> str:
    return " ".join(str(v).split())


def number(value: float, digits: int, sign: str = "") -> str:
    """A rounded number; a value that rounds to zero carries no minus sign."""
    if not np.isfinite(value):
        return "n/a"
    return f"{round(value, digits) + 0.0:{sign}.{digits}f}"


def cell(r: pd.Series, digits: int = 2, scale: float = 1.0, sign: str = "") -> str:
    if not np.isfinite(r["value"]):
        return "n/a"
    v, lo, hi = (scale * float(r[k]) for k in ("value", "lo", "hi"))
    return f"{number(v, digits, sign)} [{number(lo, digits, sign)}, {number(hi, digits, sign)}]"


def span(v: list[float], digits: int = 2, scale: float = 1.0, sign: str = "+") -> str:
    return cell(
        pd.Series(dict(zip(("value", "lo", "hi"), v, strict=True))), digits, scale, sign
    )


def shown(unit: str) -> tuple[int, float]:
    """Digits and scale of a unit in the summary (rates in per cent)."""
    if unit == tb.RATE:
        return 1, 100.0
    return (3, 1.0) if unit == "AUROC" else (2, 1.0)


def verdict(holds: bool) -> str:
    return "held" if holds else "did not hold"


def yes(value: bool) -> str:
    return "yes" if value else "no"


def judged_lines(config: DictConfig, j: dict) -> list[str]:
    sl, jd, rg = config.sl, config.sl.judged, j["rings"]
    pair = f"{sl.high_group} against {sl.low_group}"
    p1, p3 = j["P1"]["exact_neighbors_minus_proposed"], j["P3"]
    lines = [
        (
            f"- P1: {verdict(j['P1']['holds'])}. RPV - proposed, difference left ({pair}): "
            + "; ".join(
                f"{k} {span(v, 1, 100.0) if 'called' in k else span(v)}"
                + (" points" if "called" in k else "")
                for k, v in p1.items()
            )
            + "."
        ),
        (
            f"- P2: {verdict(j['P2']['holds'])}. Without context, mean of the two shifts left: "
            f"{span(j['P2']['mean_shift_left_class_separations'])} class separations."
        ),
        (
            f"- P3: {verdict(p3['holds'])}. Mean of the two shifts left (class separations) and "
            "drop of the AUROC, in the predicted order: "
            + "; ".join(
                f"{m} {number(a, 2, '+')} and {number(b, 3, '+')}"
                for m, a, b in zip(
                    p3["order"],
                    p3["mean_shift_left_class_separations"],
                    p3["auroc_drop"],
                    strict=True,
                )
            )
            + f". What is left is in the predicted order: {yes(p3['left_in_order'])}; the "
            f"drop in the reverse order: {yes(p3['drop_in_reverse_order'])}."
        ),
        (
            f"- P4: {verdict(j['P4']['holds'])} for the point value. Proposed model, shift of "
            "the carcinoma - shift of the benign epithelium left at the median: "
            f"{span(j['P4']['carcinoma_minus_benign_left_logits'])} logits; the interval lies "
            f"inside +-{float(jd.same_shift_logits):g} logits: "
            f"{yes(j['P4']['interval_inside_the_bound'])}."
        ),
        (
            "- Ring predictions, judged on: "
            + ("; ".join(rg["cells"]) if rg["cells"] else "no population and pair")
            + ". Values in class separations at the levels "
            + ", ".join(rg["levels"])
            + "."
        ),
    ]

    def by_cell(cells: dict) -> str:
        return "; ".join(
            f"{name}: "
            + ", ".join(number(x[0], 2, "+") for x in v["levels"])
            + f", change {span(v['change'])}"
            for name, v in cells.items()
        )

    r4 = rg["R4"]["by_cell"]
    flat = [
        f"{m} ({n})" for n, v in r4.items() for m, d in v["decrease"].items() if not d
    ]
    lower = [n for n, v in r4.items() if not v["most_at_the_last_level"]]
    lines += [
        f"- R1: {verdict(rg['R1']['holds'])}. Proposed model. {by_cell(rg['R1']['proposed'])}.",
        (
            f"- R2: {verdict(rg['R2']['holds'])}. Control (RPV), bound "
            f"{float(jd.control_bound):g}. {by_cell(rg['R2']['control'])}. The control changes "
            "with the rings (interval of its change excludes zero) for: "
            + (
                "; ".join(
                    n for n, v in rg["R2"]["control"].items() if v["control_moves"]
                )
                or "none"
            )
            + "."
        ),
        (
            f"- R3: {verdict(rg['R3']['holds'])}. Without context. "
            f"{by_cell(rg['R3']['without_context'])}."
        ),
        (
            f"- R4: {verdict(rg['R4']['holds'])}. Without a decrease from the first to the "
            f"last level: {'; '.join(flat) or 'none'}. Dense does not keep the most at the "
            f"last level for: {'; '.join(lower) or 'none'}."
        ),
        (
            f"- R5: {verdict(rg['R5']['holds'])}. Proposed model, share left after both rings "
            f"(at most {float(jd.share_left_max):g} predicted): "
            + "; ".join(
                f"{name}: {span(v['share_left'], 2, 1.0, '')}, proposed - control "
                + ", ".join(
                    number(x[0], 2, "+") for x in v["levels_minus_control"]["levels"]
                )
                + f" (share left {span(v['share_left_minus_control'], 2, 1.0, '')})"
                for name, v in rg["R5"]["proposed"].items()
            )
            + "."
        ),
    ]
    return lines


def points_table(checks: dict) -> str:
    rows = []
    for p in checks["operating_points"].values():
        row = {"model": p["label"], "seeds": p["seeds"]}
        row["pooled AUROC"] = number(p["pooled_auroc"], 4)
        for point in (tb.VALIDATION, tb.COMMON):
            v = p.get(point)
            row[f"{point}: threshold"] = number(v["threshold"], 4) if v else ""
            row[f"{point}: recall (%)"] = (
                number(100 * v["pooled_recall"], 1) if v else ""
            )
            row[f"{point}: false positives (%)"] = (
                number(100 * v["pooled_false_positive_rate"], 1) if v else ""
            )
        rows.append(row)
    return md_table(pd.DataFrame(rows))


def design_table(config: DictConfig, t: pd.DataFrame, labels: list[str]) -> str:
    """The models next to each other at the common false-positive rate (group medians)."""
    low, high = str(config.sl.low_group), str(config.sl.high_group)
    columns = {}
    for name, q in (
        ("recall (%)", tb.RECALL.format(tb.COMMON)),
        ("false positives (%)", tb.FPR.format(tb.COMMON)),
        ("AUROC inside the slide", tb.AUROC),
        ("recall at the best threshold of the slide (%)", tb.BEST_RECALL),
    ):
        columns |= {f"{name}, {g} slides": (q, g) for g in (low, high)}
    rows = []
    for label in labels:
        row = {"model": label}
        for name, (q, g) in columns.items():
            unit = tb.unit_of(q)
            digits, scale = shown(unit)
            r = em.one(t, model=label, quantity=q, group=g, unit=unit)
            row[name] = number(scale * r["value"], digits)
        rows.append(row)
    return md_table(pd.DataFrame(rows))


def slide_table(config: DictConfig, t: pd.DataFrame, model: str) -> str:
    sl = config.sl
    groups, low, high = (
        list(map(str, sl.reported_groups)),
        str(sl.low_group),
        str(sl.high_group),
    )
    d = t[t["model"] == model]
    rows = []
    for q in dict.fromkeys(d[d["group"] == low]["quantity"]):
        unit = tb.unit_of(q)
        digits, scale = shown(unit)
        row = {"quantity": q + (" (%)" if unit == tb.RATE else "")}
        for g in groups:
            r = em.one(d, quantity=q, group=g, unit=unit)
            row[g] = number(scale * r["value"], digits)
        r = em.one(d, quantity=q, group=f"{high} - {low}", unit=unit)
        row[f"{high} - {low}"] = cell(r, digits, scale, "+")
        rows.append(row)
    return md_table(pd.DataFrame(rows))


def common_scale_table(config: DictConfig, t: pd.DataFrame, labels: list[str]) -> str:
    sl = config.sl
    gap = f"{sl.high_group} - {sl.low_group}"
    columns = {
        "carcinoma, median logit (class separations)": (
            tb.MEDIAN.format(tb.CARCINOMA),
            tb.SEPARATIONS,
        ),
        "benign epithelium, median logit (class separations)": (
            tb.MEDIAN.format(tb.BENIGN),
            tb.SEPARATIONS,
        ),
        "recall (points)": (tb.RECALL.format(tb.COMMON), tb.RATE),
        "false-positive rate (points)": (tb.FPR.format(tb.COMMON), tb.RATE),
        "AUROC inside the slide": (tb.AUROC, "AUROC"),
    }
    rows = []
    for label in labels:
        row = {"model": label}
        for name, (q, unit) in columns.items():
            r = em.one(t, model=label, quantity=q, group=gap, unit=unit)
            digits, scale = shown(unit)
            row[name] = cell(r, digits, scale, "+")
        rows.append(row)
    return md_table(pd.DataFrame(rows))


def spearman_table(t: pd.DataFrame, labels: list[str]) -> str:
    rows = []
    for q in dict.fromkeys(t["quantity"]):
        row = {"quantity": q}
        for label in labels:
            d = t[(t["model"] == label) & (t["quantity"] == q)]
            row[label] = "" if d.empty else cell(d.iloc[0], 2, 1.0, "+")
        rows.append(row)
    return md_table(pd.DataFrame(rows))


def across_table(config: DictConfig, t: pd.DataFrame, labels: list[str]) -> str:
    sl = config.sl
    low, high = str(sl.low_group), str(sl.high_group)
    rows = []
    for label in labels:
        d = t[(t["model"] == label) & (t["carcinoma_group"] == low)]
        row = {"model": label}
        row["same slide (mean)"] = cell(em.one(d, benign_group=tb.SAME_SLIDE), 3)
        for g in map(str, sl.reported_groups):
            value = em.one(d, benign_group=g)
            row[f"{g} slides"] = (
                cell(value, 3) if g in (low, high) else number(value["value"], 3)
            )
        row[f"{high} - {low}"] = cell(em.one(d, benign_group=tb.DROP), 3, 1.0, "+")
        rows.append(row)
    return md_table(pd.DataFrame(rows))


def contrast_lines(t: pd.DataFrame, labels: list[str]) -> str:
    """One line per contrast between models of a table with one row per contrast."""
    d = t[~t["model"].isin(labels)]
    return md_table(
        pd.DataFrame(
            [
                {"contrast": r["model"], "difference": cell(r, 3, 1.0, "+")}
                for _, r in d.iterrows()
            ]
        )
    )


def matched_table(
    t: pd.DataFrame, labels: list[str], matching: str, ref: str, g: str, measure: str
) -> str:
    d = of_groups(at_median(t), ref, g)
    d = d[(d["matching"] == matching) & (d["measure"] == measure)]
    unit = tb.LOGIT if measure == tb.LOGIT else tb.RATE
    digits, scale = shown(unit)
    rows = []
    for population in POPULATIONS:
        for label in labels:
            p = d[(d["population"] == population) & (d["model"] == label)]
            if p.empty:
                continue
            row = {"population": population, "model": label}
            for name, key in (
                (f"{ref} slides", tb.REFERENCE),
                (f"{g} slides", tb.RICHER),
                (f"{g} slides, same local surroundings", tb.REWEIGHTED),
            ):
                value = em.one(p, statistic=key, unit=unit)["value"]
                row[name] = number(scale * value, digits)
            row["difference"] = cell(
                em.one(p, statistic=tb.DIFFERENCE, unit=unit), digits, scale, "+"
            )
            row["difference left"] = cell(
                em.one(p, statistic=tb.LEFT, unit=unit), digits, scale, "+"
            )
            if measure == tb.LOGIT:
                row["left, class separations"] = cell(
                    em.one(p, statistic=tb.LEFT, unit=tb.SEPARATIONS), 2, 1.0, "+"
                )
            row["share left"] = cell(em.one(p, statistic=tb.SHARE_LEFT), 2)
            rows.append(row)
    return md_table(pd.DataFrame(rows))


def shift_table(t: dict, labels: list[str], matching: str, ref: str, g: str) -> str:
    """Per model: what is left for each class, their difference and their mean."""
    m = of_groups(at_median(t["matched"]), ref, g)
    m = m[(m["matching"] == matching) & (m["measure"] == tb.LOGIT)]
    m = m[m["statistic"] == tb.LEFT]
    k = of_groups(t["classes"], ref, g)
    k = k[k["matching"] == matching]
    rows = []
    for label in labels:
        row = {"model": label}
        for population in POPULATIONS:
            for unit in (tb.LOGIT, tb.SEPARATIONS):
                r = em.one(m, model=label, population=population, unit=unit)
                row[f"{population}, left ({unit})"] = cell(r, 2, 1.0, "+")
        where = {"statistic": tb.CLASSES.format(tb.LEFT), "quantile": 0.5}
        r = em.one(k, model=label, unit=tb.LOGIT, **where)
        row["carcinoma - benign epithelium, left (logit)"] = cell(r, 2, 1.0, "+")
        r = em.one(k, model=label, statistic=tb.CLASS_MEAN, unit=tb.SEPARATIONS)
        row["mean of both (class separations)"] = cell(r, 2, 1.0, "+")
        rows.append(row)
    return md_table(pd.DataFrame(rows))


def quantile_table(
    config: DictConfig, t: dict, label: str, matching: str, ref: str, g: str
) -> str:
    m = of_groups(t["matched"], ref, g)
    m = m[(m["matching"] == matching) & (m["measure"] == tb.LOGIT)]
    m = m[(m["model"] == label) & (m["unit"] == tb.LOGIT)]
    k = of_groups(t["classes"], ref, g)
    k = k[(k["matching"] == matching) & (k["model"] == label) & (k["unit"] == tb.LOGIT)]
    rows = []
    for q in map(float, config.sl.quantiles):
        row = {"quantile of the logit": f"{q:g}"}
        for population in POPULATIONS:
            p = m[(m["population"] == population) & (m["quantile"] == q)]
            for name in (tb.DIFFERENCE, tb.LEFT):
                row[f"{population}: {name}"] = cell(
                    em.one(p, statistic=name), 2, 1.0, "+"
                )
        r = em.one(k, statistic=tb.CLASSES.format(tb.LEFT), quantile=q)
        row["carcinoma - benign epithelium, left"] = cell(r, 2, 1.0, "+")
        rows.append(row)
    return md_table(pd.DataFrame(rows))


def left_table(t: pd.DataFrame, label: str, ref: str, point: str) -> str:
    """Difference left for one model: every matching and richer group."""
    d = at_median(t)
    d = d[(d["model"] == label) & (d["reference_group"] == ref)]
    d = d[d["statistic"] == tb.LEFT]
    rows = []
    for population in dict.fromkeys(d["population"]):
        for matching in dict.fromkeys(d["matching"]):
            p = d[(d["population"] == population) & (d["matching"] == matching)]
            for g in dict.fromkeys(p["richer_group"]):
                row = {
                    "population": population,
                    "matching": matching,
                    "richer group": g,
                }
                where = {"richer_group": g, "measure": tb.CALLED.format(point)}
                r = em.one(p, unit=tb.RATE, **where)
                row["called carcinoma, left (points)"] = cell(r, 1, 100.0, "+")
                r = em.one(p, richer_group=g, measure=tb.LOGIT, unit=tb.LOGIT)
                row["median logit, left"] = cell(r, 2, 1.0, "+")
                r = em.one(p, richer_group=g, measure=tb.LOGIT, unit=tb.SEPARATIONS)
                row["left, class separations"] = cell(r, 2, 1.0, "+")
                rows.append(row)
    return md_table(pd.DataFrame(rows))


def contrast_table(t: pd.DataFrame, matching: str, ref: str, g: str) -> str:
    d = of_groups(at_median(t), ref, g)
    d = d[d["matching"] == matching]
    called = tb.CALLED.format(tb.COMMON)
    rows = []
    for model in dict.fromkeys(d["model"]):
        row = {"contrast": model}
        for population in POPULATIONS:
            p = d[(d["model"] == model) & (d["population"] == population)]
            row[f"{population}: left, class separations"] = cell(
                em.one(p, measure=tb.LOGIT), 2, 1.0, "+"
            )
            row[f"{population}: called, left (points)"] = cell(
                em.one(p, measure=called), 1, 100.0, "+"
            )
        rows.append(row)
    return md_table(pd.DataFrame(rows))


def quality_table(t: pd.DataFrame, matching: str) -> str:
    d = t[t["matching"] == matching]
    rows = [
        {
            "population": r["population"],
            "reference group": r["reference_group"],
            "richer group": r["richer_group"],
            "slides (reference, richer)": f"{r['reference_slides']}, {r['richer_slides']}",
            "richer slides with weight": r["richer_slides_with_weight"],
            "effective richer slides": number(r["effective_richer_slides"], 1),
            "weight of the heaviest slide (%)": number(
                100 * r["largest_weight_share_of_one_slide"], 1
            ),
            "weight of the ten heaviest (%)": number(
                100 * r["weight_share_of_ten_heaviest_slides"], 1
            ),
            "coverage of the reference": number(r["coverage_of_reference"], 3),
            "richer weight in the reference's strata": number(
                r["richer_weight_in_strata_of_the_reference"], 3
            ),
        }
        for _, r in d.iterrows()
    ]
    return md_table(pd.DataFrame(rows))


def seed_table(t: pd.DataFrame) -> str:
    rows = []
    for _, r in t.iterrows():
        row = {"model": r["model"], "seed (run)": r["seed_run"]}
        row["class separation (logit)"] = number(r["class_separation"], 2)
        for population in POPULATIONS:
            row[f"{population}: left (class separations)"] = number(
                r[f"{population}: difference left (class separations)"], 2, "+"
            )
            row[f"{population}: called, left (points)"] = number(
                100 * r[f"{population}: called, difference left"], 1, "+"
            )
        rows.append(row)
    return md_table(pd.DataFrame(rows))


def bin_table(config: DictConfig, t: pd.DataFrame, label: str, population: str) -> str:
    groups = list(map(str, config.sl.reported_groups))
    called = tb.CALLED.format(tb.COMMON)
    d = t[(t["model"] == label) & (t["population"] == population)]
    rows = []
    for b in dict.fromkeys(d["bin"]):
        row = {"local bin": b}
        for g in (groups[0], groups[-1]):
            p = d[(d["bin"] == b) & (d["slide_group"] == g)]
            if p.empty:
                row |= {
                    f"{g}: nuclei (slides)": "0",
                    f"{g}: median logit": "",
                    f"{g}: called (%)": "",
                }
                continue
            first = p.iloc[0]
            row[f"{g}: nuclei (slides)"] = (
                f"{int(first['nuclei']):,} ({int(first['slides'])})"
            )
            row[f"{g}: median logit"] = cell(
                em.one(p, quantity=tb.MEDIAN_LOGIT), 2, 1.0, "+"
            )
            row[f"{g}: called (%)"] = cell(em.one(p, quantity=called), 1, 100.0)
        rows.append(row)
    return md_table(pd.DataFrame(rows))


def statement_table(checks: dict) -> str:
    rows = []
    for key, v in checks["rings"]["statement"].items():
        population, ref, g = key.split(" | ")
        rows.append(
            {
                "population": population,
                "reference group": ref,
                "richer group": g,
                "reference weight in the common strata": number(
                    v["reference_coverage"], 3
                ),
                "richer weight in the common strata": number(v["richer_share"], 3),
                "effective richer slides, all rings matched": number(
                    v["effective_slides"], 1
                ),
                "statement": "yes" if v["statement"] else "no",
            }
        )
    return md_table(pd.DataFrame(rows))


def ring_table(
    t: pd.DataFrame, labels: list[str], levels: list[str], where: dict, unit: str
) -> str:
    """Per model (or contrast): what is left at every level, in one unit."""
    d = t[t["unit"] == unit]
    for k, v in where.items():
        d = d[d[k] == v]
    digits, scale = shown(unit)
    rows = []
    for label in labels:
        p = d[d["model"] == label]
        if p.empty:
            continue
        row = {"model": label}
        names = {
            f"within {levels[0].split()[1]} um, all nuclei": tb.ALL_NUCLEI.format(
                levels[0].split()[1]
            )
        }
        if (p["statistic"] == tb.SAME_NUCLEI).any():
            names["not matched, same nuclei"] = tb.SAME_NUCLEI
        names |= {name: tb.LEFT_AT.format(name) for name in levels}
        names["change, last against first level"] = tb.CHANGE.format(
            levels[-1], levels[0]
        )
        for name, statistic in names.items():
            row[name] = cell(em.one(p, statistic=statistic), digits, scale, "+")
        rows.append(row)
    return md_table(pd.DataFrame(rows))


def balance_table(t: pd.DataFrame, population: str, ref: str, g: str) -> str:
    d = of_groups(t, ref, g)
    d = d[d["population"] == population]
    shares = [c for c in d.columns if c.startswith("mean carcinoma share")]
    rows = []
    for _, r in d.iterrows():
        row = {"nuclei compared": r["sample"]}
        row["slides with weight"] = r["slides_with_weight"]
        row["effective slides"] = number(r["effective_slides"], 1)
        row["heaviest slide (%)"] = number(
            100 * r["largest_weight_share_of_one_slide"], 1
        )
        row |= {c: number(r[c], 3) for c in shares}
        rows.append(row)
    return md_table(pd.DataFrame(rows))


def ring_lines(
    config: DictConfig, t: dict, checks: dict, labels: list[str]
) -> list[str]:
    sl, levels = config.sl, checks["rings"]["levels"]
    high, control = str(sl.high_group), str(sl.rings.control)
    control_label = checks["operating_points"][control]["label"]
    minus = [tb.MINUS.format(label, control_label) for label in labels]
    empty = checks["rings"]["nuclei_without_nuclei"]
    lines = [
        "## 9. Secondary: the tissue between the radii matched as well (rings)",
        "",
        (
            f"{checks['rings']['strata']:,} nested strata; every level is read on the same "
            "nuclei (the strata of the finest level that both slide groups occupy); all models "
            "at the common false-positive rate. Nuclei without other nuclei: "
            + "; ".join(f"{k} {v:,}" for k, v in empty.items())
            + "."
        ),
        "",
        (
            "Overlap and the rule for a statement (at least "
            f"{float(sl.rings.min_reference_coverage):g} of the reference group's weight in the "
            f"common strata and at least {float(sl.rings.min_effective_slides):g} effective "
            "slides of the richer group after all rings are matched):"
        ),
        "",
        statement_table(checks),
        "",
    ]
    for ref in map(str, sl.references):
        if ref == high:
            continue
        for population in (*POPULATIONS, tb.BOTH):
            where = {"population": population, "reference_group": ref}
            where |= {"richer_group": high}
            d = t["rings"]
            d = d[(d["population"] == population) & (d["reference_group"] == ref)]
            stated = bool(d[d["richer_group"] == high]["statement"].iloc[0])
            lines += [
                f"### {population}, {high} against {ref} slides"
                + ("" if stated else " (no statement: overlap too small)"),
                "",
                "Difference left in class separations.",
                "",
                ring_table(t["rings"], labels, levels, where, tb.SEPARATIONS),
                "",
                f"Every model - the control ({control_label}), class separations.",
                "",
                ring_table(t["ring_contrasts"], minus, levels, where, tb.SEPARATIONS),
                "",
            ]
            if population == tb.BOTH:
                continue
            lines += [
                "Share called carcinoma, difference left in percentage points.",
                "",
                ring_table(t["rings"], labels, levels, where, tb.RATE),
                "",
                (
                    "Mean carcinoma share around the nuclei compared, and the slides that "
                    "carry the weight (point values)."
                ),
                "",
                balance_table(t["ring_balance"], population, ref, high),
                "",
            ]
    return lines


def check_lines(config: DictConfig, checks: dict) -> list[str]:
    counts = checks["slides"]
    chance = checks["slides_without_a_threshold_better_than_chance"]
    reference = checks["operating_points"][str(config.sl.reference_model)]
    return [
        (
            "- Slides with carcinoma per group equal the thesis table "
            f"({', '.join(str(c['slides_with_carcinoma']) for c in counts.values())})."
        ),
        "- Group medians of the unresampled slides equal numpy's median (asserted).",
        (
            "- Common false-positive rate: "
            f"{100 * checks['common_false_positive_rate']:.4f} %. For the reference model the "
            "quantile of its benign epithelium at that rate is "
            f"{checks['common_rate_threshold_of_the_reference_as_a_quantile']:.6f}, its "
            f"validation threshold {reference[tb.VALIDATION]['threshold']:.6f}."
        ),
        (
            "- Slides on which no threshold is better than chance (best threshold set to the "
            "largest score): "
            + ("; ".join(f"{n} {c}" for n, c in chance.items() if c) or "none")
            + "."
        ),
        (
            "- Median from the logit histogram against the exact weighted median, primary "
            "matching: largest difference "
            f"{max(checks['histogram_against_exact_median'].values()):.3f} logits."
        ),
        (
            "- Binned against exact AUROC across slide groups: largest difference "
            f"{max(checks['binned_against_exact_auroc_across_groups'].values()):.1e}."
        ),
        (
            "- Coverage of a reference group by a richer group, smallest over all "
            f"matchings and models: {min(checks['coverage'].values()):.3f}; over all "
            f"resamples too: {min(checks['coverage_min'].values()):.3f}."
        ),
        (
            "- Ring counts: the share within the first radius equals the stored share for "
            "every nucleus (asserted)."
        ),
        f"- Nuclei: {checks['nuclei']:,}; slide resamples: {checks['resamples']:,}.",
    ]


def summary(config: DictConfig, t: dict, checks: dict, models: dict) -> str:
    sl = config.sl
    order = list(map(str, sl.order))
    labels = [m["label"] for m in models.values()]
    first = [models[n]["label"] for n in order]
    low, high = str(sl.low_group), str(sl.high_group)
    primary, ref = primary_matching(config), str(sl.references[0])
    proposed = models[str(sl.reference_model)]["label"]
    exact = models[str(sl.judged.exact_neighbors)]["label"]
    counts = checks["slides"]
    regimes = [tb.CONTEXT_MINUS_SELF.format(r) for r in sl.regimes]
    variants = [tb.MINUS.format(models[str(n)]["label"], proposed) for n in sl.variants]
    separation = "; ".join(
        f"{label} "
        f"{em.one(t['slides'], model=label, quantity=tb.SEPARATION, group=tb.EVERY)['value']:.2f}"
        for label in labels
    )
    lines = [
        (
            "# Score level across slides, the same local surroundings and attention variants "
            "(PANDA Radboud test)"
        ),
        "",
        clean(config.metadata.description),
        "",
        "## What was known and what is new",
        "",
        clean(sl.known),
        "",
        clean(sl.new),
        "",
        "## The predictions written before the checks",
        "",
        clean(sl.predictions.written),
        "",
        *[f"- {k}: {clean(sl.predictions[k])}" for k in sl.predictions if k[0] in "PR"],
        "",
        f"What each outcome decides: {clean(sl.predictions.outcomes)}",
        "",
        "Judged from the tables of this run:",
        "",
        *judged_lines(config, checks["predictions"]),
        "",
        "## Slides and operating points",
        "",
        md_table(
            pd.DataFrame(
                [{"carcinoma share of the slide": g, **c} for g, c in counts.items()]
            ).rename(
                columns={
                    "slides_with_carcinoma": "slides with carcinoma (as the thesis)",
                    "usable_slides": (
                        f"with at least {int(sl.min_nuclei)} nuclei of each population"
                    ),
                }
            )
        ),
        "",
        (
            "Thresholds (probability) with the pooled recall and false-positive rate over the "
            "carcinoma outside small foci and the benign epithelium of all test slides, and "
            "the pooled AUROC of the two."
        ),
        "",
        points_table(checks),
        "",
        "## 1. Per slide, by the carcinoma share of the slide",
        "",
        (
            f"Medians over the usable slides of a group at the common false-positive rate "
            f"({100 * checks['common_false_positive_rate']:.1f} % over all benign epithelium)."
        ),
        "",
        design_table(config, t["slides"], labels),
        "",
        (
            "Every quantity per model; the last column is the difference between the two "
            "outer groups with its 95 % interval."
        ),
        "",
    ]
    for label in labels:
        lines += [f"### {label}", "", slide_table(config, t["slides"], label), ""]
    lines += [
        f"## 2. The difference {high} - {low} on scales that can be compared between models",
        "",
        (
            "Logits in units of the model's class separation (median over all usable slides of "
            f"the slide's median carcinoma logit - median benign logit: {separation} logits), "
            "rates in percentage points at the common false-positive rate."
        ),
        "",
        common_scale_table(config, t["slides"], labels + regimes + variants),
        "",
        "## 3. Rank correlation with the carcinoma share of the slide",
        "",
        f"Spearman over the {checks['usable_slides']} usable slides.",
        "",
        spearman_table(t["spearman"], labels),
        "",
        "## 4. Ranking across slide groups",
        "",
        (
            f"AUROC of the carcinoma of the {low} slides against benign epithelium: of the same "
            "slide (mean over the slides), and of the slides of each group. Every slide has "
            "weight 1 inside a population."
        ),
        "",
        across_table(config, t["across"], labels),
        "",
        "Contrasts between models of the last column:",
        "",
        contrast_lines(t["across"], labels),
        "",
        "## 5. The same local surroundings",
        "",
        (
            f"Reference group {ref}, richer group {high}, matching {primary}. Difference left: "
            "the richer group reweighted - the reference group on the strata that the richer "
            "group holds. Share called carcinoma at the common false-positive rate (%), "
            "differences in percentage points."
        ),
        "",
        matched_table(
            t["matched"], labels, primary, ref, high, tb.CALLED.format(tb.COMMON)
        ),
        "",
        "Share called carcinoma at the validation threshold (%).",
        "",
        matched_table(
            t["matched"], first, primary, ref, high, tb.CALLED.format(tb.VALIDATION)
        ),
        "",
        "Median logit.",
        "",
        matched_table(t["matched"], labels, primary, ref, high, tb.LOGIT),
        "",
        "### Are the two classes left with the same shift?",
        "",
        shift_table(t, labels, primary, ref, high),
        "",
        f"By quantile of the logit, {proposed} (logits):",
        "",
        quantile_table(config, t, proposed, primary, ref, high),
        "",
        f"By quantile of the logit, {exact} (logits):",
        "",
        quantile_table(config, t, exact, primary, ref, high),
        "",
        f"### Contrasts between models of the difference left ({high} against {ref})",
        "",
        contrast_table(t["contrasts"], primary, ref, high),
        "",
        f"### Other matchings and richer groups, {proposed}",
        "",
        left_table(t["matched"], proposed, ref, tb.COMMON),
        "",
    ]
    for other in list(map(str, sl.references))[1:]:
        lines += [
            f"### Reference group {other}, {proposed}",
            "",
            left_table(t["matched"], proposed, other, tb.COMMON),
            "",
            f"### Reference group {other}, {exact}",
            "",
            left_table(t["matched"], exact, other, tb.COMMON),
            "",
            f"Contrasts between models of the difference left ({high} against {other}):",
            "",
            contrast_table(t["contrasts"], primary, other, high),
            "",
        ]
    lines += [
        "## 6. Matching quality",
        "",
        (
            f"Matching {primary}; it does not depend on the model. Effective slides: "
            "(sum w)^2 / sum w^2 of the slide weights of the richer group after reweighting."
        ),
        "",
        quality_table(t["quality"], primary),
        "",
        "## 7. Seeds",
        "",
        (
            f"Point values per seed, {high} against {low}, matching {primary}; every seed at "
            "its own threshold of the common false-positive rate."
        ),
        "",
        seed_table(t["seeds"]),
        "",
        f"## 8. By local bin and slide group, {proposed}",
        "",
        f"Bins of {sl.display_matching}; every slide has weight 1 inside a population.",
        "",
        f"### {tb.CARCINOMA}",
        "",
        bin_table(config, t["bins"], proposed, tb.CARCINOMA),
        "",
        f"### {tb.BENIGN}",
        "",
        bin_table(config, t["bins"], proposed, tb.BENIGN),
        "",
        *ring_lines(config, t, checks, labels),
        "## How to read this",
        "",
        *[f"- {clean(r)}" for r in sl.readings],
        f"- {clean(sl.decision_rule)}",
        "",
        "## Checks",
        "",
        *check_lines(config, checks),
        "",
    ]
    return "\n".join(lines)


# --------------------------------------------------------------------------
# stages
# --------------------------------------------------------------------------


def stage_rings(config: DictConfig) -> None:
    """The counts within the radii of sl.rings around every test nucleus (cached)."""
    nuc, _ = uc.load_nuclei(config)
    others, _ = tb.ring_counts(config, nuc)
    print(f"ring counts: {len(others):,} nuclei", flush=True)


def stage_analyze(config: DictConfig, out: Path) -> None:
    sl, level = config.sl, float(config.rf.ci_level)
    nuc, W = uc.load_nuclei(config)
    checks: dict = {
        "nuclei": len(nuc["slide"]),
        "resamples": int(W.shape[0]),
        "settings": {"sl": OmegaConf.to_container(sl, resolve=True)},
    }
    sg = tb.slide_groups(config, nuc)
    checks["slides"] = sg["counts"]
    checks["usable_slides"] = len(sg["usable"])
    groups = list(map(str, sl.reported_groups))
    assert groups == sg["names"][-len(groups) :], (
        "reported groups: the richest in order"
    )
    models = tb.load_models(config, nuc, sg, checks)
    values = tb.per_slide(config, sg, models, checks)
    vec = tb.group_vectors(sg, values, W, groups)
    rows = {
        "slides": tb.slide_rows(config, sg, models, vec, level),
        "spearman": tb.spearman_rows(sg, models, values, W, level),
        "across": tb.across_rows(config, sg, nuc, models, values, W, level, checks),
    }
    print("parts 1 and 1b done", flush=True)
    rows |= tb.matched_tables(config, sg, nuc, models, vec, W, level, checks)
    print("part 2 done", flush=True)
    rows |= tb.ring_tables(config, sg, nuc, models, vec, W, level, checks)
    print("part 3 done", flush=True)
    assert set(rows) == set(FILES), sorted(rows)
    t = {k: pd.DataFrame(v) for k, v in rows.items()}
    checks["predictions"] = judge(config, t, models, checks)
    for key, name in FILES.items():
        t[key].to_csv(out / name, index=False)
    (out / "checks.json").write_text(json.dumps(checks, indent=1))
    (out / "summary.md").write_text(summary(config, t, checks, models))
    print(json.dumps({k: v for k, v in checks.items() if k != "settings"}, indent=1))


def run_ids(config: DictConfig) -> set[str]:
    """The run ids that may appear in the logged files."""
    ids = {str(r) for v in config.sl.variants.values() for r in v.eval_runs}
    return ids | es.run_ids(config) | {str(r) for r in config.sl.source_runs}


@with_cli_args(["+postprocessing=context_paper/slide_score_level"])
@hydra.main(
    config_path="../../configs", config_name="postprocessing", version_base=None
)
@autolog
def main(config: DictConfig, logger: MLFlowLogger) -> None:
    with results_folder(logger) as out:
        for stage in config.stages:
            print(f"== {stage}", flush=True)
            if stage == "rings":
                stage_rings(config)
            else:
                stage_analyze(config, out)
        g = config.gap
        runs = {str(g.model_run), str(g.sae_training_run), str(g.refit_run)}
        runs |= {str(r) for r in config.ut.source_runs}
        check_private(out, run_ids=run_ids(config) | runs)


if __name__ == "__main__":
    main()
