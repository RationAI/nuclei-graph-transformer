"""The returned review of mixed tissue, read as stated before the places were drawn (context paper).

`review_regions` chose the places from the annotation alone and wrote an empty form. This module
reads the form as the pathologist returned it, beside the private answer key.

    confirmed.csv   per kind of place, and for the control kinds together: the answers and the
                    share of the answered places whose answer confirms the label of the masks
                    (yes for carcinoma, no for benign; `both` and `cannot tell` confirm nothing
                    and are counted apart), with a Wilson interval and what the stated rule says
    calls.csv       with the pathologist's answer as the label: per kind, answer and model the
                    share of the circle's epithelial nuclei that the model calls carcinoma at
                    its stated threshold, the mean over the places
    reach.csv       that share with the long reach minus with the short one, per token, paired
                    by place

The models are those of `reach_by_token`: per token and reach the mean of the named seeds, every
seed at its own threshold from its validation slides. The intervals of the calls are over
resampled slides, since a slide holds up to two places. One reader and about 20 places per kind:
the reading is exploratory, as the config of the places says.

The key, the form and the answers per place stay in `private_dir`; what is logged holds no slide
and no place.

    python -m postprocessing.context_paper.review_answers
"""

import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import hydra
import numpy as np
import pandas as pd
from mlflow.tracking import MlflowClient
from numpy.typing import NDArray
from omegaconf import DictConfig
from rationai.mlkit import autolog, with_cli_args
from rationai.mlkit.lightning.loggers import MLFlowLogger
from scipy.spatial import cKDTree
from scipy.stats import norm

import postprocessing.context_paper.arm_predictions as arms
import postprocessing.context_paper.coupling_table as ctab
import postprocessing.context_paper.natural_foci as nf
import postprocessing.context_paper.reach_by_token as rbt
import postprocessing.context_paper.review_regions as rr
import postprocessing.context_paper.separation_by_distance as sbd
import postprocessing.foci.receptive_field_radboud as rf
from postprocessing.common import results_folder
from postprocessing.privacy import check_private
from postprocessing.stats import percentile_interval


YES, NO, BOTH, UNSURE = "yes", "no", "both", "cannot tell"
ANSWERS = (YES, NO, BOTH, UNSURE)
EMPTY = "not answered"
CONFIRMS = {
    rr.CARCINOMA: YES,
    rr.BENIGN: NO,
}  # the answer that confirms a label of the masks
CONTROLS = (rr.ONLY_CARCINOMA, rr.ONLY_BENIGN_FREE, rr.ONLY_BENIGN)
ALL_CONTROLS = "controls together"
HOLDS, FAILS, CONFIRMED, LIMITED = "holds", "fails", "confirmed", "limited"
NOT_READ = "not read"
EXACT = 1e-9  # shares are compared as counts, with this allowance for rounding
DELIMITERS = (",", ";", "\t")  # a spreadsheet may save the form with another one

Cell = tuple[str, int]  # token, dilation


# --------------------------------------------------------------------------
# The form and the key
# --------------------------------------------------------------------------


def delimiter_of(header: str) -> str:
    """The delimiter with which the first line holds the columns of the form."""
    for d in DELIMITERS:
        if next(csv.reader([header], delimiter=d)) == rr.FORM_COLUMNS:
            return d
    raise AssertionError(f"not the columns of the form: {header!r}")


def read_form(path: Path) -> pd.DataFrame:
    """The returned form: per place its answer (`EMPTY` without one), certainty and comment.

    An answer that is none of the four stops the reading: it is not guessed.
    """
    text = Path(path).read_text(encoding="utf-8-sig")
    header = text.splitlines()[0].strip()
    form = pd.read_csv(
        path,
        sep=delimiter_of(header),
        dtype=str,
        keep_default_na=False,
        encoding="utf-8-sig",
    )
    slide, item, answer, certainty, comment = (
        form[c].str.strip() for c in rr.FORM_COLUMNS
    )
    answer = answer.str.lower().str.replace(r"\s+", " ", regex=True).replace("", EMPTY)
    unknown = sorted(set(answer) - {*ANSWERS, EMPTY})
    assert not unknown, f"answers that are none of {ANSWERS}: {unknown}"
    certainty = pd.to_numeric(certainty.replace("", np.nan))
    number = pd.to_numeric(item)
    assert (number % 1 == 0).all(), "an item is a whole number"
    given = certainty.dropna()
    assert given.isin([1, 2, 3, 4, 5]).all(), (
        "a certainty is a whole number from 1 to 5"
    )
    return pd.DataFrame(
        {
            "alias": slide,
            "item": number.astype(int),
            "answer": answer,
            "certainty": certainty,
            "comment": comment,
        }
    )


def read_key(path: Path) -> pd.DataFrame:
    """The private answer key of `review_regions`."""
    key = pd.read_csv(path, dtype={"alias": str, "slide_id": str, "key": str})
    assert set(key["kind"]) <= set(rr.KINDS), "a kind that the rule does not know"
    assert set(key["label"]) <= set(CONFIRMS), "a label that the rule does not know"
    return key


def joined(key: pd.DataFrame, form: pd.DataFrame) -> pd.DataFrame:
    """The key with the answers. The form holds every place of the key once and no other."""
    places = list(zip(key["alias"], key["item"], strict=True))
    answered = list(zip(form["alias"], form["item"], strict=True))
    assert len(set(answered)) == len(answered), "a place is on the form twice"
    assert set(places) == set(answered), "the form holds other places than the key"
    out = key.merge(form, on=["alias", "item"], validate="one_to_one")
    out["confirmed"] = out["answer"] == out["label"].map(CONFIRMS)
    return out


# --------------------------------------------------------------------------
# (1) How often the answers confirm the masks
# --------------------------------------------------------------------------


def wilson(k: int, n: int, level: float) -> tuple[float, float]:
    """The Wilson score interval of the share k of n (nan without any)."""
    if n == 0:
        return np.nan, np.nan
    z = float(norm.ppf(0.5 + level / 2))
    p, scale = k / n, 1 + z * z / n
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / scale
    centre = (p + z * z / (2 * n)) / scale
    return float(centre - half), float(centre + half)


def rule_of(name: str, r: DictConfig) -> tuple[float, tuple[str, str]]:
    """The share of confirmed places that a group needs, and what is read at or above and below.

    The control kinds are read together and have no rule each.
    """
    if name == ALL_CONTROLS:
        return float(r.controls_confirmed), (HOLDS, FAILS)
    if name in CONTROLS:
        return np.nan, ("", "")
    return float(r.mixed_confirmed), (CONFIRMED, LIMITED)


def confirmed_table(answers: pd.DataFrame, r: DictConfig) -> pd.DataFrame:
    """Per kind, and for the controls together, the answers and the share that confirms the masks."""
    groups = [(k, answers[answers["kind"] == k]) for k in rr.KINDS]
    groups.append((ALL_CONTROLS, answers[answers["kind"].isin(CONTROLS)]))
    rows = []
    for name, part in groups:
        counts = part["answer"].value_counts()
        answered = int((part["answer"] != EMPTY).sum())
        k = int(part["confirmed"].sum())
        lo, hi = wilson(k, answered, float(r.level))
        certain = part["certainty"].dropna()
        need, (at_least, below) = rule_of(name, r)
        read = at_least if k + EXACT >= need * answered else below
        rows.append(
            {
                "places_of": name,
                "places": len(part),
                **{a: int(counts.get(a, 0)) for a in (*ANSWERS, EMPTY)},
                "answered": answered,
                "confirmed": k,
                "share_confirmed": k / answered if answered else np.nan,
                "lo": lo,
                "hi": hi,
                "median_certainty": float(certain.median()) if len(certain) else np.nan,
                "needed": need,
                "read": (read if answered else NOT_READ) if np.isfinite(need) else "",
            }
        )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# (2) What the models call inside the circles
# --------------------------------------------------------------------------


def circles(n: sbd.Nuclei, key: pd.DataFrame, circle_um: float) -> list[NDArray]:
    """The rows of the epithelial nuclei inside the circle of every place of the key.

    The circle is taken as `review_regions` took it, and the number of its nuclei has to be the
    one written into the key.
    """
    slide_of = {s: i for i, s in enumerate(n.slide_ids)}
    epithelium = (n.y == 1) | n.negatives[nf.EPITHELIUM]
    ends = np.searchsorted(n.slide, np.arange(len(n.slide_ids) + 1))
    rows = []
    for place in key.itertuples():
        s = slide_of[place.slide_id]
        mine = ends[s] + np.flatnonzero(epithelium[ends[s] : ends[s + 1]])
        centre = mine[n.key[mine] == np.asarray(int(place.key, 16), n.key.dtype)]
        assert len(centre) == 1, f"item {place.item}: its centre is not on its slide"
        near = cKDTree(n.xy[mine]).query_ball_point(n.xy[centre[0]], circle_um)
        assert len(near) == place.inside, f"item {place.item}: another circle"
        rows.append(mine[np.sort(near)])
    return rows


def called_share(z: NDArray, threshold: float, rows: list[NDArray]) -> NDArray:
    """Per place the share of its nuclei with a logit at or above the threshold."""
    return np.array([float((z[r] >= threshold).mean()) for r in rows])


def place_calls(
    config: DictConfig,
    n: sbd.Nuclei,
    cells: dict[Cell, dict[int, arms.TrainingRun]],
    rows: list[NDArray],
) -> dict[Cell, NDArray]:
    """Per model the share called in every circle: the mean of its seeds, each at its threshold."""
    seeds = rbt.seeds_of(config, cells)
    val = ctab.split_inputs(config, "validation")
    rate = ctab.baseline_fpr(config, val)[0]
    calls = {}
    for cell, runs in cells.items():
        of_seed = []
        for seed in seeds:
            z_val = rbt.validation_logits(config, val["data"], runs[seed])
            t = float(rbt.thresholds(config, z_val, val, rate)[rbt.STATED])
            z = rbt.untouched_logits(config, n, runs[seed])
            of_seed.append(called_share(z, t, rows))
        calls[cell] = np.mean(of_seed, axis=0)
        print(f"{cell[0]}, dilation {cell[1]}: read", flush=True)
    return calls


def slide_interval(
    x: NDArray, slide: NDArray, r: DictConfig, rng: np.random.Generator
) -> tuple[float, float]:
    """The interval of the mean of `x` over resampled slides (nan with a single slide)."""
    slides, of = np.unique(slide, return_inverse=True)
    if len(slides) < 2:
        return np.nan, np.nan
    even = np.full(len(slides), 1 / len(slides))
    w = rng.multinomial(len(slides), even, size=int(r.resamples))[:, of]
    return percentile_interval((w * x).sum(1) / w.sum(1), float(r.level))


def call_tables(
    answers: pd.DataFrame, calls: dict[Cell, NDArray], r: DictConfig
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per kind and answer what every model calls, and the long reach minus the short one.

    `calls` holds per model the share called in every place, in the order of `answers`.
    """
    rng = np.random.default_rng(int(r.seed))
    answers = answers.reset_index(drop=True)
    tokens = list(dict.fromkeys(token for token, _ in calls))
    reaches = sorted({dilation for _, dilation in calls})
    slide = answers["alias"].to_numpy()
    of_model, of_reach = [], []
    for (kind, answer), part in answers.groupby(["kind", "answer"], sort=False):
        at = part.index.to_numpy()
        group = {
            "kind": kind,
            "answer": answer,
            "places": len(at),
            "slides": len(np.unique(slide[at])),
        }
        for (token, dilation), x in calls.items():
            lo, hi = slide_interval(x[at], slide[at], r, rng)
            named = {"token": token, "dilation": dilation}
            of_model.append(
                group | named | {"called": float(x[at].mean()), "lo": lo, "hi": hi}
            )
        for token in tokens:
            x = calls[token, reaches[-1]] - calls[token, reaches[0]]
            lo, hi = slide_interval(x[at], slide[at], r, rng)
            of_reach.append(
                group
                | {"token": token, "long_minus_short": float(x[at].mean())}
                | {"lo": lo, "hi": hi}
            )
    return in_order(of_model), in_order(of_reach)


def in_order(rows: list[dict]) -> pd.DataFrame:
    """The rows by kind, as the rule lists them, and by answer."""
    order = {name: i for i, name in enumerate((*rr.KINDS, *ANSWERS, EMPTY))}
    table = pd.DataFrame(rows)
    by = ["kind", "answer"]
    return table.sort_values(by, key=lambda c: c.map(order), kind="stable").reset_index(
        drop=True
    )


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------


def models_of(config: DictConfig) -> list[arms.TrainingRun]:
    """The training runs of the arms whose tokens `reach_by_token` reads."""
    client = MlflowClient()
    with TemporaryDirectory() as tmp:
        return [
            arms.read_run(client, config, str(arm), str(run), Path(tmp))
            for arm in rbt.tokens_of(config).values()
            for run in config.arms[arm].runs
        ]


@with_cli_args(["+postprocessing=context_paper/review_answers"])
@hydra.main(
    config_path="../../configs", config_name="postprocessing", version_base=None
)
@autolog
def main(config: DictConfig, logger: MLFlowLogger) -> None:
    r, private = config.review_answers, Path(config.private_dir)
    key = read_key(private / "answer_key.csv")
    answers = joined(key, read_form(Path(r.form)))
    with results_folder(logger) as out:
        confirmed = confirmed_table(answers, r)
        confirmed.to_csv(out / "confirmed.csv", index=False)
        print(confirmed.round(3).to_string(index=False), flush=True)
        runs = models_of(config)
        cells = rbt.cells_of(config, runs)
        n = sbd.radboud_nuclei(config, rf.test_data(config))
        rows = circles(n, answers, float(config.review.circle_um))
        calls = place_calls(config, n, cells, rows)
        of_model, of_reach = call_tables(answers, calls, r)
        of_model.to_csv(out / "calls.csv", index=False)
        of_reach.to_csv(out / "reach.csv", index=False)
        read = rbt.predictions_read(config, cells, rbt.seeds_of(config, cells))
        read.to_csv(out / "predictions_read.csv", index=False)
        checks = {
            "places": len(answers),
            "answered": int((answers["answer"] != EMPTY).sum()),
            "weights": arms.weights_name(config),
            "seeds": rbt.seeds_of(config, cells),
        }
        (out / "checks.json").write_text(json.dumps(checks, indent=1))
        known = {x.run_id for x in runs}
        known |= {i for x in runs for made in x.predictions.values() for i in made}
        check_private(out, private_ids=set(key["slide_id"]), run_ids=known)
    per_place = answers.drop(columns=["slide_id", "key"])
    for (token, dilation), x in calls.items():
        per_place[f"called, {token}, dilation {dilation}"] = x
    (private / "returned").mkdir(exist_ok=True)
    per_place.to_csv(private / "returned" / "answers_per_place.csv", index=False)
    print(of_reach.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
