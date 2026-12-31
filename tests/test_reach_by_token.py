"""Token and reach crossed in the exchange test, on small cases with known values."""

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig

import postprocessing.context_paper.natural_foci as nf
import postprocessing.context_paper.natural_foci_exchange as nx
import postprocessing.context_paper.piece_size_sweep as ps
import postprocessing.context_paper.reach_by_token as rbt
import postprocessing.context_paper.separation_by_distance as sbd
from postprocessing.common import REPO
from postprocessing.context_paper.arm_predictions import TrainingRun


CELLS = [("outlines", 1), ("outlines", 85), ("texture", 1), ("texture", 85)]
# what the slides without carcinoma add to the same slide, as `natural_foci` names it
GAIN = (nf.MORE, f"{nf.population(nf.NONE)} minus {nf.population(nf.SAME_SLIDE)}")


def config_of(*overrides: str, name: str = "reach_by_token") -> DictConfig:
    name = f"+postprocessing=context_paper/{name}"
    with initialize_config_dir(str(REPO / "configs"), version_base=None):
        return compose("postprocessing", overrides=[name, *overrides])


def run_of(arm: str, dilation: int, seed: int, **predictions: str) -> TrainingRun:
    made = dict.fromkeys(("pieces", "validation", "test"), "FINISHED") | predictions
    return TrainingRun(
        arm=arm,
        seed=seed,
        run_id=f"{arm}{dilation}{seed}",
        experiment_id="37",
        status="FINISHED",
        commit="0" * 40,
        checkpoint="checkpoints/epoch=1-step=2",
        model={},
        arguments={"data.dilation": dilation},
        predictions={k: {f"{k}{seed}": s} for k, s in made.items()},
    )


def test_a_cell_holds_the_runs_with_all_predictions() -> None:
    runs = [
        run_of(arm, dilation, seed)
        for arm in ("radboud_rpv", "radboud_rpv_texture")
        for dilation in (1, 85)
        for seed in (0, 1)
    ]
    runs[1] = run_of("radboud_rpv", 1, 1, validation="RUNNING")
    runs.append(run_of("radboud_rpv", 9, 0))  # another reach
    config = config_of()
    cells = rbt.cells_of(config, runs)
    assert list(cells) == CELLS
    assert {c: sorted(of) for c, of in cells.items()} == {
        CELLS[0]: [0],
        CELLS[1]: [0, 1],
        CELLS[2]: [0, 1],
        CELLS[3]: [0, 1],
    }
    assert rbt.seeds_of(config, cells) == [0]
    # a named seed that one cell lacks stops the reading; it is not read with the seeds left
    with pytest.raises(AssertionError, match=r"outlines, dilation 1': \[1\]"):
        rbt.seeds_of(config_of("reach_by_token.seeds=[0,1]"), cells)
    runs[0] = run_of("radboud_rpv", 1, 0, test="FAILED")
    first_look = config_of("epoch=199", "kinds=[pieces,validation]")
    assert rbt.cells_of(config, runs)[CELLS[0]] == {}
    assert rbt.seeds_of(first_look, rbt.cells_of(first_look, runs)) == [0]


def test_two_finished_runs_with_the_same_predictions_stop_the_reading() -> None:
    run = run_of("radboud_rpv", 1, 0)
    made = {"a": "FINISHED", "b": "FINISHED", "c": "FAILED"}
    twice = run._replace(predictions=run.predictions | {"pieces": made})
    with pytest.raises(AssertionError, match="several finished runs"):
        rbt.predicted(twice, "pieces")
    with pytest.raises(AssertionError, match="it has to name one"):
        rbt.cells_of(config_of(), [twice])
    with pytest.raises(AssertionError, match="it has to name one"):
        rbt.cells_of(config_of("reach_by_token.read=[a,b]"), [twice])
    cells = rbt.cells_of(config_of("reach_by_token.read=[b]"), [twice])
    kept = cells["outlines", 1][0]
    assert rbt.predicted(kept, "pieces") == "b"
    assert kept.predictions["pieces"] == {"b": "FINISHED", "c": "FAILED"}
    assert kept.predictions["test"] == run.predictions["test"]
    # the tables name what was read
    only = {("outlines", 1): cells["outlines", 1]}
    read = rbt.predictions_read(config_of("kinds=[pieces,test]"), only, [0])
    assert read["predictions"].tolist() == ["pieces", "test"]
    assert read["run"].tolist() == ["b", "test0"]
    assert read["training_run"].tolist() == [run.run_id] * 2


def test_both_thresholds() -> None:
    # slides 0 and 1 without carcinoma, slide 2 with it, slide 3 with too little epithelium
    slide = np.repeat([0, 1, 2, 3], [10, 20, 11, 1])
    y = np.zeros(42, int)
    y[40] = 1
    epithelium = y == 0
    z = np.r_[np.arange(10.0), np.arange(20.0) / 2, np.full(10, 50.0), 99.0, 99.0]
    data = {"y": y, "slide": slide, "slides": pd.DataFrame(index=range(4))}
    val = {"data": data, "g": {"benign_epi": epithelium}}
    assert rbt.negative_slides(val, 5).tolist() == [True, True, False, False]
    config = config_of("reach_by_token.min_benign=5", "reach_by_token.same_rate=0.1")
    t = rbt.thresholds(config, z, val, 11 / 41)
    assert (z[epithelium] >= t[rbt.STATED]).sum() == 11
    called = [(z[slide == s] >= t[rbt.NEGATIVE]).mean() for s in (0, 1)]
    assert np.mean(called) == pytest.approx(0.1, abs=0.03)


def curves_of(
    config: DictConfig,
    at: dict[float, float],
    own: float = 1.0,
    tumour: float | None = None,
) -> dict:
    """Recall curves that reach one half at the size `at[radius]`, three equal resamples.

    With a tumour donor the recall is `tumour` at every size (as in the own surroundings if not
    given).
    """
    ms = np.array(ps.sizes(config), float)

    def curve(recall: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return recall, np.tile(recall, (3, 1))

    out = {("model", "piece", "none", 0.0): curve(np.full(len(ms), own))}
    for R, size in at.items():
        recall = np.clip(0.5 + 0.1 * np.log2(ms / size), 0, 1)
        out["model", "piece", "T2", R] = curve(recall)
        out["model", "piece", "S2", R] = curve(np.full(len(ms), tumour or own))
    return out


def radii_of(config: DictConfig, *sizes: float) -> dict[float, float]:
    return dict(zip(ps.radii(config), sizes, strict=True))


def test_readings_of_a_model() -> None:
    config = config_of()
    read = rbt.readings(config, curves_of(config, radii_of(config, 1, 80, 160), 0.8))
    assert read[rbt.SIZE, "all"] == pytest.approx([160] * 4)
    assert read[rbt.SIZE, "450 um"] == pytest.approx([80] * 4)
    assert np.isnan(read[rbt.SIZE, "200 um"]).all()  # half of the smallest piece, too
    # 0.4 is half of the recall in the own surroundings, one doubling below one half
    assert read[rbt.RELATIVE, "all"] == pytest.approx([80] * 4)
    assert read["recall at 160", "all minus 450 um"] == pytest.approx([-0.1] * 4)
    # beside the size: the recall in the own surroundings, and what a benign donor takes of the
    # recall with a tumour donor (0.5, 0.4, 0.3 and 0.2 at 40 to 320 nuclei)
    assert read["recall at 160", rbt.OWN] == pytest.approx([0.8] * 4)
    assert read["recall at 160", f"all, {rbt.TUMOUR}"] == pytest.approx([0.8] * 4)
    assert read[f"{rbt.LOSS} at 160", "all"] == pytest.approx([0.3] * 4)
    assert read[f"{rbt.LOSS}, mean of 40 to 320", "all"] == pytest.approx([0.35] * 4)
    assert read[f"{rbt.LOSS} at 160", "450 um"] == pytest.approx([0.2] * 4)

    without = curves_of(config, radii_of(config, 1, 80, 160), 0.8)
    without = {key: curve for key, curve in without.items() if key[2] != "S2"}
    read = rbt.readings(
        config, without
    )  # the crops with a tumour donor were not predicted
    assert read[rbt.SIZE, "all"] == pytest.approx([160] * 4)
    assert not [key for key in read if rbt.LOSS in key[0] or rbt.TUMOUR in key[1]]


def test_a_recovery_size_outside_the_sizes_has_its_bound() -> None:
    config = config_of()
    read = rbt.readings(config, curves_of(config, radii_of(config, 1, 80, 5000), 0.8))
    assert rbt.bound(config, read, rbt.SIZE, "200 um") == "at most 5"
    assert rbt.bound(config, read, rbt.SIZE, "450 um") == ""
    assert rbt.bound(config, read, rbt.SIZE, "all") == "above 1280"
    assert rbt.bound(config, read, rbt.RELATIVE, "all") == "above 1280"
    assert rbt.bound(config, read, "recall at 160", "all") == ""
    # the mean of two seeds of which one finds half of no piece
    other = rbt.readings(config, curves_of(config, radii_of(config, 1, 80, 20), 0.8))
    mean = {key: (x + other[key]) / 2 for key, x in read.items()}
    assert np.isnan(mean[rbt.SIZE, "all"]).all()
    assert rbt.bound(config, mean, rbt.SIZE, "all") == "not in every seed"
    table = rbt.contrast_table(config, dict.fromkeys(CELLS, read))
    sizes = table[
        (table["quantity"] == rbt.SIZE) & (table["of"] == "texture, dilation 85")
    ]
    assert sizes.set_index("replaced")["bound"].to_dict() == {
        "200 um": "at most 5",
        "450 um": "",
        "all": "above 1280",
    }
    assert set(table.loc[table["contrast"] != "", "bound"]) == {""}


def test_nuclei_found_with_one_donor_only() -> None:
    config = config_of("sweep.sizes=[5,10]", "same_slide.mean_sizes=[5,10]")
    whole = float(config.sweep.all_radius_um)
    # piece 0 (five nuclei): with a tumour donor four are found, with a benign donor three, of
    # which one is found with it alone; piece 1 (ten nuclei): all against none
    found = {
        (0, "S2"): [1, 1, 1, 1, 0],
        (0, "T2"): [1, 0, 0, 1, 1],
        (1, "S2"): [1] * 10,
        (1, "T2"): [0] * 10,
        (0, "none"): [1] * 5,
    }
    rows = [
        {
            "unit": unit,
            "row": unit,
            "R_um": whole,
            "condition": c,
            "gid": i,
            "z_model": z,
        }
        for (unit, c), of_crop in found.items()
        for i, z in enumerate(of_crop)
    ]
    # a nucleus that only one of the two crops holds, and one without a logit, do not count
    rows.append(dict(rows[0], gid=9, z_model=1.0))
    rows.append(dict(rows[5], gid=8, z_model=np.nan))
    rows.append(dict(rows[0], gid=8, z_model=1.0))
    pieces = pd.DataFrame(rows)
    units = pd.DataFrame({"unit": [0, 1], "m": [5, 10]})
    W = np.array([[1.0, 1], [3, 1]])
    read = rbt.flip_readings(config, pieces, units, W, 0.5)
    assert read[f"{rbt.ONLY_TUMOUR} at 5", "all"] == pytest.approx([0.4] * 3)
    assert read[f"{rbt.ONLY_BENIGN} at 5", "all"] == pytest.approx([0.2] * 3)
    assert read[f"{rbt.ONLY_TUMOUR} at 10", "all"] == pytest.approx([1] * 3)
    assert read[f"{rbt.ONLY_BENIGN} at 10", "all"] == pytest.approx([0] * 3)
    assert read[f"{rbt.ONLY_TUMOUR}, mean of 5 to 10", "all"] == pytest.approx(
        [0.7] * 3
    )
    assert len(read) == 2 * (2 + 1)
    benign_only = pieces[pieces["condition"] != "S2"]
    assert rbt.flip_readings(config, benign_only, units, W, 0.5) == {}


def test_the_tissue_of_another_slide_has_a_cost() -> None:
    config = config_of("same_slide.mean_sizes=[20,40]")
    own, other = (f"{t}, 450 um" for t in (nx.OWN, nx.OTHER))
    curves = {own: [0.2, 0.5, 0.9], other: [0.1, 0.3, 0.5]}
    curves = {t: np.tile(np.array(r), (3, 1)) for t, r in curves.items()}
    read = rbt.same_slide_readings(config, [10, 20, 40], curves)
    assert read[rbt.SIZE, own] == pytest.approx([20] * 3)
    assert read[rbt.SIZE, other] == pytest.approx([40] * 3)
    assert read["recall at 40", f"{own} minus {other}"] == pytest.approx([0.4] * 3)
    assert read["mean recall of 20 to 40", own] == pytest.approx([0.7] * 3)
    cost = read["mean recall of 20 to 40", f"{own} minus {other}"]
    assert cost == pytest.approx([0.3] * 3)


def test_the_other_tumour_in_view_is_read_beside_the_tissue() -> None:
    config = config_of("same_slide.mean_sizes=[20,40]")
    own, other = (f"{t}, 450 um" for t in (nx.OWN, nx.OTHER))
    alone, other_alone = (f"{t}, {nx.ALONE}" for t in (own, other))
    curves = {
        own: [0.2, 0.5, 0.9],
        alone: [0.1, 0.3, 0.5],
        other_alone: [0.1, 0.1, 0.3],
    }
    curves = {t: np.tile(np.array(r), (3, 1)) for t, r in curves.items()}
    read = rbt.same_slide_readings(config, [10, 20, 40], curves)
    mean = "mean recall of 20 to 40"
    assert read[mean, f"{alone} minus {own}"] == pytest.approx([-0.3] * 3)
    assert read[mean, f"{alone} minus {other_alone}"] == pytest.approx([0.2] * 3)
    assert read["recall at 40", f"{alone} minus {own}"] == pytest.approx([-0.4] * 3)
    # the other slide's tissue was not read with the other tumour: nothing to compare with
    assert not [key for key in read if "minus" in key[1] and key[1].endswith(other)]


def test_the_kinds_of_crops_of_the_own_slide() -> None:
    both = ["same_slide", "same_slide_alone"]
    kinds = "kinds=[pieces,validation,same_slide_alone,same_slide]"
    assert rbt.same_slide_kinds(config_of(kinds)) == both
    assert rbt.same_slide_kinds(config_of()) == []
    with pytest.raises(AssertionError):  # nothing to compare the pieces alone with
        rbt.same_slide_kinds(config_of("kinds=[pieces,validation,same_slide_alone]"))
    three = [*both, "same_slide_controls"]
    kinds = "kinds=[same_slide_controls,pieces,same_slide,validation,same_slide_alone]"
    assert rbt.same_slide_kinds(config_of(kinds)) == three
    with pytest.raises(AssertionError):  # the controls are those of the pieces alone
        rbt.same_slide_kinds(config_of("kinds=[same_slide,same_slide_controls]"))


def test_the_control_crops_are_compared_with_the_pieces_alone() -> None:
    config = config_of("same_slide.mean_sizes=[20,40]")
    own, other, beside = (
        f"{t}, 450 um, {nx.ALONE}" for t in (nx.OWN, nx.OTHER, nx.MIXED)
    )
    field = f"{nx.OTHER}, all, {nx.ALONE}"
    tissues = [own, other, field, beside]
    assert rbt.control_pairs(tissues) == [
        (other, field),
        (own, beside),
        (beside, other),
    ]
    assert rbt.control_pairs([own, other]) == []
    # with the other tumour in view there is no control
    assert rbt.control_pairs([t.removesuffix(f", {nx.ALONE}") for t in tissues]) == []
    recall = dict(
        zip(
            tissues,
            ([0.2, 0.5, 0.9], [0.1, 0.3, 0.5], [0.1, 0.2, 0.4], [0.1, 0.4, 0.6]),
            strict=True,
        )
    )
    curves = {t: np.tile(np.array(r), (3, 1)) for t, r in recall.items()}
    read = rbt.same_slide_readings(config, [10, 20, 40], curves)
    mean = "mean recall of 20 to 40"
    assert read[mean, f"{other} minus {field}"] == pytest.approx([0.1] * 3)
    assert read[mean, f"{own} minus {beside}"] == pytest.approx([0.2] * 3)
    assert read[mean, f"{beside} minus {other}"] == pytest.approx([0.1] * 3)
    assert read["recall at 40", field] == pytest.approx([0.4] * 3)


def test_the_crops_of_both_kinds_are_read_together(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    kinds = ["same_slide", "same_slide_alone"]
    made = dict.fromkeys(kinds, "FINISHED")
    runs = [run_of("radboud_rpv", d, 0, **made) for d in (1, 85)]
    units = pd.DataFrame({"unit": [3], "m": [10]})
    for run in runs:
        for i, kind in enumerate(kinds):
            folder = tmp_path / rbt.predicted(run, kind)
            folder.mkdir(exist_ok=True)
            crops = pd.DataFrame({"crop_id": [351 + 20 * i], "unit": 3, "around": kind})
            crops.to_parquet(folder / "crops.parquet")
            units.to_parquet(folder / "units.parquet")
            z = pd.DataFrame(
                {"crop_id": [351 + 20 * i], "gid": 7, "z_model": [1.0 + i]}
            )
            z.to_parquet(
                folder
                / f"logits_radboud_rpv_dilation_{run.arguments['data.dilation']}.parquet"
            )
    monkeypatch.setattr(
        ps, "downloaded", lambda run, artifact: tmp_path / run / artifact
    )
    of_units, crops = rbt.same_slide_tables(runs, kinds)
    assert of_units.equals(units)
    assert crops[["crop_id", "around"]].to_numpy().tolist() == [
        [351, "same_slide"],
        [371, "same_slide_alone"],
    ]
    z = rbt.same_slide_logits(runs[1], kinds)
    assert z[["crop_id", "gid", "z"]].to_numpy().tolist() == [
        [351, 7, 1.0],
        [371, 7, 2.0],
    ]
    assert rbt.same_slide_tables(runs, kinds[:1])[1]["crop_id"].tolist() == [351]

    other = tmp_path / rbt.predicted(runs[1], "same_slide_alone") / "units.parquet"
    units.assign(m=20).to_parquet(other)  # not the pieces of the other crops
    with pytest.raises(AssertionError):
        rbt.same_slide_tables(runs, kinds)


def test_a_cell_is_the_mean_of_the_readings_of_its_seeds() -> None:
    cell, key = ("outlines", 1), (rbt.SIZE, "all")
    of_seed = {
        0: {rbt.STATED: {cell: {key: np.array([100.0, 90, 110])}}},
        1: {rbt.STATED: {cell: {key: np.array([200.0, np.nan, 130])}}},
    }
    mean = rbt.mean_of_seeds(of_seed)[rbt.STATED][cell][key]
    assert mean[[0, 2]].tolist() == [150, 120]
    assert np.isnan(mean[1])  # no size in a resample in which one seed has none
    alone = rbt.mean_of_seeds({0: of_seed[0]})[rbt.STATED][cell][key]
    assert alone.tolist() == [100, 90, 110]


def test_rates_that_the_thresholds_reach_on_the_untouched_slides() -> None:
    config = config_of("reach_by_token.min_benign=2")
    # slide 0 holds carcinoma, slides 1 to 3 none; slide 3 has too little benign epithelium
    slide = np.array([0, 0, 0, 1, 1, 2, 2, 2, 2, 3])
    y = np.array([1, 0, 0, 0, 0, 0, 0, 0, 0, 0], np.int8)
    epithelium = {nf.EPITHELIUM: y == 0}
    n = sbd.Nuclei(
        [], slide, slide, slide >= 0, np.zeros((10, 2)), y, epithelium, None, []
    )
    called = np.array([1, 0, 1, 1, 0, 0, 0, 1, 1], float)
    read = rbt.rate_readings(config, n, called, np.ones((2, 4)))
    assert read[f"rate on {rbt.STATED}", "nothing"] == pytest.approx([5 / 9] * 3)
    assert read[f"rate on {rbt.NEGATIVE}", "nothing"] == pytest.approx([0.625] * 3)
    assert read[f"rate on {rbt.POSITIVE}", "nothing"] == pytest.approx([0.5] * 3)


def test_rates_at_a_matched_recall_follow_the_resample() -> None:
    config = config_of(
        "reach_by_token.min_benign=3",
        "reach_by_token.matched_recalls=[0.5,0.75]",
        "reach_by_token.matched_bins=3200",
    )
    rng = np.random.default_rng(0)
    # slides 0 and 1 hold carcinoma, 2 and 3 none; slide 4 has too little benign epithelium
    slide = np.repeat([0, 1, 2, 3, 4], [60, 50, 30, 40, 2])
    y = np.zeros(len(slide), np.int8)
    y[:20], y[60:90] = 1, 1
    n = sbd.Nuclei(
        [],
        slide,
        slide,
        slide >= 0,
        np.zeros((len(slide), 2)),
        y,
        {nf.EPITHELIUM: y == 0},
        None,
        [],
    )
    # every score in the middle of a bin of 0.01
    z = np.round(rng.normal(size=len(slide)) + 1.5 * y, 2) + 0.005
    W = np.array([[1.0, 1, 1, 1, 1], [2, 0, 1, 2, 0], [0, 3, 0, 1, 1]])
    read = rbt.matched_readings(config, n, z[y == 1], z[y == 0], W)

    def brute(w: np.ndarray, level: float) -> tuple[float, float]:
        of = np.repeat(z[y == 1], w[slide[y == 1]].astype(int))
        candidates = np.sort(np.unique(of))[::-1]
        t = next(c for c in candidates if (of >= c).mean() >= level)
        rates = []
        for kind in ((0, 1), (2, 3)):
            per_slide = [(z[(slide == s) & (y == 0)] >= t).mean() for s in kind]
            rates.append(float(np.average(per_slide, weights=w[list(kind)])))
        return rates[0], rates[1]

    for level in (0.5, 0.75):
        expected = [brute(w, level) for w in (np.ones(5), *W)]
        for k, where in enumerate((rbt.POSITIVE, rbt.NEGATIVE)):
            got = read[rbt.matched_name(level, where), "nothing"]
            assert got == pytest.approx([e[k] for e in expected], abs=1e-9)
        between = f"{rbt.POSITIVE} minus slides without carcinoma"
        got = read[rbt.matched_name(level, between), "nothing"]
        assert got == pytest.approx([e[0] - e[1] for e in expected], abs=1e-9)
    assert len(read) == 6


def test_natural_carcinoma_counts_by_slide_and_by_focus() -> None:
    config = config_of("natural.nuclei=[2,4]")
    # slide 0 has two carcinoma nuclei; slide 1 five, two of them a focus of its own
    slides = nf.Groups(
        np.array([0, 1]), np.array([2, 5]), np.array([0, 0, *[1] * 5]), ()
    )
    foci = nf.Groups(np.array([1]), np.array([2]), np.array([*[-1] * 5, 0, 0]), ())
    found = np.array([1, 0, 1, 1, 1, 1, 1], float)
    groups = {nf.LITTLE: slides, nf.ISOLATED: foci}
    read = rbt.natural_readings(config, groups, found, np.ones((3, 2)))
    assert read["recall, little carcinoma", "nothing"].tolist() == [0.5] * 4
    assert read["recall, isolated foci", "nothing"].tolist() == [1.0] * 4


def test_separation_without_a_threshold_is_named_by_its_slides() -> None:
    config = config_of("natural.min_benign=1")
    slide, benign_slide = np.array([0, 0, 1]), np.array([0, 1, 2])
    kinds = nf.slide_kinds(config, np.array([1000, 5000, 0]))
    assert [k.tolist() for k in kinds.values()] == [
        [True, False, False],
        [False, True, False],
        [False, False, True],
    ]
    sides = nf.sides_of(config, kinds, slide, benign_slide)
    carcinoma, benign = np.array([1.0, 3, 5]), np.array([2.0, 4, 0])
    read = rbt.separation_readings(sides, carcinoma, benign, np.ones((2, 3)))
    name = "AUROC, slides with little carcinoma, against benign epithelium of"
    assert read[f"{name} the same slide", "nothing"].tolist() == [0.5] * 3
    assert read[f"{name} slides with no carcinoma", "nothing"].tolist() == [1] * 3
    assert read[f"{name} slides with more carcinoma", "nothing"].tolist() == [0] * 3
    more = "AUROC, slides with more carcinoma, against benign epithelium of"
    assert read[f"{more} the same slide", "nothing"].tolist() == [1] * 3
    # one population of benign epithelium against another, for the same carcinoma
    gain = f"{more} slides with no carcinoma minus the same slide"
    assert read[gain, "nothing"].tolist() == [0] * 3
    # a single slide with more carcinoma has no other slide of its kind
    assert np.isnan(read[f"{more} other slides with more carcinoma", "nothing"]).all()
    assert len(read) == len(nf.SEPARATIONS) + len(nf.BETWEEN_POPULATIONS)


def test_contrasts_and_rules() -> None:
    config = config_of()
    everywhere = dict(zip(CELLS, (100, 200, 100, 230), strict=True))
    natural = dict(zip(CELLS, (0.7, 0.6, 0.8, 0.7), strict=True))
    # the separation without a threshold: inside a slide (more, little carcinoma), between slides
    inside, between = (nf.MORE, nf.SAME_SLIDE), (nf.MORE, nf.NONE)
    separation = {
        inside: (0.91, 0.89, 0.95, 0.95),
        (nf.LITTLE, nf.SAME_SLIDE): (0.84, 0.79, 0.9, 0.905),
        between: (0.94, 0.95, 0.96, 0.98),
        (nf.MORE, nf.OTHER_MORE): (0.9, 0.87, 0.94, 0.945),
        GAIN: (0.03, 0.06, 0.01, 0.03),  # between slides minus inside a slide
    }
    # benign epithelium called at a matched recall: slides with carcinoma, without, the gap
    gap = f"{rbt.POSITIVE} minus slides without carcinoma"
    called = {
        rbt.POSITIVE: (0.10, 0.14, 0.09, 0.11),
        rbt.NEGATIVE: (0.08, 0.06, 0.07, 0.04),
        gap: (0.02, 0.08, 0.02, 0.07),
    }
    # with a tumour donor every model finds all, texture with the long reach 0.9
    tumour = {("texture", 85): 0.9}
    of_cell = {
        cell: rbt.readings(
            config,
            curves_of(config, radii_of(config, 1, 50, size), 1, tumour.get(cell)),
        )
        | {("recall, little carcinoma", "nothing"): np.full(4, natural[cell])}
        | {
            (rbt.separation_name(*pair), "nothing"): np.full(4, values[i])
            for pair, values in separation.items()
        }
        | {
            (rbt.matched_name(0.9, where), "nothing"): np.full(4, values[i])
            for where, values in called.items()
        }
        for i, (cell, size) in enumerate(everywhere.items())
    }
    # one resample in which texture finds half of no piece at the long reach
    of_cell["texture", 85][rbt.SIZE, "all"][3] = np.nan
    table = rbt.contrast_table(config, of_cell)
    sizes = table[(table["quantity"] == rbt.SIZE) & (table["replaced"] == "all")]
    t = sizes.set_index(["contrast", "of", "scale"])
    assert t.loc[("", "texture, dilation 85", ""), "value"] == pytest.approx(230)
    assert t.loc[("reach", "outlines", "difference"), "value"] == pytest.approx(100)
    assert t.loc[("reach", "texture", "ratio"), "lo"] == pytest.approx(2.3)
    assert t.loc[("token", "dilation 85", "ratio"), "value"] == pytest.approx(1.15)
    both = t.loc[("interaction", "", "difference")]
    assert both["value"] == pytest.approx(30)
    assert both["resolved"] == pytest.approx(2 / 3)
    assert t.loc[("interaction", "", "ratio"), "hi"] == pytest.approx(1.15)

    rules = rbt.rule_table(config, table)
    # per token or reach, once; then the separation: a token each, both together twice, per
    # token; the three benign populations; the recall lost to a benign donor
    populations, lost, matched = 1 + 1 + 1, 2 + 1, 2 + 2 + 2
    assert len(rules) == (2 + 1 + 2 + 2 + 2 + 2 + 2) + (1 + 1 + 1 + 1 + 2) + (
        populations + lost + matched
    )
    wider = rules[rules["quantity"] == rbt.matched_name(0.9, gap)]
    assert wider["of"].tolist() == ["outlines", "texture"]
    assert wider["value"].tolist() == pytest.approx([0.06, 0.05])
    assert set(rules["read"]) == {"holds"}
    of_slide = rules[rules["quantity"] == rbt.separation_name(*inside)]
    assert of_slide["of"].tolist() == ["outlines", "texture", ""]
    assert of_slide["value"].tolist() == pytest.approx([-0.02, 0, 0.02])
    gain = rules[rules["quantity"] == rbt.separation_name(*between)]
    assert gain["value"].tolist() == pytest.approx([0.01, 0.02])
    apart = rules[rules["quantity"] == rbt.separation_name(*GAIN)]
    assert apart["of"].tolist() == ["outlines", ""]
    assert apart["value"].tolist() == pytest.approx([0.03, -0.01])
    others = rules[rules["quantity"] == rbt.separation_name(nf.MORE, nf.OTHER_MORE)]
    assert (others["of"].tolist(), others["value"].tolist()) == (
        ["outlines"],
        pytest.approx([-0.03]),
    )
    less = rules[rules["quantity"] == f"{rbt.LOSS}, mean of 40 to 320"]
    assert less["of"].tolist() == ["outlines", "texture", "dilation 85"]
    with_texture = 0.1 * np.log2(2.3) - 0.1  # a larger piece is needed, less is lost
    assert less["value"].tolist() == pytest.approx(
        [0.1, with_texture, 0.1 * np.log2(1.15) - 0.1]
    )
    first_look = config_of("epoch=199", "kinds=[pieces,validation]")
    pieces_only = rbt.rule_table(first_look, table[table["replaced"] != "nothing"])
    assert len(pieces_only) == 2 + 1 + 2 + 2 + 2 + lost


def test_a_rule_holds_over_the_seeds_if_every_seed_lies_inside() -> None:
    config = config_of("kinds=[pieces,validation]")
    # the sizes with everything replaced; with the second seed outlines need less at the long reach
    sizes = {0: (100, 200, 100, 230), 1: (100, 90, 100, 230)}
    of_seed = {
        seed: {
            rbt.STATED: {
                cell: rbt.readings(
                    config, curves_of(config, radii_of(config, 1, 50, size))
                )
                for cell, size in zip(CELLS, of_cells, strict=True)
            }
        }
        for seed, of_cells in sizes.items()
    }
    contrasts = rbt.contrasts_of(config, rbt.mean_of_seeds(of_seed))
    by_seed = pd.concat(
        [rbt.contrasts_of(config, r).assign(seed=seed) for seed, r in of_seed.items()],
        ignore_index=True,
    )
    assert set(contrasts["same_rate_on"]) == {rbt.STATED}
    rules = rbt.rule_table(config, contrasts, by_seed)
    raises = rules[rules["rule"] == "a longer reach raises the recovery size"]
    raises = raises.set_index("of")
    assert raises["value"].tolist() == pytest.approx([45, 130])
    assert raises.loc["outlines", "values_of_seeds"] == pytest.approx([100, -10])
    read = ["read", "every_seed_inside", "over_seeds"]
    assert raises.loc["outlines", read].tolist() == ["holds", False, "undecided"]
    assert raises.loc["texture", read].tolist() == ["holds", True, "holds"]
    assert "over_seeds" not in rbt.rule_table(config, contrasts)


@pytest.mark.parametrize("family", ["sage", "mpnn"])
def test_a_family_with_one_token_is_read_for_its_reach(family: str) -> None:
    config = config_of(name=f"reach_by_token_{family}")
    arm = f"radboud_{family}"
    assert rbt.tokens_of(config) == {"outlines": arm}
    cells = rbt.cells_of(config, [run_of(arm, d, 0) for d in (9, 85, 1)])
    assert list(cells) == [("outlines", 1), ("outlines", 85)]
    assert rbt.seeds_of(config, cells) == [0]

    inside, between = (nf.MORE, nf.SAME_SLIDE), (nf.MORE, nf.NONE)
    others = (nf.MORE, nf.OTHER_MORE)
    read = {1: (60, 0.7, 0.9, 0.92, 0.89), 85: (300, 0.6, 0.87, 0.96, 0.85)}
    of_cell = {
        ("outlines", d): rbt.readings(
            config, curves_of(config, radii_of(config, 1, 50, size))
        )
        | {("recall, little carcinoma", "nothing"): np.full(4, natural)}
        | {(rbt.separation_name(*inside), "nothing"): np.full(4, within)}
        | {(rbt.separation_name(*between), "nothing"): np.full(4, across)}
        | {(rbt.separation_name(*others), "nothing"): np.full(4, elsewhere)}
        | {(rbt.separation_name(*GAIN), "nothing"): np.full(4, across - within)}
        for d, (size, natural, within, across, elsewhere) in read.items()
    }
    table = rbt.contrast_table(config, of_cell)
    assert set(table["contrast"]) == {"", "reach"}  # no second token to set it against
    sizes = table[(table["quantity"] == rbt.SIZE) & (table["replaced"] == "all")]
    t = sizes.set_index(["contrast", "of", "scale"])
    assert t.loc[("", "outlines, dilation 85", ""), "value"] == pytest.approx(300)
    assert t.loc[("reach", "outlines", "difference"), "value"] == pytest.approx(240)
    assert t.loc[("reach", "outlines", "ratio"), "value"] == pytest.approx(5)

    rules = rbt.rule_table(config, table)
    assert len(rules) == 4 + 3
    assert set(rules["read"]) == {"holds"}
    lost = 0.1 * np.log2(300 / 60)  # of the recall with a tumour donor, to a benign one
    assert rules["value"].tolist() == pytest.approx(
        [240, -0.1, -0.03, 0.04, -0.04, 0.07, lost]
    )
    pieces_only = rbt.rule_table(
        config_of("kinds=[pieces,validation]", name=f"reach_by_token_{family}"),
        table[table["replaced"] != "nothing"],
    )
    assert pieces_only["rule"].tolist() == [
        "a longer reach raises the recovery size",
        "a longer reach loses more recall to a benign donor",
    ]


@pytest.mark.parametrize(
    ("silhouette", "beside_texture", "beside_outlines"),
    [
        # the silhouette as outlines: texture needs less at the long reach, and loses less to it
        ((85, 300), ["holds", "holds", "holds"], ["holds", "holds"]),
        # the silhouette as texture: the smaller size comes with the encoder
        ((85, 200), ["fails", "holds", "fails"], ["fails", "holds"]),
    ],
)
def test_the_silhouette_is_read_beside_texture_and_beside_outlines(
    silhouette: tuple[int, int], beside_texture: list[str], beside_outlines: list[str]
) -> None:
    # half of a piece is found from these sizes on, with dilation 1 and 85
    sizes = {"outlines": (80, 320), "silhouette": silhouette, "texture": (83, 210)}
    short, long = silhouette

    def rules_of(name: str, poor: str, rich: str) -> pd.DataFrame:
        config = config_of("kinds=[pieces,validation]", name=name)
        assert list(rbt.tokens_of(config)) == [poor, rich]
        of_cell = {
            (token, d): rbt.readings(
                config, curves_of(config, radii_of(config, 1, 50, size))
            )
            for token in (poor, rich)
            for d, size in zip((1, 85), sizes[token], strict=True)
        }
        return rbt.rule_table(config, rbt.contrast_table(config, of_cell))

    rules = rules_of("reach_by_token_mask", "silhouette", "texture")
    assert rules["of"].tolist() == ["dilation 85", "dilation 1", ""]
    assert rules["value"].tolist() == pytest.approx(
        [210 / long, 83 / short, (210 / 83) / (long / short)]
    )
    assert rules["read"].tolist() == beside_texture

    rules = rules_of("reach_by_token_mask_outlines", "outlines", "silhouette")
    assert rules["of"].tolist() == ["dilation 85", "dilation 1"]
    assert rules["value"].tolist() == pytest.approx([long / 320, short / 80])
    assert rules["read"].tolist() == beside_outlines


def test_the_tokens_are_one_or_two_with_their_own_labels() -> None:
    two = config_of()
    assert rbt.tokens_of(two) == {
        "outlines": "radboud_rpv",
        "texture": "radboud_rpv_texture",
    }
    twice = "reach_by_token.tokens=[{label:a,arm:x},{label:a,arm:y}]"
    with pytest.raises(AssertionError, match="named twice"):
        rbt.tokens_of(config_of(twice))
    three = "reach_by_token.tokens=[{label:a,arm:x},{label:b,arm:y},{label:c,arm:z}]"
    with pytest.raises(AssertionError, match="one token, or"):
        rbt.tokens_of(config_of(three))


def test_rules_for_the_tissue_of_the_own_slide() -> None:
    config = config_of("kinds=[pieces,validation,same_slide]")
    own, other = (f"{t}, 450 um" for t in (nx.OWN, nx.OTHER))
    ms = [int(m) for m in config.same_slide.sizes]
    pieces = rbt.readings(config, curves_of(config, radii_of(config, 1, 50, 100)))
    # half of a piece is found from these sizes on, in either tissue
    sizes = {"outlines": {own: 60, other: 60}, "texture": {own: 40, other: 80}}
    of_cell = {}
    for token, dilation in CELLS:
        recall = {
            t: np.tile(np.clip(0.5 + 0.1 * np.log2(np.array(ms) / size), 0, 1), (4, 1))
            for t, size in sizes[token].items()
        }
        read = rbt.same_slide_readings(config, ms, recall)
        of_cell[token, dilation] = pieces | read
    rules = rbt.rule_table(config, rbt.contrast_table(config, of_cell))
    rules = rules[rules["replaced"].str.startswith(nx.OWN)]
    assert len(rules) == 2 + 2 + 1  # at either reach, and once
    assert set(rules["read"]) == {"holds"}
    ratio = rules.loc[rules["scale"] == "ratio", "value"]
    assert ratio.tolist() == pytest.approx([2 / 3] * 2)


def test_rules_for_a_piece_that_is_alone_in_its_crop() -> None:
    kinds = "kinds=[pieces,validation,same_slide,same_slide_alone]"
    config = config_of(kinds)
    own, other = (f"{t}, 450 um" for t in (nx.OWN, nx.OTHER))
    alone, other_alone = (f"{t}, {nx.ALONE}" for t in (own, other))
    ms = [int(m) for m in config.same_slide.sizes]
    pieces = rbt.readings(config, curves_of(config, radii_of(config, 1, 50, 100)))
    # recall at every size: with the other tumour in view every model finds 0.8; alone the
    # short reach as much, outlines 0.3 less with the long reach and texture 0.02 less, and in
    # tissue of another slide texture 0.2 less again with the long reach
    level = {
        ("outlines", 1): (0.8, 0.8),
        ("outlines", 85): (0.5, 0.5),
        ("texture", 1): (0.8, 0.8),
        ("texture", 85): (0.78, 0.58),
    }
    of_cell = {}
    for cell, (in_own, in_other) in level.items():
        at = {own: 0.8, other: 0.8, alone: in_own, other_alone: in_other}
        recall = {t: np.full((4, len(ms)), v) for t, v in at.items()}
        of_cell[cell] = pieces | rbt.same_slide_readings(config, ms, recall)
    rules = rbt.rule_table(config, rbt.contrast_table(config, of_cell))
    rules = rules[rules["replaced"].str.contains(nx.ALONE)].set_index("rule")
    assert len(rules) == 4 + 2 + 3
    costs_texture = "the longer reach costs texture also in tissue of its own slide"
    assert rules.loc[costs_texture, "read"] == "fails"  # 0.02 is nothing that matters
    assert rules.loc[costs_texture, "value"] == pytest.approx(-0.02)
    assert set(rules.drop(index=costs_texture)["read"]) == {"holds"}
    less = "the longer reach costs the richer token less of a piece that is alone in its crop"
    assert rules.loc[less, "value"] == pytest.approx(0.28)

    for_sage = config_of(kinds, name="reach_by_token_sage")
    of_sage = {cell: read for cell, read in of_cell.items() if cell[0] == "outlines"}
    rules = rbt.rule_table(for_sage, rbt.contrast_table(for_sage, of_sage))
    rules = rules[rules["replaced"].str.contains(nx.ALONE)]
    assert (len(rules), set(rules["read"])) == (2 + 2, {"holds"})


def test_rules_for_the_controls_of_a_piece_alone_in_its_crop() -> None:
    kinds = "kinds=[pieces,validation,same_slide,same_slide_alone,same_slide_controls]"
    config = config_of(kinds)
    own, other, beside = (f"{t}, 450 um" for t in (nx.OWN, nx.OTHER, nx.MIXED))
    alone = {t: f"{t}, {nx.ALONE}" for t in (own, other, beside)}
    field = f"{nx.OTHER}, all, {nx.ALONE}"
    ms = [int(m) for m in config.same_slide.sizes]
    pieces = rbt.readings(config, curves_of(config, radii_of(config, 1, 50, 100)))
    # recall at every size, alone in the crop: own slide, other slide within 450 um, the other
    # slide everywhere, another slide with carcinoma
    level = {
        ("outlines", 1): (0.8, 0.8, 0.8, 0.8),
        ("outlines", 85): (0.5, 0.45, 0.4, 0.5),
        ("texture", 1): (0.8, 0.7, 0.7, 0.7),
        ("texture", 85): (0.6, 0.4, 0.5, 0.42),
    }
    of_cell = {}
    for cell, (in_own, in_other, in_field, in_beside) in level.items():
        at = {own: 0.8, other: 0.8, alone[own]: in_own, alone[other]: in_other}
        at |= {field: in_field, alone[beside]: in_beside}
        recall = {t: np.full((4, len(ms)), v) for t, v in at.items()}
        of_cell[cell] = pieces | rbt.same_slide_readings(config, ms, recall)
    rules = rbt.rule_table(config, rbt.contrast_table(config, of_cell))
    rules = rules[rules["rule"].str.contains("intact field|gaps|with carcinoma")]
    assert len(rules) == 2 + 2 + 2 + 2
    read = rules.set_index(["rule", "of"])["read"]
    gaps = "the gaps of a crop do not lower the recall of the long reach"
    # texture finds 0.1 less in the crop with gaps than in the intact field
    assert read[f"{gaps} (texture)", "texture, dilation 85"] == "fails"
    assert read[f"{gaps} (outlines)", "outlines, dilation 85"] == "holds"
    assert set(read.drop(index=f"{gaps} (texture)", level=0)) == {"holds"}
    value = rules.set_index("rule")["value"]
    costs = [r for r in value.index if "with carcinoma" in r]
    assert value[costs].tolist() == pytest.approx([0.02, 0.18])

    for_sage = config_of(kinds, name="reach_by_token_sage")
    of_sage = {cell: read for cell, read in of_cell.items() if cell[0] == "outlines"}
    rules = rbt.rule_table(for_sage, rbt.contrast_table(for_sage, of_sage))
    rules = rules[rules["rule"].str.contains("intact field|gaps")]
    assert (len(rules), set(rules["read"])) == (3, {"holds"})


@pytest.mark.parametrize(
    ("lo", "hi", "inside", "read"),
    [
        (1, 5, (0, math.inf), "holds"),
        (-1, 5, (0, math.inf), "undecided"),
        (-5, -1, (0, math.inf), "fails"),
        (-20, 70, (-60, 60), "undecided"),
        (61, 90, (-60, 60), "fails"),
        (math.nan, math.nan, (0.8, math.inf), "undecided"),
    ],
)
def test_outcome(lo: float, hi: float, inside: tuple, read: str) -> None:
    assert rbt.outcome(lo, hi, inside) == read
