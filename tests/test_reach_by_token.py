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
from postprocessing.common import REPO
from postprocessing.context_paper.arm_predictions import TrainingRun


CELLS = [("outlines", 1), ("outlines", 85), ("texture", 1), ("texture", 85)]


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
    cells = rbt.cells_of(config_of(), runs)
    assert list(cells) == CELLS
    assert {c: sorted(of) for c, of in cells.items()} == {
        CELLS[0]: [0],
        CELLS[1]: [0, 1],
        CELLS[2]: [0, 1],
        CELLS[3]: [0, 1],
    }
    assert rbt.seeds_of(cells) == [0]
    runs[0] = run_of("radboud_rpv", 1, 0, test="FAILED")
    first_look = config_of("epoch=199", "kinds=[pieces,validation]")
    assert rbt.cells_of(config_of(), runs)[CELLS[0]] == {}
    assert rbt.seeds_of(rbt.cells_of(first_look, runs)) == [0]
    cells[CELLS[1]].pop(0)
    with pytest.raises(AssertionError, match="outlines, dilation 1"):
        rbt.seeds_of(cells)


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


def curves_of(config: DictConfig, at: dict[float, float], own: float = 1.0) -> dict:
    """Recall curves that reach one half at the size `at[radius]`, three equal resamples."""
    ms = np.array(ps.sizes(config), float)

    def curve(recall: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return recall, np.tile(recall, (3, 1))

    out = {("model", "piece", "none", 0.0): curve(np.full(len(ms), own))}
    for R, size in at.items():
        recall = np.clip(0.5 + 0.1 * np.log2(ms / size), 0, 1)
        out["model", "piece", "T2", R] = curve(recall)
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


def test_seeds_are_averaged_by_nucleus() -> None:
    a = pd.DataFrame({"crop_id": [0, 0, 1], "gid": [5, 6, 5], "z": [1.0, 2.0, 3.0]})
    b = a.assign(z=[3.0, 2.0, 0.0]).iloc[::-1]
    mean = rbt.mean_logit([a, b], ["crop_id", "gid"])
    assert mean["z_model"].tolist() == [2.0, 2.0, 1.5]
    assert rbt.mean_logit([a], ["crop_id", "gid"])["z_model"].tolist() == [1, 2, 3]
    with pytest.raises(AssertionError):
        rbt.mean_logit([a.iloc[:2], b], ["crop_id", "gid"])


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
    assert len(read) == len(nf.SEPARATIONS)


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
    }
    of_cell = {
        cell: rbt.readings(config, curves_of(config, radii_of(config, 1, 50, size)))
        | {("recall, little carcinoma", "nothing"): np.full(4, natural[cell])}
        | {
            (rbt.separation_name(*pair), "nothing"): np.full(4, values[i])
            for pair, values in separation.items()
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
    # per token or reach, once; then the separation: a token each, both together twice, per token
    assert len(rules) == (2 + 1 + 2 + 2 + 2 + 2 + 2) + (1 + 1 + 1 + 1 + 2)
    assert set(rules["read"]) == {"holds"}
    of_slide = rules[rules["quantity"] == rbt.separation_name(*inside)]
    assert of_slide["of"].tolist() == ["outlines", "texture", ""]
    assert of_slide["value"].tolist() == pytest.approx([-0.02, 0, 0.02])
    gain = rules[rules["quantity"] == rbt.separation_name(*between)]
    assert gain["value"].tolist() == pytest.approx([0.01, 0.02])
    first_look = config_of("epoch=199", "kinds=[pieces,validation]")
    pieces_only = rbt.rule_table(first_look, table[table["replaced"] != "nothing"])
    assert len(pieces_only) == 2 + 1 + 2 + 2 + 2


@pytest.mark.parametrize("family", ["sage", "mpnn"])
def test_a_family_with_one_token_is_read_for_its_reach(family: str) -> None:
    config = config_of(name=f"reach_by_token_{family}")
    arm = f"radboud_{family}"
    assert rbt.tokens_of(config) == {"outlines": arm}
    cells = rbt.cells_of(config, [run_of(arm, d, 0) for d in (9, 85, 1)])
    assert list(cells) == [("outlines", 1), ("outlines", 85)]
    assert rbt.seeds_of(cells) == [0]

    inside, between = (nf.MORE, nf.SAME_SLIDE), (nf.MORE, nf.NONE)
    read = {1: (60, 0.7, 0.9, 0.92), 85: (300, 0.6, 0.87, 0.96)}
    of_cell = {
        ("outlines", d): rbt.readings(
            config, curves_of(config, radii_of(config, 1, 50, size))
        )
        | {("recall, little carcinoma", "nothing"): np.full(4, natural)}
        | {(rbt.separation_name(*inside), "nothing"): np.full(4, within)}
        | {(rbt.separation_name(*between), "nothing"): np.full(4, across)}
        for d, (size, natural, within, across) in read.items()
    }
    table = rbt.contrast_table(config, of_cell)
    assert set(table["contrast"]) == {"", "reach"}  # no second token to set it against
    sizes = table[(table["quantity"] == rbt.SIZE) & (table["replaced"] == "all")]
    t = sizes.set_index(["contrast", "of", "scale"])
    assert t.loc[("", "outlines, dilation 85", ""), "value"] == pytest.approx(300)
    assert t.loc[("reach", "outlines", "difference"), "value"] == pytest.approx(240)
    assert t.loc[("reach", "outlines", "ratio"), "value"] == pytest.approx(5)

    rules = rbt.rule_table(config, table)
    assert len(rules) == 4
    assert set(rules["read"]) == {"holds"}
    assert rules["value"].tolist() == pytest.approx([240, -0.1, -0.03, 0.04])
    pieces_only = rbt.rule_table(
        config_of("kinds=[pieces,validation]", name=f"reach_by_token_{family}"),
        table[table["replaced"] != "nothing"],
    )
    assert pieces_only["rule"].tolist() == ["a longer reach raises the recovery size"]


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
