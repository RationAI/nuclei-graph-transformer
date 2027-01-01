"""The tumour burden of a slide per group of slides, on small cases with known values."""

import numpy as np
import pytest
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig

import postprocessing.context_paper.burden_by_reach as bb
import postprocessing.context_paper.model_pairs as mp
import postprocessing.context_paper.reach_by_token as rbt
import postprocessing.context_paper.separation_by_distance as sbd
from postprocessing.common import REPO


SEEDS = "burden_by_reach_seeds"
# (carcinoma, benign) nuclei of a slide: none, 0.5 %, 1 %, 5 %, 30 %, 50 % and 80 %
COUNTS = [(0, 100), (1, 199), (1, 99), (5, 95), (30, 70), (50, 50), (80, 20)]


def config_of(*overrides: str, name: str = "burden_by_reach") -> DictConfig:
    name = f"+postprocessing=context_paper/{name}"
    with initialize_config_dir(str(REPO / "configs"), version_base=None):
        return compose("postprocessing", overrides=[name, *overrides])


def nuclei_of(counts: list[tuple[int, int]]) -> sbd.Nuclei:
    """Slides with these numbers of carcinoma and benign nuclei, the carcinoma first."""
    slide = np.concatenate([np.full(c + b, s) for s, (c, b) in enumerate(counts)])
    y = np.concatenate([np.r_[np.ones(c), np.zeros(b)] for c, b in counts])
    y = y.astype(np.int8)
    return sbd.Nuclei(
        slide_ids=[str(s) for s in range(len(counts))],
        slide=slide.astype(np.int64),
        key=np.arange(len(y), dtype=np.uint64),
        kept=np.ones(len(y), bool),
        xy=np.zeros((len(y), 2)),
        y=y,
        negatives={"benign epithelium": y == 0, "all benign nuclei": y == 0},
        weights=np.ones((1, len(counts))),
        private=[],
    )


def test_slides_are_grouped_by_their_annotated_share() -> None:
    on = bb.slides_of(config_of(), nuclei_of(COUNTS))
    groups = {name: chosen.tolist() for name, chosen in on.groups.items()}
    assert groups == {
        bb.NONE: [0],
        "<1%": [1],
        "1-5%": [2],  # a share on an edge belongs to the group above it
        "5-20%": [3],
        "20-50%": [4],
        ">50%": [5, 6],
        bb.WITH: [1, 2, 3, 4, 5, 6],
        bb.ALL: [0, 1, 2, 3, 4, 5, 6],
    }
    assert on.share.tolist() == [0, 0.005, 0.01, 0.05, 0.3, 0.5, 0.8]
    table = bb.group_table(on).set_index("slides")
    assert table.loc[">50%", "number of slides"] == 2
    assert table.loc[">50%", "annotated share"] == pytest.approx(0.65)


def test_a_slide_needs_benign_nuclei_and_two_classes() -> None:
    config = config_of()
    with pytest.raises(AssertionError, match="without benign"):
        bb.slides_of(config, nuclei_of([(10, 0), (0, 10)]))
    other = nuclei_of([(1, 9)])
    other.y[0] = 2
    with pytest.raises(AssertionError, match="neither"):
        bb.slides_of(config, other)


def test_parts_of_a_slide() -> None:
    n = nuclei_of([(10, 30), (0, 20)])
    on = bb.slides_of(config_of(), n)
    called = np.zeros(len(n.y))
    called[:6] = 1  # 6 of the 10 carcinoma nuclei
    called[10:13] = 1  # 3 of the 30 benign nuclei of the first slide
    called[40:45] = 1  # 5 of the 20 benign nuclei of the second
    parts = bb.parts_of(n, on, called)
    first = {quantity: x[0] for quantity, x in parts.items()}
    assert first == pytest.approx(
        {
            bb.CALLED: 9 / 40,
            bb.MISSED: 4 / 40,
            bb.FALSE: 3 / 40,
            bb.ERROR: -1 / 40,
            bb.ABSOLUTE: 1 / 40,
            bb.FOUND: 0.6,
            bb.RATE: 0.1,
        }
    )
    assert parts[bb.CALLED][1] == parts[bb.ERROR][1] == parts[bb.RATE][1] == 0.25
    assert np.isnan(parts[bb.FOUND][1])  # no carcinoma to find
    # the error is what is called in error minus what is missed
    assert np.allclose(parts[bb.ERROR], parts[bb.FALSE] - parts[bb.MISSED])
    assert np.allclose(parts[bb.ERROR], parts[bb.CALLED] - on.share)


def test_every_slide_counts_once_and_resamples_reweight_slides() -> None:
    n = nuclei_of([(60, 40), (600, 400), (0, 50)])
    on = bb.slides_of(config_of(), n)
    called = (n.y == 1).astype(np.float64)
    called[:30] = (
        0  # half of the carcinoma of the small slide is missed, none of the large
    )
    W = np.array([[2.0, 0.0, 1.0], [0.0, 3.0, 0.0], [0.0, 0.0, 3.0]])
    read = bb.burden_readings(on, bb.parts_of(n, on, called), W)
    found = read[bb.FOUND, ">50%"]
    assert found[0] == pytest.approx(0.75)  # the mean of 0.5 and 1, not 630 of 660
    assert found[1:3].tolist() == [0.5, 1.0]
    assert np.isnan(found[3])  # a resample without a slide of the group
    assert read[bb.MISSED, bb.ALL][0] == pytest.approx(0.3 / 3)
    assert read[bb.CALLED, bb.NONE].tolist()[:2] == [0.0, 0.0]
    assert (bb.FOUND, bb.NONE) not in read and (bb.FOUND, bb.ALL) not in read
    assert (bb.FOUND, bb.WITH) in read


def test_the_slope_of_a_line_is_read_in_every_resample() -> None:
    n = nuclei_of(COUNTS)
    on = bb.slides_of(config_of(), n)
    share = on.share
    W = np.array([[1.0, 2, 0, 1, 3, 0, 1], [0.0, 0, 1, 1, 0, 2, 2]])
    line = bb.slope(share, 0.1 + 0.8 * share, on.groups[bb.ALL], W)
    assert line == pytest.approx([0.8, 0.8, 0.8])
    # a model that pushes every slide towards what it mostly holds is the steeper one
    pushed = np.where(share > 0.5, share + 0.1, share - 0.1 * (share > 0))
    assert bb.slope(share, pushed, on.groups[bb.WITH], W)[0] > 1
    assert np.isnan(bb.slope(share, share, on.groups[bb.NONE], W)).all()


def readings_of(config: DictConfig, perfect: bool) -> rbt.Readings:
    """A model that calls the carcinoma alone, or one that calls every nucleus."""
    n = nuclei_of(COUNTS)
    on = bb.slides_of(config, n)
    called = (n.y == 1).astype(np.float64) if perfect else np.ones(len(n.y))
    W = np.array([[1.0, 1, 1, 1, 1, 1, 1], [2.0, 1, 1, 2, 1, 0, 0]])
    return bb.burden_readings(on, bb.parts_of(n, on, called), W)


@pytest.mark.parametrize("name", ["burden_by_reach", SEEDS])
def test_rules_are_read_on_every_pair_at_their_thresholds(name: str) -> None:
    config = config_of(name=name)
    models = mp.models_named(config)
    # every model of the longer reach calls the carcinoma alone, the others every nucleus
    of_model = {m: readings_of(config, m.endswith("dilation 85")) for m in models}
    wheres = [rbt.STATED, rbt.NEGATIVE, bb.HALF]
    pairs = mp.pairs_of(config, dict.fromkeys(wheres, of_model))
    rules = bb.rules_read(config, pairs, pairs.assign(seed=0))
    n_pairs, stated = len(mp.pairs_named(config)), len(config.burden.rules)
    assert len(rules) == n_pairs * (3 * (stated - 1) + 2)
    first = rules[rules["rule"].str.startswith("1 ")]
    assert set(first["same_rate_on"]) == {rbt.STATED, bb.HALF}
    assert (first["value"] == -1).all() and (first["read"] == "holds").all()
    # the model of the shorter reach finds all carcinoma, so the longer one finds no more
    found = rules[rules["quantity"] == bb.FOUND]
    assert (found["value"] == 0).all() and (found["read"] == "undecided").all()
    absolute = rules[rules["quantity"] == bb.ABSOLUTE]
    assert (absolute["read"] == "fails").all()
    named = bb.named_by_slides(rules)
    assert "slides" in named and "replaced" not in named and "bound" not in named


@pytest.mark.parametrize("name", ["burden_by_reach", SEEDS])
def test_configs_name_pairs_of_the_reach_and_known_quantities(name: str) -> None:
    config = config_of(name=name)
    assert list(config.kinds) == ["validation", "test"]
    pairs = mp.pairs_named(config)
    for model, reference in pairs:
        same = model.removesuffix("dilation 85")
        assert model != same and reference == f"{same}dilation 1"
    assert len(pairs) * 2 == len(mp.models_named(config))
    quantities = {
        bb.CALLED,
        bb.MISSED,
        bb.FALSE,
        bb.ERROR,
        bb.ABSOLUTE,
        bb.FOUND,
        bb.RATE,
        bb.SLOPE,
    }
    groups = {bb.NONE, bb.WITH, bb.ALL, *map(str, config.burden.groups)}
    for rule in config.burden.rules:
        assert rule.quantity in quantities and rule.slides in groups, rule.rule
        assert rule.contrast == mp.PAIR and rule.scale == "difference", rule.rule
        assert set(rule.get("at", [])) <= {rbt.STATED, rbt.NEGATIVE, bb.HALF}
    numbers = [str(rule.rule).split()[0] for rule in config.burden.rules]
    assert numbers == [str(i + 1) for i in range(len(numbers))]
    seeds = [0, 1, 2] if name == SEEDS else [0]
    assert list(config.reach_by_token.seeds) == seeds
