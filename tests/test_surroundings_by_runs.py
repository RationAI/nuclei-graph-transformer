from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from numpy.typing import NDArray
from omegaconf import DictConfig, OmegaConf

import postprocessing.context_paper.explicit_surroundings as explicit
import postprocessing.context_paper.gated_reaches as gated
import postprocessing.context_paper.reach_by_token as rbt
import postprocessing.context_paper.regions_by_reach as rr
import postprocessing.context_paper.separation_by_distance as sbd
import postprocessing.context_paper.surroundings_by_runs as sr
from tests.test_regions_by_reach import config_of


NAMES = [
    "surroundings_by_runs_radboud",
    "surroundings_by_benign_radboud",
    "surroundings_by_runs_mmci",
]


@pytest.fixture(scope="module", params=NAMES)
def config(request: pytest.FixtureRequest) -> DictConfig:
    return config_of(name=request.param)


def tissue(seed: int = 0) -> sbd.Nuclei:
    """Six slides of 400 nuclei: two with a large tumour, two with one small focus, two without."""
    rng = np.random.default_rng(seed)
    xy, y = rng.uniform(0, 2000, (6, 400, 2)), np.zeros((6, 400), np.int8)
    for s in (0, 1):
        y[s] = xy[s, :, 0] < 1000
    for s in (2, 3):
        xy[s, :5] = 1000 + rng.uniform(-15, 15, (5, 2))
        y[s, :5] = 1
    n = 6 * 400
    return sbd.Nuclei(
        slide_ids=[f"s{s}" for s in range(6)],
        slide=np.repeat(np.arange(6), 400),
        key=np.arange(n, dtype=np.uint64),
        kept=np.ones(n, bool),
        xy=xy.reshape(-1, 2),
        y=y.ravel(),
        negatives={"benign epithelium": (y.ravel() == 0) & (np.arange(n) % 3 == 0)},
        weights=rng.multinomial(6, np.full(6, 1 / 6), 50).astype(np.float64),
        private=[],
    )


def small(config: DictConfig) -> DictConfig:
    config = config.copy()
    OmegaConf.set_struct(config, False)
    config.natural.nuclei = [4, 100]
    return config


def on_tissue(config: DictConfig) -> tuple[sr.Reads, NDArray]:
    n = tissue()
    z = np.random.default_rng(1).normal(2.0 * n.y - 1, 1.0)
    return sr.reads_of(small(config), n), z


def test_the_form_is_the_bounded_layer_as_it_was_read(config: DictConfig) -> None:
    read = config_of(name="bounded_surroundings")
    layer = next(a for a in read.explicit_surroundings.added if a.get("bounded"))
    form = config.fixed_form
    assert list(form.radii_um) == list(layer.radii_um)
    assert form.strength == layer.strength and form.bounded
    ours, theirs = config.explicit_surroundings, read.explicit_surroundings
    for key in ("cell_um", "prior", "prior_nuclei", "clip", "groups"):
        assert ours[key] == theirs[key], key
    assert ours.logit_clip == read.fusion.logit_clip
    for key in ("nuclei", "alone_um", "min_benign"):
        assert config.natural[key] == read.natural[key], key
    for m in config.model_pairs.models:
        if "plain" in m.label:  # the same form without its bound
            assert m.surroundings == {**form, "bounded": False}
        else:
            assert m.get("surroundings") in (None, form)


def test_every_model_and_rule_is_known(config: DictConfig) -> None:
    labels = {str(m.label) for m in config.model_pairs.models}
    for m in config.model_pairs.models:
        assert m.of in config.separation.models
        if m.get("joined") is not None:
            assert m.joined.far in config.separation.models
    pairs = {f"{p.model} against {p.reference}" for p in config.model_pairs.pairs}
    assert {str(p[k]) for p in config.model_pairs.pairs for k in p} <= labels
    read = sr.readings(small(config), *on_tissue(config), threshold=0.0)
    for rule in config.surroundings_by_runs.rules:
        assert (rule.quantity, rule.replaced) in read, rule.quantity
        assert rule.of in (pairs if rule.contrast else labels), rule.of
        assert set(rule.get("at", [])) <= {rr.HALF, rr.TABLE}


def test_the_foci_are_linked_by_short_steps() -> None:
    n = tissue()
    focus = sr.linked_foci(n, 50.0)
    assert ((focus >= 0) == (n.y == 1)).all()
    for s in (2, 3):
        assert set(focus[(n.slide == s) & (n.y == 1)]) == {0}
    # against all distances: what is reached by steps between near nuclei
    use = np.flatnonzero((n.slide == 0) & (n.y == 1))
    reached = np.hypot(*(n.xy[use, None] - n.xy[None, use]).transpose(2, 0, 1)) <= 50.0
    for _ in range(9):  # paths of up to 2^9 steps
        reached = (reached.astype(float) @ reached.astype(float)) > 0
    assert ((focus[use, None] == focus[None, use]) == reached).all()


def test_the_readings_against_the_labels(config: DictConfig) -> None:
    config = small(config)
    on, z = on_tissue(config)
    n, t = on.nuclei, 0.3
    read = {name: x for (name, _), x in sr.readings(config, on, z, t).items()}
    called = z >= t
    assert read[sr.ALL_BENIGN][0] == pytest.approx(called[n.y == 0].mean())
    of_slides = [called[n.slide == s].mean() for s in (4, 5)]
    assert read[sr.NEGATIVE][0] == pytest.approx(np.mean(of_slides))
    alone = (n.y == 1) & (on.share < 0.1)
    assert alone.any()
    assert read[sr.ALONE][0] == pytest.approx(called[alone].mean())
    among = (n.y == 0) & (on.share >= 0.5)
    assert among.any()
    assert read[sr.SURROUNDED][0] == pytest.approx(called[among].mean())
    foci = [called[(n.slide == s) & (n.y == 1)].mean() for s in (2, 3)]
    assert read["recall, isolated foci"][0] == pytest.approx(np.mean(foci))
    assert not any("epithelium" in name for name in read)
    assert all(len(x) == 1 + len(n.weights) for x in read.values())


def test_a_part_of_the_benign_nuclei_sets_its_own_threshold(config: DictConfig) -> None:
    config, n = small(config), tissue()
    config.surroundings_by_runs.benign = ["benign epithelium", sr.APART]
    on = sr.reads_of(config, n)
    assert list(on.benign) == [rr.TABLE, "benign epithelium", sr.APART]
    assert (on.benign[sr.APART] == ((n.y == 0) & (on.share < 0.1))).all()
    z = np.random.default_rng(1).normal(2.0 * n.y - 1, 1.0)
    inside = next(
        name for name, _ in sr.readings(config, on, z, 0.0) if "the same slide" in name
    )
    for where, of in on.benign.items():
        read = sr.readings(config, on, z, 0.0, where)[inside, rbt.UNTOUCHED][0]
        slides = [
            (z[(n.slide == s) & (n.y == 1), None] > z[(n.slide == s) & of]).mean()
            for s in on.sides[where].slides["more carcinoma"]
        ]
        assert read == pytest.approx(np.mean(slides)), where


def test_left_out_nuclei_count_around_the_others(
    config: DictConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    n = tissue()
    z = np.random.default_rng(1).normal(2.0 * n.y - 1, 1.0)
    p = 1 / (1 + np.exp(-z))
    kept = np.random.default_rng(2).random(len(p)) < 0.8
    evaluated = n._replace(
        slide=n.slide[kept], key=n.key[kept], xy=n.xy[kept], y=n.y[kept], kept=kept
    )
    stored = pd.DataFrame({"slide": n.slide, "key": n.key, "p": p})
    monkeypatch.setattr(sbd, "stored_predictions", lambda *_: stored)
    bounded = [m for m in config.model_pairs.models if "bounded" in m.label]
    m = bounded[0]
    term = np.mean(
        [
            explicit.surroundings_term(config, n.slide, n.xy, z, r)
            for r in (100.0, 200.0, 450.0)
        ],
        axis=0,
    )
    want = gated.smooth_bound(z, term, 1.0)[kept]
    got = sr.logits_of(config, evaluated, sr.Tissue(n.slide, n.xy), m, 0)
    assert np.allclose(got, want, atol=1e-4)
    change, confirmed = got - z[kept], term[kept] > 0
    assert (change[confirmed] >= -1e-4).all() and (change[~confirmed] <= 1e-4).all()


def test_two_models_are_joined_without_a_fit() -> None:
    near, far = np.array([-2.0, 0.0, 3.0]), np.array([1.0, -1.0, 1.0])
    mean = sr.joined(OmegaConf.create({"rule": "mean"}), near, far)
    assert np.allclose(mean, [-0.5, -0.5, 2.0])
    fifth = {"rule": "weighted average", "share": 0.2}
    assert np.allclose(sr.joined(OmegaConf.create(fifth), near, far), [-1.4, -0.2, 2.6])
    bound = sr.joined(OmegaConf.create({"rule": "smooth bound", "a": 0.25}), near, far)
    assert np.allclose(bound, gated.smooth_bound(near, far, 0.25))
    with pytest.raises(AssertionError):
        sr.joined(OmegaConf.create({"rule": "gate"}), near, far)


def test_the_tables_of_a_small_cohort(
    config: DictConfig, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    config, n = small(config), tissue()
    config.surroundings_by_runs.workers = 2

    def stored(_: DictConfig, nuclei: sbd.Nuclei, run: str) -> pd.DataFrame:
        rng = np.random.default_rng(sum(map(ord, run)))
        p = 1 / (1 + np.exp(-rng.normal(2.0 * nuclei.y - 1, 1.0)))
        return pd.DataFrame({"slide": nuclei.slide, "key": nuclei.key, "p": p})

    monkeypatch.setattr(sbd, "stored_predictions", stored)
    models = config.model_pairs.models
    far = {str(m.joined.far) for m in models if m.get("joined") is not None}
    for name in {str(m.of) for m in models} | far:
        config.separation.models[name].eval_runs = [f"{name} a", f"{name} b"]
    sr.analyze(config, n, tmp_path)
    pairs = pd.read_csv(tmp_path / "pairs.csv")
    parts = list(config.surroundings_by_runs.benign)
    assert set(pairs["same_rate_on"]) == {rr.HALF, rr.TABLE, *parts}
    assert set(pairs["replaced"]) == {rbt.UNTOUCHED}
    rate = pairs[
        (pairs["quantity"] == sr.ALL_BENIGN)
        & (pairs["same_rate_on"] == rr.TABLE)
        & pairs["contrast"].isna()
    ]
    assert len(rate) == len(models)
    assert np.allclose(rate["value"], float(config.regions.table_rate), atol=2e-3)
    if config.surroundings_by_runs.rules:
        rules = pd.read_csv(tmp_path / "rules.csv")
        assert set(rules["read"]) <= {"holds", "fails", "undecided", "not read"}
