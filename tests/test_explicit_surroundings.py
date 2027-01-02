"""The surroundings of a nucleus added to the score of a local model."""

import inspect
from functools import partial
from itertools import combinations, pairwise
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig, OmegaConf

import nuclei_graph.__main__  # noqa: F401  (the resolvers of the training configs)
import postprocessing.context_paper.explicit_surroundings as ex
import postprocessing.context_paper.gated_reaches as gated
import postprocessing.context_paper.reach_by_token as rbt
from nuclei_graph.data.datamodules.collator import nearest_neighbors
from nuclei_graph.modeling.layers.surroundings import CalledSurroundings
from postprocessing.common import REPO
from postprocessing.context_paper.arm_predictions import TrainingRun
from postprocessing.context_paper.stored_scores import Scores


@pytest.fixture(scope="module")
def config() -> DictConfig:
    with initialize_config_dir(str(REPO / "configs"), version_base=None):
        return compose(
            "postprocessing",
            ["+postprocessing=context_paper/explicit_surroundings"],
        )


def nuclei(seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    slide = np.repeat([0, 1, 2], [400, 1, 300])
    return (
        slide,
        rng.uniform(0, 900, (len(slide), 2)) + 5000,
        rng.normal(0, 2, len(slide)),
    )


def test_the_sums_against_all_distances_between_cells() -> None:
    slide, xy, values = nuclei()
    total, n = ex.per_slide(slide, xy, np.abs(values), 200, 10)
    for a, b in pairwise([0, 400, 401, 701]):
        at = np.floor((xy[a:b] - xy[a:b].min(0)) / 10) * 10
        near = np.hypot(*(at[:, None] - at[None]).transpose(2, 0, 1)) <= 200
        np.fill_diagonal(near, False)
        assert np.array_equal(n[a:b], near.sum(1))
        assert total[a:b] == pytest.approx(near @ np.abs(values[a:b]), abs=1e-6)


def test_the_term_is_the_log_odds_of_the_others(config: DictConfig) -> None:
    slide = np.zeros(4, int)
    xy = np.array([[0.0, 0], [15, 0], [30, 0], [5000, 0]])
    z = np.array([-9.0, 2, 2, 0])
    f = ex.surroundings_term(config, slide, xy, z, 100)
    p = (2 / (1 + np.exp(-2)) + 0.15) / 2.5
    assert f[0] == pytest.approx(np.log(p / (1 - p)))  # its own call plays no part
    assert f[3] == pytest.approx(np.log(0.3 / 0.7))  # no other nucleus: the prior
    assert f[1] < f[0]


def test_the_models_of_a_pair_of_reaches(
    config: DictConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The short reach plus the term, and the means of the fitted logits."""
    slide, xy, z = nuclei()
    monkeypatch.setattr(ex, "calibrated", lambda _, s: (s, 1.0, 0.0))
    on = type("On", (), {"nuclei": type("N", (), {"slide": slide, "xy": xy})()})()
    short, long = Scores(z, ex.NO_PIECES, z + 1), Scores(z[::-1], ex.NO_PIECES, z)
    got = ex.scores_of(config, {}, (slide, xy), on, short, long)  # type: ignore[arg-type]
    assert np.array_equal(got[ex.SHORT].untouched, z + 1)
    mean = got["average of both reaches"].validation
    assert mean == pytest.approx((z + z[::-1]) / 2)
    term = ex.surroundings_term(config, slide, xy, z + 1, 450)
    added = got["short reach plus surroundings"].untouched
    assert added == pytest.approx(z + 1 + 0.5 * term)
    assert not len(got["short reach plus surroundings"].pieces)
    named = {str(p[k]) for p in config.explicit_surroundings.pairs for k in p}
    assert named <= set(got)


def test_a_bounded_term_confirms_and_hardly_contradicts(
    config: DictConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    slide, xy, z = nuclei()
    monkeypatch.setattr(ex, "calibrated", lambda _, s: (s, 1.0, 0.0))
    on = type("On", (), {"nuclei": type("N", (), {"slide": slide, "xy": xy})()})()
    bounded = config.copy()
    item = {"label": "b", "radii_um": [200], "strength": 1, "bounded": True}
    bounded.explicit_surroundings.added = [item]
    for other in (-9.0, 9.0):
        around = np.where(np.arange(len(z)) % 2, z, other)
        short = Scores(around, ex.NO_PIECES, around)
        got = ex.scores_of(bounded, {}, (slide, xy), on, short, short)["b"].untouched  # type: ignore[arg-type]
        term = ex.surroundings_term(bounded, slide, xy, around, 200)
        assert got == pytest.approx(gated.smooth_bound(around, term, 1.0))
        against = (np.sign(term) != np.sign(around)) & (np.abs(around) < 9)
        moved = np.abs(got - around)[against]
        assert against.any() and (moved < np.log(3) + 1e-6).all()
        assert (moved[np.abs(around)[against] > 3] < np.log(2) + 0.05).all()


def test_a_term_is_put_on_the_fitted_or_the_original_logit(
    config: DictConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Free terms go on the original logit and bounded ones on the fitted, unless `scale` says."""
    slide, xy, z = nuclei()
    fitted = Scores(2 * z + 1, ex.NO_PIECES, 2 * z + 1)
    monkeypatch.setattr(ex, "calibrated", lambda _, s: (fitted, 2.0, 1.0))
    on = type("On", (), {"nuclei": type("N", (), {"slide": slide, "xy": xy})()})()
    item, short = {"radii_um": [200], "strength": 1}, Scores(z, ex.NO_PIECES, z)
    own = config.copy()
    own.explicit_surroundings.added = [
        item | {"label": "free"},
        item | {"label": "free, fitted", "scale": "fitted"},
        item | {"label": "bounded", "bounded": True},
        item | {"label": "bounded, original", "bounded": True, "scale": "original"},
    ]
    got = ex.scores_of(own, {}, (slide, xy), on, short, short)  # type: ignore[arg-type]
    term = ex.surroundings_term(config, slide, xy, z, 200)
    for label, score in (("free", z), ("free, fitted", fitted.untouched)):
        assert got[label].untouched == pytest.approx(score + term)
    for label, score in (("bounded", fitted.untouched), ("bounded, original", z)):
        expected = gated.smooth_bound(score, term, 1.0)
        assert got[label].untouched == pytest.approx(expected)


def test_the_own_score_is_kept_beside_the_average_or_replaced(
    config: DictConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    slide, xy, z = nuclei()
    lists = {"k": 24, "dilations": [5], "passes": [1, 2], "workers": 2}
    own = OmegaConf.merge(
        config, {"explicit_surroundings": {"split": "test", "averaged": lists}}
    )
    n = type("N", (), {"slide": slide, "xy": xy})()
    on, jobs = type("On", (), {"nuclei": n})(), [("outlines", 0), ("outlines", 1)]
    short = [Scores(s * z, ex.NO_PIECES, s * z[::-1]) for s in (1.0, -3.0)]
    found = ex.averaged(own, (slide, xy), on, dict(zip(jobs, short, strict=True)))  # type: ignore[arg-type]
    for a, b in pairwise([0, 400, 401, 701]):
        of = nearest_neighbors(xy[a:b], 24, 5)
        assert (of[:, 0] == np.arange(b - a)).all(), "the nucleus is in its own list"
        once = z[a:b][of].mean(1)
        for passes, expected in ((1, once), (2, once[of].mean(1))):
            got = found[jobs[1]][f"averaged {passes}x, dilation 5"].validation[a:b]
            assert got == pytest.approx(-3 * expected, abs=1e-5)

    fitted = Scores(2 * z + 1, ex.NO_PIECES, 2 * z[::-1] + 1)
    monkeypatch.setattr(ex, "calibrated", lambda _, s: (fitted, 2.0, 1.0))
    listed = found[jobs[0]]
    got = ex.scores_of(own, {}, (slide, xy), on, short[0], short[0], listed=listed)  # type: ignore[arg-type]
    for label, mean in listed.items():
        for k in ("validation", "untouched"):
            average = 2 * getattr(mean, k) + 1
            assert getattr(got[label], k) == pytest.approx(average)
            kept = getattr(got[ex.own_kept(label)], k)
            assert kept == pytest.approx(getattr(fitted, k) + average)


def test_the_known_remedies_join_both_reaches(monkeypatch: pytest.MonkeyPatch) -> None:
    """All that are paired exist, on every kind of nuclei, fitted to the validation labels."""
    with initialize_config_dir(str(REPO / "configs"), version_base=None):
        chosen = ["+postprocessing=context_paper/known_remedies"]
        config = compose("postprocessing", chosen)
    slide, xy, z = nuclei()
    config.explicit_surroundings.split = "test"
    monkeypatch.setattr(ex, "calibrated", lambda _, s: (s, 1.0, 0.0))
    y = (z + np.random.default_rng(1).normal(0, 1, len(z)) > 0).astype(np.int8)
    y[:5] = -1  # neither carcinoma nor benign epithelium
    val = {"data": {"y": y}, "g": {"benign_epi": y == 0}}
    on = type("On", (), {"nuclei": type("N", (), {"slide": slide, "xy": xy})()})()
    short = Scores(z, ex.NO_PIECES, z[::-1])
    long = Scores(z[::-1], ex.NO_PIECES, z)
    got = ex.scores_of(config, val, (slide, xy), on, short, long)  # type: ignore[arg-type]
    named = {str(p[k]) for p in config.explicit_surroundings.pairs for k in p}
    assert named == set(got)
    for s in got.values():
        assert len(s.validation) == len(s.untouched) == len(z) and not len(s.pieces)
        assert np.isfinite(s.untouched).all()
    gate = got["confidence gate"]
    assert gate.untouched == pytest.approx(gated.confidence_gate(z[::-1], z))


@pytest.fixture(scope="module")
def layer() -> DictConfig:
    with initialize_config_dir(str(REPO / "configs"), version_base=None):
        return compose(
            "postprocessing",
            ["+postprocessing=context_paper/explicit_surroundings_layer"],
        )


def test_the_surroundings_of_a_piece_are_those_of_its_crop(
    layer: DictConfig, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Two crops of one piece: in its own tissue, and beside nuclei moved in from elsewhere."""
    monkeypatch.setattr(ex.ps, "sweep_dir", lambda *_: tmp_path)
    monkeypatch.setattr(layer.ct, "shards_cpu", 1)
    xy = np.array([[0.0, 0], [60, 0], [9000, 0], [9050, 0]])
    table = pd.DataFrame({"crop_id": [7, 3], "start": [2, 0], "length": [3, 2]})
    table["offset_x"], table["offset_y"] = [-8900.0, np.nan], [0.0, np.nan]
    table.to_parquet(tmp_path / "crops_0.parquet")
    np.savez(
        tmp_path / "members_0.npz",
        gid=np.array([0, 1, 0, 2, 3]),
        src=np.array([0, 0, 0, 1, 1], np.int8),
        role=np.array([1, 0, 1, 0, 3], np.int8),
    )
    keys = pd.DataFrame(
        {"crop_id": [7, 3, 7], "gid": [3, 0, 0], "src": [1, 0, 0], "role": [3, 1, 1]}
    )
    keys = keys.astype({"src": np.int8, "role": np.int8})
    own, pieces = np.array([9.0, 1, -1, 9]), np.array([-2.0, 5, 0.5])
    n = type("N", (), {"xy": xy})()
    terms = {r: partial(ex.surroundings_term, layer, radius_um=r) for r in (70, 200)}
    got = ex.crop_terms(layer, n, own, keys, pieces, terms)

    def odds(*z: float) -> float:
        p = (sum(1 / (1 + np.exp(-x)) for x in z) + 0.15) / (len(z) + 0.5)
        return float(np.log(p / (1 - p)))

    # the piece lies at 0, what was moved in at 100 and 150
    assert got[70] == pytest.approx([odds(-1), odds(1), odds()])
    assert got[200] == pytest.approx([odds(-1, 0.5), odds(1), odds(-1, -2)])


def test_the_layer_is_that_of_the_network(layer: DictConfig) -> None:
    name = "experiment/modeling/training=nuclei_level/context_paper/radboud_rpv_local_first"
    with initialize_config_dir(str(REPO / "configs"), version_base=None):
        net = compose("ml", [name, "seed=0"])
    trained = net.model.net.config.called_surroundings
    cfg = layer.explicit_surroundings
    added = {str(a.label): a for a in cfg.added}["the layer put on the short reach"]
    assert list(added.radii_um) == list(trained.radii_um)
    assert added.strength == trained.strength
    stated = inspect.signature(CalledSurroundings).parameters
    for key in ("cell_um", "prior", "prior_nuclei", "clip"):
        assert cfg[key] == trained.get(key, stated[key].default), key


def test_nuclei_whose_surroundings_speak_against_them(config: DictConfig) -> None:
    y = np.array([1, 1, 0, 0, 0], np.int8)
    n = type("N", (), {})()
    n.y, n.slide = y, np.array([0, 1, 0, 0, 1])
    n.negatives = {ex.nf.EPITHELIUM: y == 0}
    on = type("On", (), {})()
    on.nuclei, on.weights = n, np.ones((3, 2))
    on.share = np.array([0.05, np.nan, 0.5, 0.49, 0.9])
    found, called = np.array([1.0, 1]), np.array([1.0, 1, 0])
    read = ex.against_their_surroundings(config, on, found, called)
    assert read[ex.ALONE, rbt.UNTOUCHED].tolist() == [1, 1, 1, 1]
    assert read[ex.SURROUNDED, rbt.UNTOUCHED].tolist() == [0.5] * 4


def test_the_resamples_keep_both_kinds_of_slides(config: DictConfig) -> None:
    positive = np.array([True] * 5 + [False] * 3)
    W = ex.drawn_weights(config, positive)
    assert W.shape == (config.explicit_surroundings.validation_resamples, 8)
    assert (W[:, :5].sum(1) == 5).all() and (W[:, 5:].sum(1) == 3).all()


@pytest.mark.parametrize(
    "name",
    [
        "explicit_surroundings",
        "explicit_surroundings_layer",
        "explicit_surroundings_layer_sage",
        "explicit_surroundings_layer_mpnn",
        "known_remedies",
        "alike_surroundings",
        "bounded_surroundings",
        "scale_and_bound",
        "benefit_gate",
        "own_score_kept",
        "known_remedies_sage",
        "known_remedies_mpnn",
        "trained_mitigations",
    ],
)
def test_every_rule_names_a_pair_that_is_read(name: str) -> None:
    chosen = f"+postprocessing=context_paper/{name}"
    with initialize_config_dir(str(REPO / "configs"), version_base=None):
        config = compose("postprocessing", [chosen])
    pairs = {
        f"{ex.model_name(t, p.model)} against {ex.model_name(t, p.reference)}"
        for t in rbt.tokens_of(config)
        for p in config.explicit_surroundings.pairs
    }
    assert {str(r.of) for r in config.reach_by_token.rules} <= pairs


def test_networks_without_predictions_are_left_out(
    capsys: pytest.CaptureFixture,
) -> None:
    """A trained network is found by arm, reach and seed, and read once it is predicted."""
    chosen = ["+postprocessing=context_paper/trained_mitigations"]
    with initialize_config_dir(str(REPO / "configs"), version_base=None):
        config = compose("postprocessing", chosen)
    cfg, kinds = config.explicit_surroundings, [str(k) for k in config.kinds]

    def run(
        arm: str, name: str, seed: int, state: str, **arguments: int
    ) -> TrainingRun:
        made = {kind: {f"{name} {kind}": state} for kind in kinds}
        arguments = {f"data.{k}": v for k, v in arguments.items()}
        return TrainingRun(
            arm, seed, name, "37", "FINISHED", "c", None, {}, arguments, made
        )

    runs = [
        run("radboud_rpv", "short", 0, "FINISHED", dilation=1),
        run("radboud_rpv_local_first", "network", 0, "FINISHED"),
        run("radboud_rpv_surroundings", "near", 0, "FINISHED", dilation=1),
        run("radboud_rpv_surroundings", "far", 1, "FINISHED", dilation=85),
        run("radboud_rpv_exchanged", "running", 0, "RUNNING", dilation=85),
    ]
    found = ex.trained_runs(config, runs)
    by_label = {
        label: {s: r.run_id for s, r in of.items()} for (_, label), of in found.items()
    }
    assert by_label == {
        "the layer trained in the network": {0: "network"},
        "balanced surroundings": {1: "far"},  # the other reach is another model
        "exchanged tissue": {},
    }
    read = ex.with_trained(config, found)
    assert [t.label for t in read.explicit_surroundings.trained] == [
        "the layer trained in the network"
    ]
    assert len(cfg.trained) == 3  # the config itself stays as it is
    left = {str(p[k]) for p in read.explicit_surroundings.pairs for k in p}
    assert not left & {"balanced surroundings", "exchanged tissue"}
    assert {str(r.rule)[:2] for r in read.reach_by_token.rules} == {
        "e1",
        "e2",
        "e3",
        "e4",
    }
    assert "exchanged tissue: not predicted yet" in capsys.readouterr().out


def test_the_four_forms_of_the_config_differ(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every option of the config reaches the forms, so no form is compared with itself."""
    chosen = ["+postprocessing=context_paper/scale_and_bound"]
    with initialize_config_dir(str(REPO / "configs"), version_base=None):
        config = compose("postprocessing", chosen)
    slide, xy, z = nuclei()
    fitted = Scores(2 * z + 1, ex.NO_PIECES, 2 * z + 1)
    monkeypatch.setattr(ex, "calibrated", lambda _, s: (fitted, 2.0, 1.0))
    on = type("On", (), {"nuclei": type("N", (), {"slide": slide, "xy": xy})()})()
    short = Scores(z, ex.NO_PIECES, z)
    got = ex.scores_of(config, {}, (slide, xy), on, short, short)  # type: ignore[arg-type]
    forms = [str(a.label) for a in config.explicit_surroundings.added]
    assert len(forms) == 4
    for a, b in combinations(forms, 2):
        assert np.abs(got[a].untouched - got[b].untouched).max() > 0.01, (a, b)
