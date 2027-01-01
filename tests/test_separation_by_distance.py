"""Separation by distance: pairs in the right bins, exact shares, places and weights."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from scipy.spatial.distance import cdist
from sklearn.metrics import roc_auc_score

import postprocessing.context_paper.separation_by_distance as sbd
from postprocessing.common import REPO


EDGES = np.array([0.0, 25, 50, 100, 200, np.inf])


def test_slide_pairs_lie_in_their_bins_and_cover_every_partner() -> None:
    rng = np.random.default_rng(0)
    xy = rng.uniform(0, 600, (900, 2))
    carcinoma = np.flatnonzero(xy[:, 0] < 200)
    benign = np.flatnonzero(xy[:, 0] >= 200)
    pairs = sbd.slide_pairs(xy, carcinoma, benign, EDGES, 100, 10_000, rng)
    d = cdist(xy, xy)
    which = np.digitize(d[pairs[:, 1], pairs[:, 2]], EDGES) - 1
    assert np.array_equal(which, pairs[:, 0])
    assert np.isin(pairs[:, 1], carcinoma).all()
    assert np.isin(pairs[:, 2], benign).all()
    # nothing is subsampled here: every carcinoma nucleus with a partner has one pair per bin
    of_bin = np.digitize(d[np.ix_(carcinoma, benign)], EDGES) - 1
    for k in range(len(EDGES) - 1):
        have = carcinoma[(of_bin == k).any(1)]
        assert np.array_equal(np.sort(pairs[pairs[:, 0] == k, 1]), have)
    few = sbd.slide_pairs(xy, carcinoma, benign, EDGES, 100, 40, rng)
    assert np.bincount(few[:, 0]).max() <= 40


def test_partner_is_drawn_uniformly_within_the_bin() -> None:
    xy = np.array([[0.0, 0.0], [10, 0], [20, 0], [0, 15], [70, 0]])
    rng = np.random.default_rng(1)
    chosen = np.zeros(6000, np.int64)
    found = np.concatenate(sbd.partners(xy, chosen, np.arange(1, 5), EDGES, rng))
    first = found[found[:, 0] == 0, 2]
    assert np.allclose(np.bincount(first, minlength=5)[1:4] / 6000, 1 / 3, atol=0.03)
    assert (found[found[:, 0] == 2, 2] == 4).all()


def test_pair_wins_count_ties_half() -> None:
    p = np.array([0.9, 0.2, 0.2, 0.5], np.float32)
    pairs = np.array([[0, 0, 0, 1], [0, 0, 1, 2], [1, 1, 1, 3]])
    count, wins = sbd.pair_wins(p, pairs, 2, 2)
    assert count.tolist() == [[2, 0], [0, 1]]
    assert wins.tolist() == [[1.5, 0], [0, 0]]


def synthetic(rng: np.random.Generator) -> tuple[np.ndarray, ...]:
    slide = np.sort(rng.integers(0, 6, 3000))
    y = ((rng.random(3000) < 0.4) & (slide < 4)).astype(np.int8)
    p = np.round(rng.random(3000) + 0.3 * y + 0.1 * (slide < 4), 2).astype(np.float32)
    return slide, y, p


def test_pooled_parts_add_up_to_the_auroc() -> None:
    slide, y, p = synthetic(np.random.default_rng(2))
    negative = y == 0
    parts = {r["part"]: r for r in sbd.pooled_parts(p, y, negative, slide, 6)}
    assert parts[sbd.ALL_SLIDES]["auroc"] == pytest.approx(roc_auc_score(y, p))
    split = (sbd.SAME, sbd.OTHER, sbd.FREE)
    total = sum(parts[k]["share_of_pairs"] * parts[k]["auroc"] for k in split)
    assert total == pytest.approx(roc_auc_score(y, p))
    use = (y == 1) | (slide >= 4)
    assert parts[sbd.FREE]["auroc"] == pytest.approx(roc_auc_score(y[use], p[use]))
    same = [roc_auc_score(y[slide == s], p[slide == s]) for s in range(4)]
    size = [(y[slide == s] == 1).sum() * (y[slide == s] == 0).sum() for s in range(4)]
    assert parts[sbd.SAME]["auroc"] == pytest.approx(np.average(same, weights=size))


def test_placements_and_values_between_slides() -> None:
    slide, y, p = synthetic(np.random.default_rng(3))
    rows, i, row = sbd.sampled(y == 1, slide, 30, 10_000, [0, 1])
    columns, j, col = sbd.sampled(y == 0, slide, 30, 10_000, [0, 2])
    assert rows.tolist() == [0, 1, 2, 3]
    assert columns.tolist() == list(range(6))
    M = sbd.placements(p, (i, row), (j, col), (len(rows), len(columns)))
    for r, s in enumerate(rows):
        for c, t in enumerate(columns):
            a, b = p[(slide == s) & (y == 1)], p[(slide == t) & (y == 0)]
            won = (a[:, None] > b[None]).mean() + 0.5 * (a[:, None] == b[None]).mean()
            assert M[r, c] == pytest.approx(won)
    take = rows[:, None] != columns[None]
    W = np.ones((3, 6))
    W[1, 0], W[1, 5] = 0, 3
    v = sbd.between_value(M, rows, columns, take, W)
    assert v.point == pytest.approx(M[take].mean())
    assert v.reps[0] == pytest.approx(v.point)
    weight = W[1, rows][:, None] * W[1, columns][None] * take
    assert v.reps[1] == pytest.approx((weight * M).sum() / weight.sum())


def test_within_value_counts_every_slide_once() -> None:
    count = np.array([[10, 30], [100, 0], [5, 0]])
    wins = np.array([[5.0, 27], [90, 0], [5, 0]])
    W = np.array([[1.0, 1, 1], [2, 0, 1]])
    v = sbd.within_value(count, wins, [0, 1], W, 20)
    assert (v.slides, v.pairs) == (2, 140)
    assert v.point == pytest.approx((32 / 40 + 0.9) / 2)
    assert v.reps == pytest.approx([(0.8 + 0.9) / 2, 0.8])
    assert np.isnan(sbd.within_value(count, wins, [1], W, 50).point)


def test_a_score_of_the_region_separates_distant_and_not_near_pairs() -> None:
    """A score that only knows the surroundings: near pairs at chance, distant ones certain."""
    rng = np.random.default_rng(4)
    xy = rng.uniform(0, 2000, (6000, 2))
    y = (xy[:, 0] < 1000).astype(np.int8)
    p = np.clip((1300 - xy[:, 0]) / 600, 0, 1).astype(np.float32)
    p = p + rng.normal(0, 0.15, len(p)).astype(np.float32)
    edges = np.array([0.0, 25, 50, 100, 200, 450, np.inf])
    pairs = sbd.slide_pairs(
        xy, np.flatnonzero(y == 1), np.flatnonzero(y == 0), edges, 100, 2000, rng
    )
    pairs = np.column_stack([np.zeros(len(pairs), np.int64), pairs])
    count, wins = sbd.pair_wins(p, pairs, 1, len(edges) - 1)
    rate = wins[0] / count[0]
    assert rate[0] < 0.65
    assert rate[-1] > 0.95
    assert (np.diff(rate) > 0).all()


def test_fetched_test_predictions_are_kept_where_the_config_says(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stored = pd.DataFrame(
        {
            "slide": np.array([0, 0, 1], np.int16),
            "key": np.array([3, 9, 4], np.uint64),
            "p": np.array([0.2, 0.7, 0.9], np.float32),
        }
    )
    fetched = []

    def fetch(run: str, slide_ids: list[str], folder: Path, artifact: str) -> tuple:
        """As `predictions.load_run`: what the folder holds, else fetched and written there."""
        path = folder / f"{run}.parquet"
        if path.exists() and path.with_suffix(".json").exists():
            return pd.read_parquet(path), {}
        fetched.append((run, folder))
        folder.mkdir(parents=True, exist_ok=True)
        stored.to_parquet(path, index=False)
        path.with_suffix(".json").write_text(json.dumps({"nuclei": len(stored)}))
        return stored, {}

    monkeypatch.setattr(sbd, "load_run", fetch)
    n = sbd.Nuclei(
        slide_ids=["a", "b"],
        slide=np.array([0, 1]),
        key=np.array([9, 4], np.uint64),
        kept=np.array([False, True, True]),
        xy=np.zeros((2, 2)),
        y=np.zeros(2, np.int8),
        negatives={},
        weights=np.ones((1, 2)),
        private=[],
    )
    shared, kept = tmp_path / "shared", tmp_path / "kept"
    shared.mkdir()
    settings = {"test_cache_dirs": [str(shared)], "predictions_artifact": "predictions"}
    config = OmegaConf.create(settings)
    # without a folder to keep them in, the predictions are fetched at every reading
    for _ in range(2):
        assert sbd.probabilities(config, n, "r1").tolist() == pytest.approx([0.7, 0.9])
    assert len(fetched) == 2 and not list(shared.iterdir())
    assert all(folder not in (shared, kept) for _, folder in fetched)
    # with one, they are fetched once and read from there afterwards
    config = OmegaConf.create(settings | {"kept_test_predictions": str(kept)})
    for _ in range(2):
        assert sbd.probabilities(config, n, "r1").tolist() == pytest.approx([0.7, 0.9])
    assert fetched[2:] == [("r1", kept)] and (kept / "r1.parquet").exists()
    # a run that a shared folder holds is read from there and not kept again
    stored.to_parquet(shared / "r2.parquet", index=False)
    (shared / "r2.json").write_text("{}")
    assert sbd.probabilities(config, n, "r2").tolist() == pytest.approx([0.7, 0.9])
    assert len(fetched) == 3 and not (kept / "r2.parquet").exists()


def test_only_the_named_models_are_read_with_the_comparisons_among_them() -> None:
    name = "+postprocessing=context_paper/separation_by_distance"
    with initialize_config_dir(str(REPO / "configs"), version_base=None):
        config = compose("postprocessing", overrides=[name])
        reach = compose("postprocessing", overrides=[f"{name}_reach"])
    assert sbd.models_read(config) is config  # none is named: all are read
    read = sbd.models_read(reach).separation
    only = list(reach.separation.only)
    assert list(read.models) == only and len(only) == 6
    assert dict(read.models) == {m: config.separation.models[m] for m in only}
    assert len(read.comparisons) == 8  # its own comparisons, all among its models
    assert {c.kind for c in read.comparisons} == {"context", "reach", "token"}
    assert [c.name for c in read.interactions] == ["reach, texture against outlines"]
    # of the comparisons of the whole config, those among the models that are read are kept
    some = OmegaConf.merge(config, {"separation": {"only": only}})
    kept = [
        (c.kind, c.model, c.reference)
        for c in sbd.models_read(some).separation.comparisons
    ]
    assert kept == [
        ("token", "rpv_texture_1", "rpv_outline_1"),
        ("token", "rpv_texture_85", "rpv_outline_85"),
        ("reach", "rpv_outline_85", "rpv_outline_1"),
        ("reach", "rpv_texture_85", "rpv_texture_1"),
    ]
    assert len(some.separation.comparisons) > len(
        kept
    )  # the config itself is not changed
    unknown = OmegaConf.merge(config, {"separation": {"only": ["no_model"]}})
    with pytest.raises(AssertionError, match="names no model"):
        sbd.models_read(unknown)


def test_the_reaches_in_between_are_read_step_by_step() -> None:
    name = "+postprocessing=context_paper/separation_by_distance_between"
    with initialize_config_dir(str(REPO / "configs"), version_base=None):
        missing = compose("postprocessing", overrides=[name])
        given = compose(
            "postprocessing",
            overrides=[
                name,
                *[
                    f"separation.models.rpv_outline_{d}.eval_runs=[run{d}]"
                    for d in (9, 20, 40)
                ],
            ],
        )
    between = ["rpv_outline_9", "rpv_outline_20", "rpv_outline_40"]
    # the runs of the three models are named on the command line
    for model in between:
        assert OmegaConf.is_missing(missing.separation.models[model], "eval_runs")
    read = sbd.models_read(given).separation
    assert list(read.models) == [
        "outline_self",
        "rpv_outline_1_seed0",
        *between,
        "rpv_outline_85_seed0",
    ]
    assert [list(read.models[m].eval_runs) for m in between] == [
        ["run9"],
        ["run20"],
        ["run40"],
    ]
    assert all(len(read.models[m].eval_runs) == 1 for m in list(read.models)[1:])
    steps = [(c.model, c.reference) for c in read.comparisons]
    assert steps == [
        ("rpv_outline_9", "rpv_outline_1_seed0"),
        ("rpv_outline_20", "rpv_outline_9"),
        ("rpv_outline_40", "rpv_outline_20"),
        ("rpv_outline_85_seed0", "rpv_outline_40"),
        ("rpv_outline_40", "rpv_outline_1_seed0"),
    ]
    assert {c.kind for c in read.comparisons} == {"reach"}
    assert list(read.interactions) == []
