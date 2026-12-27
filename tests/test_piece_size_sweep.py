"""The size sweep of tumour pieces: seed choice, pairing and the critical size."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from omegaconf import OmegaConf

import postprocessing.context_paper.piece_size_sweep as ps


def test_candidates_are_drawn_per_slide_from_the_pool() -> None:
    slide = np.repeat([0, 1, 2, 3], 50)
    eligible = np.r_[np.arange(0, 50), np.arange(100, 103), np.arange(150, 200)]
    cand = ps.draw_candidates(eligible, slide, 5, np.random.default_rng(0))
    assert cand.groupby("piece_row").size().to_dict() == {0: 5, 2: 3, 3: 5}
    assert set(cand["piece_seed"]) <= set(eligible)
    assert (slide[cand["piece_seed"]] == cand["piece_row"]).all()
    assert cand["seed_id"].tolist() == list(range(13))
    assert not cand["piece_seed"].duplicated().any()


def test_seeds_reach_the_largest_size_and_stay_apart() -> None:
    xy = np.array([[0, 0], [100, 0], [900, 0], [0, 600], [0, 0], [5000, 0]], float)
    cand = pd.DataFrame(
        {
            "seed_id": range(6),
            "piece_row": [0, 0, 0, 0, 1, 1],
            "draw": [0, 1, 2, 3, 0, 1],
            "piece_seed": range(6),
            "carcinoma": [1500, 2000, 1300, 1300, 900, -1],
        }
    )
    seeds = ps.accept_seeds(cand, xy, 1280, 2, 500.0)
    # slide 0: the second candidate is too close to the first, the fourth is over the quota;
    # slide 1: one growth is too small, the other did not start at its seed
    assert seeds["seed_id"].tolist() == [0, 2]
    assert seeds["seed_index"].tolist() == [0, 1]
    assert ps.accept_seeds(cand, xy, 1280, 3, 500.0)["seed_id"].tolist() == [0, 2, 3]


def test_critical_size_interpolates_in_log_size() -> None:
    ms = [5, 10, 20, 40]
    assert ps.crossing_size(ms, [0.6, 0.7, 0.8, 0.9], 0.5) == 5.0
    assert ps.crossing_size(ms, [0.1, 0.2, 0.3, 0.4], 0.5) == float("inf")
    assert np.isclose(ps.crossing_size(ms, [0.1, 0.3, 0.7, 0.9], 0.5), np.sqrt(200))
    assert np.isclose(ps.crossing_size(ms, [0.1, 0.5, 0.4, 0.9], 0.5), 10.0)
    lo, hi = ps.crossing_interval([8.0] * 90 + [float("inf")] * 10, 0.95)
    assert lo == 8.0 and hi == float("inf")
    assert ps.crossing_interval([8.0] * 99 + [float("inf")], 0.95) == (8.0, 8.0)


def test_relative_size_compares_with_the_own_surroundings() -> None:
    config = OmegaConf.create(
        {
            "rf": {"ci_level": 0.95},
            "sweep": {
                "sizes": [5, 10, 20, 40],
                "core": 5,
                "all_radius_um": 1e6,
                "recall_levels": [0.5],
            },
        }
    )
    own, benign = np.full(4, 0.6), np.array([0.1, 0.2, 0.4, 0.5])
    curves = {
        ("model", "piece", "T2", 1e6): (benign, np.stack([benign, benign])),
        ("model", "piece", "none", 0.0): (own, np.stack([own, own])),
    }
    t = ps.critical_sizes(config, curves).set_index("condition")
    assert t.loc["T2", "critical_size"] == pytest.approx(40)
    assert t.loc["T2", "relative_size"] == pytest.approx(np.sqrt(200))
    assert t.loc["T2", ["relative_size_lo", "relative_size_hi"]].tolist() == (
        pytest.approx([np.sqrt(200)] * 2)
    )
    assert (t.loc["none", ["critical_size", "relative_size"]] == 5).all()


def test_size_bins_centre_on_the_sweep_sizes() -> None:
    edges = ps.size_bins([5, 10, 20])
    assert edges[0] == 5 and np.isinf(edges[-1]) and len(edges) == 5
    b = np.searchsorted(edges, [4, 5, 7, 8, 14, 15, 28, 29], side="right") - 1
    assert b.tolist() == [-1, 0, 0, 1, 1, 2, 2, 3]


def test_radius_labels() -> None:
    config = OmegaConf.create({"sweep": {"all_radius_um": 1.0e6, "radii_um": [200]}})
    assert [ps.radius_label(config, r) for r in (0.0, 200.0, 1.0e6)] == [
        "own",
        "200 um",
        "all",
    ]
    assert ps.radii(config) == [200.0, 1.0e6]


def test_piece_nuclei_pair_with_their_unmodified_crop() -> None:
    meta = pd.DataFrame(
        {
            "crop_id": [50, 51, 150],
            "unit": [0, 0, 1],
            "target": "P",
            "row": [3, 3, 4],
            "condition": ["none", "T2", "none"],
            "R_um": [0.0, 450.0, 0.0],
        }
    )
    logits = pd.DataFrame(
        {
            "crop_id": [50, 50, 50, 51, 51, 51, 150],
            "gid": [7, 8, 9, 7, 8, 10, 7],
            "src": 0,
            "role": [1, 1, 2, 1, 1, 1, 1],
            "z_model": [1.0, 2.0, 9.0, -1.0, -2.0, -3.0, 5.0],
        }
    )
    pt, unpaired = ps.paired(logits, meta)
    assert unpaired == 1  # nucleus 10 is not in the unmodified crop of its unit
    t2 = pt[pt["condition"] == "T2"].sort_values("gid")
    assert t2["z_model"].tolist() == [-1.0, -2.0]
    assert t2["z_model_unmod"].tolist() == [1.0, 2.0]
    assert pt.loc[pt["unit"] == 1, "z_model_unmod"].tolist() == [5.0]


def test_prefix_recall_counts_the_first_nuclei_of_every_seed() -> None:
    # two seeds on two slides, four nuclei each; the first seed is found from its third nucleus
    hit = np.array([0, 0, 1, 1, 1, 1, 1, 1], bool)
    slide = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    rank = np.array([0, 1, 2, 3, 0, 1, 2, 3])
    weights = np.array([[1.0, 1.0], [2.0, 0.0], [0.0, 2.0]])
    rec, reps = ps.prefix_recall(hit, slide, rank, [2, 4], weights)
    np.testing.assert_allclose(rec, [0.5, 0.75])
    np.testing.assert_allclose(reps, [[0.5, 0.75], [0.0, 0.5], [1.0, 1.0]])
    # the model passes a flat reference of 0.6 between the sizes, linearly in log size
    passing = ps.crossing_size([2, 4], rec - 0.6, 0.0)
    assert np.isclose(passing, 2 * 2 ** (0.1 / 0.25))


def test_comparison_models_are_listed_per_seed() -> None:
    config = OmegaConf.create(
        {
            "ct": {"context_models_dir": "/models"},
            "sweep": {
                "comparisons": {
                    "position_knn": {
                        "title": "position only",
                        "eval_runs": ["aa", "bb", "cc"],
                        "commits": ["c1", "c2", "c2"],
                        "thresholds": [-0.1, 0.0, 0.1],
                    }
                }
            },
        }
    )
    runs = ps.comparison_runs(config)["position_knn"]
    assert list(runs["name"]) == ["position_knn_1", "position_knn_2", "position_knn_3"]
    assert list(runs["checkpoint"])[1] == "/models/bb/checkpoint.ckpt"
    assert list(runs["config"])[2] == "/models/cc/config.yaml"
    assert runs.groupby("commit")["seed"].apply(list).to_dict() == {
        "c1": [1],
        "c2": [2, 3],
    }
    assert np.isclose(runs["threshold"].mean(), 0.0)
    # without the option there is nothing to compare
    assert (
        ps.comparison_runs(
            OmegaConf.create({"ct": {"context_models_dir": "/m"}, "sweep": {}})
        )
        == {}
    )


def test_paired_differences_use_the_same_resamples() -> None:
    config = OmegaConf.create(
        {
            "rf": {"ci_level": 0.5},
            "sweep": {
                "sizes": [10, 100],
                "core": 5,
                "recall_levels": [0.5],
                "radii_um": [450],
                "all_radius_um": 100000,
            },
        }
    )
    key, s2 = ("model", "piece", "T2", 450.0), ("model", "piece", "S2", 450.0)
    # recall 0.25 -> 0.75 crosses 0.5 at the geometric mean, 0.0 -> 1.0 also
    base = {
        key: (np.array([0.25, 0.75]), np.array([[0.25, 0.75], [0.0, 1.0]])),
        s2: (np.array([1.0, 1.0]), np.ones((2, 2))),
    }
    # the other model reaches 0.5 only at the largest size
    other = {
        key: (np.array([0.0, 0.5]), np.array([[0.0, 0.5], [0.0, 0.5]])),
        s2: (np.array([1.0, 1.0]), np.ones((2, 2))),
    }
    refs = (np.array([0.6, 0.6]), np.full((2, 2), 0.6))
    d = ps.paired_differences(config, other, base, refs, refs)
    crit = d[(d["quantity"] == "critical size") & (d["condition"] == "T2")].iloc[0]
    assert np.isclose(crit["proposed"], np.sqrt(1000.0))
    assert np.isclose(crit["difference"], 100 - np.sqrt(1000.0))
    assert np.isclose(crit["ratio"], 100 / np.sqrt(1000.0))
    rec = d[(d["quantity"] == "recall") & (d["condition"] == "T2")]
    np.testing.assert_allclose(rec["difference"], [-0.25, -0.25])
    gap = d[d["quantity"] == "donor gap"]
    np.testing.assert_allclose(gap["difference"], [0.25, 0.25])
    loss = d[d["quantity"] == "loss against the tokens alone"]
    np.testing.assert_allclose(loss["difference"], [0.25, 0.25])
    # the other model never reaches the reference, so no passing size
    passing = d[d["quantity"] == "passing size"].iloc[0]
    assert np.isinf(passing["value"]) and passing["resamples_compared"] == 0.0


def test_growth_beyond_the_last_radius_compares_models() -> None:
    config = OmegaConf.create(
        {
            "rf": {"ci_level": 0.5},
            "sweep": {
                "sizes": [10, 100, 1000],
                "core": 5,
                "recall_levels": [0.5],
                "radii_um": [450],
                "all_radius_um": 100000,
            },
        }
    )

    def curves(near: list[float], far: list[float]) -> dict:
        values = {
            ("T2", 450.0): near,
            ("T2", 100000.0): far,
            ("S2", 450.0): [1.0] * 3,
            ("S2", 100000.0): [1.0] * 3,
        }
        return {
            ("model", "piece", *k): (np.array(v), np.array([v, v]))
            for k, v in values.items()
        }

    # half is reached at 10 and then at 1,000 nuclei; the other model at 100 and then at 1,000
    base = curves([0.5, 0.8, 1.0], [0.0, 0.0, 0.5])
    other = curves([0.0, 0.5, 1.0], [0.0, 0.2, 0.5])
    d = ps.paired_differences(config, other, base)
    growth = d[d["quantity"] == "growth of the critical size"]
    assert len(growth) == 1
    row = growth.iloc[0]
    assert row["surroundings_replaced"] == "all against 450 um"
    assert np.isclose(row["proposed"], 100) and np.isclose(row["value"], 10)
    assert np.isclose(row["ratio"], 0.1) and np.isclose(row["ratio_lo"], 0.1)
    change = d[d["quantity"] == "change of the recall"]
    np.testing.assert_allclose(change["proposed"], [-0.5, -0.8, -0.5])
    np.testing.assert_allclose(change["value"], [0.0, -0.3, -0.5])
    np.testing.assert_allclose(change["difference_lo"], [0.5, 0.5, 0.0])


def test_token_groups_split_by_both_references() -> None:
    a = np.array([0.1, 0.0, -0.2, -0.1])
    b = np.array([0.3, -0.1, 0.2, -0.5])
    groups = ps.token_group(a, b, "outlines", "texture")
    assert groups.tolist() == ["both", "only outlines", "only texture", "neither"]


def test_group_comparison_pairs_models_on_the_same_groups() -> None:
    config = OmegaConf.create(
        {"rf": {"ci_level": 0.5}, "sweep": {"all_radius_um": 100000}}
    )
    units = pd.DataFrame({"unit": [0], "m": [5]})
    own = pd.DataFrame(
        {
            "gid": [0, 1, 2, 3],
            "group": ["both", "only model", "only proposed", "neither"],
        }
    )
    base = pd.DataFrame(
        {
            "unit": 0,
            "gid": [0, 1, 2, 3],
            "row": [0, 0, 1, 1],
            "condition": "T2",
            "R_um": 100000.0,
        }
    )
    pts = {
        "model": (base.assign(z_model=[1.0, 1.0, -1.0, -1.0], z_model_unmod=2.0), 0.0),
        "proposed": (
            base.assign(z_model=[1.0, -1.0, 1.0, -1.0], z_model_unmod=1.0),
            0.0,
        ),
    }
    weights = np.array([[1.0, 1.0], [2.0, 1.0]])
    paired, contrasts = ps.group_comparison(config, pts, units, own, weights)
    row = paired.set_index("group").loc["only model"]
    assert row["recall_model"] == 1.0 and row["recall_proposed"] == 0.0
    # shifts: model 1 - 2 = -1, proposed -1 - 1 = -2
    assert row["margin_difference"] == 2.0 and row["shift_difference"] == 1.0
    assert paired.set_index("group").loc["all nuclei", "recall_difference"] == 0.0
    c = contrasts.set_index(["model", "contrast"])["difference"]
    assert c["model", "only model minus neither"] == 1.0
    assert c["proposed", "only proposed minus neither"] == 1.0
    assert c["model", "only proposed minus neither"] == 0.0


def test_comparison_logits_come_from_this_run_its_run_or_the_disk(
    monkeypatch, tmp_path
) -> None:
    config = OmegaConf.create(
        {
            "sweep": {
                "comparisons": {
                    "order_1": {"predictions_run": "r1"},
                    "position_knn": {},
                }
            }
        }
    )
    seen = []

    def fake_download(run: str, artifact: str):
        seen.append((run, artifact))
        return tmp_path / "from_run"

    monkeypatch.setattr(ps, "downloaded", fake_download)
    monkeypatch.setattr(
        ps, "sweep_dir", lambda config, *parts: tmp_path.joinpath(*parts)
    )
    monkeypatch.setattr(ps, "PREDICTED", {})
    # a comparison with a run is read from the run's artifacts
    assert ps.comparison_dir(config, "order_1", "c1") == tmp_path / "from_run"
    assert seen == [("r1", "predictions/order_1_c1")]
    # an older comparison from the sweep's folder on disk
    assert (
        ps.comparison_dir(config, "position_knn", "c2")
        == tmp_path / "predictions_position_knn_c2"
    )
    # logits predicted by this process come first
    ps.PREDICTED["order_1", "c1"] = tmp_path / "here"
    assert ps.comparison_dir(config, "order_1", "c1") == tmp_path / "here"
    assert len(seen) == 1


def test_piece_auroc_is_per_piece_and_paired(monkeypatch) -> None:
    # two pieces of two nuclei on two slides, each with two benign and one tumour donor
    # nucleus near it; model a ranks all piece nuclei first, model b only those of piece 0
    keys = pd.DataFrame(
        {
            "crop_id": np.repeat([0, 1], 5),
            "gid": np.arange(10),
            "src": 0,
            "role": [1, 1, 2, 2, 2] * 2,
        }
    )
    y = np.array([1, 1, 0, 0, 1] * 2)
    z = {
        "proposed": [3.0, 2.0, 1.0, 0.0, 9.0] * 2,
        "b": [3.0, 2.0, 1.0, 0.0, 9.0, 0.5, 3.0, 1.0, 2.0, 9.0],
    }
    config = OmegaConf.create(
        {
            "rf": {"ci_level": 0.95},
            "sweep": {"all_radius_um": 1.0e6, "between": [["proposed", "b"]]},
        }
    )
    monkeypatch.setattr(ps.ct_mod, "load_array", lambda config, name: y)
    monkeypatch.setattr(ps, "comparison_runs", lambda config: {"b": None})
    monkeypatch.setattr(
        ps,
        "model_logits",
        lambda config, name, z_main: (keys.assign(s=z[name]), ["s"], [0.0]),
    )
    meta = pd.DataFrame(
        {
            "crop_id": [0, 1, 2],
            "unit": [0, 1, 1],
            "condition": ["T2", "T2", "none"],
            "row": [0, 1, 1],
            "R_um": [1.0e6, 1.0e6, 0.0],
        }
    )
    units = pd.DataFrame({"unit": [0, 1], "m": [2, 2]})
    W = np.array([[1.0, 1.0], [2.0, 0.0], [0.0, 2.0]])
    t = ps.piece_auroc(config, None, meta, units, W).set_index(["model", "base"])
    # the tumour donor nucleus is not counted: both pieces are ranked perfectly by a
    assert t.loc[("proposed", ""), "value"] == 1.0
    # b ranks two of the four pairs of piece 1 right: AUROC 0.5 there, 0.75 on average
    assert np.isclose(t.loc[("b", ""), "value"], 0.75)
    assert t.loc[("b", ""), "pieces"] == 2
    # paired on the same pieces, both ways; the resamples hold one slide each or both
    assert np.isclose(t.loc[("b", "proposed"), "value"], -0.25)
    assert np.isclose(t.loc[("proposed", "b"), "value"], 0.25)
    # resamples: both slides (-0.25), slide 0 alone (0) and slide 1 alone (-0.5)
    assert np.isclose(t.loc[("b", "proposed"), "lo"], -0.4875)
    assert np.isclose(t.loc[("b", "proposed"), "hi"], -0.0125)


def test_neighbour_table_follows_the_same_nuclei(monkeypatch) -> None:
    # two pieces of two nuclei on two slides, each in a crop with benign tissue within 200 um
    # and in one with benign tissue everywhere. Per crop: the core nucleus and another nucleus
    # of the piece, two benign epithelial neighbours, a stroma nucleus (never counted) and a
    # benign neighbour that only the first crop holds (never counted)
    gid = np.array([0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4])
    keys = pd.DataFrame(
        {
            "crop_id": np.repeat([0, 1, 2, 3], [6, 5, 6, 5]),
            "gid": np.concatenate([gid, gid + 6]),
            "src": 0,
            "role": np.tile([1, 1, 2, 2, 2, 2, 1, 1, 2, 2, 2], 2),
        }
    )
    arrays = {
        "y": np.array([1, 1, 0, 0, 0, 0] * 2),
        "cls": np.array([3, 3, 2, 2, 1, 2] * 2),
    }
    near, far = [3.0, 1.0, 2.0, 0.0, 9.0, 9.0], [1.0, 0.0, 0.5, -2.5, 9.0]
    # benign tissue further away lowers piece 0 and its neighbours by 2 and leaves piece 1;
    # model b scores everything one higher while the tissue further away is the original
    a = np.array([*near, *far, *near, *near[:5]])
    z = {"proposed": a, "b": a + np.isin(keys["crop_id"], [0, 2])}
    config = OmegaConf.create(
        {
            "rf": {"ci_level": 0.95},
            "ct": {"benign_donor_class": 2},
            "sweep": {
                "sizes": [2],
                "neighbour_sizes": [2],
                "core": 1,
                "radii_um": [200],
                "all_radius_um": 1.0e6,
            },
        }
    )
    monkeypatch.setattr(
        ps.ct_mod, "load_array", lambda config, name, mmap=True: arrays[name]
    )
    monkeypatch.setattr(ps, "comparison_runs", lambda config: {"b": None})
    monkeypatch.setattr(
        ps,
        "model_logits",
        lambda config, name, z_main: (keys.assign(s=z[name]), ["s"], [1.5]),
    )
    meta = pd.DataFrame(
        {
            "crop_id": [0, 1, 2, 3],
            "unit": [0, 0, 1, 1],
            "condition": "T2",
            "R_um": [200.0, 1.0e6] * 2,
        }
    )
    units = pd.DataFrame(
        {"unit": [0, 1], "m": [2, 2], "seed_index": [0, 1], "row": [0, 1]}
    )
    members = pd.DataFrame(
        {"seed_index": [0, 0, 1, 1], "gid": [0, 1, 6, 7], "rank": [0, 1, 0, 1]}
    )
    W = np.array([[1.0, 1.0], [2.0, 0.0], [0.0, 2.0]])
    t = ps.neighbour_table(config, None, meta, units, members, W)
    assert (t["pieces"] == 2).all()
    t = t.set_index(
        ["model", "base", "quantity", "surroundings_replaced", "minus_replaced"]
    )

    def value(quantity: str, at: str, minus: str = "", model=("proposed", "")) -> float:
        return t.loc[(*model, quantity, at, minus), "value"]

    # the piece holds the logits 3 and 1, its neighbours 2 and 0
    assert value("tumour_logit", "200 um") == 3.0
    assert value("neighbour_logit", "200 um") == 1.0
    assert value("logit_difference", "200 um") == 2.0
    assert value("piece_auroc", "200 um") == 0.75
    assert value("tumour_called", "200 um") == 1.0
    assert value("neighbour_called", "200 um") == 0.5
    # piece 0 and its neighbours fall by 2 together, piece 1 stays
    assert value("tumour_logit", "all", "200 um") == -1.0
    assert value("neighbour_logit", "all", "200 um") == -1.0
    assert value("logit_difference", "all", "200 um") == 0.0
    assert value("piece_auroc", "all", "200 um") == 0.0
    # resamples: both slides (-1), slide 0 alone (-2) and slide 1 alone (0)
    change = t.loc[("proposed", "", "tumour_logit", "all", "200 um")]
    assert np.allclose([change["lo"], change["hi"]], [-1.95, -0.05])
    # paired with the proposed model on the same pieces
    b = ("b", "proposed")
    assert value("tumour_logit", "200 um", model=b) == 1.0
    assert value("tumour_logit", "all", model=b) == 0.0
    assert value("tumour_logit", "all", "200 um", model=b) == -1.0


def test_training_runs_get_their_files_from_mlflow(monkeypatch, tmp_path) -> None:
    config = OmegaConf.create(
        {
            "ct": {"context_models_dir": "/models"},
            "sweep": {
                "comparisons": {
                    "order_1": {
                        "title": "ellipse",
                        "from_training_runs": True,
                        "eval_runs": ["aa", "bb@epoch=199"],
                        "commits": ["c1", "c1"],
                        "thresholds": [0.0, 0.1],
                    },
                    "position_knn": {
                        "title": "position only",
                        "eval_runs": ["cc"],
                        "commits": ["c1"],
                        "thresholds": [0.0],
                    },
                }
            },
        }
    )
    runs = ps.comparison_runs(config)
    info = {
        "status": "FINISHED",
        "final": True,
        "training_run": "aa",
        "commit": "c1ffff",
        "checkpoint": "checkpoints/e",
        "train_cfg": {"data": {"k": 24}},
    }
    monkeypatch.setattr(ps, "MlflowClient", lambda: None)
    monkeypatch.setattr(ps, "remap", lambda value, config: value)
    monkeypatch.setattr(ps.w1, "training_info", lambda client, run, tmp: info)

    def checkpoint(client, run: str, path: str, dst):
        assert dst.is_dir()  # MLflow downloads into an existing folder only
        return dst / "checkpoint.ckpt"

    monkeypatch.setattr(ps.w1, "download_checkpoint", checkpoint)
    fetched = ps.training_models(config, runs["order_1"], tmp_path)
    assert list(fetched["checkpoint"]) == [
        str(tmp_path / r / "checkpoint.ckpt") for r in ("aa", "bb@epoch=199")
    ]
    assert (tmp_path / "aa" / "config-remapped.yaml").read_text() == "data:\n  k: 24\n"
    assert list(fetched["config"])[1] == str(
        tmp_path / "bb@epoch=199" / "config-remapped.yaml"
    )
    # an evaluation run keeps the files of context_probes_extract
    kept = ps.training_models(config, runs["position_knn"], tmp_path)
    assert list(kept["checkpoint"]) == ["/models/cc/checkpoint.ckpt"]
    # the listed commit has to be the training commit
    info["commit"] = "d2"
    try:
        ps.training_models(config, runs["order_1"], tmp_path / "other")
    except AssertionError as e:
        assert "trained at d2" in str(e)
    else:
        raise AssertionError("another training commit was accepted")


def test_training_run_by_its_checkpoint_or_the_weights_of_an_epoch(
    tmp_path: Path,
) -> None:
    class Client:
        status = "RUNNING"
        folders = {  # noqa: RUF012
            "checkpoints": ["checkpoints/epoch=36-step=8066", "checkpoints/last"],
            "epoch_weights": ["epoch_weights/epoch=199"],
        }

        def get_run(self, run_id: str) -> SimpleNamespace:
            return SimpleNamespace(
                data=SimpleNamespace(tags={"mlflow.source.git.commit": "c1"}),
                info=SimpleNamespace(status=self.status, start_time=0, end_time=None),
            )

        def download_artifacts(self, run_id: str, path: str, dst: str) -> str:
            (Path(dst) / "config.yaml").write_text("seed: 1\n")
            return str(Path(dst) / "config.yaml")

        def list_artifacts(self, run_id: str, path: str) -> list:
            return [SimpleNamespace(path=p) for p in self.folders.get(path, [])]

    client = Client()
    # a run that still trains: its best checkpoint so far is not final, `last` is left out
    info = ps.w1.training_info(client, "aa", tmp_path)
    assert info["checkpoint"] == "checkpoints/epoch=36-step=8066"
    assert (info["checkpoint_epoch"], info["final"]) == (36, False)
    # the weights of an epoch are final while the run trains
    info = ps.w1.training_info(client, "aa@epoch=199", tmp_path)
    assert info["checkpoint"] == "epoch_weights/epoch=199"
    assert (info["training_run"], info["checkpoint_epoch"]) == ("aa", 199)
    assert info["final"] and info["train_cfg"] == {"seed": 1}
    with pytest.raises(AssertionError, match="no weights of epoch=299"):
        ps.w1.training_info(client, "aa@epoch=299", tmp_path)
    with pytest.raises(AssertionError, match="expected"):
        ps.w1.training_info(client, "aa@last", tmp_path)
    client.status = "FINISHED"
    assert ps.w1.training_info(client, "aa", tmp_path)["final"]
