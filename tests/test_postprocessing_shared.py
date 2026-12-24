"""The helpers shared by the analyses: statistics, privacy check and older code."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from omegaconf import OmegaConf

from postprocessing import common, predictions, run_at_commit, stats
from postprocessing.common import REPO, logged_commit, results_folder
from postprocessing.predictions import (
    label_predictions,
    load_patient_resamples,
    load_resamples,
    load_runs,
    remap,
)
from postprocessing.privacy import check_private
from postprocessing.run_at_commit import WORKERS, worktree


@pytest.fixture
def scores():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 2000)
    logits = rng.normal(y, 1.5)
    return y, (1 / (1 + np.exp(-logits))).astype(np.float32), rng.integers(0, 20, 2000)


def test_histograms_reproduce_the_exact_metrics(scores):
    y, p, slide = scores
    z = stats.to_logits(p)
    bins = stats.bin_logits(z, z.min(), z.max(), 200_000)
    pos, neg = stats.slide_histograms(slide, bins, y, 20, 200_000)
    exact = stats.exact_metrics(y, p)
    for metric, value in stats.hist_metrics(pos.sum(0), neg.sum(0)).items():
        assert value == pytest.approx(exact[metric], abs=1e-5)
    # a slide drawn twice counts twice
    weights = np.ones((1, 20))
    weights[0, 3] = 2
    twice = np.r_[np.arange(len(y)), np.flatnonzero(slide == 3)]
    expected = stats.exact_metrics(y[twice], p[twice])
    for metric, value in stats.replicate_metrics(pos, neg, weights).items():
        assert value[0] == pytest.approx(expected[metric], abs=1e-5)


def test_grid_is_refined_until_it_reproduces_the_metrics(scores):
    y, p, slide = scores
    probs = np.stack([p, np.clip(p**2, 1e-6, 1)])
    exact = [stats.exact_metrics(y, row) for row in probs]
    grid = stats.logit_grid(
        probs, y, exact, n_bins=10, max_bins=200_000, tolerance=1e-4
    )
    assert grid.n_bins > 10
    assert grid.summary()["max_abs_error"] == grid.max_error <= 1e-4
    pos, neg = grid.histogram(p, y)
    assert (pos.sum(), neg.sum()) == (y.sum(), (y == 0).sum())
    with pytest.raises(AssertionError, match="too coarse"):
        stats.logit_grid(probs, y, exact, n_bins=10, max_bins=20, tolerance=1e-4)

    weights = np.ones((3, 20))
    replicates = stats.replicate_runs(probs, y, slide, weights, grid)
    for metric, values in replicates.items():
        assert values.shape == (2, 3)
        for run, value in zip(exact, values, strict=True):
            assert value == pytest.approx(run[metric], abs=1e-4)


def test_calibrated_ap(scores):
    y, p, _ = scores
    ap = stats.exact_metrics(y, p)["AUPRC"]
    assert stats.calibrated_ap(y, p, 1.0) == pytest.approx(ap)
    assert stats.torch_metrics(y, p)["AUPRC"] == pytest.approx(ap, abs=1e-6)
    # doubling the negatives and weighting them by 1/2 gives the AP of the original sample
    y2, p2 = np.r_[y, y[y == 0]], np.r_[p, p[y == 0]]
    c = stats.calibration(y2.mean(), y.mean())
    assert c == pytest.approx(0.5)
    assert stats.calibrated_ap(y2, p2, c) == pytest.approx(ap)


def test_thresholds(scores):
    y, p, _ = scores
    t, j = stats.youden_threshold(y, p)
    point = stats.operating_point(y, p, t)
    assert point["recall"] - point["FPR"] == pytest.approx(j)
    t = stats.recall_threshold(y, p, 0.9)
    assert stats.operating_point(y, p, t)["recall"] >= 0.9
    assert stats.operating_point(y, p, np.nextafter(t, 1))["recall"] < 0.9


def test_bootstrap_statistics():
    reps = np.r_[np.arange(101.0), np.nan, np.inf]
    assert stats.percentile_interval(reps, 0.9) == pytest.approx((5, 95))
    assert np.isnan(stats.percentile_interval(np.array([np.nan]), 0.95)).all()
    assert stats.bootstrap_p(np.array([1.0, 2, 3, -1])) == 0.5
    assert stats.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    values, weights = np.array([3.0, 1, 2]), np.array([[1, 1, 1], [0, 1, 1], [4, 1, 0]])
    assert stats.weighted_median(values, weights) == pytest.approx([2, 1.5, 3])


def test_resamples_are_checked(tmp_path):
    positive = np.array([True, False, True, False, False])
    draws = stats.stratified_resamples(positive, 50, seed=1)
    ids = np.array(list("abcde"))
    path = tmp_path / "resamples.npz"
    np.savez(path, multiplicities=draws, slide_ids=ids, positive=positive, seed=1)
    assert np.array_equal(load_resamples(str(path), [*"abcde"], positive, 1), draws)
    for wrong in ([*"abced"], positive, 1), ([*"abcde"], ~positive, 1), (None, None, 2):
        with pytest.raises(AssertionError, match="resamples"):
            load_resamples(str(path), *wrong)


def test_patient_resamples_weight_the_slides_of_a_patient(tmp_path, monkeypatch):
    path = tmp_path / "resamples.npz"
    np.savez(path, patients=["b", "a"], multiplicities=[[2, 0], [1, 1]], seed=3)
    monkeypatch.setattr(predictions, "download_artifacts", lambda **_: str(path))
    resamples = load_patient_resamples("run", "file", pd.Series(["a", "b", "b"]))
    assert resamples.weights.tolist() == [[0, 2, 2], [1, 1, 1]]
    assert (resamples.patients, resamples.seed) == (["b", "a"], 3)
    with pytest.raises(AssertionError, match="other patients"):
        load_patient_resamples("run", "file", pd.Series(["a", "c"]))


def test_runs_must_cover_the_same_nuclei(monkeypatch):
    def load_run(run_id, *_):
        key = [1, 2, 3] if run_id != "other" else [1, 2, 4]
        return pd.DataFrame({"slide": 0, "key": key, "p": 0.5}), {"run": run_id}

    monkeypatch.setattr(predictions, "load_run", load_run)
    keys, probs, infos = load_runs(["a", "b"], ["s"], Path(), "")
    assert keys["key"].tolist() == [1, 2, 3]
    assert probs.shape == (2, 3)
    assert infos == [{"run": "a"}, {"run": "b"}]
    with pytest.raises(AssertionError, match="other nuclei"):
        load_runs(["a", "other"], ["s"], Path(), "")


def test_label_predictions():
    nuclei = pd.DataFrame({"slide": [0, 0, 1], "key": [1, 2, 1]})
    labels = pd.DataFrame({"slide": [0], "key": [2], "label_sup": [1]})
    y, missing = label_predictions(nuclei, labels, np.array([True, False]))
    assert y.tolist() == [0, 1, 0]
    assert missing == 1  # nucleus 1 of the carcinoma slide


def test_remap():
    config = OmegaConf.create({"remote_project_path": "/a", "local_project_path": "/b"})
    value = {"x": ["/a/1", "/c/a", 3], "y": "/a"}
    assert remap(value, config) == {"x": ["/b/1", "/c/a", 3], "y": "/b"}


HEX = "0123456789abcdef" * 2


@pytest.mark.parametrize(
    "name, text",
    [
        ("a.csv", "patient,n\n1234,5\n"),
        ("a.csv", "slide_id,n\n1234,5\n"),
        ("a.json", '{"1234": 1}'),
        ("a.json", '{"file": "x/1234_77.csv"}'),
        ("a.csv", "name\nTP-2020_x\n"),
        ("a.csv", "name\nIC-CX-00001\n"),
        ("a.json", '"https://user:secret@host/x"'),
        ("sub/a.csv", f"run\n{HEX}\n"),
    ],
)
def test_private_ids_are_found(tmp_path, name, text):
    path = tmp_path / name
    path.parent.mkdir(exist_ok=True)
    path.write_text(text)
    with pytest.raises(AssertionError):
        check_private(tmp_path, ["1234", "1234_77"], run_ids=set())


def test_private_ids_in_arrays_are_found(tmp_path):
    np.savez(tmp_path / "a.npz", patients=np.array(["P1", "1234"]), n=np.arange(3))
    with pytest.raises(AssertionError, match="private id"):
        check_private(tmp_path, ["1234"])


def test_counts_and_run_ids_are_not_private(tmp_path):
    table = pd.DataFrame({"patient": ["P1"], "nuclei": [1234], "share": [0.1234]})
    table.to_csv(tmp_path / "a.csv", index=False)
    (tmp_path / "a.json").write_text(json.dumps({"run": HEX, "n": [1234, 1]}))
    np.savez(tmp_path / "a.npz", n=np.array([1234]), runs=np.array([HEX]))
    check_private(tmp_path, ["1234"], run_ids={HEX})


def test_worktree_is_removed(tmp_path):
    with worktree("HEAD", tmp_path / "code") as code:
        assert (code / WORKERS.relative_to(REPO)).is_dir()
    assert not (tmp_path / "code").exists()


def test_run_worker_uses_the_old_code(tmp_path, monkeypatch):
    """Each shard runs in the checked-out code; a failing shard stops the analysis."""
    (tmp_path / "worker.py").write_text(
        "import json, os, pathlib, hydra\n"
        f"@hydra.main({str(REPO / 'configs')!r}, 'worker', version_base=None)\n"
        "def main(config):\n"
        "    job = json.loads(pathlib.Path(config.job).read_text())\n"
        "    assert str(pathlib.Path.cwd()) == config.code_root\n"
        "    assert os.environ['PYTHONPATH'] == config.code_root\n"
        "    threads = f\"{os.environ['OMP_NUM_THREADS']} of {config.n_shards}\"\n"
        "    pathlib.Path(job['out'], str(config.shard)).write_text(threads)\n"
        "    assert config.shard != job['fails']\n"
        "main()\n"
    )
    monkeypatch.setattr(run_at_commit, "WORKERS", tmp_path)
    job = {"out": str(tmp_path), "fails": None}
    folder = tmp_path / "jobs"
    run_at_commit.run_worker("worker", "HEAD", job, folder, "n", shards=2, threads=3)
    assert [(tmp_path / str(shard)).read_text() for shard in range(2)] == ["3 of 2"] * 2
    with pytest.raises(AssertionError, match="exit codes"):
        run_at_commit.run_worker(
            "worker", "HEAD", job | {"fails": 1}, folder, "n", shards=2
        )
    assert not list(folder.glob("code_*"))


class FakeLogger:
    """Records the tags and files that would go to MLflow."""

    run_id = "run"

    def __init__(self):
        self.tags, self.files = {}, None
        self.experiment = self

    def set_tag(self, run_id, key, value):
        assert run_id == self.run_id
        self.tags[key] = value

    def log_artifacts(self, folder):
        self.files = sorted(p.name for p in Path(folder).iterdir())


def test_results_folder(monkeypatch):
    """The files are logged after the block, and not at all if it fails."""
    monkeypatch.setattr(common, "code_commit", lambda: "abc")
    logger = FakeLogger()
    with results_folder(logger, tags={"source": "x"}) as out:
        assert logger.tags == {"code_commit": "abc", "source": "x"}
        (out / "a.csv").touch()
        assert logger.files is None
    assert logger.files == ["a.csv"]
    assert not out.exists()

    logger = FakeLogger()
    with pytest.raises(ValueError), results_folder(logger) as out:
        (out / "a.csv").touch()
        raise ValueError
    assert logger.files is None
    assert not out.exists()


def test_logged_commit():
    assert logged_commit({"code_commit": "abc (dirty)", "x": "y"}) == "abc"
    assert logged_commit({"x": "y"}) == ""
