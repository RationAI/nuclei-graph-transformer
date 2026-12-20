"""The helpers shared by the analyses: statistics, privacy check and older code."""

import json

import numpy as np
import pandas as pd
import pytest
from omegaconf import OmegaConf

from postprocessing import run_at_commit, stats
from postprocessing.common import REPO
from postprocessing.predictions import label_predictions, load_resamples, remap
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
        "import json, os, pathlib, sys\n"
        "job = json.load(open(sys.argv[2]))\n"
        "assert pathlib.Path.cwd() == pathlib.Path(sys.argv[4])\n"
        "assert os.environ['PYTHONPATH'] == sys.argv[4]\n"
        "shard = sys.argv[6]\n"
        "pathlib.Path(job['out'], shard).write_text(os.environ['OMP_NUM_THREADS'])\n"
        "sys.exit(int(shard == job['fails']))\n"
    )
    monkeypatch.setattr(run_at_commit, "WORKERS", tmp_path)
    job = {"out": str(tmp_path), "fails": None}
    folder = tmp_path / "jobs"
    run_at_commit.run_worker("worker", "HEAD", job, folder, "n", shards=2, threads=3)
    assert [(tmp_path / str(shard)).read_text() for shard in range(2)] == ["3", "3"]
    with pytest.raises(AssertionError, match="exit codes"):
        run_at_commit.run_worker(
            "worker", "HEAD", job | {"fails": "1"}, folder, "n", shards=2
        )
    assert not list(folder.glob("code_*"))
