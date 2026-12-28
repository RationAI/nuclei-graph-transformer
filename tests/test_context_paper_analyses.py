"""Context paper A1, A3, the balanced head and its transplant test: tables, directions, strata."""

import numpy as np
import pandas as pd
import pytest
import torch
from omegaconf import OmegaConf
from scipy.stats import rankdata, spearmanr

import postprocessing.context_paper.balanced_head as bh
import postprocessing.context_paper.burden_direction as bd
import postprocessing.context_paper.coupling_table as ct
import postprocessing.context_paper.local_prior_posthoc as lp


def partial(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> float:
    """Partial Spearman of x and y given z, from the residuals of the ranks on those of z."""
    rx, ry, rz = (rankdata(v) - (len(v) + 1) / 2 for v in (x, y, z))
    ex, ey = rx - rz * (rx @ rz) / (rz @ rz), ry - rz * (ry @ rz) / (rz @ rz)
    return float(ex @ ey / np.sqrt((ex @ ex) * (ey @ ey)))


def test_rank_correlations_match_direct_computation() -> None:
    rng = np.random.default_rng(0)
    n, n_slides = 4000, 7
    slide = np.sort(rng.integers(0, n_slides, n))
    control = rng.normal(size=n)
    share = 0.6 * control + rng.normal(size=n)
    zs = [share + 0.8 * control + rng.normal(size=n) for _ in range(2)]
    once = np.ones((1, n_slides))
    res = ct.rank_correlations(zs, share, control, slide, once)
    for k, z in enumerate(zs):
        assert res["spearman"][0][k] == pytest.approx(spearmanr(z, share)[0])
        assert res["partial_log_area"][0][k] == pytest.approx(
            partial(z, share, control)
        )
    # every slide once: the resample is the sample
    assert res["spearman"][1][0] == pytest.approx(res["spearman"][0].mean())
    # a resample of one slide: the correlation of that slide's ranks within the subset
    only = np.zeros((1, n_slides))
    only[0, 3] = 1
    res = ct.rank_correlations(zs[:1], share, None, slide, only)
    m = slide == 3
    expected = np.corrcoef(rankdata(zs[0])[m], rankdata(share)[m])[0, 1]
    assert res["spearman"][1][0] == pytest.approx(expected)
    assert np.isnan(res["partial_log_area"][0]).all()


def test_coupling_tables(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(1)
    n, n_slides = 3000, 6
    slide = np.sort(rng.integers(0, n_slides, n)).astype(np.int16)
    share = rng.uniform(size=n)
    logits = {
        "a": [share + rng.normal(size=n) for _ in range(3)],
        "b": [0.2 * share + rng.normal(size=n) for _ in range(3)],
    }
    weights = rng.multinomial(n_slides, np.full(n_slides, 1 / n_slides), 50)
    monkeypatch.setattr(ct, "load_resamples", lambda *_: weights.astype(float))
    config = OmegaConf.create(
        {
            "bootstrap": {"resamples": "", "resamples_seed": 0, "ci_level": 0.95},
            "coupling": {
                "comparisons": [
                    {
                        "name": "a_vs_b",
                        "label": "a minus b",
                        "weights": {"a": 1, "b": -1},
                    }
                ]
            },
        }
    )
    test = {
        "data": {"slide": slide, "slides": pd.DataFrame({"slide_id": range(n_slides)})},
        "ix": {"positive_slides": np.ones(n_slides, bool)},
    }
    subs = [
        {
            "subset": "carcinoma",
            "radius": "200 um",
            "idx": np.arange(n),
            "share": share,
            "control": rng.normal(size=n),
        }
    ]
    tables = ct.coupling_tables(config, test, logits, subs)
    curve = tables["coupling_radius_curve"].set_index("configuration")
    diff = tables["coupling_differences"].iloc[0]
    assert len(tables["coupling_radius_curve_per_seed"]) == 2 * 3 * len(ct.STATS)
    assert curve.loc["a", "spearman"] > curve.loc["b", "spearman"]
    assert diff["spearman"] == pytest.approx(
        curve.loc["a", "spearman"] - curve.loc["b", "spearman"]
    )
    assert diff["spearman_lo"] < diff["spearman"] < diff["spearman_hi"]


def test_burden_directions_remove_the_linear_signal() -> None:
    g = torch.Generator().manual_seed(0)
    n, d = 6000, 12
    x = torch.randn(n, d, generator=g, dtype=torch.float64)
    y = (torch.rand(n, generator=g) < 0.4).numpy().astype(np.int8)
    x[torch.as_tensor(y == 1)] += 2.0  # a class offset that is not the burden
    w = torch.randn(d, generator=g, dtype=torch.float64)
    z = x @ w + 0.1 * torch.randn(n, generator=g, dtype=torch.float64)
    u = bd.directions(x, z, y, 3, 1e-4)
    assert torch.allclose(u.T @ u, torch.eye(3, dtype=torch.float64), atol=1e-8)
    xc, zc = bd.class_centered(x, z, y)
    before = bd.r2(zc, xc @ bd.ridge(xc, zc, 1e-4))
    xp = xc - (xc @ u[:, :1]) @ u[:, :1].T
    after = bd.r2(zc, xp @ bd.ridge(xp, zc, 1e-4))
    assert before > 0.99
    assert after < 0.01


def test_burden_summary_is_the_difference_to_no_removal() -> None:
    rng = np.random.default_rng(2)
    rows = [
        {"configuration": c, "seed": s, "variant": v}
        | {m: rng.random() for m in lp.METRICS}
        for c in ("shape", "texture")
        for s in (1, 2, 3)
        for v in ("k0", "burden_k1", "random_k1")
    ]
    mets = pd.DataFrame(rows)
    out = bd.summarize(mets).set_index(["configuration", "variant"])
    assert np.allclose(out.xs("k0", level="variant").filter(like="delta_"), 0)
    pick = lambda v: mets[(mets.configuration == "shape") & (mets.variant == v)]
    expected = pick("burden_k1")["M2"].to_numpy() - pick("k0")["M2"].to_numpy()
    assert out.loc[("shape", "burden_k1"), "delta_M2"] == pytest.approx(expected.mean())
    assert out.loc[("shape", "burden_k1"), "M2_std"] == pytest.approx(
        pick("burden_k1")["M2"].std()
    )


def test_strata_and_balanced_weights() -> None:
    edges = OmegaConf.create(
        {"carcinoma": [0.05, 0.2, 0.5], "benign": [1e-9, 0.05, 0.2]}
    )
    y = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1])
    share = np.array([0.0, np.nan, 0.01, 0.3, 0.3, 0.01, 0.1, 0.3, 0.9])
    epi = np.array([0, 0, 0, 0, 1, 0, 0, 0, 0], bool)
    st = bh.strata(y, share, epi, edges)
    assert st.tolist() == [
        0,
        0,
        1,
        3,
        7,
        8,
        9,
        10,
        11,
    ]  # no neighbours counts as share 0
    w = bh.balanced_weights(y, st)
    assert w.sum() == pytest.approx(1)
    assert w[y == 0].sum() == pytest.approx(0.5)
    by_stratum = pd.Series(w).groupby(st).sum()
    assert np.allclose(by_stratum.loc[[0, 1, 3, 7]], 0.5 / 4)
    assert np.allclose(by_stratum.loc[[8, 9, 10, 11]], 0.5 / 4)


def test_weighted_logistic_head_follows_the_weights() -> None:
    g = torch.Generator().manual_seed(3)
    n = 4000
    y = (torch.rand(n, generator=g) < 0.5).double()
    x = torch.stack(
        [y + 0.5 * torch.randn(n, generator=g), torch.randn(n, generator=g)], 1
    ).double()
    w = torch.full((n,), 1 / n, dtype=torch.float64)
    beta, bias = bh.fit_linear(x, y, w, 1e-6)
    assert beta[0] > 5 * beta[1].abs()
    acc = (((x @ beta + bias) > 0).double() == y).double().mean()
    assert acc > 0.8
    # positives weighted up move the boundary toward the negatives
    _, bias_up = bh.fit_linear(x, y, torch.where(y == 1, 10 * w, w), 1e-6)
    assert bias_up > bias


def test_head_summary_is_the_difference_to_the_original_head() -> None:
    rng = np.random.default_rng(4)
    rows = [
        {"configuration": c, "seed": s, "head": h}
        | {m: rng.random() for m in lp.METRICS}
        for c in ("shape", "texture")
        for s in (1, 2, 3)
        for h in ("original", "linear_strata")
    ]
    mets = pd.DataFrame(rows)
    out = bh.summarize(mets).set_index(["configuration", "head"])
    assert np.allclose(out.xs("original", level="head").filter(like="delta_"), 0)
    pick = lambda h: mets[(mets.configuration == "shape") & (mets["head"] == h)]
    expected = (
        pick("linear_strata")["M1"].to_numpy() - pick("original")["M1"].to_numpy()
    )
    assert out.loc[("shape", "linear_strata"), "delta_M1"] == pytest.approx(
        expected.mean()
    )


def test_stored_heads_reproduce_the_standardised_logits(tmp_path) -> None:
    g = torch.Generator().manual_seed(5)
    h = torch.randn(50, 6, generator=g).double()
    mu, sd = h.mean(0), h.std(0)
    beta, bias = torch.randn(6, generator=g).double(), torch.tensor([0.3]).double()
    w0, b0 = torch.randn(6, generator=g).double(), torch.tensor(-0.2).double()
    heads = {
        "original": {"beta": w0, "bias": b0, "raw": True},
        "linear_share": {"beta": beta, "bias": bias},
        "mlp_strata": {"net": None},
    }
    th = {n: {"youden": 0.1, "m1": 0.2, "all_benign": 0.3} for n in heads}
    config = OmegaConf.create({"balanced": {"heads_dir": str(tmp_path)}})
    bh.save_heads(config, "run", {"heads": heads, "norm": (mu, sd), "thresholds": th})
    with np.load(bh.heads_path(config, "run")) as z:
        assert list(z["names"]) == ["original", "linear_share"]  # linear heads only
        logits = h.numpy() @ z["weight"].T + z["bias"]
        assert np.allclose(z["all_benign"], 0.3)
    assert np.allclose(logits[:, 0], (h @ w0 + b0).numpy())
    assert np.allclose(logits[:, 1], (((h - mu) / sd) @ beta + bias).numpy())


def test_transplant_summaries_per_head() -> None:
    import postprocessing.context_paper.transplant_heads as th

    rows = []
    for unit in range(4):  # four foci (F) and pieces (P), three target nuclei each
        for tgt, conds in th.CONDITIONS.items():
            for cond in conds:
                for gid in range(3):
                    # head a: every piece nucleus is lost under T2; head b keeps unit 0 and 1
                    lost = tgt == "P" and cond == "T2"
                    rows.append(
                        {
                            "unit": unit,
                            "target": tgt,
                            "condition": cond,
                            "R_um": 0.0 if cond == "none" else 25.0,
                            "row": unit % 2,
                            "gid": gid,
                            "z_a": -1.0 if lost else 1.0,
                            "z_b": -1.0 if lost and unit > 1 else 1.0,
                            "z_a_unmod": 1.0,
                            "z_b_unmod": 1.0,
                        }
                    )
    pt = pd.DataFrame(rows)
    config = OmegaConf.create({"rf": {"ci_level": 0.95}, "ct": {"radii_um": [25]}})
    once = np.ones((1, 2))
    scores, summ = th.summaries(config, pt, once, {"a": 0.0, "b": 0.0})
    rec = scores.set_index(["head", "target", "condition"])["recall"]
    assert rec[("a", "tumour piece", "T2")] == 0.0
    assert rec[("b", "tumour piece", "T2")] == 0.5
    assert rec[("a", "small focus", "T1")] == 1.0
    diffs = th.head_differences(config, summ, ["a", "b"], "a")
    d = diffs.set_index(["target", "condition"])
    assert d.loc[("tumour piece", "T2"), "recall_diff"] == 0.5
    assert d.loc[("tumour piece", "T2"), "drecall_diff"] == 0.5
    assert d.loc[("small focus", "none"), "recall_diff"] == 0.0
    effects = th.content_effects(config, summ, ["a", "b"]).set_index(
        ["head", "contrast"]
    )
    assert effects.loc[("a", "T2 - S2"), "drecall"] == -1.0
    assert effects.loc[("b", "T2 - S2"), "drecall"] == -0.5


def test_local_auroc_of_targets_against_benign_nuclei_near(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import postprocessing.context_paper.transplant_heads as th

    # gid = row; nuclei 0-1 targets, 2-3 benign near, 4 carcinoma near (not a negative)
    y = np.array([1, 1, 0, 0, 1])
    monkeypatch.setattr(th.ct_mod, "load_array", lambda _config, _name: y)
    logits = pd.DataFrame(
        {
            "crop_id": 0,
            "gid": np.arange(5),
            "role": [1, 1, 2, 3, 2],
            "z_a": [2.0, 1.0, 0.0, -1.0, -5.0],  # both targets above both benign nuclei
            "z_b": [2.0, -2.0, 0.0, -1.0, 9.0],  # one target below both
        }
    )
    meta = pd.DataFrame(
        {"crop_id": [0], "target": ["P"], "condition": ["T2"], "R_um": [450.0]}
    )
    near = th.local_auroc(None, logits, meta, ["a", "b"]).set_index("head")
    assert near.loc["a", "auroc"] == 1.0 and near.loc["b", "auroc"] == 0.5
    assert near.loc["a", "benign_nuclei_near"] == 2


def test_out_of_fold_probe_auroc() -> None:
    import postprocessing.context_paper.transplant_heads as th

    rng = np.random.default_rng(7)
    n = 3000
    pos = rng.random(n) < 0.3
    fold = rng.integers(0, 5, n)
    x = rng.normal(size=(n, 8))
    x[:, 0] += 3.0 * pos  # one informative direction
    xt = torch.as_tensor(x)
    rows = np.arange(n)
    assert th.out_of_fold_auroc(xt, pos, fold, rows, rows, 1e-4) > 0.95
    noise = torch.as_tensor(rng.normal(size=(n, 8)))
    assert abs(th.out_of_fold_auroc(noise, pos, fold, rows, rows, 1e-4) - 0.5) < 0.06
    # transfer: fitted on the first half, scored on the second half of the other folds
    a, b = rows[: n // 2], rows[n // 2 :]
    assert th.out_of_fold_auroc(xt, pos, fold, a, b, 1e-4) > 0.95


def test_detection_matched_on_all_benign_nuclei() -> None:
    # carcinoma: two isolated small-focus nuclei, two other small-focus, two inside larger foci
    y = np.array([1, 1, 1, 1, 1, 1, 0, 0, 0, 0])
    small = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0], bool)
    share = np.array([0.0, 0.05, 0.4, 0.5, 0.9, 0.9, 0.0, 0.0, 0.3, np.nan])
    benign_epi = np.array([0, 0, 0, 0, 0, 0, 1, 1, 0, 0], bool)
    z = np.array([-1.0, 1.0, 2.0, 3.0, 4.0, 5.0, -2.0, 0.5, -3.0, -4.0])
    test = {
        "data": {"y": y},
        "g": {"small": small, "benign_epi": benign_epi, "share": share},
    }
    config = OmegaConf.create({"coupling": {"isolated_share": 0.1}})
    m = ct.matched_on_all_benign(config, z, test, 0.0)
    assert m["isolated_nuclei"] == 2
    assert m["sens_small_at_benign"] == 0.75 and m["sens_isolated_at_benign"] == 0.5
    assert m["sens_other_carcinoma_at_benign"] == 1.0
    assert m["benign_fpr_at_benign"] == 0.25 and m["benign_epi_fpr_at_benign"] == 0.5
    assert m["auroc_isolated_vs_all_benign"] == pytest.approx(7 / 8)
    assert set(ct.EXTRA) <= set(m)


def test_thresholds_only_match_the_baseline_fpr_on_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # eight benign and four carcinoma validation nuclei; a quarter of the benign may be called
    y = np.array([0] * 8 + [1] * 4)
    logits = {
        "a": np.array([-4.0, -3, -2, -1, 0, 1, 2, 3, -5, 2.5, 4, 5]),
        "b": np.array([0.0, 0, 0, 0, 0, 0, 7, 9, 8, 8, 8, 8]),
    }
    monkeypatch.setattr(ct, "validation_logits", lambda _c, _d, run: logits.get(run))
    epithelium = np.isin(np.arange(12), [4, 5, 6, 7])
    val = {"data": {"y": y}, "g": {"benign_epi": epithelium}}
    config = OmegaConf.create({"coupling": {"thresholds_only": {"m": ["a", "b"]}}})
    t = ct.thresholds_only(config, val, 0.5, 0.25).set_index("eval_run")
    assert list(t["seed"]) == [1, 2] and set(t["configuration"]) == {"m"}
    assert t.loc["a", "threshold_at_benign"] == 2.0  # the second largest benign logit
    assert t.loc["b", "threshold_at_benign"] == 7.0
    assert (t["benign_fpr_validation"] == 0.25).all()
    assert t.loc["a", "sensitivity_validation"] == 0.75
    # half of the four benign epithelial nuclei: 2 and 3 for a, 7 and 9 for b
    assert list(t["threshold_at_benign_epithelium"]) == [2.0, 7.0]
    assert list(t["sensitivity_at_benign_epithelium"]) == [0.75, 1.0]
    assert list(t["benign_epithelium_fpr_validation"]) == [0.5, 0.5]
    # carcinoma above benign in 0 + 7 + 8 + 8 of the 32 pairs; each 8 above all benign but the 9
    assert t.loc["a", "auroc_validation"] == pytest.approx(23 / 32)
    assert t.loc["b", "auroc_validation"] == pytest.approx(28 / 32)
    # a listed model must have validation predictions
    config = OmegaConf.create({"coupling": {"thresholds_only": {"m": ["missing"]}}})
    with pytest.raises(AssertionError, match="no validation predictions"):
        ct.thresholds_only(config, val, 0.5, 0.25)
    none_listed = OmegaConf.create({"coupling": {}})
    assert ct.thresholds_only(none_listed, val, 0.5, 0.25).empty


def test_validation_stage_predicts_the_missing_runs_per_commit_and_data(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    config = OmegaConf.create(
        {
            "validation_split": {"size": 0.1, "stratify_col": "g", "group_col": None},
            "inference": {"device": "cpu"},
            "coupling": {
                "thresholds_only": {
                    "order_1": ["a", "b"],
                    "order_2": ["c", "d"],
                    "order_1_far": ["e"],
                },
                "validation_runs": {"logged": ["d"]},
                "loader_workers": 3,
            },
        }
    )
    orders = {"a": 1, "b": 1, "c": 2, "e": 1}
    commits = {"a": "c1", "b": "c2", "c": "c1", "e": "c1"}

    def info(client, run: str, tmp) -> dict:
        data = {"split_size": 0.1, "split_stratify_col": "g", "split_group_col": None}
        data |= {"block_size": 128, "k": 24, "context": "knn"}
        data |= {"dilation": 85} if run == "e" else {}
        data["dataset"] = {"embedding_mode": "efd", "efd_order": orders[run]}
        return {
            "status": "FINISHED",
            "final": True,
            "training_run": run,
            "commit": commits[run],
            "checkpoint": "checkpoints/e",
            "train_cfg": {"data": data},
        }

    jobs = []
    monkeypatch.setattr(ct, "MlflowClient", lambda: None)
    monkeypatch.setattr(ct, "PREDICTED", {})
    monkeypatch.setattr(ct, "remap", lambda value, config: value)
    monkeypatch.setattr(
        ct.w1, "split_slides", lambda c, s: pd.DataFrame({"slide_id": ["s"]})
    )
    monkeypatch.setattr(ct.w1, "training_info", info)

    def checkpoint(client, run: str, path: str, dst) -> str:
        dst.mkdir(parents=True, exist_ok=True)
        return f"{run}.ckpt"

    monkeypatch.setattr(ct.w1, "download_checkpoint", checkpoint)
    monkeypatch.setattr(
        ct, "run_worker", lambda worker, commit, job, folder, name: jobs.append(job)
    )
    out = tmp_path / "validation"
    out.mkdir()
    ct.stage_validation(config, out)
    # d has logged predictions; a, b, c and e differ in commit, outline order or dilation of
    # the neighbors: a job each
    assert [[r["checkpoint"] for r in j["runs"]] for j in jobs] == [
        ["a.ckpt"],
        ["b.ckpt"],
        ["c.ckpt"],
        ["e.ckpt"],
    ]
    assert jobs[0]["outputs"] == [str(out / "a.parquet")]
    assert {j["loader_workers"] for j in jobs} == {3}
    assert {r: out / f"{r}.parquet" for r in "abce"} == ct.PREDICTED
    # the predictions of this process come first, then those of the listed run
    seen = []
    monkeypatch.setattr(
        ct, "downloaded", lambda run, artifact: seen.append((run, artifact))
    )
    assert ct.stage_validation_file(config, "a") == out / "a.parquet"
    ct.stage_validation_file(config, "d")
    assert seen == [("logged", "validation/d.parquet")]
    assert ct.stage_validation_file(config, "x") is None


def test_validation_logits_of_the_stage_are_in_split_order(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    data = {
        "slide": np.array([0, 0, 1], np.int16),
        "key": np.array([5, 9, 2], np.uint64),
    }
    p = np.array([0.5, 0.25, 0.75], np.float32)
    # stored in another row order
    pd.DataFrame(
        {"slide": data["slide"][::-1], "key": data["key"][::-1], "p": p[::-1]}
    ).to_parquet(tmp_path / "a.parquet")
    monkeypatch.setattr(ct, "PREDICTED", {"a": tmp_path / "a.parquet"})
    config = OmegaConf.create({"fusion": {"logit_clip": 20.0}, "coupling": {}})
    z = ct.validation_logits(config, data, "a")
    assert np.allclose(z, np.log(p / (1 - p)))
