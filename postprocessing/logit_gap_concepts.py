# ruff: noqa: RUF001, RUF002  (mathematical symbols in text are intended)
r"""Which concepts account for the lower logits of carcinoma nuclei in small foci (POST HOC, exploratory).

Follow-up to the local-homophily analysis (postprocessing.homophily_groups, A/B). No training, no
forward pass of the model, no new autoencoder. The analysed model of Section 6.4 (thesis model
c8f26853, k-NN + RoVE) and its analysed SAE (k = 16, L1, seed 1; training run 4cf1db8f) with the
L1 magnitudes of tab:res-concepts (the table's shares are reproduced from them, asserted; the NNLS
refit 6532785d is not used):

    φ_ij = κ_ij wᵀu_j,   ẑ_i = b_0 + Σ_j φ_ij,   r_i = z_i − ẑ_i,

z_i the class head on the stored h (thesis notation; checked against the stored logits). Terms:
the eight stable concepts A-H, the eight unstable ones pooled, the residual. Means decompose
exactly: mean z(S) − mean z(L) = Σ_j Δφ_j + Δφ_unstable + Δr (b_0 cancels; asserted per resample).

Nuclei: PANDA Radboud test, in the order of the homophily analysis (its export, h with k = 24).
Foci as Appendix E.4 (Wave 2 test geometry, 50 µm closing, closed area, ≥ 5 carcinoma nuclei):
small = area < 0.003 mm² (the two smallest bins), large = the 1-3 mm² bin, medium = every other
binned focus; carcinoma nuclei of foci with < 5 carcinoma nuclei are not binned (reported).

C1: the gap and its terms; per stable concept the share of active nuclei (κ > 0) and the mean
    contribution when active, and an exact split of Δφ_j into frequency and strength parts
    (Δp·(m_S + m_L)/2 + Δm·(p_S + p_L)/2). Overall and within Gleason pattern 3 and 4 (the
    pattern of each carcinoma nucleus as the groups analysis, run fa36b112).
C2: mean terms and mean logit per h bin, carcinoma and benign nuclei (stroma, benign epithelium).
C3: the readout ablation φ_ij := 0 of each stable concept at the validation Youden threshold of ẑ
    (validation nuclei of the model, encoded by the SAE as the stored test codes; the test
    re-encoding is compared with the stored codes).
95% percentile intervals over the shared stratified slide resamples (seed 20261108, B = 2,000),
the same resamples for every term.

Stages: export (focus ids), encode (validation ẑ), analyze (tables, figure, report, MLflow).
No slide ids leave the work folder.
"""

import json
import subprocess
import sys
from pathlib import Path

import hydra
import mlflow
import numpy as np
import pandas as pd
import torch
from mlflow.tracking import MlflowClient
from numpy.typing import NDArray
from omegaconf import DictConfig, OmegaConf
from rationai.mlkit import with_cli_args

import postprocessing.disagreement_groups as dg
import postprocessing.homophily_groups as hg
from nuclei_graph.xai.activations import load_activations
from nuclei_graph.xai.metrics import LinearHead, baseline, concept_logit_weights
from nuclei_graph.xai.sae import encode, load_autoencoder
from postprocessing.bootstrap_sources import nucleus_keys
from postprocessing.patient_score_quantiles_mmci import youden_threshold
from postprocessing.small_foci_radboud import HEX32
from postprocessing.tile.bootstrap_pixel_vs_nuclei import git_info
from xai.concept_morphometry import concept_letters


REPO = Path(__file__).parents[1]
CODE = (
    "postprocessing/logit_gap_concepts.py",
    "postprocessing/logit_gap_foci_export.py",
    "visualization/logit_gap_figure.py",
    "configs/postprocessing/logit_gap_concepts.yaml",
)
UNSTABLE, RESID = "unstable (8)", "residual"


def out_dir(config: DictConfig, *parts: str) -> Path:
    path = Path(config.gap.out_dir).joinpath(*parts)
    path.mkdir(parents=True, exist_ok=True)
    return path


def sae_parts(config: DictConfig) -> tuple:
    """(model, head, wᵀu_j, b_0, letters by SAE index)."""
    g = config.gap
    model, meta = load_autoencoder(str(g.sae_model))
    assert (meta["k"], meta["seed"]) == (16, 1), meta
    head = LinearHead.from_npz(str(g.head))
    wu = concept_logit_weights(model.decoder_weight.detach().double().numpy(), head)
    b0 = baseline(model.decoder_bias.detach().double().numpy(), head)
    letters = dict(concept_letters(str(g.deck_key)))
    stable = sorted(j for j, letter in letters.items() if letter in g.concepts)
    assert stable == sorted(g.stable_indices), (stable, g.stable_indices)
    for j in stable:
        sign = "+" if wu[j] > 0 else "-"
        expected = "+" if letters[j] in g.positive else "-"
        assert sign == expected, (letters[j], wu[j])
    assert (wu != 0).all()
    return model, head, wu, b0, letters


def head_logits(head: LinearHead, h: NDArray, chunk: int) -> NDArray[np.float64]:
    return np.concatenate(
        [
            head(np.asarray(h[i : i + chunk], np.float64))
            for i in range(0, len(h), chunk)
        ]
    )


# --------------------------------------------------------------------------
# stages: export, encode
# --------------------------------------------------------------------------


def foci_ids_path(config: DictConfig) -> Path:
    return out_dir(config, "cache") / "foci_ids_test.npz"


def stage_export(config: DictConfig) -> None:
    if foci_ids_path(config).exists():
        print("focus ids exist")
        return
    subprocess.run(
        [
            sys.executable,
            "-m",
            "postprocessing.logit_gap_foci_export",
            str(foci_ids_path(config)),
        ],
        cwd=REPO,
        check=True,
    )


def stage_encode(config: DictConfig) -> None:
    """ẑ on the validation nuclei (SAE encoding as the stored test codes; checked on test)."""
    g = config.gap
    torch.set_float32_matmul_precision(str(g.matmul_precision))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, head, wu, b0, _ = sae_parts(config)
    model = model.to(device).eval()
    checks: dict = {"device": device, "matmul_precision": str(g.matmul_precision)}
    batch = int(g.encode_batch)
    with torch.no_grad():
        val = load_activations(str(g.activations), "validation")
        kappa = encode(model, val.h, batch_size=batch, device=device).numpy()
        z = head_logits(head, val.h, batch)
        z_hat = b0 + kappa.astype(np.float64) @ wu
        y = val.labels
        assert set(np.unique(y)) <= {0, 1}
        checks["validation"] = {
            "n": len(y),
            "n_carcinoma": int(y.sum()),
            "n_slides": int(val.index["slide_id"].nunique()),
            "max_abs_head_vs_stored_logits": float(
                np.abs(z - np.asarray(val.logits, np.float64)).max()
            ),
            "mean_abs_z_minus_zhat": float(np.abs(z - z_hat).mean()),
        }
        np.savez(out_dir(config, "cache") / "validation.npz", y=y, z=z, z_hat=z_hat)
        del kappa
        test = load_activations(str(g.activations), "test")
        fresh = encode(model, test.h, batch_size=batch, device=device).numpy()
        stored = np.load(str(g.codes), mmap_mode="r")
        assert fresh.shape == stored.shape
        diff, mismatch = 0.0, 0
        for i in range(0, len(fresh), batch):
            a, b = fresh[i : i + batch], np.asarray(stored[i : i + batch])
            diff = max(diff, float(np.abs(a - b).max()))
            mismatch += int(((a > 0) != (b > 0)).sum())
        checks["test_reencoding_vs_stored_codes"] = {
            "max_abs_diff": diff,
            "support_mismatch_entries": mismatch,
            "entries": int(fresh.size),
        }
    (out_dir(config, "cache") / "encode_checks.json").write_text(
        json.dumps(checks, indent=2)
    )
    print(json.dumps(checks, indent=2))


# --------------------------------------------------------------------------
# analyze: data
# --------------------------------------------------------------------------


def xai_order(
    config: DictConfig, slide_ids: list[str], slide: NDArray, key: NDArray, y: NDArray
) -> NDArray[np.int64]:
    """Row of the XAI arrays for each nucleus in export order; cached (the index is read in batches)."""
    import pyarrow.parquet as pq

    path = out_dir(config, "cache") / "xai_order.npy"
    if path.exists():
        order = np.load(path)
        assert len(order) == len(y)
        return order
    pos = {sid: i for i, sid in enumerate(slide_ids)}
    codes, keys, labels = [], [], []
    pf = pq.ParquetFile(Path(str(config.gap.activations)) / "test" / "index.parquet")
    for batch in pf.iter_batches(500_000, columns=["slide_id", "nucleus_id", "label"]):
        b = batch.to_pandas()
        codes.append(b["slide_id"].astype(str).map(pos).to_numpy())
        keys.append(nucleus_keys(b["nucleus_id"]))
        labels.append(b["label"].to_numpy())
    code = np.concatenate(codes)
    assert not np.isnan(code.astype(float)).any(), "XAI rows outside the test slides"
    code = code.astype(np.int64)
    keys_all, label = np.concatenate(keys), np.concatenate(labels)
    order = np.lexsort((keys_all, code))
    assert np.array_equal(code[order], slide), "slides differ"
    assert np.array_equal(keys_all[order], key), "nuclei differ"
    assert np.array_equal(label[order], y), "labels differ"
    np.save(path, order)
    return order


def take(mm: NDArray, idx: NDArray) -> NDArray:
    """mm[idx] for a memory map, reading the rows in file order."""
    s = np.argsort(idx, kind="stable")
    out = np.empty((len(idx), *mm.shape[1:]), mm.dtype)
    out[s] = mm[idx[s]]
    return out


def load_data(
    config: DictConfig, version: str = "l1", keep: NDArray | None = None
) -> dict:
    """Per-nucleus data in export order (with `keep`, only those nuclei).

    The big arrays are read for the kept nuclei alone; the checks run over all test nuclei, in
    chunks.
    """
    g = config.gap
    ex = dict(np.load(str(g.hom_export)))
    fid = dict(np.load(foci_ids_path(config)))
    for name in ("slide", "key", "bin"):
        assert np.array_equal(ex[name], fid[name]), name
    hom = dict(np.load(str(g.hom_h)))
    assert len(hom["lab1"]) == len(ex["y"])
    h, hbin = hg.h_bins(config, hom["lab1"], hom["same1"])
    slide_ids = ex["slide_ids"].tolist()
    slide, key, y = ex["slide"], ex["key"], ex["y"]
    n = len(y)
    order = xai_order(config, slide_ids, slide, key, y)
    rows = np.arange(n) if keep is None else np.flatnonzero(keep)
    src = order[rows]

    _, head, wu, b0, letters = sae_parts(config)
    idx_of = {letter: j for j, letter in letters.items()}
    stable_idx = [idx_of[c] for c in g.concepts]
    unstable_idx = [j for j in range(16) if j not in stable_idx]
    act_dir = Path(str(g.activations)) / "test"
    h_mm = np.load(act_dir / "h.npy", mmap_mode="r")
    logit_mm = np.load(act_dir / "logits.npy", mmap_mode="r")
    phi_mm = np.load(str(g.contributions), mmap_mode="r")
    kap_mm = np.load(str(g.codes), mmap_mode="r")
    ref_mm = np.load(str(g.refit_codes), mmap_mode="r") if version == "refit" else None
    assert version in ("l1", "refit"), version
    assert len(h_mm) == len(logit_mm) == len(phi_mm) == len(kap_mm) == n
    assert phi_mm.shape == kap_mm.shape == (n, 16)

    # checks over all test nuclei, chunk by chunk in file order
    z_raw = np.empty(n)
    err_z = err_phi = 0.0
    abs_l1 = np.zeros(16)
    abs_ref, zeroed = np.zeros(16), 0
    ch = int(g.encode_batch)
    for i in range(0, n, ch):
        sl = slice(i, min(i + ch, n))
        z_raw[sl] = head(np.asarray(h_mm[sl], np.float64))
        err_z = max(
            err_z, float(np.abs(z_raw[sl] - np.asarray(logit_mm[sl], np.float64)).max())
        )
        k = np.asarray(kap_mm[sl], np.float64)
        p = np.asarray(phi_mm[sl], np.float64)
        err_phi = max(err_phi, float(np.abs(p - k * wu).max()))
        abs_l1 += np.abs(p).sum(0)
        if ref_mm is not None:
            r = np.asarray(ref_mm[sl], np.float64)
            assert not ((r > 0) & (k == 0)).any(), "refit outside the encoder's support"
            zeroed += int(((k > 0) & (r == 0)).sum())
            abs_ref += np.abs(r * wu).sum(0)
    checks = {
        "max_abs_head_vs_stored_logits": err_z,
        "max_abs_stored_phi_vs_kappa_wu": err_phi,
    }
    assert err_phi < float(g.contribution_tolerance), err_phi

    # the contribution version of tab:res-concepts: its shares are reproduced
    share = abs_l1 / abs_l1.sum() * 100
    table = {c: round(float(share[idx_of[c]]), 1) for c in g.concepts}
    assert table == dict(g.table_shares_pct), (table, dict(g.table_shares_pct))
    unstable_share = round(float(share[unstable_idx].sum()), 1)
    assert unstable_share == float(g.table_unstable_pct), unstable_share
    checks["tab_res_concepts_shares_reproduced_l1"] = {
        **table,
        UNSTABLE: unstable_share,
    }

    z = z_raw[src]
    del z_raw
    if version == "refit":
        # sensitivity: the NNLS-refitted magnitudes κ̃ (refit run 6532785d) on the encoder's
        # support, same rows as the stored codes; φ̃_ij = κ̃_ij wᵀu_j
        share_r = abs_ref / abs_ref.sum()
        imp = pd.read_csv(str(g.importance)).query("split == 'test'")
        ref = imp.set_index("letter")["share_abs_phi_refit"]
        diff = max(abs(float(share_r[idx_of[c]]) - float(ref[c])) for c in g.concepts)
        assert diff < 1e-6, diff
        checks["refit_active_entries_set_to_zero"] = zeroed
        checks["refit_shares_vs_refit_run_importance_max_abs_diff"] = diff
        checks["refit_shares_pct"] = {
            **{c: round(float(share_r[idx_of[c]]) * 100, 1) for c in g.concepts},
            UNSTABLE: round(float(share_r[unstable_idx].sum()) * 100, 1),
        }
        kappa = take(ref_mm, src)
        phi = kappa.astype(np.float64) * wu
    else:
        kappa = take(kap_mm, src)
        phi = take(phi_mm, src).astype(np.float64)

    z_hat = b0 + phi.sum(1)
    terms = np.column_stack(
        [phi[:, stable_idx], phi[:, unstable_idx].sum(1), z - z_hat]
    )
    active = kappa[:, stable_idx] > 0
    del phi, kappa
    checks["max_abs_decomposition_error"] = float(np.abs(b0 + terms.sum(1) - z).max())
    assert checks["max_abs_decomposition_error"] < 1e-9

    slides = pd.DataFrame({"slide_id": slide_ids})
    pattern, pinfo = dg.gleason_patterns(config, slides, slide, key, y)
    checks["gleason"] = pinfo

    # foci
    carc = y == 1
    area, fbin = fid["area_mm2"], fid["bin"]
    small = carc & (fbin >= 0) & (area < float(g.small_max_mm2))
    assert np.array_equal(small, carc & np.isin(fbin, ex["small_bins"])), "small bins"
    large = carc & (fbin == int(ex["large_bin"]))
    lo, hi = (float(v) for v in str(g.large_bin).split("-"))
    assert ((area[large] >= lo) & (area[large] < hi)).all(), "large bin"
    medium = carc & (fbin >= 0) & ~small & ~large
    unbinned = carc & (fbin < 0)
    focus_gid = slide.astype(np.int64) * 10_000_000 + fid["focus"]
    return {
        "n_slides": len(slide_ids),
        "slide": slide[rows],
        "y": y[rows],
        "cls": ex["cls"][rows],
        "h": h[rows],
        "hbin": hbin[rows],
        "z": z,
        "z_hat": z_hat,
        "b0": b0,
        "terms": terms,
        "term_names": [*g.concepts, UNSTABLE, RESID],
        "active": active,
        "pattern": pattern[rows],
        "groups": {
            "small": small[rows],
            "medium": medium[rows],
            "large": large[rows],
            "unbinned": unbinned[rows],
        },
        "focus_gid": focus_gid[rows],
        "area": area[rows],
        "wu": {c: float(wu[idx_of[c]]) for c in g.concepts},
        "checks": checks,
    }


# --------------------------------------------------------------------------
# bootstrap helpers
# --------------------------------------------------------------------------


class Sums:
    """Per-slide sums of columns over a mask, and bootstrap ratios of them."""

    def __init__(self, boot: dg.Bootstrap, slide: NDArray, n_slides: int) -> None:
        self.boot, self.slide, self.n = boot, slide, n_slides

    def count(self, mask: NDArray) -> NDArray:
        return np.bincount(self.slide[mask], minlength=self.n).astype(np.float64)

    def sum(self, mask: NDArray, values: NDArray) -> NDArray:
        s = self.slide[mask]
        v = np.asarray(values[mask], np.float64)
        if v.ndim == 1:
            return np.bincount(s, weights=v, minlength=self.n)
        return np.column_stack(
            [
                np.bincount(s, weights=v[:, j], minlength=self.n)
                for j in range(v.shape[1])
            ]
        )

    def rep(self, num: NDArray, den: NDArray) -> NDArray:
        """Bootstrap replicates of sum(num)/sum(den); num (S,) or (S, k), den (S,) or (S, k)."""
        w = self.boot.w
        with np.errstate(invalid="ignore", divide="ignore"):
            if num.ndim == 1:
                return (w @ num) / (w @ den)
            d = w @ den
            return (w @ num) / (d[:, None] if d.ndim == 1 else d)


def point(num: NDArray, den: NDArray) -> NDArray:
    return num.sum(0) / den.sum(0)


def ci(boot: dg.Bootstrap, reps: NDArray) -> tuple[float, float]:
    return boot.ci(reps)


# --------------------------------------------------------------------------
# C1
# --------------------------------------------------------------------------


def side_stats(d: dict, sums: Sums, mask: NDArray) -> dict:
    n = sums.count(mask)
    t = sums.sum(mask, d["terms"])
    zs = sums.sum(mask, d["z"])
    zh = sums.sum(mask, d["z_hat"])
    act = sums.sum(mask, d["active"])
    return {"n": n, "terms": t, "z": zs, "z_hat": zh, "active": act}


def foci_count(d: dict, mask: NDArray) -> int:
    return len(np.unique(d["focus_gid"][mask]))


def gap_rows(
    d: dict,
    sums: Sums,
    boot: dg.Bootstrap,
    s_mask: NDArray,
    l_mask: NDArray,
    stratum: str,
) -> tuple[list[dict], list[dict], dict]:
    s, l_ = side_stats(d, sums, s_mask), side_stats(d, sums, l_mask)
    names = d["term_names"]

    def mean_pt(x: dict, k: str) -> NDArray:
        return point(x[k], x["n"])

    def mean_rep(x: dict, k: str) -> NDArray:
        return sums.rep(x[k], x["n"])

    gap_pt = mean_pt(s, "z") - mean_pt(l_, "z")
    gap_rep = mean_rep(s, "z") - mean_rep(l_, "z")
    t_pt = mean_pt(s, "terms") - mean_pt(l_, "terms")
    t_rep = mean_rep(s, "terms") - mean_rep(l_, "terms")
    exact = {
        "point_abs_error": float(abs(gap_pt - t_pt.sum())),
        "replicates_max_abs_error": float(np.nanmax(np.abs(gap_rep - t_rep.sum(1)))),
    }
    assert exact["point_abs_error"] < 1e-9 and exact["replicates_max_abs_error"] < 1e-9

    rows = []

    def add(term: str, ms: float, ml: float, diff: float, reps: NDArray) -> None:
        lo, hi = ci(boot, reps)
        rows.append(
            {
                "stratum": stratum,
                "term": term,
                "mean_small": ms,
                "mean_large": ml,
                "diff_small_minus_large": diff,
                "ci_lo": lo,
                "ci_hi": hi,
                "share_of_gap_pct": diff / gap_pt * 100,
            }
        )

    add("logit z (gap)", mean_pt(s, "z"), mean_pt(l_, "z"), gap_pt, gap_rep)
    zh_rep = mean_rep(s, "z_hat") - mean_rep(l_, "z_hat")
    add(
        "reconstructed logit z_hat",
        mean_pt(s, "z_hat"),
        mean_pt(l_, "z_hat"),
        mean_pt(s, "z_hat") - mean_pt(l_, "z_hat"),
        zh_rep,
    )
    ms_t, ml_t = mean_pt(s, "terms"), mean_pt(l_, "terms")
    for j, name in enumerate(names):
        add(name, ms_t[j], ml_t[j], t_pt[j], t_rep[:, j])
    neg = [j for j, n in enumerate(names) if n in NEG]
    pos = [j for j, n in enumerate(names) if n in POS]
    for (
        label,
        cols,
    ) in (  # the members actually pooled (other model seeds: recurring only)
        (f"negative stable ({','.join(names[j] for j in neg)})", neg),
        (f"positive stable ({','.join(names[j] for j in pos)})", pos),
    ):
        add(
            label,
            ms_t[cols].sum(),
            ml_t[cols].sum(),
            t_pt[cols].sum(),
            t_rep[:, cols].sum(1),
        )

    # activity: share active p and mean contribution when active m; Δφ = Δp m̄ + p̄ Δm
    act_rows = []
    k = len(NEG) + len(POS)
    p_s, p_l = point(s["active"], s["n"]), point(l_["active"], l_["n"])
    p_s_r, p_l_r = sums.rep(s["active"], s["n"]), sums.rep(l_["active"], l_["n"])
    m_s, m_l = (
        s["terms"][:, :k].sum(0) / s["active"].sum(0),
        l_["terms"][:, :k].sum(0) / l_["active"].sum(0),
    )
    m_s_r = sums.rep(s["terms"][:, :k], s["active"])
    m_l_r = sums.rep(l_["terms"][:, :k], l_["active"])
    for j in range(k):
        freq = (p_s[j] - p_l[j]) * (m_s[j] + m_l[j]) / 2
        stren = (m_s[j] - m_l[j]) * (p_s[j] + p_l[j]) / 2
        freq_r = (p_s_r[:, j] - p_l_r[:, j]) * (m_s_r[:, j] + m_l_r[:, j]) / 2
        stren_r = (m_s_r[:, j] - m_l_r[:, j]) * (p_s_r[:, j] + p_l_r[:, j]) / 2
        assert abs(freq + stren - t_pt[j]) < 1e-9
        row = {"stratum": stratum, "concept": names[j]}
        for key, v, r in (
            ("active_small_pct", p_s[j] * 100, p_s_r[:, j] * 100),
            ("active_large_pct", p_l[j] * 100, p_l_r[:, j] * 100),
            (
                "active_diff_pp",
                (p_s[j] - p_l[j]) * 100,
                (p_s_r[:, j] - p_l_r[:, j]) * 100,
            ),
            ("mean_when_active_small", m_s[j], m_s_r[:, j]),
            ("mean_when_active_large", m_l[j], m_l_r[:, j]),
            ("mean_when_active_diff", m_s[j] - m_l[j], m_s_r[:, j] - m_l_r[:, j]),
            ("frequency_part", freq, freq_r),
            ("strength_part", stren, stren_r),
        ):
            lo, hi = ci(boot, r)
            row[key] = float(v)
            row[f"{key}_lo"], row[f"{key}_hi"] = lo, hi
        act_rows.append(row)

    info = {
        "stratum": stratum,
        "n_nuclei_small": int(s_mask.sum()),
        "n_nuclei_large": int(l_mask.sum()),
        "n_foci_small": foci_count(d, s_mask),
        "n_foci_large": foci_count(d, l_mask),
        "n_slides_small": int((s["n"] > 0).sum()),
        "n_slides_large": int((l_["n"] > 0).sum()),
        "exactness": exact,
    }
    return rows, act_rows, info


NEG: list[str] = []
POS: list[str] = []


def c1(config: DictConfig, d: dict, sums: Sums, boot: dg.Bootstrap) -> tuple:
    gr = d["groups"]
    gap, act, info = [], [], []
    strata = [("all carcinoma", np.ones(len(d["y"]), bool))] + [
        (f"Gleason pattern {p}", d["pattern"] == p) for p in config.gap.grades
    ]
    for name, m in strata:
        s_mask, l_mask = gr["small"] & m, gr["large"] & m
        nf_s, nf_l = foci_count(d, s_mask), foci_count(d, l_mask)
        if min(nf_s, nf_l) < int(config.gap.min_foci):
            info.append(
                {
                    "stratum": name,
                    "skipped": f"fewer than {config.gap.min_foci} foci on a side",
                    "n_nuclei_small": int(s_mask.sum()),
                    "n_nuclei_large": int(l_mask.sum()),
                    "n_foci_small": nf_s,
                    "n_foci_large": nf_l,
                }
            )
            continue
        r, a, i = gap_rows(d, sums, boot, s_mask, l_mask, name)
        gap += r
        act += a
        info.append(i)
        print(f"C1 {name}: done", flush=True)

    # sizes of every focus group (descriptive)
    size_rows = []
    for name, m in gr.items():
        st = side_stats(d, sums, m)
        means = (
            point(st["terms"], st["n"])
            if m.any()
            else np.full(len(d["term_names"]), np.nan)
        )
        size_rows.append(
            {
                "group": name,
                "n_nuclei": int(m.sum()),
                "n_foci": foci_count(d, m),
                "n_slides": int((st["n"] > 0).sum()),
                "mean_z": float(d["z"][m].mean()),
                "mean_z_hat": float(d["z_hat"][m].mean()),
                **{
                    f"mean_{t}": float(v)
                    for t, v in zip(d["term_names"], means, strict=True)
                },
            }
        )
        if name in ("small", "large"):
            for p in config.gap.grades:
                mp_ = m & (d["pattern"] == p)
                size_rows[-1][f"n_nuclei_G{p}"] = int(mp_.sum())
                size_rows[-1][f"n_foci_G{p}"] = foci_count(d, mp_)
    return pd.DataFrame(gap), pd.DataFrame(act), info, pd.DataFrame(size_rows)


# --------------------------------------------------------------------------
# C2
# --------------------------------------------------------------------------


def c2(config: DictConfig, d: dict, sums: Sums, boot: dg.Bootstrap) -> pd.DataFrame:
    labels = hg.bin_labels(config)
    y, cls = d["y"], d["cls"]
    comp = {str(k): int(v) for k, v in config.hom.compartments.items()}
    groups = {
        "carcinoma": y == 1,
        "benign (all)": y == 0,
        "benign: stroma": (y == 0) & (cls == comp["stroma"]),
        "benign: benign epithelium": (y == 0) & (cls == comp["benign epithelium"]),
    }
    vals = np.column_stack([d["terms"], d["z"], d["z_hat"]])
    names = [*d["term_names"], "logit z", "reconstructed logit z_hat"]
    rows = []
    for gname, gm in groups.items():
        for b, blabel in enumerate(labels):
            m = gm & (d["hbin"] == b)
            n = sums.count(m)
            if not m.any():
                continue
            s = sums.sum(m, vals)
            pt = point(s, n)
            rep = sums.rep(s, n)
            for j, t in enumerate(names):
                lo, hi = ci(boot, rep[:, j])
                rows.append(
                    {
                        "group": gname,
                        "h_bin": blabel,
                        "h_bin_index": b,
                        "n_nuclei": int(m.sum()),
                        "n_slides": int((n > 0).sum()),
                        "term": t,
                        "mean": float(pt[j]),
                        "ci_lo": lo,
                        "ci_hi": hi,
                    }
                )
        rows.append(
            {
                "group": gname,
                "h_bin": "undefined",
                "h_bin_index": -1,
                "n_nuclei": int((gm & (d["hbin"] < 0)).sum()),
                "n_slides": int((sums.count(gm & (d["hbin"] < 0)) > 0).sum()),
                "term": "",
                "mean": np.nan,
                "ci_lo": np.nan,
                "ci_hi": np.nan,
            }
        )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# C3
# --------------------------------------------------------------------------


def validation_z_hat_refit(config: DictConfig, n: int) -> tuple[NDArray, dict]:
    """ẑ of the validation nuclei with the refitted magnitudes (refit run's validation codes)."""
    g = config.gap
    _, _, wu, b0, letters = sae_parts(config)
    mm = np.load(str(g.refit_validation_codes), mmap_mode="r")
    assert mm.shape == (n, 16), mm.shape
    z_hat = np.empty(n)
    abs_sum = np.zeros(16)
    for i in range(0, n, 1_000_000):
        phi = np.asarray(mm[i : i + 1_000_000], np.float64) * wu
        z_hat[i : i + 1_000_000] = b0 + phi.sum(1)
        abs_sum += np.abs(phi).sum(0)
    share = abs_sum / abs_sum.sum()
    imp = pd.read_csv(str(g.importance)).query("split == 'validation'")
    info = {}
    if len(imp):
        ref = imp.set_index("letter")["share_abs_phi_refit"]
        idx_of = {letter: j for j, letter in letters.items()}
        diff = max(abs(float(share[idx_of[c]]) - float(ref[c])) for c in g.concepts)
        assert diff < 1e-6, diff
        info["validation_refit_shares_vs_refit_run_max_abs_diff"] = diff
    return z_hat, info


def c3(
    config: DictConfig, d: dict, sums: Sums, boot: dg.Bootstrap, version: str = "l1"
) -> tuple[pd.DataFrame, dict]:
    val = dict(np.load(out_dir(config, "cache") / "validation.npz"))
    extra = {}
    if version == "refit":
        val["z_hat"], extra = validation_z_hat_refit(config, len(val["y"]))
    t, j_stat = youden_threshold(val["y"], val["z_hat"])
    t_model, j_model = youden_threshold(val["y"], val["z"])
    info = {
        "threshold_z_hat_validation_youden": t,
        "threshold_probability": float(1 / (1 + np.exp(-t))),
        "J_validation": j_stat,
        "n_validation": len(val["y"]),
        "n_validation_carcinoma": int(val["y"].sum()),
        "for_reference_threshold_z_validation_youden": t_model,
        "for_reference_J_z_validation": j_model,
        "contribution_version": version,
        **extra,
    }
    y, gr = d["y"], d["groups"]
    benign = y == 0
    low_h = benign & (d["h"] < float(config.gap.benign_h_max))
    sets = {
        "recall_small": gr["small"],
        "recall_large": gr["large"],
        "fpr_all_benign": benign,
        f"fpr_benign_h_lt_{config.gap.benign_h_max:g}": low_h,
    }
    info["n"] = {k: int(v.sum()) for k, v in sets.items()}
    dens = {k: sums.count(m) for k, m in sets.items()}

    def metrics(score: NDArray) -> tuple[dict, dict]:
        hit = score >= t
        pt, rep = {}, {}
        for k, m in sets.items():
            num = sums.count(m & hit)
            pt[k] = float(num.sum() / dens[k].sum() * 100)
            rep[k] = sums.rep(num, dens[k]) * 100
        return pt, rep

    ref_pt, ref_rep = metrics(d["z_hat"])
    rows = []
    for j, name in enumerate(["none (reference)", *config.gap.concepts]):
        if j == 0:
            pt, rep = ref_pt, ref_rep
        else:
            pt, rep = metrics(d["z_hat"] - d["terms"][:, j - 1])
        row = {"ablated": name}
        for k in sets:
            lo, hi = ci(boot, rep[k])
            row[k] = pt[k]
            row[f"{k}_lo"], row[f"{k}_hi"] = lo, hi
            if j:
                dlo, dhi = ci(boot, rep[k] - ref_rep[k])
                row[f"{k}_delta"] = pt[k] - ref_pt[k]
                row[f"{k}_delta_lo"], row[f"{k}_delta_hi"] = dlo, dhi
        rows.append(row)
        print(f"C3 {name}: done", flush=True)
    return pd.DataFrame(rows), info


# --------------------------------------------------------------------------
# report
# --------------------------------------------------------------------------


def f(v: float, d: int = 3) -> str:
    return "–" if not np.isfinite(v) else f"{v:+.{d}f}"


def fi(v: float, lo: float, hi: float, d: int = 3, sign: bool = True) -> str:
    s = f"{v:+.{d}f}" if sign else f"{v:.{d}f}"
    return f"{s} [{lo:.{d}f}, {hi:.{d}f}]"


def md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(out)


def version_text(g: DictConfig, d: dict) -> str:
    c = d["checks"]
    if "refit_shares_pct" in c:
        return (
            f"Contribution version (primary): the NNLS-refitted magnitudes κ̃ of refit run {g.refit_run} "
            "(the encoder's support kept, magnitudes refitted without the L1 penalty; "
            f"{c['refit_active_entries_set_to_zero']:,} active test entries set to 0; active = κ̃ > 0); "
            f"φ_ij = κ̃_ij wᵀu_j. Test shares of |φ̃|: {c['refit_shares_pct']} (reproduce the refit "
            f"run's importance.csv to {c['refit_shares_vs_refit_run_importance_max_abs_diff']:.0e}). "
            "C1-C3 and the figure all use the refit; the C3 threshold is the validation Youden "
            "threshold of the refitted ẑ."
        )
    return (
        "Contribution version: the raw L1 magnitudes (codes κ of the encoder), the version of "
        f"tab:res-concepts — its shares are reproduced exactly from them "
        f"({c['tab_res_concepts_shares_reproduced_l1']}); the NNLS refit ({g.refit_run}) is not used."
    )


def l1_sensitivity_line(config: DictConfig, gap: pd.DataFrame) -> list[str]:
    """One line comparing C1 with the L1 magnitudes (results/ of the L1 analysis)."""
    path = Path(config.gap.out_dir) / "results" / "c1_gap_decomposition.csv"
    if not path.exists():
        return []
    l1 = pd.read_csv(path).query("stratum == 'all carcinoma'").set_index("term")
    rf = gap.query("stratum == 'all carcinoma'").set_index("term")
    terms = ["A", "B", "F", UNSTABLE, RESID]
    pairs = ", ".join(
        f"{t} {l1.loc[t, 'share_of_gap_pct']:.0f}% (refit {rf.loc[t, 'share_of_gap_pct']:.0f}%)"
        for t in terms
    )
    return [
        "## Sensitivity: L1 magnitudes",
        "",
        (
            "With the raw L1 magnitudes (codes κ, the version of tab:res-concepts; all C1-C3 "
            "tables in results/ of the same MLflow run), the residual takes "
            f"{l1.loc[RESID, 'share_of_gap_pct']:.0f}% of the gap (all carcinoma) instead of "
            f"{rf.loc[RESID, 'share_of_gap_pct']:.0f}%, and the concept shares are smaller: {pairs}."
        ),
        "",
    ]


def report(
    config: DictConfig,
    d: dict,
    gap: pd.DataFrame,
    act: pd.DataFrame,
    info: list[dict],
    sizes: pd.DataFrame,
    c2t: pd.DataFrame,
    c3t: pd.DataFrame,
    c3i: dict,
    enc: dict,
    commit: str,
) -> str:
    g = config.gap
    L = [
        "# Logit gap of small foci by concept — POST HOC, EXPLORATORY",
        "",
        (
            "Not pre-registered; no training, no forward pass, no new autoencoder; intervals are not "
            "adjusted for multiplicity and no test is made. PANDA Radboud test set."
        ),
        "",
        (
            f"- Model: {g.model_run} (thesis model, k-NN + RoVE, seed analysed in Section 6.4). "
            f"SAE: k = 16, L1, seed 1 (training run {g.sae_training_run}). "
            + version_text(g, d)
        ),
        (
            f"- z = class head on the stored h (max |z − stored logit| = "
            f"{d['checks']['max_abs_head_vs_stored_logits']:.2e}); b_0 = {d['b0']:.4f}; "
            f"max |b_0 + Σφ + r − z| = {d['checks']['max_abs_decomposition_error']:.1e}; max |stored φ − κ wᵀu| = "
            f"{d['checks']['max_abs_stored_phi_vs_kappa_wu']:.1e}."
        ),
        "- wᵀu_j: " + ", ".join(f"{c} {v:+.3f}" for c, v in d["wu"].items()) + ".",
        (
            "- Foci (Appendix E.4): Wave 2 test geometry, 50 µm closing, closed area, binned only with ≥ 5 "
            "carcinoma nuclei. Small: area < 0.003 mm² (the two smallest bins). Large: the 1–3 mm² bin "
            "(the large-focus bin of Wave 1/Wave 2, recall_large_mFPR: closed area in [1, 3) mm²). "
            "Medium: every other binned focus — this includes the foci ≥ 3 mm² (3–10 and ≥ 10 mm² bins), "
            "as the definition was applied as written. Carcinoma nuclei of foci with < 5 carcinoma nuclei "
            "are not binned and are in no group."
        ),
        (
            "- h: the label composition of the 24 nearest nuclei — the share of the 24 nearest "
            "nuclei of the same slide (centroid distance, the nucleus itself excluded) that carry the "
            "nucleus's own label (Analysis A); bins [0, 0.2), …, [0.8, 1), h = 1."
        ),
        (
            "- Terms: the eight stable concepts A–H individually (stable across autoencoder seeds); "
            "'unstable (8)' is only the pooled group of the eight concepts that are not. Of A–H, F and "
            "H are not recurring across model seeds (tab:res-model-seeds; C recurs only with the "
            "opposite sign)."
        ),
        (
            "- Grade: Gleason pattern of each carcinoma nucleus as the groups analysis (run fa36b112 "
            "cache: centroid class, vertex rule where the centroid lies outside G3–5). A focus counts in "
            "a stratum if at least one of its nuclei has that pattern."
        ),
        (
            "- Intervals: 95% percentile, shared stratified slide resamples (seed 20261108, B = 2,000), the "
            "same resamples for every term."
        ),
        f"- Code commit: {commit}.",
        "",
        "## Focus groups",
        "",
        md(
            sizes[
                ["group", "n_nuclei", "n_foci", "n_slides", "mean_z", "mean_z_hat"]
            ].round(3)
        ),
        "",
        "## C1. Decomposition of the logit gap (mean z(small) − mean z(large))",
        "",
        (
            "Activity rates of A, B and F in small vs large foci (share of nuclei with "
            + (
                "κ̃ > 0, refitted magnitudes"
                if "refit_shares_pct" in d["checks"]
                else "κ > 0"
            )
            + "), with 95% intervals:"
        ),
        "",
        md(
            pd.DataFrame(
                [
                    {
                        "concept": r.concept,
                        "stratum": r.stratum,
                        "small foci (%)": f"{r.active_small_pct:.1f} [{r.active_small_pct_lo:.1f}, "
                        f"{r.active_small_pct_hi:.1f}]",
                        "large foci (%)": f"{r.active_large_pct:.1f} [{r.active_large_pct_lo:.1f}, "
                        f"{r.active_large_pct_hi:.1f}]",
                        "small − large (pp)": fi(
                            r.active_diff_pp,
                            r.active_diff_pp_lo,
                            r.active_diff_pp_hi,
                            1,
                        ),
                    }
                    for c in ("A", "B", "F")
                    for r in act.itertuples()
                    if r.concept == c
                ]
            )
        ),
        "",
    ]
    for i in info:
        L.append(
            f"**{i['stratum']}**: small {i['n_nuclei_small']:,} nuclei / {i['n_foci_small']:,} foci; "
            f"large {i['n_nuclei_large']:,} nuclei / {i['n_foci_large']:,} foci"
            + (
                f" — SKIPPED ({i['skipped']})."
                if "skipped" in i
                else f"; slides {i['n_slides_small']} / {i['n_slides_large']}. Exactness: point "
                f"{i['exactness']['point_abs_error']:.1e}, replicates {i['exactness']['replicates_max_abs_error']:.1e}."
            )
        )
        if "skipped" in i:
            continue
        sub = gap[gap.stratum == i["stratum"]]
        tab = pd.DataFrame(
            {
                "term": sub.term,
                "small": sub.mean_small.map(lambda v: f"{v:+.3f}"),
                "large": sub.mean_large.map(lambda v: f"{v:+.3f}"),
                "small − large [95% CI]": [
                    fi(r.diff_small_minus_large, r.ci_lo, r.ci_hi)
                    for r in sub.itertuples()
                ],
                "share of gap": sub.share_of_gap_pct.map(lambda v: f"{v:.0f}%"),
            }
        )
        L += ["", md(tab), ""]
        a = act[act.stratum == i["stratum"]]
        tab = pd.DataFrame(
            {
                "concept": a.concept,
                "active small / large (%)": [
                    f"{r.active_small_pct:.1f} / {r.active_large_pct:.1f}"
                    for r in a.itertuples()
                ],
                "Δ active (pp)": [
                    fi(r.active_diff_pp, r.active_diff_pp_lo, r.active_diff_pp_hi, 1)
                    for r in a.itertuples()
                ],
                "φ when active small / large": [
                    f"{r.mean_when_active_small:+.3f} / {r.mean_when_active_large:+.3f}"
                    for r in a.itertuples()
                ],
                "Δ φ when active": [
                    fi(
                        r.mean_when_active_diff,
                        r.mean_when_active_diff_lo,
                        r.mean_when_active_diff_hi,
                    )
                    for r in a.itertuples()
                ],
                "frequency part": [
                    fi(r.frequency_part, r.frequency_part_lo, r.frequency_part_hi)
                    for r in a.itertuples()
                ],
                "strength part": [
                    fi(r.strength_part, r.strength_part_lo, r.strength_part_hi)
                    for r in a.itertuples()
                ],
            }
        )
        L += [
            (
                "Per concept: share of nuclei with κ > 0, mean φ over the active nuclei, and the exact "
                "split Δφ̄ = Δp·(m_S + m_L)/2 (frequency) + Δm·(p_S + p_L)/2 (strength)."
            ),
            "",
            md(tab),
            "",
        ]

    L += [
        "## C2. Mean contributions by h (label composition of the 24 nearest nuclei)",
        "",
        (
            "Means per h bin; 95% intervals in c2_by_homophily.csv. Columns: stable concepts, the "
            "unstable group, the residual, the mean logit z."
        ),
        "",
    ]
    for gname in c2t.group.unique():
        sub = c2t[(c2t.group == gname) & (c2t.h_bin_index >= 0)]
        piv = sub.pivot_table(
            index=["h_bin_index", "h_bin", "n_nuclei"], columns="term", values="mean"
        )
        cols = [*config.gap.concepts, UNSTABLE, RESID, "logit z"]
        piv = piv[cols].reset_index().drop(columns="h_bin_index")
        und = c2t[(c2t.group == gname) & (c2t.h_bin_index < 0)].n_nuclei.iloc[0]
        L += [f"**{gname}** (h undefined: {und:,} nuclei)", "", md(piv.round(3)), ""]

    L += [
        "## C3. Readout ablation (φ_ij := 0 for all nuclei; exact, no forward pass)",
        "",
        (
            f"Threshold: validation Youden threshold of ẑ, t = {c3i['threshold_z_hat_validation_youden']:.4f} "
            f"(probability {c3i['threshold_probability']:.4f}, J = {c3i['J_validation']:.4f}; "
            f"{c3i['n_validation']:,} validation nuclei, {c3i['n_validation_carcinoma']:,} carcinoma), fixed; "
            "a nucleus is positive if its score ≥ t. For reference only: the Youden threshold of the "
            f"model's z on the same nuclei is {c3i['for_reference_threshold_z_validation_youden']:.4f}. "
            + (
                "Validation ẑ from the refit run's stored validation codes κ̃ (their |φ̃| shares "
                "reproduce its importance.csv to "
                f"{c3i.get('validation_refit_shares_vs_refit_run_max_abs_diff', float('nan')):.0e})."
                if c3i.get("contribution_version") == "refit"
                else f"Validation codes encoded with the analysed SAE ({enc['device']}, matmul precision "
                f"{enc['matmul_precision']}); the same encoding of the test nuclei against the stored codes: "
                f"max |Δκ| = {enc['test_reencoding_vs_stored_codes']['max_abs_diff']:.2e}, "
                f"{enc['test_reencoding_vs_stored_codes']['support_mismatch_entries']:,} of "
                f"{enc['test_reencoding_vs_stored_codes']['entries']:,} entries differ in support."
            )
        ),
        "",
        "n: " + ", ".join(f"{k} {v:,}" for k, v in c3i["n"].items()) + ".",
        "",
    ]
    keys = list(c3i["n"])
    tab = {"ablated": c3t.ablated}
    for k in keys:
        tab[k + " (%)"] = [
            fi(r[k], r[f"{k}_lo"], r[f"{k}_hi"], 1, sign=False)
            for _, r in c3t.iterrows()
        ]
        tab["Δ " + k + " (pp)"] = [
            "–"
            if not np.isfinite(r.get(f"{k}_delta", np.nan))
            else fi(r[f"{k}_delta"], r[f"{k}_delta_lo"], r[f"{k}_delta_hi"], 1)
            for _, r in c3t.iterrows()
        ]
    L += [
        md(pd.DataFrame(tab)),
        "",
        (
            "The ablation sets φ_ij = 0 in the reconstructed logit ẑ_i = b_0 + Σ_j φ_ij for all "
            "nuclei; the residual r_i = z_i − ẑ_i is not part of the score, and the threshold t is "
            "chosen on the validation ẑ of the same contribution version and kept fixed. It is the "
            "exact effect of removing a concept at the readout; nothing upstream of the SAE is "
            "ablated, and the other concepts' activations are unchanged. Every row reports "
            "small-focus recall, large-focus recall, the FPR over all benign test nuclei and the "
            "FPR over benign nuclei with h < 0.5, each with its 95% interval."
        ),
        "",
    ]
    return "\n".join(L)


# --------------------------------------------------------------------------
# analyze
# --------------------------------------------------------------------------


def homophily_run(config: DictConfig) -> str:
    runs = MlflowClient().search_runs(
        ["37"],
        "tags.study = 'homophily_groups'",
        order_by=["attributes.start_time DESC"],
    )
    if not runs:  # its analyze stage has not been logged: h comes from its test_h cache
        return (
            "none (not logged; h from its test_h cache, sha256 "
            + sha256(Path(str(config.gap.hom_h)))[:12]
            + ")"
        )
    return runs[0].info.run_id


def sha256(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def stage_analyze(config: DictConfig) -> None:
    global NEG, POS
    NEG, POS = list(config.gap.negative), list(config.gap.positive)
    version = str(config.gap.version)
    out = out_dir(
        config, "results" if version == "l1" else f"results_{version}_primary"
    )
    d = load_data(config, version)
    boot = dg.Bootstrap(config, d["slide"], d["n_slides"])
    sums = Sums(boot, d["slide"], d["n_slides"])
    gap, act, info, sizes = c1(config, d, sums, boot)
    c2t = c2(config, d, sums, boot)
    c3t, c3i = c3(config, d, sums, boot, version)
    enc = json.loads((out_dir(config, "cache") / "encode_checks.json").read_text())
    git = git_info(*CODE)
    commit = git.get("code_commit", "") or json.dumps(git)
    hom_run = homophily_run(config)

    gap.to_csv(out / "c1_gap_decomposition.csv", index=False)
    act.to_csv(out / "c1_concept_activity.csv", index=False)
    sizes.to_csv(out / "c1_focus_groups.csv", index=False)
    c2t.to_csv(out / "c2_by_homophily.csv", index=False)
    c3t.to_csv(out / "c3_readout_ablation.csv", index=False)
    checks = {
        **d["checks"],
        "c1_strata": info,
        "c3": c3i,
        "encode": enc,
        "homophily_run": hom_run,
        "model_run": str(config.gap.model_run),
        "sae_training_run": str(config.gap.sae_training_run),
        "git": git,
        "focus_definitions": {
            "small": f"binned focus (>= 5 carcinoma nuclei), closed area < {config.gap.small_max_mm2} mm2",
            "large": f"binned focus in the {config.gap.large_bin} mm2 bin (closed area in [1, 3) mm2)",
            "medium": "every other binned focus (0.003-1 mm2 and >= 3 mm2)",
            "unbinned": "foci with < 5 carcinoma nuclei: in no group",
        },
    }
    (out / "checks.json").write_text(json.dumps(checks, indent=2, default=float))

    from visualization.logit_gap_figure import save_figures

    save_figures(config, out / "c2_by_homophily.csv", out / "figures")
    text = report(config, d, gap, act, info, sizes, c2t, c3t, c3i, enc, commit)
    if version != "l1":
        text += "\n" + "\n".join(l1_sensitivity_line(config, gap))
        import shutil

        l1_dir = Path(config.gap.out_dir) / "results"
        sens = out_dir(config, out.name, "sensitivity_l1")
        for name in (
            "c1_gap_decomposition.csv",
            "c1_concept_activity.csv",
            "c2_by_homophily.csv",
            "c3_readout_ablation.csv",
            "report.md",
        ):
            if (l1_dir / name).exists():
                shutil.copy(l1_dir / name, sens / name)
    text += (
        f"\nRuns: homophily analysis {hom_run}; model {config.gap.model_run}; SAE training "
        f"{config.gap.sae_training_run}.\n"
    )
    (out / "report.md").write_text(text)
    allowed = {
        str(config.gap.model_run),
        str(config.gap.sae_training_run),
        str(config.gap.refit_run),
        str(config.gleason.run),
        hom_run,
    }
    for p in out.rglob("*"):
        if p.suffix in {".csv", ".json", ".md"}:
            bad = set(HEX32.findall(p.read_text())) - allowed
            bad = {b for b in bad if not git.get("code_commit", "").startswith(b)}
            assert not bad, f"{p}: unexpected 32-hex tokens {bad}"
    print(text)
    if not bool(config.gap.get("log_mlflow", True)):
        return
    if (
        version != "l1"
    ):  # the run of the L1 analysis: the primary version is added to it
        run_id = str(config.gap.logged_run)
        client = MlflowClient()
        client.log_artifacts(run_id, str(out), f"{version}_primary")
        for p in CODE:
            client.log_artifact(run_id, str(REPO / p), f"{version}_primary/code")
        client.set_tag(run_id, "primary_contribution_version", version)
        client.set_tag(
            run_id, f"{version}_primary_code_commit", git.get("code_commit", "")
        )
        client.set_tag(
            run_id,
            f"{version}_primary_threshold_z_hat",
            str(c3i["threshold_z_hat_validation_youden"]),
        )
        print(f"logged to MLflow run {run_id} under {version}_primary/")
        return
    with mlflow.start_run(
        experiment_id="37",
        run_name=str(config.gap.run_name),
        tags={
            "study": "logit_gap_concepts",
            "post_hoc": "true",
            "role": "post_hoc_exploratory",
            "homophily_run": hom_run,
            "model_run": str(config.gap.model_run),
            "sae_training_run": str(config.gap.sae_training_run),
            "mlflow.note.content": str(config.gap.run_description),
            **git,
        },
    ) as run:
        mlflow.log_params(
            {
                "post_hoc": True,
                "contribution_version": "l1 (tab:res-concepts)",
                "small_max_mm2": float(config.gap.small_max_mm2),
                "large_bin_mm2": str(config.gap.large_bin),
                "k": int(config.hom.k),
                "bootstrap_seed": 20261108,
                "min_foci": int(config.gap.min_foci),
                "threshold_z_hat": c3i["threshold_z_hat_validation_youden"],
            }
        )
        mlflow.log_artifacts(str(out), "results")
        for p in CODE:
            mlflow.log_artifact(str(REPO / p), "code")
        print(f"MLflow run {run.info.run_id}")


# --------------------------------------------------------------------------
# sensitivity: C1 with the NNLS-refitted magnitudes (refit run 6532785d)
# --------------------------------------------------------------------------


def gap_term_reps(d: dict, sums: Sums, s_mask: NDArray, l_mask: NDArray) -> tuple:
    """Point and replicates of mean(small) − mean(large) for z, ẑ and every term."""
    vals = np.column_stack([d["z"], d["z_hat"], d["terms"]])
    s_n, l_n = sums.count(s_mask), sums.count(l_mask)
    s_v, l_v = sums.sum(s_mask, vals), sums.sum(l_mask, vals)
    return point(s_v, s_n) - point(l_v, l_n), sums.rep(s_v, s_n) - sums.rep(l_v, l_n)


def c1_rows(config: DictConfig) -> NDArray[np.bool_]:
    """The nuclei C1 uses: carcinoma of small (< 0.003 mm²) or large (1-3 mm²) binned foci."""
    ex = dict(np.load(str(config.gap.hom_export)))
    fid = dict(np.load(foci_ids_path(config)))
    carc, fbin = ex["y"] == 1, fid["bin"]
    small = carc & (fbin >= 0) & (fid["area_mm2"] < float(config.gap.small_max_mm2))
    return small | (carc & (fbin == int(ex["large_bin"])))


def stage_c1_refit(config: DictConfig) -> None:
    global NEG, POS
    NEG, POS = list(config.gap.negative), list(config.gap.positive)
    g = config.gap
    out = out_dir(config, "results_refit")
    d1 = load_data(config, "l1", keep=c1_rows(config))
    dr = load_data(config, "refit", keep=c1_rows(config))
    assert np.array_equal(d1["z"], dr["z"])
    boot = dg.Bootstrap(config, dr["slide"], dr["n_slides"])
    sums = Sums(boot, dr["slide"], dr["n_slides"])
    gap, act, info, sizes = c1(config, dr, sums, boot)
    sizes = sizes[sizes.group.isin(["small", "large"])]
    names = ["logit z (gap)", "reconstructed logit z_hat", *dr["term_names"]]
    neg = [2 + i for i, n in enumerate(dr["term_names"]) if n in NEG]
    pos = [2 + i for i, n in enumerate(dr["term_names"]) if n in POS]
    rows = []
    strata = [("all carcinoma", np.ones(len(dr["y"]), bool))] + [
        (f"Gleason pattern {p}", dr["pattern"] == p) for p in g.grades
    ]
    skipped = {i["stratum"] for i in info if "skipped" in i}
    for name, m in strata:
        if name in skipped:
            continue
        s_mask, l_mask = dr["groups"]["small"] & m, dr["groups"]["large"] & m
        p1, r1 = gap_term_reps(d1, sums, s_mask, l_mask)
        pr, rr = gap_term_reps(dr, sums, s_mask, l_mask)
        for label, cols in (
            *((n, [j]) for j, n in enumerate(names)),
            ("negative stable (G,B,H,F,D)", neg),
            ("positive stable (A,E,C)", pos),
        ):
            a1, ar = p1[cols].sum(), pr[cols].sum()
            ra1, rar = r1[:, cols].sum(1), rr[:, cols].sum(1)
            lo1, hi1 = boot.ci(ra1)
            lor, hir = boot.ci(rar)
            lod, hid = boot.ci(rar - ra1)
            lo_s1, hi_s1 = boot.ci(ra1 / r1[:, 0] * 100)
            lo_sr, hi_sr = boot.ci(rar / rr[:, 0] * 100)
            rows.append(
                {
                    "stratum": name,
                    "term": label,
                    "diff_l1": a1,
                    "diff_l1_lo": lo1,
                    "diff_l1_hi": hi1,
                    "share_l1_pct": a1 / p1[0] * 100,
                    "share_l1_pct_lo": lo_s1,
                    "share_l1_pct_hi": hi_s1,
                    "diff_refit": ar,
                    "diff_refit_lo": lor,
                    "diff_refit_hi": hir,
                    "share_refit_pct": ar / pr[0] * 100,
                    "share_refit_pct_lo": lo_sr,
                    "share_refit_pct_hi": hi_sr,
                    "refit_minus_l1": ar - a1,
                    "refit_minus_l1_lo": lod,
                    "refit_minus_l1_hi": hid,
                }
            )
    comp = pd.DataFrame(rows)
    git = git_info(*CODE)
    gap.to_csv(out / "c1_gap_decomposition_refit.csv", index=False)
    act.to_csv(out / "c1_concept_activity_refit.csv", index=False)
    sizes.to_csv(out / "c1_focus_groups_refit.csv", index=False)
    comp.to_csv(out / "c1_refit_vs_l1.csv", index=False)
    checks = {
        k: dr["checks"][k]
        for k in (
            "refit_active_entries_set_to_zero",
            "refit_shares_vs_refit_run_importance_max_abs_diff",
            "refit_shares_pct",
            "max_abs_decomposition_error",
        )
    }
    checks |= {"c1_strata": info, "git": git, "refit_run": str(g.refit_run)}
    (out / "checks_refit.json").write_text(json.dumps(checks, indent=2, default=float))

    L = [
        "# Sensitivity: C1 with the NNLS-refitted magnitudes — POST HOC, EXPLORATORY",
        "",
        (
            f"Same nuclei, foci, strata and slide resamples as C1; φ̃_ij = κ̃_ij wᵀu_j with κ̃ the NNLS "
            f"refit of refit run {g.refit_run} (encoder support kept; "
            f"{checks['refit_active_entries_set_to_zero']:,} active test entries set to 0 by NNLS; "
            "active = κ̃ > 0). Test shares of |φ̃| reproduce the refit run's importance.csv (max abs "
            f"diff {checks['refit_shares_vs_refit_run_importance_max_abs_diff']:.1e}): "
            f"{checks['refit_shares_pct']}. b_0 and z unchanged, so the gap is identical; only the split "
            "between concepts and residual changes. Refit − L1: paired over the same resamples. "
            f"Code commit: {git.get('code_commit', '')}."
        ),
        "",
    ]
    for name in comp.stratum.unique():
        sub = comp[comp.stratum == name]
        tab = pd.DataFrame(
            {
                "term": sub.term,
                "L1: small − large (share)": [
                    f"{r.diff_l1:+.3f} ({r.share_l1_pct:.0f}%)"
                    for r in sub.itertuples()
                ],
                "refit: small − large [95% CI]": [
                    fi(r.diff_refit, r.diff_refit_lo, r.diff_refit_hi)
                    for r in sub.itertuples()
                ],
                "refit share [95% CI]": [
                    f"{r.share_refit_pct:.0f}% [{r.share_refit_pct_lo:.0f}, {r.share_refit_pct_hi:.0f}]"
                    for r in sub.itertuples()
                ],
                "refit − L1 [95% CI]": [
                    fi(r.refit_minus_l1, r.refit_minus_l1_lo, r.refit_minus_l1_hi)
                    for r in sub.itertuples()
                ],
            }
        )
        L += [f"**{name}**", "", md(tab), ""]
    a = act
    for name in a.stratum.unique():
        s = a[a.stratum == name]
        tab = pd.DataFrame(
            {
                "concept": s.concept,
                "active small / large (%)": [
                    f"{r.active_small_pct:.1f} / {r.active_large_pct:.1f}"
                    for r in s.itertuples()
                ],
                "φ̃ when active small / large": [
                    f"{r.mean_when_active_small:+.3f} / {r.mean_when_active_large:+.3f}"
                    for r in s.itertuples()
                ],
                "frequency part": [
                    fi(r.frequency_part, r.frequency_part_lo, r.frequency_part_hi)
                    for r in s.itertuples()
                ],
                "strength part": [
                    fi(r.strength_part, r.strength_part_lo, r.strength_part_hi)
                    for r in s.itertuples()
                ],
            }
        )
        L += [f"Activity, refit — **{name}**", "", md(tab), ""]
    text = "\n".join(L)
    (out / "report_refit.md").write_text(text)
    allowed = {
        str(g.model_run),
        str(g.sae_training_run),
        str(g.refit_run),
        str(config.gleason.run),
    }
    for p in out.rglob("*"):
        if p.suffix in {".csv", ".json", ".md"}:
            assert not set(HEX32.findall(p.read_text())) - allowed, p
    print(text)
    run = g.get("logged_run")
    if run and bool(g.get("log_mlflow", True)):
        client = MlflowClient()
        client.log_artifacts(run, str(out), "sensitivity_refit")
        client.set_tag(run, "sensitivity_refit_code_commit", git.get("code_commit", ""))
        print(f"logged to MLflow run {run} under sensitivity_refit/")


STAGES = {
    "export": stage_export,
    "encode": stage_encode,
    "analyze": stage_analyze,
    "c1_refit": stage_c1_refit,
}


@with_cli_args(["+postprocessing=logit_gap_concepts"])
@hydra.main(config_path="../configs", config_name="postprocessing", version_base=None)
def main(config: DictConfig) -> None:
    OmegaConf.resolve(config)
    mlflow.set_tracking_uri(config.mlflow_tracking_uri)
    for stage in config.stages:
        print(f"== {stage}")
        STAGES[stage](config)


if __name__ == "__main__":
    main()
