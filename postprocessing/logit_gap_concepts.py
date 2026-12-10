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


def load_data(config: DictConfig) -> dict:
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

    # XAI rows -> export order (slide, 64-bit nucleus key)
    index = pd.read_parquet(
        Path(str(g.activations)) / "test" / "index.parquet",
        columns=["slide_id", "nucleus_id", "label"],
    )
    code = pd.Categorical(index["slide_id"].astype(str), categories=slide_ids).codes
    assert (code >= 0).all(), "XAI rows outside the test slides"
    keys = nucleus_keys(index["nucleus_id"])
    order = np.lexsort((keys, code))
    assert np.array_equal(code[order], slide), "slides differ"
    assert np.array_equal(keys[order], key), "nuclei differ"
    assert np.array_equal(index["label"].to_numpy()[order], y), "labels differ"
    del index, keys, code

    _, head, wu, b0, letters = sae_parts(config)
    acts = load_activations(str(g.activations), "test")
    z = head_logits(head, acts.h, int(g.encode_batch))
    z_stored = np.asarray(acts.logits, np.float64)
    checks = {"max_abs_head_vs_stored_logits": float(np.abs(z - z_stored).max())}
    z = z[order]
    phi = np.load(str(g.contributions))[order]
    kappa = np.load(str(g.codes))[order]
    assert phi.shape == kappa.shape == (len(y), 16)
    err = 0.0
    for i in range(0, len(y), 1_000_000):
        err = max(
            err,
            float(
                np.abs(
                    phi[i : i + 1_000_000]
                    - kappa[i : i + 1_000_000].astype(np.float64) * wu
                ).max()
            ),
        )
    assert err < float(g.contribution_tolerance), err
    checks["max_abs_stored_phi_vs_kappa_wu"] = err

    # the contribution version of tab:res-concepts: its shares are reproduced
    abs_sum = np.abs(phi.astype(np.float64)).sum(0)
    share = abs_sum / abs_sum.sum() * 100
    idx_of = {letter: j for j, letter in letters.items()}
    stable_idx = [idx_of[c] for c in g.concepts]
    unstable_idx = [j for j in range(16) if j not in stable_idx]
    table = {c: round(float(share[idx_of[c]]), 1) for c in g.concepts}
    assert table == dict(g.table_shares_pct), (table, dict(g.table_shares_pct))
    unstable_share = round(float(share[unstable_idx].sum()), 1)
    assert unstable_share == float(g.table_unstable_pct), unstable_share
    checks["tab_res_concepts_shares_reproduced_l1"] = {
        **table,
        UNSTABLE: unstable_share,
    }

    z_hat = b0 + phi.astype(np.float64).sum(1)
    terms = np.column_stack(
        [
            phi[:, stable_idx].astype(np.float64),
            phi[:, unstable_idx].astype(np.float64).sum(1),
            z - z_hat,
        ]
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
    edges_label = str(g.large_bin)
    large = carc & (fbin == int(ex["large_bin"]))
    lo, hi = (float(v) for v in edges_label.split("-"))
    assert ((area[large] >= lo) & (area[large] < hi)).all(), "large bin"
    medium = carc & (fbin >= 0) & ~small & ~large
    unbinned = carc & (fbin < 0)
    focus_gid = slide.astype(np.int64) * 10_000_000 + fid["focus"]
    return {
        "n_slides": len(slide_ids),
        "slide": slide,
        "y": y,
        "cls": ex["cls"],
        "h": h,
        "hbin": hbin,
        "z": z,
        "z_hat": z_hat,
        "b0": b0,
        "terms": terms,
        "term_names": [*g.concepts, UNSTABLE, RESID],
        "active": active,
        "pattern": pattern,
        "groups": {
            "small": small,
            "medium": medium,
            "large": large,
            "unbinned": unbinned,
        },
        "focus_gid": focus_gid,
        "area": area,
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
    for label, cols in (
        ("negative stable (G,B,H,F,D)", neg),
        ("positive stable (A,E,C)", pos),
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


def c3(
    config: DictConfig, d: dict, sums: Sums, boot: dg.Bootstrap
) -> tuple[pd.DataFrame, dict]:
    val = dict(np.load(out_dir(config, "cache") / "validation.npz"))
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
            f"SAE: k = 16, L1, seed 1 (training run {g.sae_training_run}). Contribution version: the "
            "raw L1 magnitudes (codes κ of the encoder), the version of tab:res-concepts — its shares "
            f"are reproduced exactly from them ({d['checks']['tab_res_concepts_shares_reproduced_l1']}); "
            f"the NNLS refit ({g.refit_run}) is not used."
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
        "- h: k = 24 one-hop homophily of Analysis A (bins [0, 0.2), …, [0.8, 1), h = 1).",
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
        "## C2. Mean contributions by local homophily h (k = 24)",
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
            f"Validation codes encoded with the analysed SAE ({enc['device']}, matmul precision "
            f"{enc['matmul_precision']}); the same encoding of the test nuclei against the stored codes: "
            f"max |Δκ| = {enc['test_reencoding_vs_stored_codes']['max_abs_diff']:.2e}, "
            f"{enc['test_reencoding_vs_stored_codes']['support_mismatch_entries']:,} of "
            f"{enc['test_reencoding_vs_stored_codes']['entries']:,} entries differ in support."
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
            "This is the exact effect of removing a concept at the readout (ẑ − φ_j); nothing upstream "
            "of the SAE is ablated, and the other concepts' activations are unchanged."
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
    out = out_dir(config, "results")
    d = load_data(config)
    boot = dg.Bootstrap(config, d["slide"], d["n_slides"])
    sums = Sums(boot, d["slide"], d["n_slides"])
    gap, act, info, sizes = c1(config, d, sums, boot)
    c2t = c2(config, d, sums, boot)
    c3t, c3i = c3(config, d, sums, boot)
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


STAGES = {"export": stage_export, "encode": stage_encode, "analyze": stage_analyze}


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
