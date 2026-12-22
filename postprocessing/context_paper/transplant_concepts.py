# ruff: noqa: N803  (W as in the transplant analysis)
"""Concepts on the context transplants (context paper).

The stored final representations of the target nuclei of the context transplants (stage h of
`transplant_heads`) are encoded with each seed's concept autoencoder and read by its frozen
head: unmodified crops, tumour pieces with benign or carcinoma donor tissue, small foci with
carcinoma or benign donor tissue. Per set, the recall of the reconstructed logit beside the
model's; per pair of conditions, the exact decomposition of the paired mean logit difference of
the same nuclei into concepts A-H, the other concepts and the residual. The magnitudes are the
NNLS-refitted ones (primary) and the L1 ones; the concepts of the other seeds are mapped to
those of the analysed model by the recurrence analysis. Intervals come from the slide resamples
of the transplant analysis. No training and no forward pass.

    python -m postprocessing.context_paper.transplant_concepts
"""

import json
from pathlib import Path

import hydra
import numpy as np
import pandas as pd
import torch
from numpy.typing import NDArray
from omegaconf import DictConfig, OmegaConf
from rationai.mlkit import autolog, with_cli_args
from rationai.mlkit.lightning.loggers import MLFlowLogger

import postprocessing.concepts.logit_gap_concepts as lg
import postprocessing.foci.receptive_field_radboud as rf
import postprocessing.transplants.context_transplant as ct_mod
import postprocessing.transplants.context_transplant_analysis as cta
from nuclei_graph.xai.metrics import LinearHead, baseline, concept_logit_weights
from nuclei_graph.xai.sae import encode, load_autoencoder
from postprocessing.common import results_folder
from postprocessing.context_paper.transplant_heads import KEYS, main_models, probe_dir
from postprocessing.privacy import check_private
from postprocessing.stats import percentile_interval, youden_threshold
from xai.sae.refit_magnitudes import refit_chunk


UNMATCHED = "unmatched"
RECONSTRUCTED = "reconstructed logit"
SET_NAMES = {"F": "small focus", "P": "tumour piece"}


# --------------------------------------------------------------------------
# inputs
# --------------------------------------------------------------------------


def load_targets(config: DictConfig) -> tuple[pd.DataFrame, NDArray[np.float32], list]:
    """Target nuclei of the kept sets with crop metadata and stored logits, and their h."""
    d = probe_dir(config)
    names = list(main_models(config)["name"])
    rows, hs = [], []
    for j in range(int(config.ct.shards_cpu)):
        part = pd.read_parquet(d / f"heads_{j}.parquet", columns=[*KEYS, *names])
        h = np.load(d / f"h_{j}.npy", mmap_mode="r")
        assert len(h) == len(part) and h.shape[1] == len(names), h.shape
        keep = np.flatnonzero((part["role"] == 1).to_numpy())
        rows.append(part.iloc[keep])
        hs.append(np.asarray(h[keep], np.float32))
    t = pd.concat(rows, ignore_index=True)
    meta = cta.load_crops(config)[
        ["crop_id", "unit", "target", "row", "condition", "R_um"]
    ]
    t = t.assign(pos=np.arange(len(t))).merge(meta, on="crop_id", validate="m:1")
    assert np.array_equal(t["pos"].to_numpy(), np.arange(len(t))), "row order"
    assert not t.duplicated(["crop_id", "gid"]).any()
    return t.drop(columns="pos"), np.concatenate(hs), names


def seed_parts(config: DictConfig) -> list[dict]:
    """Per seed, in the order of the stored h: autoencoder, head, wᵀu, b0 and the named latents."""
    tc, g = config.tc, config.gap
    runs = [str(r) for r in config.proposed_model.training_runs]
    assert [str(m.run) for m in tc.models] == runs, (
        "seeds not in the order of the stored h"
    )
    matching = pd.read_csv(str(tc.matching))
    logged = pd.read_csv(str(tc.matching_logged))
    assert matching.equals(logged), "cached matching differs from the recurrence run's"
    parts = []
    for m in tc.models:
        if m.role == "analysed":
            sae, head, wu, b0, letters = lg.sae_parts(config)
            order, rest_name = list(g.concepts), lg.UNSTABLE
            named = {j: c for j, c in letters.items() if c in order}
            all_letters, partner_of, known = dict(letters), {}, set(order)
        else:
            root = Path(str(tc.seeds_cache)) / str(m.name)
            sae, meta = load_autoencoder(str(root / "sae" / str(tc.sae_file)))
            assert (meta["k"], meta["seed"]) == (16, 1), meta
            head = LinearHead.from_npz(str(root / "activations" / "head.npz"))
            wu = concept_logit_weights(
                sae.decoder_weight.detach().double().numpy(), head
            )
            b0 = baseline(sae.decoder_bias.detach().double().numpy(), head)
            mm = matching[(matching.model == m.name) & matching.matched.astype(bool)]
            letter_of = {int(r.partner): str(r.letter) for r in mm.itertuples()}
            order, rest_name = list(tc.recurring), UNMATCHED
            assert set(order) <= set(letter_of.values()), (m.name, letter_of)
            for j, c in letter_of.items():  # the sign of each match equals A-H's
                assert (wu[j] > 0) == (c in g.positive), (m.name, c, wu[j])
            named = {j: c for j, c in letter_of.items() if c in order}
            weak = matching[(matching.model == m.name) & ~matching.matched.astype(bool)]
            partner_of = {int(r.partner): str(r.letter) for r in weak.itertuples()}
            all_letters = {j: letter_of.get(j, f"latent {j}") for j in range(len(wu))}
            known = set(letter_of.values())
        idx = {c: j for j, c in named.items()}
        parts.append(
            {
                "name": str(m.name),
                "role": str(m.role),
                "sae": sae,
                "head": head,
                "wu": wu,
                "b0": b0,
                "decoder": sae.decoder_weight.detach().double().numpy().copy(),
                "b_d": sae.decoder_bias.detach().double().numpy().copy(),
                "cols": [idx[c] for c in order],
                "terms": [*order, rest_name, lg.RESID],
                "letters": all_letters,
                "known": known,  # stable (analysed model) or matched (other seeds)
                "partner_of": partner_of,
            }
        )
    return parts


def concept_thresholds(config: DictConfig) -> dict[str, float]:
    """Validation Youden thresholds of the analysed model's reconstructed logit, per version."""
    val = dict(np.load(lg.out_dir(config, "cache") / "validation.npz"))
    refit, _ = lg.validation_z_hat_refit(config, len(val["y"]))
    return {
        "l1": youden_threshold(val["y"], val["z_hat"])[0],
        "refit": youden_threshold(val["y"], refit)[0],
        "model": youden_threshold(val["y"], val["z"])[0],
    }


# --------------------------------------------------------------------------
# codes and contributions
# --------------------------------------------------------------------------


def codes(config: DictConfig, part: dict, h: NDArray, version: str) -> NDArray:
    """Codes of the rows of h: the encoder's (l1), or refitted by NNLS on its support (refit)."""
    g = config.gap
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_float32_matmul_precision(str(g.matmul_precision))
    with torch.no_grad():
        kappa = encode(
            part["sae"].to(device).eval(),
            h,
            batch_size=int(g.encode_batch),
            device=device,
        ).numpy()
    kappa = kappa.astype(np.float64)
    if version == "l1":
        return kappa
    dec, out = part["decoder"], np.zeros_like(kappa)
    gram, step = dec @ dec.T, int(g.encode_batch)
    for i in range(0, len(h), step):
        r = np.asarray(h[i : i + step], np.float64) - part["b_d"]
        out[i : i + step], _ = refit_chunk(
            r, kappa[i : i + step] > 0, dec, gram, float(g.kkt_tol)
        )
    return out


def decompose(config: DictConfig, part: dict, h: NDArray, version: str) -> dict:
    """Logit, reconstructed logit, terms (named concepts, the rest, residual) and codes."""
    kappa = codes(config, part, h, version)
    z = part["head"](h)
    phi = kappa * part["wu"]
    z_hat = part["b0"] + phi.sum(1)
    cols = part["cols"]
    rest = [j for j in range(phi.shape[1]) if j not in cols]
    terms = np.column_stack([phi[:, cols], phi[:, rest].sum(1), z - z_hat])
    assert float(np.abs(part["b0"] + terms.sum(1) - z).max()) < 1e-9
    r = np.asarray(h, np.float64) - part["b_d"]
    return {
        "z": z,
        "z_hat": z_hat,
        "terms": terms,
        "phi": phi,
        "kappa": kappa,
        "sq_error": ((r - kappa @ part["decoder"]) ** 2).sum(1),
        "sq_energy": (r**2).sum(1),
    }


def stored_code_check(config: DictConfig, part: dict) -> dict:
    """The encoding and the refit here against the stored test codes of the analysed model."""
    g, n_check = config.gap, int(config.tc.check_rows)
    h = np.load(Path(str(g.activations)) / "test" / "h.npy", mmap_mode="r")
    stored = {
        "l1": np.load(str(g.codes), mmap_mode="r"),
        "refit": np.load(str(g.refit_codes), mmap_mode="r"),
    }
    block, tol = n_check // 4, float(config.tc.check_tolerance)
    out: dict = {"rows": 4 * block, "tolerance": tol}
    for version, ref in stored.items():
        worst, above = 0.0, 0
        for start in np.linspace(0, len(h) - block, 4).astype(np.int64):
            rows = slice(int(start), int(start) + block)
            mine = codes(config, part, np.asarray(h[rows], np.float32), version)
            diff = np.abs(mine - np.asarray(ref[rows], np.float64)).max(1)
            worst, above = (
                max(worst, float(diff.max())),
                above + int((diff > tol).sum()),
            )
        out[f"max_abs_code_diff_{version}"] = worst
        out[f"rows_above_tolerance_{version}"] = above
        # a concept at the edge of activity can enter or leave the refit's support
        assert above <= float(config.tc.check_max_share) * 4 * block, (version, above)
    return out


# --------------------------------------------------------------------------
# summaries over the slide resamples
# --------------------------------------------------------------------------


class Slides:
    """Sums per slide of the target, and ratios of sums with their resample intervals."""

    def __init__(self, W: NDArray, row: NDArray, level: float) -> None:
        self.W, self.row, self.level = W, row, level
        self.n = np.bincount(row, minlength=W.shape[1]).astype(np.float64)

    def sums(self, values: NDArray) -> NDArray:
        v = np.asarray(values, np.float64).reshape(len(self.row), -1)
        out = np.zeros((self.W.shape[1], v.shape[1]))
        np.add.at(out, self.row, v)
        return out

    def ratio(self, num: NDArray, den: NDArray) -> tuple[NDArray, NDArray]:
        """Σ num / Σ den per column: the estimate and its replicates."""
        with np.errstate(invalid="ignore", divide="ignore"):
            return num.sum(0) / den.sum(0), (self.W @ num) / (self.W @ den)

    def mean(self, values: NDArray) -> tuple[NDArray, NDArray]:
        return self.ratio(self.sums(values), self.n[:, None])

    def interval(self, reps: NDArray) -> tuple[float, float]:
        return percentile_interval(reps, self.level)


def with_interval(row: dict, name: str, point: float, reps: NDArray, s: Slides) -> None:
    row[name] = float(point)
    row[f"{name}_lo"], row[f"{name}_hi"] = s.interval(reps)


def set_mask(t: pd.DataFrame, target: str, condition: str, R: float) -> NDArray:
    return (
        (t["target"] == target) & (t["condition"] == condition) & (t["R_um"] == R)
    ).to_numpy()


def set_table(
    config: DictConfig,
    t: pd.DataFrame,
    d: dict,
    W: NDArray,
    info: dict,
    thresholds: dict[str, float],
) -> list[dict]:
    """Per kept set: recall of the model and of the reconstructed logit, and the fidelity."""
    rows = []
    for c in config.th.probe.sets:
        sel = np.flatnonzero(
            set_mask(t, str(c.target), str(c.condition), float(c.R_um))
        )
        s = Slides(W, t["row"].to_numpy()[sel], float(config.rf.ci_level))
        z, z_hat = d["z"][sel], d["z_hat"][sel]
        r = {
            **info,
            "target": SET_NAMES[str(c.target)],
            "condition": str(c.condition),
            "R_um": float(c.R_um),
            "units": int(t["unit"].iloc[sel].nunique()),
            "slides": int((s.n > 0).sum()),
            "nuclei": len(sel),
        }
        hits = {"recall_model": z >= thresholds["model"]}
        hits["recall_reconstructed_at_model_threshold"] = z_hat >= thresholds["model"]
        if "own" in thresholds:
            hits["recall_reconstructed"] = z_hat >= thresholds["own"]
        for name, hit in hits.items():
            point, reps = s.mean(hit)
            with_interval(r, name, point[0], reps[:, 0], s)
        flips = hits["recall_model"] != hits.get(
            "recall_reconstructed", hits["recall_reconstructed_at_model_threshold"]
        )
        r |= {
            "threshold_model": thresholds["model"],
            "threshold_reconstructed": thresholds.get("own", np.nan),
            "mean_logit": float(z.mean()),
            "mean_reconstructed_logit": float(z_hat.mean()),
            "mean_residual": float((z - z_hat).mean()),
            "rmse_logit": float(np.sqrt(((z - z_hat) ** 2).mean())),
            "correlation_logit": float(np.corrcoef(z, z_hat)[0, 1]),
            "flip_rate": float(flips.mean()),
            "relative_reconstruction_error": float(
                np.sqrt(d["sq_error"][sel].sum() / d["sq_energy"][sel].sum())
            ),
        }
        rows.append(r)
    return rows


def paired_rows(t: pd.DataFrame, c: DictConfig) -> tuple[NDArray, NDArray]:
    """Rows of the same target nuclei in conditions a and b of a contrast."""
    out = []
    for cond, R in (c.a, c.b):
        sel = np.flatnonzero(set_mask(t, str(c.target), str(cond), float(R)))
        key = t.iloc[sel][["unit", "gid"]]
        assert not key.duplicated().any()
        out.append(sel[np.lexsort((key["gid"], key["unit"]))])
    a, b = out
    for col in ("unit", "gid", "row"):
        assert np.array_equal(t[col].to_numpy()[a], t[col].to_numpy()[b]), col
    return a, b


def contrast_tables(
    config: DictConfig, t: pd.DataFrame, d: dict, part: dict, W: NDArray, info: dict
) -> tuple[list[dict], list[dict]]:
    """Decomposition of the paired mean logit difference, by term and by single latent."""
    by_term, by_latent = [], []
    for c in config.tc.contrasts:
        a, b = paired_rows(t, c)
        s = Slides(W, t["row"].to_numpy()[a], float(config.rf.ci_level))
        head = {
            **info,
            "contrast": str(c.name),
            "kind": str(c.kind),
            "target": SET_NAMES[str(c.target)],
            "a": f"{c.a[0]} {float(c.a[1]):g}",
            "b": f"{c.b[0]} {float(c.b[1]):g}",
            "units": int(t["unit"].iloc[a].nunique()),
            "nuclei": len(a),
        }
        dz = s.sums(d["z"][a] - d["z"][b])
        dterms = s.sums(d["terms"][a] - d["terms"][b])
        assert float(np.abs(dterms.sum(1) - dz[:, 0]).max()) < 1e-6
        names = [*part["terms"], RECONSTRUCTED, "logit"]
        values = np.column_stack([dterms, dterms[:, :-1].sum(1), dz[:, 0]])
        mean, mean_reps = s.ratio(values, s.n[:, None])
        share, share_reps = s.ratio(values, dz)
        ka, kb = d["kappa"][a], d["kappa"][b]
        rel, rel_reps = s.ratio(s.sums(ka), s.sums(kb))

        def activity(
            r: dict, j: int, ka=ka, kb=kb, rel=rel, reps=rel_reps, s=s
        ) -> None:
            """Activity of latent j in a and b: share of active nuclei, mean and its ratio."""
            r["active_share_a"] = float((ka[:, j] > 0).mean())
            r["active_share_b"] = float((kb[:, j] > 0).mean())
            r["mean_activation_a"] = float(ka[:, j].mean())
            r["mean_activation_b"] = float(kb[:, j].mean())
            with_interval(
                r, "relative_activation_change", rel[j] - 1, reps[:, j] - 1, s
            )

        for k, name in enumerate(names):
            r = {**head, "term": name}
            with_interval(r, "mean_difference", mean[k], mean_reps[:, k], s)
            with_interval(r, "share_of_logit_difference", share[k], share_reps[:, k], s)
            if k < len(part["cols"]):
                activity(r, part["cols"][k])
            by_term.append(r)
        dphi = s.sums(d["phi"][a] - d["phi"][b])
        mean, mean_reps = s.ratio(dphi, s.n[:, None])
        share, share_reps = s.ratio(dphi, dz)
        for j in range(dphi.shape[1]):
            label = part["letters"][j]
            r = {
                **head,
                "concept": label,
                "stable_or_matched": label in part["known"],
                "weak_partner_of": part["partner_of"].get(j, ""),
                "logit_weight": float(part["wu"][j]),
            }
            with_interval(r, "mean_difference", mean[j], mean_reps[:, j], s)
            with_interval(r, "share_of_logit_difference", share[j], share_reps[:, j], s)
            activity(r, j)
            by_latent.append(r)
    return by_term, by_latent


def level_table(
    config: DictConfig, t: pd.DataFrame, d: dict, part: dict, W: NDArray, info: dict
) -> list[dict]:
    """Per kept set and latent: share of active nuclei, mean activation and contribution."""
    rows = []
    for c in config.th.probe.sets:
        sel = np.flatnonzero(
            set_mask(t, str(c.target), str(c.condition), float(c.R_um))
        )
        s = Slides(W, t["row"].to_numpy()[sel], float(config.rf.ci_level))
        kappa = d["kappa"][sel]
        active, active_reps = s.mean(kappa > 0)
        contribution, contribution_reps = s.mean(d["phi"][sel])
        for j in range(kappa.shape[1]):
            r = {
                **info,
                "target": SET_NAMES[str(c.target)],
                "condition": str(c.condition),
                "R_um": float(c.R_um),
                "concept": part["letters"][j],
                "stable_or_matched": part["letters"][j] in part["known"],
                "logit_weight": float(part["wu"][j]),
                "mean_activation": float(kappa[:, j].mean()),
            }
            with_interval(r, "active_share", active[j], active_reps[:, j], s)
            with_interval(
                r, "mean_contribution", contribution[j], contribution_reps[:, j], s
            )
            rows.append(r)
    return rows


# --------------------------------------------------------------------------
# criteria fixed before the results
# --------------------------------------------------------------------------


def criteria(config: DictConfig, sets: pd.DataFrame, con: pd.DataFrame) -> dict:
    """The stated criteria on the main contrast and its control, per model and version."""
    cr, robust = config.tc.criteria, list(config.tc.robust)
    main = next(c for c in config.tc.contrasts if c.kind == "main")
    control = next(c for c in config.tc.contrasts if c.kind == "control")
    out = {}
    for (model, version), g in con.groupby(["model", "version"], sort=False):
        m = g[g["kind"] == "main"].set_index("term")
        k = g[g["kind"] == "control"].set_index("term")
        st = sets[(sets["model"] == model) & (sets["version"] == version)]
        st = st[st["target"] == SET_NAMES[str(main.target)]].set_index(
            ["condition", "R_um"]
        )
        hi, lo = (str(main.b[0]), float(main.b[1])), (str(main.a[0]), float(main.a[1]))
        col = (
            "recall_reconstructed"
            if st["recall_reconstructed"].notna().all()
            else "recall_reconstructed_at_model_threshold"
        )
        drop_model = float(st.loc[hi, "recall_model"] - st.loc[lo, "recall_model"])
        drop_rec = float(st.loc[hi, col] - st.loc[lo, col])
        share_rec = float(m.loc[RECONSTRUCTED, "share_of_logit_difference"])
        share_robust = float(m.loc[robust, "share_of_logit_difference"].sum())
        ratio = {
            c: float(
                abs(k.loc[c, "mean_difference"]) / abs(m.loc[c, "mean_difference"])
            )
            for c in robust
        }
        out[f"{model} ({version})"] = {
            "main_contrast": str(main.name),
            "control_contrast": str(control.name),
            "logit_difference": float(m.loc["logit", "mean_difference"]),
            "share_reconstructed": share_rec,
            "recall_drop_model": drop_model,
            "recall_drop_reconstructed": drop_rec,
            "recall_column": col,
            "reproduced": bool(
                share_rec >= float(cr.reproduced_min_share)
                and abs(drop_rec - drop_model) <= float(cr.reproduced_max_recall_gap)
            ),
            "share_robust": share_robust,
            "robust_carry_it": bool(share_robust >= float(cr.robust_min_share)),
            "control_to_main_ratio": ratio,
            "control_flat": bool(max(ratio.values()) <= float(cr.control_max_ratio)),
        }
    return out


# --------------------------------------------------------------------------
# summary
# --------------------------------------------------------------------------


def md_table(frame: pd.DataFrame) -> str:
    cells = [list(map(str, frame.columns)), *frame.astype(str).to_numpy().tolist()]
    lines = ["| " + " | ".join(row) + " |" for row in cells]
    return "\n".join([lines[0], "|" + " --- |" * frame.shape[1], *lines[1:]])


def ci(row: pd.Series, name: str, digits: int = 3, scale: float = 1.0) -> str:
    v, lo, hi = (scale * float(row[k]) for k in (name, f"{name}_lo", f"{name}_hi"))
    sign = "" if scale != 1.0 else "+"  # shares in per cent are unsigned
    return f"{v:{sign}.{digits}f} [{lo:{sign}.{digits}f}, {hi:{sign}.{digits}f}]"


def contrast_name(c: DictConfig) -> str:
    return f"{c.a[0]} {float(c.a[1]):g} - {c.b[0]} {float(c.b[1]):g}"


def summary_head(config: DictConfig, sets: pd.DataFrame, checks: dict) -> list[str]:
    tc, stored = config.tc, checks["stored_codes"]
    head = checks["max_abs_head_on_stored_h_vs_stored_logit"]
    recall = checks["recall_seed_mean_stored_logits"]
    criteria_text = "; ".join(
        f"{k} = {v}" for k, v in OmegaConf.to_container(tc.criteria).items()
    )
    conditions = (
        "Conditions: T2 = tumour piece with benign-epithelium donor tissue, S2 = tumour piece "
        "with carcinoma donor tissue (the test of the operation), T1 = small focus with "
        "carcinoma donor tissue, S1 = small focus with benign-epithelium donor tissue, "
        "none = unmodified crop; the number is the radius of the replaced tissue in um. "
        "Differences are paired on the same target nuclei; `share` is the part of the paired "
        "mean logit difference; `active` is the share of nuclei with a positive activation. "
        "Versions: refit = NNLS-refitted magnitudes on the encoder's support, l1 = the "
        "encoder's magnitudes."
    )
    return [
        "# Concepts on the context transplants (PANDA Radboud test)",
        "",
        " ".join(str(config.metadata.description).split()),
        "",
        f"{conditions} {' '.join(str(tc.version_note).split())}",
        "",
        "## Stated before the results",
        "",
        *[f"- {' '.join(str(x).split())}" for x in tc.predictions],
        f"- Criteria: {criteria_text}",
        "",
        "## Checks",
        "",
        (
            f"- Target nuclei per set: {int(sets['nuclei'].iloc[0]):,}; rows in all sets: "
            f"{checks['target_nuclei_rows']:,}."
        ),
        (
            "- Class head on the stored representations against the stored logits, largest "
            "absolute difference: "
            + ", ".join(f"{k} {v:.1e}" for k, v in head.items())
            + "."
        ),
        (
            "- Recall of the seed-mean stored logits at the mean threshold: "
            + ", ".join(f"{k} {100 * v:.1f} %" for k, v in recall.items())
            + "."
        ),
        (
            "- Codes computed here against the stored test codes of the analysed model on "
            f"{stored['rows']:,} nuclei, largest absolute difference: l1 "
            f"{stored['max_abs_code_diff_l1']:.1e}, refit "
            f"{stored['max_abs_code_diff_refit']:.1e}."
        ),
        "",
    ]


def summary_sets(st: pd.DataFrame) -> list[str]:
    own = bool(st["recall_reconstructed"].notna().all())
    col = "recall_reconstructed" if own else "recall_reconstructed_at_model_threshold"
    rows = [r for _, r in st.iterrows()]
    table = pd.DataFrame(
        {
            "set": [f"{r['target']}, {r['condition']} {r['R_um']:g}" for r in rows],
            "recall, model (%)": [ci(r, "recall_model", 1, 100) for r in rows],
            "recall, concepts (%)": [ci(r, col, 1, 100) for r in rows],
            "RMSE of the logit": [f"{r['rmse_logit']:.2f}" for r in rows],
            "mean residual": [f"{r['mean_residual']:+.2f}" for r in rows],
            "relative reconstruction error": [
                f"{r['relative_reconstruction_error']:.2f}" for r in rows
            ],
        }
    )
    threshold = "its own" if own else "the model's"
    return [
        (
            "Recall of the target nuclei and fidelity of the reconstructed logit per set "
            f"(reconstructed logit thresholded at {threshold} validation Youden threshold):"
        ),
        "",
        md_table(table),
        "",
    ]


def summary_contrasts(g: pd.DataFrame, kinds: dict, first: str, second: str) -> str:
    a, b = (g[g["kind"] == k].set_index("term") for k in (first, second))
    ca, cb = kinds[first], kinds[second]
    rows = [r for _, r in a.iterrows()]
    return md_table(
        pd.DataFrame(
            {
                "term": a.index,
                f"{contrast_name(ca)}: mean difference": [
                    ci(r, "mean_difference") for r in rows
                ],
                "share (%)": [
                    f"{100 * r['share_of_logit_difference']:+.1f}" for r in rows
                ],
                f"active (%), {ca.b[0]} to {ca.a[0]}": [
                    ""
                    if pd.isna(r["active_share_a"])
                    else f"{100 * r['active_share_b']:.1f} to {100 * r['active_share_a']:.1f}"
                    for r in rows
                ],
                f"{contrast_name(cb)}: mean difference": [
                    ci(r, "mean_difference") for _, r in b.loc[a.index].iterrows()
                ],
            }
        )
    )


def summary_levels(lv: pd.DataFrame) -> str:
    """Share of the target nuclei of each set with a stable or matched concept active (%)."""
    lv = lv[lv["stable_or_matched"]].assign(
        set=lambda x: (
            x["target"] + ", " + x["condition"] + " " + x["R_um"].map("{:g}".format)
        )
    )
    wide = lv.pivot(index="set", columns="concept", values="active_share")
    wide = wide.loc[lv["set"].drop_duplicates(), lv["concept"].drop_duplicates()]
    return md_table((100 * wide).map("{:.1f}".format).reset_index())


def summary(
    config: DictConfig,
    sets: pd.DataFrame,
    con: pd.DataFrame,
    levels: pd.DataFrame,
    checks: dict,
) -> str:
    """The tables of the run as markdown (aggregates only)."""
    kinds = {str(c.kind): c for c in config.tc.contrasts}
    lines = summary_head(config, sets, checks)
    for (model, version), g in con.groupby(["model", "version"], sort=False):
        st = sets[(sets["model"] == model) & (sets["version"] == version)]
        lv = levels[(levels["model"] == model) & (levels["version"] == version)]
        lines += [
            f"## Model {model}, {version} magnitudes ({st['role'].iloc[0]})",
            "",
            *summary_sets(st),
            "Share of the target nuclei with the concept active (%):",
            "",
            summary_levels(lv),
            "",
            "Tumour pieces:",
            "",
            summary_contrasts(g, kinds, "main", "control"),
            "",
            "Small foci:",
            "",
            summary_contrasts(g, kinds, "mirror", "mirror benign donor"),
            "",
        ]
    crit = pd.DataFrame(checks["criteria"]).T
    crit["control_to_main_ratio"] = crit["control_to_main_ratio"].map(
        lambda d: ", ".join(f"{k} {v:.3f}" for k, v in d.items())
    )
    for c in ("logit_difference", "share_reconstructed", "share_robust"):
        crit[c] = crit[c].map("{:+.3f}".format)
    for c in ("recall_drop_model", "recall_drop_reconstructed"):
        crit[c] = crit[c].map("{:.3f}".format)
    crit = crit.drop(columns=["main_contrast", "control_contrast", "recall_column"])
    lines += [
        "## Criteria on the main contrast and the test of the operation",
        "",
        md_table(crit.rename_axis("model (version)").reset_index()),
        "",
    ]
    return "\n".join(lines)


# --------------------------------------------------------------------------
# analyze
# --------------------------------------------------------------------------


def stage_analyze(config: DictConfig, out: Path) -> None:
    tc = config.tc
    t, h, names = load_targets(config)
    data, ix = rf.test_data(config)
    W = rf.resample_weights(config, data, ix)
    del data, ix
    model_thresholds = rf.thresholds(config)
    parts = seed_parts(config)
    checks: dict = {
        "target_nuclei_rows": len(t),
        "sets": [
            f"{c.target} {c.condition} {float(c.R_um):g}" for c in config.th.probe.sets
        ],
        "seed_order": {n: p["name"] for n, p in zip(names, parts, strict=True)},
        "max_abs_head_on_stored_h_vs_stored_logit": {},
        "settings": OmegaConf.to_container(tc, resolve=True),
    }
    # the recall of the transplant analysis from the stored logits (seed mean, mean threshold)
    z_mean = t[names].to_numpy(np.float64).mean(1)
    checks["recall_seed_mean_stored_logits"] = {
        f"{c.target} {c.condition} {float(c.R_um):g}": float(
            (
                z_mean[set_mask(t, str(c.target), str(c.condition), float(c.R_um))]
                >= float(np.mean(model_thresholds))
            ).mean()
        )
        for c in config.th.probe.sets
    }

    sets, by_term, by_latent, levels = [], [], [], []
    for m, (name, part) in enumerate(zip(names, parts, strict=True)):
        hm = np.ascontiguousarray(h[:, m])
        analysed = part["role"] == "analysed"
        own = concept_thresholds(config) if analysed else {}
        if analysed:
            checks["stored_codes"] = stored_code_check(config, part)
            checks["thresholds_reconstructed_validation_youden"] = own
        for version in ("refit", "l1"):
            d = decompose(config, part, hm, version)
            diff = float(np.abs(d["z"] - t[name].to_numpy(np.float64)).max())
            checks["max_abs_head_on_stored_h_vs_stored_logit"][part["name"]] = diff
            assert diff <= float(tc.logit_tolerance), (part["name"], diff)
            info = {"model": part["name"], "role": part["role"], "version": version}
            th = {"model": float(model_thresholds[m])}
            if analysed:
                th["own"] = float(own[version])
            sets += set_table(config, t, d, W, info, th)
            a, b = contrast_tables(config, t, d, part, W, info)
            by_term += a
            by_latent += b
            levels += level_table(config, t, d, part, W, info)
            print(f"{part['name']} ({version}): done", flush=True)
    sets, by_term, by_latent, levels = (
        pd.DataFrame(x) for x in (sets, by_term, by_latent, levels)
    )
    sets.to_csv(out / "sets.csv", index=False)
    by_term.to_csv(out / "contrasts.csv", index=False)
    by_latent.to_csv(out / "contrasts_all_concepts.csv", index=False)
    levels.to_csv(out / "concept_levels.csv", index=False)
    checks["criteria"] = criteria(config, sets, by_term)
    (out / "checks.json").write_text(json.dumps(checks, indent=1))
    (out / "summary.md").write_text(summary(config, sets, by_term, levels, checks))

    pd.set_option("display.width", 250)
    print(json.dumps({k: v for k, v in checks.items() if k != "settings"}, indent=1))
    cols = [
        "model",
        "version",
        "target",
        "condition",
        "R_um",
        "nuclei",
        "recall_model",
        "recall_reconstructed_at_model_threshold",
        "recall_reconstructed",
        "rmse_logit",
        "mean_residual",
        "relative_reconstruction_error",
    ]
    print(sets[cols].round(3).to_string())
    show = by_term[by_term["kind"].isin(["main", "control"])]
    print(
        show.pivot_table(
            index=["model", "version", "kind"],
            columns="term",
            values="mean_difference",
            sort=False,
        )
        .round(3)
        .to_string()
    )


@with_cli_args(["+postprocessing=context_paper/transplant_concepts"])
@hydra.main(
    config_path="../../configs", config_name="postprocessing", version_base=None
)
@autolog
def main(config: DictConfig, logger: MLFlowLogger) -> None:
    with results_folder(logger) as out:
        stage_analyze(config, out)
        g = config.gap
        runs = {str(g.model_run), str(g.sae_training_run), str(g.refit_run)}
        runs |= {str(r) for r in config.tc.source_runs}
        check_private(out, run_ids=ct_mod.run_ids(config) | runs)


if __name__ == "__main__":
    main()
