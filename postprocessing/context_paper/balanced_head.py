"""Stratum-balanced refit of the classification head on the stored h (context paper).

Asks whether the final representations h already hold what small foci need and only the head
weighs it wrongly. On the validation sample of the stored h, a logistic head is refitted with
the loss balanced over the strata of class x carcinoma share within 200 µm (benign epithelium
apart from the other benign nuclei), next to refits balanced over the classes, over the share
bins alone and over the epithelium split alone, a small MLP with the stratum weights, and a head
fitted only to separate small-focus nuclei from benign epithelium (the linear ceiling of M2).
Heads are fitted on part of the validation slides, the thresholds come from the other part, and
M1-M5 are computed on every test nucleus. The linear heads are stored (`balanced.heads_dir`);
`balanced.stage=heads` only fits and stores them.

    python -m postprocessing.context_paper.balanced_head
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
from tqdm import tqdm

import postprocessing.context_paper.burden_direction as bd
import postprocessing.context_paper.local_prior_posthoc as lp
import postprocessing.foci_training.small_foci_radboud as w1
from postprocessing.common import results_folder
from postprocessing.privacy import check_private
from postprocessing.stats import youden_threshold


# --------------------------------------------------------------------------
# Strata and weights
# --------------------------------------------------------------------------


def strata(
    y: NDArray, share: NDArray, benign_epi: NDArray, edges: DictConfig
) -> NDArray:
    """Stratum per nucleus: class x share bin, benign epithelium apart from other benign.

    A nucleus without neighbours within the radius counts as share 0.
    """
    s = np.nan_to_num(share, nan=0.0)
    carc = np.digitize(s, list(edges.carcinoma))
    ben = np.digitize(s, list(edges.benign))
    n_b = len(edges.benign) + 1
    return np.where(y == 1, 2 * n_b + carc, ben + n_b * benign_epi.astype(int))


def balanced_weights(y: NDArray, group: NDArray) -> NDArray:
    """Weights summing to 1: classes equal, and the groups equal inside each class."""
    w = np.zeros(len(y))
    for c in (0, 1):
        ids, inverse, counts = np.unique(
            group[y == c], return_inverse=True, return_counts=True
        )
        w[y == c] = 1.0 / (2 * len(ids) * counts[inverse])
    return w


# --------------------------------------------------------------------------
# Heads
# --------------------------------------------------------------------------


def weighted_bce(z: torch.Tensor, y: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    loss = torch.nn.functional.binary_cross_entropy_with_logits(z, y, reduction="none")
    return (loss * w).sum() / w.sum()


def fit_linear(x: torch.Tensor, y: torch.Tensor, w: torch.Tensor, l2: float) -> tuple:
    """Weighted logistic regression on standardised inputs (L-BFGS, L2 on the weights)."""
    beta = torch.zeros(x.shape[1], dtype=x.dtype, device=x.device, requires_grad=True)
    bias = torch.zeros(1, dtype=x.dtype, device=x.device, requires_grad=True)
    opt = torch.optim.LBFGS(
        [beta, bias], max_iter=300, tolerance_grad=1e-8, line_search_fn="strong_wolfe"
    )

    def closure() -> torch.Tensor:
        opt.zero_grad()
        loss = weighted_bce(x @ beta + bias, y, w) + l2 * (beta**2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return beta.detach(), bias.detach()


def choose_linear(fit: dict, held: dict, w_key: str, l2s: list) -> dict:
    """The L2 penalty with the lowest weighted loss on the held-out validation slides."""
    best = None
    for l2 in l2s:
        beta, bias = fit_linear(fit["x"], fit["y"], fit[w_key], l2)
        loss = float(weighted_bce(held["x"] @ beta + bias, held["y"], held[w_key]))
        if best is None or loss < best["held_loss"]:
            best = {"beta": beta, "bias": bias, "l2": l2, "held_loss": loss}
    return best


def fit_mlp(fit: dict, held: dict, w_key: str, cfg: DictConfig, seed: int) -> dict:
    """One hidden layer; the epoch with the lowest weighted loss on the held-out slides."""
    torch.manual_seed(seed)
    x, y, w = fit["x"].float(), fit["y"].float(), fit[w_key].float()
    net = torch.nn.Sequential(
        torch.nn.Linear(x.shape[1], int(cfg.hidden)),
        torch.nn.GELU(),
        torch.nn.Linear(int(cfg.hidden), 1),
    ).to(x.device)
    opt = torch.optim.AdamW(
        net.parameters(), lr=float(cfg.lr), weight_decay=float(cfg.weight_decay)
    )
    scale = w.mean()
    best = None
    for epoch in range(int(cfg.epochs)):
        net.train()
        perm = torch.randperm(len(x), device=x.device)
        for lo in range(0, len(x), int(cfg.batch)):
            sel = perm[lo : lo + int(cfg.batch)]
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                net(x[sel]).squeeze(1), y[sel], weight=w[sel] / scale
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            z = mlp_logits(net, held["x"], int(cfg.batch) * 16)
            held_loss = float(weighted_bce(z, held["y"], held[w_key]))
        if best is None or held_loss < best["held_loss"]:
            state = {k: v.clone() for k, v in net.state_dict().items()}
            best = {"state": state, "epoch": epoch, "held_loss": held_loss}
    net.load_state_dict(best["state"])
    return {"net": net.eval(), "epoch": best["epoch"], "held_loss": best["held_loss"]}


def mlp_logits(net: torch.nn.Module, x: torch.Tensor, chunk: int) -> torch.Tensor:
    return torch.cat(
        [net(x[lo : lo + chunk].float()).squeeze(1) for lo in range(0, len(x), chunk)]
    ).to(x.dtype)


# --------------------------------------------------------------------------
# Per model
# --------------------------------------------------------------------------


def part(x: torch.Tensor, mask: NDArray, arrays: dict, device: str) -> dict:
    out = {"x": x[torch.as_tensor(mask, device=device)]}
    for k, v in arrays.items():
        out[k] = torch.as_tensor(v[mask], device=device, dtype=x.dtype)
    return out


def all_logits(h: NDArray, heads: dict, norm: tuple, device: str, chunk: int) -> dict:
    """Logits of every head for the stored h (standardised with the fit part's mean and SD)."""
    out = {name: np.empty(len(h), np.float32) for name in heads}
    mu, sd = norm
    for lo in tqdm(range(0, len(h), chunk), desc="logits", leave=False):
        raw = torch.as_tensor(np.asarray(h[lo : lo + chunk]), device=device).double()
        x = (raw - mu) / sd
        for name, hd in heads.items():
            if "net" in hd:
                with torch.no_grad():
                    z = mlp_logits(hd["net"], x, chunk)
            else:
                z = (raw if hd.get("raw") else x) @ hd["beta"] + hd["bias"]
            out[name][lo : lo + chunk] = z.float().cpu().numpy()
    return out


def heads_path(config: DictConfig, eval_run: str) -> Path:
    return Path(config.balanced.heads_dir) / f"{eval_run}.npz"


def save_heads(config: DictConfig, eval_run: str, f: dict) -> None:
    """The linear heads as weight and bias on the raw h, with their validation thresholds."""
    mu, sd = f["norm"]
    names = [n for n, hd in f["heads"].items() if "net" not in hd]
    weight, bias = [], []
    for n in names:
        hd = f["heads"][n]
        w = hd["beta"] if hd.get("raw") else hd["beta"] / sd
        b = hd["bias"] if hd.get("raw") else hd["bias"] - (mu * w).sum()
        weight.append(w.cpu().numpy())
        bias.append(float(b))
    path = heads_path(config, eval_run)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        names=np.array(names),
        weight=np.stack(weight),
        bias=np.array(bias),
        **{
            k: np.array([f["thresholds"][n][k] for n in names])
            for k in ("youden", "m1", "all_benign")
        },
    )


def fit_heads(config: DictConfig, model: DictConfig, val: dict) -> dict:
    """The heads fitted on the fit part of the validation slides, with their thresholds."""
    cfg = config.balanced
    device = str(config.burden.device)
    vrows = pd.read_parquet(
        Path(config.probes_dir) / "sample_validation.parquet", columns=["slide", "key"]
    )
    vi = bd.row_index(config, val["data"], "validation", vrows)
    hv = np.load(bd.h_path(config, model.eval_run, "validation"), mmap_mode="r")
    assert len(hv) == len(vi), "h rows"
    yv = val["data"]["y"][vi]
    gv = {k: v[vi] for k, v in val["g"].items()}
    slide_v = val["data"]["slide"][vi]

    # validation slides: fit part and threshold part
    slides = np.unique(slide_v)
    rng = np.random.default_rng(int(cfg.split_seed))
    held_slides = rng.permutation(slides)[: round(len(slides) * float(cfg.held_share))]
    held_m = np.isin(slide_v, held_slides)
    fit_m = ~held_m

    stratum = strata(yv, gv["share"], gv["benign_epi"], cfg.share_edges)
    grouping = {
        "w_class": np.zeros(len(yv), int),
        "w_epi": np.where(yv == 1, 2, gv["benign_epi"].astype(int)),  # no share bins
        "w_share": strata(yv, gv["share"], np.zeros(len(yv), bool), cfg.share_edges),
        "w_strata": stratum,
    }
    weights = {k: np.zeros(len(yv)) for k in (*grouping, "w_focus")}
    for m in (fit_m, held_m):  # balanced inside each part
        for k, group in grouping.items():
            weights[k][m] = balanced_weights(yv[m], group[m])
        # the ceiling head sees small-focus nuclei against benign epithelium only
        for grp in (gv["small"], gv["benign_epi"]):
            weights["w_focus"][m & grp] = 0.5 / max(int((m & grp).sum()), 1)
    tempers = [float(t) for t in cfg.temper]
    for kind in ("share", "strata"):  # geometric mix with the class weights, 0 = class
        for t in tempers:
            weights[f"w_{kind}_{t:g}"] = (
                weights["w_class"] ** (1 - t) * weights[f"w_{kind}"] ** t
            )

    xv = torch.as_tensor(np.asarray(hv), device=device).double()
    in_fit = torch.as_tensor(fit_m, device=device)
    mu, sd = xv[in_fit].mean(0), xv[in_fit].std(0).clamp_min(1e-8)
    xs = (xv - mu) / sd
    arrays = {"y": yv.astype(np.float64), **weights}
    fit, held = part(xs, fit_m, arrays, device), part(xs, held_m, arrays, device)

    w0, b0 = bd.head(config, model.eval_run)
    l2s = [float(a) for a in cfg.l2]
    heads = {
        "original": {
            "beta": torch.as_tensor(w0, device=device),
            "bias": torch.as_tensor(b0, device=device),
            "raw": True,
        },
        "linear_class": choose_linear(fit, held, "w_class", l2s),
        "linear_epithelium": choose_linear(fit, held, "w_epi", l2s),
    }
    for kind in ("share", "strata"):
        for t in tempers:
            key = f"w_{kind}_{t:g}"
            heads[f"linear_{kind}_{t:g}"] = choose_linear(fit, held, key, l2s)
        heads[f"linear_{kind}"] = choose_linear(fit, held, f"w_{kind}", l2s)
    heads |= {
        "linear_small_vs_benign_epi": choose_linear(fit, held, "w_focus", l2s),
        "mlp_strata": fit_mlp(fit, held, "w_strata", cfg.mlp, int(cfg.split_seed)),
    }
    fits = [
        {
            "head": name,
            "l2": hd.get("l2"),
            "epoch": hd.get("epoch"),
            "held_loss": hd.get("held_loss"),
        }
        for name, hd in heads.items()
    ]
    del xv, xs, fit, held
    torch.cuda.empty_cache()

    zval = all_logits(hv, heads, (mu, sd), device, int(config.burden.chunk))

    # thresholds on the held-out validation slides; M1 at the original head's FPR there
    be_h = gv["benign_epi"] & held_m
    t0, _ = youden_threshold(yv[held_m], zval["original"][held_m])
    target = float((zval["original"][be_h] >= t0).mean())
    ben_h = (yv == 0) & held_m
    target_all = float((zval["original"][ben_h] >= t0).mean())  # over all benign nuclei
    thresholds = {
        name: {
            "youden": float(youden_threshold(yv[held_m], z[held_m])[0]),
            "m1": float(lp.threshold_at_fpr(z[be_h], target)),
            "all_benign": float(lp.threshold_at_fpr(z[ben_h], target_all)),
        }
        for name, z in zval.items()
    }
    counts = {
        "fit_nuclei": int(fit_m.sum()),
        "held_nuclei": int(held_m.sum()),
        "fit_small_focus_nuclei": int((gv["small"] & fit_m).sum()),
        "held_small_focus_nuclei": int((gv["small"] & held_m).sum()),
        "fit_benign_epithelium": int((gv["benign_epi"] & fit_m).sum()),
        "strata": len(np.unique(stratum)),
        "m1_target_fpr": target,
        "benign_target_fpr": target_all,
    }
    out = {
        "heads": heads,
        "norm": (mu, sd),
        "fits": fits,
        "thresholds": thresholds,
        "counts": counts,
    }
    save_heads(config, str(model.eval_run), out)
    return out


def run_model(config: DictConfig, model: DictConfig, val: dict, test: dict) -> dict:
    cfg = config.balanced
    f = fit_heads(config, model, val)
    heads, th = f["heads"], f["thresholds"]
    trows = pd.read_parquet(
        Path(config.probes_dir) / "outputs" / f"{model.eval_run}_test_all.parquet",
        columns=["slide", "key"],
    )
    ti = bd.row_index(config, test["data"], "test", trows)
    assert np.array_equal(np.sort(ti), np.arange(len(test["data"]["y"]))), (
        "test rows: every nucleus once"
    )
    order = np.argsort(ti)
    ht = np.load(bd.h_path(config, model.eval_run, "test_all"), mmap_mode="r")
    assert len(ht) == len(ti), "h rows"
    ztest = all_logits(
        ht, heads, f["norm"], str(config.burden.device), int(config.burden.chunk)
    )

    yt, gt = test["data"]["y"], test["g"]
    small_t, be_t = gt["small"], gt["benign_epi"]
    share_t = np.nan_to_num(gt["share"], nan=0.0)
    stratum_t = strata(yt, gt["share"], be_t, cfg.share_edges)
    iso = np.digitize(share_t, list(cfg.small_share_edges))
    rows, by_share, by_stratum = [], [], []
    for name in heads:
        t_y, t_m1, t_all = (th[name][k] for k in ("youden", "m1", "all_benign"))
        z = ztest[name][order]
        hit, hit_all = z >= t_m1, z >= t_all
        other_c, other_b = (yt == 1) & ~small_t, (yt == 0) & ~be_t
        rows.append(
            {
                "head": name,
                **lp.metrics(z, test["data"], gt, t_m1, t_y),
                "sens_other_carcinoma_at_m1": float(hit[other_c].mean()),
                "benign_epi_fpr_at_m1": float(hit[be_t].mean()),
                "other_benign_fpr_at_m1": float(hit[other_b].mean()),
                # the threshold matched on all benign nuclei instead of benign epithelium
                "sens_small_at_benign": float(hit_all[small_t].mean()),
                "sens_other_carcinoma_at_benign": float(hit_all[other_c].mean()),
                "benign_fpr_at_benign": float(hit_all[yt == 0].mean()),
                "auroc_small_vs_all_benign": lp.auroc(z[small_t], z[yt == 0]),
                "auroc_carcinoma_vs_benign": lp.auroc(z[yt == 1], z[yt == 0]),
            }
        )
        for b in range(len(cfg.small_share_edges) + 1):
            sel = small_t & (iso == b)
            by_share.append(
                {
                    "head": name,
                    "share_bin": b,
                    "nuclei": int(sel.sum()),
                    "auroc_vs_benign_epi": lp.auroc(z[sel], z[be_t]),
                    "auroc_vs_all_benign": lp.auroc(z[sel], z[yt == 0]),
                    "sensitivity_at_m1": float(hit[sel].mean()),
                    "sensitivity_at_benign": float(hit_all[sel].mean()),
                }
            )
        for st in np.unique(stratum_t):
            sel = stratum_t == st
            by_stratum.append(
                {
                    "head": name,
                    "stratum": int(st),
                    "nuclei": int(sel.sum()),
                    "rate_at_m1": float(hit[sel].mean()),
                    "rate_at_benign": float(hit_all[sel].mean()),
                    "rate_at_youden": float((z[sel] >= t_y).mean()),
                }
            )
    return {
        "metrics": pd.DataFrame(rows),
        "fits": pd.DataFrame(f["fits"]),
        "small_by_share": pd.DataFrame(by_share),
        "by_stratum": pd.DataFrame(by_stratum),
        "counts": f["counts"],
    }


def cached_model(
    config: DictConfig, model: DictConfig, val: dict, test: dict
) -> dict | None:
    """`run_model`, kept on disk per model; None while the model's h is not stored."""
    path = Path(config.balanced.cache_dir) / f"{model.eval_run}.json"
    tables = ("metrics", "fits", "small_by_share", "by_stratum")
    if path.exists():
        res = json.loads(path.read_text())
        return {**res, **{t: pd.DataFrame(res[t]) for t in tables}}
    stored = [
        bd.h_path(config, model.eval_run, o).with_suffix(s)
        for o in ("validation", "test_all")
        for s in (".npy", ".json")
    ]
    if not all(f.exists() for f in stored):
        print("  h not stored yet, skipped", flush=True)
        return None
    res = run_model(config, model, val, test)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {**res, **{t: res[t].to_dict(orient="records") for t in tables}}, indent=1
        )
    )
    return res


def summarize(mets: pd.DataFrame) -> pd.DataFrame:
    """Per configuration and head: seed mean and SD, and the mean difference to the original."""
    cols = [c for c in mets.columns if c not in ("configuration", "seed", "head")]
    keys = ["configuration", "head"]
    base = mets[mets["head"] == "original"].set_index(["configuration", "seed"])[cols]
    at = pd.MultiIndex.from_frame(mets[["configuration", "seed"]])
    delta = mets[keys].copy()
    delta[cols] = mets[cols].to_numpy() - base.reindex(at).to_numpy()
    stats = mets.groupby(keys)[cols].agg(["mean", "std"])
    stats.columns = ["_".join(c) for c in stats.columns]
    return stats.join(
        delta.groupby(keys)[cols].mean().add_prefix("delta_")
    ).reset_index()


def baselines(config: DictConfig, test: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Small foci against benign epithelium from one number per nucleus, and the groups' shares.

    The numbers are the 200 µm neighbour sums of P1: the count of other nuclei, their label
    share, and the mean predicted probability of the proposed model's seeds, next to its logit.
    """
    data, g = test["data"], test["g"]
    prior = lp.read_prior(config, data)
    count = prior["count"].astype(np.float64)
    share = np.nan_to_num(g["share"], nan=0.0)
    scores = {"nuclei_within_radius": count, "label_share": share}
    for seed, z in enumerate(w1.existing_scores(config, "main", data)):
        scores[f"model_logit_seed{seed + 1}"] = z.astype(np.float64)
        with np.errstate(invalid="ignore", divide="ignore"):
            mean_p = np.where(count > 0, prior["sum_p"][:, seed] / count, 0.0)
        scores[f"model_neighbour_mean_seed{seed + 1}"] = mean_p
    small, be, y = g["small"], g["benign_epi"], data["y"]
    rows = [
        {
            "score": name,
            "M2": lp.auroc(z[small], z[be]),
            "M2_within": lp.within_slide_auroc(z, data, g),
        }
        for name, z in scores.items()
    ]
    groups = {
        "small_focus": small,
        "other_carcinoma": (y == 1) & ~small,
        "benign_epithelium": be,
        "other_benign": (y == 0) & ~be,
    }
    desc = []
    for name, m in groups.items():
        qs, qc = (
            np.quantile(share[m], [0.25, 0.5, 0.75]),
            np.quantile(count[m], [0.25, 0.5, 0.75]),
        )
        desc.append(
            {
                "group": name,
                "nuclei": int(m.sum()),
                "share_q25": qs[0],
                "share_median": qs[1],
                "share_q75": qs[2],
                "share_zero": float((share[m] == 0).mean()),
                "share_below_0.1": float((share[m] < 0.1).mean()),
                "count_q25": qc[0],
                "count_median": qc[1],
                "count_q75": qc[2],
            }
        )
    return pd.DataFrame(rows), pd.DataFrame(desc)


def stage_analyze(config: DictConfig, out: Path) -> None:
    val = bd.split_inputs(config, "validation")
    test = bd.split_inputs(config, "test")
    names = ("metrics", "fits", "small_by_share", "by_stratum")
    parts: dict = {n: [] for n in names}
    counts = []
    for model in config.balanced.models:
        tag = {"configuration": model.configuration, "seed": int(model.seed)}
        print(f"== {model.configuration} {model.seed}", flush=True)
        res = cached_model(config, model, val, test)
        if res is None:
            continue
        for n in names:
            parts[n].append(res[n].assign(**tag))
        counts.append({**tag, **res["counts"]})
    t = {n: pd.concat(parts[n], ignore_index=True) for n in names}
    mets = t["metrics"]
    mets.to_csv(out / "head_metrics_per_seed.csv", index=False)
    t["fits"].to_csv(out / "head_fits.csv", index=False)
    pd.DataFrame(counts).to_csv(out / "counts.csv", index=False)
    summary = summarize(mets)
    summary.to_csv(out / "head_summary.csv", index=False)
    for n, keys in (
        ("small_by_share", ["configuration", "head", "share_bin"]),
        ("by_stratum", ["configuration", "head", "stratum"]),
    ):
        t[n].to_csv(out / f"{n}_per_seed.csv", index=False)
        t[n].groupby(keys).mean(numeric_only=True).drop(
            columns="seed"
        ).reset_index().to_csv(out / f"{n}.csv", index=False)
    (out / "settings.json").write_text(
        json.dumps(
            {
                "balanced": OmegaConf.to_container(config.balanced, resolve=True),
                "prior_radius_um": float(config.prior.radius_um),
                "thresholds": "held-out validation slides: Youden over all; M1 at the original head's benign-epithelium FPR; 'at_benign' at its FPR over all benign nuclei",
                "heads": "class = classes balanced; epithelium = class x benign epithelium; share = class x share bin; strata = both; strata_t = tempered; small_vs_benign_epi = the ceiling of M2",
                "strata": "class x share bin (other nuclei within the radius), benign epithelium apart; classes equal, strata equal inside a class; stratum id = benign: share bin + bins x epithelium, carcinoma: 2 x bins + share bin",
                "temper": "share_t and strata_t: weights = class-balanced^(1-t) x balanced^t",
            },
            indent=1,
        )
    )
    scores, groups = baselines(config, test)
    scores.to_csv(out / "single_number_baselines.csv", index=False)
    groups.to_csv(out / "group_shares.csv", index=False)
    pd.set_option("display.width", 250)
    print(scores.round(4).to_string())
    print(groups.round(4).to_string())
    print(pd.DataFrame(counts).to_string())
    print(summary.round(4).to_string())


def stage_heads(config: DictConfig, out: Path) -> None:
    """Fits and stores the heads of the models that have none; the tables are not redone."""
    val = bd.split_inputs(config, "validation")
    rows = []
    for model in config.balanced.models:
        tag = {"configuration": model.configuration, "seed": int(model.seed)}
        print(f"== {model.configuration} {model.seed}", flush=True)
        if not heads_path(config, model.eval_run).exists():
            f = fit_heads(config, model, val)
            cached = Path(config.balanced.cache_dir) / f"{model.eval_run}.json"
            if cached.exists():  # the same fit as the one behind the stored tables
                old = pd.DataFrame(json.loads(cached.read_text())["fits"])
                new = pd.DataFrame(f["fits"])
                assert list(old["head"]) == list(new["head"])
                diff = float((old["held_loss"] - new["held_loss"]).abs().max())
                assert diff < 1e-6, f"refit differs from the stored fit: {diff}"
        with np.load(heads_path(config, model.eval_run)) as z:
            w = z["weight"]
            w0 = w[list(z["names"]).index("original")]
            for i, name in enumerate(z["names"]):
                rows.append(
                    {
                        **tag,
                        "head": str(name),
                        "cosine_with_original": float(
                            w[i] @ w0 / np.linalg.norm(w[i]) / np.linalg.norm(w0)
                        ),
                        "weight_norm": float(np.linalg.norm(w[i])),
                        **{
                            f"threshold_{k}": float(z[k][i])
                            for k in ("youden", "m1", "all_benign")
                        },
                    }
                )
    heads = pd.DataFrame(rows)
    heads.to_csv(out / "heads.csv", index=False)
    print(
        heads.groupby(["configuration", "head"], sort=False)
        .mean(numeric_only=True)
        .drop(columns="seed")
        .round(4)
        .to_string()
    )


@with_cli_args(["+postprocessing=context_paper/balanced_head"])
@hydra.main(
    config_path="../../configs", config_name="postprocessing", version_base=None
)
@autolog
def main(config: DictConfig, logger: MLFlowLogger) -> None:
    with results_folder(logger) as out:
        stage = str(config.balanced.stage)
        (out / stage).mkdir()
        {"analyze": stage_analyze, "heads": stage_heads}[stage](config, out / stage)
        check_private(out, run_ids={str(m.eval_run) for m in config.balanced.models})


if __name__ == "__main__":
    main()
