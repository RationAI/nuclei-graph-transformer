"""Burden direction in the final representations h (context paper, analysis A3).

Within each class, a ridge regression from h to the carcinoma share of the other nuclei within
200 µm (fitted on the validation sample of the stored h, R² on test). The burden directions are
then removed one at a time (iterative nullspace projection: refit on the projected h, project
out the new direction), and the edited h of every test nucleus is passed through the model's own
linear head: M1-M5 of the plan after removing 1, 2, 4 and 8 directions, next to as many random
directions. Thresholds come from the validation sample.

    python -m postprocessing.context_paper.burden_direction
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

import postprocessing.context_paper.local_prior_posthoc as lp
import postprocessing.foci_training.small_foci_radboud as w1
from postprocessing.common import results_folder
from postprocessing.privacy import check_private
from postprocessing.stats import youden_threshold


# --------------------------------------------------------------------------
# Inputs
# --------------------------------------------------------------------------


def split_inputs(config: DictConfig, split: str) -> dict:
    data = w1.load_split(config, split)
    ix = w1.eval_index(config, data)
    prior = lp.read_prior(config, data)
    g = lp.groups(data, ix, prior)
    return {"data": data, "ix": ix, "g": g, "count": prior["count"]}


def row_index(
    config: DictConfig, data: dict, split: str, rows: pd.DataFrame
) -> NDArray:
    """Positions in the split (sorted by slide, key) of the stored h rows (probe slide table)."""
    probe_slides = pd.read_parquet(Path(config.probes_dir) / f"slides_{split}.parquet")
    pos = {sid: i for i, sid in enumerate(data["slides"]["slide_id"])}
    to_split = np.array([pos[s] for s in probe_slides["slide_id"]])
    slide = to_split[rows["slide"].to_numpy()]
    starts = np.r_[0, np.cumsum(np.bincount(data["slide"], minlength=len(pos)))]
    out = np.empty(len(rows), np.int64)
    keys = rows["key"].to_numpy()
    for s in np.unique(slide):
        sel = np.flatnonzero(slide == s)
        lo, hi = starts[s], starts[s + 1]
        k = np.searchsorted(data["key"][lo:hi], keys[sel])
        assert (k < hi - lo).all() and np.array_equal(data["key"][lo:hi][k], keys[sel])
        out[sel] = lo + k
    return out


def head(config: DictConfig, eval_run: str) -> tuple[NDArray, float]:
    sd = torch.load(
        Path(config.probes_dir) / "models" / eval_run / "checkpoint.ckpt",
        map_location="cpu",
        weights_only=False,
    )["state_dict"]
    w = sd["net.class_head.weight"].double().numpy().ravel()
    return w, float(sd["net.class_head.bias"].double())


def h_path(config: DictConfig, eval_run: str, output: str) -> Path:
    return Path(config.probes_dir) / "outputs" / f"{eval_run}_{output}_h.npy"


# --------------------------------------------------------------------------
# Ridge and the nullspace projection
# --------------------------------------------------------------------------


def class_centered(x: torch.Tensor, z: torch.Tensor, y: NDArray) -> tuple:
    xc, zc = x.clone(), z.clone()
    for c in (0, 1):
        m = torch.as_tensor(y == c, device=x.device)
        xc[m] -= x[m].mean(0)
        zc[m] -= z[m].mean()
    return xc, zc


def ridge(x: torch.Tensor, z: torch.Tensor, alpha: float) -> torch.Tensor:
    """Ridge weights on centred, standardised-by-n inputs (alpha per nucleus)."""
    n, d = x.shape
    a = x.T @ x / n + alpha * torch.eye(d, device=x.device, dtype=x.dtype)
    return torch.linalg.solve(a, x.T @ z / n)


def r2(z: torch.Tensor, pred: torch.Tensor) -> float:
    return float(1 - ((z - pred) ** 2).sum() / ((z - z.mean()) ** 2).sum())


def choose_alpha(
    x: torch.Tensor, z: torch.Tensor, slide: NDArray, alphas: list
) -> float:
    """Alpha with the best 5-fold R² over folds of whole slides."""
    folds = np.unique(slide) % 5
    fold = folds[np.searchsorted(np.unique(slide), slide)]
    scores = []
    for a in alphas:
        pred = torch.empty_like(z)
        for f in range(5):
            tr = torch.as_tensor(fold != f, device=x.device)
            te = ~tr
            mu_x, mu_z = x[tr].mean(0), z[tr].mean()
            w = ridge(x[tr] - mu_x, z[tr] - mu_z, a)
            pred[te] = (x[te] - mu_x) @ w + mu_z
        scores.append(r2(z, pred))
    return float(alphas[int(np.argmax(scores))])


def directions(
    x: torch.Tensor, z: torch.Tensor, y: NDArray, k: int, alpha: float
) -> torch.Tensor:
    """The k orthonormal burden directions: pooled within-class ridge, project out, refit."""
    xc, zc = class_centered(x, z, y)
    us = []
    for _ in range(k):
        w = ridge(xc, zc, alpha)
        for u in us:  # numerically orthogonal to the removed ones
            w = w - (w @ u) * u
        u = w / w.norm()
        us.append(u)
        xc = xc - (xc @ u)[:, None] * u[None]
    return torch.stack(us, 1)


def random_directions(d: int, k: int, seed: int, device: str) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    q, _ = torch.linalg.qr(torch.randn(d, k, generator=g, dtype=torch.float64))
    return q.to(device)


# --------------------------------------------------------------------------
# Per model
# --------------------------------------------------------------------------


def logits_removed(
    h: NDArray, w: NDArray, b: float, mu: NDArray, bases: dict, device: str, chunk: int
) -> dict[str, NDArray]:
    """Head logits of h with the component along each basis (around mu) removed."""
    out = {name: np.empty(len(h), np.float32) for name in bases}
    wt = torch.as_tensor(w, device=device)
    mut = torch.as_tensor(mu, device=device)
    for lo in tqdm(range(0, len(h), chunk), desc="logits", leave=False):
        x = torch.as_tensor(np.asarray(h[lo : lo + chunk]), device=device).double()
        z0 = x @ wt + b
        for name, u in bases.items():
            shift = ((x - mut) @ u) @ (u.T @ wt) if u.shape[1] else 0.0
            out[name][lo : lo + chunk] = (z0 - shift).float().cpu().numpy()
    return out


def run_model(config: DictConfig, model: DictConfig, val: dict, test: dict) -> dict:
    device = str(config.burden.device)
    probes = Path(config.probes_dir)
    vrows = pd.read_parquet(
        probes / "sample_validation.parquet", columns=["slide", "key"]
    )
    vi = row_index(config, val["data"], "validation", vrows)
    trows = pd.read_parquet(
        probes / "outputs" / f"{model.eval_run}_test_all.parquet",
        columns=["slide", "key"],
    )
    ti = row_index(config, test["data"], "test", trows)
    w, b = head(config, model.eval_run)

    hv = np.load(h_path(config, model.eval_run, "validation"), mmap_mode="r")
    assert len(hv) == len(vi), "validation h rows"
    xv = torch.as_tensor(np.asarray(hv), device=device).double()
    yv, cv = val["data"]["y"][vi], val["count"][vi]
    zv = torch.as_tensor(val["g"]["share"][vi], device=device).double()
    fit = torch.as_tensor(cv > 0, device=device)
    alphas = [float(a) for a in config.burden.alphas]
    yfit, sfit = yv[cv > 0], val["data"]["slide"][vi][cv > 0]

    # within-class ridge, R² on test
    ht = np.load(h_path(config, model.eval_run, "test_all"), mmap_mode="r")
    assert len(ht) == len(ti), "test h rows"
    yt, ct = test["data"]["y"][ti], test["count"][ti]
    rng = np.random.default_rng(int(config.burden.r2_sample_seed))
    r2_rows = []
    for name, c in (("carcinoma", 1), ("benign", 0)):
        m = yfit == c
        x_c, z_c = (
            xv[fit][torch.as_tensor(m, device=device)],
            zv[fit][torch.as_tensor(m, device=device)],
        )
        alpha = choose_alpha(x_c, z_c, sfit[m], alphas)
        mu_x, mu_z = x_c.mean(0), z_c.mean()
        wc = ridge(x_c - mu_x, z_c - mu_z, alpha)
        pool = np.flatnonzero((yt == c) & (ct > 0))
        take = np.sort(
            rng.choice(
                pool, min(len(pool), int(config.burden.r2_test_nuclei)), replace=False
            )
        )
        xt = torch.as_tensor(np.asarray(ht[take]), device=device).double()
        zt = torch.as_tensor(test["g"]["share"][ti][take], device=device).double()
        r2_rows.append(
            {
                "class": name,
                "alpha": alpha,
                "r2_test": r2(zt, (xt - mu_x) @ wc + mu_z),
                "validation_nuclei": int(m.sum()),
                "test_nuclei": len(take),
            }
        )

    # burden directions on the pooled, class-centred validation h
    xc_all, zc_all = class_centered(xv[fit], zv[fit], yfit)
    alpha = choose_alpha(xc_all, zc_all, sfit, alphas)
    k_max = max(int(k) for k in config.burden.erase_k)
    u = directions(xv[fit], zv[fit], yfit, k_max, alpha)
    # R² of the within-class share left after removing k directions (validation, refit)
    left = []
    x_proj = xc_all.clone()
    for k in range(k_max + 1):
        if k:
            x_proj = x_proj - (x_proj @ u[:, k - 1])[:, None] * u[:, k - 1][None]
        wk = ridge(x_proj, zc_all, alpha)
        left.append({"k": k, "r2_within_class_validation": r2(zc_all, x_proj @ wk)})
    bases = {"k0": u[:, :0]}
    for k in config.burden.erase_k:
        bases[f"burden_k{k}"] = u[:, : int(k)]
        bases[f"random_k{k}"] = random_directions(
            u.shape[0], int(k), int(config.burden.random_seed), device
        )
    mu = xv.mean(0).cpu().numpy()
    del xv, xc_all, x_proj
    torch.cuda.empty_cache()

    chunk = int(config.burden.chunk)
    zval = logits_removed(hv, w, b, mu, bases, device, chunk)
    ztest = logits_removed(ht, w, b, mu, bases, device, chunk)
    assert np.array_equal(np.sort(ti), np.arange(len(test["data"]["y"]))), (
        "test rows: every nucleus once"
    )
    order = np.argsort(ti)

    gv = {k: v[vi] for k, v in val["g"].items()}
    t0, _ = youden_threshold(yv, zval["k0"])
    target = float((zval["k0"][gv["benign_epi"]] >= t0).mean())
    rows = []
    for name in bases:
        zv_n = zval[name]
        t_y, _ = youden_threshold(yv, zv_n)
        t_m1 = lp.threshold_at_fpr(zv_n[gv["benign_epi"]], target)
        rows.append(
            {
                "variant": name,
                **lp.metrics(ztest[name][order], test["data"], test["g"], t_m1, t_y),
            }
        )
    return {
        "r2": pd.DataFrame(r2_rows),
        "left": pd.DataFrame(left),
        "metrics": pd.DataFrame(rows),
        "alpha_pooled": alpha,
    }


def cached_model(
    config: DictConfig, model: DictConfig, val: dict, test: dict
) -> dict | None:
    """`run_model`, kept on disk per model; None while the model's h is not stored."""
    path = Path(config.burden.cache_dir) / f"{model.eval_run}.json"
    tables = ("r2", "left", "metrics")
    if path.exists():
        res = json.loads(path.read_text())
        return {**res, **{t: pd.DataFrame(res[t]) for t in tables}}
    stored = [
        h_path(config, model.eval_run, o).with_suffix(s)
        for o in ("validation", "test_all")
        for s in (".npy", ".json")
    ]
    stored.append(
        Path(config.probes_dir) / "outputs" / f"{model.eval_run}_test_all.parquet"
    )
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
    """Per configuration and variant: seed mean and SD, and the mean difference to k0."""
    cols = list(lp.METRICS)
    keys = ["configuration", "variant"]
    base = mets[mets["variant"] == "k0"].set_index(["configuration", "seed"])[cols]
    at = pd.MultiIndex.from_frame(mets[["configuration", "seed"]])
    delta = mets[keys].copy()
    delta[cols] = mets[cols].to_numpy() - base.reindex(at).to_numpy()
    stats = mets.groupby(keys)[cols].agg(["mean", "std"])
    stats.columns = ["_".join(c) for c in stats.columns]
    return stats.join(
        delta.groupby(keys)[cols].mean().add_prefix("delta_")
    ).reset_index()


def stage_analyze(config: DictConfig, out: Path) -> None:
    val = split_inputs(config, "validation")
    test = split_inputs(config, "test")
    r2s, lefts, mets = [], [], []
    for model in config.burden.models:
        tag = {"configuration": model.configuration, "seed": int(model.seed)}
        print(f"== {model.configuration} {model.seed}", flush=True)
        res = cached_model(config, model, val, test)
        if res is None:
            continue
        r2s.append(res["r2"].assign(**tag, alpha_pooled=res["alpha_pooled"]))
        lefts.append(res["left"].assign(**tag))
        mets.append(res["metrics"].assign(**tag))
    r2s, lefts, mets = (pd.concat(x, ignore_index=True) for x in (r2s, lefts, mets))
    r2s.to_csv(out / "ridge_r2.csv", index=False)
    lefts.to_csv(out / "r2_left_after_removal.csv", index=False)
    mets.to_csv(out / "erasure_metrics_per_seed.csv", index=False)
    summary = summarize(mets)
    summary.to_csv(out / "erasure_summary.csv", index=False)
    (out / "settings.json").write_text(
        json.dumps(
            {
                "burden": OmegaConf.to_container(config.burden, resolve=True),
                "prior_radius_um": float(config.prior.radius_um),
                "thresholds": "validation sample of the stored h (2M nuclei): Youden over all; M1 at the k0 benign-epithelium FPR",
                "erasure": "iterative nullspace projection around the validation mean, pooled within-class ridge (alpha by 5-fold slide CV)",
            },
            indent=1,
        )
    )
    pd.set_option("display.width", 250)
    print(r2s.round(3).to_string())
    print(summary.round(4).to_string())


@with_cli_args(["+postprocessing=context_paper/burden_direction"])
@hydra.main(
    config_path="../../configs", config_name="postprocessing", version_base=None
)
@autolog
def main(config: DictConfig, logger: MLFlowLogger) -> None:
    with results_folder(logger) as out:
        (out / "analyze").mkdir()
        stage_analyze(config, out / "analyze")
        check_private(out, run_ids={str(m.eval_run) for m in config.burden.models})


if __name__ == "__main__":
    main()
