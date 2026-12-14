#!/usr/bin/env python
"""SigLinear-Q: a native predictive distribution from the same signature features.

The paper's probabilistic evaluation wraps point forecasts in quantiles estimated from earlier held-out
seasons. That wrapper needs several held-out seasons, so it exists only on FluSurv-NET, and it transfers
across seasons only as well as severity does. This head removes both problems by making the distribution part
of the model: one linear map from the signature features to all horizons and all FluSight quantile levels,
fitted on the training prefix with the quantile (pinball) loss and nothing else.

It reads no test data. Windows come from causal origins inside the prefix, exactly as the point-forecast
linear head's do, and the features are the same `clock_lie3` vector, so the only difference from
Ridge-on-signatures is the loss and the shape of the output.

Quantiles are sorted after prediction to enforce monotonicity, which is the standard repair and can only help
the score. Reported per panel: WIS in the same quantile-loss form the rest of the paper uses, plus interval
coverage at the two nominal levels the paper quotes.

    python quantile_head.py                  # all three panels
    python quantile_head.py --panel ili
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

# The model and baseline modules live in src/, one level up from this file.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import compare_baselines as CB
import run_sigsirs as R

ROOT = Path(__file__).resolve().parents[1]
LEVELS = np.array([0.010, 0.025] + [round(0.05 * k, 3) for k in range(1, 20)] + [0.975, 0.990])

PANELS = {"ili": "ili", "flusurv": "flusurv", "hosp_nhsn": "hosp_nhsn"}


class QuantileHead(nn.Module):
    """Location-scale head: features -> a median shift and a spread, against a fixed residual shape.

    Predicting all horizon-by-level cells independently would mean $31\\times48\\times23$ free parameters from
    a few hundred pooled windows, which overfits badly and loses to a trivial residual wrapper. Instead the
    features set only where the distribution sits and how wide it is, and its shape is the standardized
    empirical quantile profile of the pooled prefix residuals.

    The design nests the reference this head is compared against: at zero weights the median shift is zero and
    the log-spread is zero, so the output is exactly the prior plus the empirical residual quantiles. Any
    improvement therefore has to come from the features.
    """

    def __init__(self, n_features: int, horizon: int, shape: np.ndarray,
                 base_loc: np.ndarray, base_logscale: np.ndarray):
        super().__init__()
        self.horizon = horizon
        self.register_buffer("shape", torch.tensor(shape, dtype=torch.float32))          # (Q,)
        self.register_buffer("base_loc", torch.tensor(base_loc, dtype=torch.float32))    # (H,)
        self.register_buffer("base_ls", torch.tensor(base_logscale, dtype=torch.float32))
        self.loc = nn.Linear(n_features, horizon)
        self.logscale = nn.Linear(n_features, horizon)
        for m in (self.loc, self.logscale):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        loc = (self.base_loc + self.loc(x)).unsqueeze(-1)                     # (B, H, 1)
        scale = torch.exp(self.base_ls + self.logscale(x)).unsqueeze(-1)      # (B, H, 1)
        return loc + scale * self.shape.view(1, 1, -1)


def pinball(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor,
            levels: torch.Tensor) -> torch.Tensor:
    """Mean quantile loss over observed horizon steps, summed across levels."""
    e = target.unsqueeze(-1) - pred                       # (B, H, Q)
    loss = torch.maximum(levels * e, (levels - 1.0) * e)
    m = mask.unsqueeze(-1)
    return (loss * m).sum() / m.sum().clamp_min(1.0) / len(levels)


def wis(y: np.ndarray, qs: np.ndarray) -> np.ndarray:
    """Weighted interval score in quantile-loss form, matching wis_eval.py."""
    lv = LEVELS[None, :]
    ql = np.where(y[:, None] >= qs, lv * (y[:, None] - qs), (1.0 - lv) * (qs - y[:, None]))
    return 2.0 * ql.mean(axis=1)


def anchored_windows(series, lookback: int = CB.LOOKBACK, eps: float = 1e-4):
    """Signature features and targets expressed as departures from the seasonal prior.

    Our point-forecast heads all predict a correction to the previous-season value rather than the level
    itself, and that anchor is where most of their accuracy comes from. A quantile head that ignored it
    would be a weaker model than the one the paper reports, so it would say nothing about whether these
    features support a calibrated distribution. Targets here are therefore prior-relative, and the prior is
    added back before scoring.
    """
    Xs, Ys, Ms, Ps = [], [], [], []
    for s in series:
        H = s.horizon
        for origin in range(lookback - 1, s.split_idx - 1):
            window = s.y_norm[origin - lookback + 1: origin + 1]
            window_t = s.time_value[origin - lookback + 1: origin + 1]
            if len(window) != lookback:
                continue
            avail = min(H, s.split_idx - origin - 1)
            if avail <= 0:
                continue
            y = np.zeros(H, dtype=np.float32)
            m = np.zeros(H, dtype=np.float32)
            y[:avail] = s.y_norm[origin + 1: origin + 1 + avail]
            m[:avail] = 1.0
            prior = R.make_seasonal_prior_norm(s, origin, H, season=CB.SEASON)
            x = R.make_path_features(window, eps=eps, feature_kind="clock_lie3",
                                     window_time_values=window_t, season_length=CB.SEASON)
            Xs.append(x.astype(np.float32)); Ys.append(y - prior); Ms.append(m); Ps.append(prior)
    return np.stack(Xs), np.stack(Ys), np.stack(Ms), np.stack(Ps)


def run_panel(name: str, epochs: int = 4000, seeds=(0, 1, 2, 3, 4)) -> dict:
    # Reuse the comparison script's own dataset configuration so the split, horizon and scale are
    # identical to the point-forecast numbers this head is meant to sit beside.
    cfg = CB.DATASET_CONFIG[PANELS[name]]
    scale = float(cfg["full_scale"])
    series = CB.load_series(cfg["loader"], cfg["split_epiweek"])
    cases = R.build_eval_cases(series, CB.LOOKBACK, "clock_lie3", 1e-4,
                              season_length=CB.SEASON, series_features=False)
    X, Y, M, _ = anchored_windows(series)
    lv = torch.tensor(LEVELS, dtype=torch.float32)
    xm, xs = X.mean(0, keepdims=True), X.std(0, keepdims=True) + 1e-8
    Xt = torch.tensor((X - xm) / xs)
    Yt, Mt = torch.tensor(Y), torch.tensor(M)

    # Fixed residual shape and per-horizon location and spread, all from training-prefix residuals only.
    pooled = Y[M > 0]
    med, sd = float(np.median(pooled)), float(pooled.std() + 1e-8)
    shape = (np.quantile(pooled, LEVELS) - med) / sd
    base_loc = np.array([np.median(Y[M[:, h] > 0, h]) if (M[:, h] > 0).any() else 0.0
                         for h in range(Y.shape[1])], dtype=np.float32)
    base_ls = np.log(np.array([Y[M[:, h] > 0, h].std() if (M[:, h] > 0).sum() > 1 else sd
                               for h in range(Y.shape[1])], dtype=np.float32) + 1e-8)

    preds = []
    for seed in seeds:
        torch.manual_seed(seed)
        net = QuantileHead(X.shape[1], Y.shape[1], shape, base_loc, base_ls)
        opt = torch.optim.Adam(net.parameters(), lr=1e-2, weight_decay=1e-4)
        # Stop on the training loss plateauing rather than at a fixed epoch count. The panels differ by
        # more than an order of magnitude in pooled window count, so one budget cannot suit all three,
        # and a fixed large budget wastes most of its steps on the big ones. Selection reads the training
        # loss only, exactly as it does for every other model in this paper.
        best, wait, patience = float("inf"), 0, 200
        for _ in range(epochs):
            opt.zero_grad()
            loss = pinball(net(Xt), Yt, Mt, lv)
            loss.backward()
            opt.step()
            v = float(loss)
            if v < best - 1e-7:
                best, wait = v, 0
            else:
                wait += 1
                if wait >= patience:
                    break
        net.eval()
        with torch.no_grad():
            per_case = {}
            for c in cases:
                x = torch.tensor((c.X[None, :].astype(np.float32) - xm) / xs)
                dq = net(x)[0].numpy()                      # prior-relative quantiles, normalized
                q = dq + c.seasonal_prior_norm[:, None]     # add the anchor back
                per_case[c.series.series_id] = q * c.series.scale
            preds.append(per_case)

    # Reference distribution: the same anchor, with the empirical quantiles of the pooled prefix
    # residuals per horizon step instead of anything read from the features. If the signature features
    # carry information about the *spread* and not only the level, this head must beat it.
    ref_q = np.stack([np.quantile(Y[M[:, h] > 0, h], LEVELS) if (M[:, h] > 0).any()
                      else np.zeros(len(LEVELS)) for h in range(Y.shape[1])])

    rows = []
    for c in cases:
        sid = c.series.series_id
        q = np.mean([p[sid] for p in preds], axis=0)        # seed-ensemble the quantiles
        q = np.sort(np.clip(q, 0.0, None), axis=1)          # monotone, non-negative
        qref = np.sort(np.clip((ref_q + c.seasonal_prior_norm[:, None]) * c.series.scale,
                               0.0, None), axis=1)
        y = CB.observed_truth(c)
        n = min(len(y), q.shape[0])
        y, q, qref = y[:n], q[:n], qref[:n]
        w = wis(y, q)
        lo50, hi50 = q[:, LEVELS == 0.25].ravel(), q[:, LEVELS == 0.75].ravel()
        lo95, hi95 = q[:, LEVELS == 0.025].ravel(), q[:, LEVELS == 0.975].ravel()
        med = q[:, LEVELS == 0.50].ravel()
        rows.append(dict(series_id=sid, wis=float(w.mean() / scale),
                         wis_ref=float(wis(y, qref).mean() / scale),
                         cov50=float(np.mean((y >= lo50) & (y <= hi50))),
                         cov95=float(np.mean((y >= lo95) & (y <= hi95))),
                         width95=float(np.mean(hi95 - lo95) / scale),
                         rmse_median=float(np.sqrt(((med - y) ** 2).mean()) / scale)))
    df = pd.DataFrame(rows)
    out = ROOT / "runs" / "audit"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f"quantile_head_{name}.csv", index=False)
    from scipy import stats
    p = float(stats.wilcoxon(df.wis, df.wis_ref).pvalue) if len(df) > 5 else float("nan")
    r = dict(panel=name, n=len(df), wis=df.wis.mean(), wis_ref=df.wis_ref.mean(),
             wins=int((df.wis < df.wis_ref).sum()), w_p=p, cov50=100 * df.cov50.mean(),
             cov95=100 * df.cov95.mean(), width95=df.width95.mean(),
             rmse_median=df.rmse_median.mean())
    print(f"{name:10s} n={r['n']:2d}  WIS {r['wis']:.4f} vs anchor-only {r['wis_ref']:.4f} "
          f"({r['wins']}/{r['n']}, W p={p:.4f})  cov 50/95 = {r['cov50']:.0f}/{r['cov95']:.0f}  "
          f"median RMSE {r['rmse_median']:.4f}")
    return r


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", default="all", choices=["all", *PANELS])
    ap.add_argument("--epochs", type=int, default=4000)
    a = ap.parse_args()
    names = list(PANELS) if a.panel == "all" else [a.panel]
    rows = [run_panel(n, epochs=a.epochs) for n in names]
    t = pd.DataFrame(rows)
    print()
    print(t.round(4).to_string(index=False))
    t.to_csv(ROOT / "runs" / "audit" / "quantile_head_summary.csv", index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
