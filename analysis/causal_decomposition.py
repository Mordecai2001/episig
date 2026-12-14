#!/usr/bin/env python
"""Is a decomposition control still useful once it is built causally?

The diagnostic says a decomposition computed over the whole record supplies a model its own target. That
raises the constructive question this script answers: if the same decomposition is rebuilt so that it uses
only data available at the forecast origin, does it still carry information a forecaster can use?

The causal control is the one the paper builds for the reference model, generalized and applied to our own
features. At every origin the series is decomposed using the prefix up to that origin and nothing after it,
and each component is then extended across the horizon on its own terms: the trend by a linear fit over its
last weeks, the seasonal part by periodic continuation at the annual period, and the remainder at its prefix
mean. Summaries of the extended components become extra features alongside the signature features.

The comparison is deliberately a linear head. Ridge on the signature features is the paper's SigLinear, it is
deterministic, and it isolates what the added channels contribute rather than what a larger decoder can
absorb. Scoring, splits and the forecast-only metric are the paper's.

    python causal_decomposition.py                 # ILI
    python causal_decomposition.py --panel flusurv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

# The model and baseline modules live in src/, one level up from this file.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import compare_baselines as CB
import run_sigsirs as R

ROOT = Path(__file__).resolve().parents[1]
SEASON = CB.SEASON


def causal_components(prefix: np.ndarray, horizon: int, period: int = SEASON) -> np.ndarray:
    """Decompose `prefix` only, then extend each component across `horizon` on its own terms.

    Returns an array (3, horizon) holding the extended trend, seasonal and remainder. Nothing after the
    end of `prefix` is read, so the result is available at the forecast origin.
    """
    from statsmodels.tsa.seasonal import STL

    n = len(prefix)
    if n < 2 * period + 1:                      # STL needs two full periods
        flat = np.full(horizon, float(prefix[-1]))
        return np.vstack([flat, np.zeros(horizon), np.zeros(horizon)])

    r = STL(pd.Series(prefix), period=period, robust=False).fit()
    trend, seas, resid = r.trend.to_numpy(), r.seasonal.to_numpy(), r.resid.to_numpy()

    # Trend: linear fit over the last half-period, clipped to the range the prefix occupied.
    w = min(period // 2, n)
    t = np.arange(w)
    slope, intercept = np.polyfit(t, trend[-w:], 1)
    fut = intercept + slope * (w + np.arange(horizon))
    fut = np.clip(fut, trend.min(), trend.max())

    # Seasonal: periodic continuation at the annual period.
    seas_fut = np.array([seas[n - period + (h % period)] for h in range(horizon)])

    # Remainder: its prefix mean, the minimum-variance forecast of noise.
    rem_fut = np.full(horizon, float(resid.mean()))
    return np.vstack([fut, seas_fut, rem_fut])


def component_features(prefix: np.ndarray, horizon: int) -> np.ndarray:
    """Compact summaries of the causal control, on the scale the head already sees."""
    comp = causal_components(prefix, horizon)
    summed = comp.sum(axis=0)
    lvl = float(np.abs(prefix[-SEASON:]).mean()) + 1e-8
    return np.array([
        summed.mean() / lvl, summed.max() / lvl, summed.std() / lvl,
        comp[0].mean() / lvl, comp[0][-1] / lvl - comp[0][0] / lvl,
        comp[1].max() / lvl, comp[1].std() / lvl,
        float(np.argmax(summed)) / max(horizon, 1),
    ], dtype=np.float32)


def placebo_features(seed_key: str, n: int = 8) -> np.ndarray:
    """Same number of extra columns, carrying no information about the series.

    Adding eight features to a few hundred pooled windows can degrade a ridge on its own, so a fair test of
    the causal control needs a same-width placebo. Values are drawn from a generator keyed by the window's
    identity, so they are deterministic and reproducible but unrelated to the data.
    """
    rng = np.random.default_rng(abs(hash(seed_key)) % (2 ** 32))
    return rng.standard_normal(n).astype(np.float32)


def build(series, with_decomp: str, lookback: int = CB.LOOKBACK, eps: float = 1e-4):
    Xs, Ys, Ms = [], [], []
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
            y = np.zeros(H, dtype=np.float32); m = np.zeros(H, dtype=np.float32)
            y[:avail] = s.y_norm[origin + 1: origin + 1 + avail]; m[:avail] = 1.0
            x = R.make_path_features(window, eps=eps, feature_kind="clock_lie3",
                                     window_time_values=window_t, season_length=SEASON)
            if with_decomp == "decomp":
                x = np.concatenate([x, component_features(s.y_norm[: origin + 1], H)])
            elif with_decomp == "placebo":
                x = np.concatenate([x, placebo_features(f"{s.series_id}:{origin}")])
            Xs.append(x.astype(np.float32)); Ys.append(y); Ms.append(m)
    return np.stack(Xs), np.stack(Ys), np.stack(Ms)


def fit_score(series, cases, with_decomp: str, scale: float, alpha: float = 10.0):
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    X, Y, M = build(series, with_decomp)
    models = []
    for h in range(Y.shape[1]):
        keep = M[:, h] > 0
        mdl = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
        mdl.fit(X[keep], Y[keep, h])
        models.append(mdl)

    per = {}
    for c in cases:
        s = c.series
        x = c.X.astype(np.float32)
        if with_decomp == "decomp":
            x = np.concatenate([x, component_features(s.y_norm[: c.origin + 1], s.horizon)])
        elif with_decomp == "placebo":
            x = np.concatenate([x, placebo_features(f"{s.series_id}:{c.origin}")])
        p_norm = np.array([m.predict(x[None, :])[0] for m in models], dtype=float)
        pred = np.clip(p_norm, 1e-7, 0.95) * s.scale
        truth = CB.observed_truth(c)
        n = min(len(truth), len(pred))
        per[s.series_id] = float(np.sqrt(((pred[:n] - truth[:n]) ** 2).mean()) / scale)
    return pd.Series(per)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", default="ili", choices=["ili", "flusurv", "hosp_nhsn"])
    a = ap.parse_args()

    cfg = CB.DATASET_CONFIG[a.panel]
    scale = float(cfg["full_scale"])
    series = CB.load_series(cfg["loader"], cfg["split_epiweek"])
    cases = R.build_eval_cases(series, CB.LOOKBACK, "clock_lie3", 1e-4,
                               season_length=SEASON, series_features=False)
    print(f"{a.panel}: {len(series)} series, horizon {series[0].horizon}")

    base = fit_score(series, cases, with_decomp="none", scale=scale)
    with_d = fit_score(series, cases, with_decomp="decomp", scale=scale)
    plac = fit_score(series, cases, with_decomp="placebo", scale=scale)
    both = pd.DataFrame({"signatures": base, "signatures + causal decomposition": with_d,
                         "signatures + 8 placebo features": plac})
    print()
    print(both.round(4).to_string())
    print()
    for name in ("signatures + causal decomposition", "signatures + 8 placebo features"):
        arm = both[name]
        d = both["signatures"] - arm
        w = stats.wilcoxon(both["signatures"], arm).pvalue
        t = stats.ttest_rel(both["signatures"], arm).pvalue
        print(f"{name:36s} {base.mean():.4f} -> {arm.mean():.4f} "
              f"({100 * (arm.mean() / base.mean() - 1):+5.1f}%)  "
              f"better on {int((d > 0).sum())}/{len(d)}  t p={t:.4f}  W p={w:.4f}")
    print("\nThe placebo arm controls for width: if adding eight columns degraded the ridge on its own,")
    print("both arms would degrade together.")

    out = ROOT / "runs" / "audit"
    out.mkdir(parents=True, exist_ok=True)
    both.to_csv(out / f"causal_decomposition_{a.panel}.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
