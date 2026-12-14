#!/usr/bin/env python
"""Test whether reading the future is a property of the transform rather than of one implementation.

A hybrid forecaster that decomposes its input series and uses the components as the control driving its
dynamics inherits whatever causality the decomposition has. If the decomposition is computed once over the
whole record, the components inside the forecast window are functions of the values being forecast, and so
are the components before it, because these transforms are global.

The probe is the one the causal-control appendix already applies to variational mode decomposition, run here
across three unrelated transform families. Hold the training prefix fixed, replace only the held-out tail,
decompose again, and measure how much the components of the *untouched prefix* move. A causal transform moves
them by nothing. Anything else is reading the future, and a lagged component is no defence, because the lag
is taken of a quantity that already depends on the tail.

Reported per transform, averaged over series:
  prefix drift   mean absolute change in prefix components under tail replacement, as a percentage of the
                 mean prefix component level, averaged over four unrelated tail replacements
  future corr    correlation between the summed components inside the forecast window and the observed
                 values there, which is what a model reading those components as a control has access to

    python decomposition_leak_probe.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data_cache" / "processed"
PANEL = "fluview_wili_202230_202530_hhs1-hhs2-hhs3-hhs4-hhs5-hhs6-hhs7-hhs8-hhs9-hhs10-nat.csv"
HORIZON = 48


def decompose_vmd(x: np.ndarray) -> np.ndarray:
    from vmdpy import VMD
    # EpiNode's setting: three modes, the standard moderate bandwidth constraint.
    u, _, _ = VMD(x, alpha=2000.0, tau=0.0, K=3, DC=0, init=1, tol=1e-7)
    out = np.asarray(u)
    if out.shape[1] != len(x):                 # VMD pads to even length
        out = np.pad(out, ((0, 0), (0, len(x) - out.shape[1])), mode="edge")
    return out


def decompose_stl(x: np.ndarray) -> np.ndarray:
    from statsmodels.tsa.seasonal import STL
    r = STL(pd.Series(x), period=52, robust=False).fit()
    return np.vstack([r.trend.to_numpy(), r.seasonal.to_numpy(), r.resid.to_numpy()])


def decompose_wavelet(x: np.ndarray) -> np.ndarray:
    import pywt
    level, wav = 3, "db4"
    coeffs = pywt.wavedec(x, wav, level=level)
    comps = []
    for k in range(len(coeffs)):
        only = [c if i == k else np.zeros_like(c) for i, c in enumerate(coeffs)]
        comps.append(pywt.waverec(only, wav)[: len(x)])
    return np.vstack(comps)


TRANSFORMS = {
    "VMD (3 modes)": decompose_vmd,
    "STL (period 52)": decompose_stl,
    "Wavelet (db4, 3 levels)": decompose_wavelet,
}


def tail_variants(x: np.ndarray, split: int) -> dict[str, np.ndarray]:
    """Four unrelated replacements of the held-out tail, keeping the prefix byte-identical."""
    out = {}
    for name, tail in (
        ("flat hold", np.full(len(x) - split, x[split - 1])),
        ("reversed", x[split:][::-1].copy()),
        ("rescaled 1.2x", x[split:] * 1.2),
        ("zeros", np.zeros(len(x) - split)),
    ):
        y = x.copy()
        y[split:] = tail
        out[name] = y
    return out


def main() -> int:
    raw = pd.read_csv(CACHE / PANEL)
    wide = raw.pivot(index="time_value", columns="series_id", values="value").sort_index()
    series = {c: wide[c].to_numpy(dtype=float) for c in sorted(wide.columns)}
    print(f"{len(series)} series, {len(next(iter(series.values())))} weeks, "
          f"holding out the final {HORIZON}\n")

    rows = []
    for tname, fn in TRANSFORMS.items():
        drifts, corrs = [], []
        for sid, x in series.items():
            split = len(x) - HORIZON
            base = fn(x)
            level = np.abs(base[:, :split]).mean()
            per_variant = []
            for _, y in tail_variants(x, split).items():
                pert = fn(y)
                d = np.abs(pert[:, :split] - base[:, :split]).mean()
                per_variant.append(100.0 * d / level)
            drifts.append(float(np.mean(per_variant)))
            summed = base[:, split:].sum(axis=0)
            corrs.append(float(np.corrcoef(summed, x[split:])[0, 1]))
        rows.append(dict(transform=tname, prefix_drift_pct=float(np.mean(drifts)),
                         drift_min=float(np.min(drifts)), drift_max=float(np.max(drifts)),
                         future_corr=float(np.mean(corrs)), corr_min=float(np.min(corrs))))
        r = rows[-1]
        print(f"{tname:26s} prefix drift {r['prefix_drift_pct']:6.2f}% "
              f"(range {r['drift_min']:.2f} to {r['drift_max']:.2f})   "
              f"future corr {r['future_corr']:.3f} (min {r['corr_min']:.3f})")

    out = ROOT / "runs" / "audit"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "decomposition_leak.csv", index=False)
    print(f"\nA causal transform would show a prefix drift of exactly 0. None of the three does.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
