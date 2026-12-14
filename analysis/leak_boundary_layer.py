#!/usr/bin/env python
"""Test the prediction that prefix drift is confined to a boundary layer set by the kernel's support.

The leak probe measures how far the components of the untouched training prefix move when only the
held-out tail is replaced. That measurement is an average over the whole prefix, so it says how much a
transform leaks but not why one leaks ten times more than another.

The bound we prove predicts the shape. For a linear shift-invariant component map with kernel h, changing
the series only after the split can move a prefix component at distance d before the split by at most
||dy||_inf * T_h(d), where T_h(d) = sum_{u>d} |h(-u)| is the anticausal tail mass of the kernel beyond d.
Three consequences are testable here:

  causal kernel        T_h == 0, so drift is exactly zero at every distance
  compact support R    T_h(d) = 0 for d >= R, so drift vanishes outside a boundary layer of width R
  slowly decaying h    T_h decays slowly, so drift persists deep into the prefix

This script measures drift as a function of d and reports where it falls below a threshold, which is the
empirical boundary-layer width to compare against the kernel's support radius.

    python leak_boundary_layer.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from decomposition_leak_probe import CACHE, HORIZON, PANEL, TRANSFORMS, tail_variants

ROOT = Path(__file__).resolve().parents[1]


def db_support_radius(wavelet: str = "db4", level: int = 3) -> int:
    """Support of the level-`level` reconstruction filter, in samples.

    A Daubechies filter of length N has an equivalent level-j filter of length (2^j - 1)(N - 1) + 1,
    because each level upsamples the previous one by two before convolving.
    """
    import pywt
    n = len(pywt.Wavelet(wavelet).dec_lo)
    return (2 ** level - 1) * (n - 1) + 1


def main() -> int:
    raw = pd.read_csv(CACHE / PANEL)
    wide = raw.pivot(index="time_value", columns="series_id", values="value").sort_index()
    series = {c: wide[c].to_numpy(dtype=float) for c in sorted(wide.columns)}
    n = len(next(iter(series.values())))
    split = n - HORIZON
    print(f"{len(series)} series, {n} weeks, prefix of {split}, tail of {HORIZON}")
    print(f"predicted wavelet boundary layer: {db_support_radius()} samples\n")

    rows = []
    for tname, fn in TRANSFORMS.items():
        # drift[d] = mean |change| among prefix samples at distance d before the split
        acc = np.zeros(split)
        for sid, x in series.items():
            base = fn(x)
            level = np.abs(base[:, :split]).mean()
            per_variant = []
            for _, y in tail_variants(x, split).items():
                pert = fn(y)
                delta = np.abs(pert[:, :split] - base[:, :split]).mean(axis=0)   # per prefix sample
                per_variant.append(100.0 * delta / level)
            acc += np.mean(per_variant, axis=0)
        acc /= len(series)
        by_dist = acc[::-1]           # index 0 == the sample immediately before the split

        peak = by_dist[:5].mean()
        # empirical boundary layer: last distance at which drift still exceeds 5% of its near-split value
        thresh = 0.05 * peak
        above = np.where(by_dist > thresh)[0]
        width = int(above.max()) + 1 if len(above) else 0
        far = by_dist[width:].mean() if width < len(by_dist) else 0.0
        rows.append(dict(transform=tname, near_split_drift_pct=float(peak),
                         boundary_layer=width, beyond_layer_drift_pct=float(far),
                         deep_prefix_drift_pct=float(by_dist[-30:].mean())))
        r = rows[-1]
        print(f"{tname:26s} near-split {r['near_split_drift_pct']:6.2f}%  "
              f"boundary layer {width:3d} samples  "
              f"deepest 30 {r['deep_prefix_drift_pct']:.3f}%")
        np.save(ROOT / "runs" / "audit" / f"drift_by_distance_{tname.split()[0].lower()}.npy", by_dist)

    out = ROOT / "runs" / "audit"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "leak_boundary_layer.csv", index=False)
    print("\nPrediction: the wavelet's layer should be near its support radius and its deep-prefix drift")
    print("near zero, while the loess-based transform should leak throughout the prefix.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
