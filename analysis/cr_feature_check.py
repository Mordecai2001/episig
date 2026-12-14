#!/usr/bin/env python
"""Checks on the depth-sweep feature maps clock_lie2 and clock_lyn4 before any model is trained.

Three properties are asserted, on random windows and on real ILI windows:

1. clock_lie2 is clock_lie3 with the two depth-3 coordinates of each sub-path removed, and the
   eleven window summaries are identical.
2. clock_lyn4 is clock_lie3 with three depth-4 coordinates appended to each sub-path, and the
   depth-3 part is bit-identical.
3. The three depth-4 numbers are a coordinate system for level 4 of the logsignature. Level 4 of a
   logsignature is a Lie polynomial, so it must lie in the span of the three standard bracketings
   [x,[x,[x,y]]], [x,[[x,y],y]] and [[[x,y],y],y]. The script checks that it does to rounding, and
   that the 3x3 matrix of those bracketings' coefficients on the Lyndon words xxxy, xxyy, xyyy is
   unitriangular, so the three coefficients determine the level-4 element.

    python analysis/cr_feature_check.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import run_sigsirs as R  # noqa: E402


def word(*letters: int) -> np.ndarray:
    t = np.zeros((2,) * len(letters))
    t[letters] = 1.0
    return t


def bracket(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.tensordot(a, b, axes=0) - np.tensordot(b, a, axes=0)


def main() -> int:
    x, y = word(0), word(1)
    xy = bracket(x, y)
    basis = [bracket(x, bracket(x, xy)), bracket(x, bracket(xy, y)), bracket(bracket(xy, y), y)]
    lyndon = [(0, 0, 0, 1), (0, 0, 1, 1), (0, 1, 1, 1)]
    M = np.array([[b[w] for w in lyndon] for b in basis])
    print("coefficients of the standard bracketings on the Lyndon words (rows = brackets):")
    print(M)
    assert abs(np.linalg.det(M)) > 0.5, "level-4 Lyndon coefficients are not a basis"
    assert np.allclose(np.tril(M, -1), 0.0), "matrix is not upper triangular"

    rng = np.random.default_rng(0)
    B = np.stack([b.reshape(-1) for b in basis], axis=1)
    worst = 0.0
    for _ in range(200):
        path = np.cumsum(rng.normal(size=(52, 2)), axis=0)
        l4 = R.log_signature_tensor(path, depth=4)[4].reshape(-1)
        coef, *_ = np.linalg.lstsq(B, l4, rcond=None)
        worst = max(worst, float(np.abs(B @ coef - l4).max() / (np.abs(l4).max() + 1e-12)))
    print(f"level 4 outside the span of the three brackets, worst relative residual: {worst:.2e}")
    assert worst < 1e-8, "level 4 of the logsignature is not a Lie element; the tensor log is wrong"

    # Real windows: compare the three feature maps block by block.
    cache = ROOT / "data_cache"
    df = R.download_fluview_ili(cache)
    checked = 0
    for sid, g in df.groupby("series_id"):
        g = g.sort_values("time_value")
        v = g.value.to_numpy(float)
        v = np.clip(v / (1.25 * v.max()), 1e-7, 0.95)
        tv = g.time_value.to_numpy()
        for end in range(52, len(v), 13):
            w, wt = v[end - 52 : end], tv[end - 52 : end]
            f3 = R.make_path_features(w, feature_kind="clock_lie3", window_time_values=wt)
            f2 = R.make_path_features(w, feature_kind="clock_lie2", window_time_values=wt)
            f4 = R.make_path_features(w, feature_kind="clock_lyn4", window_time_values=wt)
            assert f3.shape == (31,) and f2.shape == (23,) and f4.shape == (43,), (f3.shape, f2.shape, f4.shape)
            for k in range(4):
                assert np.array_equal(f2[3 * k : 3 * k + 3], f3[5 * k : 5 * k + 3])
                assert np.array_equal(f4[8 * k : 8 * k + 5], f3[5 * k : 5 * k + 5])
            assert np.array_equal(f2[12:], f3[20:]) and np.array_equal(f4[32:], f3[20:])
            checked += 1
    print(f"real ILI windows checked: {checked}, all block identities hold")
    print("FEATURE CHECK PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
