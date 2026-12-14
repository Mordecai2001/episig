#!/usr/bin/env python
"""Measure the influence kernel of a decomposition, so the leakage bound reaches the transform the
reference model actually uses.

Proposition 3 assumes a linear shift-invariant component map. Two of the three transforms we probe satisfy
that assumption. The variational mode decomposition our reference runs does not: it is iterative and
nonlinear, so the proposition covers it only through the reconstruction clause, which needs no assumption on
the filter but also says nothing about how far the dependence reaches.

This script closes that gap numerically. Every differentiable component map has a local influence kernel

    J_k(t, s) = d c_k(t) / d y(s),

estimated here by a central finite difference: perturb the input at one index, decompose again, and record
how far each component moves at every other index. For a linear shift-invariant map J_k(t, s) depends only
on t - s and equals the kernel h_k exactly, which makes the wavelet a control that validates the
measurement. For the variational mode decomposition it is the transform's linearization at the observed
series, and its anticausal part is the quantity Proposition 3 bounds the drift by:

    That(d) = sum over lags u > d of the mean absolute influence of y(t + u) on c_k(t).

Two things are then testable for a transform the proposition does not cover.

  1. Does the measured anticausal tail mass decay with distance? If it does not, the drift is expected to
     persist across the whole prefix, which is what the tail-replacement probe observes.
  2. Does the bound hold with the measured kernel substituted for the assumed one? The prediction is
     |delta c_k(t)| <= ||delta y||_inf * That(d). We replace the tail and check the observed prefix drift
     against that prediction at every distance.

    python influence_kernel.py                 # all three transforms, all ILI series
    python influence_kernel.py --series hhs1   # one series, for a quick check
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from decomposition_leak_probe import CACHE, HORIZON, PANEL, decompose_stl, decompose_wavelet

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "runs" / "audit"


def decompose_vmd_sorted(x: np.ndarray) -> np.ndarray:
    """VMD with modes in a fixed order.

    vmdpy returns modes in the order its optimization converged to, which can permute between two runs on
    nearly identical inputs. A permuted mode would register as an enormous influence, so the modes are put
    in ascending center-frequency order before anything is differenced.
    """
    from vmdpy import VMD
    u, _, omega = VMD(x, alpha=2000.0, tau=0.0, K=3, DC=0, init=1, tol=1e-7)
    u = np.asarray(u)
    order = np.argsort(np.asarray(omega)[-1, :])
    u = u[order]
    if u.shape[1] != len(x):
        u = np.pad(u, ((0, 0), (0, len(x) - u.shape[1])), mode="edge")
    return u


TRANSFORMS = {
    "VMD (3 modes)": decompose_vmd_sorted,
    "STL (period 52)": decompose_stl,
    "Wavelet (db4, 3 levels)": decompose_wavelet,
}


def influence_kernel(fn, x: np.ndarray, eps: float) -> np.ndarray:
    """Central-difference estimate of J[k, t, s] = d c_k(t) / d y(s)."""
    n = len(x)
    base = fn(x)
    K = base.shape[0]
    J = np.empty((K, n, n), dtype=float)
    for s in range(n):
        xp, xm = x.copy(), x.copy()
        xp[s] += eps
        xm[s] -= eps
        J[:, :, s] = (fn(xp) - fn(xm)) / (2.0 * eps)
    return J


def shift_average(J: np.ndarray, split: int, guard: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """Average |J| over t at each lag u = s - t, giving an effective kernel.

    Only prefix indices at least `guard` from either end contribute, so the transform's own edge handling
    does not masquerade as a long-range dependence. Returns the lag axis and the mean absolute influence.
    """
    K, n, _ = J.shape
    lags = np.arange(-(n - 1), n)
    acc = np.zeros(lags.size)
    cnt = np.zeros(lags.size)
    ts = range(guard, split - guard)
    for t in ts:
        for s in range(n):
            u = s - t
            acc[u + n - 1] += np.abs(J[:, t, s]).sum()
            cnt[u + n - 1] += 1.0
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(cnt > 0, acc / np.maximum(cnt, 1.0), 0.0)
    return lags, mean


def tail_mass(lags: np.ndarray, kern: np.ndarray, dmax: int) -> np.ndarray:
    """That(d) = sum over lags u > d of the effective kernel, for d = 0 .. dmax-1."""
    fwd = kern[lags > 0]
    out = np.empty(dmax, dtype=float)
    for d in range(dmax):
        out[d] = fwd[d:].sum()
    return out


def bound_check(fn, x: np.ndarray, split: int, lags: np.ndarray, kern: np.ndarray,
                scale: float, guard: int = 8) -> dict:
    """Test the bound at every prefix distance with the measured kernel substituted for the assumed one.

    The proposition predicts |delta c_k(t)| <= ||delta y||_inf * That(d) at distance d = t* - t. That
    statement is exact for a linear map and is a linearization elsewhere, so it is tested twice: once with
    a small tail perturbation, where the linearization is the right model, and once with the tail replaced
    outright, which is the regime the leak probe reports and where a nonlinear transform may exceed it.
    """
    base = fn(x)
    dmax = split
    that = tail_mass(lags, kern, dmax)
    out = {}
    for label, tail in (
        ("small", x[split:] * (1.0 + scale)),
        ("replaced", np.zeros(len(x) - split)),
    ):
        y = x.copy()
        y[split:] = tail
        dy = float(np.abs(y - x).max())
        obs = np.abs(fn(y)[:, :split] - base[:, :split]).sum(axis=0)[::-1]   # distance 0 == just before split
        pred = dy * that
        ok = obs <= pred + 1e-12
        # The effective kernel is a shift average taken over interior indices only, so it does not describe
        # the transform's edge handling. Distances that reach into that edge are reported separately.
        interior = slice(0, max(split - guard, 1))
        with np.errstate(invalid="ignore", divide="ignore"):
            ratio = np.where(pred > 0, obs / pred, 0.0)
        out[label] = dict(dy=dy, holds_frac=float(ok.mean()),
                          holds_frac_interior=float(ok[interior].mean()),
                          max_ratio=float(np.nanmax(ratio[interior])),
                          median_ratio=float(np.nanmedian(ratio[interior])))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--series", default=None, help="single series id, default all")
    ap.add_argument("--eps", type=float, default=None, help="perturbation size, default 1e-3 * mean|y|")
    ap.add_argument("--dmax", type=int, default=60)
    ap.add_argument("--pert", type=float, default=0.01,
                    help="relative size of the small tail perturbation used for the linearized check")
    args = ap.parse_args()

    raw = pd.read_csv(CACHE / PANEL)
    wide = raw.pivot(index="time_value", columns="series_id", values="value").sort_index()
    ids = [args.series] if args.series else sorted(wide.columns)
    series = {c: wide[c].to_numpy(dtype=float) for c in ids}
    n = len(next(iter(series.values())))
    split = n - HORIZON
    print(f"{len(series)} series, {n} weeks, prefix of {split}\n")

    rows, curves = [], {}
    for tname, fn in TRANSFORMS.items():
        t0 = time.time()
        masses, kerns, checks = [], [], []
        for sid, x in series.items():
            eps = args.eps if args.eps else 1e-3 * float(np.abs(x).mean())
            J = influence_kernel(fn, x, eps)
            lags, kern = shift_average(J, split)
            kerns.append(kern)
            masses.append(tail_mass(lags, kern, args.dmax))
            checks.append(bound_check(fn, x, split, lags, kern, args.pert))
        kern = np.mean(kerns, axis=0)
        mass = np.mean(masses, axis=0)
        curves[tname] = (lags, kern, mass)
        chk = {lab: {k: float(np.mean([c[lab][k] for c in checks])) for k in checks[0][lab]}
               for lab in checks[0]}

        # Where does the anticausal influence effectively stop? Report the largest lag carrying more than
        # a thousandth of the total forward mass, which is the measured analogue of a support radius.
        fwd = kern[lags > 0]
        tot = fwd.sum()
        sig = np.where(fwd > 1e-3 * tot)[0]
        reach = int(sig.max()) + 1 if sig.size else 0
        rows.append(dict(
            transform=tname,
            fwd_mass_total=float(tot),
            tail_mass_d0=float(mass[0]),
            tail_mass_d10=float(mass[10]),
            tail_mass_d30=float(mass[30]),
            tail_mass_d50=float(mass[50]) if args.dmax > 50 else float("nan"),
            frac_beyond_d30=float(mass[30] / tot) if tot > 0 else 0.0,
            anticausal_reach=reach,
            bound_holds_small=chk["small"]["holds_frac_interior"],
            bound_ratio_small=chk["small"]["max_ratio"],
            bound_holds_replaced=chk["replaced"]["holds_frac_interior"],
            bound_ratio_replaced=chk["replaced"]["max_ratio"],
            bound_holds_replaced_alldist=chk["replaced"]["holds_frac"],
            seconds=round(time.time() - t0, 1),
        ))
        r = rows[-1]
        print(f"{tname:26s} forward mass {tot:9.4f}   "
              f"That(10) {mass[10]:8.5f}  That(30) {mass[30]:8.5f}  "
              f"beyond 30 {100 * r['frac_beyond_d30']:6.3f}%  reach {reach:3d}  [{r['seconds']}s]")
        print(f"{'':26s} bound holds: small perturbation {100 * chk['small']['holds_frac_interior']:5.1f}% of "
              f"interior distances (worst obs/pred {chk['small']['max_ratio']:.3f}), "
              f"tail replaced {100 * chk['replaced']['holds_frac_interior']:5.1f}% "
              f"(worst {chk['replaced']['max_ratio']:.3f}); all distances "
              f"{100 * chk['replaced']['holds_frac']:5.1f}%")

    AUDIT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(AUDIT / "influence_kernel.csv", index=False)
    for tname, (lags, kern, mass) in curves.items():
        key = tname.split()[0].lower()
        np.save(AUDIT / f"influence_kernel_{key}.npy", np.vstack([lags, kern]))
        np.save(AUDIT / f"influence_tailmass_{key}.npy", mass)

    print("\nThe wavelet is linear and shift-invariant, so its measured reach should match the support")
    print("radius the proposition uses, which validates the estimator. A reach that does not decay is the")
    print("condition under which the proposition's bound is vacuous, which is the case the reference is in.")
    print(f"\nwritten: {AUDIT / 'influence_kernel.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
