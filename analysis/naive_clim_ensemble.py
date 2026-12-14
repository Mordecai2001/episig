#!/usr/bin/env python
"""Equal-weight seasonal naive plus climatology, the classical ensemble a reviewer asked for.

Both components are already in every comparison run's predictions_baselines.csv, scored against the
observed series. The ensemble is their prediction average. No fitting is involved, so it is
admissible at every origin. Before scoring, the script recomputes each component's per-series RMSE
from the same file and asserts that it matches comparison_per_region.csv, which ties the dump to the
numbers in the paper.

    python analysis/naive_clim_ensemble.py --panel ILI=runs/S5_ili --panel FluSurv=runs/S5_flusurv \
        --panel NHSN=runs/S5_nhsn --out runs/cr_audit/naive_clim.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


def per_series_rmse(d: pd.DataFrame) -> pd.Series:
    return d.groupby("series_id").apply(lambda g: float(np.sqrt(np.mean((g.y_pred - g.y_true) ** 2))),
                                         include_groups=False)


def per_series_mae(d: pd.DataFrame) -> pd.Series:
    return d.groupby("series_id").apply(lambda g: float(np.mean(np.abs(g.y_pred - g.y_true))),
                                         include_groups=False)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--panel", action="append", required=True, help="NAME=COMPARISON_RUN_DIR")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    rows, tests = [], []
    for spec in a.panel:
        name, run = spec.split("=", 1)
        pb = pd.read_csv(Path(run) / "predictions_baselines.csv")
        cpr = pd.read_csv(Path(run) / "comparison_per_region.csv")
        parts = {}
        for model in ("seasonal_naive", "climatology"):
            d = pb[pb.model == model]
            r = per_series_rmse(d)
            ref = cpr[cpr.model == model].set_index("series_id").rmse
            diff = float(np.abs(r - ref.loc[r.index]).max())
            assert diff < 1e-6, f"{name}/{model}: dump does not reproduce comparison_per_region ({diff})"
            parts[model] = d.set_index(["series_id", "horizon_step"])
        n, c = parts["seasonal_naive"], parts["climatology"]
        assert n.index.equals(c.index) and np.allclose(n.y_true, c.y_true)
        ens = n[["y_true"]].copy()
        ens["y_pred"] = 0.5 * n.y_pred + 0.5 * c.y_pred
        ens = ens.reset_index()
        r_ens, m_ens = per_series_rmse(ens), per_series_mae(ens)
        for sid in r_ens.index:
            rows.append({"panel": name, "model": "naive+climatology", "series_id": sid,
                         "rmse": r_ens[sid], "mae": m_ens[sid]})
        piv = cpr.pivot(index="series_id", columns="model", values="rmse").loc[r_ens.index]
        print(f"\n== {name} ({len(r_ens)} series): naive+climatology RMSE {r_ens.mean():.5f}, MAE {m_ens.mean():.5f}")
        for model in piv.columns:
            other = piv[model]
            t = stats.ttest_rel(r_ens, other)
            try:
                w = stats.wilcoxon(r_ens, other)
                wp = float(w.pvalue)
            except ValueError:
                wp = float("nan")
            wins = int((r_ens < other).sum())
            tests.append({"panel": name, "vs": model, "ens_rmse": float(r_ens.mean()),
                          "other_rmse": float(other.mean()), "ens_better_on": wins,
                          "n": len(r_ens), "t_p": float(t.pvalue), "wilcoxon_p": wp})
            print(f"   vs {model:36s} {other.mean():9.5f}   ensemble better on {wins:2d}/{len(r_ens)}"
                  f"   t p={t.pvalue:.3g}  W p={wp:.3g}")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(a.out, index=False)
    pd.DataFrame(tests).to_csv(str(a.out).replace(".csv", "_tests.csv"), index=False)
    print(f"\nwrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
