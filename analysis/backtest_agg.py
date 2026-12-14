#!/usr/bin/env python
"""Aggregate the FluSurv-NET rolling-season backtest.

Every headline number in the paper holds out one season. On FluSurv-NET, which has fifteen, that
objection is answerable: `run_flusurv_backtest.sh` retrains from scratch with the split rolled back
one season at a time. This collects those runs into one table and tests, per season and pooled over
sites, whether the ordering the paper reports survives.

Season 2020-21 is absent by design: influenza did not circulate that winter and the panel is
identically zero, so a forecast of zero would be perfect for every model.

    python backtest_agg.py
"""
from __future__ import annotations

import glob
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs" / "audit"
MODELS = ["SigSIRS (ours)", "NeuralRDE (ours)", "SigSIRS+NeuralRDE ensemble (ours)",
          "Ridge-on-signatures", "seasonal_naive", "climatology", "ARIMA(2,1,2)", "persistence"]
LABEL = {"SigSIRS (ours)": "SigSIRS", "NeuralRDE (ours)": "SigLogODE",
         "SigSIRS+NeuralRDE ensemble (ours)": "ensemble", "Ridge-on-signatures": "SigLinear",
         "seasonal_naive": "seasonal naive", "climatology": "climatology",
         "ARIMA(2,1,2)": "ARIMA", "persistence": "persistence"}


def season_label(split: int) -> str:
    y = split // 100
    return f"{y}-{str(y + 1)[-2:]}"


def main() -> int:
    rows, per_site = [], []
    for d in sorted(glob.glob(str(ROOT / "runs" / "BT_cmp_flusurv_*"))):
        split = int(re.search(r"(\d{6})$", os.path.basename(d)).group(1))
        f = Path(d) / "comparison_per_region.csv"
        if not f.exists():
            print(f"  [skip] {d} has no per-region file yet")
            continue
        p = pd.read_csv(f).pivot(index="series_id", columns="model", values="rmse")
        rec = {"season": season_label(split), "split": split, "n_sites": len(p)}
        for m in MODELS:
            if m in p.columns:
                rec[LABEL[m]] = float(p[m].mean())
        rows.append(rec)
        pp = p.copy()
        pp["season"] = season_label(split)
        per_site.append(pp.reset_index())

    if not rows:
        print("no backtest comparisons found yet")
        return 1

    t = pd.DataFrame(rows).sort_values("split")
    cols = [c for c in ["SigSIRS", "ensemble", "SigLogODE", "SigLinear", "seasonal naive",
                        "climatology", "ARIMA", "persistence"] if c in t.columns]
    pd.set_option("display.width", 220)
    print("=" * 90)
    print("FluSurv-NET rolling-season backtest, forecast-only RMSE per 100k, observed target")
    print("=" * 90)
    print(t[["season", "n_sites"] + cols].round(2).to_string(index=False))

    print()
    print("seasons where SigSIRS is the most accurate of these models: "
          f"{int((t[cols].idxmin(axis=1) == 'SigSIRS').sum())} of {len(t)}")
    if "seasonal naive" in t:
        w = int((t["SigSIRS"] < t["seasonal naive"]).sum())
        print(f"seasons where SigSIRS beats seasonal naive: {w} of {len(t)}")
        d = t["SigSIRS"] - t["seasonal naive"]
        print(f"  mean margin {-d.mean():+.2f} per 100k, per-season margins "
              f"{', '.join(f'{-x:+.2f}' for x in d)}")
        if len(t) >= 3:
            print(f"  paired over seasons: t p={stats.ttest_rel(t['SigSIRS'], t['seasonal naive']).pvalue:.3f}, "
                  f"wilcoxon p={stats.wilcoxon(t['SigSIRS'], t['seasonal naive']).pvalue:.3f}")

    # pooled over every (season, site) pair, which is the larger and more honest sample
    ps = pd.concat(per_site, ignore_index=True)
    print()
    print("pooled over all (season, site) pairs, n=%d:" % len(ps))
    for m in MODELS:
        if m in ps.columns:
            print("   %-16s %.3f" % (LABEL[m], ps[m].mean()))
    if "SigSIRS (ours)" in ps and "seasonal_naive" in ps:
        a, b = ps["SigSIRS (ours)"], ps["seasonal_naive"]
        print("   SigSIRS vs seasonal naive pooled: %.1f%% better, wins %d/%d, "
              "t p=%.2e, wilcoxon p=%.2e"
              % (100 * (b.mean() - a.mean()) / b.mean(), int((a < b).sum()), len(a),
                 stats.ttest_rel(a, b).pvalue, stats.wilcoxon(a, b).pvalue))

    OUT.mkdir(parents=True, exist_ok=True)
    t.to_csv(OUT / "flusurv_backtest.csv", index=False)
    ps.to_csv(OUT / "flusurv_backtest_per_site.csv", index=False)
    print(f"\nwrote {OUT/'flusurv_backtest.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
