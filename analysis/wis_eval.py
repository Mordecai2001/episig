#!/usr/bin/env python
"""Probabilistic scoring: calibrated intervals, coverage, and the weighted interval score.

FluSight, whose target this paper adopts for NHSN, scores quantiles by the weighted interval score
(WIS), and the paper otherwise reports point forecasts only. The five-seed spread is not a substitute:
a nominal 95% band from it covers about half of the held-out observations. This adds a genuine
predictive distribution without changing any model, and scores it the way the challenge does.

The construction is distribution-free and uses no test data. FluSurv-NET has six held-out seasons
from the rolling backtest, so for the reported 2024-25 season we take the five earlier seasons,
collect each model's forecast errors by horizon step, and read the empirical quantiles of those
errors. Adding them to the 2024-25 point forecast turns it into a quantile forecast. Errors are
pooled over the fourteen sites and over a small window of neighbouring horizon steps, because one
step of one season is too few residuals to estimate a tail from.

Every model gets the same treatment, including the free baselines, so the comparison is of point
forecasts wrapped identically rather than of bespoke uncertainty models.

    python wis_eval.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs" / "audit"
CAL_SPLITS = ["201830", "201930", "202130", "202230", "202330"]
TEST_SPLIT = "202430"
# FluSight's quantile levels.
LEVELS = np.array([0.010, 0.025] + [round(0.05 * k, 3) for k in range(1, 20)] + [0.975, 0.990])
SMOOTH = 3          # pool residuals from +/- this many neighbouring horizon steps
MODELS = {
    "SigSIRS": ("sirs_run", None),
    "seasonal naive": (None, "seasonal_naive"),
    "climatology": (None, "climatology"),
    "SigLinear": (None, "Ridge-on-signatures"),
}


def load_split(split: str) -> pd.DataFrame:
    """One tidy frame of (model, series_id, horizon_step, y_true, y_pred) for a split."""
    frames = []
    b = ROOT / "runs" / f"BT_cmp_flusurv_{split}" / "predictions_baselines.csv"
    if b.exists():
        d = pd.read_csv(b)
        frames.append(d[["model", "series_id", "horizon_step", "y_true", "y_pred"]])
    s = ROOT / "runs" / f"BT_flusurv_sirs_{split}" / "predictions_ensemble5.csv"
    if s.exists():
        d = pd.read_csv(s)
        d = d[["series_id", "horizon_step", "y_true", "y_pred"]].copy()
        d["model"] = "SigSIRS (ours)"
        frames.append(d)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def wis(y: float, qs: np.ndarray, levels: np.ndarray) -> float:
    """Weighted interval score, in the equivalent quantile-loss form."""
    ql = np.where(y >= qs, levels * (y - qs), (1.0 - levels) * (qs - y))
    return float(2.0 * ql.mean())


def main() -> int:
    cal = pd.concat([load_split(s).assign(split=s) for s in CAL_SPLITS], ignore_index=True)
    test = load_split(TEST_SPLIT)
    if cal.empty or test.empty:
        print("missing backtest predictions; run the FluSurv backtest first")
        return 1
    cal["err"] = cal.y_true - cal.y_pred
    name_of = {"SigSIRS (ours)": "SigSIRS", "seasonal_naive": "seasonal naive",
               "climatology": "climatology", "Ridge-on-signatures": "SigLinear",
               "persistence": "persistence"}

    rows = []
    for raw, label in name_of.items():
        c = cal[cal.model == raw]
        t = test[test.model == raw]
        if c.empty or t.empty:
            continue
        recs = []
        for _, r in t.iterrows():
            h = int(r.horizon_step)
            pool = c[(c.horizon_step >= h - SMOOTH) & (c.horizon_step <= h + SMOOTH)].err.to_numpy()
            if pool.size < 30:
                pool = c.err.to_numpy()
            qs = np.sort(r.y_pred + np.quantile(pool, LEVELS))
            recs.append(dict(y=float(r.y_true), wis=wis(float(r.y_true), qs, LEVELS),
                             lo50=qs[np.searchsorted(LEVELS, 0.25)],
                             hi50=qs[np.searchsorted(LEVELS, 0.75)],
                             lo95=qs[np.searchsorted(LEVELS, 0.025)],
                             hi95=qs[np.searchsorted(LEVELS, 0.975)],
                             width95=qs[np.searchsorted(LEVELS, 0.975)] - qs[np.searchsorted(LEVELS, 0.025)]))
        d = pd.DataFrame(recs)
        rows.append(dict(model=label, n=len(d), WIS=d.wis.mean(),
                         cov50=100 * float(((d.y >= d.lo50) & (d.y <= d.hi50)).mean()),
                         cov95=100 * float(((d.y >= d.lo95) & (d.y <= d.hi95)).mean()),
                         width95=d.width95.mean()))
    t = pd.DataFrame(rows).sort_values("WIS")
    pd.set_option("display.width", 160)
    print("=" * 86)
    print("FluSurv-NET 2024-25, quantile forecasts from residuals of the five earlier held-out seasons")
    print("Nominal coverage is 50 and 95 per cent. Lower WIS is better.")
    print("=" * 86)
    print(t.round(2).to_string(index=False))
    OUT.mkdir(parents=True, exist_ok=True)
    t.to_csv(OUT / "wis_flusurv.csv", index=False)
    print(f"\nwrote {OUT/'wis_flusurv.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
