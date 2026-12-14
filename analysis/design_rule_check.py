#!/usr/bin/env python
"""The head-selection diagnostic, evaluated without touching a test season.

The Discussion claims a panel's head can be chosen before the test season by comparing two
baselines that cost nothing to fit. Seasonal naive copies last season, so it is accurate exactly
when a previous-season prior is worth anchoring to. Climatology averages every past season and
ignores which season it is. Whichever wins says whether the calendar still predicts the epidemic.

That claim is only worth making if the comparison runs on data the model was allowed to see. This
script truncates each panel at the paper's split, so the test season is removed entirely, and then
scores the two baselines on the last held-out season *inside* the training prefix. The verdict is
compared against the test-season ordering the paper reports.

    python design_rule_check.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data_cache" / "processed"
SEASON = 52

PANELS = [
    ("ILI", "fluview_wili_202230_202530_hhs1-hhs2-hhs3-hhs4-hhs5-hhs6-hhs7-hhs8-hhs9-hhs10.csv",
     202434, 48, 100.0, "wILI/100"),
    ("FluSurv-NET", "flusurv_rate_overall_201040_202520_CA-CO-CT-GA-MD-MI-MN-NM-NY_albany-NY_rochester-OH-OR-TN-UT.csv",
     202430, 42, 1.0, "per 100k"),
    ("NHSN", "nhsn_confirmed_admissions_influenza_1d_prop_state_20201001_20240426_51geos.csv",
     202330, 39, 1.0, "per 100k"),
]


def seasonal_naive(y: np.ndarray, origin: int, H: int) -> np.ndarray:
    return np.array([y[origin + h - SEASON] if origin + h - SEASON >= 0 else y[origin]
                     for h in range(1, H + 1)], float)


def climatology(y: np.ndarray, origin: int, H: int) -> np.ndarray:
    out = []
    for h in range(1, H + 1):
        vals = [y[origin + h - k * SEASON] for k in range(1, 6) if origin + h - k * SEASON >= 0]
        out.append(float(np.mean(vals)) if vals else float(y[origin]))
    return np.array(out, float)


def score(y: np.ndarray, origin: int, H: int) -> tuple:
    truth = y[origin + 1: origin + 1 + H]
    n = seasonal_naive(y, origin, H)[: len(truth)]
    c = climatology(y, origin, H)[: len(truth)]
    return (float(np.sqrt(np.mean((n - truth) ** 2))),
            float(np.sqrt(np.mean((c - truth) ** 2))))


def main() -> int:
    rows = []
    for name, fn, split, H, sc, unit in PANELS:
        d = pd.read_csv(CACHE / fn)
        nai_v, cli_v, nai_t, cli_t, seasons, norig = [], [], [], [], [], []
        for sid, g in d.groupby("series_id"):
            g = g.sort_values("time_value")
            y = g["value"].to_numpy(float)
            tv = g["time_value"].to_numpy(np.int64)
            si = max(2, min(int((tv <= split).sum()), len(y) - 2))

            # (a) validation: prefix only, every origin inside it that has a season of history
            # behind it and a full horizon ahead of it. A single window is far too noisy to rank
            # two baselines, so we average over every admissible origin.
            yv = y[:si]
            lo, hi = SEASON, len(yv) - 1 - H
            a_all, b_all = [], []
            for ov in range(lo, hi + 1, 4):
                a, b = score(yv, ov, H)
                a_all.append(a); b_all.append(b)
            if a_all:
                nai_v.append(np.mean(a_all)); cli_v.append(np.mean(b_all))
                seasons.append((hi + 1) // SEASON); norig.append(len(a_all))

            # (b) the test season the paper reports, for reference
            a, b = score(y, si - 1, H)
            nai_t.append(a); cli_t.append(b)
        rows.append(dict(
            panel=name, unit=unit, n_loc=len(nai_t),
            val_naive=np.mean(nai_v) / sc if nai_v else np.nan,
            val_clim=np.mean(cli_v) / sc if cli_v else np.nan,
            val_verdict=("naive" if np.mean(nai_v) < np.mean(cli_v) else "climatology") if nai_v else "n/a",
            val_seasons_available=int(np.median(seasons)) if seasons else 0,
            val_origins=int(np.median(norig)) if norig else 0,
            test_naive=np.mean(nai_t) / sc, test_clim=np.mean(cli_t) / sc,
            test_verdict="naive" if np.mean(nai_t) < np.mean(cli_t) else "climatology",
        ))
    t = pd.DataFrame(rows)
    t["agrees"] = t.val_verdict == t.test_verdict
    pd.set_option("display.width", 200)
    print(t.to_string(index=False))
    out = ROOT / "runs" / "audit"
    out.mkdir(parents=True, exist_ok=True)
    t.to_csv(out / "design_rule_check.csv", index=False)
    print(f"\nwrote {out/'design_rule_check.csv'}")
    print("\nReading: val_* is scored on a season held out inside the training prefix, so it uses "
          "no test data.\ntest_* is the season the paper reports. The diagnostic is usable only "
          "where the two verdicts agree.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
