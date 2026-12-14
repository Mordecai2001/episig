#!/usr/bin/env python
"""Score EpiSig and EpiNode on the ILI benchmark window shifted back to 2023-24 and 2022-23.

Same protocol as Table 1. Each window is three seasons, the first 70% trains and the rest is the
held-out season. Our models are scored on our 48 held-out weeks against the observed FluView
series, on the wILI/100 scale. EpiNode is scored as the paper scores it, on its own forecast
window from its own loader, after averaging the predictions of its four seeds. As in App. D.3 it
is also rescored on exactly the weeks it shares with ours. Seasonal naive is included for scale.

    python analysis/cr_ili_backtest_score.py --epinode ~/episig_bl/epinode_src --out runs/cr_audit/ili_backtest.csv
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

REG = "hhs1-hhs2-hhs3-hhs4-hhs5-hhs6-hhs7-hhs8-hhs9-hhs10"
WINDOWS = {
    "2023-24": dict(start=202130, end=202430, en_year=2021, en_start=202130, en_end=202435),
    "2022-23": dict(start=202030, end=202330, en_year=2020, en_start=202030, en_end=202335),
}
SEEDS = (21, 42, 100, 2026)


def ours_truth(w):
    d = pd.read_csv(f"data_cache/processed/fluview_wili_{w['start']}_{w['end']}_{REG}.csv")
    out = {}
    for sid, g in d.groupby("series_id"):
        g = g.sort_values("time_value")
        y, tv = g.value.to_numpy(float), g.time_value.to_numpy(int)
        s = int(np.floor(0.7 * len(y)))
        out[sid] = (tv, y, s)
    return out


def ours_rmse(run_dir, truth):
    p = pd.read_csv(sorted(glob.glob(f"{run_dir}/predictions_ensemble*.csv"))[-1])
    res = {}
    for sid, g in p.groupby("series_id"):
        g = g.sort_values("horizon_step")
        tv, y, s = truth[sid]
        assert np.array_equal(g.time_value.to_numpy(int), tv[s:s + len(g)]), (run_dir, sid)
        res[sid] = g.y_pred.to_numpy(float)
    return res


def epinode_time_index(csv, region, year, start, end):
    """The released loader's own time index for this region and window (its logic, verbatim)."""
    ili = pd.read_csv(csv, header=1).sort_values(["REGION", "YEAR", "WEEK"]).reset_index(drop=True)
    ili = ili[ili.YEAR >= year].copy()
    yr = ili[(ili.YEAR == year) & (ili.REGION == region)]
    i0 = yr["% WEIGHTED ILI"].idxmin()
    df = ili[(ili.REGION == region) & (ili.index >= i0)].copy()
    df["ILI"] = df["% WEIGHTED ILI"].astype(float)
    df = df[df.ILI >= 0].copy()
    df["time_idx"] = df.YEAR * 100 + df.WEEK
    df = df.sort_values("time_idx").reset_index(drop=True)
    df = df[(df.time_idx >= start) & (df.time_idx <= end)]
    return df.time_idx.to_numpy(int), df.ILI.to_numpy(float) / 100.0


def epinode_preds(root, region, variant, w):
    tag = f"{region.replace(' ', '')}_{variant}_{w['en_start']}_{w['en_end']}"
    preds, true, ts = [], None, None
    for s in SEEDS:
        f = glob.glob(f"{root}/ResultsDump_window/{tag}/seed_{s}/**/I_pred.npy", recursive=True)
        if not f:
            return None
        d = Path(f[0]).parent
        preds.append(np.load(d / "I_pred.npy"))
        t = np.load(d / "I_true.npy")
        sp = json.load(open(d / "split.json"))["t_split"]
        assert true is None or (np.allclose(true, t) and ts == sp)
        true, ts = t, sp
    return np.mean(preds, axis=0), true, ts


def paired(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return int((a < b).sum()), float(stats.ttest_rel(a, b).pvalue), float(stats.wilcoxon(a, b).pvalue)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epinode", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    root = Path(a.epinode).expanduser()
    csv = root / "Datasets/ILI/CDC_ILINet_HHS_Region.csv"
    rows = []
    for season, w in WINDOWS.items():
        truth = ours_truth(w)
        sirs = ours_rmse(f"runs/CR_bt_ili_sirs_{w['start']}", truth)
        rde = ours_rmse(f"runs/CR_bt_ili_rde_{w['start']}", truth)
        for i in range(1, 11):
            sid, region = f"hhs{i}", f"Region {i}"
            tv, y, s = truth[sid]
            obs = y[s:s + len(sirs[sid])]
            ens = 0.6 * sirs[sid] + 0.4 * rde[sid]
            naive = y[s - 52:s - 52 + len(obs)]
            r = {"season": season, "region": sid, "weeks_ours": len(obs),
                 "EpiSig": np.sqrt(np.mean((ens - obs) ** 2)) / 100,
                 "SigSIRS": np.sqrt(np.mean((sirs[sid] - obs) ** 2)) / 100,
                 "SigLogODE": np.sqrt(np.mean((rde[sid] - obs) ** 2)) / 100,
                 "seasonal_naive": np.sqrt(np.mean((naive - obs) ** 2)) / 100}
            ours_weeks = set(tv[s:s + len(obs)].tolist())
            for variant in ("published", "causal52"):
                got = epinode_preds(root, region, variant, w)
                if got is None:
                    r[f"EpiNode_{variant}"] = np.nan
                    continue
                pred, true, ts = got
                r[f"EpiNode_{variant}"] = float(np.sqrt(np.mean((pred[ts:] - true[ts:]) ** 2)))
                r[f"weeks_EpiNode_{variant}"] = len(true) - ts
                eti, ey = epinode_time_index(csv, region, w["en_year"], w["en_start"], w["en_end"])
                # The saved series starts later than the loader's by the delay embedding's lag
                # ((m-1)*tau = 2 weeks with m=3, tau=1). Same end, so drop the leading weeks.
                lag = len(eti) - len(true)
                assert lag >= 0 and np.allclose(ey[lag:], true), f"{region}: loader replay does not match"
                eti = eti[lag:]
                keep = np.array([t in ours_weeks for t in eti]) & (np.arange(len(eti)) >= ts)
                r[f"EpiNode_{variant}_ourweeks"] = float(np.sqrt(np.mean((pred[keep] - true[keep]) ** 2)))
            rows.append(r)
    df = pd.DataFrame(rows)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    pd.set_option("display.width", 220)
    for season, g in df.groupby("season", sort=False):
        print(f"\n=== {season} held out, ten-region mean forecast RMSE (wILI/100) ===")
        cols = ["EpiSig", "SigSIRS", "SigLogODE", "seasonal_naive", "EpiNode_published", "EpiNode_causal52",
                "EpiNode_published_ourweeks", "EpiNode_causal52_ourweeks"]
        print(g[[c for c in cols if c in g]].mean().round(4).to_string())
        for other in ("EpiNode_published", "EpiNode_causal52", "seasonal_naive"):
            if other in g and g[other].notna().all():
                wins, tp, wp = paired(g.EpiSig, g[other])
                print(f"  EpiSig vs {other:20s}: EpiSig better on {wins}/10, t p={tp:.4f}, Wilcoxon p={wp:.4f}")
    print(f"\nwrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
