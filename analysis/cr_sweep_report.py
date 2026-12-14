#!/usr/bin/env python
"""Report the camera-ready depth and lookback sweeps scored by cr_score.py.

ILI has no validation season inside the benchmark window, so its table is sensitivity on the test
season, with each setting tested against the paper's (depth 3, lookback 52) by a paired t-test and
a Wilcoxon test over the ten regions. FluSurv-NET is scored at two validation seasons (2022-23 and
2023-24) and the reported test season (2024-25). A setting is chosen on the mean of the two
validation seasons alone, and only then scored on 2024-25, against the paper's setting.

    python analysis/cr_sweep_report.py --audit runs/cr_audit
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

FAMILIES = {
    "depth, SigSIRS": ["sirs_lie2", "sirs_lie3", "sirs_lyn4"],
    "depth, ensemble": ["ens_lie2", "ens_lie3", "ens_lyn4"],
    "lookback, SigSIRS": ["sirs_lb26", "sirs_lb39", "sirs_lb52", "sirs_lb78", "sirs_lb104"],
    "lookback, SigLogODE": ["rde_lb26", "rde_lb39", "rde_lb52", "rde_lb78", "rde_lb104"],
    "lookback, ensemble": ["ens_lb26", "ens_lb39", "ens_lb52", "ens_lb78", "ens_lb104"],
}
DEFAULT = {"depth, SigSIRS": "sirs_lie3", "depth, ensemble": "ens_lie3", "lookback, SigSIRS": "sirs_lb52",
           "lookback, SigLogODE": "rde_lb52", "lookback, ensemble": "ens_lb52"}


def paired(a: pd.Series, b: pd.Series):
    a, b = a.align(b, join="inner")
    t = stats.ttest_rel(a, b).pvalue if len(a) > 1 else float("nan")
    try:
        w = stats.wilcoxon(a, b).pvalue
    except ValueError:
        w = float("nan")
    return float(t), float(w), int((a < b).sum()), len(a)


def per_series(df: pd.DataFrame, tag: str, metric: str = "rmse") -> pd.Series:
    return df[df.tag == tag].set_index("series_id")[metric]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--audit", default="runs/cr_audit")
    a = ap.parse_args()
    A = Path(a.audit)
    rows = []

    ili = pd.read_csv(A / "sweep_ili.csv")
    print("=== ILI, test season (sensitivity; no validation season exists inside the benchmark) ===")
    print("forecast RMSE in raw wILI points (Table 1 scale x 100); MAE alongside")
    for fam, tags in FAMILIES.items():
        ref = per_series(ili, DEFAULT[fam])
        print(f"\n{fam}:")
        for tag in tags:
            if tag not in set(ili.tag):
                continue
            r, m = per_series(ili, tag), per_series(ili, tag, "mae")
            t, w, wins, n = paired(r, ref)
            star = "  <- paper" if tag == DEFAULT[fam] else f"  better on {wins}/{n}, t p={t:.3f}, W p={w:.3f} vs paper"
            print(f"   {tag:10s} RMSE {r.mean():.4f}  MAE {m.mean():.4f}{star}")
            rows.append({"panel": "ILI", "family": fam, "tag": tag, "rmse_test": r.mean(), "mae_test": m.mean(),
                         "better_than_paper_on": wins, "n": n, "t_p": t, "w_p": w})

    fs = {s: pd.read_csv(A / f"sweep_flusurv_{s}.csv") for s in (202230, 202330, 202430)}
    print("\n=== FluSurv-NET: choose on 2022-23 + 2023-24, score on 2024-25 (RMSE per 100k) ===")
    for fam, tags in FAMILIES.items():
        print(f"\n{fam}:")
        cand = {}
        for tag in tags:
            if not all(tag in set(fs[s].tag) for s in fs):
                continue
            v1, v2 = per_series(fs[202230], tag).mean(), per_series(fs[202330], tag).mean()
            te = per_series(fs[202430], tag)
            cand[tag] = (0.5 * (v1 + v2), te)
            print(f"   {tag:10s} val 2022-23 {v1:.3f}  2023-24 {v2:.3f}  mean {0.5 * (v1 + v2):.3f}   test {te.mean():.3f}"
                  + ("  <- paper" if tag == DEFAULT[fam] else ""))
            rows.append({"panel": "FluSurv-NET", "family": fam, "tag": tag, "rmse_val_2022_23": v1,
                         "rmse_val_2023_24": v2, "rmse_val_mean": 0.5 * (v1 + v2), "rmse_test": te.mean()})
        if not cand:
            continue
        chosen = min(cand, key=lambda k: cand[k][0])
        ref = cand[DEFAULT[fam]][1]
        t, w, wins, n = paired(cand[chosen][1], ref)
        print(f"   chosen on validation: {chosen} -> test {cand[chosen][1].mean():.3f} against paper's "
              f"{ref.mean():.3f}" + ("" if chosen == DEFAULT[fam] else
                                     f" (better on {wins}/{n}, t p={t:.3f}, W p={w:.3f})"))
        rows.append({"panel": "FluSurv-NET", "family": fam, "tag": f"CHOSEN={chosen}",
                     "rmse_test": cand[chosen][1].mean(), "better_than_paper_on": wins, "n": n,
                     "t_p": t, "w_p": w})
    out = A / "sweep_report.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
