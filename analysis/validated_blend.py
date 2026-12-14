#!/usr/bin/env python
"""Choose the SigSIRS/SigLogODE blend weight on earlier seasons only, then score it on the next one.

The paper fixes the weight at 0.6 on ILI and never refits it. A reviewer asked whether choosing it
per target would help. FluSurv-NET has six retrained backtest seasons, so the weight for each season
can be chosen on the seasons before it, which never sees the season being scored. Two rules are
reported, the previous season alone and all previous seasons pooled. Both are compared with the
fixed 0.6 and with the oracle weight chosen on the scored season itself, which bounds what any
selection rule could gain.

Every season is scored against the observed series over its 42-week window. As a check, the w=1 and
w=0.6 columns must reproduce the SigSIRS and ensemble rows of the paper's backtest table.

    python analysis/validated_blend.py --runs-root ~/episig/runs --out runs/cr_audit/validated_blend.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import cr_score as S  # noqa: E402

SPLITS = [201830, 201930, 202130, 202230, 202330, 202430]
SEASON = {201830: "2018-19", 201930: "2019-20", 202130: "2021-22",
          202230: "2022-23", 202330: "2023-24", 202430: "2024-25"}
WEIGHTS = np.round(np.arange(0.0, 1.0001, 0.1), 2)
# The paper's backtest table (SigSIRS, ensemble) for the reproduction check.
PAPER = {201830: (2.98, 3.44), 201930: (1.70, 1.82), 202130: (0.74, 0.71),
         202230: (3.16, 3.34), 202330: (2.87, 2.61), 202430: (3.20, 3.33)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs-root", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    root = Path(a.runs_root).expanduser()

    sweep = {}
    for s in SPLITS:
        truth, fs = S.observed_windows("flusurv", s, 42)
        p = S.predictions(str(root / f"BT_flusurv_sirs_{s}"))
        q = S.predictions(str(root / f"BT_flusurv_rde_{s}"))
        m = p.merge(q[["series_id", "horizon_step", "y_pred"]], on=["series_id", "horizon_step"],
                    suffixes=("", "_rde"), validate="one_to_one")
        row = {}
        for w in WEIGHTS:
            d = m.copy()
            d["y_pred"] = w * d.y_pred + (1.0 - w) * d.y_pred_rde
            row[float(w)] = float(S.score_frame(f"w{w}", d, truth, fs).rmse.mean())
        sweep[s] = row
        ps, pe = PAPER[s]
        print(f"{SEASON[s]}: w=1 {row[1.0]:.3f} (paper {ps:.2f})   w=0.6 {row[0.6]:.3f} (paper {pe:.2f})")
        assert abs(row[1.0] - ps) < 0.006 and abs(row[0.6] - pe) < 0.006, "backtest does not reproduce"

    sw = pd.DataFrame(sweep).T
    sw.index.name = "split"
    out_rows = []
    for i, s in enumerate(SPLITS[1:], start=1):
        prev = SPLITS[i - 1]
        w_prev = float(sw.loc[prev].idxmin())
        w_pool = float(sw.loc[SPLITS[:i]].mean(axis=0).idxmin())
        w_orc = float(sw.loc[s].idxmin())
        out_rows.append({"season": SEASON[s], "w_prev": w_prev, "rmse_prev": sw.loc[s, w_prev],
                         "w_pooled": w_pool, "rmse_pooled": sw.loc[s, w_pool],
                         "rmse_fixed_0.6": sw.loc[s, 0.6], "w_oracle": w_orc, "rmse_oracle": sw.loc[s, w_orc],
                         "rmse_sirs_only": sw.loc[s, 1.0], "rmse_logode_only": sw.loc[s, 0.0]})
    res = pd.DataFrame(out_rows)
    mean = res.drop(columns="season").mean()
    print("\nweight chosen on earlier seasons, scored on the next (forecast RMSE per 100k):")
    print(res.round(3).to_string(index=False))
    print("\nmean over the five scored seasons:")
    print(mean[["rmse_prev", "rmse_pooled", "rmse_fixed_0.6", "rmse_oracle", "rmse_sirs_only"]].round(3).to_string())
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(a.out, index=False)
    sw.to_csv(str(a.out).replace(".csv", "_sweeps.csv"))
    print(f"\nwrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
