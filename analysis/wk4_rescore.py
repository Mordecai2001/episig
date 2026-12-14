#!/usr/bin/env python
"""Rolling 1 to 4 week-ahead scores, against the observed series.

The rolling runs stored their targets on the capped scale, the same convention `stats_audit.py`
replaces for the season-ahead tables. This rescores them by joining each prediction to the
observed value at its own epiweek, and recomputes the two free baselines over exactly the origins
the models were evaluated at, so every row of the near-term tables shares one convention with
every other table in the paper.

    python wk4_rescore.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
WK4 = ROOT / "runs" / "wk4"
CACHE = ROOT / "data_cache" / "processed"
SEASON = 52

PANELS = {
    "ILI": dict(cache="fluview_wili_202230_202530_hhs1-hhs2-hhs3-hhs4-hhs5-hhs6-hhs7-hhs8-hhs9-hhs10.csv",
                scale=100.0, models={"SigLogODE": "W_ili_rde.csv", "SigSIRS": "W_ili_sirs.csv",
                                     "EpiGNN": "W_ili_epignn.csv"}),
    "FluSurv-NET": dict(cache="flusurv_rate_overall_201040_202520_CA-CO-CT-GA-MD-MI-MN-NM-NY_albany-NY_rochester-OH-OR-TN-UT.csv",
                        scale=1.0, models={"SigLogODE": "W_flusurv_rde.csv", "SigSIRS": "W_flusurv_sirs.csv",
                                           "EpiGNN": "W_flusurv_epignn.csv"}),
    "NHSN": dict(cache="nhsn_confirmed_admissions_influenza_1d_prop_state_20201001_20240426_51geos.csv",
                 scale=1.0, models={"SigLogODE (no anchor)": "W_nhsn_rde.csv",
                                    "SigSIRS (no anchor)": "W_nhsn_sirs.csv",
                                    "SigLinear": "W_nhsn_siglinear.csv"}),
}


def series_maps(cache_file: str):
    d = pd.read_csv(CACHE / cache_file)
    obs, idx = {}, {}
    for sid, g in d.groupby("series_id"):
        g = g.sort_values("time_value")
        obs[str(sid)] = dict(zip(g.time_value.astype(int), g.value.astype(float)))
        idx[str(sid)] = list(g.time_value.astype(int))
    return obs, idx


def main() -> int:
    out_rows = []
    for panel, cfg in PANELS.items():
        obs, grid = series_maps(cfg["cache"])
        scale = cfg["scale"]
        frames = {}
        for label, fn in cfg["models"].items():
            p = WK4 / fn
            if not p.exists():
                continue
            d = pd.read_csv(p)
            d = d[d.horizon_step <= 4].copy()
            if "time_value" not in d.columns:
                # the SigLinear runner stored origin_index only, so recover the epiweek from the grid
                d["time_value"] = [grid[str(s)][int(o) + int(h)]
                                   for s, o, h in zip(d.series_id, d.origin_index, d.horizon_step)]
                d["origin_time_value"] = [grid[str(s)][int(o)]
                                          for s, o in zip(d.series_id, d.origin_index)]
            d["y_obs"] = [obs[str(s)][int(t)] for s, t in zip(d.series_id, d.time_value)]
            frames[label] = d

        # the two free baselines, over exactly the origins the models were scored at
        ref = next(iter(frames.values()))
        base = {"persistence": [], "seasonal naive": []}
        rows = ref[["series_id", "horizon_step", "time_value", "origin_time_value", "y_obs"]].copy()
        pers, snaive = [], []
        for s, h, ot in zip(rows.series_id, rows.horizon_step, rows.origin_time_value):
            g = grid[str(s)]
            oi = g.index(int(ot))
            pers.append(obs[str(s)][g[oi]])
            j = oi + int(h) - SEASON
            snaive.append(obs[str(s)][g[j]] if j >= 0 else obs[str(s)][g[oi]])
        rows["persistence"] = pers
        rows["seasonal naive"] = snaive

        for label, d in frames.items():
            for h in (1, 2, 3, 4):
                sub = d[d.horizon_step == h]
                out_rows.append(dict(panel=panel, model=label, h=h,
                                     rmse=float(np.sqrt(np.mean((sub.y_pred - sub.y_obs) ** 2)) / scale)))
        for label in ("persistence", "seasonal naive"):
            for h in (1, 2, 3, 4):
                sub = rows[rows.horizon_step == h]
                out_rows.append(dict(panel=panel, model=label, h=h,
                                     rmse=float(np.sqrt(np.mean((sub[label] - sub.y_obs) ** 2)) / scale)))
        print(f"{panel}: {len(ref)} scored forecasts per model, "
              f"{ref.origin_time_value.nunique()} origins, {ref.series_id.nunique()} locations")

    t = pd.DataFrame(out_rows)
    piv = t.pivot_table(index=["panel", "model"], columns="h", values="rmse")
    piv["avg"] = piv.mean(axis=1)
    fmt = "{:.4f}" if True else None
    for panel in PANELS:
        print()
        print(f"=== {panel} ===")
        sub = piv.loc[panel].sort_values("avg")
        print(sub.round(4).to_string())
    out = ROOT / "runs" / "audit"
    out.mkdir(parents=True, exist_ok=True)
    piv.round(6).to_csv(out / "wk4_observed.csv")
    print(f"\nwrote {out/'wk4_observed.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
