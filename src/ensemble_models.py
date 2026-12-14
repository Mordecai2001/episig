#!/usr/bin/env python3
"""Combine predictions from two or more SigSIRS-family runs into a cross-architecture ensemble.

Each input run must already contain a per-series ensemble prediction file written by
run_sigsirs.py with --ensemble-seeds, i.e. ``<run_dir>/predictions_ensemble<N>.csv``
(or any predictions CSV with columns series_id, horizon_step, y_true, y_pred, origin_index).

Architecturally diverse models (e.g. the SIRS-ODE decoder and the log-ODE Neural RDE) make
different errors, so a weighted average of their forecasts beats either family's own
seed-ensemble. We report both the EpiNODE "overall benchmark" full-trajectory RMSE fraction
(wILI/100, observed prefix contributes zero error) and the strict forecast-only RMSE.

Example:
  python ensemble_models.py \
    --run runs/best_gate040_ensemble5_repro:0.6 \
    --run runs/rde_8_32_5:0.4 \
    --out runs/ensemble_sirs_rde
"""
from __future__ import annotations

import argparse
import glob
import os
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd


def _find_pred_csv(run_dir: str) -> str:
    cands = sorted(glob.glob(os.path.join(run_dir, "predictions_ensemble*.csv")))
    if cands:
        return cands[-1]
    cands = sorted(glob.glob(os.path.join(run_dir, "predictions_*.csv")))
    if not cands:
        raise FileNotFoundError(f"No predictions CSV found in {run_dir}")
    return cands[-1]


def _parse_run(spec: str) -> Tuple[str, float]:
    if ":" in spec:
        path, w = spec.rsplit(":", 1)
        return path, float(w)
    return spec, 1.0


def metrics_table(df: pd.DataFrame, value_scale: float = 100.0) -> pd.DataFrame:
    rows = []
    for sid, g in df.groupby("series_id"):
        g = g.sort_values("horizon_step")
        yt = g["y_true"].to_numpy(dtype=float)
        yp = g["y_pred"].to_numpy(dtype=float)
        H = len(g)
        origin = int(g["origin_index"].iloc[0])
        total = origin + 1 + H
        err = yp - yt
        fc_rmse = float(np.sqrt(np.mean(err ** 2)))
        rows.append(
            dict(
                series_id=sid,
                fc_rmse=fc_rmse,
                fc_mae=float(np.mean(np.abs(err))),
                fc_rmse_fraction=fc_rmse / value_scale,
                full_series_rmse_fraction=float(np.sqrt(np.sum(err ** 2) / total)) / value_scale,
                peak_time_error=float(abs(int(np.argmax(yp)) - int(np.argmax(yt)))),
                peak_mag_error=float(abs(np.max(yp) - np.max(yt))),
            )
        )
    return pd.DataFrame(rows)


def main(argv: List[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", action="append", required=True,
                   help="run_dir[:weight]; repeat for each model. Weights are renormalised.")
    p.add_argument("--out", default="runs/ensemble", help="Output directory for combined predictions/metrics.")
    args = p.parse_args(argv)

    specs = [_parse_run(s) for s in args.run]
    weights = np.array([w for _, w in specs], dtype=float)
    weights = weights / weights.sum()

    keys = ["series_id", "horizon_step"]
    merged = None
    for j, (run_dir, _) in enumerate(specs):
        path = _find_pred_csv(run_dir)
        d = pd.read_csv(path)[keys + ["y_true", "y_pred", "origin_index"]].copy()
        d = d.rename(columns={"y_pred": f"y_pred_{j}"})
        if merged is None:
            merged = d
        else:
            merged = merged.merge(d[keys + [f"y_pred_{j}"]], on=keys)
        print(f"[{j}] w={weights[j]:.3f}  {path}  ({len(d)} rows)")

    assert merged is not None
    pred_cols = [f"y_pred_{j}" for j in range(len(specs))]
    merged["y_pred"] = (merged[pred_cols].to_numpy() * weights[None, :]).sum(axis=1)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    keep = keys + ["y_true", "y_pred", "origin_index"]
    merged[keep].to_csv(out_dir / "predictions_ensemble.csv", index=False)

    mt = metrics_table(merged)
    mt.to_csv(out_dir / "metrics_ensemble.csv", index=False)

    print("\n=== Cross-architecture ensemble (mean over regions) ===")
    print(f"forecast RMSE (wILI)        : {mt.fc_rmse.mean():.4f}")
    print(f"forecast RMSE fraction      : {mt.fc_rmse_fraction.mean():.5f}")
    print(f"full-trajectory RMSE frac   : {mt.full_series_rmse_fraction.mean():.5f}   <- EpiNODE Fig.9 convention")
    print(f"peak time error (weeks)     : {mt.peak_time_error.mean():.2f}")
    print(f"peak magnitude error (wILI) : {mt.peak_mag_error.mean():.3f}")
    print(f"\nEpiNODE ILI (Figure 9)      : ~0.006 (full-trajectory RMSE fraction)")
    print(f"Wrote {out_dir}/predictions_ensemble.csv and metrics_ensemble.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
