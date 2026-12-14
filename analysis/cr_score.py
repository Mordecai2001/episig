#!/usr/bin/env python
"""Score sweep runs against the observed series, the convention of every table in the paper.

    python analysis/cr_score.py --dataset flusurv --split-epiweek 202330 --horizon 42 \
        --run sirs_lie2=runs/CR_flusurv_sirs_lie2_lb52_202330 \
        --blend ens_lb52=runs/CR_..._sirs:runs/CR_..._rde:0.6 \
        --out runs/cr_audit/flusurv_202330.csv

Each --run is TAG=RUN_DIR, scored from the run's predictions_ensemble5.csv. Each --blend is
TAG=SIRS_DIR:RDE_DIR:W, the prediction average W*SigSIRS + (1-W)*SigLogODE. Predictions are joined
to the observed values of the same forecast window, and the epiweeks are asserted to line up before
anything is scored. One row per (tag, series) is written, with the paper's forecast-only RMSE and MAE.
"""
from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import compare_baselines as CB  # noqa: E402
import run_sigsirs as R  # noqa: E402


def observed_windows(dataset: str, split_epiweek: int, horizon: int):
    cfg = CB.DATASET_CONFIG[dataset]
    series = CB.load_series(cfg["loader"], split_epiweek or cfg["split_epiweek"], "", horizon)
    cases = R.build_eval_cases(series, CB.LOOKBACK, "clock_lie3", 1e-4,
                               season_length=CB.SEASON, series_features=False)
    out = {}
    for c in cases:
        H = len(c.Y_norm)
        out[c.series.series_id] = (np.asarray(c.series.time_value[c.origin + 1 : c.origin + 1 + H]).astype(int),
                                   CB.observed_truth(c))
    return out, float(cfg["full_scale"])


def predictions(run_dir: str) -> pd.DataFrame:
    cands = sorted(glob.glob(f"{run_dir}/predictions_ensemble*.csv"))
    if not cands:
        raise FileNotFoundError(f"no predictions_ensemble*.csv in {run_dir}")
    return pd.read_csv(cands[-1])


def score_frame(tag: str, d: pd.DataFrame, truth, full_scale: float) -> pd.DataFrame:
    rows = []
    for sid, g in d.groupby("series_id"):
        g = g.sort_values("horizon_step")
        tv, yt = truth[str(sid)]
        n = len(g)
        assert np.array_equal(g.time_value.to_numpy(int), tv[:n]), f"{tag}/{sid}: epiweeks do not line up"
        total_len = int(g["origin_index"].iloc[0]) + 1 + n
        rows.append({"tag": tag, "series_id": sid,
                     **CB.fc_metrics(yt[:n], g.y_pred.to_numpy(float), total_len, full_scale=full_scale)})
    return pd.DataFrame(rows)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=list(CB.DATASET_CONFIG))
    ap.add_argument("--split-epiweek", type=int, default=0)
    ap.add_argument("--horizon", type=int, default=0)
    ap.add_argument("--run", action="append", default=[])
    ap.add_argument("--blend", action="append", default=[])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    truth, full_scale = observed_windows(a.dataset, a.split_epiweek, a.horizon)
    frames = []
    for spec in a.run:
        tag, run = spec.split("=", 1)
        if not glob.glob(f"{run}/predictions_ensemble*.csv"):
            print(f"  MISSING {tag}: {run}")
            continue
        frames.append(score_frame(tag, predictions(run), truth, full_scale))
    for spec in a.blend:
        tag, rest = spec.split("=", 1)
        sirs, rde, w = rest.rsplit(":", 2)
        if not (glob.glob(f"{sirs}/predictions_ensemble*.csv") and glob.glob(f"{rde}/predictions_ensemble*.csv")):
            print(f"  MISSING {tag}")
            continue
        p, q = predictions(sirs), predictions(rde)
        m = p.merge(q[["series_id", "horizon_step", "y_pred"]], on=["series_id", "horizon_step"],
                    suffixes=("", "_rde"), validate="one_to_one")
        assert len(m) == len(p) == len(q), f"{tag}: the two runs do not cover the same forecasts"
        m["y_pred"] = float(w) * m.y_pred + (1.0 - float(w)) * m.y_pred_rde
        frames.append(score_frame(tag, m, truth, full_scale))
    out = pd.concat(frames, ignore_index=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.out, index=False)
    summ = out.groupby("tag").agg(rmse=("rmse", "mean"), mae=("mae", "mean"), n=("rmse", "size"))
    print(summ.round(5).to_string())
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
