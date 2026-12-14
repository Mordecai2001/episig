#!/usr/bin/env python
"""Write our benchmarks in the CSV format TimeMixer's `custom` loader expects.

TimeMixer (Wang et al., ICLR 2024) is the one deep baseline the benchmark quotes whose released code
has a generic interface: a CSV with a `date` column plus feature columns, a lookback `seq_len` and a
horizon `pred_len`. So it can be run rather than reimplemented, which is why we run it and not the
epidemic-specific ones, whose released code targets a different disease entirely.

Two things have to be right for the comparison to be fair.

First, the split. Dataset_Custom places the first test window at `len - num_test - seq_len`, so
setting `num_test` to the holdout length puts that window exactly at our forecast origin. This script
prints the environment variables the patched loader reads.

Second, the channels. Given many short regional series, the generous setting is multivariate: every
location becomes a channel so the model can borrow strength across them, which is the setting most
likely to flatter it.

    python make_timemixer_data.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

# The model and baseline modules live in src/, one level up from this file.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import run_sigsirs as R

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs" / "timemixer"
LOOKBACK = 52
PANELS = {
    "ili": dict(loader="ili", split=202434, horizon=48, start="2022-07-24"),
    "flusurv": dict(loader="flusurv", split=202430, horizon=42, start="2010-10-03"),
    "hosp_nhsn": dict(loader="hosp_nhsn", split=202330, horizon=39, start="2020-10-04"),
}


def build(name: str) -> None:
    cfg = PANELS[name]
    OUT.mkdir(parents=True, exist_ok=True)
    if cfg["loader"] == "ili":
        df = R.download_fluview_ili(ROOT / "data_cache")
    elif cfg["loader"] == "flusurv":
        df = R.download_flusurv(ROOT / "data_cache")
    else:
        df = R.download_nhsn_flu(ROOT / "data_cache")

    wide = df.pivot(index="time_value", columns="series_id", values="value").sort_index()
    wide = wide[sorted(wide.columns)]

    # TimeMixer needs a rectangular array, which our own pipeline does not: it consumes each series
    # separately and simply skips a location's missing weeks. On NHSN the pivot is ragged at the
    # start, where states had not yet begun reporting, so we begin the panel at the first week every
    # location reports and linearly interpolate the handful of isolated gaps after it. Our models
    # never see an interpolated value; this is an adapter for the baseline's input format.
    first_full = int(wide.notna().all(axis=1).idxmax())
    n_before = int((wide.index < first_full).sum())
    wide = wide.loc[first_full:]
    n_interp = int(wide.isna().sum().sum())
    if n_interp:
        wide = wide.interpolate(limit_direction="both")
    assert not wide.isna().any().any(), "ragged panel remains after trimming and interpolation"
    if n_before or n_interp:
        print(f"   adapter: dropped {n_before} leading ragged rows, "
              f"interpolated {n_interp} isolated cells")

    dates = pd.date_range(cfg["start"], periods=len(wide), freq="7D")
    out = wide.reset_index(drop=True)
    out.insert(0, "date", dates)
    out.to_csv(OUT / f"{name}_wide.csv", index=False)

    n = len(out)
    split_idx = int((wide.index.to_numpy() <= cfg["split"]).sum())
    holdout = n - split_idx
    target = sorted(wide.columns)[0]
    print(f"{name}: rows={n} channels={wide.shape[1]} split_idx={split_idx} "
          f"holdout={holdout} seq_len={LOOKBACK} pred_len={cfg['horizon']}")
    print(f"   TM_NUM_TRAIN={split_idx} TM_NUM_TEST={holdout} "
          f"enc_in={wide.shape[1]} target={target}")
    if holdout != cfg["horizon"]:
        print(f"   NOTE holdout {holdout} != protocol horizon {cfg['horizon']}")
    (OUT / f"{name}_split.txt").write_text(
        f"rows={n}\nchannels={wide.shape[1]}\nTM_NUM_TRAIN={split_idx}\n"
        f"TM_NUM_TEST={holdout}\nseq_len={LOOKBACK}\npred_len={cfg['horizon']}\n"
        f"target={target}\n", encoding="utf-8")


def main() -> int:
    for nm in PANELS:
        build(nm)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
