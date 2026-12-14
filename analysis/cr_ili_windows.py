#!/usr/bin/env python
"""Write the cached ILI files for the benchmark window shifted back one and two years.

The servers are offline, so the shifted windows are cut from the cached 201040 to 202530 FluView
file rather than downloaded. The script first proves that cutting that file at the published
window (202230 to 202530) reproduces the benchmark's own cached file value for value, then writes
the two shifted files under the names run_sigsirs.py looks for.

    python analysis/cr_ili_windows.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

P = Path("data_cache/processed")
REG = "hhs1-hhs2-hhs3-hhs4-hhs5-hhs6-hhs7-hhs8-hhs9-hhs10"
LONG = P / f"fluview_wili_201040_202530_{REG}.csv"


def cut(df: pd.DataFrame, a: int, b: int) -> pd.DataFrame:
    return df[(df.time_value >= a) & (df.time_value <= b)].reset_index(drop=True)


def main() -> int:
    long = pd.read_csv(LONG)
    bench = pd.read_csv(P / f"fluview_wili_202230_202530_{REG}.csv")
    mine = cut(long, 202230, 202530)
    key = ["series_id", "time_value"]
    m = bench[key + ["value"]].merge(mine[key + ["value"]], on=key, suffixes=("_bench", "_cut"))
    assert len(m) == len(bench) == len(mine), (len(m), len(bench), len(mine))
    diff = float(np.abs(m.value_bench - m.value_cut).max())
    print(f"published window cut from the long file: {len(mine)} rows, max |difference| {diff:.2e}")
    assert diff < 1e-9, "the long file does not reproduce the benchmark window"
    for a, b in [(202130, 202430), (202030, 202330)]:
        w = cut(long, a, b)
        n = w.groupby("series_id").size()
        out = P / f"fluview_wili_{a}_{b}_{REG}.csv"
        w.to_csv(out, index=False)
        print(f"wrote {out.name}: {len(w)} rows, weeks per region {n.min()} to {n.max()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
