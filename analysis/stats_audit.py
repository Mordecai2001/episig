#!/usr/bin/env python
"""Provenance for every comparative number the paper reports.

Three jobs.

1. Truth convention. `build_series_data` clips the normalized target at 0.95 of the per-series
   scale, so a held-out observation above 0.95 x scale is truncated. Training against a capped
   target is a normalization choice; scoring against it is not, because it credits a model for
   missing the top of a peak the cap removed. This script reports how many observations the cap
   touches on each panel and confirms that the reported tables are scored against the observed
   series (`compare_baselines.py --truth observed`).

2. EpiNODE per-region metrics, seed-ensembled from its released code's own prediction dumps, for
   each control variant. Seed-ensembling means averaging predictions across seeds before scoring,
   which is the convention the benchmark uses and which we apply to both sides.

3. Paired tests over locations for every headline comparison. Locations are the unit of
   observation, the two models see the same location, so the paired t-test and the Wilcoxon
   signed-rank test are the right instruments. A ten-region mean difference means little without
   them.

Usage
    python stats_audit.py                        # uses the default dump path
    EPI_DUMPS=/path/to/ResultsDump python stats_audit.py
"""
from __future__ import annotations

import glob
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from scipy import stats

# The model and baseline modules live in src/, one level up from this file.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import run_sigsirs as R

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs" / "audit"
DEFAULT_DUMPS = Path(
    os.environ.get("EPI_DUMPS", "ResultsDump")
)
# EpiNODE's loader splits at int(0.7*len)-1 and scores the tail from there.
EPI_FRAC = 0.7
EPI_VARIANTS = {
    "as_published": "",
    "causal_C": "_causal3",
    "causal_C52": "_causal4",
    "causal_masked": "_causal",
    # The decomposition control removed outright: all three channels identically zero, so the latent
    # ODE runs with no exogenous control. This separates "the control leaks" from "the control
    # contributes nothing once it cannot see the forecast window".
    "no_control": "_nocontrol",
}
REGIONS = [f"Region{i}" for i in range(1, 11)]
HHS = [f"hhs{i}" for i in range(1, 11)]

PANELS = {
    "ili": dict(loader="ili", split=202434, regions="", scale=100.0),
    "flusurv": dict(loader="flusurv", split=202430, regions="", scale=1.0),
    "hosp_nhsn": dict(loader="hosp_nhsn", split=202330, regions="", scale=1.0),
}


# ---------------------------------------------------------------------------
# 1. How far does the 0.95 cap reach into each held-out season?
# ---------------------------------------------------------------------------
def cap_audit_from_cache() -> pd.DataFrame:
    """Same computation as build_series_data, read straight off the processed caches."""
    cache = ROOT / "data_cache" / "processed"
    specs = [
        ("ILI", "fluview_wili_202230_202530_hhs1-hhs2-hhs3-hhs4-hhs5-hhs6-hhs7-hhs8-hhs9-hhs10.csv", 202434),
        ("ILI-nat", "fluview_wili_202230_202530_nat.csv", 202434),
        ("FluSurv", "flusurv_rate_overall_201040_202520_CA-CO-CT-GA-MD-MI-MN-NM-NY_albany-NY_rochester-OH-OR-TN-UT.csv", 202430),
        ("NHSN", "nhsn_confirmed_admissions_influenza_1d_prop_state_20201001_20240426_51geos.csv", 202330),
    ]
    rows = []
    for name, fn, split in specs:
        d = pd.read_csv(cache / fn)
        if "series_id" not in d.columns:
            d["series_id"] = name
        tot = n = 0
        worst = 0.0
        hit: List[str] = []
        for sid, g in d.groupby("series_id"):
            g = g.sort_values("time_value")
            y = g["value"].to_numpy(float)
            tv = g["time_value"].to_numpy(np.int64)
            si = max(2, min(int((tv <= split).sum()), len(y) - 2))
            scale = max(1.0, 1.25 * float(np.nanmax(y[:si])))
            ho = y[si:]
            c = ho > 0.95 * scale
            tot += len(ho)
            n += int(c.sum())
            if c.any():
                hit.append(str(sid))
                worst = max(worst, float((ho - 0.95 * scale)[c].max()))
        rows.append(dict(panel=name, holdout_points=tot, capped=n,
                         pct=100.0 * n / max(tot, 1), locations=",".join(hit),
                         worst_truncation=round(worst, 3)))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 2. EpiNODE, seed-ensembled per region, from its own dumps.
# ---------------------------------------------------------------------------
def epinode_metrics(dumps: Path) -> pd.DataFrame:
    """Seed-ensemble EpiNODE's own dumps over exactly the window its own metric scored.

    The scored window length is `forecast_len` from the released code's metrics.json, not a
    fraction we recompute: EpiNODE's loader starts each region at its own 2022 minimum, so the
    window is 48 to 51 steps depending on the region. Taking it from their file rather than
    re-deriving it is what makes the reproduction exact.
    """
    import json
    rows = []
    for vname, suffix in EPI_VARIANTS.items():
        for i, reg in enumerate(REGIONS + ["National"]):
            tag = reg + suffix
            ds = sorted(glob.glob(str(dumps / tag / "seed_*" / f"flu-multi_split_{EPI_FRAC:.2f}")))
            if not ds:
                continue
            preds, trues, flens, own = [], [], [], []
            for d in ds:
                it = np.load(os.path.join(d, "I_true.npy"))
                ip = np.load(os.path.join(d, "I_pred.npy"))
                it = it[:, 1] if it.ndim == 2 else it
                ip = ip[:, 1] if ip.ndim == 2 else ip
                mj = json.load(open(os.path.join(d, "metrics.json")))
                preds.append(np.asarray(ip, float))
                trues.append(np.asarray(it, float))
                flens.append(int(mj["forecast_len"]))
                own.append(float(mj["rmse"]))
            n = min(len(x) for x in preds)
            flen = min(flens)
            split = n - flen
            Pm = np.stack([x[:n] for x in preds])
            true = trues[0][:n][split:]
            # sanity: our per-seed recomputation must reproduce their own reported rmse
            per_seed = [float(np.sqrt(np.mean((Pm[k][split:] - true) ** 2))) for k in range(len(ds))]
            drift = max(abs(a - b) for a, b in zip(per_seed, own))
            P = Pm.mean(axis=0)[split:]
            rows.append(dict(
                model=f"EpiNODE {vname}", variant=vname, n_seeds=len(ds),
                series_id="nat" if reg == "National" else f"hhs{i + 1}",
                forecast_len=flen, per_seed_recompute_drift=drift,
                rmse=float(np.sqrt(np.mean((P - true) ** 2))),
                mae=float(np.mean(np.abs(P - true))),
                peak_time_error=float(abs(int(np.argmax(P)) - int(np.argmax(true)))),
                peak_mag_error=float(abs(P.max() - true.max())),
            ))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 3. Paired tests.
# ---------------------------------------------------------------------------
def paired(a: pd.Series, b: pd.Series, la: str, lb: str, metric: str) -> Dict[str, object]:
    idx = a.index.intersection(b.index)
    x, y = a.reindex(idx).astype(float), b.reindex(idx).astype(float)
    t_p = float(stats.ttest_rel(x, y).pvalue)
    w_p = float(stats.wilcoxon(x, y).pvalue) if len(idx) >= 6 else float("nan")
    # The p-values are stored at full precision. multiplicity.py adjusts them by Holm-Bonferroni and
    # Benjamini-Hochberg, and rounding before an adjustment that multiplies by up to the family size
    # moves the adjusted value (before 13 Dec 2026 they were rounded to four decimals here). Round only
    # when printing.
    return dict(metric=metric, model=la, reference=lb, n=len(idx),
                mean_model=round(float(x.mean()), 5), mean_ref=round(float(y.mean()), 5),
                pct_better=round(100.0 * (y.mean() - x.mean()) / y.mean(), 1),
                wins=int((x < y).sum()), t_p=t_p, wilcoxon_p=w_p)


def per_region(path: Path, metric: str = "rmse") -> pd.DataFrame:
    d = pd.read_csv(path)
    return d.pivot(index="series_id", columns="model", values=metric)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    dumps = DEFAULT_DUMPS
    print("=" * 78)
    print("1. Reach of the 0.95 target cap into each held-out season")
    print("=" * 78)
    caps = cap_audit_from_cache()
    print(caps.to_string(index=False))
    caps.to_csv(OUT / "cap_audit.csv", index=False)

    print()
    print("=" * 78)
    print("2. EpiNODE, seed-ensembled per region from its released code's dumps")
    print("=" * 78)
    stored = OUT / "epinode_perregion.csv"
    if not dumps.exists() and stored.exists():
        # The released code ships the per-region EpiNODE metrics this step computed, not the raw dumps.
        # Read them, so the paired tests below keep their EpiNODE rows rather than silently losing them.
        print(f"  no dumps at {dumps}: reading the stored per-region metrics {stored}")
        epi = pd.read_csv(stored)
    elif not dumps.exists():
        print(f"  [skip] no dumps at {dumps}")
        epi = pd.DataFrame()
    else:
        epi = epinode_metrics(dumps)
        epi.to_csv(OUT / "epinode_perregion.csv", index=False)
        piv = epi[epi.series_id != "nat"].pivot(index="series_id", columns="variant", values="rmse")
        piv = piv.reindex(HHS)
        summary = piv.mean().to_frame("ten_region_mean_rmse")
        nat = epi[epi.series_id == "nat"].set_index("variant").rmse
        summary["national_rmse"] = nat
        summary["forecast_len"] = epi.groupby("variant").forecast_len.apply(
            lambda s: f"{int(s.min())} to {int(s.max())}")
        print(piv.round(5).to_string())
        print()
        print(summary.round(5).to_string())

    print()
    print("=" * 78)
    print("3. Paired tests over locations, scored on the observed series")
    print("=" * 78)
    tests: List[Dict[str, object]] = []
    ili = ROOT / "runs" / "W_cmp_ili_observed" / "comparison_per_region.csv"
    if ili.exists() and not epi.empty:
        for metric in ("rmse", "mae"):
            ours = per_region(ili, metric)
            ens = ours["SigSIRS+NeuralRDE ensemble (ours)"]
            for variant in ("as_published", "causal_C", "causal_C52", "causal_masked"):
                e = epi[(epi.variant == variant) & (epi.series_id != "nat")]
                if e.empty:
                    continue
                ref = e.set_index("series_id")[metric] * 100.0  # wILI points, as our tables are
                tests.append(paired(ens, ref, "EpiSig ensemble", f"EpiNODE {variant}", metric))
            tests.append(paired(ens, ours["seasonal_naive"], "EpiSig ensemble", "seasonal naive", metric))

    fl = ROOT / "runs" / "W_cmp_flusurv_observed" / "comparison_per_region.csv"
    if fl.exists():
        p = per_region(fl)
        for ref in ("seasonal_naive", "Ridge-on-signatures", "NeuralRDE (ours)", "climatology",
                    "LSTM-seq2seq"):
            tests.append(paired(p["SigSIRS (ours)"], p[ref], "FluSurv SigSIRS", ref, "rmse"))

    nh = ROOT / "runs" / "W_cmp_nhsn_observed" / "comparison_per_region.csv"
    if nh.exists():
        p = per_region(nh)
        for ref in ("LSTM-seq2seq", "climatology", "SigSIRS (ours)", "seasonal_naive",
                    "persistence"):
            tests.append(paired(p["Ridge-on-signatures"], p[ref], "NHSN SigLinear", ref, "rmse"))

    td = pd.DataFrame(tests)
    print(td.to_string(index=False))
    td.to_csv(OUT / "paired_tests.csv", index=False)

    print()
    print("=" * 78)
    print("4. Seed sensitivity of the ILI ten-region mean (SigSIRS, 20 seeds)")
    print("=" * 78)
    m20 = ROOT / "runs" / "sirs_20seed" / "metrics_all_seeds.csv"
    if m20.exists():
        m = pd.read_csv(m20)
        mm = m[m.model == "SigSIRS-clock_lie3-anchor"]
        per = mm.groupby("seed").rmse_fraction.mean() * 100.0
        print(f"  per-seed ten-region mean, wILI points: min {per.min():.4f} max {per.max():.4f} "
              f"mean {per.mean():.4f} sd {per.std():.4f} (n={per.nunique()})")
        e20 = m[m.model.str.contains("ensemble20")].rmse_fraction.mean() * 100.0
        print(f"  20-seed ensemble {e20:.4f} against the reported 5-seed ensemble, so a seed set is "
              f"worth about {abs(e20 - 1.019):.4f}")

    print()
    print("=" * 78)
    print("5. Blend-weight sensitivity on ILI (observed truth)")
    print("=" * 78)
    bs = ROOT / "runs" / "W_cmp_ili_observed" / "blend_sweep.csv"
    if bs.exists():
        sw = pd.read_csv(bs)
        print(sw.round(5).to_string(index=False))
        interior = sw[(sw.w_sirs >= 0.3) & (sw.w_sirs <= 0.9)]
        print(f"  every weight in [0.3,0.9] scores {interior.rmse_mean.min():.4f} to "
              f"{interior.rmse_mean.max():.4f}, against {float(sw[sw.w_sirs==1.0].rmse_mean.iloc[0]):.4f} "
              f"for SigSIRS alone and {float(sw[sw.w_sirs==0.0].rmse_mean.iloc[0]):.4f} for SigLogODE alone")

    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
