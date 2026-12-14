#!/usr/bin/env python
"""Score TimeMixer's dumped forecasts under this paper's metric, on every panel.

TimeMixer is run from its official repository rather than reimplemented, so its forecasts arrive as
arrays instead of through `compare_baselines.py`. This puts them on the same footing as every other
model: forecast-only RMSE and MAE per location against the observed series, then a paired test
against ours over locations.

On seeds. Our models are five-seed prediction ensembles, so a single TimeMixer run would give us more
seeds than we give it. We therefore run it at five seeds and report the five-seed prediction ensemble,
which is our protocol applied unchanged to it. We considered reporting its best single seed instead, on
the grounds that this is the most generous reading available, and rejected it: choosing a seed by
held-out RMSE is test-set selection, and it would credit the baseline with an oracle no one has at
forecast time. The per-seed values, the seed mean and standard deviation, and the best seed are all
recorded here and reported in the appendix, including the one panel where the best seed beats us.

Fixed-seed reruns are not assumed to be reproducible, because on FluSurv-NET they are not. Two runs of
the same command at seed 2021 land at 3.27 and 3.42, while ILI and NHSN reproduce to within 1e-6. The
panel with the most training windows and a patience-30 early stop can stop at a different epoch, so a
single reported figure for this model is unstable at the second decimal even with the seed pinned. An
earlier unseeded dump is scored alongside the seeded ones when present, to keep that visible.

Two further traps are guarded rather than assumed away.

`Dataset_Custom.__read_data__` reorders the CSV columns to `['date'] + (all except target) +
[target]`, and the CSV itself is written in sorted-name order, so the channel axis of a dumped array
is neither the file order nor the numeric one. Scoring against the wrong order produces a plausible
but wrong number, so this script reconstructs their order and asserts that their own `true` array
matches our observed series before scoring anything.

Predictions are clipped at zero, as they are for the other baselines, because the targets are
non-negative rates and clipping can only help the model being scored.

    python score_timemixer.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
TM = ROOT / "runs" / "timemixer"
CACHE = ROOT / "data_cache" / "processed"
SEEDS = (2021, 2022, 2023, 2024, 2025)
DEFAULT_SEED = 2021          # TimeMixer's own hardcoded fix_seed

PANELS = {
    "ili": dict(target="hhs1", scale=100.0, cmp="S5_ili",
                cache="fluview_wili_202230_202530_hhs1-hhs2-hhs3-hhs4-hhs5-hhs6-hhs7-hhs8-hhs9-hhs10.csv",
                ours="SigSIRS+NeuralRDE ensemble (ours)"),
    "flusurv": dict(target="CA", scale=1.0, cmp="S5_flusurv",
                    cache=("flusurv_rate_overall_201040_202520_CA-CO-CT-GA-MD-MI-MN-NM-"
                           "NY_albany-NY_rochester-OH-OR-TN-UT.csv"),
                    ours="SigSIRS (ours)"),
    "hosp_nhsn": dict(target="ak", scale=1.0, cmp="S5_nhsn",
                      cache=("nhsn_confirmed_admissions_influenza_1d_prop_state_"
                             "20201001_20240426_51geos.csv"),
                      ours="Ridge-on-signatures"),
}


def load_obs(cfg: dict, n: int):
    raw = pd.read_csv(CACHE / cfg["cache"])
    wide = raw.pivot(index="time_value", columns="series_id", values="value").sort_index()
    cols = sorted(wide.columns)
    order = [c for c in cols if c != cfg["target"]] + [cfg["target"]]
    return cols, order, wide[order].to_numpy()[-n:]


def per_region(pred: np.ndarray, obs: np.ndarray, order, cols, scale: float):
    rmse = pd.Series({r: float(np.sqrt(((pred[:, j] - obs[:, j]) ** 2).mean()) / scale)
                      for j, r in enumerate(order)}).reindex(cols)
    mae = pd.Series({r: float(np.abs(pred[:, j] - obs[:, j]).mean() / scale)
                     for j, r in enumerate(order)}).reindex(cols)
    return rmse, mae


def score(panel: str) -> dict | None:
    cfg = PANELS[panel]
    avail = {sd: TM / f"{panel}_s{sd}" for sd in SEEDS}
    avail = {sd: d for sd, d in avail.items() if (d / "pred_raw.npy").exists()}
    if not avail:
        print(f"[skip] {panel}: no seed dumps found")
        return None

    first = next(iter(avail.values()))
    n = int(np.load(first / "pred_raw.npy")[0].shape[0])
    cols, order, obs = load_obs(cfg, n)

    preds = {}
    for sd, d in avail.items():
        t = np.load(d / "true_raw.npy")[0]
        drift = float(np.abs(t - obs).max())
        assert drift < 1e-3, f"{panel} seed {sd}: alignment wrong (drift {drift:.2e})"
        preds[sd] = np.clip(np.load(d / "pred_raw.npy")[0], 0.0, None)

    per_seed = {sd: float(per_region(p, obs, order, cols, cfg["scale"])[0].mean())
                for sd, p in preds.items()}

    # The reported figure is the five-seed prediction ensemble: our protocol, applied to it unchanged.
    rep_pred = np.clip(np.mean(list(preds.values()), axis=0), 0.0, None)
    rep_rmse, rep_mae = per_region(rep_pred, obs, order, cols, cfg["scale"])

    # An earlier unseeded dump of the same command, kept to show fixed-seed run-to-run drift.
    orig = TM / panel / "pred_raw.npy"
    orig_rmse = None
    if orig.exists():
        p0 = np.clip(np.load(orig)[0], 0.0, None)
        if p0.shape == rep_pred.shape:
            orig_rmse = float(per_region(p0, obs, order, cols, cfg["scale"])[0].mean())

    cmp = pd.read_csv(ROOT / "runs" / cfg["cmp"] / "comparison_per_region.csv")
    piv = cmp.pivot(index="series_id", columns="model", values="rmse").reindex(cols) / cfg["scale"]
    ours = piv[cfg["ours"]]

    t_p = float(stats.ttest_rel(ours, rep_rmse).pvalue)
    w_p = float(stats.wilcoxon(ours, rep_rmse).pvalue)
    vals = np.array(list(per_seed.values()), dtype=float)
    best = min(per_seed, key=per_seed.get)
    drift = "n/a" if orig_rmse is None else f"{abs(orig_rmse - per_seed[DEFAULT_SEED]):.5f}"
    print(f"{panel}: {len(preds)} seeds | REPORTED 5-seed ensemble {rep_rmse.mean():.5f} | "
          f"seed mean {vals.mean():.5f} sd {vals.std(ddof=1):.5f} | "
          f"best seed {best} {per_seed[best]:.5f} | worst {max(vals):.5f}")
    print(f"   seed {DEFAULT_SEED} rerun drift vs earlier unseeded dump: {drift}")
    print(f"   reported vs ours ({cfg['ours']}) {ours.mean():.5f}: "
          f"wins {int((ours < rep_rmse).sum())}/{len(cols)}  t p={t_p:.4f}  wilcoxon p={w_p:.4f}")
    if per_seed[best] < ours.mean():
        print(f"   NOTE: its best seed ({per_seed[best]:.5f}) beats ours ({ours.mean():.5f}); "
              "the appendix must say so")

    out = ROOT / "runs" / "audit"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"series_id": cols, "rmse": rep_rmse.values, "mae": rep_mae.values}).to_csv(
        out / f"timemixer_{panel}.csv", index=False)
    pd.DataFrame({"seed": list(per_seed), "rmse": list(per_seed.values())}).to_csv(
        out / f"timemixer_{panel}_perseed.csv", index=False)
    return dict(panel=panel, n_seeds=len(preds), reported_ensemble=float(rep_rmse.mean()),
                seed_mean=float(vals.mean()), seed_sd=float(vals.std(ddof=1)),
                best_seed=best, best=per_seed[best], worst=float(vals.max()),
                default_seed_run=per_seed[DEFAULT_SEED], earlier_unseeded_run=orig_rmse,
                ours=float(ours.mean()), t_p=t_p, w_p=w_p)


def main() -> int:
    rows = [r for r in (score(p) for p in PANELS) if r]
    if not rows:
        return 1
    t = pd.DataFrame(rows)
    print()
    print(t.round(5).to_string(index=False))
    t.to_csv(ROOT / "runs" / "audit" / "timemixer_seeds.csv", index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
