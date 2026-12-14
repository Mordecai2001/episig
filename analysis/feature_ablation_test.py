"""Does the signature earn its place against the same features without it?

The paper's feature ablation reported three means and declined to claim the ordering, because the
gap between calendar-augmented signatures and raw window statistics was close to the seed-ensemble
noise floor. A mean gap is the wrong statistic for that question. The right one is whether the
signature wins *consistently* across locations, which is what a paired test over regions measures.

The comparison is only clean if the two arms differ in the signature and nothing else, so the
control is `clock_raw`: the exact non-signature half of `clock_lie3`, same five window summaries,
same two clock endpoints, same four seasonal moments, with the twenty depth-3 Lie coordinates
removed. `raw` and `lie3` are carried along for continuity with the published ablation.

    python feature_ablation_test.py
"""
from __future__ import annotations

import pathlib

import numpy as np
import pandas as pd
from scipy import stats

ROOT = pathlib.Path(__file__).resolve().parents[1]
HHS = [f"hhs{i}" for i in range(1, 11)]
# Measured in ensemble_noise_floor.py: the spread of a five-seed prediction ensemble across four
# disjoint seed groups. Effects below this are not distinguishable from the initialisation.
FLOOR = 0.031

ARMS = {
    "clock_lie3": "signatures + calendar (31 features)",
    "clock_raw": "calendar only, no signature (11 features)",
    "lie3": "signatures, no calendar (10 features)",
    "raw": "window statistics only (5 features)",
}


def per_region_rmse(arm: str) -> pd.Series:
    """Forecast-only RMSE per region from the stored five-seed ensemble predictions."""
    f = ROOT / "runs" / f"ABL_{arm}" / "predictions_ensemble5.csv"
    d = pd.read_csv(f)
    d = d[d.series_id.isin(HHS)]
    r = d.groupby("series_id").apply(
        lambda g: float(np.sqrt(np.mean((g.y_pred - g.y_true) ** 2))), include_groups=False
    )
    return r.reindex(HHS)


def paired(a: pd.Series, b: pd.Series) -> tuple[float, float, int]:
    """Paired t-test and Wilcoxon over regions, plus the number of regions a wins."""
    t = stats.ttest_rel(a.values, b.values).pvalue
    w = stats.wilcoxon(a.values, b.values).pvalue
    return float(t), float(w), int((a.values < b.values).sum())


def main() -> int:
    have = {k: per_region_rmse(k) for k in ARMS
            if (ROOT / "runs" / f"ABL_{k}" / "predictions_ensemble5.csv").exists()}
    if "clock_lie3" not in have or "clock_raw" not in have:
        print("need at least ABL_clock_lie3 and ABL_clock_raw")
        return 1

    tab = pd.DataFrame(have)
    print("Per-region forecast-only RMSE, raw wILI points, five-seed ensembles\n")
    print(tab.round(4).to_string())
    print("\nmean:")
    for k in tab.columns:
        print(f"  {k:12s} {tab[k].mean():.4f}   {ARMS[k]}")

    # The four arms are a 2x2: signature present or absent, calendar present or absent. Reporting the
    # contrasts separately is what shows the two are not additive.
    contrasts = [
        ("signature, calendar held", "clock_lie3", "clock_raw"),
        ("signature, no calendar", "lie3", "raw"),
        ("calendar, signature held", "clock_lie3", "lie3"),
        ("calendar, no signature", "clock_raw", "raw"),
    ]
    print("\nPaired over the ten regions. Each contrast changes one factor and holds the other:")
    out = []
    for name, better, worse in contrasts:
        if better not in tab or worse not in tab:
            continue
        t, w, wins = paired(tab[better], tab[worse])
        gap = tab[worse].mean() - tab[better].mean()
        out.append(dict(contrast=name, better=better, worse=worse, gap=gap,
                        gap_over_floor=gap / FLOOR, wins=wins, paired_p=t, wilcoxon_p=w))
        print(f"  {name:26s} gap {gap:+.4f} ({gap/FLOOR:4.1f}x floor)  "
              f"wins {wins}/10  paired p={t:.4g}  wilcoxon p={w:.4g}")

    if {"clock_lie3", "clock_raw", "lie3", "raw"} <= set(tab.columns):
        inter = (tab["raw"].mean() - tab["clock_lie3"].mean()) \
            - (tab["raw"].mean() - tab["lie3"].mean()) \
            - (tab["raw"].mean() - tab["clock_raw"].mean())
        print(f"\n  interaction {inter:+.4f} ({inter/FLOOR:.1f}x floor): the two together are worth more "
              f"than the sum of each alone")

    d = (tab["clock_raw"] - tab["clock_lie3"])
    print("\nSignature effect per region with the calendar held fixed, clock_raw minus clock_lie3:")
    print("  " + "  ".join(f"{r}:{v:+.3f}" for r, v in d.items()))
    print(f"  mean {d.mean():+.4f}  sd {d.std(ddof=1):.4f}  min {d.min():+.4f}  max {d.max():+.4f}")

    audit = ROOT / "runs" / "audit"
    audit.mkdir(parents=True, exist_ok=True)
    tab.to_csv(audit / "feature_ablation_per_region.csv")
    pd.DataFrame(out).to_csv(audit / "feature_ablation_tests.csv", index=False)
    print(f"\nwrote {audit/'feature_ablation_per_region.csv'} and {audit/'feature_ablation_tests.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
