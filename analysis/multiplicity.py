#!/usr/bin/env python
"""Multiplicity correction over the paper's family of paired location-level tests.

The Evaluation section declares that twenty paired tests appear with no correction.
This script applies Holm-Bonferroni (familywise) and Benjamini-Hochberg (false
discovery rate) to that family and records which claims survive at .05, so the
paper can state the strength of each comparison rather than asserting it.

Writes runs/audit/multiplicity.csv.
"""
import argparse
import os

import numpy as np
import pandas as pd

AUDIT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "runs", "audit")


def holm(p):
    """Holm-Bonferroni step-down adjusted p-values, monotone-enforced."""
    p = np.asarray(p, dtype=float)
    n = p.size
    order = np.argsort(p)
    adj = np.empty(n, dtype=float)
    running = 0.0
    for rank, idx in enumerate(order):
        val = (n - rank) * p[idx]
        running = max(running, val)
        adj[idx] = min(running, 1.0)
    return adj


def bh(p):
    """Benjamini-Hochberg step-up adjusted p-values (FDR), monotone-enforced."""
    p = np.asarray(p, dtype=float)
    n = p.size
    order = np.argsort(p)
    adj = np.empty(n, dtype=float)
    running = 1.0
    for rank in range(n - 1, -1, -1):
        idx = order[rank]
        val = n * p[idx] / (rank + 1)
        running = min(running, val)
        adj[idx] = min(running, 1.0)
    return adj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tests", default=os.path.join(AUDIT, "paired_tests.csv"))
    ap.add_argument("--out", default=os.path.join(AUDIT, "multiplicity.csv"))
    args = ap.parse_args()

    df = pd.read_csv(args.tests)
    n = len(df)
    print(f"family size: {n} paired tests")

    # The Wilcoxon signed-rank test on n paired locations has a discrete null, so its
    # p-value cannot fall below 2/2^n. Report that floor: for ten regions it is .00195,
    # which is why so many ten-region Wilcoxon entries read exactly .002.
    df["wilcoxon_floor"] = 2.0 / (2.0 ** df["n"])

    for col in ("t_p", "wilcoxon_p"):
        df[col + "_holm"] = holm(df[col].values)
        df[col + "_bh"] = bh(df[col].values)

    df["survives_holm_both"] = (df["t_p_holm"] < 0.05) & (df["wilcoxon_p_holm"] < 0.05)
    df["survives_bh_both"] = (df["t_p_bh"] < 0.05) & (df["wilcoxon_p_bh"] < 0.05)
    df["survives_uncorrected_both"] = (df["t_p"] < 0.05) & (df["wilcoxon_p"] < 0.05)

    cols = [
        "metric", "model", "reference", "n", "wins",
        "t_p", "t_p_holm", "t_p_bh",
        "wilcoxon_p", "wilcoxon_p_holm", "wilcoxon_p_bh",
        "wilcoxon_floor",
        "survives_uncorrected_both", "survives_holm_both", "survives_bh_both",
    ]
    out = df[cols].sort_values("t_p").reset_index(drop=True)
    out.to_csv(args.out, index=False)

    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 40)
    print(out.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    print("\n--- summary ---")
    for label, key in (
        ("uncorrected, both tests < .05", "survives_uncorrected_both"),
        ("Holm, both tests < .05", "survives_holm_both"),
        ("BH, both tests < .05", "survives_bh_both"),
    ):
        k = int(out[key].sum())
        print(f"{label}: {k}/{n}")

    print("\nclaims that lose significance under Holm (either test):")
    lost = out[(out["survives_uncorrected_both"] | (out["t_p"] < 0.05) | (out["wilcoxon_p"] < 0.05))
               & ~out["survives_holm_both"]]
    for _, r in lost.iterrows():
        print(f"  {r['metric']:5s} {r['model']} vs {r['reference']}: "
              f"t {r['t_p']:.4f}->{r['t_p_holm']:.4f}, W {r['wilcoxon_p']:.4f}->{r['wilcoxon_p_holm']:.4f}")

    print(f"\nwritten: {args.out}")


if __name__ == "__main__":
    main()
