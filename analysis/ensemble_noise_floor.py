#!/usr/bin/env python
"""Measure the noise floor of a five-seed ensemble, not of a single seed.

The appendix quotes the standard deviation across twenty individual retrainings, but every number in the
paper is a five-seed prediction ensemble, and averaging predictions removes most of that variance. Quoting
the single-seed spread next to ensemble results invites the reader to compare the wrong two quantities: one
seed of SigSIRS ranges wide enough to cover most of Table 1, which says nothing about how stable the
reported ensembles are.

Twenty seeds split into four disjoint groups of five, so four independent five-seed ensembles can be built
and scored. Their spread is the floor that actually applies to the reported numbers. Both RMSE and MAE are
reported, because the paper's one positive ILI margin is an MAE margin and no floor was ever given for it.

    python ensemble_noise_floor.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs" / "sirs_20seed"
HHS = [f"hhs{i}" for i in range(1, 11)]
GROUPS = [(0, 1, 2, 3, 4), (5, 6, 7, 8, 9), (10, 11, 12, 13, 14), (15, 16, 17, 18, 19)]


def load_seed(seed: int) -> pd.DataFrame:
    f = RUN / f"seed_{seed}" / f"predictions_seed{seed}_pooled.csv"
    df = pd.read_csv(f)
    keep = df[df.model.str.startswith("SigSIRS")] if "model" in df.columns else df
    return keep


def score(pred: pd.Series, truth: pd.Series) -> tuple[float, float]:
    """Per-region RMSE and MAE averaged over the ten regions, which is the paper's convention.

    Pooling all site-weeks instead would weight regions by their error magnitude and give a different
    number than Table 1, so the two would not be comparable.
    """
    e = (pred - truth).rename("e").reset_index()
    g = e.groupby("series_id")["e"]
    rmse = g.apply(lambda s: np.sqrt((s ** 2).mean()))
    mae = g.apply(lambda s: s.abs().mean())
    return float(rmse.reindex(HHS).mean()), float(mae.reindex(HHS).mean())


def main() -> int:
    frames = {s: load_seed(s) for s in range(20)}
    first = frames[0]
    tcol, pcol, key = "y_true", "y_pred", ["series_id", "time_value"]

    truth = first.set_index(key)[tcol]
    preds = {s: f.set_index(key)[pcol].reindex(truth.index) for s, f in frames.items()}
    assert all(p.notna().all() for p in preds.values()), "a seed is missing rows"

    per_seed = {s: score(p, truth) for s, p in preds.items()}
    sr = np.array([v[0] for v in per_seed.values()]) * 100
    sm = np.array([v[1] for v in per_seed.values()]) * 100
    print(f"single seeds (n=20), raw wILI points:")
    print(f"   RMSE mean {sr.mean():.3f} sd {sr.std(ddof=1):.3f} range {sr.min():.2f} to {sr.max():.2f}")
    print(f"   MAE  mean {sm.mean():.3f} sd {sm.std(ddof=1):.3f} range {sm.min():.2f} to {sm.max():.2f}")

    ens = []
    for g in GROUPS:
        avg = sum(preds[s] for s in g) / len(g)
        ens.append(score(avg, truth))
    er = np.array([v[0] for v in ens]) * 100
    em = np.array([v[1] for v in ens]) * 100
    print(f"\nfive-seed ensembles (4 disjoint groups), raw wILI points:")
    for g, r, m in zip(GROUPS, er, em):
        print(f"   seeds {g[0]}-{g[-1]}: RMSE {r:.3f}  MAE {m:.3f}")
    print(f"   RMSE mean {er.mean():.3f} sd {er.std(ddof=1):.3f} range {er.min():.2f} to {er.max():.2f}")
    print(f"   MAE  mean {em.mean():.3f} sd {em.std(ddof=1):.3f} range {em.min():.2f} to {em.max():.2f}")
    print(f"\nvariance reduction from ensembling: RMSE sd {sr.std(ddof=1):.3f} -> {er.std(ddof=1):.3f}, "
          f"MAE sd {sm.std(ddof=1):.3f} -> {em.std(ddof=1):.3f}")

    out = ROOT / "runs" / "audit"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"group": [f"{g[0]}-{g[-1]}" for g in GROUPS], "rmse": er, "mae": em}).to_csv(
        out / "ensemble_noise_floor.csv", index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
