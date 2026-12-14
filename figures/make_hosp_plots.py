#!/usr/bin/env python3
"""Generate hospitalization figures for the AAAI paper (aaai/figures/*.pdf).

Mirrors make_plots.py but for the FluSurv-NET and NHSN panels. Run after the hospitalization
experiments finish (needs runs/{flusurv,nhsn}_{sirs,rde,ensemble}/predictions_*.csv).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# The model and baseline modules live in src/, one level up from this file.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import run_sigsirs as R

FIG = Path("aaai/FIG")
FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 17, "font.family": "DejaVu Sans", "axes.titlesize": 19,
    "axes.titleweight": "bold", "axes.labelsize": 17, "axes.labelweight": "bold",
    "axes.edgecolor": "#333333", "axes.linewidth": 1.5, "axes.grid": True,
    "grid.color": "#cccccc", "grid.linewidth": 0.9, "grid.alpha": 0.6,
    "xtick.labelsize": 15, "ytick.labelsize": 15,
    "legend.frameon": True, "legend.framealpha": 0.95, "legend.edgecolor": "#bbbbbb",
    "legend.fontsize": 15, "lines.linewidth": 2.8, "lines.markersize": 8,
    "figure.dpi": 150, "savefig.dpi": 600, "savefig.bbox": "tight", "savefig.pad_inches": 0.08,
    "pdf.fonttype": 42, "ps.fonttype": 42,   # embed TrueType, not Type 3 bitmap fonts (arXiv-safe)
})

C_OURS2 = "#3d6fb4"; C_SIRS = "#1b3a6b"; C_RDE = "#e08214"; C_ENS = "#111111"
C_TRUTH = "#111111"; C_NAIVE = "#9aa0a6"

# Canonical runs: deterministic pipeline (runs/C_*). The pre-C_ runs predate the
# cudnn.benchmark determinism fix and are not reproducible; pointing the figures at them would put
# them out of step with the tables.
DATASETS = {
    "flusurv": dict(
        loader=lambda: R.download_flusurv(Path("data_cache")),
        # SigSIRS is the best model on FluSurv, so show it (not the ILI-tuned ensemble).
        pred="runs/C_flusurv_sirs/predictions_ensemble5.csv", pred_label="SigSIRS (ours)",
        short="SigSIRS",
        sirs="runs/C_flusurv_sirs/predictions_ensemble5.csv",
        rde="runs/C_flusurv_rde/predictions_ensemble5.csv",
        # Ranks by shape agreement on the canonical run (14 sites, median corr 0.836):
        # UT #1 (0.95), NY_albany #3 (0.91), GA #6 (0.86), CO #8 (0.83) -- top-to-median spread.
        # CA, the previous pick, is #13/14 (corr 0.49), an outlier rather than a typical site.
        # The 14-site aggregate is what Table 2 reports.
        states=["UT", "NY_albany", "CO", "GA"], unit="hosp. rate / 100k",
        title="FluSurv-NET influenza hospitalization rate (held-out 2024-25 season)"),
    "nhsn": dict(
        loader=lambda: R.download_nhsn_flu(Path("data_cache")),
        # SigLinear (ridge on the same signatures) is the best model on NHSN, so show it.
        # SigSIRS is anchored to a previous season the post-pandemic record does not support.
        pred="runs/C_cmp_nhsn/predictions_ridge.csv", pred_label="SigLinear (ours)",
        short="SigLinear",
        sirs="runs/C_nhsn_sirs/predictions_ensemble5.csv",
        rde="runs/C_nhsn_rde/predictions_ensemble5.csv",
        # Median-fit locations on the canonical run: nh #23, wa #24, ok #25, ia #27 of 51 by shape
        # agreement, against a median rank of 26 -- the middle of the distribution, not the tails.
        # The old big-state pick (ca/ny/tx/ga) sat at ranks 42/9/43/48, i.e. mostly the bottom
        # quarter, so it was unrepresentatively bad rather than neutral.
        states=["nh", "wa", "ok", "ia"], unit="admissions / 100k",
        title="NHSN influenza hospital admissions (held-out 2023-24 season)"),
}


def fig_forecasts(name: str) -> None:
    cfg = DATASETS[name]
    if not Path(cfg["pred"]).exists():
        print(f"skip {name}_forecasts: {cfg['pred']} missing"); return
    df = cfg["loader"]()
    ens = pd.read_csv(cfg["pred"])
    pred_label = cfg["pred_label"]
    states = [s for s in cfg["states"] if s in set(ens.series_id)][:4]
    fig, axes = plt.subplots(2, 2, figsize=(8.8, 7.0), constrained_layout=True)
    for ax, reg in zip(axes.ravel(), states):
        g = df[df.series_id == reg].sort_values("time_value").reset_index(drop=True)
        y = pd.to_numeric(g["value"], errors="coerce").to_numpy(float)
        ge = ens[ens.series_id == reg].sort_values("horizon_step")
        origin = int(ge.origin_index.iloc[0]); H = len(ge)
        fc_idx = np.arange(origin + 1, origin + 1 + H)
        x = np.arange(len(y)); lo = max(0, origin - 40)
        ax.axvspan(origin + 0.5, fc_idx[-1], color="#f0f3f7", zorder=0)
        ax.axvline(origin + 0.5, color="#b0b6bd", lw=1.6, ls="--", zorder=1)
        ax.plot(x[lo:origin + 1], y[lo:origin + 1], color="#5a6068", lw=2.6, label="observed", zorder=3)
        sn = np.array([y[i - 52] if i - 52 >= 0 else y[origin] for i in fc_idx])
        yp = ge.y_pred.to_numpy(); yt = y[fc_idx]
        ax.plot(fc_idx, sn, color=C_NAIVE, lw=2.8, ls=":", label="seasonal naive", zorder=3)
        ax.plot(fc_idx, yt, color=C_TRUTH, lw=3.6, label="truth", zorder=4)
        ax.plot(fc_idx, yp, color=C_OURS2, lw=3.6, label=pred_label, zorder=5)
        rmse_e = np.sqrt(np.mean((yp - yt) ** 2)); rmse_n = np.sqrt(np.mean((sn - yt) ** 2))
        ax.text(0.025, 0.97, f"RMSE  {cfg['short']} {rmse_e:.2f} | naive {rmse_n:.2f}",
                transform=ax.transAxes, va="top", ha="left", fontsize=12.5,
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#bbbbbb", alpha=0.92))
        ax.set_title(reg.upper()); ax.set_ylabel(cfg["unit"]); ax.margins(x=0.01)
        y0, y1 = ax.get_ylim(); ax.set_ylim(y0, y0 + (y1 - y0) * 1.28)   # headroom for the RMSE box
    for ax in axes[-1]:
        ax.set_xlabel("week index")
    handles, labels = axes.ravel()[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, fontsize=16, bbox_to_anchor=(0.5, 1.10))
    fig.suptitle(cfg["title"], y=1.15, fontsize=17)
    fig.savefig(FIG / f"{name}_forecasts.pdf"); plt.close(fig)
    print(f"wrote {name}_forecasts.pdf")


def fig_horizon(name: str) -> None:
    cfg = DATASETS[name]
    if not (Path(cfg["sirs"]).exists() and Path(cfg["rde"]).exists()):
        print(f"skip {name}_horizon: base predictions missing"); return
    s = pd.read_csv(cfg["sirs"]).rename(columns={"y_pred": "p_s"})
    r = pd.read_csv(cfg["rde"]).rename(columns={"y_pred": "p_r"})
    m = s[["series_id", "horizon_step", "y_true", "p_s"]].merge(
        r[["series_id", "horizon_step", "p_r"]], on=["series_id", "horizon_step"])
    m["p_e"] = 0.6 * m.p_s + 0.4 * m.p_r

    def rmse_by_h(col):
        return m.groupby("horizon_step").apply(
            lambda g: np.sqrt(np.mean((g[col] - g.y_true) ** 2)), include_groups=False).to_numpy()
    hs = np.array(sorted(m.horizon_step.unique()))
    es, er, ee = rmse_by_h("p_s"), rmse_by_h("p_r"), rmse_by_h("p_e")
    fig, ax = plt.subplots(figsize=(8.8, 5.0), constrained_layout=True)
    ax.plot(hs, es, color=C_SIRS, lw=3.0, marker="o", ms=7, label="SigSIRS")
    ax.plot(hs, er, color=C_RDE, lw=3.0, marker="s", ms=7, label="Neural RDE")
    ax.plot(hs, ee, color=C_ENS, lw=4.2, label="ensemble (0.6 / 0.4)")
    ax.set_xlabel("forecast horizon (weeks ahead)"); ax.set_ylabel(f"RMSE ({cfg['unit']})")
    ax.set_xlim(1, hs.max()); ax.set_ylim(0, max(es.max(), er.max()) * 1.18)
    ax.set_title(f"Per-horizon error ({name})"); ax.legend(loc="upper left"); ax.set_axisbelow(True)
    fig.savefig(FIG / f"{name}_horizon.pdf"); plt.close(fig)
    print(f"wrote {name}_horizon.pdf")


if __name__ == "__main__":
    for name in DATASETS:
        fig_forecasts(name)
        fig_horizon(name)
    print(f"figures in {FIG}/")
