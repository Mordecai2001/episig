#!/usr/bin/env python3
"""Generate the figures used in the report (report/figures/*.pdf)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

FIG = Path("report/figures")
FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 17,
    "font.family": "DejaVu Sans",
    "axes.titlesize": 19,
    "axes.titleweight": "bold",
    "axes.labelsize": 17,
    "axes.labelweight": "bold",
    "axes.edgecolor": "#333333",
    "axes.linewidth": 1.5,
    "axes.grid": True,
    "grid.color": "#cccccc",
    "grid.linewidth": 0.9,
    "grid.alpha": 0.6,
    "xtick.labelsize": 15,
    "ytick.labelsize": 15,
    "legend.frameon": True,
    "legend.framealpha": 0.95,
    "legend.edgecolor": "#bbbbbb",
    "legend.fontsize": 15,
    "lines.linewidth": 2.8,
    "lines.markersize": 8,
    "figure.dpi": 150,
    "savefig.dpi": 600,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.08,
    "pdf.fonttype": 42,   # embed TrueType, not Type 3 bitmap fonts (arXiv-safe)
    "ps.fonttype": 42,
})

# Palette
C_OURS = "#1b3a6b"      # deep blue
C_OURS2 = "#3d6fb4"     # lighter blue (single models)
C_EPI = "#c0392b"       # crimson
C_BASE = "#8a9099"      # gray (run here)
C_PAPER = "#c2c7cd"     # light gray (cited from paper)
C_SIRS = "#1b3a6b"
C_RDE = "#e08214"
C_ENS = "#111111"
C_TRUTH = "#111111"
C_NAIVE = "#9aa0a6"

BENCH = "data_cache/processed/fluview_wili_202230_202530_hhs1-hhs2-hhs3-hhs4-hhs5-hhs6-hhs7-hhs8-hhs9-hhs10.csv"
# Canonical runs: deterministic pipeline. The old runs/{best_gate040_ensemble5_repro,
# rde_8_32_5,ensemble_sirs_rde,comparison} predate the cudnn.benchmark determinism fix and are not
# reproducible; do not point the figures at them or they will disagree with the tables.
#
# CMP must be a comparison produced with `--truth observed`, which is what every table in the paper
# reports. runs/C_cmp_ili is the older capped-target scoring and disagrees with Table 1 by about
# .0001, so pointing the bar chart at it makes the figure contradict the table it summarises.
SIRS = "runs/C_ili_sirs/predictions_ensemble5.csv"
RDE = "runs/C_ili_rde/predictions_ensemble5.csv"
ENS = "runs/C_ili_ens/predictions_ensemble.csv"
CMP = "runs/DET_ili_1/comparison_summary.csv"


def fig_comparison_bar():
    # Forecast-only RMSE on the wILI/100 scale -- the convention the benchmark's own code uses.
    # rmse_mean is in raw wILI, so /100 puts it on that scale. The old "full_frac" column was a
    # full-trajectory quantity that appears nowhere in the benchmark; do not use it.
    s = {k: v / 100.0 for k, v in
         pd.read_csv(CMP).set_index("model")["rmse_mean"].to_dict().items()}
    # (label, value, kind)  kind in {ours_best, ours, epinode, base, paper}
    # EpiNODE here is the TEN-REGION average we measured by running its released code, not its
    # published single-region figure. Paper bars are Region-4-only and are marked as such.
    rows = [
        ("SigSIRS\n+SigLogODE (ours)", s.get("SigSIRS+NeuralRDE ensemble (ours)"), "ours_best"),
        ("SigSIRS (ours)", s.get("SigSIRS (ours)"), "ours"),
        ("SigLogODE (ours)", s.get("NeuralRDE (ours)"), "ours"),
        ("EpiNode (run here)", 0.01020, "epinode"),
        ("seasonal naive", s.get("seasonal_naive"), "base"),
        ("LSTM seq2seq", s.get("LSTM-seq2seq"), "base"),
        ("Ridge-on-signatures", s.get("Ridge-on-signatures"), "base"),
        ("climatology", s.get("climatology"), "base"),
        ("TimeMixer++ (R4)", 0.0125, "paper"),
        ("ARIMA(2,1,2)", s.get("ARIMA(2,1,2)"), "base"),
        ("persistence", s.get("persistence"), "base"),
        ("LatentODE (R4)", 0.021, "paper"),
        ("EINN-SEIRm (R4)", 0.039, "paper"),
    ]
    rows = [r for r in rows if r[1] is not None]
    rows.sort(key=lambda r: r[1])                       # best first
    rows = rows[::-1]                                   # best at top in barh
    labels = [r[0] for r in rows]
    vals = [r[1] for r in rows]
    style = {"ours_best": (C_OURS, None), "ours": (C_OURS2, None), "epinode": (C_EPI, "//"),
             "base": (C_BASE, None), "paper": (C_PAPER, "//")}
    colors = [style[r[2]][0] for r in rows]
    hatches = [style[r[2]][1] for r in rows]

    fig, ax = plt.subplots(figsize=(6.6, 6.3), constrained_layout=True)
    y = np.arange(len(labels))
    bars = ax.barh(y, vals, height=0.74, color=colors, edgecolor="white", linewidth=1.0, zorder=3)
    for b, h in zip(bars, hatches):
        if h:
            b.set_hatch(h)
    # bold the winning bar's label
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=11)
    ax.tick_params(axis="x", labelsize=10.5)
    for tick, r in zip(ax.get_yticklabels(), rows):
        if r[2] == "ours_best":
            tick.set_fontweight("bold")

    ax.set_xlabel("Forecast RMSE  (wILI / 100)", fontsize=12)
    ax.set_xlim(0, max(vals) * 1.24)
    for yi, v, r in zip(y, vals, rows):
        ax.text(v + max(vals) * 0.008, yi, f"{v:.5f}", va="center", ha="left",
                fontsize=10.5, fontweight=("bold" if r[2] == "ours_best" else "normal"),
                color=("#111" if r[2] != "paper" else "#666"))
    ax.set_title("ILI benchmark\n(forecast-only RMSE, 10 HHS regions)", fontsize=14)
    # rows were reversed so the smallest value sits at the top of the barh axis.
    legend = [
        Patch(fc=C_OURS, label="ours (ensemble)"),
        Patch(fc=C_OURS2, label="ours (single)"),
        Patch(fc=C_EPI, hatch="//", label="EpiNode (run here)"),
        Patch(fc=C_BASE, label="baseline (here)"),
        Patch(fc=C_PAPER, hatch="//", label="baseline (published, R4)"),
    ]
    ax.legend(handles=legend, loc="upper right", fontsize=10, borderaxespad=0.5)
    ax.set_axisbelow(True)
    ax.grid(axis="y", visible=False)
    fig.savefig(FIG / "comparison_bar.pdf")
    plt.close(fig)
    print("wrote comparison_bar.pdf")


def fig_forecasts(wide: bool = False):
    """Four held-out ILI forecasts.

    The body uses the wide 1x4 strip, because a near-square 2x2 block at column width consumes about
    a fifth of the seven-page limit. Same panels, same panel size, laid out in a row so the float can
    span both columns and cost a fraction of the height.
    """
    df = pd.read_csv(BENCH)
    ens = pd.read_csv(ENS)
    # Ranks by shape agreement on the canonical run (10 regions, median corr 0.919):
    # hhs9 #2 (0.96), hhs6 #3 (0.94), hhs4 #6 (0.91), hhs2 #8 (0.88). Chosen to span the
    # distribution rather than its top: picking hhs8 (#1) over hhs2 would make the panel ranks
    # 1/2/3/6, a highlight reel, and inconsistent with the FluSurv (1/3/6/8 of 14) and NHSN
    # (23-27 of 51) panels. The aggregate over all ten regions is what Table 1 reports.
    regions = ["hhs2", "hhs4", "hhs6", "hhs9"]
    if wide:
        fig, axes = plt.subplots(1, 4, figsize=(17.6, 3.9), constrained_layout=True)
    else:
        fig, axes = plt.subplots(2, 2, figsize=(8.8, 7.0), constrained_layout=True)
    for ax, reg in zip(axes.ravel(), regions):
        g = df[df.series_id == reg].sort_values("time_value").reset_index(drop=True)
        y = pd.to_numeric(g["value"], errors="coerce").to_numpy(float)
        ge = ens[ens.series_id == reg].sort_values("horizon_step")
        origin = int(ge.origin_index.iloc[0])
        H = len(ge)
        fc_idx = np.arange(origin + 1, origin + 1 + H)
        x = np.arange(len(y))
        lo = max(0, origin - 40)

        # shade the forecast region
        ax.axvspan(origin + 0.5, fc_idx[-1], color="#f0f3f7", zorder=0)
        ax.axvline(origin + 0.5, color="#b0b6bd", lw=1.0, ls="--", zorder=1)

        ax.plot(x[lo:origin + 1], y[lo:origin + 1], color="#5a6068", lw=2.6, label="observed", zorder=3)
        sn = np.array([y[i - 52] if i - 52 >= 0 else y[origin] for i in fc_idx])
        yp = ge.y_pred.to_numpy()
        yt = y[fc_idx]
        ax.plot(fc_idx, sn, color=C_NAIVE, lw=2.8, ls=":", label="seasonal naive", zorder=3)
        ax.plot(fc_idx, yt, color=C_TRUTH, lw=3.6, label="truth", zorder=4)
        ax.plot(fc_idx, yp, color=C_OURS2, lw=3.6, label="ensemble (ours)", zorder=5)

        # mark true peak
        pk = fc_idx[int(np.argmax(yt))]
        ax.scatter([pk], [yt.max()], s=70, color=C_TRUTH, zorder=6, marker="v")

        # per-panel RMSE annotation
        rmse_e = np.sqrt(np.mean((yp - yt) ** 2))
        rmse_n = np.sqrt(np.mean((sn - yt) ** 2))
        ax.text(0.025, 0.97, f"RMSE  ens {rmse_e:.2f}  |  naive {rmse_n:.2f}",
                transform=ax.transAxes, va="top", ha="left", fontsize=12.5,
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#bbbbbb", alpha=0.92))
        ax.set_title(reg.upper())
        ax.set_ylabel("wILI (%)")
        ax.margins(x=0.01)
        y0, y1 = ax.get_ylim()
        ax.set_ylim(y0, y0 + (y1 - y0) * 1.28)   # headroom so peaks clear the RMSE box
    for ax in (axes if wide else axes[-1]):
        ax.set_xlabel("week index")
    handles, labels = axes.ravel()[0].get_legend_handles_labels()
    if wide:
        # One row leaves no vertical slack, so the legend sits above the panels and there is no
        # suptitle to collide with it. The caption carries what the suptitle said.
        fig.legend(handles, labels, loc="upper center", ncol=4, fontsize=17,
                   bbox_to_anchor=(0.5, 1.13))
        out = "forecasts_wide.pdf"
    else:
        fig.legend(handles, labels, loc="upper center", ncol=4, fontsize=16,
                   bbox_to_anchor=(0.5, 1.10))
        fig.suptitle("48-week-ahead ILI forecasts (shaded = forecast horizon)", y=1.15, fontsize=19)
        out = "forecasts.pdf"
    fig.savefig(FIG / out, bbox_inches="tight")
    plt.close(fig)
    print("wrote", out)


def fig_horizon_profile():
    s = pd.read_csv(SIRS).rename(columns={"y_pred": "p_s"})
    r = pd.read_csv(RDE).rename(columns={"y_pred": "p_r"})
    m = s[["series_id", "horizon_step", "y_true", "p_s"]].merge(
        r[["series_id", "horizon_step", "p_r"]], on=["series_id", "horizon_step"])
    m["p_e"] = 0.6 * m.p_s + 0.4 * m.p_r

    def rmse_by_h(col):
        return m.groupby("horizon_step").apply(
            lambda g: np.sqrt(np.mean((g[col] - g.y_true) ** 2)), include_groups=False).to_numpy()
    hs = np.array(sorted(m.horizon_step.unique()))
    es, er, ee = rmse_by_h("p_s"), rmse_by_h("p_r"), rmse_by_h("p_e")

    fig, ax = plt.subplots(figsize=(8.8, 5.0), constrained_layout=True)
    # shade the three regimes
    ax.axvspan(1, 16, color="#fbeede", zorder=0)
    ax.axvspan(16, 32, color="#e8eef7", zorder=0)
    ax.axvspan(32, 48, color="#fbeede", zorder=0)

    ax.plot(hs, es, color=C_SIRS, lw=3.0, marker="o", ms=7, label="SigSIRS", zorder=3)
    ax.plot(hs, er, color=C_RDE, lw=3.0, marker="s", ms=7, label="SigLogODE", zorder=3)
    ax.plot(hs, ee, color=C_ENS, lw=4.2, label="ensemble (0.6 / 0.4)", zorder=4)

    ax.set_xlabel("forecast horizon (weeks ahead)")
    ax.set_ylabel("RMSE (wILI)")
    ax.set_xlim(1, 48)
    ax.set_ylim(0, max(es.max(), er.max()) * 1.18)
    top = ax.get_ylim()[1]
    ax.text(8.5, top * 0.96, "early\nSigLogODE\nwins", ha="center", va="top", fontsize=14, color=C_RDE, fontweight="bold")
    ax.text(24, top * 0.96, "peak\nSIRS wins", ha="center", va="top", fontsize=14, color=C_SIRS, fontweight="bold")
    ax.text(40, top * 0.96, "tail\nSigLogODE\nwins", ha="center", va="top", fontsize=14, color=C_RDE, fontweight="bold")
    ax.set_title("Per-horizon error: SIRS and SigLogODE are complementary")
    ax.legend(loc="center right")
    ax.set_axisbelow(True)
    fig.savefig(FIG / "horizon_profile.pdf")
    plt.close(fig)
    print("wrote horizon_profile.pdf")


if __name__ == "__main__":
    fig_comparison_bar()
    fig_forecasts()
    fig_horizon_profile()
    print(f"figures in {FIG}/")
