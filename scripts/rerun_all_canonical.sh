#!/usr/bin/env bash
# Canonical rerun of every reported number, under the deterministic pipeline.
# Detached: safe to disconnect. Progress -> ~/episig/CANONICAL.log ; final table at the end.
#
# compare_baselines.py defaults --truth to "capped", which scores against the
# 0.95-clipped target. The paper scores against the observed series, so every
# compare call below MUST pass --truth observed. Dropping it silently lowers
# every baseline number (ILI LSTM .0135 -> .0133, FluSurv 4.92 -> 4.75,
# NHSN 2.12 -> 2.05) and makes the reconciliation disagree with the paper
# everywhere. Fixed 2026-07-27 after exactly that happened.
set -u
cd "$HOME/episig"
export KMP_DUPLICATE_LIB_OK=TRUE
export CUDA_VISIBLE_DEVICES=0
LOG="$HOME/episig/CANONICAL.log"
: > "$LOG"
say() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }

say "host=$(hostname)  torch=$(python -c 'import torch;print(torch.__version__)')  gpu=$(python -c 'import torch;print(torch.cuda.is_available())')"
python -m pip install -q statsmodels >> "$LOG" 2>&1 || say "WARN statsmodels install failed (ARIMA baseline will fall back)"
say "statsmodels=$(python -c 'import statsmodels;print(statsmodels.__version__)' 2>/dev/null || echo MISSING)"

COMMON_SIRS="--epochs 100 --patience 50 --seeds 0,1,2,3,4 --max-anchor-gate 0.40 --ensemble-seeds --no-tqdm --torch-threads 1"
COMMON_RDE="--epochs 150 --patience 60 --seeds 0,1,2,3,4 --ensemble-seeds --no-tqdm --model-kind rde --rde-intervals 8 --rde-latent 32 --sig-harmonics 5 --width 64 --torch-threads 1"

say "############ ILI (split fraction 0.7) ############"
python src/run_sigsirs.py --dataset ili --feature-kind clock_lie3 --epochs 100 --patience 50 \
  --lookback 52 --lr 0.002 --pooled --max-anchor-gate 0.4 --anchor-bias -4.0 --mlp-depth 2 \
  --seeds 0,1,2,3,4 --ensemble-seeds --no-tqdm --torch-threads 1 --out-dir runs/C_ili_sirs \
  >> logs_C_ili_sirs.txt 2>&1 && say "OK ili_sirs" || say "FAIL ili_sirs"
python src/run_sigsirs.py --dataset ili --model-kind rde --epochs 150 --patience 60 \
  --lookback 52 --lr 0.002 --pooled --max-anchor-gate 0.35 --anchor-bias -4.0 --mlp-depth 2 \
  --rde-intervals 8 --rde-latent 32 --sig-harmonics 5 --width 64 \
  --seeds 0,1,2,3,4 --ensemble-seeds --no-tqdm --torch-threads 1 --out-dir runs/C_ili_rde \
  >> logs_C_ili_rde.txt 2>&1 && say "OK ili_rde" || say "FAIL ili_rde"
python src/ensemble_models.py --run runs/C_ili_sirs:0.6 --run runs/C_ili_rde:0.4 --out runs/C_ili_ens \
  >> logs_C_ili_ens.txt 2>&1 && say "OK ili_ensemble" || say "FAIL ili_ensemble"
python src/compare_baselines.py --dataset ili --truth observed --sirs-run runs/C_ili_sirs --rde-run runs/C_ili_rde \
  --out runs/C_cmp_ili >> logs_C_cmp_ili.txt 2>&1 && say "OK ili_compare" || say "FAIL ili_compare"

say "############ FLUSURV-NET (split 202430) ############"
python src/run_sigsirs.py --dataset flusurv --split-epiweek 202430 $COMMON_SIRS --out-dir runs/C_flusurv_sirs \
  >> logs_C_flusurv_sirs.txt 2>&1 && say "OK flusurv_sirs" || say "FAIL flusurv_sirs"
python src/run_sigsirs.py --dataset flusurv --split-epiweek 202430 $COMMON_RDE --out-dir runs/C_flusurv_rde \
  >> logs_C_flusurv_rde.txt 2>&1 && say "OK flusurv_rde" || say "FAIL flusurv_rde"
python src/ensemble_models.py --run runs/C_flusurv_sirs:0.6 --run runs/C_flusurv_rde:0.4 --out runs/C_flusurv_ens \
  >> logs_C_flusurv_ens.txt 2>&1 && say "OK flusurv_ensemble" || say "FAIL flusurv_ensemble"
python src/compare_baselines.py --dataset flusurv --truth observed --sirs-run runs/C_flusurv_sirs --rde-run runs/C_flusurv_rde \
  --out runs/C_cmp_flusurv >> logs_C_cmp_flusurv.txt 2>&1 && say "OK flusurv_compare" || say "FAIL flusurv_compare"

say "############ NHSN (split 202330) ############"
python src/run_sigsirs.py --dataset hosp_nhsn --split-epiweek 202330 $COMMON_SIRS --out-dir runs/C_nhsn_sirs \
  >> logs_C_nhsn_sirs.txt 2>&1 && say "OK nhsn_sirs" || say "FAIL nhsn_sirs"
python src/run_sigsirs.py --dataset hosp_nhsn --split-epiweek 202330 $COMMON_RDE --out-dir runs/C_nhsn_rde \
  >> logs_C_nhsn_rde.txt 2>&1 && say "OK nhsn_rde" || say "FAIL nhsn_rde"
python src/ensemble_models.py --run runs/C_nhsn_sirs:0.6 --run runs/C_nhsn_rde:0.4 --out runs/C_nhsn_ens \
  >> logs_C_nhsn_ens.txt 2>&1 && say "OK nhsn_ensemble" || say "FAIL nhsn_ensemble"
python src/compare_baselines.py --dataset hosp_nhsn --truth observed --sirs-run runs/C_nhsn_sirs --rde-run runs/C_nhsn_rde \
  --out runs/C_cmp_nhsn >> logs_C_cmp_nhsn.txt 2>&1 && say "OK nhsn_compare" || say "FAIL nhsn_compare"

say "############ NHSN no-anchor variants (the design-rule evidence) ############"
S="--dataset hosp_nhsn --split-epiweek 202330 --epochs 120 --patience 60 --seeds 0,1,2,3,4 --ensemble-seeds --no-tqdm --torch-threads 1"
python src/run_sigsirs.py $S --model-kind sirs --no-seasonal-anchor --out-dir runs/C_nhsn_sirs_noanchor \
  >> logs_C_nhsn_sirs_noanchor.txt 2>&1 && say "OK nhsn_sirs_noanchor" || say "FAIL nhsn_sirs_noanchor"
python src/run_sigsirs.py $S --model-kind rde --no-seasonal-anchor --rde-intervals 8 --rde-latent 32 \
  --sig-harmonics 6 --width 64 --out-dir runs/C_nhsn_rde_noanchor \
  >> logs_C_nhsn_rde_noanchor.txt 2>&1 && say "OK nhsn_rde_noanchor" || say "FAIL nhsn_rde_noanchor"

say "############ FINAL TABLE ############"
python - >> "$LOG" 2>&1 <<'PY'
import glob, numpy as np, pandas as pd

# y_true inside predictions_ensemble*.csv is the CAPPED target. The paper scores
# against the observed series, which is what compare_baselines --truth observed
# writes into comparison_summary.csv. Printing the capped number next to a paper
# value scored on observed makes every one of our models look about 2% low
# (ILI ensemble .00999 capped against .01013 observed). Report both, and compare
# the observed one.
def rmse_capped(run):
    f = sorted(glob.glob(f"{run}/predictions_ensemble*.csv"))
    if not f: return None
    d = pd.read_csv(f[0])
    per = d.groupby("series_id").apply(
        lambda g: np.sqrt(np.mean((g.y_pred - g.y_true) ** 2)), include_groups=False)
    return per.mean()

def rmse_observed(cmp_dir, pattern):
    try:
        d = pd.read_csv(f"{cmp_dir}/comparison_summary.csv")
    except Exception:
        return None
    m = d[d.model.str.contains(pattern, case=False, regex=True)]
    return float(m.iloc[0].rmse_mean) if len(m) else None

def report(rows, cmp_dir, scale=1.0, fmt="%.4f"):
    print("  %-20s %10s %10s" % ("", "observed", "capped"))
    for lab, run, pat in rows:
        cap = rmse_capped(run)
        obs = rmse_observed(cmp_dir, pat) if (cmp_dir and pat) else None
        so = (fmt % (obs * scale)) if obs is not None else "n/a"
        sc = (fmt % (cap * scale)) if cap is not None else "MISSING"
        print("  %-20s %10s %10s" % (lab, so, sc))

print("\n== ILI (10-region mean forecast RMSE, wILI/100 scale) ==")
report([("SigSIRS", "runs/C_ili_sirs", r"SigSIRS \(ours\)"),
        ("SigLogODE", "runs/C_ili_rde", r"NeuralRDE \(ours\)"),
        ("ensemble 0.6/0.4", "runs/C_ili_ens", r"ensemble \(ours\)")],
       "runs/C_cmp_ili", scale=0.01, fmt="%.5f")
print("  paper (Table 1): ensemble .0101, SigSIRS .0103, SigLogODE .0106")
print("  EpiNode as published, 10 regions, its own window = .0102")

print("\n== FluSurv-NET (forecast RMSE per 100k) ==")
report([("SigSIRS", "runs/C_flusurv_sirs", r"SigSIRS \(ours\)"),
        ("SigLogODE", "runs/C_flusurv_rde", r"NeuralRDE \(ours\)"),
        ("ensemble", "runs/C_flusurv_ens", r"ensemble \(ours\)")],
       "runs/C_cmp_flusurv")
print("  paper (Table 2, FluSurv column): SigSIRS 3.20, SigLogODE 3.80, SigLinear 3.98")
print("  no ensemble row is reported for FluSurv-NET")

print("\n== NHSN (forecast RMSE per 100k) ==")
report([("SigSIRS anchored", "runs/C_nhsn_sirs", r"SigSIRS \(ours\)"),
        ("SigLogODE anchored", "runs/C_nhsn_rde", r"NeuralRDE \(ours\)"),
        ("SigSIRS noanchor", "runs/C_nhsn_sirs_noanchor", None),
        ("SigLogODE noanchor", "runs/C_nhsn_rde_noanchor", None)],
       "runs/C_cmp_nhsn")
print("  the no-anchor runs are not part of the compare, so only capped is available")
print("  paper (Table 2, NHSN column, anchored -> no-anchor):")
print("    SigSIRS 3.03 -> 2.22, SigLogODE 3.77 -> 2.77, SigLinear 1.61")
print("    Table 2 reports the no-anchor numbers for SigSIRS and SigLogODE (dagger)")

for name, p in [("ILI","runs/C_cmp_ili"),("FluSurv","runs/C_cmp_flusurv"),("NHSN","runs/C_cmp_nhsn")]:
    f = f"{p}/comparison_summary.csv"
    try:
        d = pd.read_csv(f)
        print(f"\n== {name} baselines (compare_baselines) ==")
        print(d[["model","rmse_mean"]].to_string(index=False))
    except Exception as e:
        print(f"\n== {name} baselines: MISSING ({e})")
PY
say "############ ALL CANONICAL RERUNS DONE ############"
