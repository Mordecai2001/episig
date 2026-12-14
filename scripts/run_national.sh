#!/usr/bin/env bash
# National (nat) ILI runs for Table 1. Detached: safe to disconnect.
# Progress -> ~/episig/NATIONAL.log ; summary tables printed at the end.
#
# Two variants, both written to FRESH out-dirs. Nothing under runs/C_* (the
# canonical Table 1 numbers) is read or written, so the published table cannot
# be disturbed by this job:
#
#   A  runs/N_nat_*  pooled over the single `nat` series. Leaves the ten HHS
#                    columns exactly as published. Only ~57 training windows,
#                    against 570 for the ten-region pool, so treat a weak
#                    result here as a data-size finding, not a model finding.
#   B  runs/N_p11_*  pooled over hhs1..hhs10 + nat. More data, but the ten HHS
#                    columns move, so this is a hedge for comparison, not the
#                    default thing to report.
#
# Hyperparameters are copied verbatim from the ILI block of
# rerun_all_canonical.sh, so the national column comes from the same protocol
# as the regional ones. Do not "improve" them here without re-running that too.
#
# Network: the box reaches api.delphi.cmu.edu only through the HTTP proxy that
# /etc/profile.d/proxy.sh exports, and that file is sourced by LOGIN shells only.
# `ssh host "cmd"` is non-login, so a fetch from there times out with no proxy set.
# Rather than depend on that at 3am, both FluView caches are pre-staged under
# data_cache/processed/ and checked below; download_fluview_ili() returns the
# processed CSV without touching the network when it exists. If you ever do need
# a live fetch here, run under `bash -lc` so the proxy vars are present.
set -u
cd "$HOME/episig"
export KMP_DUPLICATE_LIB_OK=TRUE
export CUDA_VISIBLE_DEVICES=${GPU:-2}
LOG="$HOME/episig/NATIONAL.log"
: > "$LOG"
say() { echo "[$(date '+%F %H:%M:%S')] $*" | tee -a "$LOG"; }

REG11="hhs1,hhs2,hhs3,hhs4,hhs5,hhs6,hhs7,hhs8,hhs9,hhs10,nat"
CACHE="data_cache/processed"

say "host=$(hostname) gpu=$CUDA_VISIBLE_DEVICES pid=$$"
say "torch=$(python -c 'import torch;print(torch.__version__)') cuda=$(python -c 'import torch;print(torch.cuda.is_available())')"
say "statsmodels=$(python -c 'import statsmodels;print(statsmodels.__version__)' 2>/dev/null || echo MISSING)"

# Fail fast and loudly rather than burning the night on a silent cache miss.
for f in "$CACHE/fluview_wili_202230_202530_nat.csv" \
         "$CACHE/fluview_wili_202230_202530_hhs1-hhs2-hhs3-hhs4-hhs5-hhs6-hhs7-hhs8-hhs9-hhs10-nat.csv"; do
  if [ ! -s "$f" ]; then say "ABORT missing cache: $f"; exit 1; fi
done
say "caches present"

run_variant () {   # $1 = tag (nat|p11), $2 = comma-separated regions
  local tag="$1" reg="$2"
  say "########## variant=$tag regions=$reg ##########"

  python src/run_sigsirs.py --dataset ili --regions "$reg" --feature-kind clock_lie3 --epochs 100 --patience 50 \
    --lookback 52 --lr 0.002 --pooled --max-anchor-gate 0.4 --anchor-bias -4.0 --mlp-depth 2 \
    --seeds 0,1,2,3,4 --ensemble-seeds --no-tqdm --torch-threads 1 --out-dir "runs/N_${tag}_sirs" \
    >> "logs_N_${tag}_sirs.txt" 2>&1 && say "OK ${tag}_sirs" || say "FAIL ${tag}_sirs"

  python src/run_sigsirs.py --dataset ili --regions "$reg" --model-kind rde --epochs 150 --patience 60 \
    --lookback 52 --lr 0.002 --pooled --max-anchor-gate 0.35 --anchor-bias -4.0 --mlp-depth 2 \
    --rde-intervals 8 --rde-latent 32 --sig-harmonics 5 --width 64 \
    --seeds 0,1,2,3,4 --ensemble-seeds --no-tqdm --torch-threads 1 --out-dir "runs/N_${tag}_rde" \
    >> "logs_N_${tag}_rde.txt" 2>&1 && say "OK ${tag}_rde" || say "FAIL ${tag}_rde"

  python src/ensemble_models.py --run "runs/N_${tag}_sirs:0.6" --run "runs/N_${tag}_rde:0.4" \
    --out "runs/N_${tag}_ens" \
    >> "logs_N_${tag}_ens.txt" 2>&1 && say "OK ${tag}_ens" || say "FAIL ${tag}_ens"

  python src/compare_baselines.py --dataset ili --regions "$reg" \
    --sirs-run "runs/N_${tag}_sirs" --rde-run "runs/N_${tag}_rde" --out "runs/N_cmp_${tag}" \
    >> "logs_N_cmp_${tag}.txt" 2>&1 && say "OK ${tag}_compare" || say "FAIL ${tag}_compare"
}

run_variant nat "nat"
run_variant p11 "$REG11"

say "############ SUMMARY ############"
for tag in nat p11; do
  s="runs/N_cmp_${tag}/comparison_summary.csv"
  if [ -s "$s" ]; then
    say "--- $s ---"; cat "$s" | tee -a "$LOG"
  else
    say "MISSING $s"
  fi
done
# the national row specifically, which is the number Table 1 wants
for tag in nat p11; do
  p="runs/N_cmp_${tag}/comparison_per_region.csv"
  if [ -s "$p" ]; then
    say "--- nat rows from $p ---"
    { head -1 "$p"; grep ',nat,' "$p" || true; } | tee -a "$LOG"
  fi
done
say "NATIONAL DONE"
