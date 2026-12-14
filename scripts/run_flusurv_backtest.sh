#!/usr/bin/env bash
# Rolling-season backtest on FluSurv-NET.
#
# Every headline number in the paper holds out one season, which is the protocol the ILI benchmark
# defines and which we keep there for comparability. FluSurv-NET has fifteen seasons, so on that
# panel the single-season objection is answerable: retrain from scratch with the split rolled back
# one season at a time and check whether the ordering survives.
#
# Season 2020-21 is skipped: influenza was absent that winter and every value in the panel is zero,
# so a forecast of zero would be trivially perfect and would flatter every model equally.
#
# Same model configuration as the reported run, no per-season tuning. Baselines are re-scored under
# the same protocol at each split, LSTM excluded because it is the one baseline whose cost scales
# badly here and the free baselines are what the comparison turns on.
set -u
cd "$(dirname "$0")/.."
export KMP_DUPLICATE_LIB_OK=TRUE

COMMON_SIRS="--epochs 100 --patience 50 --seeds 0,1,2,3,4 --max-anchor-gate 0.40 --ensemble-seeds --no-tqdm --torch-threads 1"
COMMON_RDE="--epochs 150 --patience 60 --seeds 0,1,2,3,4 --ensemble-seeds --no-tqdm --model-kind rde --rde-intervals 8 --rde-latent 32 --sig-harmonics 5 --width 64 --torch-threads 1"
LOG="runs_flusurv_backtest.log"
: > "$LOG"
say() { echo "[$(date '+%F %H:%M:%S')] $*" | tee -a "$LOG"; }

# split epiweek -> the season it holds out
SPLITS="201830 201930 202130 202230 202330 202430"

say "start: splits=$SPLITS"
for S in $SPLITS; do
  say "########## holdout split $S ##########"
  python src/run_sigsirs.py --dataset flusurv --split-epiweek "$S" $COMMON_SIRS \
    --out-dir "runs/BT_flusurv_sirs_$S" >> "$LOG" 2>&1 && say "OK sirs $S" || say "FAIL sirs $S"
  python src/run_sigsirs.py --dataset flusurv --split-epiweek "$S" $COMMON_RDE \
    --out-dir "runs/BT_flusurv_rde_$S"  >> "$LOG" 2>&1 && say "OK rde $S"  || say "FAIL rde $S"
  python src/compare_baselines.py --dataset flusurv --split-epiweek "$S" --truth observed --skip-lstm \
    --sirs-run "runs/BT_flusurv_sirs_$S" --rde-run "runs/BT_flusurv_rde_$S" \
    --out "runs/BT_cmp_flusurv_$S" >> "$LOG" 2>&1 && say "OK cmp $S" || say "FAIL cmp $S"
done
say "ALL BACKTEST RUNS DONE"
