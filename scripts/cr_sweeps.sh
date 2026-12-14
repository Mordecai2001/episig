#!/usr/bin/env bash
# Camera-ready sweeps promised in the AAAI-27 author response: signature depth and lookback length.
#
# ILI keeps the benchmark protocol (split fraction 0.7, one held-out season). It has no validation
# season inside the benchmark window, so its numbers are sensitivity on the test season.
# FluSurv-NET is run at two validation seasons (splits 202230, 202330) and the reported test season
# (202430), all with --horizon 42, so a setting can be chosen on validation seasons alone and then
# scored on the test season. Configuration is the canonical one in rerun_all_canonical.sh, and only
# --feature-kind or --lookback changes.
#
# Run from the project root on a GPU box:   nohup bash scripts/cr_sweeps.sh > logs/cr_driver.out 2>&1 &
set -u
cd "$(dirname "$0")/.."
export KMP_DUPLICATE_LIB_OK=TRUE
mkdir -p logs runs
LOG="logs/CR_SWEEPS.log"
say() { echo "[$(date '+%F %H:%M:%S')] $*" | tee -a "$LOG"; }

say "host=$(hostname)"
python analysis/cr_feature_check.py > logs/cr_feature_check.txt 2>&1 \
  && say "feature check passed" || { say "FEATURE CHECK FAILED, see logs/cr_feature_check.txt"; exit 1; }

SIRS_ILI="--dataset ili --epochs 100 --patience 50 --lr 0.002 --pooled --max-anchor-gate 0.4 --anchor-bias -4.0 --mlp-depth 2 --seeds 0,1,2,3,4 --ensemble-seeds --no-tqdm --torch-threads 1"
RDE_ILI="--dataset ili --model-kind rde --epochs 150 --patience 60 --lr 0.002 --pooled --max-anchor-gate 0.35 --anchor-bias -4.0 --mlp-depth 2 --rde-intervals 8 --rde-latent 32 --sig-harmonics 5 --width 64 --seeds 0,1,2,3,4 --ensemble-seeds --no-tqdm --torch-threads 1"
SIRS_FS="--dataset flusurv --horizon 42 --epochs 100 --patience 50 --seeds 0,1,2,3,4 --max-anchor-gate 0.40 --ensemble-seeds --no-tqdm --torch-threads 1"
RDE_FS="--dataset flusurv --horizon 42 --epochs 150 --patience 60 --seeds 0,1,2,3,4 --ensemble-seeds --no-tqdm --model-kind rde --rde-intervals 8 --rde-latent 32 --sig-harmonics 5 --width 64 --torch-threads 1"

JOBS="runs/cr_jobs.txt"
: > "$JOBS"
add() { echo "$1|$2" >> "$JOBS"; }

# FluSurv-NET first: these are the long ones.
for S in 202230 202330 202430; do
  add "fs_sirs_lyn4_lb52_$S" "$SIRS_FS --split-epiweek $S --feature-kind clock_lyn4 --lookback 52"
  for LB in 104 78; do
    add "fs_sirs_lie3_lb${LB}_$S" "$SIRS_FS --split-epiweek $S --feature-kind clock_lie3 --lookback $LB"
  done
done
for S in 202230 202330 202430; do
  add "fs_sirs_lie3_lb52_$S" "$SIRS_FS --split-epiweek $S --feature-kind clock_lie3 --lookback 52"
  add "fs_sirs_lie2_lb52_$S" "$SIRS_FS --split-epiweek $S --feature-kind clock_lie2 --lookback 52"
  for LB in 39 26; do
    add "fs_sirs_lie3_lb${LB}_$S" "$SIRS_FS --split-epiweek $S --feature-kind clock_lie3 --lookback $LB"
  done
  for LB in 104 78 52 39 26; do
    add "fs_rde_lb${LB}_$S" "$RDE_FS --split-epiweek $S --lookback $LB"
  done
done
# ILI.
add "ili_sirs_lie3_lb52" "$SIRS_ILI --feature-kind clock_lie3 --lookback 52"
add "ili_sirs_lie2_lb52" "$SIRS_ILI --feature-kind clock_lie2 --lookback 52"
add "ili_sirs_lyn4_lb52" "$SIRS_ILI --feature-kind clock_lyn4 --lookback 52"
for LB in 26 39 78; do
  add "ili_sirs_lie3_lb$LB" "$SIRS_ILI --feature-kind clock_lie3 --lookback $LB"
done
for LB in 26 39 52 78; do
  add "ili_rde_lb$LB" "$RDE_ILI --lookback $LB"
done
say "queued $(wc -l < "$JOBS") jobs"

worker() {
  local gpu=$1 wid=$2 line tag args
  while true; do
    line=$(flock "$JOBS.lock" bash -c "head -n 1 '$JOBS'; sed -i '1d' '$JOBS'")
    [ -z "$line" ] && break
    tag=${line%%|*}
    args=${line#*|}
    if [ -f "runs/CR_$tag/predictions_ensemble5.csv" ]; then
      say "skip $tag (done)"
      continue
    fi
    say "start w$wid gpu$gpu $tag"
    CUDA_VISIBLE_DEVICES=$gpu python src/run_sigsirs.py $args --out-dir "runs/CR_$tag" \
      > "logs/CR_$tag.txt" 2>&1 && say "OK    w$wid $tag" || say "FAIL  w$wid $tag"
  done
  say "worker $wid done"
}

GPUS=(0 1 2 3 4 5 6 7 0 1 2 3 4 5 6 7)
for i in "${!GPUS[@]}"; do
  worker "${GPUS[$i]}" "$i" &
  sleep 2
done
wait
say "ALL CR SWEEPS DONE"
