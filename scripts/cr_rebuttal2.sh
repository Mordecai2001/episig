#!/usr/bin/env bash
# Second round for the AAAI-27 responses (2026-10-29):
#   (a) the ILI benchmark window shifted back to hold out 2023-24 and 2022-23, for EpiSig and for
#       EpiNode (as published and with the paper's causal control);
#   (b) EpiGNN on the full-season protocol of Table 1, ILI and FluSurv-NET.
# Run from the project root on a GPU machine:  nohup bash scripts/cr_rebuttal2.sh > logs/cr_rebuttal2.out 2>&1 &
set -u
cd "$(dirname "$0")/.."
ROOT="$(pwd)"
export KMP_DUPLICATE_LIB_OK=TRUE
EN="$HOME/episig_bl/epinode_src"
GNN="$HOME/episig_bl/deep/EpiGNN"
LOG="logs/CR_REBUTTAL2.log"
mkdir -p logs runs
: > "$LOG"
say() { echo "[$(date '+%F %H:%M:%S')] $*" | tee -a "$LOG"; }

python analysis/cr_ili_windows.py >> "$LOG" 2>&1 || { say "WINDOW FILES FAILED"; exit 1; }
cp baselines/epinode_window_runner.py "$EN/"

SIRS_ILI="--dataset ili --feature-kind clock_lie3 --epochs 100 --patience 50 --lookback 52 --lr 0.002 --pooled --max-anchor-gate 0.4 --anchor-bias -4.0 --mlp-depth 2 --seeds 0,1,2,3,4 --ensemble-seeds --no-tqdm --torch-threads 1"
RDE_ILI="--dataset ili --model-kind rde --epochs 150 --patience 60 --lookback 52 --lr 0.002 --pooled --max-anchor-gate 0.35 --anchor-bias -4.0 --mlp-depth 2 --rde-intervals 8 --rde-latent 32 --sig-harmonics 5 --width 64 --seeds 0,1,2,3,4 --ensemble-seeds --no-tqdm --torch-threads 1"

# ---- our models on the two shifted windows (GPU 7, light) ----
ours() {
  for W in "202130 202430" "202030 202330"; do
    set -- $W
    CUDA_VISIBLE_DEVICES=7 python src/run_sigsirs.py $SIRS_ILI --start-epiweek "$1" --end-epiweek "$2" \
      --out-dir "runs/CR_bt_ili_sirs_$1" > "logs/CR_bt_ili_sirs_$1.txt" 2>&1 && say "OK ours sirs $1" || say "FAIL ours sirs $1"
    CUDA_VISIBLE_DEVICES=7 python src/run_sigsirs.py $RDE_ILI --start-epiweek "$1" --end-epiweek "$2" \
      --out-dir "runs/CR_bt_ili_rde_$1" > "logs/CR_bt_ili_rde_$1.txt" 2>&1 && say "OK ours rde $1" || say "FAIL ours rde $1"
  done
}

# ---- EpiGNN, full season, chunks of horizons (GPU 7, light) ----
gnn() {   # panel hmin hmax
  ( cd "$GNN/src" && CUDA_VISIBLE_DEVICES=7 python "$ROOT/baselines/epignn_adapter.py" --panel "$1" --mode season \
      --hmin "$2" --hmax "$3" --episig "$ROOT" --out "$ROOT/runs/CR_epignn_season_$1/part_$2_$3.csv" ) \
    > "logs/CR_epignn_season_$1_$2.txt" 2>&1 && say "OK epignn $1 $2-$3" || say "FAIL epignn $1 $2-$3"
}

# ---- EpiNode job queue (GPUs 0-6, two workers each) ----
JOBS="runs/cr_epinode_jobs.txt"; : > "$JOBS"
for W in "2021 202130 202435" "2020 202030 202335"; do
  for V in published causal52; do
    for r in 1 2 3 4 5 6 7 8 9 10; do
      for s in 21 42 100 2026; do echo "Region $r|$s|$W|$V" >> "$JOBS"; done
    done
  done
done
say "queued $(wc -l < "$JOBS") EpiNode jobs"

enworker() {
  local gpu=$1 wid=$2 line region seed win variant y a b
  while true; do
    line=$(flock "$JOBS.lock" bash -c "head -n 1 '$JOBS'; sed -i '1d' '$JOBS'")
    [ -z "$line" ] && break
    IFS='|' read -r region seed win variant <<< "$line"
    read -r y a b <<< "$win"
    local tag="${region// /}_${variant}_${a}_${b}"
    if ls "$EN/ResultsDump_window/$tag/seed_$seed"/*/I_pred.npy > /dev/null 2>&1; then continue; fi
    ( cd "$EN" && CUDA_VISIBLE_DEVICES=$gpu EPI_REGION="$region" EPI_SEED="$seed" EPI_YEAR="$y" EPI_START="$a" \
        EPI_END="$b" EPI_VARIANT="$variant" python epinode_window_runner.py ) \
      > "logs/CR_en_${tag}_s$seed.txt" 2>&1 && say "OK  en w$wid $tag s$seed" || say "FAIL en w$wid $tag s$seed"
  done
}

ours &
for P in "ili 1 12" "ili 13 24" "ili 25 36" "ili 37 48" "flusurv 1 14" "flusurv 15 28" "flusurv 29 42"; do
  gnn $P &
done
GPUS=(0 1 2 3 4 5 6 0 1 2 3 4 5 6)
for i in "${!GPUS[@]}"; do enworker "${GPUS[$i]}" "$i" & sleep 1; done
wait
say "ALL REBUTTAL2 JOBS DONE"
