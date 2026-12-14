#!/usr/bin/env bash
# EpiGNN on the rolling 1-to-4-week evaluation (ILI and FluSurv-NET), then the near-term table
# rescored with it alongside our models. Run from the project root on a GPU box.
set -u
cd "$(dirname "$0")/.."
ROOT="$(pwd)"
export KMP_DUPLICATE_LIB_OK=TRUE
EPIGNN="$HOME/episig_bl/deep/EpiGNN"
GPU="${1:-7}"
mkdir -p logs runs/wk4
for P in ili flusurv; do
  ( cd "$EPIGNN/src" && CUDA_VISIBLE_DEVICES=$GPU python "$ROOT/baselines/epignn_adapter.py" --panel "$P" \
      --episig "$ROOT" --out "$ROOT/runs/wk4/W_${P}_epignn.csv" ) > "logs/epignn_$P.txt" 2>&1 \
    && echo "OK epignn $P" || { echo "FAIL epignn $P"; tail -20 "logs/epignn_$P.txt"; }
done
python analysis/wk4_rescore.py 2>&1 | tail -30
