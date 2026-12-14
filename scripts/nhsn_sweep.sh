#!/usr/bin/env bash
# Search for a configuration of *our* signature approach that wins on NHSN, where the seasonal
# anchor is a liability. Reports the 5-seed-ensemble forecast RMSE for each; target to beat = Ridge 1.54.
set -u
cd "$(dirname "$0")/.."
export KMP_DUPLICATE_LIB_OK=TRUE
S="--dataset hosp_nhsn --split-epiweek 202330 --epochs 120 --patience 60 --seeds 0,1,2,3,4 --ensemble-seeds --no-tqdm --torch-threads 1"

echo "### A: SigForecast (direct sig regression), NO anchor ###"
python src/run_sigsirs.py $S --model-kind sig --no-seasonal-anchor --sig-harmonics 6 --width 64 --out-dir runs/nhsn_sig_noanchor && echo "OK A"

echo "### B: SigForecast, WITH anchor (residual over prior) ###"
python src/run_sigsirs.py $S --model-kind sig --sig-harmonics 6 --width 64 --out-dir runs/nhsn_sig_anchor && echo "OK B"

echo "### C: SigSIRS, NO anchor (pure signature-controlled rollout) ###"
python src/run_sigsirs.py $S --model-kind sirs --no-seasonal-anchor --out-dir runs/nhsn_sirs_noanchor && echo "OK C"

echo "### D: NeuralRDE, NO anchor ###"
python src/run_sigsirs.py $S --model-kind rde --no-seasonal-anchor --rde-intervals 8 --rde-latent 32 --sig-harmonics 6 --width 64 --out-dir runs/nhsn_rde_noanchor && echo "OK D"

echo "### RESULTS (ensemble5 forecast RMSE) ###"
for d in nhsn_sig_noanchor nhsn_sig_anchor nhsn_sirs_noanchor nhsn_rde_noanchor; do
  v=$(python -c "import pandas as pd,glob;f=glob.glob('runs/$d/summary_ensemble5.csv');print(round(pd.read_csv(f[0])['rmse_mean'].iloc[0],4)) if f else print('NA')" 2>/dev/null)
  echo "$d : $v"
done
echo "### NHSN SWEEP DONE ###"
