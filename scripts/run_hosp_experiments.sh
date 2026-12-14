#!/usr/bin/env bash
# Train SigSIRS + NeuralRDE on both hospitalization panels, ensemble them, and run the full
# baseline comparison under the identical protocol. Same model config as the ILI benchmark
# (no per-dataset tuning) so the generalization claim stays honest.
set -u
cd "$(dirname "$0")/.."
export KMP_DUPLICATE_LIB_OK=TRUE
COMMON_SIRS="--epochs 100 --patience 50 --seeds 0,1,2,3,4 --max-anchor-gate 0.40 --ensemble-seeds --no-tqdm --torch-threads 1"
COMMON_RDE="--epochs 150 --patience 60 --seeds 0,1,2,3,4 --ensemble-seeds --no-tqdm --model-kind rde --rde-intervals 8 --rde-latent 32 --sig-harmonics 5 --width 64 --torch-threads 1"

echo "############ FLUSURV-NET (split 202430) ############"
python src/run_sigsirs.py --dataset flusurv --split-epiweek 202430 $COMMON_SIRS --out-dir runs/flusurv_sirs   && echo "OK flusurv_sirs"
python src/run_sigsirs.py --dataset flusurv --split-epiweek 202430 $COMMON_RDE  --out-dir runs/flusurv_rde    && echo "OK flusurv_rde"
python src/ensemble_models.py --run runs/flusurv_sirs:0.6 --run runs/flusurv_rde:0.4 --out runs/flusurv_ensemble && echo "OK flusurv_ensemble"
python src/compare_baselines.py --dataset flusurv && echo "OK flusurv_compare"

echo "############ NHSN ADMISSIONS (split 202330) ############"
python src/run_sigsirs.py --dataset hosp_nhsn --split-epiweek 202330 $COMMON_SIRS --out-dir runs/nhsn_sirs   && echo "OK nhsn_sirs"
python src/run_sigsirs.py --dataset hosp_nhsn --split-epiweek 202330 $COMMON_RDE  --out-dir runs/nhsn_rde    && echo "OK nhsn_rde"
python src/ensemble_models.py --run runs/nhsn_sirs:0.6 --run runs/nhsn_rde:0.4 --out runs/nhsn_ensemble && echo "OK nhsn_ensemble"
python src/compare_baselines.py --dataset hosp_nhsn && echo "OK nhsn_compare"

echo "############ ALL HOSP EXPERIMENTS DONE ############"
