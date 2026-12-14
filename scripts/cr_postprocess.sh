#!/usr/bin/env bash
# Score every camera-ready sweep run against the observed series, then build the report.
# Run from the project root after scripts/cr_sweeps.sh has finished.
set -u
cd "$(dirname "$0")/.."
export KMP_DUPLICATE_LIB_OK=TRUE
A="runs/cr_audit"
mkdir -p "$A"

args_for() {  # $1 = prefix of run dirs, $2 = list of lookbacks for the lookback sweep
  local p=$1 lbs=$2 out="" lb
  out+=" --run sirs_lie2=runs/CR_${p}sirs_lie2_lb52${SUF}"
  out+=" --run sirs_lie3=runs/CR_${p}sirs_lie3_lb52${SUF}"
  out+=" --run sirs_lyn4=runs/CR_${p}sirs_lyn4_lb52${SUF}"
  out+=" --blend ens_lie2=runs/CR_${p}sirs_lie2_lb52${SUF}:runs/CR_${p}rde_lb52${SUF}:0.6"
  out+=" --blend ens_lie3=runs/CR_${p}sirs_lie3_lb52${SUF}:runs/CR_${p}rde_lb52${SUF}:0.6"
  out+=" --blend ens_lyn4=runs/CR_${p}sirs_lyn4_lb52${SUF}:runs/CR_${p}rde_lb52${SUF}:0.6"
  for lb in $lbs; do
    out+=" --run sirs_lb${lb}=runs/CR_${p}sirs_lie3_lb${lb}${SUF}"
    out+=" --run rde_lb${lb}=runs/CR_${p}rde_lb${lb}${SUF}"
    out+=" --blend ens_lb${lb}=runs/CR_${p}sirs_lie3_lb${lb}${SUF}:runs/CR_${p}rde_lb${lb}${SUF}:0.6"
  done
  echo "$out"
}

SUF=""
python analysis/cr_score.py --dataset ili $(args_for "ili_" "26 39 52 78") --out "$A/sweep_ili.csv"
for S in 202230 202330 202430; do
  SUF="_$S"
  python analysis/cr_score.py --dataset flusurv --split-epiweek "$S" --horizon 42 \
    $(args_for "fs_" "26 39 52 78 104") --out "$A/sweep_flusurv_$S.csv"
done
python analysis/cr_sweep_report.py --audit "$A"
