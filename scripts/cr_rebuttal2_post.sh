#!/usr/bin/env bash
# Score the second-round runs: EpiGNN on the full-season protocol and the two shifted ILI seasons.
set -u
cd "$(dirname "$0")/.."
export KMP_DUPLICATE_LIB_OK=TRUE
mkdir -p runs/cr_audit
for P in ili flusurv; do
  python - "$P" <<'PY'
import glob, sys, pandas as pd
p = sys.argv[1]
parts = sorted(glob.glob(f"runs/CR_epignn_season_{p}/part_*.csv"))
d = pd.concat([pd.read_csv(f) for f in parts]).sort_values(["series_id", "horizon_step"])
assert d.duplicated(["series_id", "horizon_step"]).sum() == 0
d.to_csv(f"runs/CR_epignn_season_{p}/predictions_ensemble5.csv", index=False)
print(p, "EpiGNN season:", len(parts), "chunks,", d.horizon_step.nunique(), "horizons,", d.series_id.nunique(), "locations")
PY
done
echo "######## EpiGNN, full season, ILI (Table 1 protocol)"
python analysis/cr_score.py --dataset ili --run EpiGNN=runs/CR_epignn_season_ili \
  --run SigSIRS=runs/CR_ili_sirs_lie3_lb52 --run SigLogODE=runs/CR_ili_rde_lb52 \
  --blend EpiSig=runs/CR_ili_sirs_lie3_lb52:runs/CR_ili_rde_lb52:0.6 --out runs/cr_audit/epignn_season_ili.csv
echo "######## EpiGNN, full season, FluSurv-NET 2024-25"
python analysis/cr_score.py --dataset flusurv --split-epiweek 202430 --horizon 42 --run EpiGNN=runs/CR_epignn_season_flusurv \
  --run SigSIRS=runs/CR_fs_sirs_lie3_lb52_202430 --run SigLogODE=runs/CR_fs_rde_lb52_202430 \
  --blend EpiSig=runs/CR_fs_sirs_lie3_lb52_202430:runs/CR_fs_rde_lb52_202430:0.6 --out runs/cr_audit/epignn_season_flusurv.csv
python - <<'PY'
import pandas as pd
from scipy import stats
for p in ("ili", "flusurv"):
    d = pd.read_csv(f"runs/cr_audit/epignn_season_{p}.csv").pivot(index="series_id", columns="tag", values="rmse")
    for ours in ("EpiSig", "SigSIRS"):
        a, b = d[ours], d["EpiGNN"]
        print(f"{p:8s} {ours} {a.mean():.4f} vs EpiGNN {b.mean():.4f}: ours better on {(a < b).sum()}/{len(a)}, "
              f"t p={stats.ttest_rel(a, b).pvalue:.4f}, W p={stats.wilcoxon(a, b).pvalue:.4f}")
PY
echo "######## ILI benchmark window shifted to 2023-24 and 2022-23"
python analysis/cr_ili_backtest_score.py --epinode "$HOME/episig_bl/epinode_src" --out runs/cr_audit/ili_backtest.csv
grep -c FAIL logs/CR_REBUTTAL2.log
