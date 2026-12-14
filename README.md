# EpiSig: Path-Signature Controlled Epidemic Forecasting

Code and stored results for the AAAI-27 paper *EpiSig: Path-Signature Controlled Epidemic
Forecasting* by Rares-Mihail Neagu, Philip M. Polgreen and Bijaya Adhikari.

EpiSig forecasts seasonal influenza from a path signature of the 52-week lookback window. Two small
models share those features. SigSIRS converts the signature into the parameters of an SIRS epidemic
model, and SigLogODE feeds it to a small log-ODE network with no epidemic assumptions. Both start
from the seasonal prior (last season, same week), and EpiSig is their fixed 0.6 / 0.4 average.

This repository contains the model and training script, every script that produces a number or a
figure in the paper, and the stored output of the canonical runs. **Every number in every table
traces to a CSV included here**, so the results can be inspected without a GPU and without network
access.

```bash
pip install -r requirements.txt
```

`checks/check_paper_numbers.py` is the script that enforces the correspondence. It parses the tables
out of the paper's LaTeX sources, compares each of 284 cells against the CSV that produced it,
exits non-zero on any mismatch, and asserts how many rows it covered, so that a row it fails to
parse is an error rather than a silent pass. It is run before every build of this repository. The
paper sources are not distributed here, so to run it yourself put the paper's `SEC/` directory at
`aaai/SEC/` alongside this README. Without it the CSVs are still readable directly:
`runs/S5_*/comparison_per_region.csv` holds the per-location scores behind Tables 1 and 2, and
`runs/audit/` holds every derived quantity.

## Layout

Run everything from this directory. The data cache and run directories are resolved relative to
the working directory, not to the script.

```
src/          the pipeline
                run_sigsirs.py        the model: feature map, SigSIRS and SigLogODE heads, training
                compare_baselines.py  every baseline, and the scoring convention (see --truth below)
                ensemble_models.py    the fixed 0.6 / 0.4 cross-architecture blend
analysis/     one script per reported experiment: the leak probes, the statistics, the
              backtest, the quantile head, the ablations
baselines/    adapters for the third-party models we ran
figures/      the figure producers
checks/       check_paper_numbers.py, which re-derives every reported number
scripts/      shell drivers, including rerun_all_canonical.sh
runs/         stored output, one directory per run
data_cache/   the surveillance series as the loaders read them
```

The only import that crosses a folder is `src`, which the four scripts needing it put on the path
themselves, so every script runs directly:

```bash
python src/run_sigsirs.py --dataset ili ...
python analysis/leak_boundary_layer.py
```

## Reproducing the numbers

`scripts/rerun_all_canonical.sh` runs all three panels end to end. It expects one GPU and takes about
three hours. The commands it issues are the documentation: each is a full `run_sigsirs.py`
invocation with the seeds, epoch budget and gate settings that produced the reported result.

One flag deserves emphasis. `src/compare_baselines.py --truth` selects what the forecast is scored
against. The default, `capped`, scores against the target after the 0.95 normalization clip, which
truncates held-out peaks above the training-prefix maximum and flatters every model. **The paper
scores against the observed series, so every comparison must pass `--truth observed`.** Omitting
it silently lowers every number.

The data loaders fetch from the Delphi Epidata API and cache to `data_cache/processed/`, keyed by
signal, epiweek range and geography. Those cache files ship with this repository, so a rerun reads
the same bytes rather than a re-queried, possibly revised, series. Delete a cache file to force a
refetch.

## What produces what

| Script | Paper element |
| --- | --- |
| `src/*` | Tables 1 and 2, the point forecasts |
| `analysis/stats_audit.py` | every paired test, the per-region reference metrics, the blend sweep |
| `analysis/multiplicity.py` | Holm-Bonferroni and Benjamini-Hochberg over that family of tests |
| `analysis/decomposition_leak_probe.py` | prefix drift under a replaced tail, for three transforms |
| `analysis/leak_boundary_layer.py` | the boundary-layer prediction that Proposition 3(ii) makes |
| `analysis/influence_kernel.py` | the measured influence kernel and its anticausal tail mass |
| `analysis/quantile_head.py` | SigLinear-Q, the native predictive distribution |
| `analysis/wis_eval.py` | weighted interval score and coverage |
| `analysis/backtest_agg.py`, `scripts/run_flusurv_backtest.sh` | the six-season rolling backtest |
| `analysis/wk4_rescore.py` | the rolling 1 to 4 week-ahead evaluation |
| `analysis/ensemble_noise_floor.py` | the five-seed ensemble noise floor |
| `analysis/feature_ablation_test.py`, `analysis/design_rule_check.py` | the ablations and the head-selection diagnostic |
| `baselines/*` | the TimeMixer, EpiGNN and shifted-window EpiNode comparisons |
| `figures/*` | the figures |
| `checks/check_paper_numbers.py` | re-derives all 284 table cells from the CSVs, and fails on any mismatch |

`analysis/design_rule_check.py` reproduces a **negative** result. Run without touching a test season,
the head-selection diagnostic inverts on all three panels. The paper reports that as an open problem,
not as a method.

## A naming note, so the output reads against the paper

The code predates two renames and was not renamed with the paper, because the CSV column names are
what every analysis script looks up. In run output and CSV headers:

- `NeuralRDE (ours)`, selected by `--model-kind rde`, is the paper's **SigLogODE**.
- `Ridge-on-signatures` is the paper's **SigLinear**.

## Determinism

Seeds are fixed and stated. Every reported model number is a five-seed prediction ensemble, and
every learned baseline is scored the same way. Reruns reproduce to six decimals within one
environment. Determinism is per-environment. The LSTM baseline is pinned to a deterministic CPU
path because the fused cuDNN backward is not reproducible, and one national retrain drifted in the
fourth decimal across two machines.

## What is not here

Model checkpoints are excluded, because the training script and the fixed seeds regenerate them.
Per-seed prediction directories are excluded except for the twenty-seed ILI run, which is what the
noise floor is measured from. The raw API responses are excluded because the processed cache they
were built from is included. Reference implementations of the compared models are not
redistributed, and the patches applied to them are enumerated in the paper's appendix. This
repository is the experiment code, so the scripts that produce the manuscript rather than the
results are omitted: the paper build, the bibliography validator, the author-kit and prose checkers
and the page-fit measurement.

## Corrections made for the camera-ready

Two defects were found in the submitted code and fixed on 13 December 2026. The camera-ready paper reports
the corrected numbers, and the stored output here is the corrected output.

- **Unanchored SigLogODE never trained.** Without the seasonal prior nothing is added to the decoded
  correction, and the zero-initialized readout started every forecast at 0. That is below the clamp floor of
  `1e-7`, and `torch.clamp` passes no gradient there, so the model stayed at about `1e-7` for every state and
  every seed. `src/run_sigsirs.py` now starts an unanchored decoder at the mean normalized training target,
  inside the clamp range. Anchored models are unchanged: the anchored ILI SigLogODE reproduces its stored
  forecasts exactly. The affected runs were the unanchored NHSN ones (`runs/C_nhsn_rde_noanchor`,
  `runs/W_nhsn_rde`, and the NHSN comparison in `runs/S5_nhsn`), and they were rerun. On NHSN the corrected
  SigLogODE scores 2.28 rather than 2.77, the SigSIRS+SigLogODE ensemble 2.19 rather than 1.96, and the
  rolling 1 to 4 week SigLogODE average 1.88 rather than 3.00. SigLinear still leads the NHSN season and
  persistence still leads the NHSN near term. Two NHSN backtest runs of SigLogODE had the same defect. No
  table uses them, so they are left out of this release rather than rerun.
- **p-values were rounded before adjustment.** `analysis/stats_audit.py` stored each paired-test p-value
  rounded to four decimals, and `analysis/multiplicity.py` then applied Holm-Bonferroni and
  Benjamini-Hochberg to the rounded values. They are now stored at full precision. No conclusion changed.
  Some reported values moved in the third decimal.

## Data

The surveillance series in `data_cache/processed/` were retrieved through the Delphi Epidata API
(https://cmu-delphi.github.io/delphi-epidata/): CDC FluView influenza-like illness (ILINet) for the
ten HHS regions and the nation, FluSurv-NET laboratory-confirmed influenza hospitalization rates, and
state influenza hospital admissions for the NHSN panel. Please credit those sources when you reuse
the data.

## Citation

```bibtex
@inproceedings{neagu2027episig,
  title     = {{EpiSig}: Path-Signature Controlled Epidemic Forecasting},
  author    = {Neagu, Rares-Mihail and Polgreen, Philip M. and Adhikari, Bijaya},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## License

The code is released under the MIT License (see `LICENSE`).
