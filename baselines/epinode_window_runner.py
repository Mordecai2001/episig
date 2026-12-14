"""EpiNode on the ILI benchmark window shifted back in time, for additional held-out seasons.

The published benchmark window is three seasons long: each HHS region starts at its own minimum
weighted ILI in 2022 (no earlier than epiweek 202230) and the record runs to the end of the data,
with the model trained on the first 70% and scored on the rest. Shifting that window back one or
two years gives the same protocol with 2023-24 or 2022-23 as the held-out season. Only the three
window arguments of the released loader change, passed the same way the other runners pass the
region. The model, epochs, seeds, loss and scoring are the released ones.

    EPI_REGION="Region 4" EPI_SEED=21 EPI_YEAR=2021 EPI_START=202130 EPI_END=202435 \
    EPI_VARIANT=published python epinode_window_runner.py      # run from the EpiNode source folder

EPI_VARIANT=published decomposes the whole record, as released. EPI_VARIANT=causal52 is the
paper's causal control (App. H.4): VMD on the training prefix only, each component extended over
the forecast window, the seasonal mode at the annual period of 52 weeks.
"""
import os, sys, json, functools
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

REGION = os.environ["EPI_REGION"]
SEED = int(os.environ.get("EPI_SEED", "21"))
FRAC = float(os.environ.get("EPI_FRAC", "0.7"))
YEAR = int(os.environ["EPI_YEAR"])
START = int(os.environ["EPI_START"])
END = int(os.environ["EPI_END"])
VARIANT = os.environ.get("EPI_VARIANT", "published")
EPI_FILE = os.environ.get("EPI_FILE", "Datasets/ILI/CDC_ILINet_HHS_Region.csv")
assert VARIANT in ("published", "causal52"), VARIANT

import data_loader
import epi_node
from helper import set_seed

_real_compute_metrics = epi_node.compute_metrics


def _dumping_compute_metrics(I_pred, I_true, t_split, seed, results_root="results"):
    os.makedirs(results_root, exist_ok=True)
    np.save(os.path.join(results_root, "I_pred.npy"), np.asarray(I_pred))
    np.save(os.path.join(results_root, "I_true.npy"), np.asarray(I_true))
    with open(os.path.join(results_root, "split.json"), "w") as f:
        json.dump({"t_split": int(t_split), "region": REGION, "seed": seed, "variant": VARIANT,
                   "year_start": YEAR, "start_idx": START, "end_idx": END}, f)
    return _real_compute_metrics(I_pred, I_true, t_split, seed, results_root)


epi_node.compute_metrics = _dumping_compute_metrics
epi_node.load_flu_multi_data = functools.partial(
    data_loader.load_flu_multi_data, region_id=REGION, t_split=FRAC, file_path=EPI_FILE,
    year_start=YEAR, start_idx=START, end_idx=END)

if VARIANT == "causal52":
    import causal_controls
    from causal_controls import rolling_causal_controls
    causal_controls.dominant_period = lambda sig, **kw: 52
    _real_tsr = epi_node.tsr_decompose

    def _rolling_tsr(x, method="vmd", **kw):
        x = np.asarray(x, float)
        ts = int(FRAC * len(x))
        return rolling_causal_controls(x, ts, lambda seg: _real_tsr(seg, method=method, **kw))

    epi_node.tsr_decompose = _rolling_tsr

tag = f"{REGION.replace(' ', '')}_{VARIANT}_{START}_{END}"
root = f"ResultsDump_window/{tag}/seed_{SEED}"
set_seed(SEED)
epi_node.run_epinode(
    data_name="flu-multi", t_split_fracs=(FRAC,), seed=SEED, epochs=250,
    latent_dim=64, dim_trend=32, dim_season=32, dim_residual=32, hidden_dim=64,
    results_root=root, use_delay=True, tau=1, m=3,
)
m = json.load(open(f"{root}/flu-multi_split_{FRAC:.2f}/metrics.json"))
print(f"DUMPDONE {tag} seed={SEED} rmse={m['rmse']:.6f}")
