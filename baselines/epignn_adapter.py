#!/usr/bin/env python
"""EpiGNN (Xie et al., ECML-PKDD 2022) on the rolling 1-to-4-week evaluation, from its released code.

EpiGNN forecasts one value per region at a fixed lead time h from a window of the previous weeks,
so it fits the near-term evaluation and not the season-ahead one. Nothing in the repository is
modified. This module imports its own EpiGNN class, builds the model from its own constructor,
and repeats its training procedure: Adam with weight decay, mean squared error on min-max scaled
targets, and early stopping on a chronological validation split with its default patience. The
hyperparameters are the README's US-Regions setting (lr 0.005, hidR 64, hidA 64) and the training
script's defaults otherwise (window 20, k 8, two graph layers, dropout 0.2).

Our protocol supplies only the data and the split. Training, validation and the min-max scale all
come from the training prefix, with validation as the last fifth of the prefix targets (the
script's own 0.5/0.2 ratio). A separate model is trained for each h in 1..4 and each of five
seeds. Predictions are averaged over seeds and then made at every origin from the split to the end
of the record, which is exactly the origin set of the existing near-term runs. The output file has
the same columns as runs/wk4/W_*.csv, so analysis/wk4_rescore.py scores it next to our models.

    cd <EpiGNN>/src && python <episig>/baselines/epignn_adapter.py --panel ili \
        --episig <episig> --out <episig>/runs/wk4/W_ili_epignn.csv

ILI uses the repository's own HHS-region adjacency (data/region-adj.txt, regions 1 to 10 in
order). FluSurv-NET has no adjacency in the repository, so a state-border one is built below.
"""
from __future__ import annotations

import argparse
import random
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

# EpiGNN's utils.py imports eigsh from a SciPy path that newer SciPy removed. eigsh itself is
# unchanged and EpiGNN never calls it on our path, so the old module path is pointed at it.
try:
    import scipy.sparse.linalg.eigen.arpack  # noqa: F401
except Exception:
    import scipy.sparse.linalg as _spla
    _eigen = types.ModuleType("scipy.sparse.linalg.eigen")
    _arpack = types.ModuleType("scipy.sparse.linalg.eigen.arpack")
    _arpack.eigsh = _spla.eigsh
    _eigen.arpack = _arpack
    sys.modules["scipy.sparse.linalg.eigen"] = _eigen
    sys.modules["scipy.sparse.linalg.eigen.arpack"] = _arpack

sys.path.insert(0, ".")  # EpiGNN/src
from models import EpiGNN  # noqa: E402

FLUSURV_ORDER = ["CA", "CO", "CT", "GA", "MD", "MI", "MN", "NM",
                 "NY_albany", "NY_rochester", "OH", "OR", "TN", "UT"]
# Shared land borders between the catchment states. The two New York sites are adjacent to each
# other and to Connecticut. Corner contact (Utah and New Mexico) and water borders (Michigan and
# Minnesota) are not counted.
FLUSURV_EDGES = [("CA", "OR"), ("CO", "NM"), ("CO", "UT"), ("CT", "NY_albany"), ("CT", "NY_rochester"),
                 ("NY_albany", "NY_rochester"), ("GA", "TN"), ("MI", "OH")]


def load_panel(panel: str, episig: Path):
    sys.path.insert(0, str(episig / "src"))
    import run_sigsirs as R
    cache = episig / "data_cache"
    if panel == "ili":
        df = R.download_fluview_ili(cache)
        series = R.build_series_data(df, split=0.7, horizon_arg=None)
        order = [f"hhs{i}" for i in range(1, 11)]
        adj = np.loadtxt("../data/region-adj.txt", delimiter=",")
    elif panel == "flusurv":
        df = R.download_flusurv(cache)
        series = R.build_series_data(df, split=0.7, horizon_arg=None, split_time=202430)
        order = FLUSURV_ORDER
        idx = {s: i for i, s in enumerate(order)}
        adj = np.eye(len(order))
        for a, b in FLUSURV_EDGES:
            adj[idx[a], idx[b]] = adj[idx[b], idx[a]] = 1.0
    else:
        raise ValueError(panel)
    by_id = {s.series_id: s for s in series}
    assert sorted(by_id) == sorted(order), (sorted(by_id), order)
    ss = [by_id[k] for k in order]
    tv = ss[0].time_value
    for s in ss:
        assert np.array_equal(s.time_value, tv), "series are not on one time grid"
        assert s.split_idx == ss[0].split_idx
    Y = np.stack([s.y.astype(float) for s in ss], axis=1)  # [T, m] raw units
    return order, tv.astype(int), Y, ss[0].split_idx, adj


def windows(dat: np.ndarray, targets, P: int, h: int):
    X = np.stack([dat[t - h + 1 - P : t - h + 1] for t in targets])  # window ends at origin t-h
    Yt = np.stack([dat[t] for t in targets])
    return torch.tensor(X, dtype=torch.float32), torch.tensor(Yt, dtype=torch.float32)


def train_one(dat, split_idx, adj, h, seed, a, device):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    P = a.window
    targets = list(range(P + h - 1, split_idx))  # every target inside the training prefix
    n_val = max(1, int(round(0.2 * len(targets))))
    tr, va = targets[:-n_val], targets[-n_val:]
    Xtr, Ytr = windows(dat, tr, P, h)
    Xva, Yva = windows(dat, va, P, h)
    m = dat.shape[1]
    adj_t = torch.tensor(adj, dtype=torch.float32, device=device)
    data = SimpleNamespace(adj=adj_t, m=m, degree_adj=adj_t.sum(dim=-1), external=None)
    args = SimpleNamespace(window=P, n_layer=1, dropout=a.dropout, hidR=a.hidR, hidA=a.hidA, hidP=1,
                           k=a.k, s=2, n=a.n, res=0, hw=0, extra="")
    model = EpiGNN(args, data).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    Xtr, Ytr, Xva, Yva = (t.to(device) for t in (Xtr, Ytr, Xva, Yva))
    best, best_state, bad = float("inf"), None, 0
    for _ in range(a.epochs):
        model.train()
        perm = torch.randperm(len(Xtr), device=device)
        for i in range(0, len(Xtr), a.batch):
            b = perm[i : i + a.batch]
            opt.zero_grad()
            out, _ = model(Xtr[b], None)
            F.mse_loss(out, Ytr[b]).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            vl = F.mse_loss(model(Xva, None)[0], Yva).item()
        if vl < best:
            best, bad = vl, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= a.patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--panel", choices=["ili", "flusurv"], required=True)
    ap.add_argument("--episig", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--window", type=int, default=20)
    ap.add_argument("--lr", type=float, default=0.005)
    ap.add_argument("--weight-decay", type=float, default=5e-4)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--hidR", type=int, default=64)
    ap.add_argument("--hidA", type=int, default=64)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--n", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=1500)
    ap.add_argument("--patience", type=int, default=100)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--mode", choices=["nearterm", "season"], default="nearterm",
                    help="nearterm: h=1..4 at every origin (Table 6). season: h=1..H from the single "
                         "forecast origin, one model per h, the full-season protocol of Table 1.")
    ap.add_argument("--hmin", type=int, default=1, help="season mode: first horizon of this chunk")
    ap.add_argument("--hmax", type=int, default=0, help="season mode: last horizon (0 = to the end)")
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    order, tv, Y, split_idx, adj = load_panel(a.panel, Path(a.episig))
    T, m = Y.shape
    # min-max scale from the training part of the prefix, as EpiGNN's _pre_train does
    lo, hi = Y[:split_idx].min(axis=0), Y[:split_idx].max(axis=0)
    dat = (Y - lo) / (hi - lo + 1e-12)
    print(f"[{a.panel}] T={T} m={m} split_idx={split_idx} (last training week {tv[split_idx - 1]}) device={device}")

    if a.mode == "season":
        horizons = range(a.hmin, (a.hmax or (T - split_idx)) + 1)
        origin_sets = {h: [split_idx - 1] for h in horizons}
    else:
        horizons = (1, 2, 3, 4)
        origin_sets = {h: list(range(split_idx - 1, T - h)) for h in horizons}

    rows = []
    for h in horizons:
        origins = origin_sets[h]
        preds = []
        for seed in [int(s) for s in a.seeds.split(",")]:
            model = train_one(dat, split_idx, adj, h, seed, a, device)
            X = torch.tensor(np.stack([dat[o - a.window + 1 : o + 1] for o in origins]),
                             dtype=torch.float32, device=device)
            with torch.no_grad():
                out = model(X, None)[0].cpu().numpy()
            preds.append(out * (hi - lo + 1e-12) + lo)
        P = np.stack(preds)  # [seeds, origins, m]
        mean, std = P.mean(axis=0), P.std(axis=0)
        for i, o in enumerate(origins):
            for j, sid in enumerate(order):
                rows.append({"series_id": sid, "horizon_step": h, "time_value": int(tv[o + h]),
                             "origin_index": o, "origin_time_value": int(tv[o]),
                             "y_true": float(Y[o + h, j]), "y_pred": float(mean[i, j]),
                             "y_pred_std": float(std[i, j])})
        err = np.array([r["y_pred"] - r["y_true"] for r in rows if r["horizon_step"] == h])
        print(f"  h={h}: {len(origins)} origins x {m} locations, seed-ensemble RMSE {np.sqrt(np.mean(err ** 2)):.4f} (raw units)")
    out = pd.DataFrame(rows).sort_values(["series_id", "origin_index", "horizon_step"])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.out, index=False)
    print(f"wrote {a.out} ({len(out)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
