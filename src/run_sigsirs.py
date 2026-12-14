#!/usr/bin/env python3
"""
SigSIRS: a minimal path-signature-controlled SIRS forecaster for the EpiNode data setting.

This script does three things end-to-end:
  1. downloads the public EpiNode-compatible datasets and caches the raw API responses;
  2. builds a minimal infection path X_t = (t, log(eps + I_t)) or
     X_t = (t, log(eps + I_t), sin(clock), cos(clock));
  3. trains/evaluates SigSIRS: low-order logsignature -> tiny MLP -> bounded SIRS parameters.

Default target:
  CDC/FluView weighted ILI (wILI) for HHS1-HHS10, epiweeks 202230-202530,
  which matches the EpiNode paper's ILI benchmark period and regions.

Also supported:
  Delphi/COVIDcast CLS via fb-survey smoothed_cli for the first-wave range.

Example:
  python run_sigsirs.py --dataset ili --epochs 2000 --seeds 0,1,2,3,4

Quick smoke test without internet:
  python run_sigsirs.py --dataset synthetic --epochs 200 --seeds 0
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import requests

# Deterministic cuBLAS reductions. Must be set before the CUDA context is created, i.e.
# before torch initialises CUDA, so it has to precede the torch import.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

try:
    from tqdm import tqdm
except Exception:  # pragma: no cover
    tqdm = None


# -----------------------------
# Reproducibility / utilities
# -----------------------------


def set_seed(seed: int) -> None:
    """Seed every RNG and pin the backends so a rerun reproduces bit-for-bit.

    cudnn.benchmark picks kernels by runtime heuristics, which makes results drift between
    otherwise identical runs. That drift was ~3% on the 10-region ILI mean, large enough to
    swamp any real modelling effect, so determinism is the default here and is not optional.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    # warn_only: a few ops have no deterministic kernel; warn rather than abort the run.
    torch.use_deterministic_algorithms(True, warn_only=True)


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def sha1_text(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()[:16]


def save_json(obj: object, path: Path) -> None:
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, sort_keys=True)


def load_json(path: Path) -> object:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


# -----------------------------
# Public data downloaders
# -----------------------------


DELPHI_FLUVIEW_URL = "https://api.delphi.cmu.edu/epidata/fluview/"
DELPHI_COVIDCAST_URL = "https://api.delphi.cmu.edu/epidata/covidcast/"


def request_json_cached(
    url: str,
    params: Dict[str, str],
    cache_dir: Path,
    force: bool = False,
    sleep_s: float = 0.2,
) -> Dict:
    """GET JSON with a stable on-disk cache keyed by URL+params."""
    ensure_dir(cache_dir)
    key = sha1_text(url + "?" + "&".join(f"{k}={params[k]}" for k in sorted(params)))
    path = cache_dir / f"{key}.json"
    meta_path = cache_dir / f"{key}.meta.json"
    if path.exists() and not force:
        return load_json(path)  # type: ignore[return-value]

    headers = {"User-Agent": "SigSIRS-research-script/0.1"}
    resp = requests.get(url, params=params, headers=headers, timeout=60)
    if sleep_s > 0:
        time.sleep(sleep_s)
    try:
        resp.raise_for_status()
    except requests.HTTPError as e:
        raise RuntimeError(f"HTTP error while requesting {resp.url}: {e}\n{resp.text[:500]}") from e

    try:
        data = resp.json()
    except Exception as e:
        raise RuntimeError(f"Response was not JSON for {resp.url}: {resp.text[:500]}") from e

    save_json(data, path)
    save_json({"url": resp.url, "params": params, "downloaded_unix": time.time()}, meta_path)
    return data


def download_fluview_ili(
    cache_dir: Path,
    start_epiweek: int = 202230,
    end_epiweek: int = 202530,
    regions: Sequence[str] = tuple(f"hhs{i}" for i in range(1, 11)),
    metric: str = "wili",
    force: bool = False,
) -> pd.DataFrame:
    """Download CDC FluView/ILINet data via Delphi Epidata's fluview endpoint."""
    processed = cache_dir / "processed" / (
        f"fluview_{metric}_{start_epiweek}_{end_epiweek}_{'-'.join(regions)}.csv"
    )
    if processed.exists() and not force:
        return pd.read_csv(processed)

    params = {
        "regions": ",".join(regions),
        "epiweeks": f"{start_epiweek}-{end_epiweek}",
    }
    data = request_json_cached(DELPHI_FLUVIEW_URL, params, cache_dir / "raw" / "fluview", force=force)
    if int(data.get("result", 0)) != 1:
        raise RuntimeError(f"FluView API failed: result={data.get('result')} message={data.get('message')}")
    rows = data.get("epidata", [])
    if not rows:
        raise RuntimeError("FluView API returned zero rows.")
    df = pd.DataFrame(rows)
    if metric not in df.columns:
        raise ValueError(f"Requested metric {metric!r} not in FluView columns: {list(df.columns)}")
    df = df[["region", "epiweek", "issue", "lag", "release_date", "wili", "ili", "num_ili", "num_patients"]].copy()
    df["series_id"] = df["region"].astype(str)
    df["time_value"] = df["epiweek"].astype(int)
    df["value"] = pd.to_numeric(df[metric], errors="coerce")
    df["source"] = "delphi_fluview"
    df["metric"] = metric
    df = df.dropna(subset=["value"]).sort_values(["series_id", "time_value"]).reset_index(drop=True)
    ensure_dir(processed.parent)
    df.to_csv(processed, index=False)
    return df


def download_covidcast_cls(
    cache_dir: Path,
    start_date: int = 20210701,
    end_date: int = 20211101,
    data_source: str = "fb-survey",
    signal: str = "smoothed_cli",
    geo_type: str = "nation",
    geo_values: str = "us",
    force: bool = False,
) -> pd.DataFrame:
    """Download Delphi/COVIDcast COVID-like illness symptom signal."""
    processed = cache_dir / "processed" / (
        f"covidcast_{data_source}_{signal}_{geo_type}_{geo_values}_{start_date}_{end_date}.csv".replace("/", "-")
    )
    if processed.exists() and not force:
        return pd.read_csv(processed)

    params = {
        "data_source": data_source,
        "signals": signal,
        "geo_type": geo_type,
        "time_type": "day",
        "geo_values": geo_values,
        "time_values": f"{start_date}-{end_date}",
    }
    data = request_json_cached(DELPHI_COVIDCAST_URL, params, cache_dir / "raw" / "covidcast", force=force)
    if int(data.get("result", 0)) != 1:
        raise RuntimeError(f"COVIDcast API failed: result={data.get('result')} message={data.get('message')}")
    rows = data.get("epidata", [])
    if not rows:
        raise RuntimeError("COVIDcast API returned zero rows.")
    df = pd.DataFrame(rows)
    if "value" not in df.columns:
        raise ValueError(f"COVIDcast response has no value column: {list(df.columns)}")
    # Typical columns: geo_value, signal, time_value, value, stderr, sample_size, direction, issue, lag.
    keep = [c for c in ["geo_value", "signal", "time_value", "value", "stderr", "sample_size", "issue", "lag"] if c in df.columns]
    df = df[keep].copy()
    df["series_id"] = df.get("geo_value", pd.Series([geo_values] * len(df))).astype(str)
    df["source"] = "delphi_covidcast"
    df["metric"] = signal
    df["time_value"] = df["time_value"].astype(int)
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df = df.dropna(subset=["value"]).sort_values(["series_id", "time_value"]).reset_index(drop=True)
    ensure_dir(processed.parent)
    df.to_csv(processed, index=False)
    return df


# -----------------------------
# MMWR epiweek helpers (no external dependency)
# -----------------------------


def _mmwr_year_start(year: int):
    """Ordinal date (a Sunday) on which MMWR week 1 of `year` begins."""
    import datetime as _dt

    jan1 = _dt.date(year, 1, 1)
    wday = (jan1.weekday() + 1) % 7  # Sunday=0 ... Saturday=6
    sunday_before = jan1 - _dt.timedelta(days=wday)
    # MMWR week 1 is the first week (Sun-Sat) with >= 4 days in the new year.
    if wday <= 3:
        return sunday_before
    return sunday_before + _dt.timedelta(days=7)


def _epiweek_start_date(epiweek: int):
    import datetime as _dt

    year, week = divmod(int(epiweek), 100)
    return _mmwr_year_start(year) + _dt.timedelta(weeks=week - 1)


def _date_to_epiweek(d) -> int:
    year = d.year
    if d < _mmwr_year_start(year):
        year -= 1
    elif d >= _mmwr_year_start(year + 1):
        year += 1
    week = (d - _mmwr_year_start(year)).days // 7 + 1
    return year * 100 + week


def enumerate_epiweeks(start_epiweek: int, end_epiweek: int) -> List[int]:
    """Ordered MMWR epiweeks (YYYYWW) from start to end inclusive, handling 53-week years."""
    import datetime as _dt

    d = _epiweek_start_date(start_epiweek)
    end = _epiweek_start_date(end_epiweek)
    out: List[int] = []
    while d <= end:
        out.append(_date_to_epiweek(d))
        d += _dt.timedelta(days=7)
    return out


DELPHI_FLUSURV_URL = "https://api.delphi.cmu.edu/epidata/flusurv/"

# 14 FluSurv-NET catchment locations with the full 2010-2025 history (15 seasons).
FLUSURV_DEFAULT_LOCATIONS = (
    "CA", "CO", "CT", "GA", "MD", "MI", "MN",
    "NM", "NY_albany", "NY_rochester", "OH", "OR", "TN", "UT",
)


def download_flusurv(
    cache_dir: Path,
    start_epiweek: int = 201040,
    end_epiweek: int = 202520,
    locations: Sequence[str] = FLUSURV_DEFAULT_LOCATIONS,
    metric: str = "rate_overall",
    offseason_fill: float = 0.0,
    force: bool = False,
) -> pd.DataFrame:
    """Download CDC FluSurv-NET lab-confirmed influenza hospitalization rates (per 100k) via Delphi.

    FluSurv-NET reports weekly-incident rates only during the influenza season, so each location has an
    off-season gap. We reindex every location onto a continuous weekly MMWR-epiweek grid and fill the
    missing off-season weeks with `offseason_fill` (0 by default: influenza hospitalizations are ~0 in
    summer). A contiguous grid is required so the index-based previous-season prior (t-52) lines up
    week-to-week, exactly as in the ILI setting.
    """
    locs = [str(l) for l in locations]
    processed = cache_dir / "processed" / (
        f"flusurv_{metric}_{start_epiweek}_{end_epiweek}_{'-'.join(locs)}.csv"
    )
    if processed.exists() and not force:
        return pd.read_csv(processed)

    params = {"locations": ",".join(locs), "epiweeks": f"{start_epiweek}-{end_epiweek}"}
    data = request_json_cached(DELPHI_FLUSURV_URL, params, cache_dir / "raw" / "flusurv", force=force)
    if int(data.get("result", 0)) != 1:
        raise RuntimeError(f"FluSurv API failed: result={data.get('result')} message={data.get('message')}")
    rows = data.get("epidata", [])
    if not rows:
        raise RuntimeError("FluSurv API returned zero rows.")
    df = pd.DataFrame(rows)
    if metric not in df.columns:
        raise ValueError(f"Requested metric {metric!r} not in FluSurv columns: {sorted(df.columns)}")
    df["epiweek"] = df["epiweek"].astype(int)
    df[metric] = pd.to_numeric(df[metric], errors="coerce")

    full_weeks = enumerate_epiweeks(start_epiweek, end_epiweek)
    frames: List[pd.DataFrame] = []
    for loc in locs:
        g = df[df["location"] == loc].dropna(subset=[metric])
        if g.empty:
            continue
        # Collapse any duplicate issues to one value per epiweek, then grid + off-season fill.
        s = g.groupby("epiweek")[metric].mean().reindex(full_weeks).astype(float).fillna(offseason_fill)
        out = pd.DataFrame(
            {
                "series_id": loc,
                "time_value": [int(w) for w in full_weeks],
                "value": s.to_numpy(),
                "source": "delphi_flusurv",
                "metric": metric,
            }
        )
        frames.append(out)
    if not frames:
        raise RuntimeError(f"No FluSurv rows for requested locations {locs}.")
    result = (
        pd.concat(frames, ignore_index=True)
        .sort_values(["series_id", "time_value"])
        .reset_index(drop=True)
    )
    ensure_dir(processed.parent)
    result.to_csv(processed, index=False)
    return result


# 50 states + DC (drop FluSurv/HHS territories to keep a clean panel).
NHSN_DEFAULT_STATES = (
    "al", "ak", "az", "ar", "ca", "co", "ct", "de", "fl", "ga", "hi", "id", "il", "in", "ia",
    "ks", "ky", "la", "me", "md", "ma", "mi", "mn", "ms", "mo", "mt", "ne", "nv", "nh", "nj",
    "nm", "ny", "nc", "nd", "oh", "ok", "or", "pa", "ri", "sc", "sd", "tn", "tx", "ut", "vt",
    "va", "wa", "wv", "wi", "wy", "dc",
)


def download_nhsn_flu(
    cache_dir: Path,
    start_date: int = 20201001,
    end_date: int = 20240426,
    geo_values: Sequence[str] = NHSN_DEFAULT_STATES,
    geo_type: str = "state",
    signal: str = "confirmed_admissions_influenza_1d_prop",
    min_days_per_week: int = 4,
    force: bool = False,
) -> pd.DataFrame:
    """Download NHSN/HHS weekly influenza hospital admissions via Delphi covidcast (hhs source).

    The covidcast `hhs` source serves *daily* confirmed influenza admissions, either as raw counts
    (`confirmed_admissions_influenza_1d`) or per-100k (`..._prop`). We aggregate the daily series to
    weekly-incident values on the MMWR-epiweek grid (weekly = mean(daily) x 7 over the days present),
    matching the FluSight hospitalization target. Per-100k is the default value so the hospitalization
    experiments share the rate framing used for FluSurv-NET and for the SIRS infection proportion.
    """
    geos = [str(g).lower() for g in geo_values]
    processed = cache_dir / "processed" / (
        f"nhsn_{signal}_{geo_type}_{start_date}_{end_date}_{len(geos)}geos.csv"
    )
    if processed.exists() and not force:
        return pd.read_csv(processed)

    params = {
        "data_source": "hhs",
        "signals": signal,
        "geo_type": geo_type,
        "time_type": "day",
        "geo_values": ",".join(geos),
        "time_values": f"{start_date}-{end_date}",
    }
    data = request_json_cached(DELPHI_COVIDCAST_URL, params, cache_dir / "raw" / "covidcast", force=force)
    if int(data.get("result", 0)) != 1:
        raise RuntimeError(f"NHSN/covidcast API failed: result={data.get('result')} message={data.get('message')}")
    rows = data.get("epidata", [])
    if not rows:
        raise RuntimeError("NHSN/covidcast API returned zero rows.")
    df = pd.DataFrame(rows)
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df = df.dropna(subset=["value"]).copy()

    # Map each daily YYYYMMDD to its MMWR epiweek.
    import datetime as _dt

    def _yyyymmdd_to_epiweek(v: int) -> int:
        v = int(v)
        return _date_to_epiweek(_dt.date(v // 10000, (v // 100) % 100, v % 100))

    df["epiweek"] = df["time_value"].astype(int).map(_yyyymmdd_to_epiweek)

    frames: List[pd.DataFrame] = []
    for geo in geos:
        g = df[df["geo_value"] == geo]
        if g.empty:
            continue
        agg = g.groupby("epiweek")["value"].agg(["sum", "count"])
        # Weekly-incident estimate; require enough days to trust the week.
        weekly = (agg["sum"] * (7.0 / agg["count"])).where(agg["count"] >= min_days_per_week)
        weekly = weekly.dropna()
        if weekly.empty:
            continue
        full_weeks = enumerate_epiweeks(int(weekly.index.min()), int(weekly.index.max()))
        s = weekly.reindex(full_weeks).interpolate(limit=3).astype(float)
        s = s.dropna()
        out = pd.DataFrame(
            {
                "series_id": geo,
                "time_value": [int(w) for w in s.index],
                "value": s.to_numpy(),
                "source": "delphi_hhs_nhsn",
                "metric": signal,
            }
        )
        frames.append(out)
    if not frames:
        raise RuntimeError(f"No NHSN rows for requested geos {geos}.")
    result = (
        pd.concat(frames, ignore_index=True)
        .sort_values(["series_id", "time_value"])
        .reset_index(drop=True)
    )
    ensure_dir(processed.parent)
    result.to_csv(processed, index=False)
    return result


def make_synthetic_dataset(seed: int = 0, n_series: int = 5, n: int = 160) -> pd.DataFrame:
    """Small synthetic SIRS-like wave dataset for offline smoke tests."""
    rng = np.random.default_rng(seed)
    frames = []
    for sid in range(n_series):
        s = 0.99
        i = 0.01 + 0.005 * rng.random()
        r = 1.0 - s - i
        vals = []
        phase = rng.random() * 2 * np.pi
        for t in range(n):
            beta = 0.7 + 0.35 * np.sin(2 * np.pi * t / 52.0 + phase) + 0.05 * rng.normal()
            gamma = 0.35 + 0.03 * np.sin(2 * np.pi * t / 40.0 + phase)
            delta = 0.02 + 0.01 * np.sin(2 * np.pi * t / 70.0)
            beta = max(beta, 0.05)
            gamma = max(gamma, 0.05)
            ds = -beta * s * i + delta * r
            di = beta * s * i - gamma * i
            dr = gamma * i - delta * r
            s, i, r = s + ds, i + di, r + dr
            s, i, r = max(s, 1e-6), max(i, 1e-6), max(r, 1e-6)
            tot = s + i + r
            s, i, r = s / tot, i / tot, r / tot
            vals.append(100.0 * i + rng.normal(0, 0.05))
        df = pd.DataFrame(
            {
                "series_id": f"synthetic_{sid}",
                "time_value": np.arange(n),
                "value": np.maximum(vals, 0),
                "source": "synthetic",
                "metric": "infection_percent",
            }
        )
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


# -----------------------------
# Signature / logsignature features
# -----------------------------


def _tensor_prod(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if a.ndim == 0:
        return a * b
    if b.ndim == 0:
        return a * b
    return np.tensordot(a, b, axes=0)


def _outer_power(v: np.ndarray, k: int) -> np.ndarray:
    out = v
    for _ in range(k - 1):
        out = np.tensordot(out, v, axes=0)
    return out


def tensor_multiply(A: List[np.ndarray], B: List[np.ndarray], depth: int) -> List[np.ndarray]:
    """Truncated tensor algebra product."""
    out: List[np.ndarray] = []
    for k in range(depth + 1):
        acc = None
        for j in range(k + 1):
            term = _tensor_prod(A[j], B[k - j])
            acc = term if acc is None else acc + term
        assert acc is not None
        out.append(acc)
    return out


def exp_increment(dx: np.ndarray, depth: int) -> List[np.ndarray]:
    levels: List[np.ndarray] = [np.array(1.0)]
    for k in range(1, depth + 1):
        levels.append(_outer_power(dx, k) / math.factorial(k))
    return levels


def signature_tensor(path: np.ndarray, depth: int) -> List[np.ndarray]:
    """Signature of a piecewise-linear path, returned as full tensors up to depth."""
    if path.ndim != 2:
        raise ValueError(f"path must have shape [length, channels], got {path.shape}")
    d = path.shape[1]
    S: List[np.ndarray] = [np.array(1.0)] + [np.zeros((d,) * k, dtype=float) for k in range(1, depth + 1)]
    increments = np.diff(path, axis=0)
    for dx in increments:
        S = tensor_multiply(S, exp_increment(dx.astype(float), depth), depth)
    return S


def log_signature_tensor(path: np.ndarray, depth: int) -> List[np.ndarray]:
    """Full tensor-coordinate logsignature via log(1 + (Sig - 1))."""
    S = signature_tensor(path, depth)
    d = path.shape[1]
    identity: List[np.ndarray] = [np.array(1.0)] + [np.zeros((d,) * k, dtype=float) for k in range(1, depth + 1)]
    A = [S[k] - identity[k] for k in range(depth + 1)]

    out: List[np.ndarray] = [np.array(0.0)] + [np.zeros((d,) * k, dtype=float) for k in range(1, depth + 1)]
    P = A
    for m in range(1, depth + 1):
        coeff = ((-1.0) ** (m + 1)) / float(m)
        for k in range(1, depth + 1):
            out[k] = out[k] + coeff * P[k]
        P = tensor_multiply(P, A, depth)
    return out


def logsig2d_lie_depth3(path: np.ndarray) -> np.ndarray:
    """
    Five-dimensional Hall/Lyndon-style 2D logsignature coordinates up to depth 3.

    For channels x=0, y=1, basis:
      level 1: x, y
      level 2: [x,y]
      level 3: [x,[x,y]], [y,[x,y]]

    This is the deliberately tiny feature vector used by SigSIRS-d3.
    """
    if path.shape[1] != 2:
        raise ValueError("logsig2d_lie_depth3 requires a 2D path")
    L = log_signature_tensor(path, depth=3)
    l1 = L[1]
    l2 = L[2]
    l3 = L[3]
    # For [x,y] = xy - yx, coefficient c has L_xy=c and L_yx=-c.
    c_xy = 0.5 * (l2[0, 1] - l2[1, 0])
    # For [x,[x,y]] = xxy - 2xyx + yxx.
    u_est = np.array([l3[0, 0, 1], -0.5 * l3[0, 1, 0], l3[1, 0, 0]])
    u = float(np.mean(u_est))
    # For [y,[x,y]] = 2yxy - yyx - xyy.
    v_est = np.array([0.5 * l3[1, 0, 1], -l3[1, 1, 0], -l3[0, 1, 1]])
    v = float(np.mean(v_est))
    return np.array([l1[0], l1[1], c_xy, u, v], dtype=np.float32)


def logsig2d_lie_depth2(path: np.ndarray) -> np.ndarray:
    """Depth-2 Lie coordinates of a 2D path: the two increments and the signed area [x,y].

    The logsignature is graded, so these are exactly the first three coordinates of
    logsig2d_lie_depth3. Used by the depth sweep (clock_lie2).
    """
    return logsig2d_lie_depth3(path)[:3]


def logsig2d_lie_depth4(path: np.ndarray) -> np.ndarray:
    """Depth-4 Lie coordinates of a 2D path: the five of logsig2d_lie_depth3 plus three at level 4.

    Level 4 of the free Lie algebra on two letters has dimension 3. A Lie element is determined by
    its coefficients on the Lyndon words, because the standard bracketing of a Lyndon word w has
    coefficient 1 on w and is otherwise supported on larger words. The coefficients on xxxy, xxyy
    and xyyy are therefore a basis for level 4. Used by the depth sweep (clock_lyn4).
    """
    if path.shape[1] != 2:
        raise ValueError("logsig2d_lie_depth4 requires a 2D path")
    l4 = log_signature_tensor(path, depth=4)[4]
    level4 = np.array([l4[0, 0, 0, 1], l4[0, 0, 1, 1], l4[0, 1, 1, 1]], dtype=np.float32)
    return np.concatenate([logsig2d_lie_depth3(path), level4]).astype(np.float32)


def full_logsig_features(path: np.ndarray, depth: int = 3) -> np.ndarray:
    L = log_signature_tensor(path, depth=depth)
    return np.concatenate([L[k].reshape(-1) for k in range(1, depth + 1)]).astype(np.float32)


def logsig2_intervals(path: np.ndarray, n_intervals: int) -> np.ndarray:
    """Vectorized depth-2 logsignature over consecutive intervals of a path.

    For a piecewise-linear C-channel path, the depth-2 logsignature of each
    interval is [increment (C), signed Levy areas (C*(C-1)/2)] with the closed
    form  area_ij = 0.5 * sum_k (Xs_ki dX_kj - Xs_kj dX_ki).  No generic tensor
    algebra, just einsum, so it is fast and fully vectorized across substeps.

    Returns an array of shape [n_intervals, C + C*(C-1)/2].
    """
    L, C = path.shape
    d_log = C + C * (C - 1) // 2
    bounds = np.linspace(0, L - 1, n_intervals + 1).astype(int)
    iu, ju = np.triu_indices(C, k=1)
    out = np.zeros((n_intervals, d_log), dtype=np.float32)
    for j in range(n_intervals):
        seg = path[bounds[j] : bounds[j + 1] + 1]
        if len(seg) < 2:
            continue
        d = np.diff(seg, axis=0)              # [m, C]
        xs = seg[:-1] - seg[0]                # [m, C] start-relative path
        level1 = seg[-1] - seg[0]             # [C]
        area = 0.5 * (xs.T @ d - d.T @ xs)    # [C, C] antisymmetric
        out[j, :C] = level1
        out[j, C:] = area[iu, ju]
    return out


def _season_phase_from_time_values(time_values: Optional[np.ndarray], length: int, season_length: int) -> np.ndarray:
    """
    Return a phase in [0,1) for weekly epiweeks, daily YYYYMMDD values, or generic indices.

    - Epiweeks use the final two digits as CDC/MMWR week number.
    - YYYYMMDD integers use day-of-year.
    - Other numeric sequences fall back to modulo season_length.
    """
    if time_values is None:
        idx = np.arange(length, dtype=float)
        return (idx % float(season_length)) / float(season_length)

    arr = np.asarray(time_values)
    phase = np.zeros(length, dtype=float)
    for j, v in enumerate(arr):
        try:
            iv = int(v)
        except Exception:
            phase[j] = (j % float(season_length)) / float(season_length)
            continue

        # Weekly epiweek: YYYYWW, e.g. 202435. This is the ILI case.
        if 100000 <= iv <= 999999:
            week = iv % 100
            # CDC data can occasionally contain week 53. Map smoothly onto the annual circle.
            denom = 53.0 if week == 53 else float(season_length)
            phase[j] = ((week - 1) % denom) / denom
        # Daily date: YYYYMMDD, e.g. 20210701. This is the CLS case.
        elif 10000000 <= iv <= 99999999:
            import datetime as _dt
            year = iv // 10000
            month = (iv // 100) % 100
            day = iv % 100
            try:
                d = _dt.date(year, month, day)
                phase[j] = (d.timetuple().tm_yday - 1) / (366.0 if year % 4 == 0 else 365.0)
            except Exception:
                phase[j] = (j % float(season_length)) / float(season_length)
        else:
            phase[j] = (float(iv) % float(season_length)) / float(season_length)
    return phase.astype(float)


def make_path_features(
    window_values_norm: np.ndarray,
    eps: float = 1e-4,
    feature_kind: str = "lie3",
    window_time_values: Optional[np.ndarray] = None,
    season_length: int = 52,
    rde_intervals: int = 6,
) -> np.ndarray:
    """Build the requested path and return logsignature/static features.

    Main simple path:
      lie3/full3/full4/raw: X=(relative_time, normalized_log_I)

    Calendar path, still univariate in observed data:
      clock_lie3/clock3: X=(relative_time, normalized_log_I, sin(2pi week), cos(2pi week))
      clock_lie4/clock4: same path, depth 4

    The deterministic clock is not an exogenous epidemiological covariate; it is a known calendar coordinate.
    """
    if np.any(window_values_norm < 0):
        raise ValueError("normalized infection values must be nonnegative")
    L = len(window_values_norm)
    t = np.linspace(0.0, 1.0, L, dtype=float)
    raw = window_values_norm.astype(float)
    y = np.log(eps + raw)
    # Shape channel for signatures. The endpoint level keeps net change; I_t is also passed separately.
    y = (y - y.mean()) / (y.std() + 1e-6)
    base_path = np.stack([t, y], axis=1)

    # Small static features help the decoder recover information removed by the per-window shape normalization.
    dy = np.diff(y)
    stat = np.array(
        [
            float(raw[-1]),
            float(np.mean(raw)),
            float(np.std(raw)),
            float(raw[-1] - raw[0]),
            float(dy[-1]) if len(dy) else 0.0,
        ],
        dtype=np.float32,
    )

    if feature_kind == "rde":
        # Per-interval depth-2 logsignatures of the 4-channel calendar path, for the
        # log-ODE Neural RDE. Sequence is flattened then split back inside the model.
        phase = _season_phase_from_time_values(window_time_values, L, season_length)
        sin_c = np.sin(2.0 * np.pi * phase)
        cos_c = np.cos(2.0 * np.pi * phase)
        P = np.stack([t, y, sin_c, cos_c], axis=1)  # [L, 4]
        seq = logsig2_intervals(P, n_intervals=rde_intervals)  # [n_intervals, 10]
        return np.concatenate([seq.reshape(-1), stat], axis=0).astype(np.float32)

    if feature_kind == "lie3":
        return np.concatenate([logsig2d_lie_depth3(base_path), stat], axis=0).astype(np.float32)
    if feature_kind == "full3":
        return np.concatenate([full_logsig_features(base_path, depth=3), stat], axis=0).astype(np.float32)
    if feature_kind == "full4":
        return np.concatenate([full_logsig_features(base_path, depth=4), stat], axis=0).astype(np.float32)
    if feature_kind == "raw":
        return stat.astype(np.float32)

    if feature_kind in {"clock_lie3", "clock3", "clock_full3"}:
        phase = _season_phase_from_time_values(window_time_values, L, season_length)
        sin_c = np.sin(2.0 * np.pi * phase)
        cos_c = np.cos(2.0 * np.pi * phase)
        # Fast low-order pairwise logsignatures. This avoids the expensive full 4D tensor while
        # preserving the key interactions: infection-time, infection-season, and the clock loop.
        feats = [
            logsig2d_lie_depth3(np.stack([t, y], axis=1)),
            logsig2d_lie_depth3(np.stack([sin_c, y], axis=1)),
            logsig2d_lie_depth3(np.stack([cos_c, y], axis=1)),
            logsig2d_lie_depth3(np.stack([sin_c, cos_c], axis=1)),
        ]
        clock_stat = np.array([sin_c[-1], cos_c[-1]], dtype=np.float32)
        seasonal_moments = np.array(
            [
                float(np.mean(raw * sin_c)),
                float(np.mean(raw * cos_c)),
                float(raw[-1] * sin_c[-1]),
                float(raw[-1] * cos_c[-1]),
            ],
            dtype=np.float32,
        )
        return np.concatenate(feats + [stat, clock_stat, seasonal_moments], axis=0).astype(np.float32)
    if feature_kind == "clock_raw":
        # The non-signature half of clock_lie3: identical calendar information and identical window
        # summaries, with the depth-3 Lie coordinates removed. Holding the calendar fixed is what makes
        # the comparison isolate the iterated integrals rather than the seasonal clock.
        phase = _season_phase_from_time_values(window_time_values, L, season_length)
        sin_c = np.sin(2.0 * np.pi * phase)
        cos_c = np.cos(2.0 * np.pi * phase)
        clock_stat = np.array([sin_c[-1], cos_c[-1]], dtype=np.float32)
        seasonal_moments = np.array(
            [
                float(np.mean(raw * sin_c)),
                float(np.mean(raw * cos_c)),
                float(raw[-1] * sin_c[-1]),
                float(raw[-1] * cos_c[-1]),
            ],
            dtype=np.float32,
        )
        return np.concatenate([stat, clock_stat, seasonal_moments], axis=0).astype(np.float32)

    if feature_kind in {"clock_lie2", "clock_lyn4"}:
        # Depth sweep around clock_lie3: the same four sub-paths and the same eleven summaries, with
        # the Lie coordinates truncated at depth 2 or extended to depth 4.
        sub = logsig2d_lie_depth2 if feature_kind == "clock_lie2" else logsig2d_lie_depth4
        phase = _season_phase_from_time_values(window_time_values, L, season_length)
        sin_c = np.sin(2.0 * np.pi * phase)
        cos_c = np.cos(2.0 * np.pi * phase)
        feats = [
            sub(np.stack([t, y], axis=1)),
            sub(np.stack([sin_c, y], axis=1)),
            sub(np.stack([cos_c, y], axis=1)),
            sub(np.stack([sin_c, cos_c], axis=1)),
        ]
        clock_stat = np.array([sin_c[-1], cos_c[-1]], dtype=np.float32)
        seasonal_moments = np.array(
            [
                float(np.mean(raw * sin_c)),
                float(np.mean(raw * cos_c)),
                float(raw[-1] * sin_c[-1]),
                float(raw[-1] * cos_c[-1]),
            ],
            dtype=np.float32,
        )
        return np.concatenate(feats + [stat, clock_stat, seasonal_moments], axis=0).astype(np.float32)

    if feature_kind in {"clock_lie4", "clock4", "clock_full4"}:
        phase = _season_phase_from_time_values(window_time_values, L, season_length)
        sin_c = np.sin(2.0 * np.pi * phase)
        cos_c = np.cos(2.0 * np.pi * phase)
        feats = [
            full_logsig_features(np.stack([t, y], axis=1), depth=4),
            full_logsig_features(np.stack([sin_c, y], axis=1), depth=4),
            full_logsig_features(np.stack([cos_c, y], axis=1), depth=4),
            full_logsig_features(np.stack([sin_c, cos_c], axis=1), depth=4),
        ]
        clock_stat = np.array([sin_c[-1], cos_c[-1]], dtype=np.float32)
        seasonal_moments = np.array(
            [
                float(np.mean(raw * sin_c)),
                float(np.mean(raw * cos_c)),
                float(raw[-1] * sin_c[-1]),
                float(raw[-1] * cos_c[-1]),
            ],
            dtype=np.float32,
        )
        return np.concatenate(feats + [stat, clock_stat, seasonal_moments], axis=0).astype(np.float32)

    raise ValueError(f"unknown feature_kind={feature_kind!r}")


@dataclasses.dataclass
class Standardizer:
    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, x: np.ndarray) -> "Standardizer":
        mean = x.mean(axis=0)
        std = x.std(axis=0)
        std = np.where(std < 1e-6, 1.0, std)
        return cls(mean=mean.astype(np.float32), std=std.astype(np.float32))

    def transform(self, x: np.ndarray) -> np.ndarray:
        return ((x - self.mean) / self.std).astype(np.float32)


@dataclasses.dataclass
class SeriesData:
    series_id: str
    time_value: np.ndarray
    y: np.ndarray
    scale: float
    y_norm: np.ndarray
    split_idx: int
    horizon: int


@dataclasses.dataclass
class BuiltDataset:
    X: np.ndarray
    i0: np.ndarray
    Y: np.ndarray
    mask: np.ndarray
    seasonal_prior: np.ndarray
    series_ids: List[str]
    origins: List[int]


@dataclasses.dataclass
class EvalCase:
    series: SeriesData
    X: np.ndarray
    i0: float
    Y_norm: np.ndarray
    seasonal_prior_norm: np.ndarray
    origin: int


def make_seasonal_prior_norm(s: "SeriesData", origin: int, horizon: int, season: int = 52) -> np.ndarray:
    """Causal previous-season prior on the normalized scale.

    For ILI this is the previous year's value for the same forecast horizon. When a previous-season
    index is unavailable, fall back to persistence. It uses only values observed at or before the
    forecast origin for the default ILI horizon (< season length).
    """
    out = np.zeros(horizon, dtype=np.float32)
    for h in range(1, horizon + 1):
        idx = origin + h - season
        if 0 <= idx <= origin:
            out[h - 1] = float(s.y_norm[idx])
        else:
            out[h - 1] = float(s.y_norm[origin])
    return np.clip(out, 1e-7, 0.95).astype(np.float32)


def build_series_data(
    df: pd.DataFrame,
    split: float,
    horizon_arg: Optional[int],
    min_scale: float = 1.0,
    scale_multiplier: float = 1.25,
    split_time: Optional[int] = None,
) -> List[SeriesData]:
    series_list: List[SeriesData] = []
    for sid, g in df.groupby("series_id", sort=True):
        g = g.sort_values("time_value")
        y = pd.to_numeric(g["value"], errors="coerce").to_numpy(dtype=np.float32)
        time_value = g["time_value"].to_numpy()
        good = np.isfinite(y)
        y, time_value = y[good], time_value[good]
        if len(y) < 20:
            continue
        if split_time is not None:
            # Absolute cut: training prefix is every week with time_value <= split_time.
            # This keeps the evaluation window fixed while extra history grows the train set.
            split_idx = int(np.count_nonzero(time_value.astype(np.int64) <= int(split_time)))
        else:
            split_idx = int(math.floor(split * len(y)))
        split_idx = max(2, min(split_idx, len(y) - 2))
        horizon = int(horizon_arg) if horizon_arg is not None else len(y) - split_idx
        horizon = max(1, min(horizon, len(y) - split_idx))
        train_max = float(np.nanmax(y[:split_idx])) if split_idx > 0 else float(np.nanmax(y))
        scale = max(min_scale, scale_multiplier * train_max, 1e-6)
        y_norm = np.clip(y / scale, 1e-7, 0.95).astype(np.float32)
        series_list.append(
            SeriesData(
                series_id=str(sid),
                time_value=time_value,
                y=y,
                scale=float(scale),
                y_norm=y_norm,
                split_idx=split_idx,
                horizon=horizon,
            )
        )
    if not series_list:
        raise RuntimeError("No usable series were found after preprocessing.")
    return series_list


def build_training_dataset(
    series_list: Sequence[SeriesData],
    lookback: int,
    feature_kind: str,
    eps: float,
    stride: int = 1,
    season_length: int = 52,
    masked_partial_horizons: bool = True,
    series_features: bool = True,
    rde_intervals: int = 6,
) -> BuiltDataset:
    """Build training samples.

    The original version only trained on origins whose *entire* forecast horizon was inside the
    training prefix. With EpiNode-style ILI (157 weeks, 70/30 split, 52-week lookback, 48-week
    horizon), that creates only 10 training samples per HHS region.

    By default we now use all causal training origins and mask unavailable future steps. This keeps
    evaluation unchanged, avoids using test data, and increases the ILI training set from roughly
    10 to 57 samples per region.
    """
    Xs: List[np.ndarray] = []
    i0s: List[float] = []
    Ys: List[np.ndarray] = []
    Ms: List[np.ndarray] = []
    Ps: List[np.ndarray] = []
    sids: List[str] = []
    origins: List[int] = []
    series_vocab = [s.series_id for s in series_list]
    series_to_idx = {sid: j for j, sid in enumerate(series_vocab)}
    for s in series_list:
        H = s.horizon
        first_origin = lookback - 1
        if masked_partial_horizons:
            # At least one observed future point must remain in the training prefix.
            last_origin = s.split_idx - 2
        else:
            # Legacy strict mode: full H-step horizon must be inside the training prefix.
            last_origin = s.split_idx - H - 1
        if last_origin < first_origin:
            continue
        for origin in range(first_origin, last_origin + 1, stride):
            window = s.y_norm[origin - lookback + 1 : origin + 1]
            window_t = s.time_value[origin - lookback + 1 : origin + 1]
            if len(window) != lookback:
                continue
            available = min(H, s.split_idx - origin - 1)
            if available <= 0:
                continue
            target = np.zeros(H, dtype=np.float32)
            mask = np.zeros(H, dtype=np.float32)
            target[:available] = s.y_norm[origin + 1 : origin + 1 + available].astype(np.float32)
            mask[:available] = 1.0
            x = make_path_features(
                window,
                eps=eps,
                feature_kind=feature_kind,
                window_time_values=window_t,
                season_length=season_length,
                rde_intervals=rde_intervals,
            )
            if series_features and len(series_vocab) > 1:
                sid_feat = np.zeros(len(series_vocab), dtype=np.float32)
                sid_feat[series_to_idx[s.series_id]] = 1.0
                x = np.concatenate([x, sid_feat], axis=0).astype(np.float32)
            Xs.append(x)
            i0s.append(float(s.y_norm[origin]))
            Ys.append(target)
            Ms.append(mask)
            Ps.append(make_seasonal_prior_norm(s, origin, H, season=season_length))
            sids.append(s.series_id)
            origins.append(origin)
    if not Xs:
        msg = (
            "No training samples. Try smaller --lookback, smaller --horizon, or disable strict horizon mode. "
            "For EpiNode-style ILI, the fixed code defaults to masked partial horizons."
        )
        raise RuntimeError(msg)
    Hs = {len(y) for y in Ys}
    if len(Hs) != 1:
        raise RuntimeError(f"Mixed horizons in built dataset: {sorted(Hs)}. Set --horizon explicitly.")
    return BuiltDataset(
        X=np.stack(Xs).astype(np.float32),
        i0=np.array(i0s, dtype=np.float32),
        Y=np.stack(Ys).astype(np.float32),
        mask=np.stack(Ms).astype(np.float32),
        seasonal_prior=np.stack(Ps).astype(np.float32),
        series_ids=sids,
        origins=origins,
    )


def build_eval_cases(
    series_list: Sequence[SeriesData],
    lookback: int,
    feature_kind: str,
    eps: float,
    season_length: int = 52,
    series_features: bool = True,
    rde_intervals: int = 6,
    eval_stride: int = 0,
    eval_horizon: int = 0,
) -> List[EvalCase]:
    """Build evaluation cases.

    Default (eval_stride<=0): one case per series at the split origin, forecasting the full H-step
    holdout. This is the canonical single-origin evaluation and is byte-for-byte unchanged.

    Rolling (eval_stride>0): a case at every origin from the split through the end of the record,
    stepped by eval_stride, each scored over the next min(eval_horizon, remaining) weeks. The model
    still produces its full H-step forecast driven by an H-step seasonal prior; only the number of
    scored steps is capped. This is the FluSight-style k-week-ahead protocol on the identical model.
    """
    cases: List[EvalCase] = []
    series_vocab = [s.series_id for s in series_list]
    series_to_idx = {sid: j for j, sid in enumerate(series_vocab)}
    rolling = eval_stride is not None and eval_stride > 0
    for s in series_list:
        H = s.horizon
        origins = (
            range(s.split_idx - 1, len(s.y_norm) - 1, eval_stride) if rolling else [s.split_idx - 1]
        )
        for origin in origins:
            if origin - lookback + 1 < 0:
                continue
            window = s.y_norm[origin - lookback + 1 : origin + 1]
            window_t = s.time_value[origin - lookback + 1 : origin + 1]
            if len(window) != lookback:
                continue
            remaining = len(s.y_norm) - 1 - origin
            if rolling:
                score_h = min(eval_horizon, H) if eval_horizon > 0 else H
                avail = min(score_h, remaining)
                if avail <= 0:
                    continue
            else:
                if remaining < H:
                    continue
                avail = H
            target = s.y_norm[origin + 1 : origin + 1 + avail]
            X = make_path_features(
                window,
                eps=eps,
                feature_kind=feature_kind,
                window_time_values=window_t,
                season_length=season_length,
                rde_intervals=rde_intervals,
            )
            if series_features and len(series_vocab) > 1:
                sid_feat = np.zeros(len(series_vocab), dtype=np.float32)
                sid_feat[series_to_idx[s.series_id]] = 1.0
                X = np.concatenate([X, sid_feat], axis=0).astype(np.float32)
            cases.append(
                EvalCase(
                    series=s,
                    X=X.astype(np.float32),
                    i0=float(s.y_norm[origin]),
                    Y_norm=target,
                    seasonal_prior_norm=make_seasonal_prior_norm(s, origin, H, season=season_length),
                    origin=origin,
                )
            )
    if not cases:
        raise RuntimeError("No evaluation cases. Try smaller --lookback.")
    return cases


# -----------------------------
# SigSIRS model
# -----------------------------


def _check_init_level(use_seasonal_anchor: bool, init_level: float) -> float:
    """The starting level of an unanchored decoder must lie strictly inside the clamp range."""
    if not use_seasonal_anchor and not (1e-7 < init_level < 0.95):
        raise ValueError(
            f"an unanchored decoder needs 1e-7 < init_level < 0.95, got {init_level}: with nothing "
            "added to its zero-initialized output, it would start on the clamp floor and never train"
        )
    return float(init_level)


def _start_unanchored_at_level(final: nn.Linear, use_seasonal_anchor: bool, n_harmonics: int,
                               init_level: float) -> None:
    """Start an unanchored decoder at a constant level inside the valid range.

    With the seasonal anchor the decoded correction is added to the prior, so a zero-initialized
    final layer starts the forecast at seasonal naive, inside [1e-7, 0.95]. Without the anchor nothing
    is added, so the same initialization starts every forecast at 0, below the clamp floor. torch.clamp
    passes no gradient to an input outside its range, so that model never leaves the floor: its
    forecasts stay at about 1e-7 for every series and every seed, which is what the unanchored NHSN
    runs before 13 Dec 2026 produced. Here the unanchored decoder instead starts at `init_level`, the
    mean normalized training target, where the clamp is the identity and gradients flow. Only the bias
    of the constant basis column (or every output, without a basis) changes. Weights stay zero, no
    random draw is added, and the anchored path is untouched, so anchored runs reproduce exactly.
    """
    if use_seasonal_anchor:
        return
    with torch.no_grad():
        if n_harmonics > 0:
            final.bias[0] = init_level  # basis column 0 is the constant, so this shifts every step
        else:
            final.bias.fill_(init_level)


class SigForecast(nn.Module):
    """Direct regression from path-signature features to forecast trajectory.

    Maps [features, i0] → K coefficients → forecast residual → forecast[H].

    With n_harmonics>0 the network outputs K = 1 + 2*n_harmonics Fourier
    coefficients that are decoded through a fixed basis matrix to a smooth
    H-step correction over the seasonal prior. This collapses the effective
    output dimensionality from H to K, acting as the same regularisation that
    the SIRS ODE provides — but without assuming epidemic dynamics.

    With n_harmonics=0 the network outputs H values directly (the original
    residual formulation, useful as an ablation).
    """

    def __init__(
        self,
        feature_dim: int,
        horizon: int,
        width: int = 64,
        depth: int = 2,
        use_seasonal_anchor: bool = True,
        n_harmonics: int = 4,
        init_level: float = 0.0,
    ) -> None:
        super().__init__()
        self.horizon = horizon
        self.use_seasonal_anchor = use_seasonal_anchor
        self.n_harmonics = n_harmonics
        self.init_level = _check_init_level(use_seasonal_anchor, init_level)

        if n_harmonics > 0:
            n_basis = 1 + 2 * n_harmonics
            t = torch.arange(1, horizon + 1, dtype=torch.float32) / horizon
            cols = [torch.ones(horizon, dtype=torch.float32)]
            for k in range(1, n_harmonics + 1):
                cols.append(torch.sin(2.0 * math.pi * k * t))
                cols.append(torch.cos(2.0 * math.pi * k * t))
            self.register_buffer("basis", torch.stack(cols, dim=1))  # [H, n_basis]
            out_dim = n_basis
        else:
            out_dim = horizon

        in_dim = feature_dim + 1  # features + i0
        layers: List[nn.Module] = []
        if depth == 0:
            layers.append(nn.Linear(in_dim, out_dim))
        else:
            cur = in_dim
            for _ in range(depth):
                layers += [nn.Linear(cur, width), nn.Tanh()]
                cur = width
            layers.append(nn.Linear(cur, out_dim))
        self.net = nn.Sequential(*layers)
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)
        # Zero-init final layer → residual starts at zero → prediction = seasonal naive.
        final = list(self.net.children())[-1]
        if isinstance(final, nn.Linear):
            nn.init.zeros_(final.weight)
            nn.init.zeros_(final.bias)
            _start_unanchored_at_level(final, self.use_seasonal_anchor, self.n_harmonics, self.init_level)

    def forward(
        self,
        features: torch.Tensor,
        i0: torch.Tensor,
        seasonal_prior: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        x = torch.cat([features, i0.view(-1, 1)], dim=-1)
        out = self.net(x)  # [B, out_dim]
        if self.n_harmonics > 0:
            residual = out @ self.basis.T  # [B, H]
        else:
            residual = out
        prior = torch.clamp(seasonal_prior, min=1e-7, max=0.95) if (self.use_seasonal_anchor and seasonal_prior is not None) else None
        if prior is not None:
            pred_I = torch.clamp(prior + residual, min=1e-7, max=0.95)
        else:
            pred_I = torch.clamp(residual, min=1e-7, max=0.95)
        dummy_params = pred_I.new_zeros(pred_I.shape[0], self.horizon, 3)
        dummy_comps = pred_I.new_zeros(pred_I.shape[0], self.horizon, 3)
        return pred_I, dummy_params, dummy_comps, None


class NeuralRDE(nn.Module):
    """Log-ODE Neural RDE encoder + smooth residual decoder.

    The lookback path is summarised by per-interval depth-2 logsignatures. A
    latent state is driven through the intervals by the log-ODE recurrence

        z_{j+1} = z_j + F_theta(z_j) @ S_j

    where F_theta(z) is a learned [latent, d_logsig] matrix and S_j is the j-th
    interval logsignature. This is the Morrill et al. (2021) Neural RDE. The
    final latent decodes to Fourier coefficients of a smooth correction over the
    seasonal prior (zero-initialised, so training starts at seasonal naive).

    Everything is batched: the only Python loop is over the handful of intervals.
    """

    def __init__(
        self,
        n_intervals: int,
        d_logsig: int,
        n_static: int,
        horizon: int,
        latent: int = 16,
        width: int = 64,
        use_seasonal_anchor: bool = True,
        n_harmonics: int = 8,
        init_level: float = 0.0,
    ) -> None:
        super().__init__()
        self.n_intervals = n_intervals
        self.d_logsig = d_logsig
        self.n_static = n_static
        self.horizon = horizon
        self.latent = latent
        self.use_seasonal_anchor = use_seasonal_anchor
        self.n_harmonics = n_harmonics
        self.init_level = _check_init_level(use_seasonal_anchor, init_level)

        self.z0_net = nn.Sequential(nn.Linear(n_static, latent), nn.Tanh())
        self.field = nn.Sequential(
            nn.Linear(latent, width), nn.Tanh(), nn.Linear(width, latent * d_logsig)
        )

        if n_harmonics > 0:
            n_basis = 1 + 2 * n_harmonics
            t = torch.arange(1, horizon + 1, dtype=torch.float32) / horizon
            cols = [torch.ones(horizon, dtype=torch.float32)]
            for k in range(1, n_harmonics + 1):
                cols.append(torch.sin(2.0 * math.pi * k * t))
                cols.append(torch.cos(2.0 * math.pi * k * t))
            self.register_buffer("basis", torch.stack(cols, dim=1))  # [H, n_basis]
            out_dim = n_basis
        else:
            out_dim = horizon
        self.readout = nn.Linear(latent, out_dim)
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)
        # Small field init keeps the latent ODE near-identity early on.
        last_field = self.field[-1]
        nn.init.zeros_(last_field.weight)
        nn.init.zeros_(last_field.bias)
        # Zero readout → starts at pure seasonal naive.
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)
        _start_unanchored_at_level(self.readout, self.use_seasonal_anchor, self.n_harmonics, self.init_level)

    def forward(
        self,
        features: torch.Tensor,
        i0: torch.Tensor,
        seasonal_prior: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        B = features.shape[0]
        seq_len = self.n_intervals * self.d_logsig
        seq = features[:, :seq_len].reshape(B, self.n_intervals, self.d_logsig)
        stat = features[:, seq_len:]
        z = self.z0_net(stat)  # [B, latent]
        for j in range(self.n_intervals):
            S = seq[:, j, :]  # [B, d_logsig]
            M = self.field(z).reshape(B, self.latent, self.d_logsig)
            dz = torch.bmm(M, S.unsqueeze(-1)).squeeze(-1)  # [B, latent]
            z = z + dz
        out = self.readout(z)
        residual = out @ self.basis.T if self.n_harmonics > 0 else out
        if self.use_seasonal_anchor and seasonal_prior is not None:
            prior = torch.clamp(seasonal_prior, min=1e-7, max=0.95)
            pred_I = torch.clamp(prior + residual, min=1e-7, max=0.95)
        else:
            pred_I = torch.clamp(residual, min=1e-7, max=0.95)
        dummy = pred_I.new_zeros(B, self.horizon, 3)
        return pred_I, dummy, dummy, None


class SigSIRS(nn.Module):
    def __init__(
        self,
        feature_dim: int,
        horizon: int,
        width: int = 32,
        depth: int = 2,
        beta_bounds: Tuple[float, float] = (0.01, 8.0),
        gamma_bounds: Tuple[float, float] = (0.01, 4.0),
        delta_bounds: Tuple[float, float] = (0.0, 2.0),
        dt: float = 1.0,
        solver: str = "rk4",
        use_seasonal_anchor: bool = True,
        anchor_bias: float = -4.0,
        max_anchor_gate: float = 0.35,
    ) -> None:
        super().__init__()
        self.horizon = int(horizon)
        self.beta_bounds = beta_bounds
        self.gamma_bounds = gamma_bounds
        self.delta_bounds = delta_bounds
        self.dt = float(dt)
        self.solver = solver.lower()
        if self.solver not in {"euler", "rk4"}:
            raise ValueError(f"unknown solver={solver!r}; expected 'euler' or 'rk4'")
        self.use_seasonal_anchor = bool(use_seasonal_anchor)
        self.anchor_bias = float(anchor_bias)
        self.max_anchor_gate = float(max_anchor_gate)
        layers: List[nn.Module] = []
        in_dim = feature_dim
        for _ in range(depth):
            layers += [nn.Linear(in_dim, width), nn.Tanh()]
            in_dim = width
        # One logit for initial S/R split, plus 3*H logits for beta/gamma/delta.
        # If using a seasonal anchor, add H gate logits for a convex blend:
        #   I_final = (1-gate)*I_prev_season + gate*I_sirs.
        output_dim = 1 + 3 * self.horizon + (self.horizon if self.use_seasonal_anchor else 0)
        layers.append(nn.Linear(in_dim, output_dim))
        self.net = nn.Sequential(*layers)
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    @staticmethod
    def _bound(x: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
        return lo + (hi - lo) * torch.sigmoid(x)

    def forward(
        self,
        features: torch.Tensor,
        i0: torch.Tensor,
        seasonal_prior: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """
        Returns:
          I_pred: [B,H]
          params: [B,H,3] with beta/gamma/delta
          compartments: [B,H,3] with S/I/R after each step
          gate: [B,H] seasonal anchor gate values, or None if not using anchor
        """
        out = self.net(features)
        split_logit = out[:, 0]
        raw_end = 1 + 3 * self.horizon
        raw = out[:, 1:raw_end].reshape(-1, self.horizon, 3)
        beta = self._bound(raw[..., 0], *self.beta_bounds)
        gamma = self._bound(raw[..., 1], *self.gamma_bounds)
        delta = self._bound(raw[..., 2], *self.delta_bounds)
        params = torch.stack([beta, gamma, delta], dim=-1)

        i0 = torch.clamp(i0.view(-1), min=1e-7, max=0.95)
        remain = torch.clamp(1.0 - i0, min=1e-6)
        s0 = remain * torch.sigmoid(split_logit)
        r0 = remain - s0
        state = torch.stack([s0, i0, r0], dim=-1)

        states: List[torch.Tensor] = []
        for h in range(self.horizon):
            state = self._step(state, params[:, h, :])
            states.append(state)
        comps = torch.stack(states, dim=1)
        sirs_I = comps[:, :, 1]
        gate_out: Optional[torch.Tensor] = None
        if self.use_seasonal_anchor and seasonal_prior is not None:
            gate_logits = out[:, raw_end : raw_end + self.horizon]
            gate_out = self.max_anchor_gate * torch.sigmoid(gate_logits + self.anchor_bias)
            prior = torch.clamp(seasonal_prior, min=1e-7, max=0.95)
            pred_I = (1.0 - gate_out) * prior + gate_out * sirs_I
        else:
            pred_I = sirs_I
        return pred_I, params, comps, gate_out

    def _rhs(self, state: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
        S, I, R = state[:, 0], state[:, 1], state[:, 2]
        beta, gamma, delta = theta[:, 0], theta[:, 1], theta[:, 2]
        dS = -beta * S * I + delta * R
        dI = beta * S * I - gamma * I
        dR = gamma * I - delta * R
        return torch.stack([dS, dI, dR], dim=-1)

    def _renormalize_state(self, state: torch.Tensor) -> torch.Tensor:
        state = torch.clamp(state, min=1e-7)
        return state / state.sum(dim=-1, keepdim=True).clamp_min(1e-7)

    def _step(self, state: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
        if self.solver == "rk4":
            return self._rk4_step(state, theta)
        return self._euler_step(state, theta)

    def _euler_step(self, state: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
        new_state = state + self.dt * self._rhs(state, theta)
        return self._renormalize_state(new_state)

    def _rk4_step(self, state: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
        dt = self.dt
        k1 = self._rhs(state, theta)
        k2 = self._rhs(state + 0.5 * dt * k1, theta)
        k3 = self._rhs(state + 0.5 * dt * k2, theta)
        k4 = self._rhs(state + dt * k3, theta)
        new_state = state + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        return self._renormalize_state(new_state)


def loss_fn(
    pred: torch.Tensor,
    target: torch.Tensor,
    params: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    smooth_lambda: float = 1e-3,
    peak_lambda: float = 0.0,
    loss_kind: str = "mse",
    gate_mono_lambda: float = 0.0,
    gate: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if mask is None:
        mask = torch.ones_like(target)
    mask = mask.to(dtype=pred.dtype)
    denom = mask.sum().clamp_min(1.0)
    if loss_kind == "huber":
        raw_loss = torch.nn.functional.smooth_l1_loss(pred, target, reduction="none")
    else:
        raw_loss = (pred - target) ** 2
    mse = torch.sum(mask * raw_loss) / denom
    if params.shape[1] > 1 and smooth_lambda > 0:
        # Smoothness only across steps where both adjacent targets are observed, so late partial
        # horizons do not over-regularize unobserved outputs.
        pair_mask = mask[:, 1:] * mask[:, :-1]
        if pair_mask.sum() > 0:
            smooth_raw = torch.mean((params[:, 1:, :] - params[:, :-1, :]) ** 2, dim=-1)
            smooth = torch.sum(pair_mask * smooth_raw) / pair_mask.sum().clamp_min(1.0)
        else:
            smooth = pred.new_tensor(0.0)
    else:
        smooth = pred.new_tensor(0.0)
    if peak_lambda > 0:
        # Peak loss is only meaningful for fully observed samples.
        full = (mask.sum(dim=1) == mask.shape[1])
        if torch.any(full):
            peak_mag = torch.mean((torch.max(pred[full], dim=1).values - torch.max(target[full], dim=1).values) ** 2)
        else:
            peak_mag = pred.new_tensor(0.0)
    else:
        peak_mag = pred.new_tensor(0.0)
    if gate_mono_lambda > 0 and gate is not None and gate.shape[1] > 1:
        # Penalize gate increasing with horizon: near-term SIRS is more informative than long-term.
        gate_increase = torch.relu(gate[:, 1:] - gate[:, :-1])
        gate_mono = gate_increase.mean()
    else:
        gate_mono = pred.new_tensor(0.0)
    return mse + smooth_lambda * smooth + peak_lambda * peak_mag + gate_mono_lambda * gate_mono


@dataclasses.dataclass
class TrainResult:
    model: SigSIRS
    standardizer: Standardizer
    train_loss: float
    selection_loss: float
    best_epoch: int


def train_val_indices(built: BuiltDataset, val_fraction: float) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    n = len(built.X)
    all_idx = np.arange(n, dtype=np.int64)
    if val_fraction <= 0.0 or n < 4:
        return all_idx, None

    val_idx: List[int] = []
    for sid in sorted(set(built.series_ids)):
        sid_idx = [i for i, s in enumerate(built.series_ids) if s == sid]
        sid_idx.sort(key=lambda i: built.origins[i])
        if len(sid_idx) < 4:
            continue
        n_val = max(1, int(round(len(sid_idx) * val_fraction)))
        n_val = min(n_val, len(sid_idx) - 1)
        val_idx.extend(sid_idx[-n_val:])

    if not val_idx:
        return all_idx, None
    val_arr = np.array(sorted(set(val_idx)), dtype=np.int64)
    train_arr = np.setdiff1d(all_idx, val_arr, assume_unique=False)
    if len(train_arr) == 0:
        return all_idx, None
    return train_arr.astype(np.int64), val_arr.astype(np.int64)


def train_model(
    built: BuiltDataset,
    horizon: int,
    args: argparse.Namespace,
    device: torch.device,
) -> TrainResult:
    train_idx, val_idx = train_val_indices(built, args.val_fraction)
    std = Standardizer.fit(built.X[train_idx])
    X = std.transform(built.X)
    tensors = (
        torch.from_numpy(X),
        torch.from_numpy(built.i0),
        torch.from_numpy(built.Y),
        torch.from_numpy(built.mask),
        torch.from_numpy(built.seasonal_prior),
    )
    ds = TensorDataset(*(t[train_idx] for t in tensors))
    loader = DataLoader(ds, batch_size=min(args.batch_size, len(ds)), shuffle=True, drop_last=False)
    val_tensors = tuple(t[val_idx] for t in tensors) if val_idx is not None else None
    model_kind = getattr(args, "model_kind", "sirs")
    # Starting level of an unanchored SigLogODE or SigForecast decoder: the mean observed training
    # target, on the normalized scale the loss uses. Unused (and left at 0) when the anchor is on.
    init_level = 0.0
    if not args.seasonal_anchor:
        y_tr, m_tr = built.Y[train_idx], built.mask[train_idx]
        init_level = float((y_tr * m_tr).sum() / max(float(m_tr.sum()), 1.0))
        print(f"unanchored decoder starts at the mean normalized training target {init_level:.6f}")
    if model_kind == "rde":
        n_intervals = getattr(args, "rde_intervals", 6)
        d_logsig = 10  # 4-channel depth-2 logsignature: 4 increments + 6 areas
        n_static = X.shape[1] - n_intervals * d_logsig
        model: nn.Module = NeuralRDE(
            n_intervals=n_intervals,
            d_logsig=d_logsig,
            n_static=n_static,
            horizon=horizon,
            latent=getattr(args, "rde_latent", 16),
            width=args.width,
            use_seasonal_anchor=args.seasonal_anchor,
            n_harmonics=getattr(args, "sig_harmonics", 8),
            init_level=init_level,
        ).to(device)
    elif model_kind == "sig":
        model = SigForecast(
            feature_dim=X.shape[1],
            horizon=horizon,
            width=args.width,
            depth=args.mlp_depth,
            use_seasonal_anchor=args.seasonal_anchor,
            n_harmonics=getattr(args, "sig_harmonics", 4),
            init_level=init_level,
        ).to(device)
    else:
        model = SigSIRS(
            feature_dim=X.shape[1],
            horizon=horizon,
            width=args.width,
            depth=args.mlp_depth,
            beta_bounds=(args.beta_min, args.beta_max),
            gamma_bounds=(args.gamma_min, args.gamma_max),
            delta_bounds=(args.delta_min, args.delta_max),
            dt=args.dt,
            solver=args.solver,
            use_seasonal_anchor=args.seasonal_anchor,
            anchor_bias=args.anchor_bias,
            max_anchor_gate=args.max_anchor_gate,
        ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    lr_sched = getattr(args, "lr_schedule", "none")
    if lr_sched == "cosine":
        scheduler: Optional[object] = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=max(1, args.epochs), eta_min=args.lr * 0.01
        )
    elif lr_sched == "plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt, mode="min", factor=0.5, patience=max(1, args.patience // 4), min_lr=args.lr * 0.01
        )
    else:
        scheduler = None
    best_state = None
    best_score = float("inf")
    best_train_loss = float("inf")
    best_epoch = 0
    patience_count = 0
    iterator = range(args.epochs)
    if tqdm is not None and not args.no_tqdm:
        iterator = tqdm(iterator, desc="training", leave=False)
    for epoch in iterator:
        model.train()
        losses = []
        for xb, i0b, yb, mb, pb in loader:
            xb = xb.to(device)
            i0b = i0b.to(device)
            yb = yb.to(device)
            mb = mb.to(device)
            pb = pb.to(device)
            pred, params, _, gate = model(xb, i0b, seasonal_prior=pb if args.seasonal_anchor else None)
            loss = loss_fn(
                pred, yb, params, mask=mb,
                smooth_lambda=args.smooth_lambda, peak_lambda=args.peak_lambda,
                loss_kind=getattr(args, "loss_kind", "mse"),
                gate_mono_lambda=getattr(args, "gate_mono_lambda", 0.0),
                gate=gate,
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            opt.step()
            losses.append(float(loss.detach().cpu()))
        epoch_loss = float(np.mean(losses))
        score = epoch_loss
        if val_tensors is not None:
            model.eval()
            with torch.no_grad():
                vx, vi0, vy, vm, vp = (t.to(device) for t in val_tensors)
                vpred, vparams, _, vgate = model(vx, vi0, seasonal_prior=vp if args.seasonal_anchor else None)
                vloss = loss_fn(
                    vpred, vy, vparams, mask=vm,
                    smooth_lambda=args.smooth_lambda, peak_lambda=args.peak_lambda,
                    loss_kind=getattr(args, "loss_kind", "mse"),
                    gate_mono_lambda=getattr(args, "gate_mono_lambda", 0.0),
                    gate=vgate,
                )
                score = float(vloss.detach().cpu())
        if scheduler is not None:
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(score)
            else:
                scheduler.step()
        if score < best_score - args.min_delta:
            best_score = score
            best_train_loss = epoch_loss
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience_count = 0
        else:
            patience_count += 1
        if args.patience > 0 and patience_count >= args.patience:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    return TrainResult(model=model, standardizer=std, train_loss=best_train_loss, selection_loss=best_score, best_epoch=best_epoch)


# -----------------------------
# Evaluation / baselines
# -----------------------------


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    err = y_pred - y_true
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    peak_true_idx = int(np.argmax(y_true))
    peak_pred_idx = int(np.argmax(y_pred))
    peak_time_error = float(abs(peak_pred_idx - peak_true_idx))
    peak_mag_error = float(abs(float(np.max(y_pred)) - float(np.max(y_true))))
    return {
        "rmse": rmse,
        "mae": mae,
        "peak_time_error": peak_time_error,
        "peak_mag_error": peak_mag_error,
    }


def paper_style_metrics(y_true: np.ndarray, y_pred: np.ndarray, total_len: int, value_scale: float = 100.0) -> Dict[str, float]:
    """Full-trajectory scores when the observed pre-split history is reconstructed exactly.

    The EpiNode paper's Figure 9 reports "overall benchmark RMSE" over trajectories. For a
    train/forecast split, that convention is less strict than forecast-only RMSE because the
    observed prefix contributes zero error. We report both conventions to keep comparisons clear.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    err = y_pred - y_true
    denom = max(int(total_len), 1)
    rmse_full = float(np.sqrt(np.sum(err ** 2) / denom))
    mae_full = float(np.sum(np.abs(err)) / denom)
    out = {
        "rmse_full_series": rmse_full,
        "mae_full_series": mae_full,
    }
    if value_scale > 0:
        out.update(
            {
                "rmse_fraction": float(np.sqrt(np.mean(err ** 2)) / value_scale),
                "mae_fraction": float(np.mean(np.abs(err)) / value_scale),
                "rmse_full_series_fraction": rmse_full / value_scale,
                "mae_full_series_fraction": mae_full / value_scale,
            }
        )
    return out


def predict_case(case: EvalCase, tr: TrainResult, device: torch.device) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = tr.standardizer.transform(case.X[None, :])
    xb = torch.from_numpy(x).to(device)
    i0b = torch.tensor([case.i0], dtype=torch.float32, device=device)
    tr.model.eval()
    pb = torch.from_numpy(case.seasonal_prior_norm[None, :].astype(np.float32)).to(device)
    with torch.no_grad():
        pred_norm, params, comps, _ = tr.model(xb, i0b, seasonal_prior=pb if tr.model.use_seasonal_anchor else None)
    pred = pred_norm.detach().cpu().numpy()[0] * case.series.scale
    params_np = params.detach().cpu().numpy()[0]
    comps_np = comps.detach().cpu().numpy()[0]
    return pred, params_np, comps_np


def persistence_baseline(case: EvalCase) -> np.ndarray:
    last_y = case.series.y[case.origin]
    return np.repeat(last_y, case.series.horizon).astype(float)


def seasonal_naive_baseline(case: EvalCase, season: int = 52) -> np.ndarray:
    s = case.series
    preds = []
    for h in range(1, s.horizon + 1):
        idx = case.origin + h - season
        if idx >= 0:
            preds.append(float(s.y[idx]))
        else:
            preds.append(float(s.y[case.origin]))
    return np.array(preds, dtype=float)


def evaluate_cases(
    cases: Sequence[EvalCase],
    tr: TrainResult,
    args: argparse.Namespace,
    seed: int,
    out_dir: Path,
    model_label: str,
    device: torch.device,
    file_prefix: Optional[str] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    pred_rows: List[Dict] = []
    metric_rows: List[Dict] = []
    param_rows: List[Dict] = []
    for case in cases:
        y_true = case.Y_norm * case.series.scale
        n = len(y_true)  # scored steps: == H for single-origin, capped for rolling k-week eval
        y_pred, params, comps = predict_case(case, tr, device=device)
        y_pred = y_pred[:n]
        m = metrics(y_true, y_pred)
        m.update(paper_style_metrics(y_true, y_pred, total_len=len(case.series.y)))
        metric_rows.append({"seed": seed, "model": model_label, "series_id": case.series.series_id, **m})

        # Baselines saved alongside model metrics.
        for bl_name, bl_pred in [
            ("persistence", persistence_baseline(case)[:n]),
            ("seasonal_naive", seasonal_naive_baseline(case, season=args.season_length)[:n]),
        ]:
            bm = metrics(y_true, bl_pred)
            bm.update(paper_style_metrics(y_true, bl_pred, total_len=len(case.series.y)))
            metric_rows.append({"seed": seed, "model": bl_name, "series_id": case.series.series_id, **bm})

        for h in range(n):
            t_idx = case.origin + 1 + h
            time_value = case.series.time_value[t_idx]
            pred_rows.append(
                {
                    "seed": seed,
                    "model": model_label,
                    "series_id": case.series.series_id,
                    "horizon_step": h + 1,
                    "time_value": time_value,
                    "y_true": float(y_true[h]),
                    "y_pred": float(y_pred[h]),
                    "origin_index": case.origin,
                    "origin_time_value": case.series.time_value[case.origin],
                }
            )
            param_rows.append(
                {
                    "seed": seed,
                    "series_id": case.series.series_id,
                    "horizon_step": h + 1,
                    "time_value": time_value,
                    "beta": float(params[h, 0]),
                    "gamma": float(params[h, 1]),
                    "delta": float(params[h, 2]),
                    "S": float(comps[h, 0]),
                    "I_norm": float(comps[h, 1]),
                    "R": float(comps[h, 2]),
                }
            )
    pred_df = pd.DataFrame(pred_rows)
    metrics_df = pd.DataFrame(metric_rows)
    params_df = pd.DataFrame(param_rows)
    prefix = file_prefix if file_prefix is not None else f"seed{seed}"
    pred_df.to_csv(out_dir / f"predictions_{prefix}.csv", index=False)
    metrics_df.to_csv(out_dir / f"metrics_{prefix}.csv", index=False)
    params_df.to_csv(out_dir / f"parameters_{prefix}.csv", index=False)
    return metrics_df, pred_df, params_df


def write_pooled_seed_ensemble(out_dir: Path, seeds: Sequence[int], model_label: str) -> Optional[pd.DataFrame]:
    pred_frames: List[pd.DataFrame] = []
    for seed in seeds:
        pred_path = out_dir / f"seed_{seed}" / f"predictions_seed{seed}_pooled.csv"
        if not pred_path.exists():
            return None
        pred_frames.append(pd.read_csv(pred_path))
    if len(pred_frames) < 2:
        return None

    pred_all = pd.concat(pred_frames, ignore_index=True)
    keys = ["series_id", "horizon_step", "time_value", "origin_index", "origin_time_value"]
    ens = pred_all.groupby(keys, as_index=False).agg(
        y_true=("y_true", "first"),
        y_pred=("y_pred", "mean"),
        y_pred_std=("y_pred", "std"),
    )
    metric_rows: List[Dict] = []
    for sid, g in ens.groupby("series_id"):
        g = g.sort_values("horizon_step")
        y_true = g["y_true"].to_numpy(dtype=float)
        y_pred = g["y_pred"].to_numpy(dtype=float)
        total_len = int(g["origin_index"].iloc[0]) + 1 + len(g)
        m = metrics(y_true, y_pred)
        m.update(paper_style_metrics(y_true, y_pred, total_len=total_len))
        metric_rows.append({"seed": "ensemble", "model": f"{model_label}-ensemble{len(seeds)}", "series_id": sid, **m})

    metrics_df = pd.DataFrame(metric_rows)
    ens.to_csv(out_dir / f"predictions_ensemble{len(seeds)}.csv", index=False)
    metrics_df.to_csv(out_dir / f"metrics_ensemble{len(seeds)}.csv", index=False)
    summarize_metrics(metrics_df).to_csv(out_dir / f"summary_ensemble{len(seeds)}.csv", index=False)
    return metrics_df


# -----------------------------
# Experiment orchestration
# -----------------------------


def load_dataset(args: argparse.Namespace) -> pd.DataFrame:
    cache_dir = Path(args.cache_dir)
    if args.dataset == "ili":
        regions = [r.strip().lower() for r in args.regions.split(",") if r.strip()]
        return download_fluview_ili(
            cache_dir=cache_dir,
            start_epiweek=args.start_epiweek,
            end_epiweek=args.end_epiweek,
            regions=regions,
            metric=args.ili_metric,
            force=args.force_download,
        )
    if args.dataset == "flusurv":
        locations = [r.strip() for r in args.flusurv_locations.split(",") if r.strip()]
        return download_flusurv(
            cache_dir=cache_dir,
            start_epiweek=args.flusurv_start_epiweek,
            end_epiweek=args.flusurv_end_epiweek,
            locations=locations,
            metric=args.flusurv_metric,
            offseason_fill=args.flusurv_offseason_fill,
            force=args.force_download,
        )
    if args.dataset == "hosp_nhsn":
        geos = [g.strip().lower() for g in args.nhsn_geo_values.split(",") if g.strip()]
        return download_nhsn_flu(
            cache_dir=cache_dir,
            start_date=args.nhsn_start_date,
            end_date=args.nhsn_end_date,
            geo_values=geos,
            geo_type=args.nhsn_geo_type,
            signal=args.nhsn_signal,
            force=args.force_download,
        )
    if args.dataset == "cls":
        return download_covidcast_cls(
            cache_dir=cache_dir,
            start_date=args.start_date,
            end_date=args.end_date,
            data_source=args.cls_source,
            signal=args.cls_signal,
            geo_type=args.geo_type,
            geo_values=args.geo_values,
            force=args.force_download,
        )
    if args.dataset == "synthetic":
        return make_synthetic_dataset(seed=args.synthetic_seed, n_series=args.synthetic_series, n=args.synthetic_length)
    if args.dataset == "csv":
        df = pd.read_csv(args.csv_path)
        required = {"series_id", "time_value", "value"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"--csv-path must contain columns {required}, missing {missing}")
        return df
    raise ValueError(f"unknown dataset {args.dataset!r}")


def run_independent(series_list: Sequence[SeriesData], args: argparse.Namespace, seed: int, out_dir: Path, device: torch.device) -> pd.DataFrame:
    all_metrics = []
    for s in series_list:
        built = build_training_dataset(
            [s],
            args.lookback,
            args.feature_kind,
            args.path_eps,
            stride=args.train_stride,
            season_length=args.season_length,
            masked_partial_horizons=not args.strict_full_horizon_train,
            series_features=args.series_features,
            rde_intervals=args.rde_intervals,
        )
        cases = build_eval_cases([s], args.lookback, args.feature_kind, args.path_eps, season_length=args.season_length, series_features=args.series_features, rde_intervals=args.rde_intervals, eval_stride=getattr(args, "eval_stride", 0), eval_horizon=getattr(args, "eval_horizon", 0))
        tr = train_model(built, horizon=s.horizon, args=args, device=device)
        torch.save(
            {
                "model_state_dict": tr.model.state_dict(),
                "standardizer_mean": tr.standardizer.mean,
                "standardizer_std": tr.standardizer.std,
                "args": vars(args),
                "series_id": s.series_id,
                "horizon": s.horizon,
                "train_loss": tr.train_loss,
                "selection_loss": tr.selection_loss,
                "best_epoch": tr.best_epoch,
            },
            out_dir / f"checkpoint_seed{seed}_{s.series_id}.pt",
        )
        safe_sid = str(s.series_id).replace("/", "-")
        metrics_df, _, _ = evaluate_cases(cases, tr, args, seed, out_dir, f"{ {'sig': 'SigForecast', 'rde': 'NeuralRDE'}.get(getattr(args, 'model_kind', 'sirs'), 'SigSIRS') }-{args.feature_kind}{'-anchor' if args.seasonal_anchor else ''}", device, file_prefix=f"seed{seed}_{safe_sid}")
        metrics_df["training_mode"] = "independent"
        metrics_df["train_loss"] = tr.train_loss
        metrics_df["selection_loss"] = tr.selection_loss
        metrics_df["best_epoch"] = tr.best_epoch
        all_metrics.append(metrics_df)
    return pd.concat(all_metrics, ignore_index=True)


def run_pooled(series_list: Sequence[SeriesData], args: argparse.Namespace, seed: int, out_dir: Path, device: torch.device) -> pd.DataFrame:
    # For pooled mode, all series must share one horizon. If using auto horizon and lengths differ, set --horizon.
    horizons = {s.horizon for s in series_list}
    if len(horizons) != 1:
        raise RuntimeError(f"Pooled mode requires a single horizon, got {sorted(horizons)}. Set --horizon explicitly.")
    H = next(iter(horizons))
    built = build_training_dataset(
        series_list,
        args.lookback,
        args.feature_kind,
        args.path_eps,
        stride=args.train_stride,
        season_length=args.season_length,
        masked_partial_horizons=not args.strict_full_horizon_train,
        series_features=args.series_features,
        rde_intervals=args.rde_intervals,
    )
    cases = build_eval_cases(series_list, args.lookback, args.feature_kind, args.path_eps, season_length=args.season_length, series_features=args.series_features, rde_intervals=args.rde_intervals, eval_stride=getattr(args, "eval_stride", 0), eval_horizon=getattr(args, "eval_horizon", 0))
    tr = train_model(built, horizon=H, args=args, device=device)
    torch.save(
        {
            "model_state_dict": tr.model.state_dict(),
            "standardizer_mean": tr.standardizer.mean,
            "standardizer_std": tr.standardizer.std,
            "args": vars(args),
            "horizon": H,
            "train_loss": tr.train_loss,
            "selection_loss": tr.selection_loss,
            "best_epoch": tr.best_epoch,
        },
        out_dir / f"checkpoint_seed{seed}_pooled.pt",
    )
    metrics_df, _, _ = evaluate_cases(cases, tr, args, seed, out_dir, f"{ {'sig': 'SigForecast', 'rde': 'NeuralRDE'}.get(getattr(args, 'model_kind', 'sirs'), 'SigSIRS') }-{args.feature_kind}{'-anchor' if args.seasonal_anchor else ''}", device, file_prefix=f"seed{seed}_pooled")
    metrics_df["training_mode"] = "pooled"
    metrics_df["train_loss"] = tr.train_loss
    metrics_df["selection_loss"] = tr.selection_loss
    metrics_df["best_epoch"] = tr.best_epoch
    return metrics_df


def summarize_metrics(metrics: pd.DataFrame) -> pd.DataFrame:
    cols = [
        "rmse",
        "mae",
        "rmse_fraction",
        "mae_fraction",
        "rmse_full_series",
        "mae_full_series",
        "rmse_full_series_fraction",
        "mae_full_series_fraction",
        "peak_time_error",
        "peak_mag_error",
    ]
    summary = metrics.groupby(["model"], as_index=False)[cols].agg(["mean", "std", "median"])
    summary.columns = ["_".join([c for c in col if c]) for col in summary.columns.to_flat_index()]
    if "model_" in summary.columns:
        summary = summary.rename(columns={"model_": "model"})
    return summary.reset_index(drop=True)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Download EpiNode-compatible data and run SigSIRS.")

    # Dataset / cache
    p.add_argument("--dataset", choices=["ili", "flusurv", "hosp_nhsn", "cls", "synthetic", "csv"], default="ili")
    p.add_argument("--cache-dir", default="data_cache")
    p.add_argument("--out-dir", default="runs/sigsirs")
    p.add_argument("--force-download", action="store_true")
    p.add_argument("--csv-path", default="")

    # ILI defaults: EpiNode paper setting.
    p.add_argument("--start-epiweek", type=int, default=202230)
    p.add_argument("--end-epiweek", type=int, default=202530)
    p.add_argument("--regions", default=",".join(f"hhs{i}" for i in range(1, 11)))
    p.add_argument("--ili-metric", choices=["wili", "ili"], default="wili")

    # FluSurv-NET hospitalization defaults: 14 catchment states with the full 2010-2025 history.
    p.add_argument("--flusurv-start-epiweek", type=int, default=201040)
    p.add_argument("--flusurv-end-epiweek", type=int, default=202520)
    p.add_argument("--flusurv-locations", default=",".join(FLUSURV_DEFAULT_LOCATIONS))
    p.add_argument("--flusurv-metric", default="rate_overall",
                   help="FluSurv-NET rate column, e.g. rate_overall, rate_age_0, rate_flu_a.")
    p.add_argument("--flusurv-offseason-fill", type=float, default=0.0,
                   help="Value used for the off-season weeks absent from FluSurv-NET reporting.")

    # NHSN/HHS influenza hospital-admissions defaults (daily -> weekly on the epiweek grid).
    p.add_argument("--nhsn-start-date", type=int, default=20201001)
    p.add_argument("--nhsn-end-date", type=int, default=20240426)
    p.add_argument("--nhsn-signal", default="confirmed_admissions_influenza_1d_prop",
                   help="covidcast hhs signal; use confirmed_admissions_influenza_1d for raw counts.")
    p.add_argument("--nhsn-geo-values", default=",".join(NHSN_DEFAULT_STATES))
    p.add_argument("--nhsn-geo-type", default="state")

    # CLS defaults: first wave mentioned in EpiNode main text.
    p.add_argument("--start-date", type=int, default=20210701)
    p.add_argument("--end-date", type=int, default=20211101)
    p.add_argument("--cls-source", default="fb-survey")
    p.add_argument("--cls-signal", default="smoothed_cli")
    p.add_argument("--geo-type", default="nation")
    p.add_argument("--geo-values", default="us")

    # Synthetic smoke test.
    p.add_argument("--synthetic-seed", type=int, default=123)
    p.add_argument("--synthetic-series", type=int, default=5)
    p.add_argument("--synthetic-length", type=int, default=160)

    # Splits / windows.
    p.add_argument("--split", type=float, default=0.7)
    p.add_argument("--split-epiweek", type=int, default=0, help="If >0, use an absolute time cut (train prefix = weeks with time_value <= this) instead of the --split fraction. Lets extra history grow the train set while fixing the eval window.")
    p.add_argument("--horizon", type=int, default=0, help="0 means use full post-split holdout horizon.")
    p.add_argument("--eval-stride", type=int, default=0, help="If >0, evaluate rolling-origin: a forecast at every origin from the split to the end of the record, stepped by this many weeks. 0 (default) keeps the single split-origin evaluation unchanged.")
    p.add_argument("--eval-horizon", type=int, default=0, help="With --eval-stride>0, cap the number of scored steps per origin (e.g. 4 for 1-4 week-ahead). 0 means score the full horizon. Ignored in single-origin mode.")
    p.add_argument("--lookback", type=int, default=52)
    p.add_argument("--train-stride", type=int, default=1)
    p.add_argument("--series-features", dest="series_features", action="store_true", help="Append a one-hot series id in pooled training so shared models can learn regional offsets.")
    p.add_argument("--no-series-features", dest="series_features", action="store_false")
    p.set_defaults(series_features=False)
    p.add_argument("--season-length", type=int, default=52)
    p.add_argument(
        "--strict-full-horizon-train",
        action="store_true",
        help="Legacy behavior: train only on origins whose entire forecast horizon lies in the training prefix. This is data-starved for ILI.",
    )

    # Signature features.
    p.add_argument(
        "--feature-kind",
        choices=["lie3", "full3", "full4", "raw", "clock_raw", "clock_lie2", "clock_lie3", "clock_lyn4", "clock_lie4", "clock3", "clock4", "clock_full3", "clock_full4"],
        default="clock_lie3",
        help="Feature set. clock_lie3 is now the recommended ILI default: raw infection path plus deterministic calendar clock.",
    )
    p.add_argument("--path-eps", type=float, default=1e-4)

    # Training / model.
    p.add_argument(
        "--model-kind",
        choices=["sirs", "sig", "rde"],
        default="sirs",
        help="sirs: path-sig features → MLP → SIRS ODE (default). sig: features → MLP → direct forecast. rde: log-ODE Neural RDE over interval logsignatures.",
    )
    p.add_argument("--rde-intervals", type=int, default=6, help="Neural RDE: number of path intervals for per-interval logsignatures.")
    p.add_argument("--rde-latent", type=int, default=16, help="Neural RDE: latent state dimension.")
    p.add_argument("--pooled", dest="pooled", action="store_true", help="Train one model across all series. This is now the default.")
    p.add_argument("--independent", dest="pooled", action="store_false", help="Legacy mode: train one separate model per series.")
    p.set_defaults(pooled=True)
    p.add_argument("--epochs", type=int, default=2000)
    p.add_argument("--patience", type=int, default=600)
    p.add_argument("--batch-size", type=int, default=1024)
    p.add_argument("--width", type=int, default=32)
    p.add_argument("--mlp-depth", type=int, default=2)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--val-fraction", type=float, default=0.0, help="Hold out the newest causal training origins per series for checkpoint selection; 0 selects by training loss.")
    p.add_argument("--min-delta", type=float, default=1e-6, help="Minimum selection-loss improvement needed to reset patience.")
    p.add_argument("--smooth-lambda", type=float, default=1e-3)
    p.add_argument("--peak-lambda", type=float, default=0.0)
    p.add_argument("--loss-kind", choices=["mse", "huber"], default="mse", help="Main reconstruction loss. huber is more robust to peak outliers.")
    p.add_argument("--lr-schedule", choices=["none", "cosine", "plateau"], default="none", help="LR schedule. plateau halves LR on stagnation (patience//4); cosine anneals to lr*0.01 over all epochs.")
    p.add_argument("--gate-mono-lambda", type=float, default=0.0, help="Penalize seasonal gate increasing with forecast horizon (encourages near-term SIRS trust).")
    p.add_argument("--sig-harmonics", type=int, default=4, help="For --model-kind sig: number of Fourier harmonics. Output dim = 1+2*K. 0 = direct H-step output.")
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--dt", type=float, default=1.0)
    p.add_argument("--solver", choices=["euler", "rk4"], default="rk4", help="SIRS integrator. RK4 is the quality default; use euler for faster scouting runs.")
    p.add_argument("--seasonal-anchor", dest="seasonal_anchor", action="store_true", help="Blend SIRS rollout with a previous-season prior. This is now the default for ILI.")
    p.add_argument("--no-seasonal-anchor", dest="seasonal_anchor", action="store_false", help="Disable previous-season anchor and evaluate the pure SIRS rollout.")
    p.set_defaults(seasonal_anchor=True)
    p.add_argument("--anchor-bias", type=float, default=-4.0, help="Initial logit bias for the SIRS-vs-seasonal gate; -4 starts very close to seasonal naive.")
    p.add_argument("--max-anchor-gate", type=float, default=0.35, help="Maximum SIRS contribution in the seasonal-anchor blend.")
    p.add_argument("--beta-min", type=float, default=0.01)
    p.add_argument("--beta-max", type=float, default=8.0)
    p.add_argument("--gamma-min", type=float, default=0.01)
    p.add_argument("--gamma-max", type=float, default=4.0)
    p.add_argument("--delta-min", type=float, default=0.0)
    p.add_argument("--delta-max", type=float, default=2.0)

    # Seeds / device.
    p.add_argument("--seeds", default="0")
    p.add_argument("--ensemble-seeds", action="store_true", help="For pooled multi-seed runs, average seed predictions and write ensemble metrics.")
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    p.add_argument("--torch-threads", type=int, default=1, help="CPU Torch thread count; 1 is fastest for these small tabular batches. Use 0 to leave unchanged.")
    p.add_argument("--no-tqdm", action="store_true")

    args = p.parse_args(argv)
    if args.model_kind == "rde":
        # The Neural RDE consumes per-interval logsignatures, so force the matching feature set.
        args.feature_kind = "rde"
    if not (0.05 <= args.split <= 0.95):
        raise ValueError("--split must be in [0.05, 0.95]")
    if args.horizon < 0:
        raise ValueError("--horizon must be >=0")
    if args.lookback < 3:
        raise ValueError("--lookback must be at least 3")
    if not (0.0 <= args.val_fraction < 0.8):
        raise ValueError("--val-fraction must be in [0, 0.8)")
    if args.min_delta < 0:
        raise ValueError("--min-delta must be nonnegative")
    if args.dataset == "cls" and args.lookback == 52:
        print("[warn] CLS first-wave is short; consider --lookback 14 or --lookback 28.", file=sys.stderr)
    return args


def choose_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device_arg)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    out_dir = ensure_dir(Path(args.out_dir))
    save_json(vars(args), out_dir / "args.json")
    if args.torch_threads > 0:
        torch.set_num_threads(args.torch_threads)
        try:
            torch.set_num_interop_threads(args.torch_threads)
        except RuntimeError:
            pass
    device = choose_device(args.device)
    print(f"Using device: {device}; solver={args.solver}; batch_size={args.batch_size}")

    df = load_dataset(args)
    raw_csv = out_dir / "dataset_used.csv"
    df.to_csv(raw_csv, index=False)
    print(f"Loaded {len(df)} rows from dataset={args.dataset}; saved copy to {raw_csv}")

    horizon_arg = None if args.horizon == 0 else args.horizon
    split_time = args.split_epiweek if getattr(args, "split_epiweek", 0) else None
    series_list = build_series_data(df, split=args.split, horizon_arg=horizon_arg, split_time=split_time)
    print("Series summary:")
    for s in series_list:
        print(
            f"  {s.series_id:>12s}: n={len(s.y):4d}, split_idx={s.split_idx:4d}, "
            f"horizon={s.horizon:4d}, scale={s.scale:.4g}, "
            f"train=[{s.time_value[0]}..{s.time_value[s.split_idx-1]}], "
            f"test=[{s.time_value[s.split_idx]}..{s.time_value[s.split_idx+s.horizon-1]}]"
        )

    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    all_metrics: List[pd.DataFrame] = []
    for seed in seeds:
        print(f"\n=== Seed {seed} ===")
        set_seed(seed)
        seed_dir = ensure_dir(out_dir / f"seed_{seed}")
        if args.pooled:
            mdf = run_pooled(series_list, args, seed, seed_dir, device)
        else:
            mdf = run_independent(series_list, args, seed, seed_dir, device)
        mdf.to_csv(seed_dir / "metrics_all.csv", index=False)
        all_metrics.append(mdf)
        print(mdf.groupby("model")[["rmse", "mae", "peak_time_error", "peak_mag_error"]].mean().round(4))

    metrics_all = pd.concat(all_metrics, ignore_index=True)
    if args.ensemble_seeds and args.pooled and len(seeds) > 1:
        model_label = f"{ {'sig': 'SigForecast', 'rde': 'NeuralRDE'}.get(getattr(args, 'model_kind', 'sirs'), 'SigSIRS') }-{args.feature_kind}{'-anchor' if args.seasonal_anchor else ''}"
        ensemble_metrics = write_pooled_seed_ensemble(out_dir, seeds, model_label)
        if ensemble_metrics is not None:
            metrics_all = pd.concat([metrics_all, ensemble_metrics], ignore_index=True)
            print("\n=== Seed ensemble ===")
            print(ensemble_metrics.groupby("model")[["rmse", "mae", "peak_time_error", "peak_mag_error"]].mean().round(4))
    metrics_all.to_csv(out_dir / "metrics_all_seeds.csv", index=False)
    summary = summarize_metrics(metrics_all)
    summary.to_csv(out_dir / "summary.csv", index=False)
    print("\n=== Summary across series/seeds ===")
    with pd.option_context("display.max_columns", 100, "display.width", 160):
        print(summary.round(4).to_string(index=False))
    print(f"\nWrote outputs to: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
