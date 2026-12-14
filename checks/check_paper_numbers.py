#!/usr/bin/env python
"""Check every table entry in the paper against the CSV it came from.

Numbers drift when a run is re-scored and a table is edited by hand, and a table that disagrees with
its own source is the kind of thing a reviewer finds by accident. This parses the LaTeX tables and
compares them cell by cell with the comparison outputs, so a mismatch is a build-time failure rather
than a discovery in review.

    python check_paper_numbers.py
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SEC = ROOT / "aaai" / "SEC"

# LaTeX row label -> model key in comparison_per_region.csv / comparison_summary.csv
ILI_ROWS = {
    "SigSIRS+SigLogODE ensemble (ours)": "SigSIRS+NeuralRDE ensemble (ours)",
    "SigSIRS (ours)": "SigSIRS (ours)",
    "SigLogODE (ours)": "NeuralRDE (ours)",
    "seasonal naive": "seasonal_naive",
    "LSTM seq2seq": "LSTM-seq2seq",
    "Ridge-on-signatures": "Ridge-on-signatures",
    "climatology": "climatology",
    "ARIMA(2,1,2)": "ARIMA(2,1,2)",
    "persistence": "persistence",
    "DLinear": "DLinear",
    "NLinear": "NLinear",
}
HOSP_ROWS = {
    "SigLinear (linear head)": "Ridge-on-signatures",
    "SigSIRS (mechanistic head)": "SigSIRS (ours)",
    "SigLogODE (log-ODE head)": "NeuralRDE (ours)",
    "seasonal naive": "seasonal_naive",
    "LSTM seq2seq": "LSTM-seq2seq",
    "climatology": "climatology",
    "ARIMA(2,1,2)": "ARIMA(2,1,2)",
    "persistence": "persistence",
    "DLinear": "DLinear",
    "NLinear": "NLinear",
}
HHS = [f"hhs{i}" for i in range(1, 11)]


def clean(cell: str) -> str:
    # \rowcolor and \multicolumn carry arguments that are not part of the label, so they have to go
    # with their braces. Everything else is a wrapper whose contents we keep.
    cell = re.sub(r"\\rowcolor\{[^}]*\}", "", cell)
    cell = re.sub(r"\\cite[a-z]*\{[^}]*\}", "", cell)
    cell = re.sub(r"\\multicolumn\{[^}]*\}\{[^}]*\}", "", cell)
    cell = cell.replace("$^\\dagger$", "")
    # \% is a backslash-escaped literal, not a control word, so the control-word rule below misses it
    # and leaves a stray backslash that defeats the number parser.
    cell = cell.replace("\\%", "").replace("\\;", " ")
    cell = re.sub(r"\\[a-zA-Z]+", "", cell)
    cell = cell.replace("{", " ").replace("}", " ").replace("$", "")
    return " ".join(cell.split()).strip()


def rows_of(tex: str, caption_key: str) -> list[list[str]]:
    i = tex.index(caption_key)
    body = tex[i: tex.index(r"\bottomrule", i)]
    out = []
    for line in body.split("\\\\"):
        # A rule sits in the same chunk as the row that follows it, so strip the rules rather than
        # discarding the chunk: dropping it silently skipped the first row of every block.
        line = re.sub(r"\\(top|mid|cmid)rule(\([^)]*\))?(\{[^}]*\})?", "", line).strip()
        if not line or "&" not in line:
            continue
        out.append([clean(c) for c in line.split("&")])
    return out


def num(s: str) -> float | None:
    s = s.strip().lstrip("*")
    m = re.fullmatch(r"\.?\d*\.?\d+", s)
    if not m:
        return None
    return float("0" + s) if s.startswith(".") else float(s)


def main() -> int:
    fails = []
    checked = 0
    seen_rows: list[str] = []
    results = (SEC / "results.tex").read_text(encoding="utf-8")

    # --- Table 1: ILI, per region + mean, against the observed-truth comparison ---
    per = pd.read_csv(ROOT / "runs" / "S5_ili" / "comparison_per_region.csv")
    piv = per.pivot(index="series_id", columns="model", values="rmse").reindex(HHS) / 100.0
    nat = pd.read_csv(ROOT / "runs" / "S5_nat" / "comparison_per_region.csv")
    natv = nat.pivot(index="series_id", columns="model", values="rmse") / 100.0

    for row in rows_of(results, "caption{The ILI benchmark"):
        label = row[0].strip()
        if label not in ILI_ROWS:
            continue
        key = ILI_ROWS[label]
        vals = [num(c) for c in row[1:]]           # label only; the control column is gone
        if len(vals) < 12:
            fails.append(f"Table 1 row '{label}': parsed {len(vals)} numbers, expected 12")
            continue
        seen_rows.append(label)
        for reg, got in zip(HHS, vals[:10]):
            want = round(float(piv.loc[reg, key]), 4)
            checked += 1
            if got is None or abs(got - want) > 5e-5:
                fails.append(f"Table 1 {label} {reg}: paper {got} vs csv {want:.4f}")
        want_mean = round(float(piv[key].mean()), 4)
        if abs(vals[10] - want_mean) > 5e-5:
            fails.append(f"Table 1 {label} mean: paper {vals[10]} vs csv {want_mean:.4f}")
        want_nat = round(float(natv[key].iloc[0]), 4)
        if abs(vals[11] - want_nat) > 5e-5:
            fails.append(f"Table 1 {label} nat: paper {vals[11]} vs csv {want_nat:.4f}")

    # --- EpiNODE rows against the dump-derived audit ---
    epi_file = ROOT / "runs" / "audit" / "epinode_perregion.csv"
    if epi_file.exists():
        epi = pd.read_csv(epi_file)
        want_map = {"EpiNode, causal control": "causal_C52",
                    "EpiNode, no control": "no_control",
                    "EpiNode, as published": "as_published"}
        for row in rows_of(results, "caption{The ILI benchmark"):
            label = row[0].strip()
            if label not in want_map:
                continue
            e = epi[epi.variant == want_map[label]].set_index("series_id")
            vals = [num(c) for c in row[1:]]
            seen_rows.append(label)
            for reg, got in zip(HHS, vals[:10]):
                want = round(float(e.loc[reg, "rmse"]), 4)
                checked += 1
                if got is None or abs(got - want) > 5e-5:
                    fails.append(f"Table 1 {label} {reg}: paper {got} vs dumps {want:.4f}")
            want_mean = round(float(e.loc[HHS, "rmse"].mean()), 4)
            if abs(vals[10] - want_mean) > 5e-5:
                fails.append(f"Table 1 {label} mean: paper {vals[10]} vs dumps {want_mean:.4f}")

    # --- Table 2: hospitalization ---
    # Searched across both section files: this table has lived in Results and in the appendix, and
    # which one it sits in is a page-fit decision that must not change what gets checked.
    body_and_appendix = results + "\n" + (SEC / "appendix.tex").read_text(encoding="utf-8")
    fl = pd.read_csv(ROOT / "runs" / "S5_flusurv" / "comparison_summary.csv").set_index("model").rmse_mean
    nh = pd.read_csv(ROOT / "runs" / "S5_nhsn" / "comparison_summary.csv").set_index("model").rmse_mean
    for row in rows_of(body_and_appendix, "caption{Generalization to hospitalization"):
        label = row[0].strip()
        if label not in HOSP_ROWS:
            continue
        key = HOSP_ROWS[label]
        got_fl, got_nh = num(row[1]), num(row[2])
        seen_rows.append("hosp:" + label)
        for got, src, name in ((got_fl, fl, "FluSurv"), (got_nh, nh, "NHSN")):
            if key not in src.index:
                continue
            want = round(float(src[key]), 2)
            checked += 1
            if got is None or abs(got - want) > 5e-3:
                fails.append(f"Table 2 {label} {name}: paper {got} vs csv {want:.2f}")

    # --- TimeMixer in Table 2. It is not in HOSP_ROWS because it is scored from its own dumps rather
    # than through compare_baselines.py, so it needs its own check or its two cells go unverified.
    for row in rows_of(body_and_appendix, "caption{Generalization to hospitalization"):
        if row[0].strip() != "TimeMixer":
            continue
        seen_rows.append("hosp:TimeMixer")
        for got, panel in ((num(row[1]), "flusurv"), (num(row[2]), "hosp_nhsn")):
            f = ROOT / "runs" / "audit" / f"timemixer_{panel}.csv"
            if not f.exists():
                fails.append(f"Table 2 TimeMixer {panel}: {f.name} missing, cell unverifiable")
                continue
            want = round(float(pd.read_csv(f).rmse.mean()), 2)
            checked += 1
            if got is None or abs(got - want) > 5e-3:
                fails.append(f"Table 2 TimeMixer {panel}: paper {got} vs dumps {want:.2f}")

    # --- TimeMixer seed table in the appendix ---
    seed_tab = {"ILI (10 regions)": ("ili", 4), "FluSurv-NET": ("flusurv", 2), "NHSN": ("hosp_nhsn", 2)}
    appendix = (SEC / "appendix.tex").read_text(encoding="utf-8")
    for row in rows_of(appendix, "caption{TimeMixer across five seeds"):
        label = row[0].strip()
        if label not in seed_tab:
            continue
        panel, dec = seed_tab[label]
        ps = ROOT / "runs" / "audit" / f"timemixer_{panel}_perseed.csv"
        rep = ROOT / "runs" / "audit" / f"timemixer_{panel}.csv"
        if not (ps.exists() and rep.exists()):
            fails.append(f"seed table {label}: per-seed source missing, row unverifiable")
            continue
        seen_rows.append("tmseed:" + label)
        v = pd.read_csv(ps).rmse
        want = [float(pd.read_csv(rep).rmse.mean()), float(v.mean()), float(v.min()), float(v.max())]
        for got, w, name in zip([num(c) for c in row[1:5]], want,
                                ("ensemble", "seed mean", "best", "worst")):
            checked += 1
            if got is None or abs(got - round(w, dec)) > 0.5 * 10 ** -dec:
                fails.append(f"seed table {label} {name}: paper {got} vs source {w:.{dec}f}")

    # --- TimeMixer row in Table 1, scored from its own dumped forecast ---
    tmf = ROOT / "runs" / "audit" / "timemixer_ili.csv"
    if tmf.exists():
        tm = pd.read_csv(tmf).set_index("series_id").rmse.reindex(HHS)
        for row in rows_of(results, "caption{The ILI benchmark"):
            if not row[0].strip().startswith("TimeMixer"):
                continue
            seen_rows.append("TimeMixer")
            vals = [num(c) for c in row[1:]]
            for reg, got in zip(HHS, vals[:10]):
                want = round(float(tm[reg]), 4)
                checked += 1
                if got is None or abs(got - want) > 5e-5:
                    fails.append(f"Table 1 TimeMixer {reg}: paper {got} vs csv {want:.4f}")
            if abs(vals[10] - round(float(tm.mean()), 4)) > 5e-5:
                fails.append(f"Table 1 TimeMixer mean: paper {vals[10]} vs csv {tm.mean():.4f}")

    # --- backtest table in the appendix ---
    bt_file = ROOT / "runs" / "audit" / "flusurv_backtest.csv"
    if bt_file.exists():
        bt = pd.read_csv(bt_file).set_index("season")
        appendix = (SEC / "appendix.tex").read_text(encoding="utf-8")
        cols = ["SigSIRS", "SigLogODE", "SigLinear", "ensemble", "seasonal naive", "climatology"]
        for row in rows_of(appendix, "caption{FluSurv-NET rolling-season backtest"):
            label = row[0].strip().replace("2024-25", "2024-25")
            if label not in bt.index:
                continue
            seen_rows.append("bt:" + label)
            for c, got in zip(cols, [num(x) for x in row[1:]]):
                want = round(float(bt.loc[label, c]), 2)
                checked += 1
                if got is None or abs(got - want) > 5e-3:
                    fails.append(f"backtest {label} {c}: paper {got} vs csv {want:.2f}")

    # --- decomposition leak probe table ---
    lk = ROOT / "runs" / "audit" / "decomposition_leak.csv"
    if lk.exists():
        d = pd.read_csv(lk).set_index("transform")
        # This table was promoted from the appendix into the body, so look in both rather than pinning
        # it to one file and silently checking nothing if it moves again.
        both = results + "\n" + (SEC / "appendix.tex").read_text(encoding="utf-8")
        lmap = {"VMD, 3 modes": "VMD (3 modes)", "STL, period 52": "STL (period 52)",
                "Wavelet, db4, 3 levels": "Wavelet (db4, 3 levels)"}
        for row in rows_of(both, "caption{Global decompositions of a series"):
            label = row[0].strip()
            if label not in lmap:
                continue
            seen_rows.append("leak:" + label)
            src = d.loc[lmap[label]]
            got_drift = num(row[1].replace("%", ""))
            got_corr = num(row[2])
            for got, want, name, tol in ((got_drift, src.prefix_drift_pct, "drift", 0.05),
                                         (got_corr, src.future_corr, "corr", 5e-4)):
                checked += 1
                if got is None or abs(got - want) > tol:
                    fails.append(f"leak {label} {name}: paper {got} vs csv {want:.3f}")

    # --- boundary-layer numbers quoted in the Proposition discussion ---
    bl = ROOT / "runs" / "audit" / "leak_boundary_layer.csv"
    if bl.exists():
        b = pd.read_csv(bl).set_index("transform")
        prose = results + "\n" + (SEC / "appendix.tex").read_text(encoding="utf-8")
        want = {
            "wavelet boundary layer": (int(b.loc["Wavelet (db4, 3 levels)", "boundary_layer"]),
                                       r"confined to\s+the \$18\$ weeks|nearest the split"),
            "wavelet deep drift": (b.loc["Wavelet (db4, 3 levels)", "deep_prefix_drift_pct"], None),
            "stl deep drift": (b.loc["STL (period 52)", "deep_prefix_drift_pct"], None),
            "vmd deep drift": (b.loc["VMD (3 modes)", "deep_prefix_drift_pct"], None),
        }
        quoted = {"wavelet boundary layer": 18, "wavelet deep drift": 0.000,
                  "stl deep drift": 11.9, "vmd deep drift": 5.4}
        for name, q in quoted.items():
            src = want[name][0]
            checked += 1
            if abs(float(src) - q) > 0.06:
                fails.append(f"boundary layer {name}: paper {q} vs csv {float(src):.3f}")
        seen_rows.append("boundarylayer")

    # --- native quantile-head table ---
    qs = ROOT / "runs" / "audit" / "quantile_head_summary.csv"
    if qs.exists():
        q = pd.read_csv(qs).set_index("panel")
        appendix = (SEC / "appendix.tex").read_text(encoding="utf-8")
        qmap = {"ILI (10)": ("ili", 4), "FluSurv-NET (14)": ("flusurv", 2),
                "NHSN (51)": ("hosp_nhsn", 2)}
        for row in rows_of(appendix, "caption{SigLinear-Q, a native predictive distribution"):
            label = row[0].strip()
            if label not in qmap:
                continue
            key, dec = qmap[label]
            seen_rows.append("qhead:" + label)
            src = q.loc[key]
            want = [src.wis, src.wis_ref, src.cov50, src.cov95, src.rmse_median]
            decs = [dec, dec, 0, 0, dec]
            for got, w, d, nm in zip([num(c) for c in row[1:6]], want, decs,
                                     ("WIS", "reference", "cov50", "cov95", "med RMSE")):
                checked += 1
                tol = 0.5 * 10 ** -d if d else 0.5
                if got is None or abs(got - round(w, d)) > tol:
                    fails.append(f"qhead {label} {nm}: paper {got} vs csv {w:.4f}")

    # --- WIS table in the appendix ---
    wf = ROOT / "runs" / "audit" / "wis_flusurv.csv"
    if wf.exists():
        w = pd.read_csv(wf).set_index("model")
        appendix = (SEC / "appendix.tex").read_text(encoding="utf-8")
        wmap = {"seasonal naive": "seasonal naive", "SigSIRS (ours)": "SigSIRS",
                "persistence": "persistence", "SigLinear (ours)": "SigLinear",
                "climatology": "climatology"}
        for row in rows_of(appendix, "caption{Probabilistic scoring on the reported"):
            label = row[0].strip()
            if label not in wmap:
                continue
            seen_rows.append("wis:" + label)
            got, want = num(row[1]), round(float(w.loc[wmap[label], "WIS"]), 2)
            checked += 1
            if got is None or abs(got - want) > 5e-3:
                fails.append(f"WIS {label}: paper {got} vs csv {want:.2f}")

    # --- feature-set 2x2 in the appendix, against the per-region dump it was scored from ---
    ff = ROOT / "runs" / "audit" / "feature_ablation_per_region.csv"
    if ff.exists():
        fa = pd.read_csv(ff).set_index("series_id").mean()
        appendix = (SEC / "appendix.tex").read_text(encoding="utf-8")
        cells = {"no signature": ("raw", "clock_raw"), "signature": ("lie3", "clock_lie3")}
        for row in rows_of(appendix, "caption{The feature ablation as a"):
            label = row[0].strip()
            if label not in cells:
                continue
            seen_rows.append("featabl:" + label)
            for got, arm in zip((num(row[1]), num(row[2])), cells[label]):
                checked += 1
                want = round(float(fa[arm]), 3)
                if got is None or abs(got - want) > 5e-4:
                    fails.append(f"feature ablation {label} {arm}: paper {got} vs csv {want:.3f}")

    # --- measured influence kernel of each transform ---
    ik = ROOT / "runs" / "audit" / "influence_kernel.csv"
    if ik.exists():
        k = pd.read_csv(ik).set_index("transform")
        appendix = (SEC / "appendix.tex").read_text(encoding="utf-8")
        kmap = {"VMD, 3 modes": "VMD (3 modes)", "STL, period 52": "STL (period 52)",
                "Wavelet, db4": "Wavelet (db4, 3 levels)"}
        for row in rows_of(appendix, "caption{Measured anticausal tail mass"):
            label = row[0].strip()
            if label not in kmap:
                continue
            seen_rows.append("influence:" + label)
            src = k.loc[kmap[label]]
            want = [src.tail_mass_d10, src.tail_mass_d30, src.tail_mass_d50,
                    100.0 * src.frac_beyond_d30, src.bound_ratio_replaced]
            # The table rounds the tail masses to two decimals except the wavelet's near-zero entries,
            # so each cell is compared at the precision it is printed to.
            for got, w, nm in zip([num(c) for c in row[1:6]], want,
                                  ("That10", "That30", "That50", "beyond30", "obs/pred")):
                checked += 1
                tol = 0.05 if nm == "beyond30" else 5e-3
                if got is None or abs(got - w) > tol:
                    fails.append(f"influence {label} {nm}: paper {got} vs csv {w:.4f}")
        # The prose quotes the wavelet's reach and the reference transform's share beyond 30 weeks.
        for nm, q, w, tol in (
            ("vmd beyond 30", 44.0, 100.0 * k.loc["VMD (3 modes)", "frac_beyond_d30"], 0.5),
            ("wavelet reach", 27.0, float(k.loc["Wavelet (db4, 3 levels)", "anticausal_reach"]), 0.5),
        ):
            checked += 1
            if abs(q - w) > tol:
                fails.append(f"influence prose {nm}: paper {q} vs csv {w:.3f}")
        seen_rows.append("influence:prose")

    # --- multiplicity table: the comparisons that do not clear Holm on both tests ---
    mp = ROOT / "runs" / "audit" / "multiplicity.csv"
    if mp.exists():
        m = pd.read_csv(mp)
        m["key"] = m["metric"] + "|" + m["model"] + "|" + m["reference"]
        m = m.set_index("key")
        appendix = (SEC / "appendix.tex").read_text(encoding="utf-8")
        # (row label, metric column) -> the audit row it must equal
        mmap = {
            ("vs.\\ reference as published", "MAE"): "mae|EpiSig ensemble|EpiNODE as_published",
            ("FluSurv vs.\\ seasonal naive", "RMSE"): "rmse|FluSurv SigSIRS|seasonal_naive",
            ("FluSurv vs.\\ SigLinear", "RMSE"): "rmse|FluSurv SigSIRS|Ridge-on-signatures",
            ("FluSurv vs.\\ SigLogODE", "RMSE"): "rmse|FluSurv SigSIRS|NeuralRDE (ours)",
            ("vs.\\ reference as published", "RMSE"): "rmse|EpiSig ensemble|EpiNODE as_published",
        }
        for row in rows_of(appendix, "caption{The five of twenty paired comparisons"):
            key = (row[0].strip(), row[1].strip())
            if key not in mmap:
                continue
            seen_rows.append("mult:" + key[0] + "/" + key[1])
            src = m.loc[mmap[key]]
            # Cells read "t / Wilcoxon" for the raw pair and the Holm pair.
            for cell, cols in ((row[2], ("t_p", "wilcoxon_p")),
                               (row[3], ("t_p_holm", "wilcoxon_p_holm"))):
                parts = [num(p) for p in cell.split("/")]
                for got, col in zip(parts, cols):
                    checked += 1
                    w = round(float(src[col]), 3)
                    if got is None or abs(got - w) > 5e-4:
                        fails.append(f"multiplicity {key} {col}: paper {got} vs csv {w:.3f}")
        # The counts quoted in the body and the appendix.
        for nm, q, w in (("holm survivors", 15, int(m["survives_holm_both"].sum())),
                         ("bh survivors", 17, int(m["survives_bh_both"].sum())),
                         ("family size", 20, len(m))):
            checked += 1
            if q != w:
                fails.append(f"multiplicity {nm}: paper {q} vs csv {w}")
        seen_rows.append("mult:counts")

    if fails:
        print(f"{len(fails)} MISMATCH(ES):")
        for f in fails:
            print("  ", f)
        return 1
    print(f"all {checked} parsed table cells match their source CSVs")
    print("rows covered: " + ", ".join(seen_rows))
    expect = len(ILI_ROWS) + 2 + 1 + len(HOSP_ROWS) + 6 + 5 + 1 + 3 + 3 + 3 + 1 + 2 + 4 + 6
    if len(seen_rows) < expect:
        print(f"WARNING: matched {len(seen_rows)} table rows, expected {expect}; "
              "a row label is not being parsed and is going unchecked")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
