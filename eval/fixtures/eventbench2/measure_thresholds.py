#!/usr/bin/env python3
"""Measure what the detection thresholds depend on, on the 8-year table.

Development data only: the no-event base table and renders with invented,
table-wide events. Nothing here decides a threshold; every candidate value is
reported side by side.

Usage::

    python measure_thresholds.py --out data/eventbench2/measurements [--seeds 20]
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
import measures as m  # noqa: E402
import render_base  # noqa: E402

REGIONS = ("Central", "East", "North", "South", "West")
YEARS = tuple(range(2017, 2025))
MONTHS = tuple(f"{y}-{i:02d}" for y in YEARS for i in range(1, 13))
CELLS = tuple((r, mo) for mo in MONTHS for r in REGIONS)
TRIM = 0.05
STATS = ("mean", "median", "trimmed_mean")
TABLES = ("clean", "dirty")
#: Readings of the baseline rule; ``A`` is "mean of the other years".
BASELINES = {
    "A_mean_other7": (lambda y: [o for o in YEARS if o != y], "mean"),
    "B_median_other7": (lambda y: [o for o in YEARS if o != y], "median"),
    "C_median_all8": (lambda y: list(YEARS), "median"),
}
#: 2.7 #2: the statistics whose position and direction must agree, per table.
AGREEMENT = {"clean": ("mean", "trimmed_mean", "median"), "dirty": ("trimmed_mean", "median")}
#: The two localization scopes that can qualify (proposal 19.4.3 B.3).
SCOPES = {
    "quarter_all_regions": [[(r, f"{y}-{3 * q + i:02d}") for i in (1, 2, 3) for r in REGIONS]
                            for y in YEARS for q in range(4)],
    "region_half_year": [[(r, f"{y}-{6 * h + i:02d}") for i in range(1, 7)]
                         for y in YEARS for h in range(2) for r in REGIONS],
}


def load(path: Path) -> dict[str, np.ndarray]:
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    out = {"region": np.array([r["region"] for r in rows]), "month": np.array([r["date"][:7] for r in rows])}
    for col in ("revenue", "units"):
        out[col] = np.array([float(r[col]) if r[col] else np.nan for r in rows])
    return out


def render_cells(out: Path, *, seed: int = render_base.SEED, events: list[dict] | None = None) -> dict:
    """{(table, measure, statistic): {cell: value}} of one render."""
    render_base.render_base(out, seed=seed, synthetic_events=events)
    result = {}
    for table, name in (("clean", "sales_data_clean.csv"), ("dirty", "sales_data.csv")):
        data = load(out / name)
        for measure in ("revenue", "units"):
            for stat in STATS:
                result[(table, measure, stat)] = m.cell_values(
                    data["region"], data["month"], data[measure], stat,
                    trim_share=TRIM if stat == "trimmed_mean" else None)
    return result


def deviations(cells: dict, reading: str) -> dict:
    years_of, combine = BASELINES[reading]
    return {c: m.deviation(cells, c, years=years_of(int(c[1][:4])), combine=combine) for c in CELLS}


def spread(values) -> dict:
    a = np.abs(np.asarray(list(values)))
    return {"p50": float(np.quantile(a, 0.5)), "p95": float(np.quantile(a, 0.95)),
            "p99": float(np.quantile(a, 0.99)), "max": float(a.max()), "share_zero": float(np.mean(a < 1e-12))}


def noise(base: dict) -> dict:
    return {f"{reading}|{'|'.join(key)}": spread(deviations(cells, reading).values())
            for reading in BASELINES for key, cells in base.items()}


def flatness(base: dict) -> dict:
    """Share of cells and of whole windows that count as "no change", baseline A."""
    out = {}
    for measure in ("revenue", "units"):
        t = {(tb, s): deviations(base[(tb, measure, s)], "A_mean_other7") for tb in TABLES for s in STATS}
        for theta in (0.02, 0.03, 0.04, 0.05):
            for per_row in (0.03, 0.04, 0.05, 0.06, 0.08, 0.10, 0.12, 0.15, None):
                ok = {c: abs(t[("clean", "trimmed_mean")][c]) <= theta and abs(t[("dirty", "trimmed_mean")][c]) <= theta
                      and (per_row is None or abs(t[("dirty", "mean")][c]) <= per_row) for c in CELLS}
                entry = {"cells": float(np.mean(list(ok.values())))}
                for name, scopes in SCOPES.items():
                    entry[name] = float(np.mean([all(ok[c] for c in scope) for scope in scopes]))
                out[f"{measure}|theta={theta}|per_row={per_row}"] = entry
    return out


def false_anomalies(base: dict) -> dict:
    """Share of no-event scopes whose largest |T| already reaches tau (dirty trimmed mean, A)."""
    out = {}
    for measure in ("revenue", "units"):
        dev = deviations(base[("dirty", measure, "trimmed_mean")], "A_mean_other7")
        for name, scopes in SCOPES.items():
            tops = [max(abs(dev[c]) for c in s) for s in scopes]
            out[f"{measure}|{name}"] = {str(t): float(np.mean([x >= t for x in tops]))
                                        for t in (0.02, 0.025, 0.03, 0.04, 0.05, 0.10, 0.15)}
    return out


def rounding_effect(base: dict) -> dict:
    """Q.7.4 reading B: round each cell statistic to 2 decimals before ranking."""
    out = {}
    for key, cells in base.items():
        plain = deviations(cells, "A_mean_other7")
        rounded = deviations({c: round(v, 2) for c, v in cells.items()}, "A_mean_other7")
        for name, scopes in SCOPES.items():
            changed = sum(m.rank({c: plain[c] for c in s})[0] != m.rank({c: rounded[c] for c in s})[0] for s in scopes)
            out[f"{'|'.join(key)}|{name}"] = changed / len(scopes)
    return out


def table_wide_event(measure: str, direction: str, magnitude: float) -> dict:
    """An invented step event over every row. A cell's value in this render is
    what that cell would be with an event of its own, exactly as the renderer
    computes it; every other cell is taken from the no-event render."""
    return {"event_id": "SYNTHETIC", "valid_from": render_base.START.isoformat(),
            "valid_to": render_base.END.isoformat(),
            "data_signal": {"metric": measure, "segment": {}, "direction": direction,
                            "magnitude": magnitude, "shape": "step"}}


def detection(base: dict, event: dict, measure: str, direction: str, taus, lam: float) -> dict:
    """Share of cells that would qualify as a target, by tau and by reading of the gate."""
    keys = [(tb, s) for tb in TABLES for s in STATS]
    dev = {k: deviations(base[(k[0], measure, k[1])], "A_mean_other7") for k in keys}
    hit = {k: {c: m.deviation(base[(k[0], measure, k[1])], c, years=[y for y in YEARS if y != int(c[1][:4])],
                              combine="mean", value=event[(k[0], measure, k[1])][c]) for c in CELLS} for k in keys}
    sign = 1 if direction == "up" else -1
    out = {}
    for name, scopes in SCOPES.items():
        counts = {(t, r): 0 for t in taus for r in ("gate_only", "gate_and_agreement", "gate_every_statistic")}
        total = 0
        for scope in scopes:
            for target in scope:
                total += 1
                view = {k: {c: (hit[k][c] if c == target else dev[k][c]) for c in scope} for k in keys}
                agree = all(m.rank(view[(tb, s)])[0] == target and sign * view[(tb, s)][target] > 0
                            for tb in TABLES for s in AGREEMENT[tb])
                for tau in taus:
                    gate = all(m.passes_observation_gate(view[(tb, "trimmed_mean")], target, tau=tau, lam=lam)
                               for tb in TABLES)
                    every = agree and all(m.passes_observation_gate(view[(tb, s)], target, tau=tau, lam=lam)
                                          for tb in TABLES for s in AGREEMENT[tb])
                    counts[(tau, "gate_only")] += gate
                    counts[(tau, "gate_and_agreement")] += gate and agree
                    counts[(tau, "gate_every_statistic")] += every
        for (tau, reading), n in counts.items():
            out[f"{name}|tau={tau}|{reading}"] = n / total
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--seeds", type=int, default=20, help="extra seeds 1..N, to see how stable the maxima are")
    args = ap.parse_args()
    render_base.refuse_sealed_path(args.out, label="--out")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="eb2_measure_") as tmp:
        base = render_cells(Path(tmp) / "base")
        report = {"parameters": {"seed": render_base.SEED, "rows": render_base.ROWS, "trim": TRIM, "cells": len(CELLS),
                                 "scopes": {k: len(v) for k, v in SCOPES.items()}},
                  "noise": noise(base), "flatness": flatness(base), "false_anomalies": false_anomalies(base),
                  "rounding_effect": rounding_effect(base), "detection": {}, "seeds": {}}
        for measure, magnitudes, taus in (("revenue", (0.05, 0.06, 0.08, 0.10, 0.12, 0.15), (0.03, 0.04, 0.05)),
                                          ("units", (0.08, 0.10, 0.15, 0.20, 0.25, 0.30), (0.05, 0.10, 0.15))):
            for direction in ("up", "down"):
                for magnitude in magnitudes:
                    event = render_cells(Path(tmp) / "event",
                                         events=[table_wide_event(measure, direction, magnitude)])
                    report["detection"][f"{measure}|{direction}|{magnitude}"] = detection(
                        base, event, measure, direction, taus, lam=2.0)
        for seed in range(1, args.seeds + 1):
            cells = render_cells(Path(tmp) / "seed", seed=seed)
            report["seeds"][str(seed)] = {
                "|".join(k): spread(deviations(v, "A_mean_other7").values()) for k, v in cells.items()}
    path = out / f"thresholds_seed{render_base.SEED}.json"
    path.write_text(json.dumps(report, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(path, render_base.render_v2.sha256_file(path))
    return 0


if __name__ == "__main__":
    sys.exit(main())
