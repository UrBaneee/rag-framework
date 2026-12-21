"""Statistics behind the event benchmark: the one library for R4a-1 and R4a-2.

The definitions are those written in ``question_spec.py``. Pure functions over
numpy arrays; no thresholds and no defaults live here, callers pass every one.
"""

from __future__ import annotations

import math
from decimal import Decimal
from typing import Mapping, Sequence

import numpy as np

Cell = tuple[str, str]  # (region, "YYYY-MM")
_TIE_DIGITS = 12


def aggregate(values: Sequence[float], aggregation: str, *, trim_share: float | None = None) -> float:
    """``sum``/``mean``/``median``/``trimmed_mean`` after dropping empty (NaN) values."""
    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v)]
    if (trim_share is not None) != (aggregation == "trimmed_mean"):
        raise ValueError("trim_share goes with trimmed_mean, and only with it")
    if aggregation == "sum":
        return float(v.sum())
    if v.size == 0:
        raise ValueError("no values to aggregate")
    if aggregation == "mean":
        return float(v.mean())
    if aggregation == "median":
        return float(np.median(v))
    if aggregation == "trimmed_mean":
        k = math.floor(Decimal(str(trim_share)) * v.size)
        return float(np.sort(v)[k : v.size - k].mean())
    raise ValueError(f"unknown aggregation {aggregation!r}")


def cell_values(
    regions: np.ndarray, months: np.ndarray, values: np.ndarray, aggregation: str, *, trim_share: float | None = None
) -> dict[Cell, float]:
    """The statistic of every (region, month) present in the rows."""
    keys = np.char.add(np.char.add(regions.astype(str), "|"), months.astype(str))
    order = np.argsort(keys, kind="stable")
    uniq, start = np.unique(keys[order], return_index=True)
    out = {}
    for key, idx in zip(uniq, np.split(order, start[1:])):
        region, month = str(key).split("|")
        out[(region, month)] = aggregate(values[idx], aggregation, trim_share=trim_share)
    return out


def deviation(cells: Mapping[Cell, float], cell: Cell, *, years: Sequence[int], combine: str,
              value: float | None = None) -> float:
    """value / baseline - 1; the baseline is the same region and calendar month in ``years``.

    ``value`` replaces the cell's own numerator (not its part in the baseline),
    for measuring an injected effect against an unchanged baseline.
    """
    region, month = cell
    base = [cells[(region, f"{y}{month[4:]}")] for y in years]
    baseline = {"mean": np.mean, "median": np.median}[combine](base)
    return float((cells[cell] if value is None else value) / baseline - 1.0)


def rank(deviations: Mapping[Cell, float]) -> list[Cell]:
    """By |deviation|, then earlier month, then region name."""
    return sorted(deviations, key=lambda c: (-round(abs(deviations[c]), _TIE_DIGITS), c[1], c[0]))


def lead_ratio(deviations: Mapping[Cell, float], target: Cell) -> float:
    """|T(target)| over the largest |T| among the other cells in scope."""
    others = max(abs(v) for c, v in deviations.items() if c != target)
    return math.inf if others == 0 else abs(deviations[target]) / others


def passes_observation_gate(deviations: Mapping[Cell, float], target: Cell, *, tau: float, lam: float) -> bool:
    return abs(deviations[target]) >= tau and lead_ratio(deviations, target) >= lam
