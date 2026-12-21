#!/usr/bin/env python3
"""Slot-plan generator for the event benchmark. First part: "no change" slots.

A no-change slot is a (region, month range inside one year) whose deviation
stays within ``theta`` under every reading of ``measures.window_deviations``.
``theta``, the seed and the counts have no defaults: the caller states them.

Event slots are not generated here yet (their counts, shapes and magnitudes are
not all ruled). Because an event also moves the baseline of the same months in
other years, the check has to be run on the tables as finally rendered; counts
on a no-event table are an upper bound.

Public code and development data only: the sealed seed and plan belong to the
isolated session.

Usage (report how many windows each threshold leaves)::

    python slot_plan.py --tables data/eventbench2/base8y_seed42 --theta 0.03 0.05
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
import measures as m  # noqa: E402

REGIONS = ("Central", "East", "North", "South", "West")
YEARS = tuple(range(2017, 2025))
#: The trim share the question specs use (2.6 (b)).
TRIM_SHARE = 0.05


@dataclass(frozen=True, order=True)
class Window:
    region: str | None  # None = all regions
    year: int
    first_month: int
    length: int

    @property
    def months(self) -> list[str]:
        return [f"{self.year}-{i:02d}" for i in range(self.first_month, self.first_month + self.length)]

    def cells(self) -> frozenset[tuple[str, str]]:
        regions = REGIONS if self.region is None else (self.region,)
        return frozenset((r, mo) for r in regions for mo in self.months)


def candidate_windows(lengths: Iterable[int], regions: Sequence[str | None] = REGIONS) -> list[Window]:
    return [Window(r, y, first, n) for n in lengths for r in regions for y in YEARS
            for first in range(1, 14 - n)]


def deviations_by_window(
    tables: Mapping[str, Mapping], measure: str, windows: Iterable[Window]
) -> dict[Window, dict]:
    """The readings of every window; independent of any threshold."""
    return {w: m.window_deviations(tables, measure, region=w.region, months=w.months,
                                   years=[y for y in YEARS if y != w.year], trim_share=TRIM_SHARE)
            for w in windows}


def usable(deviations: Mapping[Window, dict], *, theta: float) -> list[Window]:
    return sorted((w for w, d in deviations.items() if m.shows_no_change(d, theta=theta)), key=_key)


def _key(w: Window) -> tuple:
    return (w.region or "", w.year, w.first_month, w.length)


def max_disjoint(windows: Iterable[Window]) -> int:
    """Most windows that share no (region, month); single-region windows only."""
    total, last = 0, {}
    for w in sorted(windows, key=lambda w: (w.region, w.year, w.first_month + w.length)):
        if w.region is None:
            raise ValueError("single-region windows only")
        if w.first_month >= last.get((w.region, w.year), 1):
            total += 1
            last[(w.region, w.year)] = w.first_month + w.length
    return total


def pick_slots(
    windows: Sequence[Window], count: int, *, seed: int, taken: Iterable[tuple[str, str]] = ()
) -> list[Window]:
    """``count`` windows at random that overlap neither each other nor ``taken`` cells."""
    order = sorted(windows, key=_key)
    random.Random(seed).shuffle(order)
    used, out = set(taken), []
    for w in order:
        if len(out) == count:
            break
        if not used & w.cells():
            out.append(w)
            used |= w.cells()
    if len(out) < count:
        raise ValueError(f"only {len(out)} of {count} slots fit")
    return out


def main() -> int:
    import measure_thresholds  # reads the rendered CSVs
    import render_base

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tables", required=True, type=Path, help="a render_base.py output directory")
    ap.add_argument("--theta", required=True, type=float, nargs="+")
    ap.add_argument("--lengths", type=int, nargs="+", default=[1, 2, 3, 6])
    args = ap.parse_args()
    render_base.refuse_sealed_path(args.tables, label="--tables")
    tables = {"clean": measure_thresholds.load(args.tables / "sales_data_clean.csv"),
              "dirty": measure_thresholds.load(args.tables / "sales_data.csv")}
    report = []
    for measure in ("revenue", "units"):
        for length in args.lengths:
            for scope, regions in (("one_region", REGIONS), ("all_regions", (None,))):
                devs = deviations_by_window(tables, measure, candidate_windows([length], regions))
                for theta in args.theta:
                    ok = usable(devs, theta=theta)
                    report.append({"measure": measure, "months": length, "scope": scope, "theta": theta,
                                   "usable": len(ok), "of": len(devs),
                                   "disjoint": max_disjoint(ok) if scope == "one_region" else None})
    print(json.dumps(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
