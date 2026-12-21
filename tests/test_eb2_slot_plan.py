"""No-change slot generation, on invented data only."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

_EB2 = Path(__file__).resolve().parents[1] / "eval" / "fixtures" / "eventbench2"
_spec = importlib.util.spec_from_file_location("slot_plan", _EB2 / "slot_plan.py")
sp = importlib.util.module_from_spec(_spec)
sys.modules["slot_plan"] = sp
_spec.loader.exec_module(sp)


def _table(raised_month: str | None = None) -> dict:
    """Ten equal rows per region and month; one North month can be 20% higher."""
    rows = [(r, f"{y}-{i:02d}") for r in sp.REGIONS for y in sp.YEARS for i in range(1, 13) for _ in range(10)]
    region = np.array([r for r, _ in rows])
    month = np.array([mo for _, mo in rows])
    revenue = np.full(len(rows), 100.0)
    revenue[(region == "North") & (month == raised_month)] = 120.0
    return {"region": region, "month": month, "revenue": revenue}


def test_candidates_stay_inside_one_year():
    windows = sp.candidate_windows([1, 6], regions=("North",))
    assert len(windows) == 8 * (12 + 7)
    assert all(int(w.months[-1][5:]) <= 12 and len(w.months) == w.length for w in windows)


def test_a_raised_month_takes_out_the_windows_that_hold_it():
    table = _table("2019-03")
    windows = sp.candidate_windows([1, 2], regions=("North", "South"))
    devs = sp.deviations_by_window({"clean": table, "dirty": table}, "revenue", windows)
    lost = set(windows) - set(sp.usable(devs, theta=0.05))
    assert lost == {w for w in windows if w.region == "North" and "2019-03" in w.months}
    # The event year is one of seven baseline years elsewhere: about 2.9% with
    # the mean, so a threshold below that also loses March in other years.
    tight = set(windows) - set(sp.usable(devs, theta=0.02))
    assert sp.Window("North", 2020, 3, 1) in tight and sp.Window("South", 2020, 3, 1) not in tight


def test_disjoint_count_and_slot_picking():
    windows = sp.candidate_windows([1, 3], regions=("North", "East"))
    assert sp.max_disjoint(windows) == 2 * 8 * 12
    assert sp.max_disjoint(sp.candidate_windows([3], regions=("North",))) == 8 * 4
    taken = {("North", f"2017-{i:02d}") for i in range(1, 13)}
    slots = sp.pick_slots(windows, 40, seed=1, taken=taken)
    assert slots == sp.pick_slots(list(reversed(windows)), 40, seed=1, taken=taken)
    assert slots != sp.pick_slots(windows, 40, seed=2, taken=taken)
    cells = [c for w in slots for c in w.cells()]
    assert len(cells) == len(set(cells)) and not set(cells) & taken
    with pytest.raises(ValueError, match="slots fit"):
        sp.pick_slots(windows, 1000, seed=1)


def test_an_all_region_window_overlaps_every_region():
    whole = sp.Window(None, 2018, 5, 1)
    assert whole.cells() >= sp.Window("West", 2018, 5, 1).cells()
    with pytest.raises(ValueError):
        sp.max_disjoint([whole])
