"""The statistics library against hand-computed values (invented numbers only)."""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import pytest

_EB2 = Path(__file__).resolve().parents[1] / "eval" / "fixtures" / "eventbench2"
_spec = importlib.util.spec_from_file_location("eb2_measures", _EB2 / "measures.py")
m = importlib.util.module_from_spec(_spec)
sys.modules["eb2_measures"] = m
_spec.loader.exec_module(m)


def test_aggregations_drop_empty_values():
    v = [4.0, math.nan, 1.0, 3.0, 100.0]
    assert m.aggregate(v, "sum") == 108.0
    assert m.aggregate(v, "mean") == 27.0
    assert m.aggregate(v, "median") == 3.5  # even count: mean of the two middle values


def test_trim_drops_floor_of_share_at_each_end():
    v = list(range(1, 40))  # 39 values: floor(1.95) = 1 dropped at each end
    assert m.aggregate(v, "trimmed_mean", trim_share=0.05) == 20.0
    assert m.aggregate([0.0] + [10.0] * 18 + [1000.0], "trimmed_mean", trim_share=0.05) == 10.0  # floor(1.0) = 1
    assert m.aggregate([0.0] + [10.0] * 17 + [1000.0], "trimmed_mean", trim_share=0.05) > 60  # floor(0.95) = 0
    # exact decimal arithmetic: 100 * 0.29 is 28.999999999999996 in floats
    assert m.aggregate([0.0] * 29 + [1.0] * 71, "trimmed_mean", trim_share=0.29) == 1.0


@pytest.mark.parametrize("aggregation,share", [("mean", 0.05), ("trimmed_mean", None), ("mode", None)])
def test_bad_aggregation_arguments(aggregation, share):
    with pytest.raises(ValueError):
        m.aggregate([1.0], aggregation, trim_share=share)


def test_cells_deviation_rank_and_gate():
    regions = np.array(["N", "N", "N", "S", "S", "S"])
    months = np.array(["2018-03", "2019-03", "2020-03"] * 2)
    cells = m.cell_values(regions, months, np.array([100.0, 110.0, 120.0, 50.0, 50.0, 40.0]), "mean")
    north = m.deviation(cells, ("N", "2018-03"), years=[2019, 2020], combine="mean")
    assert north == pytest.approx(100 / 115 - 1)
    assert m.deviation(cells, ("N", "2018-03"), years=[2019, 2020], combine="mean", value=115.0) == 0
    assert m.deviation(cells, ("S", "2020-03"), years=[2018, 2019], combine="median") == pytest.approx(-0.2)
    devs = {("South", "2018-01"): -0.10, ("North", "2018-01"): 0.10, ("East", "2018-02"): 0.10,
            ("West", "2018-01"): 0.02}
    assert m.rank(devs)[:3] == [("North", "2018-01"), ("South", "2018-01"), ("East", "2018-02")]
    assert m.lead_ratio(devs, ("North", "2018-01")) == 1.0
    lone = {("North", "2018-01"): -0.06, ("South", "2018-01"): 0.03}
    assert m.passes_observation_gate(lone, ("North", "2018-01"), tau=0.05, lam=2)
    assert not m.passes_observation_gate(lone, ("North", "2018-01"), tau=0.07, lam=2)
    assert not m.passes_observation_gate(lone, ("South", "2018-01"), tau=0.01, lam=2)
