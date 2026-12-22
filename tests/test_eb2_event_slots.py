"""Event slots of the event benchmark (V2 handoff 2.7 #48). Planning only; no render."""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval" / "fixtures" / "eventbench2"))
import event_slots as es  # noqa: E402


@pytest.fixture(scope="module")
def plans():
    dev = es.plan_events(split="dev", seed=3, documented=8, unrecorded=2, no_change=5, localization=4)
    test = es.plan_events(split="test", seed=3, documented=41, unrecorded=12, no_change=27, localization=22,
                          prior=dev)
    return dev, test


def test_counts_ids_and_magnitudes(plans):
    dev, test = plans
    for plan, documented, unrecorded, no_change, units in ((dev, 8, 2, 5, 2), (test, 41, 12, 27, 13)):
        events = plan["events"]
        assert Counter(e["type"] for e in events) == {"documented": documented, "unrecorded": unrecorded}
        assert sum(e["metric"] == "units" for e in events) == units
        assert sum(e["scope"] is not None for e in events) == plan["counts"]["localization"]
        for e in events:
            low, high = es.MAGNITUDE[e["metric"]]
            assert low <= e["magnitude"] <= high
        ids = [e["id"] for e in events] + plan["no_change_ids"]
        n = documented + unrecorded + no_change
        assert sorted(ids) == [f"eb2-{plan['split']}-{i:03d}" for i in range(1, n + 1)]


def test_events_keep_their_distance_across_splits(plans):
    events = plans[0]["events"] + plans[1]["events"]
    for region in es.REGIONS:
        at = sorted(es._index(e["month"]) for e in events if e["region"] == region)
        assert all(b - a >= 2 for a, b in zip(at, at[1:]))


def test_localization_scopes_hold_one_event(plans):
    events = plans[0]["events"] + plans[1]["events"]
    cells = {(e["region"], e["month"]): e["id"] for e in events}
    for e in events:
        if e["scope"]:
            scope = es.scope_cells(e["scope"], e["region"], *map(int, e["month"].split("-")))
            assert [cells[c] for c in scope if c in cells] == [e["id"]]


def test_upward_revenue_events_respect_the_fourth_quarter_caps(plans):
    for e in plans[0]["events"] + plans[1]["events"]:
        if e["metric"] == "revenue" and e["direction"] == "up" and int(e["month"][5:]) >= 10:
            assert e["magnitude"] <= es.Q4_UP_CAP.get(e["region"], 1)


def test_same_seed_same_plan(plans):
    again = es.plan_events(split="dev", seed=3, documented=8, unrecorded=2, no_change=5, localization=4)
    assert again == plans[0]
    other = es.plan_events(split="dev", seed=4, documented=8, unrecorded=2, no_change=5, localization=4)
    assert other["events"] != plans[0]["events"]


def test_renderer_events_cover_one_whole_month():
    (event,) = es.renderer_events([{"id": "eb2-dev-001", "month": "2020-02", "metric": "units", "region": "East",
                                    "direction": "down", "magnitude": 0.25}])
    assert (event["valid_from"], event["valid_to"]) == ("2020-02-01", "2020-02-29")
    assert event["data_signal"] == {"metric": "units", "segment": {"region": "East"}, "direction": "down",
                                    "magnitude": 0.25, "shape": "step"}


def test_no_change_slots_do_not_share_cells():
    windows = es.slot_plan.candidate_windows([1])[:40]
    slots = es.pick_no_change({"revenue": windows, "units": windows}, [f"eb2-dev-{i:03d}" for i in range(1, 6)],
                              seed=1, taken={(windows[0].region, windows[0].months[0])})
    cells = {(s["region"], s["month"]) for s in slots}
    assert len(cells) == 5 and (windows[0].region, windows[0].months[0]) not in cells
    assert Counter(s["metric"] for s in slots) == {"revenue": 4, "units": 1}


def test_localization_count_is_within_the_events():
    with pytest.raises(ValueError):
        es.plan_events(split="dev", seed=1, documented=2, unrecorded=0, no_change=0, localization=3)
