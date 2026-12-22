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
    return {split: es.plan_events(split=split, seed=3, **es.COUNTS[split]) for split in es.COUNTS}


def test_counts_ids_and_magnitudes(plans):
    for split, plan in plans.items():
        ruled = es.COUNTS[split]
        events = plan["events"]
        assert Counter(e["type"] for e in events) == {k: ruled[k] for k in ("documented", "unrecorded")}
        assert sum(e["metric"] == "units" for e in events) == {"dev": 2, "test": 13}[split]
        assert sum(e["scope"] is not None for e in events) == ruled["localization"]
        for e in events:
            low, high = es.MAGNITUDE[e["metric"]]
            assert low <= e["magnitude"] <= high
        ids = [e["id"] for e in events] + plan["no_change_ids"]
        n = ruled["documented"] + ruled["unrecorded"] + ruled["no_change"]
        assert sorted(ids) == [f"eb2-{split}-{i:03d}" for i in range(1, n + 1)]


def test_events_keep_their_distance(plans):
    for plan in plans.values():
        for region in es.REGIONS:
            at = sorted(es._index(e["month"]) for e in plan["events"] if e["region"] == region)
            assert all(b - a >= 2 for a, b in zip(at, at[1:]))


def test_localization_scopes_hold_one_event(plans):
    for plan in plans.values():
        cells = {(e["region"], e["month"]): e["id"] for e in plan["events"]}
        for e in plan["events"]:
            if e["scope"]:
                scope = es.scope_cells(e["scope"], e["region"], *map(int, e["month"].split("-")))
                assert [cells[c] for c in scope if c in cells] == [e["id"]]


def test_upward_revenue_events_respect_the_fourth_quarter_caps(plans):
    for plan in plans.values():
        for e in plan["events"]:
            if e["metric"] == "revenue" and e["direction"] == "up" and int(e["month"][5:]) >= 10:
                assert e["magnitude"] <= es.Q4_UP_CAP.get(e["region"], 1)


def test_same_seed_same_plan_and_each_attempt_is_new(plans):
    assert es.plan_events(split="dev", seed=3, **es.COUNTS["dev"]) == plans["dev"]
    drawn = [es.plan_events(split="test", seed=3, attempt=k, **es.COUNTS["test"])["events"] for k in (1, 2, 3)]
    assert drawn[0] == plans["test"]["events"] and drawn[1] != drawn[0] and drawn[2] != drawn[1]


def _stubs(failing: int, short: int = 0):
    """Render, check and candidates that fail the first ``failing`` attempts and then
    leave no room for "no change" slots for the next ``short``."""
    calls = []
    windows = es.slot_plan.candidate_windows([1])

    def render(events, table_seed):
        calls.append(table_seed)

    def check(tables, events):
        bad = len(calls) <= failing
        return {e["id"]: {"change": not bad, "share_above_iqr_bound": 0.0} for e in events}

    def candidates(tables, events):
        found = windows[:5] if failing < len(calls) <= failing + short else windows
        return {"revenue": found, "units": found}

    return {"render": render, "check": check, "candidates": candidates}, calls


def test_a_failing_test_plan_is_drawn_again_as_a_whole():
    stubs, calls = _stubs(failing=2, short=1)
    plan, _, _ = es.draw_plan(split="test", seed=3, table_seed=7, **stubs)
    assert (plan["attempt"], plan["table_seed"], calls) == (4, 7, [7] * 4)
    assert len(plan["no_change"]) == 27
    assert plan["events"] == es.plan_events(split="test", seed=3, attempt=4, **es.COUNTS["test"])["events"]


def test_ten_failures_stop_with_counts_only():
    stubs, calls = _stubs(failing=99)
    with pytest.raises(es.PlanFailed) as excinfo:
        es.draw_plan(split="test", seed=3, table_seed=7, **stubs)
    assert len(calls) == 10
    assert excinfo.value.history == [{"change": 53, "localization": 0, "no_change_short": False}] * 10


def test_the_development_plan_is_drawn_once():
    stubs, calls = _stubs(failing=99)
    plan, checks, _ = es.draw_plan(split="dev", seed=3, table_seed=42, **stubs)
    assert len(calls) == 1 and plan["attempt"] == 1 and len(es.failures(checks)["change"]) == 10


@pytest.mark.parametrize("split,table_seed", [("dev", 7), ("test", 42)])
def test_the_two_splits_have_separate_tables(split, table_seed):
    with pytest.raises(ValueError):
        es.draw_plan(split=split, seed=3, table_seed=table_seed)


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
