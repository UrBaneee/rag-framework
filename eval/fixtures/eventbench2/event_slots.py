#!/usr/bin/env python3
"""Event slots of the event benchmark: plan, render, check (V2 handoff 2.7 #46, #48).

Ruled, and fixed here: every event is one whole month, step shape, one region;
revenue events move by 0.10-0.15 and units events by 0.20-0.30; about one event
in four is a units event; two events of a region have at least one empty month
between them; ids carry no region or date; a "no change" slot passes the six
window readings at theta = 3% on the table as finally rendered.

Not ruled; chosen here and listed in every plan under ``unruled_choices``:
directions split evenly, regions used evenly, the metric mix of the no-change
slots, no-change windows of one month, and the two localization scopes used
evenly. The number of localization events has no default.

Public code, development seeds only: the sealed seed and plan belong to the
isolated session.

Usage::

    python event_slots.py --split dev --seed 1 --documented 8 --unrecorded 2 \\
        --no-change 5 --localization 3 --out data/eventbench2/dev_seed1
    python event_slots.py --split test --seed 1 --documented 41 --unrecorded 12 \\
        --no-change 27 --localization 20 --prior data/eventbench2/dev_seed1/plan.json --out <dir>
"""

from __future__ import annotations

import argparse
import calendar
import json
import random
import sys
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
import measures as m  # noqa: E402
import slot_plan  # noqa: E402

REGIONS, YEARS = slot_plan.REGIONS, slot_plan.YEARS
MAGNITUDE = {"revenue": (0.10, 0.15), "units": (0.20, 0.30)}
UNITS_SHARE = 0.25
MIN_MONTHS_APART = 2  # one empty month in between
THETA = 0.03
TAU = {"revenue": 0.05, "units": 0.15}  # 2.7 #36
LEAD = 2.0
SCOPES = ("quarter_all_regions", "region_half_year")
#: Upward revenue magnitude caps in October-December (proposal 19.3.9 (5),
#: kept by 19.4.3 H); regions not listed cannot reach their cap here.
Q4_UP_CAP = {"North": 0.04, "West": 0.13}
#: 2.7 #2: statistics whose position and direction must agree, per table.
AGREEMENT = {"clean": ("mean", "trimmed_mean", "median"), "dirty": ("trimmed_mean", "median")}

Cell = tuple[str, str]


def _month(year: int, month: int) -> str:
    return f"{year}-{month:02d}"


def scope_cells(kind: str, region: str, year: int, month: int) -> list[Cell]:
    if kind == "quarter_all_regions":
        first = 3 * ((month - 1) // 3) + 1
        return [(r, _month(year, i)) for i in range(first, first + 3) for r in REGIONS]
    first = 1 if month <= 6 else 7
    return [(region, _month(year, i)) for i in range(first, first + 6)]


def _index(month: str) -> int:
    year, i = month.split("-")
    return int(year) * 12 + int(i)


def _shuffled_split(rng: random.Random, n: int, values: Sequence) -> list:
    """``n`` values used as evenly as possible, in random order."""
    order = list(values)
    rng.shuffle(order)
    out = [order[i % len(order)] for i in range(n)]
    rng.shuffle(out)
    return out


def _metrics(rng: random.Random, n: int) -> list[str]:
    units = round(n * UNITS_SHARE)
    out = ["units"] * units + ["revenue"] * (n - units)
    rng.shuffle(out)
    return out


def _place(rng: random.Random, specs: list[dict], occupied: list[Cell], reserved: set[Cell]) -> list[dict] | None:
    """Cells for every spec, or None when this draw runs into a dead end."""
    used = [(r, _index(mo)) for r, mo in occupied]
    reserved = set(reserved)
    out = []
    for spec in specs:
        options = []
        for year in YEARS:
            for month in range(1, 13):
                region, name = spec["region"], _month(year, month)
                at = year * 12 + month
                if (region, name) in reserved:
                    continue
                if any(r == region and abs(at - a) < MIN_MONTHS_APART for r, a in used):
                    continue
                cap = Q4_UP_CAP.get(region)
                if (cap is not None and month >= 10 and spec["metric"] == "revenue" and spec["direction"] == "up"
                        and spec["magnitude"] > cap):
                    continue
                if spec["scope"]:  # a localization scope holds no other event
                    cells = scope_cells(spec["scope"], region, year, month)
                    if any(c in reserved or (c[0], _index(c[1])) in used for c in cells):
                        continue
                options.append((year, month))
        if not options:
            return None
        year, month = rng.choice(options)
        region = spec["region"]
        used.append((region, year * 12 + month))
        if spec["scope"]:
            reserved |= set(scope_cells(spec["scope"], region, year, month))
        out.append({**spec, "month": _month(year, month)})
    return out


def plan_events(
    *, split: str, seed: int, documented: int, unrecorded: int, no_change: int, localization: int,
    prior: Mapping | None = None, scopes: Sequence[str] = SCOPES,
) -> dict:
    """Event slots and reserved ids; no-change slots come after the render.

    ``prior`` is a plan already in the same table (dev under test): its events
    keep their distance and its localization scopes stay free of new events.
    """
    n = documented + unrecorded
    if split not in ("dev", "test") or min(documented, unrecorded, no_change) < 0 or not 0 <= localization <= n:
        raise ValueError("split is dev or test; counts are non-negative and localization is among the events")
    rng = random.Random(f"{split}:{seed}")
    occupied: list[Cell] = []
    reserved: set[Cell] = set()
    for e in (prior or {}).get("events", []):
        occupied.append((e["region"], e["month"]))
        if e["scope"]:
            reserved |= {tuple(c) for c in scope_cells(e["scope"], e["region"], *map(int, e["month"].split("-")))}

    numbers = list(range(1, n + no_change + 1))
    rng.shuffle(numbers)
    ids = [f"eb2-{split}-{i:03d}" for i in numbers]
    types = ["documented"] * documented + ["unrecorded"] * unrecorded
    rng.shuffle(types)
    specs = []
    scope_list = _shuffled_split(rng, localization, scopes) + [None] * (n - localization)
    rng.shuffle(scope_list)
    for i, (kind, metric, direction, region) in enumerate(zip(
            types, _metrics(rng, n), _shuffled_split(rng, n, ("up", "down")), _shuffled_split(rng, n, REGIONS))):
        low, high = MAGNITUDE[metric]
        specs.append({"id": ids[i], "type": kind, "metric": metric, "direction": direction, "region": region,
                      "magnitude": round(rng.uniform(low, high), 3), "scope": scope_list[i]})
    # Localization first: an empty scope is the hardest thing to find.
    specs.sort(key=lambda s: (s["scope"] is None, s["scope"] != "quarter_all_regions", s["id"]))
    for _ in range(200):
        events = _place(rng, specs, occupied, reserved)
        if events is not None:
            break
    else:
        raise ValueError("the events do not fit")
    return {
        "split": split, "seed": seed,
        "counts": {"documented": documented, "unrecorded": unrecorded, "no_change": no_change,
                   "localization": localization},
        "unruled_choices": {"directions": "even", "regions": "even", "no_change_metric_units_share": UNITS_SHARE,
                            "no_change_months": 1, "localization_scopes": list(scopes)},
        "events": sorted(events, key=lambda e: e["id"]),
        "no_change_ids": sorted(ids[n:]),
    }


def renderer_events(events: Sequence[Mapping]) -> list[dict]:
    out = []
    for e in events:
        year, month = map(int, e["month"].split("-"))
        out.append({"event_id": e["id"], "valid_from": f"{e['month']}-01",
                    "valid_to": f"{e['month']}-{calendar.monthrange(year, month)[1]}",
                    "data_signal": {"metric": e["metric"], "segment": {"region": e["region"]},
                                    "direction": e["direction"], "magnitude": e["magnitude"], "shape": "step"}})
    return out


def window_readings(tables: Mapping, metric: str, region: str, month: str) -> dict:
    year = int(month[:4])
    return m.window_deviations(tables, metric, region=region, months=[month],
                               years=[y for y in YEARS if y != year], trim_share=slot_plan.TRIM_SHARE)


def cell_statistics(tables: Mapping) -> dict:
    return {(table, metric, stat): m.cell_values(
                tables[table]["region"], tables[table]["month"], tables[table][metric], stat,
                trim_share=slot_plan.TRIM_SHARE if stat == "trimmed_mean" else None)
            for table in AGREEMENT for metric in MAGNITUDE for stat in AGREEMENT[table]}


def localization_check(cells: Mapping, event: Mapping) -> dict:
    """Observation gate on both tables and position/direction agreement in the scope."""
    target = (event["region"], event["month"])
    scope = scope_cells(event["scope"], event["region"], *map(int, event["month"].split("-")))
    sign = 1 if event["direction"] == "up" else -1
    gate, agree, ratio, dev = True, True, {}, {}
    for table, stats in AGREEMENT.items():
        for stat in stats:
            values = cells[(table, event["metric"], stat)]
            view = {c: m.deviation(values, c, years=[y for y in YEARS if y != int(c[1][:4])], combine="mean")
                    for c in scope}
            agree &= m.rank(view)[0] == target and sign * view[target] > 0
            if stat == "trimmed_mean":
                gate &= m.passes_observation_gate(view, target, tau=TAU[event["metric"]], lam=LEAD)
                ratio[table], dev[table] = m.lead_ratio(view, target), view[target]
    return {"passes": bool(gate and agree), "gate": bool(gate), "agreement": bool(agree),
            "lead_ratio": ratio, "deviation": dev}


def check_events(tables: Mapping, events: Sequence[Mapping]) -> dict:
    """Every event under the six readings; localization events also in their scope."""
    cells = cell_statistics(tables)
    revenue = tables["clean"]["revenue"]
    q1, q3 = np.nanquantile(revenue, [0.25, 0.75])
    bound = q3 + 1.5 * (q3 - q1)
    out = {}
    for e in events:
        devs = window_readings(tables, e["metric"], e["region"], e["month"])
        sign = 1 if e["direction"] == "up" else -1
        result = {"change": bool(m.shows_change(devs, tau=TAU[e["metric"]], sign=sign)),
                  "weakest": float(min(sign * v for v in devs.values()))}
        rows = (tables["clean"]["region"] == e["region"]) & (tables["clean"]["month"] == e["month"])
        result["share_above_iqr_bound"] = float(np.mean(revenue[rows] > bound))
        if e["scope"]:
            result["localization"] = localization_check(cells, e)
        out[e["id"]] = result
    return out


def no_change_candidates(tables: Mapping, events: Sequence[Mapping]) -> dict[str, list]:
    """Single-month windows free of events that pass at ``THETA``, per metric."""
    taken = {(e["region"], e["month"]) for e in events}
    windows = [w for w in slot_plan.candidate_windows([1]) if not w.cells() & taken]
    return {metric: slot_plan.usable(slot_plan.deviations_by_window(tables, metric, windows), theta=THETA)
            for metric in MAGNITUDE}


def pick_no_change(
    candidates: Mapping[str, list], ids: Sequence[str], *, seed: int, taken: set = frozenset()
) -> list[dict]:
    rng = random.Random(f"no-change:{seed}:{ids[0] if ids else ''}")
    used, out = set(taken), []
    for slot_id, metric in zip(ids, _metrics(rng, len(ids))):
        (window,) = slot_plan.pick_slots(candidates[metric], 1, seed=rng.randrange(2**32), taken=used)
        used |= window.cells()
        out.append({"id": slot_id, "type": "no_change", "metric": metric, "region": window.region,
                    "month": window.months[0]})
    return out


def failures(checks: Mapping) -> dict:
    return {
        "change": sorted(i for i, r in checks.items() if not r["change"]),
        "localization": sorted(i for i, r in checks.items() if "localization" in r and not r["localization"]["passes"]),
        "iqr_share_over_10pct": sorted(i for i, r in checks.items() if r["share_above_iqr_bound"] > 0.10),
    }


def main() -> int:
    import counterfactual
    import measure_thresholds
    import render_base

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", required=True, choices=["dev", "test"])
    for name in ("seed", "documented", "unrecorded", "no-change", "localization"):
        ap.add_argument(f"--{name}", required=True, type=int)
    ap.add_argument("--prior", type=Path, help="plan.json of the events already in this table")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    render_base.refuse_sealed_path(args.out, label="--out")
    if args.prior:
        render_base.refuse_sealed_path(args.prior, label="--prior")
    prior = json.loads(args.prior.read_text(encoding="utf-8")) if args.prior else None
    plan = plan_events(split=args.split, seed=args.seed, documented=args.documented, unrecorded=args.unrecorded,
                       no_change=args.no_change, localization=args.localization, prior=prior)
    earlier = prior["events"] if prior else []
    events = earlier + plan["events"]
    report = counterfactual.render_counterfactuals(args.out, renderer_events(events))
    tables = {"clean": measure_thresholds.load(args.out / "sales_data_clean.csv"),
              "dirty": measure_thresholds.load(args.out / "sales_data.csv")}
    checks = check_events(tables, events)
    candidates = no_change_candidates(tables, events)
    prior_slots = prior.get("no_change", []) if prior else []
    plan["no_change"] = pick_no_change(candidates, plan["no_change_ids"], seed=args.seed,
                                       taken={(s["region"], s["month"]) for s in prior_slots})
    # Slots planned before the table grew are checked again on this table.
    ok = {metric: {(w.region, w.months[0]) for w in found} for metric, found in candidates.items()}
    summary = {
        **failures(checks),
        "prior_no_change_now_failing": sorted(
            s["id"] for s in prior_slots if (s["region"], s["month"]) not in ok[s["metric"]]),
        "no_change_candidates": {metric: len(found) for metric, found in candidates.items()},
        "additivity_residual": report["additivity_residual"],
    }
    for name, value in (("plan.json", plan), ("checks.json", {"summary": summary, "events": checks})):
        (args.out / name).write_text(json.dumps(value, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
