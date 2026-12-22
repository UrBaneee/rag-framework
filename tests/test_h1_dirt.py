"""The dirt injector and the reference calculation, on a small invented table with invented shares."""

from __future__ import annotations

import datetime as dt
import importlib.util
import sys
from pathlib import Path

import pytest

_DIR = Path(__file__).resolve().parents[1] / "eval" / "fixtures" / "h1_dirt"


def _load(name):
    spec = importlib.util.spec_from_file_location(f"h1_dirt_{name}", _DIR / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


inject, measure = _load("inject"), _load("measure")

SPEC = {"seed": 7, "shares": {k: 0.1 for k in inject.KINDS}, "separator_among_outliers": 0.5,
        "outlier_min_unit_value": 16, "placeholders": ["N/A", "-"], "number_forms": ["${}", "{} USD"],
        "date_forms": ["%d %b %Y", "%m/%d/%Y"]}


def _clean():
    rows = []
    for i in range(400):
        units = 1 + i % 25
        rows.append({"date": (dt.date(2022, 1, 1) + dt.timedelta(days=i)).isoformat(),
                     "region": ["North", "South"][i % 2], "product": ["Widget A", "Service Pack"][i % 3 % 2],
                     "channel": "Online", "revenue": str(round(units * 45 + i % 7 / 10, 2)),
                     "units": str(units), "rep_id": "1001"})
    return rows + [dict(rows[0], revenue="47.0")]  # two rows that differ only in the amount


def test_the_same_spec_gives_the_same_dirt():
    assert inject.pick(_clean(), SPEC) == inject.pick(_clean(), SPEC)
    assert inject.pick(_clean(), SPEC) != inject.pick(_clean(), {**SPEC, "seed": 8})


def test_every_entry_keeps_one_recoverable_truth():
    clean = _clean()
    entries = inject.pick(clean, SPEC)
    for e in entries:
        if e["kind"] == "duplicate":
            continue
        row = clean[e["row"]]
        assert e["clean"] == row[e["column"]] and e["dirty"] != e["clean"]
        if e["kind"] in ("blank", "placeholder"):
            assert e["row"] not in (0, len(clean) - 1)
        if e["kind"] == "outlier":
            assert float(e["dirty"]) / int(row["units"]) > 160
        if e["kind"] == "date_format" and e["dirty"][2] == "/":
            assert int(e["dirty"][3:5]) > 12
        if e["kind"] in ("case", "spaces"):
            assert " ".join(e["dirty"].split()).lower() == e["clean"].lower()
    plain = [(e["row"], e["column"]) for e in entries if e["column"] and not e.get("needs")]
    assert len(plain) == len(set(plain))


def test_copies_are_exact_and_single_kinds_replay_alone():
    clean = _clean()
    entries = inject.pick(clean, SPEC)
    dirty = inject.replay(clean, entries)
    copied = [e["row"] for e in entries if e["kind"] == "duplicate"]
    assert dirty[len(clean):] == [dirty[i] for i in copied]
    only = inject.replay(clean, entries, ("number_text",))
    changed = {i for i, (a, b) in enumerate(zip(only, clean)) if a != b}
    assert changed == {e["row"] for e in entries if e["kind"] == "number_text" and not e.get("needs")}
    assert inject.replay(clean, entries, ()) == clean


def test_the_careful_and_best_treatments_give_the_clean_table_back():
    pytest.importorskip("pandas")
    measure._NAMES.update(region=["North", "South"], product=["Widget A", "Service Pack"], channel=["Online"])
    clean = _clean()
    entries = inject.pick(clean, SPEC)
    want = measure.prepare(clean, "nothing")
    text_only = ("case", "spaces", "date_format", "number_text", "duplicate")
    got = measure.prepare(inject.replay(clean, entries, text_only), "careful")
    assert got.equals(want)
    got = measure.prepare(inject.replay(clean, entries, ("outlier", "number_text", "duplicate")), "best")
    assert got.equals(want)


def test_a_value_is_wrong_as_v1_scores_it():
    assert measure.matches(1000.0, 1009.0, strict=False) and not measure.matches(1000.0, 1011.0, strict=False)
    assert not measure.matches(1000.0, 1000.01, strict=True)
