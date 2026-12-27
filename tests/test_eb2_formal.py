"""The formal event set (V2 handoff 2.7 #126, appendix SS.28): forms, terms,
writer slot data, the whole-corpus check and the truth. Development seeds only."""

from __future__ import annotations

import datetime as dt
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

import pytest

_EB2 = Path(__file__).resolve().parents[1] / "eval" / "fixtures" / "eventbench2"
for _p in (str(_EB2), str(_EB2 / "writing")):
    sys.path.insert(0, _p)
import check_corpus as cc  # noqa: E402
import dev_questions as dq  # noqa: E402
import event_slots as es  # noqa: E402
import formal_questions as fq  # noqa: E402
import formal_terms as ft  # noqa: E402


def _plan(seed, attempt=1):
    """A test plan without the render: "no change" slots from any free month."""
    out = es.plan_events(split="test", seed=seed, attempt=attempt, **es.COUNTS["test"])
    taken = {(e["region"], e["month"]) for e in out["events"]}
    free = [w for w in es.slot_plan.candidate_windows([1]) if (w.region, w.months[0]) not in taken]
    out["no_change"] = es.pick_no_change({"revenue": free, "units": free}, out["no_change_ids"], seed=seed)
    return out


@pytest.fixture(scope="module")
def plan():
    return _plan(3)


@pytest.fixture(scope="module")
def writer(plan):
    return fq.slot_data(plan)


@pytest.mark.parametrize("seed", range(1, 21))
def test_every_event_gets_its_form_by_seed(seed):
    plan = es.plan_events(split="test", seed=seed, **es.COUNTS["test"])
    events = plan["events"]
    assert Counter(e["form"] for e in events) == {"chain_applied": 18, "chain_not_applied": 18, "indirect": 17}
    assert all(e["type"] == es.FORM_TYPE[e["form"]] for e in events)
    located = [e for e in events if e["scope"]]
    assert Counter(e["form"] for e in located) == {"chain_applied": 7, "chain_not_applied": 7, "indirect": 6}
    by_scope = Counter((e["scope"], e["form"]) for e in located)
    for scope in es.SCOPES:
        assert by_scope[scope, "indirect"] == 3
        assert sorted(by_scope[scope, f] for f in ("chain_applied", "chain_not_applied")) == [3, 4]
    for e in events:
        if e["form"] == "indirect":
            assert ft.term(plan["terms"], e["region"], e["month"])
        else:
            assert e["month"] > "2017-01"
    assert es.plan_events(split="test", seed=seed, **es.COUNTS["test"]) == plan


def test_the_development_plan_has_no_forms_or_terms():
    plan = es.plan_events(split="dev", seed=1, **es.COUNTS["dev"])
    assert "terms" not in plan and not any("form" in e for e in plan["events"])


def test_the_terms_are_not_the_development_ones_and_translate_one_way():
    months = [f"{y}-{m:02d}" for y in cc.YEARS for m in range(1, 13)]
    for seed in range(200):
        terms = ft.make_terms(seed)
        old, new = terms["groups"]["old"], terms["groups"]["new"]
        assert sorted(old) == sorted(new) == sorted(ft.REGIONS)
        for edition, dev in zip((old, new), ft.DEV_GROUPS):
            assert all(a != b for a, b in zip(edition, dev))
        assert all(a != b for a, b in zip(old, new))
        cal = terms["calendar"]
        assert cal["old_first_month"] != ft.DEV_OLD_START and cal["new_first_month"] != ft.DEV_NEW_START
        found = [(t["group"], t["year"], t["period"]) for r in ft.REGIONS for m in months
                 if (t := ft.term(terms, r, m))]
        assert len(found) == len(set(found))
        gap = sum(ft.term(terms, "East", m) is None for m in months)
        assert 1 <= gap <= 7


def test_the_development_scheme_is_the_one_dev_hard3_wrote():
    dev = {"groups": {"old": list(ft.DEV_GROUPS[0]), "new": list(ft.DEV_GROUPS[1]), "new_from": "2022-01"},
           "calendar": {"old_first_month": ft.DEV_OLD_START, "new_first_month": ft.DEV_NEW_START}}
    rows = json.loads((_EB2 / "dev_hard3" / "slot_data.json").read_text(encoding="utf-8"))
    for row in rows:
        if "indirect" in row:
            got = ft.term(dev, row["region"], row["month"])
            assert got == {k: row["indirect"][k] for k in ("group", "year", "period")}


@pytest.mark.parametrize("seed", range(1, 41))
def test_writer_slot_data(seed):
    plan = _plan(seed)
    data = fq.slot_data(plan)
    rows = data["slots"]
    assert data == fq.slot_data(plan) and len(rows) == 80
    assert not re.search(r"eb2-|magnitude|scope|form\"|chain_applied|no_change", json.dumps(data))
    cells = {(r["region"], r["month"]) for r in rows}
    applied = [r for r in rows if r["class"] == "documented" and "chains" in r]
    not_applied = [r for r in rows if r["class"] == "unexplained" and "chains" in r]
    indirect = [r for r in rows if "indirect" in r]
    assert (len(applied), len(not_applied), len(indirect)) == (18, 18, 17)
    for group in (applied, not_applied):
        voids = [next(c for c in r["chains"] if not c.get("real")) for r in group]
        assert Counter(c["ending"] for c in voids) == {e: 6 for e in fq.ENDINGS}
        for r, c in zip(group, voids):
            assert c["final"] == "not_in_force" and c.get("measure") and c.get("direction")
            assert ("to_month" in c) == (c["ending"] == "moved")
            if "to_month" in c:
                assert r["month"] < c["to_month"] <= "2024-12" and (r["region"], c["to_month"]) not in cells
    assert all([c.get("real", False) for c in r["chains"]] == [True, False] for r in applied)
    at = {tuple(t.values()): (region, month) for region in ft.REGIONS for y in cc.YEARS for m in range(1, 13)
          for month in [f"{y}-{m:02d}"] if (t := ft.term(plan["terms"], region, month))}
    for r in indirect:
        own = tuple(r["indirect"][k] for k in ("group", "year", "period"))
        assert at[own] == (r["region"], r["month"])
        looks = [tuple(t.values()) for t in r["indirect"]["look_alikes"]]
        assert len(set(looks)) == 2 and own not in looks
        for t in looks:
            assert at[t] not in cells and sum(a == b for a, b in zip(t, own)) == 2


# -- a made-up writer for the whole formal corpus ----------------------------

def _words(rng, lead=""):
    words = ["".join(rng.choice("bcdfglmnprstv") + rng.choice("aeiou") for _ in range(2)) for _ in range(130)]
    return f"{lead} {' '.join(words)}"


def _day(month, day):
    return f"{day} {dt.date.fromisoformat(month + '-01'):%B %Y}"


def _drafts(data):
    rng = random.Random(1)
    rows, reference = data["slots"], data["reference"]
    cells = {(s["region"], s["month"]) for s in rows}
    months = [f"{y}-{m:02d}" for y in cc.YEARS for m in range(1, 13)]
    at = {}
    plan_terms = []  # (group, year, period) -> a cell, from the reference tables
    change = int(reference["directories"][1]["in_force_from"].split()[-1])
    names = iter(f"{a}{b}{c}o Rule" for a in "QVZ" for b in "aeiou" for c in "bcdfglmnprstv")
    docs, causes = [], {}

    def add(role, slot, regions, window, text, **more):
        docs.append({"role": role, "slot": slot, "regions": regions, "time_window": window, "text": text} | more)

    def plain(role, ref, region, month):
        add(role, ref, [region], cc.month_window(month),
            _words(rng, f"Note for the {region} region, {dt.date.fromisoformat(month + '-01'):%B %Y}."))

    def terms_of(t):
        """The cell the made-up writer reads from the reference tables."""
        directory = reference["directories"]
        for region in cc.REGIONS:
            for month in months:
                y, m = int(month[:4]), int(month[5:])
                for i, cal in enumerate(reference["calendars"]):
                    first = list(cc._MONTH_NAMES).index(cal["periods"]["1"]) + 1
                    named = y + (m >= first) if i == 0 else y - (m < first)
                    if (i == 0) != (2017 <= named <= 2020) or named != t["year"]:
                        continue
                    if cal["periods"][str(t["period"])] != cc._MONTH_NAMES[m - 1]:
                        continue
                    groups = directory[y >= change]["supply_groups"]
                    if groups[str(t["group"])] == region:
                        return region, month
        raise AssertionError(t)

    for s in rows:
        ref, region, month = s["ref"], s["region"], s["month"]
        previous = months[months.index(month) - 1] if month != months[0] else None
        matter = 2
        for chain in s.get("chains", []):
            name, real = next(names), bool(chain.get("real"))
            if real:
                matter = 1
                add("evidence", ref, [region], cc.month_window(month),
                    _words(rng, f"{name} for the {region} region, {_day(month, 1).split(' ', 1)[1]}."))
            for step, day in zip((2, 3) if real else (1, 2, 3), (5, 10, 15)):
                to = chain.get("to_month") if step == 3 else None
                lead = f"{_day(previous, day)}. {name}, {region}, {_day(month, 1)[2:]}."
                if to:
                    lead += f" Moved to {_day(to, 1)[2:]}."
                add("chain", ref, [region], {"start": previous + "-01", "end": cc.month_window(to or month)["end"]},
                    _words(rng, lead), name=name, step=step, real=real)
        if "indirect" in s:
            own = s["indirect"]
            for role, t in [("indirect", own)] + [("look_alike", x) for x in own["look_alikes"]]:
                name = next(names)
                there = (region, month) if role == "indirect" else terms_of(t)
                add(role, ref, None, None, _words(
                    rng, f"{name} for supply group {t['group']}, trading year {t['year']}, period {t['period']}."),
                    name=name, terms={k: t[k] for k in ("group", "year", "period")}
                    | {"region": there[0], "month": there[1]})
        if s["class"] == "documented":
            causes[ref] = "A temporary named ordering programme applied to records."
        for _ in range(matter):
            plain("other_matter", ref, region, month)
        plain("other_time", ref, region, next(m for m in months if (region, m) not in cells))
        plain("other_region", ref, next(r for r in cc.REGIONS if (r, month) not in cells), month)

    for i, directory in enumerate(reference["directories"]):
        until = f" to {directory['in_force_to']}" if directory["in_force_to"] else ""
        lines = "".join(f"\nsupply group {n}: {reference['depots'][r]} depot, {r} region"
                        for n, r in directory["supply_groups"].items())
        add("reference", None, None, None,
            _words(rng, f"In force from {directory['in_force_from']}{until}.{lines}\n\n"))
    for i, cal in enumerate(reference["calendars"]):
        gap = reference["no_period"]
        note = f"None from {gap['from']} to {gap['to']}." if i else ""
        lines = "".join(f"\nperiod {n}: {m}" for n, m in cal["periods"].items())
        add("reference", None, None, None, _words(rng, f"For {cal['trading_years']}. {note}{lines}\n\n"))

    free = [(r, m) for m in months for r in cc.REGIONS if (r, m) not in cells]
    for region, month in [cell for cell in free[:60] for _ in range(2)]:
        add("background", None, [region], cc.month_window(month), _words(rng))
    for y in cc.YEARS:
        add("background", None, None, {"start": f"{y}-01-01", "end": f"{y}-12-31"}, _words(rng))
    for _ in range(28):
        add("background", None, None, None, _words(rng))
    for i in range(44):
        add("background", None, [cc.REGIONS[i % 5]], {"start": "2019-01-01", "end": "2019-03-31"}, _words(rng))
    for role, need in cc.MIN_WITH_WORD.items():
        for d in [d for d in docs if d["role"] == role][:need]:
            d["text"] += " Orders, an item, prices, the channel and customers."
    return [{"file": f"d{i}.txt", **d} for i, d in enumerate(docs)], causes


@pytest.fixture(scope="module")
def drafts(writer):
    return _drafts(writer)


def _write(folder, docs, causes):
    folder.mkdir()
    for d in docs:
        (folder / d["file"]).write_text(d["text"], encoding="ascii")
    (folder / "manifest.jsonl").write_text(
        "".join(json.dumps({k: v for k, v in d.items() if k != "text"}) + "\n" for d in docs))
    (folder / "causes.json").write_text(json.dumps(causes))


_LEAKS = re.compile(rf"\b(s\d\d|doc_\d+|eb2-\S+|{'|'.join(cc.REGIONS + cc._MONTH_NAMES)})\b|\d{{4}}-\d\d| Rule")


def test_a_whole_formal_corpus_from_drafts_to_truth(plan, writer, drafts, tmp_path, capsys):
    docs, causes = drafts
    low, high = (sum(x[i] for x in fq.writing_load(writer).values()) for i in (0, 1))
    assert low <= len(docs) <= high
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    q = ["--plan", str(tmp_path / "plan.json"), "--out", str(tmp_path / "set")]
    assert fq.main(q) == 0
    slots = str(tmp_path / "set" / "slot_data.json")
    _write(tmp_path / "drafts", docs, causes)
    out = str(tmp_path / "corpus")
    assert cc.main(["--drafts", str(tmp_path / "drafts"), "--slots", slots, "--out", out,
                    "--pool", str(_EB2 / "dev"), "--id-seed", "1", "--redact"]) == 0
    assert cc.main(["--built", out, "--slots", slots, "--redact"]) == 0
    capsys.readouterr()
    assert fq.main(q + ["--written", out]) == 0
    printed = capsys.readouterr().out
    assert "questions: 100 (attribution 80, localization 20)" in printed and not _LEAKS.search(printed)

    truth = [json.loads(x) for x in (tmp_path / "set" / "truth.jsonl").read_text().splitlines()]
    specs = [json.loads(x) for x in (tmp_path / "set" / "question_specs.jsonl").read_text().splitlines()]
    assert [s["spec_id"] for s in specs] == [t["spec_id"] for t in truth] and len(truth) == 100
    asked = {kind: [t for s, t in zip(specs, truth) if s["kind"] == kind] for kind in ("attribution", "localization")}
    assert Counter(t["form"] for t in asked["attribution"]) == {
        "chain_applied": 18, "chain_not_applied": 18, "indirect": 17, "no_change": 27}
    assert Counter(t["form"] for t in asked["localization"]) == {
        "chain_applied": 7, "chain_not_applied": 7, "indirect": 6}
    attribution = {t["event_id"]: t for t in asked["attribution"]}
    for t in asked["localization"]:
        assert {**t, "spec_id": ""} == {**attribution[t["event_id"]], "spec_id": ""}
    pool = sum(json.loads(x)["role"] == "background" for x in (_EB2 / "dev" / "roles.jsonl").read_text().splitlines())
    roles = [json.loads(x) for x in (tmp_path / "corpus" / "roles.jsonl").read_text().splitlines()]
    assert len(roles) == len(docs) + pool
    role_of = {r["doc_id"]: r for r in roles}
    slot_of = {s["id"]: ref for ref, s in dq.refs(plan).items()}
    for t in truth:
        proof = Counter(role_of[d["doc_id"]]["role"] for d in t["evidence_docs"])
        assert proof == {"chain_applied": {"evidence": 1, "chain": 2}, "indirect": {"indirect": 1}}.get(t["form"], {})
        assert all(role_of[d["doc_id"]].get("real", True) for d in t["evidence_docs"])
        assert ("cause" in t) == (t["class"] == "documented") == bool(proof)
        assert {role_of[d["doc_id"]]["role"] for d in t["distractor_docs"]} == set(dq.DISTRACTOR_ROLES)
        # every link of the arrangement that did not apply, but the last one
        void = {d["doc_id"] for d in t["void_docs"]}
        chain = sorted((r for r in roles if r["role"] == "chain" and not r["real"]
                        and r["slot"] == slot_of[t["event_id"]]), key=lambda r: r["step"])
        assert bool(chain) == t["form"].startswith("chain_")
        assert void == {r["doc_id"] for r in chain[:-1]} and len(void) == (2 if chain else 0)
        assert all(d["source_file"] == d["doc_id"] + ".txt" for d in t["void_docs"])
        assert not void & {d["doc_id"] for d in t["evidence_docs"] + t["distractor_docs"]}


def _damage(docs, damage):
    docs = [dict(d) for d in docs]
    links = [d for d in docs if d["role"] == "chain"]
    moved = next(d for d in links if d["time_window"]["end"][:7] > _cell_month(d, docs))
    if damage == "reserved":
        links[0]["text"] += " Otter Twofold"
    elif damage == "moved":
        moved["time_window"] = {**moved["time_window"], "end": cc.month_window(moved["time_window"]["start"][:7])["end"]}
    elif damage == "table":
        d = next(d for d in docs if d["role"] == "reference" and "period 1:" in d["text"])
        d["text"] = d["text"].replace("period 1: ", "period 13: ")
    elif damage == "look":
        a = next(d for d in docs if d["role"] == "look_alike")
        a["terms"] = {**a["terms"], "period": a["terms"]["period"] % 12 + 1}
        a["text"] = re.sub(r"period \d+", f"period {a['terms']['period']}", a["text"])
    elif damage == "evidence":
        first = next(d for d in docs if d["role"] == "evidence")
        docs.append({**first, "file": "again.txt", "text": first["text"] + " once more"})
    elif damage == "other_depot":
        links[0]["text"] += " Collect it from the Quarry Lane depot."
    elif damage == "wrong_region":
        links[0]["text"] += " Ask Hallerton depot, South region."
    elif damage == "directory_depot":
        d = next(d for d in docs if d["role"] == "reference" and "Brackwater depot" in d["text"])
        d["text"] = d["text"].replace("Brackwater depot", "Tolliver depot")
    elif damage in ("indirect_depot", "look_depot"):
        role = "indirect" if damage == "indirect_depot" else "look_alike"
        next(d for d in docs if d["role"] == role)["text"] += " Ring Marl Bend."
    return docs


def _cell_month(link, docs):
    return next(d for d in docs if d["slot"] == link["slot"] and d["role"] == "other_matter"
                )["time_window"]["start"][:7]


@pytest.mark.parametrize("damage,expected", [
    ("reserved", "a name of the development documents"), ("moved", "a moved arrangement"),
    ("table", "reference table"), ("look", "the slot data lists"), ("evidence", "exactly one evidence"),
    ("other_depot", "not one of the company's depot names"), ("wrong_region", "is the depot of the North region"),
    ("directory_depot", "reference table"), ("indirect_depot", "names no depot"), ("look_depot", "names no depot"),
])
def test_formal_violations(writer, drafts, damage, expected):
    docs, causes = drafts
    rows, reference = writer["slots"], writer["reference"]
    assert cc.check(docs, causes, rows, reference=reference) == []
    problems = cc.check(_damage(docs, damage), causes, rows, reference=reference)
    assert any(expected in p for p in problems), problems


def test_a_redacted_failure_says_only_how_many(writer, drafts, tmp_path, capsys):
    docs, causes = drafts
    _write(tmp_path / "drafts", _damage(docs, "moved"), causes)
    (tmp_path / "slots.json").write_text(json.dumps(writer))
    args = ["--drafts", str(tmp_path / "drafts"), "--slots", str(tmp_path / "slots.json"),
            "--out", str(tmp_path / "out"), "--redact"]
    assert cc.main(args) == 1
    printed = capsys.readouterr().out
    assert re.fullmatch(r"failed: \d+ problems; nothing written\n", printed) and not (tmp_path / "out").exists()
    (tmp_path / "drafts" / "manifest.jsonl").write_text("not json: s01 East\n")
    assert cc.main(args) == 1
    assert capsys.readouterr().out == "failed: could not run (JSONDecodeError)\n"


def test_void_documents_go_by_step_not_by_listing_order():
    def link(doc_id, step, real):
        return {"doc_id": doc_id, "role": "chain", "step": step, "real": real}

    links = [link("doc_0004", 4, False), link("doc_0009", 1, False), link("doc_0001", 3, False),
             link("doc_0002", 2, False), link("doc_0003", 2, True), {"doc_id": "doc_0005", "role": "look_alike"},
             {"doc_id": "doc_0006", "role": "evidence"}]
    assert fq.void_documents(links) == ["doc_0001", "doc_0002", "doc_0009"]
    assert fq.void_documents(links[4:]) == []


def test_the_depot_names_are_company_facts_and_programme_names_stay_refused(writer, drafts):
    assert writer["reference"]["depots"] == cc.DEPOTS
    docs, causes = drafts
    docs = [dict(d) for d in docs]
    link = next(d for d in docs if d["role"] == "chain")
    link["text"] += (" The Hallerton depot and the Dunmore Junction depot, Central region. The North depot."
                     " The East region's depot at Brackwater. Hallerton office for the North region.")
    assert cc.check(docs, causes, writer["slots"], reference=writer["reference"]) == []
    assert not re.search("|".join(cc.DEPOTS.values()), "|".join(cc.RESERVED_NAMES))
    assert {"Magnolia Minimum", "Kestrel"} <= set(cc.RESERVED_NAMES)


def test_the_public_background_agrees_with_the_formal_tables():
    """No supply group or trading period scheme of its own, and each depot where the table puts it."""
    pool = [d for d in cc.read_base(_EB2 / "dev")[0] if d["role"] == "background"]
    assert not any(re.search(r"(?i)supply group|trading (year|period|calendar)", d["text"]) for d in pool)
    assert not any(cc._depot_problem(d["text"]) for d in pool)
    for region, town in cc.DEPOTS.items():
        with_town = [d for d in pool if town in d["text"]]
        found = Counter(r for d in with_town for r in cc.REGIONS if re.search(rf"\b{r}\b", d["text"]))
        assert found.most_common(1)[0][0] == region


def test_a_text_copied_from_the_development_set_is_found():
    text = next(iter(sorted((_EB2 / "dev_hard3" / "corpus").glob("*.txt")))).read_text(encoding="utf-8")
    assert fq.copied([{"role": "other_matter", "text": text + " x"}]) == 1
    assert fq.copied([{"role": "other_matter", "text": _words(random.Random(2))}]) == 0
