"""The formal event set (V2 handoff 2.7 #126, appendix SS.28): forms, terms,
writer slot data, the whole-corpus check and the truth. Development seeds only."""

from __future__ import annotations

import datetime as dt
import json
import random
import re
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

_EB2 = Path(__file__).resolve().parents[1] / "eval" / "fixtures" / "eventbench2"
for _p in (str(_EB2), str(_EB2 / "writing")):
    sys.path.insert(0, _p)
import check_corpus as cc  # noqa: E402
import review_check as rc  # noqa: E402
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
    names = iter(f"{a}{b}{c}{d}o Rule" for a in "QVZ" for b in "aeiou" for c in "bcdfglmnprstv" for d in "aeiu")
    barred = set(cells)  # where no other_time or other_region may be
    for s in rows:
        barred |= {(s["region"], c["to_month"]) for c in s.get("chains", []) if "to_month" in c}
        barred |= {cc.resolve(reference, **t) for t in s.get("indirect", {}).get("look_alikes", [])}
    docs, causes = [], {}
    batch_of = {ref: b["batch"] for b in data["batches"] for ref in b["slots"]}
    matter_words = {}

    def add(role, slot, regions, window, text, **more):
        docs.append({"role": role, "slot": slot, "regions": regions, "time_window": window, "text": text} | more)

    def plain(role, ref, region, month):
        more = {"name": next(names)} if role != "other_matter" else {}
        add(role, ref, [region], cc.month_window(month), _words(
            rng, f"{more.get('name', 'Note')} for the {region} region, "
                 f"{dt.date.fromisoformat(month + '-01'):%B %Y}."), **more)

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
        for chain in s.get("chains", []):
            name, real = next(names), bool(chain.get("real"))
            if real:
                add("evidence", ref, [region], cc.month_window(month),
                    _words(rng, f"{_day(previous, 1)}. {name} for the {region} region, {_day(month, 1)[2:]}."),
                    name=name)
            steps = range(2 if real else 1, (2 if real else 1) + chain["links"])
            for step, day in zip(steps, (5, 10, 15, 20)):
                to = chain.get("to_month") if step == steps[-1] else None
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
        for _ in range(s["documents"]["other_matter"]):
            plain("other_matter", ref, region, month)
        plain("other_time", ref, region, next(m for m in months if (region, m) not in barred))
        plain("other_region", ref, next(r for r in cc.REGIONS if (r, month) not in barred), month)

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

    for batch in data["batches"]:
        for e in batch["background"]:
            add("background", None, e["regions"], e["time_window"],
                _words(rng) + " " + " ".join(e["words"]), file=f"{e['id']}.txt")
        mine = [d for d in docs if d["role"] == "other_matter" and batch_of[d["slot"]] == batch["batch"]]
        if mine:
            mine[0]["text"] += " Orders, an item, prices, the channel and customers."
    return [{"file": f"d{i}.txt"} | d for i, d in enumerate(docs)], causes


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
        links = Counter(bool(r["real"]) for r in roles if r["role"] == "chain" and r["slot"] == slot_of[t["event_id"]])
        assert proof == {"chain_applied": {"evidence": 1, "chain": links[True]},
                         "indirect": {"indirect": 1}}.get(t["form"], {})
        assert all(role_of[d["doc_id"]].get("real", True) for d in t["evidence_docs"])
        assert ("cause" in t) == (t["class"] == "documented") == bool(proof)
        assert {role_of[d["doc_id"]]["role"] for d in t["distractor_docs"]} == set(dq.DISTRACTOR_ROLES)
        # every link of the arrangement that did not apply, but the last one
        void = {d["doc_id"] for d in t["void_docs"]}
        chain = sorted((r for r in roles if r["role"] == "chain" and not r["real"]
                        and r["slot"] == slot_of[t["event_id"]]), key=lambda r: r["step"])
        assert bool(chain) == t["form"].startswith("chain_")
        assert void == {r["doc_id"] for r in chain[:-1]} and len(void) == (len(chain) - 1 if chain else 0)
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


# -- batches, a trial of a few slots, and the two directories -----------------

_TRIAL = ["s19", "s24", "s61", "s62", "s74"]


def test_the_full_set_is_allotted_and_batched(writer):
    rows, plan_ = writer["slots"], writer["batches"]
    by_ref = {r["ref"]: r for r in rows}
    assert sorted(ref for b in plan_ for ref in b["slots"]) == sorted(by_ref)
    assert [b["batch"] for b in plan_] == list(range(1, len(plan_) + 1))
    assert [b["reference"] for b in plan_] == [4] + [0] * (len(plan_) - 1)
    for b in plan_:
        size = b["reference"] + len(b["background"]) + sum(
            sum(by_ref[r]["documents"].values()) + sum(c["links"] for c in by_ref[r].get("chains", []))
            for r in b["slots"])
        assert size <= fq.BATCH_AT_MOST
    for row in rows:
        counts = row["documents"]
        assert 2 <= counts.get("evidence", 0) + counts["other_matter"] <= 4 and counts["other_matter"] >= 1
    entries = [e for b in plan_ for e in b["background"]]
    assert len(entries) == 200 == len({e["id"] for e in entries})
    low, high = (sum(x[i] for x in fq.writing_load(writer).values()) for i in (0, 1))
    assert low <= sum(fq.planned(writer).values()) <= high


@pytest.fixture(scope="module")
def trial(plan):
    return fq.slot_data(plan, _trial_refs(plan), 6)


def _trial_refs(plan):
    by_ref = dq.refs(plan)
    wanted, out = [("chain_applied"), "chain_not_applied", "chain_not_applied", "indirect", None], []
    for form in wanted:
        out.append(next(r for r, s in by_ref.items() if s.get("form") == form and r not in out))
    return out


def test_a_trial_holds_its_slots_as_the_full_set_does(plan, writer, trial):
    full = {r["ref"]: r for r in writer["slots"]}
    assert trial["subset"] and all(r == full[r["ref"]] for r in trial["slots"]) and len(trial["slots"]) == 5
    assert trial["reference"] == writer["reference"] and len(trial["batches"]) == 2
    assert sum(len(b["background"]) for b in trial["batches"]) == 6
    with pytest.raises(ValueError):
        fq.slot_data(plan, ["s99"], 6)


def _batch_of(doc, data):
    if doc["role"] == "reference":
        return 1
    if doc["role"] == "background":
        return next(b["batch"] for b in data["batches"] for e in b["background"] if f"{e['id']}.txt" == doc["file"])
    return next(b["batch"] for b in data["batches"] if doc["slot"] in b["slots"])


def _save(folder, docs, causes):
    folder.mkdir(exist_ok=True)
    for d in docs:
        (folder / d["file"]).write_text(d["text"], encoding="ascii")
    (folder / "manifest.jsonl").write_text(
        "".join(json.dumps({k: v for k, v in d.items() if k != "text"}) + "\n" for d in docs))
    (folder / "causes.json").write_text(json.dumps(causes))


def test_a_trial_written_in_batches_resumed_and_carried_to_the_truth(plan, trial, tmp_path, capsys):
    subset = [r["ref"] for r in trial["slots"]]
    home = tmp_path / "writer"
    fq.writer_package(trial, home)
    assert sorted(p.name for p in home.iterdir()) == ["BRIEF.md", "check_corpus.py", "slot_data.json"]
    with pytest.raises(ValueError):
        fq.writer_package(trial, home)
    docs, causes = _drafts(trial)
    first = [d for d in docs if _batch_of(d, trial) == 1]
    args = ["--drafts", str(home / "drafts"), "--slots", str(home / "slot_data.json")]

    def run(*more):
        # as the writer runs it: the copied script, on its own
        out = subprocess.run([sys.executable, "check_corpus.py", "--drafts", "drafts", "--slots", "slot_data.json",
                              *more], cwd=home, capture_output=True, text=True)
        return out.returncode, out.stdout

    code, said = run("--status")
    assert code == 0 and "next: batch 1" in said and "reference documents: 0 of 4" in said
    assert run("--batch", "2")[0] == 1

    # cut off: half of batch 1, one file without its line and half a line
    _save(home / "drafts", first[: len(first) // 2], {})
    (home / "drafts" / "stray.txt").write_text("cut")
    with (home / "drafts" / "manifest.jsonl").open("a") as f:
        f.write('{"file": "zz.t')
    code, said = run("--status")
    assert code == 0 and "stray.txt: no line" in said and "not a whole entry" in said and "next: batch 1" in said
    code, said = run("--batch", "1", "--done")
    assert code == 1 and not (home / "progress.json").exists()

    (home / "drafts" / "stray.txt").unlink()
    _save(home / "drafts", first, {r: c for r, c in causes.items() if r in trial["batches"][0]["slots"]})
    code, said = run("--batch", "1")
    assert code == 0 and "not failures" in said and not (home / "progress.json").exists(), said
    assert run("--batch", "1", "--done")[0] == 0
    assert json.loads((home / "progress.json").read_text())["done"] == [1]
    names = (home / "names.txt").read_text().splitlines()
    assert names == sorted({d["name"] for d in first if d.get("name")}) and names
    code, said = run("--status")
    assert "next: batch 2" in said

    _save(home / "drafts", docs, causes)
    assert run("--batch", "2", "--done")[0] == 0
    assert "every batch is recorded" in run("--status")[1]
    code, said = run("--out", "out")
    assert code == 0, said
    assert cc.main(["--built", str(home / "out"), "--slots", str(home / "slot_data.json")]) == 0

    review = tmp_path / "review"
    assert fq.review_package(home / "out", trial, review)["documents"] == len(docs)
    assert sorted(p.name for p in review.iterdir()) == ["REVIEW_BRIEF.md", "causes.json", "documents",
                                                        "review_check.py", "slot_data.json"]
    shown = json.loads((review / "slot_data.json").read_text())
    assert set(shown) == {"reference", "slots"} and not re.search(r'"(documents|links|batches)"', json.dumps(shown))

    (tmp_path / "plan.json").write_text(json.dumps(plan))
    capsys.readouterr()
    assert fq.main(["--plan", str(tmp_path / "plan.json"), "--out", str(tmp_path / "set"), "--subset",
                    ",".join(subset), "--background", "6", "--written", str(home / "out")]) == 0
    printed = capsys.readouterr().out
    assert not _LEAKS.search(printed)
    truth = [json.loads(x) for x in (tmp_path / "set" / "truth.jsonl").read_text().splitlines()]
    events = {t["event_id"] for t in truth}
    assert events == {s["id"] for r, s in dq.refs(plan).items() if r in subset}
    assert {t["form"] for t in truth} == {"chain_applied", "chain_not_applied", "indirect", "no_change"}
    assert fq.main(["--drafts", str(home / "drafts")]) == 0


@pytest.mark.parametrize("damage,expected", [
    ("name_twice", "belongs to another programme"), ("name_used", "uses the name"),
    ("no_name", "manifest keys"), ("terms", "mean another region and month"), ("count", "other_matter, found"),
    ("labels", "its labels are those"), ("words", "uses the words"), ("later", "belongs to a later batch"),
])
def test_batch_violations(trial, damage, expected):
    docs, causes = _drafts(trial)
    assert cc.batch_problems(docs, causes, trial, 2) == []
    other = [d for d in docs if d["role"] == "other_time"]
    matter = next(d for d in docs if d["role"] == "other_matter")
    if damage == "name_twice":
        other[1]["text"] += " " + other[0]["name"]
        other[1]["name"] = other[0]["name"]
    elif damage == "name_used":
        matter["text"] += " " + other[0]["name"]
    elif damage == "no_name":
        del other[0]["name"]
    elif damage == "terms":
        look = next(d for d in docs if d["role"] == "look_alike")
        look["terms"] = {**look["terms"], "region": next(r for r in cc.REGIONS if r != look["terms"]["region"])}
    elif damage == "count":
        docs.remove(matter)
    elif damage in ("labels", "words"):
        entry = next(e for b in trial["batches"] for e in b["background"] if e["words"])
        back = next(d for d in docs if d["file"] == f"{entry['id']}.txt")
        if damage == "labels":
            back["regions"] = ["East"] if back["regions"] != ["East"] else ["West"]
        else:
            back["text"] = _words(random.Random(9))
    if damage == "later":
        problems = cc.batch_problems(docs, causes, trial, 1)
    else:
        problems = cc.batch_problems(docs, causes, trial, 2)
    assert any(expected in p for p in problems), problems


# -- the decided writing rules that the check enforces -----------------------

@pytest.mark.parametrize("damage,expected", [
    ("moved_to", "nor a moved arrangement or look-alike"), ("look_cell", "nor a moved arrangement or look-alike"),
    ("undated_evidence", "the evidence of a chain gives its date first"),
    ("late_evidence", "the evidence of a chain gives its date first"),
])
def test_new_rules(writer, drafts, damage, expected):
    docs, causes = drafts
    docs = [dict(d) for d in docs]
    rows = writer["slots"]
    by_ref = {r["ref"]: r for r in rows}
    cells = {(r["region"], r["month"]) for r in rows}

    def move(doc, region, month):
        doc["regions"], doc["time_window"] = [region], cc.month_window(month)
        doc["text"] += f" {region} {dt.date.fromisoformat(month + '-01'):%B %Y}"

    if damage == "moved_to":
        row, to = next((r, c["to_month"]) for r in rows for c in r.get("chains", []) if "to_month" in c)
        move(next(d for d in docs if d["role"] == "other_time" and d["slot"] == row["ref"]), row["region"], to)
    elif damage == "look_cell":
        for d in (d for d in docs if d["role"] == "look_alike"):
            region, month = d["terms"]["region"], d["terms"]["month"]
            other = next((x for x in docs if x["role"] == "other_time" and by_ref[x["slot"]]["region"] == region), None)
            if other and (region, month) not in cells:
                move(other, region, month)
                break
    else:
        evidence = next(d for d in docs if d["role"] == "evidence")
        date = re.search(r"\d+ \w+ \d{4}\. ", evidence["text"])[0]
        later = _day(by_ref[evidence["slot"]]["month"], 3) + ". "
        evidence["text"] = evidence["text"].replace(date, "" if damage == "undated_evidence" else later)
    problems = cc.check(docs, causes, rows, reference=writer["reference"])
    assert any(expected in p for p in problems), problems


def test_the_answers_to_a_review_are_checked():
    findings = [{"id": "Fa"}, {"id": "Fb"}]
    ok = [{"id": "Fa", "action": "fixed"},
          {"id": "Fb", "action": "disputed", "reason": "the notice says the month plainly"}]
    assert cc.response_problems(findings, ok, changed=True) == []
    assert any("no draft has changed" in p for p in cc.response_problems(findings, ok, changed=False))
    assert any("no response" in p for p in cc.response_problems(findings, ok[:1], changed=True))
    for reason in (None, "too short", "this is the other_time document here", "see the file c2.txt for this"):
        bad = [ok[0], {"id": "Fb", "action": "disputed", "reason": reason}]
        assert len(cc.response_problems(findings, bad, changed=True)) == 1


# -- the review in batches, and the way back to the writer -------------------

def _note(doc, rows):
    """What a reader could take from one made-up document."""
    role = doc["role"]
    if role in ("background", "reference", "other_matter"):
        return {"file": doc["file"], "affects": False}
    note = {"file": doc["file"], "affects": True, "names": [doc["name"]], "regions": doc["regions"], "from": None,
            "to": None, "terms": None, "date": None, "summary": role}
    if doc["time_window"]:
        note["from"], note["to"] = (doc["time_window"][k][:7] for k in ("start", "end"))
    if "terms" in doc:
        note["terms"] = {k: doc["terms"][k] for k in ("group", "year", "period")}
    return note


def _run_in(folder, script, *args):
    out = subprocess.run([sys.executable, script, *args], cwd=folder, capture_output=True, text=True)
    return out.returncode, out.stdout + out.stderr


def _add(path, *rows):
    with path.open("a") as out:
        out.writelines(json.dumps(r) + "\n" for r in rows)


def test_review_in_sessions_findings_back_and_only_the_changes_again(trial, tmp_path, capsys):
    home, review = tmp_path / "writer", tmp_path / "review"
    fq.writer_package(trial, home)
    docs, causes = _drafts(trial)
    _save(home / "drafts", docs, causes)
    check = ("check_corpus.py", "--drafts", "drafts", "--slots", "slot_data.json")
    assert _run_in(home, *check, "--out", "out")[0] == 0
    ids = json.loads((home / "ids.json").read_text())
    assert sorted(ids) == sorted(d["file"] for d in docs)
    draft_of = {f"{v}.txt": k for k, v in ids.items()}
    by_draft = {d["file"]: d for d in docs}
    assert fq.review_package(home / "out", trial, review)["documents"] == len(docs) == 51
    assert sorted(p.name for p in review.iterdir()) == ["REVIEW_BRIEF.md", "causes.json", "documents",
                                                        "review_check.py", "slot_data.json"]
    notes = {f: _note({**by_draft[d], "file": f}, trial["slots"]) for f, d in draft_of.items()}

    # first session: 40 to read, cut off after seven notes
    code, said = _run_in(review, "review_check.py", "--status")
    assert code == 0 and "read these 40 documents" in said
    batch = sorted(notes)[:40]
    _add(review / "notes.jsonl", *[notes[f] for f in batch[:7]])
    with (review / "notes.jsonl").open("a") as out:
        out.write('{"file": "doc_')
    code, said = _run_in(review, "review_check.py", "--done")
    assert code == 1 and "nothing recorded" in said and not (review / "progress.json").exists()
    assert "(7 have a note already)" in _run_in(review, "review_check.py", "--status")[1]
    lines = (review / "notes.jsonl").read_text().splitlines()[:-1]
    (review / "notes.jsonl").write_text("".join(x + "\n" for x in lines))
    _add(review / "notes.jsonl", *[notes[f] for f in batch[7:]])
    assert _run_in(review, "review_check.py", "--done")[0] == 0
    with pytest.raises(ValueError, match="not finished"):
        fq.carry_findings(review, home / "out")
    assert "read these 11 documents" in _run_in(review, "review_check.py", "--status")[1]
    _add(review / "notes.jsonl", *[notes[f] for f in sorted(notes)[40:]])
    assert _run_in(review, "review_check.py", "--done")[0] == 0

    # the cells: documents read in either session come together
    code, said = _run_in(review, "review_check.py", "--status")
    assert "check these 5 cells" in said
    whole = rc.Review(review)
    slot_of = {f: by_draft[d].get("slot") for f, d in draft_of.items()}
    for slot in whole.data["slots"]:
        found = set(whole.cell_files(slot))
        wanted = {f for f, ref in slot_of.items() if ref == slot["ref"]
                  and by_draft[draft_of[f]]["role"] in ("evidence", "chain", "indirect")}
        assert wanted <= found, slot["ref"]
    assert not re.search(r"other_matter|other_time|look_alike", said.replace("look_alikes", ""))
    chain = sorted((d for d in docs if d["role"] == "chain"), key=lambda d: d["file"])
    doc_of = {v: k for k, v in draft_of.items()}
    bad, fine = doc_of[chain[0]["file"]], doc_of[chain[1]["file"]]
    _add(review / "findings.jsonl",
         {"file": bad, "problem": "chain_unclear", "sure": True, "note": f"clashes with {fine}"},
         {"file": fine, "ref": chain[1]["slot"], "problem": "reveals_setup", "sure": False, "note": "a doubt"})
    assert _run_in(review, "review_check.py", "--done")[0] == 0
    assert "nothing left to do" in _run_in(review, "review_check.py", "--status")[1]

    # back to the writer, under draft names, counts only outside
    capsys.readouterr()
    assert fq.main(["--findings", str(review), "--written", str(home / "out")]) == 0
    printed = capsys.readouterr().out
    assert "findings carried: 2" in printed and not _LEAKS.search(printed) and ".txt" not in printed
    carried = [json.loads(x) for x in (home / "review_findings.jsonl").read_text().splitlines()]
    assert [f["file"] for f in carried] == [chain[0]["file"], chain[1]["file"]]
    assert chain[1]["file"] in carried[0]["note"] and "doc_" not in json.dumps(carried)
    assert "2 findings in review_findings.jsonl are unanswered" in _run_in(home, *check, "--status")[1]
    with pytest.raises(ValueError, match="not answered"):
        fq.review_package(home / "out", trial, review)

    _add(home / "responses.jsonl", {"id": carried[0]["id"], "action": "fixed"},
         {"id": carried[1]["id"], "action": "disputed", "reason": "the wording says nothing of any setup"})
    assert _run_in(home, *check, "--responses")[0] == 1  # nothing changed yet
    path = home / "drafts" / chain[0]["file"]
    path.write_text(path.read_text() + " once more")
    assert _run_in(home, *check, "--responses")[0] == 0
    shutil.rmtree(home / "out")
    assert _run_in(home, *check, "--out", "out")[0] == 0
    assert json.loads((home / "ids.json").read_text()) == ids  # no id changes

    # only the changed document and its cells are done again, then the dispute
    counts = fq.review_package(home / "out", trial, review)
    assert (counts["changed"], counts["added"], counts["removed"], counts["disputes"]) == (1, 0, 0, 1)
    again = rc.Review(review)
    assert again.unread() == [bad] and bad not in again.notes and fine in again.notes
    _add(review / "notes.jsonl", notes[bad])
    assert _run_in(review, "review_check.py", "--done")[0] == 0
    pending = [s["ref"] for s in rc.Review(review).pending_cells()]
    assert chain[0]["slot"] in pending and len(pending) < 5
    assert _run_in(review, "review_check.py", "--done")[0] == 0
    code, said = _run_in(review, "review_check.py", "--status")
    assert "judge these 1 disputed" in said and "setup" in said and chain[1]["file"] not in said
    assert _run_in(review, "review_check.py", "--done")[0] == 1
    _add(review / "verdicts.jsonl", {"id": carried[1]["id"], "upheld": True, "reason": "it still reads that way"})
    assert _run_in(review, "review_check.py", "--done")[0] == 0
    assert fq.carry_findings(review, home / "out")["of them upheld disputes"] == 1
    last = json.loads((home / "review_findings.jsonl").read_text().splitlines()[-1])
    assert last["id"] == carried[1]["id"] + "+" and last["file"] == chain[1]["file"]


def test_the_review_tables_translate_as_the_writer_s_do(writer):
    for row in writer["slots"]:
        for terms in row.get("indirect", {}).get("look_alikes", []):
            args = (writer["reference"], terms["group"], terms["year"], terms["period"])
            assert rc.resolve(*args) == cc.resolve(*args)
    assert rc.PROBLEMS == tuple(re.findall(r"(?m)^\| `(\w+_\w+)` \|", (_EB2 / "writing" / "REVIEW_BRIEF.md").read_text()))


def test_no_term_reaches_before_the_data(plan, writer):
    months = [cc.resolve(writer["reference"], t["group"], t["year"], t["period"])[1]
              for r in writer["slots"] if "indirect" in r
              for t in [r["indirect"], *r["indirect"]["look_alikes"]]]
    assert months and all("2017-01" <= m <= "2024-12" for m in months)


def test_drafts_without_a_documented_slot_need_no_causes(trial, tmp_path, capsys):
    _save(tmp_path / "drafts", [], {})
    (tmp_path / "drafts" / "causes.json").unlink()
    (tmp_path / "s.json").write_text(json.dumps(trial))
    args = ["--drafts", str(tmp_path / "drafts"), "--slots", str(tmp_path / "s.json")]
    assert cc.main(args + ["--out", str(tmp_path / "o")]) == 1
    assert "problems; nothing written" in capsys.readouterr().out
    assert cc.main(args + ["--status"]) == 0
    said = capsys.readouterr().out
    documented = [r["ref"] for r in trial["slots"] if r["class"] == "documented"
                  and r["ref"] in trial["batches"][0]["slots"]]
    assert ("causes.json: a sentence is still wanted" in said) == bool(documented)


def test_every_slot_month_keeps_a_region_for_other_region():
    for seed in range(1, 41):
        data = fq.slot_data(_plan(seed))
        rows = data["slots"]
        barred = {(r["region"], r["month"]) for r in rows}
        for r in rows:
            barred |= {(r["region"], c["to_month"]) for c in r.get("chains", []) if "to_month" in c}
            barred |= {cc.resolve(data["reference"], **t) for t in r.get("indirect", {}).get("look_alikes", [])}
        assert all(any((x, r["month"]) not in barred for x in cc.REGIONS) for r in rows), seed
    with pytest.raises(ValueError, match="every region"):
        fq.slot_data(_plan(125))
