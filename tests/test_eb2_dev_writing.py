"""Development questions and the document check. Invented filler text only."""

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
sys.path[:0] = [str(_EB2), str(_EB2 / "writing")]
import check_corpus as cc  # noqa: E402
import dev_questions as dq  # noqa: E402
import event_slots as es  # noqa: E402
from label_schema import validate_corpus_labels  # noqa: E402


@pytest.fixture(scope="module")
def plan():
    out = es.plan_events(split="dev", seed=5, **es.COUNTS["dev"])
    free = [w for w in es.slot_plan.candidate_windows([1])
            if (w.region, w.months[0]) not in {(e["region"], e["month"]) for e in out["events"]}]
    out["no_change"] = es.pick_no_change({"revenue": free, "units": free}, out["no_change_ids"], seed=5)
    return out


def _causes(plan):
    return {r["ref"]: "A temporary named ordering programme applied to records." for r in dq.slot_data(plan)
            if r["class"] == "documented"}


def test_questions_and_truth(plan):
    specs, truth = dq.build(plan)
    assert [s.kind for s in specs].count("attribution") == 15
    assert [s.kind for s in specs].count("localization") == 3 and len(truth) == 18
    assert not any({"cause", "evidence_docs", "distractor_docs"} & set(row) for row in truth)
    assert {row["class"] for row in truth} == {"documented", "undocumented", "no_change"}
    drafts = _drafts(dq.slot_data(plan))
    roles = [{"doc_id": f"doc_{i:04d}", "role": d["role"], "slot": d["slot"]} for i, d in enumerate(drafts, 1)]
    filled = dq.build(plan, _causes(plan), roles)[1]
    for row in filled:
        documented = row["class"] == "documented"
        assert ("cause" in row) == documented and len(row["evidence_docs"]) == documented
        assert len(row["distractor_docs"]) >= 3
        for doc in row["evidence_docs"] + row["distractor_docs"]:
            assert doc["source_file"] == doc["doc_id"] + ".txt"
    with pytest.raises(ValueError):
        dq.build(plan, {"s01": "only one"}, roles)
    with pytest.raises(ValueError):
        dq.build(plan, _causes(plan))
    with pytest.raises(ValueError):
        dq.build(plan, _causes(plan), [r for r in roles if r["role"] != "evidence"])


def test_the_writer_gets_no_ids_magnitudes_or_scopes(plan):
    rows = dq.slot_data(plan)
    assert [r["ref"] for r in rows] == [f"s{i:02d}" for i in range(1, 16)]
    for r in rows:
        extra = {"measure", "direction"} if r["class"] == "documented" else set()
        assert set(r) == {"ref", "class", "region", "month"} | extra
    assert sum(r["class"] == "unexplained" for r in rows) == 7


def _text(rng, lead=""):
    words = ["".join(rng.choice("bcdfglmnprstv") + rng.choice("aeiou") for _ in range(2)) for _ in range(130)]
    return f"{lead} {' '.join(words)}"


def _drafts(slots):
    rng = random.Random(1)
    cells = {(s["region"], s["month"]) for s in slots}

    def doc(role, slot, region, month):
        name = dt.date.fromisoformat(month + "-01").strftime("%B %Y")
        return {"role": role, "slot": slot, "regions": [region], "time_window": cc.month_window(month),
                "text": _text(rng, f"Note for the {region} region, {name}.")}

    docs = []
    for s in slots:
        region, month = s["region"], s["month"]
        if s["class"] == "documented":
            docs.append(doc("evidence", s["ref"], region, month))
        docs += [doc("other_matter", s["ref"], region, month) for _ in range(2 if s["class"] != "documented" else 1)]
        other_month = next(f"{y}-{m:02d}" for y in cc.YEARS for m in range(1, 13)
                           if (region, f"{y}-{m:02d}") not in cells)
        docs.append(doc("other_time", s["ref"], region, other_month))
        docs.append(doc("other_region", s["ref"], next(r for r in cc.REGIONS if (r, month) not in cells), month))
    free = [(r, f"{y}-{m:02d}") for y in cc.YEARS for m in range(1, 13) for r in cc.REGIONS
            if (r, f"{y}-{m:02d}") not in cells]
    background = [(cell[0], cell[1]) for cell in free[:60] for _ in range(2)]
    docs += [{"role": "background", "slot": None, "regions": [r], "time_window": cc.month_window(m),
              "text": _text(rng)} for r, m in background]
    docs += [{"role": "background", "slot": None, "regions": None, "text": _text(rng),
              "time_window": {"start": f"{y}-01-01", "end": f"{y}-12-31"}} for y in cc.YEARS]
    docs += [{"role": "background", "slot": None, "regions": None, "time_window": None, "text": _text(rng)}
             for _ in range(28)]
    docs += [{"role": "background", "slot": None, "regions": [cc.REGIONS[i % 5]], "text": _text(rng),
              "time_window": {"start": "2019-01-01", "end": "2019-03-31"}} for i in range(44)]
    for role, need in cc.MIN_WITH_WORD.items():
        for d in [d for d in docs if d["role"] == role][:need]:
            d["text"] += " Orders, an item, prices, the channel and customers."
    return [{"file": f"d{i}.txt", **d} for i, d in enumerate(docs)]


@pytest.fixture()
def corpus(plan):
    slots = dq.slot_data(plan)
    return _drafts(slots), _causes(plan), slots


def test_a_conforming_corpus_passes_and_is_built_with_drawn_ids(corpus, tmp_path):
    docs, causes, slots = corpus
    assert cc.check(docs, causes, slots) == []
    drafts = tmp_path / "drafts"
    drafts.mkdir()
    for d in docs:
        (drafts / d["file"]).write_text(d["text"], encoding="ascii")
    (drafts / "manifest.jsonl").write_text(
        "".join(json.dumps({k: v for k, v in d.items() if k != "text"}) + "\n" for d in docs))
    (drafts / "causes.json").write_text(json.dumps(causes))
    (tmp_path / "slots.json").write_text(json.dumps(slots))
    out = tmp_path / "out"
    assert cc.main(["--drafts", str(drafts), "--slots", str(tmp_path / "slots.json"), "--out", str(out),
                    "--id-seed", "1"]) == 0
    labels = [json.loads(x) for x in (out / "labels.jsonl").read_text().splitlines()]
    validate_corpus_labels(labels)
    assert len(labels) == len(docs) == len(list((out / "corpus").iterdir()))
    roles = [json.loads(x)["role"] for x in (out / "roles.jsonl").read_text().splitlines()]
    assert roles[:8] != [d["role"] for d in docs[:8]]  # id order is not writing order
    assert len(list((out / "background").iterdir())) == sum(d["role"] == "background" for d in docs)


@pytest.mark.parametrize("damage,expected", [
    ("percent", "percentage"), ("outcome", "what happened to the sales figures"), ("word", "machinery"),
    ("evidence_for_unexplained", "gets no evidence"), ("window", "exactly its month"),
    ("other_time", "months no slot has"), ("missing", "exactly one other_region"),
    ("duplicate", "nearly the same text"), ("causes", "one sentence for each"),
    ("vocabulary", "background: 19 documents use 'channel', need 20"),
])
def test_violations_are_reported(corpus, damage, expected):
    docs, causes, slots = corpus
    evidence = next(d for d in docs if d["role"] == "evidence")
    quiet = next(s for s in slots if s["class"] == "unexplained")
    if damage == "percent":
        evidence["text"] += " The limit moved by 12 percent."
    elif damage == "outcome":
        evidence["text"] += " Sales in the area fell."
    elif damage == "word":
        evidence["text"] += " This is a distractor."
    elif damage == "evidence_for_unexplained":
        evidence["slot"] = quiet["ref"]
    elif damage == "window":
        evidence["time_window"] = {**evidence["time_window"], "end": evidence["time_window"]["start"]}
    elif damage == "other_time":
        d = next(d for d in docs if d["role"] == "other_time")
        d["time_window"] = cc.month_window(next(s for s in slots if s["ref"] == d["slot"])["month"])
    elif damage == "missing":
        docs.remove(next(d for d in docs if d["role"] == "other_region"))
    elif damage == "vocabulary":
        d = next(d for d in docs if d["role"] == "background" and "channel" in d["text"])
        d["text"] = d["text"].replace("channel", "corridor")
    elif damage == "duplicate":
        docs[-1]["text"] = docs[-2]["text"]
    else:
        causes.popitem()
    assert any(expected in p for p in cc.check(docs, causes, slots))


def test_truth_is_filled_from_a_finished_corpus_only_if_it_still_passes(plan, corpus, tmp_path):
    docs, causes, slots = corpus
    written = tmp_path / "written"
    cc.build(docs, written, seed=2)
    (written / "causes.json").write_text(json.dumps(causes))
    (tmp_path / "plan.json").write_text(json.dumps({**plan, "split": "dev"}))
    args = ["--plan", str(tmp_path / "plan.json"), "--written", str(written), "--out", str(tmp_path / "out")]
    assert dq.main(args) == 0
    truth = [json.loads(x) for x in (tmp_path / "out" / "truth.jsonl").read_text().splitlines()]
    roles = {r["doc_id"]: r for r in map(json.loads, (written / "roles.jsonl").read_text().splitlines())}
    for row in truth:
        slot = next(ref for ref, s in dq.refs(plan).items() if s["id"] == row["event_id"])
        assert all(roles[d["doc_id"]] == {"doc_id": d["doc_id"], "role": "evidence", "slot": slot}
                   for d in row["evidence_docs"])
        assert {roles[d["doc_id"]]["slot"] for d in row["distractor_docs"]} == {slot}
        assert {roles[d["doc_id"]]["role"] for d in row["distractor_docs"]} == set(dq.DISTRACTOR_ROLES)
        assert all((written / "corpus" / d["source_file"]).is_file() for d in row["distractor_docs"])

    edited = written / "corpus" / f"{next(iter(roles))}.txt"
    edited.write_text(edited.read_text() + "More text.\n")
    with pytest.raises(ValueError, match="listed hash"):
        dq.main(args)


def test_a_finished_corpus_that_breaks_a_rule_is_refused(plan, corpus, tmp_path):
    docs, causes, _ = corpus
    written = tmp_path / "written"
    cc.build([d for d in docs if d["role"] != "other_region"], written, seed=2)
    (written / "causes.json").write_text(json.dumps(causes))
    with pytest.raises(ValueError, match="problems"):
        dq.read_written(written, plan)


def test_the_committed_development_corpus_passes_and_matches_its_truth():
    dev = _EB2 / "dev"
    documents = dq.eb2_corpus_hash.read_corpus(dev / "corpus", dev / "labels.jsonl")

    def rows(name):
        return [json.loads(x) for x in (dev / name).read_text(encoding="utf-8").splitlines()]

    labels, roles = {r["doc_id"]: r for r in rows("labels.jsonl")}, rows("roles.jsonl")
    causes, slots = (json.loads((dev / n).read_text()) for n in ("causes.json", "slot_data.json"))
    docs = [{"file": f"{r['doc_id']}.txt", "role": r["role"], "slot": r["slot"],
             "regions": labels[r["doc_id"]]["regions"], "time_window": labels[r["doc_id"]]["time_window"],
             "text": (dev / "corpus" / f"{r['doc_id']}.txt").read_text()} for r in roles]
    assert len(documents) == len(docs) == 274
    validate_corpus_labels(labels.values())
    assert cc.check(docs, causes, slots) == []
    of = {(r["region"], r["month"]): r["ref"] for r in slots}
    for row in rows("truth.jsonl"):
        ref = of[(row["region"], row["month"])]
        assert row.get("cause") == causes.get(ref)
        for key, wanted in (("evidence_docs", ("evidence",)), ("distractor_docs", dq.DISTRACTOR_ROLES)):
            assert row[key] == dq._documents(roles, ref, wanted)


# -- hard questions: a notice that never took effect -------------------------


def _design(plan):
    """One arrangement of each kind, on three slots."""
    cells = {(s["region"], s["month"]) for s in dq.slot_data(plan)}
    design = {}
    for kind, (ref, slot) in zip(("cancelled", "postponed", "corrected"), dq.refs(plan).items()):
        row = {"kind": kind, "measure": slot["metric"], "direction": slot["direction"] or "up"}
        if kind == "postponed":
            row["to_month"] = next(f"{y}-{m:02d}" for y in cc.YEARS for m in range(1, 13)
                                   if f"{y}-{m:02d}" > slot["month"] and (slot["region"], f"{y}-{m:02d}") not in cells)
        if kind == "corrected":
            row["to_region"] = next(r for r in cc.REGIONS if (r, slot["month"]) not in cells)
        design[ref] = row
    return design


def _void_drafts(plan, design):
    rng = random.Random(9)
    docs = []
    for number, (ref, void) in enumerate(design.items()):
        slot = dq.refs(plan)[ref]
        region, month, name = slot["region"], slot["month"], f"Quillfeather Rule {'ABC'[number]}"
        own = cc.month_window(month)
        for role in cc.VOID_ROLES:
            regions, window, to = [region], own, ""
            if role == "void_record" and void["kind"] == "postponed":
                window = {"start": own["start"], "end": cc.month_window(void["to_month"])["end"]}
                to = dt.date.fromisoformat(void["to_month"] + "-01").strftime("%B %Y")
            if role == "void_record" and void["kind"] == "corrected":
                regions, to = sorted([region, void["to_region"]]), void["to_region"]
            when = dt.date.fromisoformat(month + "-01").strftime("%B %Y")
            docs.append({"file": f"v{len(docs)}.txt", "role": role, "slot": ref, "regions": regions,
                         "time_window": window, "name": name,
                         "text": _text(rng, f"{name}, {region} region, {when}. {to}")})
    return docs


def test_hard_slots_get_one_notice_and_one_record(plan, corpus):
    docs, causes, _ = corpus
    design = _design(plan)
    slots = dq.slot_data(plan, design)
    assert [r["ref"] for r in slots if "void" in r] == list(design)
    extra = _void_drafts(plan, design)
    assert cc.check(docs + extra, causes, slots) == []
    assert any("exactly one void_record" in p for p in cc.check(docs + extra[:1], causes, slots))
    assert any("no void arrangement" in p for p in cc.check(docs + extra, causes, dq.slot_data(plan)))


@pytest.mark.parametrize("damage,expected", [
    ("one_region", "is labelled"), ("short_window", "is labelled"), ("notice_window", "is labelled"),
    ("unnamed", "must name the arrangement"), ("other_name", "give the same name"),
    ("reused", "is also used by"), ("target_slot", "not a slot that month"), ("target_month", "later month"),
    ("no_new_month", "month and year of"), ("no_name_key", "manifest keys"),
])
def test_void_violations_are_reported(plan, corpus, damage, expected):
    docs, causes, _ = corpus
    design = _design(plan)
    slots, extra = dq.slot_data(plan, design), _void_drafts(plan, design)
    cancelled, postponed, corrected = (extra[i:i + 2] for i in (0, 2, 4))
    if damage == "one_region":
        corrected[1]["regions"] = corrected[0]["regions"]
    elif damage == "short_window":
        postponed[1]["time_window"] = postponed[0]["time_window"]
    elif damage == "notice_window":
        postponed[0]["time_window"] = postponed[1]["time_window"]
    elif damage == "unnamed":
        cancelled[1]["text"] = cancelled[1]["text"].replace("Quillfeather", "Other")
    elif damage == "other_name":
        cancelled[1]["name"] = "Quillfeather"
    elif damage == "reused":
        docs[-1]["text"] += " Quillfeather Rule A."
    elif damage in ("target_slot", "target_month"):
        ref = list(design)[2 if damage == "target_slot" else 1]
        row = next(s for s in slots if s["ref"] == ref)
        if damage == "target_slot":
            row["void"]["to_region"] = row["region"]
        else:
            row["void"]["to_month"] = row["month"]
    elif damage == "no_new_month":
        postponed[1]["text"] = _text(random.Random(3), postponed[0]["text"].split(".")[0] + ".")
    else:
        del cancelled[0]["name"]
    assert any(expected in p for p in cc.check(docs + extra, causes, slots))


def test_the_void_design_must_follow_the_question(plan):
    design = _design(plan)
    ref = list(design)[0]
    for change in ({"measure": "nothing"}, {"direction": "sideways"}, {"kind": "lost"}, {"to_month": "2020-01"}):
        with pytest.raises(ValueError):
            dq.slot_data(plan, {ref: {**design[ref], **change}})


def test_adding_to_a_finished_corpus_keeps_its_documents(plan, corpus, tmp_path):
    docs, causes, slots = corpus
    base = tmp_path / "base"
    cc.build(docs, base, seed=2)
    (base / "causes.json").write_text(json.dumps(causes))
    design = _design(plan)
    drafts = tmp_path / "drafts"
    drafts.mkdir()
    extra = _void_drafts(plan, design)
    for d in extra:
        (drafts / d["file"]).write_text(d["text"], encoding="ascii")
    (drafts / "manifest.jsonl").write_text(
        "".join(json.dumps({k: v for k, v in d.items() if k != "text"}) + "\n" for d in extra))
    (tmp_path / "slots.json").write_text(json.dumps(dq.slot_data(plan, design)))
    out = tmp_path / "out"
    assert cc.main(["--drafts", str(drafts), "--slots", str(tmp_path / "slots.json"), "--base", str(base),
                    "--out", str(out), "--id-seed", "3"]) == 0

    def lines(folder, name):
        return (folder / name).read_text().splitlines()

    for name in ("labels.jsonl", "roles.jsonl"):
        assert set(lines(base, name)) < set(lines(out, name))
        assert len(lines(out, name)) == len(docs) + len(extra)
    for path in (base / "corpus").iterdir():
        assert (out / "corpus" / path.name).read_bytes() == path.read_bytes()

    (tmp_path / "plan.json").write_text(json.dumps({**plan, "split": "dev"}))
    (tmp_path / "void.json").write_text(json.dumps(design))
    args = ["--plan", str(tmp_path / "plan.json"), "--written", str(out), "--void", str(tmp_path / "void.json"),
            "--hard-only", "--out", str(tmp_path / "hard")]
    assert dq.main(args) == 0
    specs, truth = (lines(tmp_path / "hard", n) for n in ("question_specs.jsonl", "truth.jsonl"))
    full = [s.model_dump_json() for s in dq.build(plan)[0]]
    assert len(specs) == len(truth) == 3 and set(specs) < set(full)
    for row in map(json.loads, truth):
        assert row["void_kind"] in dq.VOID_KINDS
        assert [d["part"] for d in row["void_docs"]] == ["notice", "record"]
        assert not {d["doc_id"] for d in row["void_docs"]} & {d["doc_id"] for d in row["distractor_docs"]}


def test_the_committed_hard_corpus_is_the_development_one_plus_the_void_pairs():
    dev, hard = _EB2 / "dev", _EB2 / "dev_hard"
    dq.eb2_corpus_hash.read_corpus(hard / "corpus", hard / "labels.jsonl")

    def lines(folder, name):
        return (folder / name).read_text(encoding="utf-8").splitlines()

    for name in ("labels.jsonl", "roles.jsonl"):
        assert set(lines(dev, name)) < set(lines(hard, name))
    for path in (dev / "corpus").iterdir():
        assert (hard / "corpus" / path.name).read_bytes() == path.read_bytes()
    validate_corpus_labels(map(json.loads, lines(hard, "labels.jsonl")))
    docs, causes = cc.read_base(hard)
    assert len(docs) == 292 and causes == json.loads((dev / "causes.json").read_text())
    slots = json.loads((hard / "slot_data.json").read_text())
    design = json.loads((hard / "void_design.json").read_text())
    assert cc.check([{k: v for k, v in d.items() if k != "doc_id"} for d in docs], causes, slots) == []
    assert {s["ref"]: s["void"] for s in slots if "void" in s} == design
    assert [{k: v for k, v in s.items() if k != "void"} for s in slots] == json.loads(
        (dev / "slot_data.json").read_text())

    truth = list(map(json.loads, lines(hard, "truth.jsonl")))
    before = {r["spec_id"]: r for r in map(json.loads, lines(dev, "truth.jsonl"))}
    assert len(truth) == len(design) == 9 and set(lines(hard, "question_specs.jsonl")) < set(
        lines(dev, "question_specs.jsonl"))
    roles = {d["doc_id"]: d for d in docs}
    for row in truth:
        assert {k: v for k, v in row.items() if not k.startswith("void_")} == before[row["spec_id"]]
        notice, record = row["void_docs"]
        assert (notice["part"], record["part"]) == ("notice", "record")
        assert [roles[d["doc_id"]]["role"] for d in (notice, record)] == list(cc.VOID_ROLES)


# -- buried records and withheld reasons --------------------------------------


def _buried(plan, ref="s01"):
    """A cancelled arrangement with a buried record on the first documented slot."""
    cells = {r["ref"]: r for r in dq.slot_data(plan)}
    ref = next(r for r in cells if cells[r]["class"] == "documented")
    slot = dq.refs(plan)[ref]
    design = {ref: {"kind": "cancelled", "measure": slot["metric"], "direction": slot["direction"],
                    "record": "buried", "reason": "withheld"}}
    year, month = map(int, slot["month"].split("-"))
    dated = dt.date(year, month, 1) - dt.timedelta(days=20)
    rng = random.Random(11)

    def filler(n):
        return " ".join("".join(rng.choice("bcdfg") + rng.choice("aeiou") for _ in range(2)) for _ in range(n))

    notice = _void_drafts(plan, {ref: design[ref]})[0]
    statement = (f"The Quillfeather Rule A for the {slot['region']} region in "
                 f"{dt.date(year, month, 1):%B %Y} is cancelled.")
    record = {**_void_drafts(plan, {ref: design[ref]})[1],
              "time_window": {"start": f"{dated:%Y-%m}-01", "end": cc.month_window(slot["month"])["end"]},
              "text": f"Staff page, {dated:%B %Y}. {filler(130)}. {statement} {filler(110)}."}
    return ref, design, [notice, record], statement, filler


def test_a_buried_record_and_a_withheld_reason(plan, corpus):
    docs, causes, _ = corpus
    ref, design, extra, _, _ = _buried(plan)
    kept, left = cc.withhold(docs, causes, [ref])
    matter = next(d for d in kept if d["slot"] == ref and d["role"] == "other_matter")
    more = {**matter, "file": "more.txt", "text": _text(random.Random(12), matter["text"].split(".")[0] + ".")}
    slots = dq.slot_data(plan, design)
    row = next(s for s in slots if s["ref"] == ref)
    assert row["class"] == "unexplained" and "direction" not in row and "reason" not in row["void"]
    assert cc.check(kept + [more] + extra, left, slots) == []
    assert any("gets no evidence" in p for p in cc.check(docs + extra, left, slots))
    with pytest.raises(ValueError):
        cc.withhold(docs, causes, ["s99"])
    specs, truth = dq.build(plan, void=design, hard_only=True)
    assert [t["class"] for t in truth] == ["undocumented"] and specs[0] in dq.build(plan)[0]


@pytest.mark.parametrize("damage,expected", [
    ("short", "250-300 words"), ("early", "middle or later"), ("twice", "one or two adjoining"),
    ("split", "sentences give all of"), ("undated", "gives its date"), ("window", "earlier month"),
])
def test_buried_record_violations(plan, damage, expected):
    ref, design, extra, statement, filler = _buried(plan)
    record = extra[1]
    if damage == "short":
        record["text"] = record["text"].rsplit(". ", 1)[0].rsplit(" ", 40)[0] + "."
    elif damage == "early":
        record["text"] = record["text"].replace(statement + " ", "").replace(". ", f". {statement} ", 1)
    elif damage == "twice":
        record["text"] += " Quillfeather Rule A again."
    elif damage == "split":
        region = dq.refs(plan)[ref]["region"]
        record["text"] = record["text"].replace(f"the {region} region", "our area") + f" Seen from {region}."
    elif damage == "undated":
        record["text"] = record["text"].replace("Staff page, ", "Staff page. ").replace(
            f"{dt.date.fromisoformat(record['time_window']['start']):%B %Y}. ", "", 1)
    else:
        record["time_window"] = extra[0]["time_window"]
    assert any(expected in p for p in cc.check(extra, {}, dq.slot_data(plan, design)))


def test_the_committed_buried_corpus_withholds_two_reasons_and_hides_its_records():
    dev, hard = _EB2 / "dev", _EB2 / "dev_hard2"
    dq.eb2_corpus_hash.read_corpus(hard / "corpus", hard / "labels.jsonl")

    def rows(folder, name):
        return [json.loads(x) for x in (folder / name).read_text(encoding="utf-8").splitlines()]

    validate_corpus_labels(rows(hard, "labels.jsonl"))
    docs, causes = cc.read_base(hard)
    base, base_causes = cc.read_base(dev)
    design = json.loads((hard / "void_design.json").read_text())
    withheld = [ref for ref, v in design.items() if v.get("reason") == "withheld"]
    kept, left = cc.withhold(base, base_causes, withheld)
    assert withheld == ["s01", "s12"] and causes == left and len(docs) == 284
    assert {d["doc_id"]: d for d in kept}.items() <= {d["doc_id"]: d for d in docs}.items()
    assert not {d["doc_id"] for d in base} - {d["doc_id"] for d in kept} & {d["doc_id"] for d in docs}
    text = " ".join(d["text"] for d in docs)
    assert "Lantern" not in text and "Breakwater" not in text

    slots = json.loads((hard / "slot_data.json").read_text())
    assert cc.check([{k: v for k, v in d.items() if k != "doc_id"} for d in docs], causes, slots) == []
    truth = rows(hard, "truth.jsonl")
    assert len(truth) == len(design) == 6 and {r["void_kind"] for r in truth} == set(dq.VOID_KINDS)
    assert set((hard / "question_specs.jsonl").read_text().splitlines()) < set(
        (dev / "question_specs.jsonl").read_text().splitlines())
    classes = Counter(r["class"] for r in truth)
    assert classes == {"undocumented": 4, "documented": 2}
    assert all(("cause" in r) == bool(r["evidence_docs"]) == (r["class"] == "documented") for r in truth)


# -- chains of changes, internal terms, yearly localization -------------------

_H3 = _EB2 / "dev_hard3"


def _hard3():
    docs, causes = cc.read_base(_H3)
    docs = [{k: v for k, v in d.items() if k != "doc_id"} for d in docs]
    return docs, causes, json.loads((_H3 / "slot_data.json").read_text(encoding="utf-8"))


def _rows(name):
    return [json.loads(x) for x in (_H3 / name).read_text(encoding="utf-8").splitlines()]


def test_the_committed_chain_and_term_corpus_passes_and_matches_its_truth():
    dq.eb2_corpus_hash.read_corpus(_H3 / "corpus", _H3 / "labels.jsonl")
    validate_corpus_labels(_rows("labels.jsonl"))
    docs, causes, slots = _hard3()
    assert len(docs) == 311 and cc.check(docs, causes, slots) == []
    base, base_causes = cc.read_base(_EB2 / "dev")
    dropped = {"doc_0168", "doc_1080", "doc_1785", "doc_1918", "doc_2410", "doc_5630", "doc_5994"}
    kept, _ = cc.withhold(base, base_causes, ["s01", "s12"])
    whole = {d["doc_id"]: d["text"] for d in cc.read_base(_H3)[0]}
    assert {d["doc_id"]: d["text"] for d in kept if d["doc_id"] not in dropped}.items() <= whole.items()
    assert not {d["doc_id"] for d in base if d not in kept} & set(whole) and not dropped & set(whole)
    assert set(causes) == set(base_causes) - {"s01"} - {"s12"}
    for d in docs:  # indirect and reference documents carry no region and no window
        if d["role"] in ("indirect", "look_alike", "reference"):
            assert d["regions"] is None and d["time_window"] is None

    specs, truth = _rows("question_specs.jsonl"), _rows("truth.jsonl")
    assert len(truth) == 12 and sum(s["kind"] == "localization" for s in specs) == 5
    assert all(s["region"] is None for s in specs if s["kind"] == "localization")
    solutions = _rows("solutions.jsonl")
    assert [s["spec_id"] for s in solutions] == [t["spec_id"] for t in truth]
    for s, t in zip(solutions, truth):
        path = {p["doc_id"] for p in s["path"]}
        assert path <= set(whole) and {d["doc_id"] for d in t["evidence_docs"]} <= path
        assert not {p["doc_id"] for p in s["ruled_out"]} & path


def test_every_internal_term_translates_through_the_reference_documents():
    docs = _hard3()[0]
    months = cc._MONTH_NAMES
    directories, calendars = [], []
    for d in docs:
        if d["role"] != "reference":
            continue
        groups = dict(re.findall(r"supply group (\d): .*?, (\w+) region", d["text"]))
        if groups:
            since = int(re.search(r"In force from 1 January (\d{4})", d["text"])[1])
            directories.append((since, groups))
        else:
            first = 11 if "ENDS" in d["text"] else 4
            table = {int(n): months.index(m) + 1 for n, m in re.findall(r"period (\d+): (\w+)", d["text"])}
            assert table == {i: (first + i - 2) % 12 + 1 for i in range(1, 13)}
            calendars.append((first, table))
    for d in docs:
        if d["role"] not in cc.TERM_ROLES:
            continue
        t = d["terms"]
        first, table = next(c for c in calendars if c[0] == (11 if t["year"] <= 2020 else 4))
        month = table[t["period"]]
        year = t["year"] - (month >= first) if first == 11 else t["year"] + (month < first)
        groups = max(x for x in directories if x[0] <= year)[1]
        assert (groups[str(t["group"])], f"{year}-{month:02d}") == (t["region"], t["month"]), d["file"]


@pytest.mark.parametrize("damage,expected", [
    ("missing_link", "three or four documents"), ("order", "dated after the one before"),
    ("undated", "gives its date first"), ("real", "real says whether"), ("unnamed", "must name the arrangement"),
    ("indirect_region", "names no region"), ("indirect_label", "null regions"), ("term_missing", "must say"),
    ("look_slot", "are no slot"), ("look_count", "look_alike documents"), ("no_reference", "explain the supply"),
    ("evidence_back", "replaces the evidence"),
])
def test_chain_and_term_violations(damage, expected):
    docs, causes, slots = _hard3()
    link = next(d for d in docs if d["role"] == "chain" and d["step"] == 2 and not d["real"])
    indirect = next(d for d in docs if d["role"] == "indirect")
    if damage == "missing_link":
        docs = [d for d in docs if not (d.get("name") == link["name"] and d.get("step") in (3, 4))]
    elif damage == "order":
        later = next(d for d in docs if d.get("name") == link["name"] and d.get("step") == 3)
        link["step"], later["step"] = 3, 2
    elif damage == "undated":
        link["text"] = re.sub(r"\b\d{1,2} (%s) \d{4}\b" % "|".join(cc._MONTH_NAMES), "today", link["text"])
    elif damage == "real":
        link["real"] = True
    elif damage == "unnamed":
        link["text"] = link["text"].replace(link["name"], "the arrangement")
    elif damage == "indirect_region":
        indirect["text"] += " North."
    elif damage == "indirect_label":
        indirect["regions"] = ["North"]
    elif damage == "term_missing":
        indirect["text"] = indirect["text"].replace("trading year", "year")
    elif damage == "look_slot":
        look = next(d for d in docs if d["role"] == "look_alike" and d["slot"] == indirect["slot"])
        slot = next(s for s in slots if s["ref"] == indirect["slot"])
        look["terms"] = {**look["terms"], "region": slot["region"], "month": slot["month"]}
    elif damage == "look_count":
        docs.remove(next(d for d in docs if d["role"] == "look_alike"))
    elif damage == "no_reference":
        docs = [d for d in docs if d["role"] != "reference"]
    else:
        docs.append({**next(d for d in docs if d["role"] == "other_matter" and d["slot"] == indirect["slot"]),
                     "role": "evidence", "file": "more.txt"})
    assert any(expected in p for p in cc.check(docs, causes, slots))


def test_a_design_is_validated_and_localization_is_checked_on_the_table(plan, tmp_path):
    by_ref = dq.refs(plan)
    ref, slot = next((r, s) for r, s in by_ref.items() if s["type"] == "documented")
    year = int(slot["month"][:4])
    design = {"questions": [{"slot": ref, "kind": "localization", "year": year}]}
    specs, truth = dq.build_design(plan, design)
    assert specs[0].region is None and (specs[0].months.start, specs[0].months.end) == (f"{year}-01", f"{year}-12")
    assert specs[0].spec_id not in {s.spec_id for s in dq.build(plan)[0]}
    with pytest.raises(ValueError):
        dq.build_design(plan, {"questions": [{"slot": ref, "kind": "localization", "year": year - 1}]})
    for slots in ({ref: {"other": 1}}, {ref: {"chains": [{"real": True, "final": "not_in_force"}]}},
                  {ref: {"chains": [{"measure": slot["metric"], "direction": slot["direction"],
                                     "final": "in_force"}]}}):
        with pytest.raises(ValueError):
            dq.design_slot_data(plan, {**design, "slots": slots})

    step = 1.2 if slot["direction"] == "up" else 0.8
    lines = ["date,region,revenue,units"]
    for region in cc.REGIONS:
        for y in cc.YEARS:
            for m in range(1, 13):
                value = 100.0 * (step if (region, f"{y}-{m:02d}") == (slot["region"], slot["month"]) else 1)
                lines.append(f"{y}-{m:02d}-01,{region},{value},{value}")
    data = tmp_path / "sales.csv"
    data.write_text("\n".join(lines) + "\n")
    assert dq.check_localization(specs, truth, data)[0]["first"] == (slot["region"], slot["month"])
    with pytest.raises(ValueError, match="largest deviation"):
        dq.check_localization(specs, [{**truth[0], "month": f"{year}-01" if slot["month"][5:] != "01" else f"{year}-02"}],
                              data)
