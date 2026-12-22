"""Development questions and the document check. Invented filler text only."""

from __future__ import annotations

import datetime as dt
import json
import random
import sys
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
