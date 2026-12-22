#!/usr/bin/env python3
"""Check the drafts of the development documents and, if they pass, build the corpus.

Standard library only, so that the writing session needs nothing but this file,
``BRIEF.md`` and ``slot_data.json``.

    python3 check_corpus.py --drafts drafts --slots slot_data.json --out out

``drafts/`` holds the ``.txt`` documents, ``manifest.jsonl`` (one line per
document) and ``causes.json``. On success ``out/`` gets ``corpus/doc_NNNN.txt``
and ``labels.jsonl`` (for the index), and, kept outside the index,
``roles.jsonl``, ``causes.json`` and ``background/`` (copies of the background
documents). The ids are drawn at random here, so neither file names nor their
order says anything about a document.

The checks are mechanical. They cannot tell whether a text explains a change;
the brief asks for that review separately.
"""

from __future__ import annotations

import argparse
import calendar
import datetime as dt
import hashlib
import json
import random
import re
import shutil
import statistics
import sys
from collections import Counter
from pathlib import Path

REGIONS = ("Central", "East", "North", "South", "West")
YEARS = range(2017, 2025)
ROLES = ("evidence", "other_matter", "other_time", "other_region", "background")
LENGTH = {role: (120, 300) for role in ROLES} | {"background": (100, 300)}
BACKGROUND = (190, 210)
MIN_SINGLE_MONTH = 100  # background documents labelled one region, one whole month
MIN_BUSY_CELLS = 40  # non-slot region-months with two or more of those
MAX_UNTIMED = 30
MAX_ALL_REGIONS = 60
#: Words of the programmes that ordinary documents must use as well, so that
#: vocabulary does not pick out the programme documents. Singular or plural.
SHARED_WORDS = ("order", "item", "price", "channel", "customer")
MIN_WITH_WORD = {"background": 20, "other_matter": 4}
_MONTH_NAMES = ("January", "February", "March", "April", "May", "June", "July", "August",
                "September", "October", "November", "December")
FORBIDDEN = {
    "a word that names the benchmark's own machinery":
        r"(?i)\b(eb2|dev-\d|test-\d|slot|distractor|evidence|background pool|benchmark|doc_\d+|s[01]\d)\b",
    "a percentage or an amount of money": r"(?i)%|\bpercent|\bpct\b|[$€£¥]|\bUSD\b|\bdollars?\b",
    "a statement of what happened to the sales figures": (
        r"(?i)\b(sales|revenues?|units sold)\b[^.]{0,40}\b(increased?|decreased?|rose|fell|dropp?ed|grew|"
        r"spiked?|surged?|declined?|jumped|slumped)\b|\b(increase|decrease|rise|drop|growth|decline|spike|surge) "
        r"in (the )?(sales|revenues?|units)\b"),
}


def month_window(month: str) -> dict:
    year, i = map(int, month.split("-"))
    return {"start": f"{month}-01", "end": f"{month}-{calendar.monthrange(year, i)[1]}"}


def months_of(window: dict) -> set[str]:
    start, end = (dt.date.fromisoformat(window[k]) for k in ("start", "end"))
    out, year, month = set(), start.year, start.month
    while (year, month) <= (end.year, end.month):
        out.add(f"{year}-{month:02d}")
        year, month = year + month // 12, month % 12 + 1
    return out


def bad_labels(regions, window) -> str | None:
    if regions is not None and (not isinstance(regions, list) or not regions or regions != sorted(set(regions))
                                or not set(regions) <= set(REGIONS) or len(regions) == len(REGIONS)):
        return "regions is null, or a sorted list of one to four region names"
    if window is None:
        return None
    try:
        start, end = (dt.date.fromisoformat(window[k]) for k in ("start", "end"))
    except (KeyError, TypeError, ValueError):
        return "time_window is null or {start, end} with YYYY-MM-DD dates"
    if set(window) != {"start", "end"} or end < start or start.year not in YEARS or end.year not in YEARS:
        return "time_window must lie inside 2017-2024 and not end before it starts"
    return None


def _shingles(text: str) -> set:
    words = re.findall(r"[a-z]+", text.lower())
    return {tuple(words[i:i + 5]) for i in range(len(words) - 4)}


def check(docs: list[dict], causes: dict, slots: list[dict]) -> list[str]:
    """``docs``: manifest rows with ``text`` added. Returns the problems found."""
    problems: list[str] = []
    by_ref = {s["ref"]: s for s in slots}
    slot_cells = {(s["region"], s["month"]) for s in slots}
    documented = {s["ref"] for s in slots if s["class"] == "documented"}
    usable = []
    for d in docs:
        name, role, slot = d.get("file"), d.get("role"), d.get("slot")

        def bad(message, name=name):
            problems.append(f"{name}: {message}")

        if set(d) != {"file", "role", "slot", "regions", "time_window", "text"}:
            bad("manifest keys are file, role, slot, regions, time_window")
            continue
        if role not in ROLES or (slot is None) != (role == "background") or (slot and slot not in by_ref):
            bad("role or slot is not valid")
            continue
        label_problem = bad_labels(d["regions"], d["time_window"])
        if label_problem:
            bad(label_problem)
            continue
        usable.append(d)
        text = d["text"]
        low, high = LENGTH[role]
        if not low <= len(text.split()) <= high:
            bad(f"{role} documents have {low}-{high} words, this one has {len(text.split())}")
        if not text.isascii():
            bad("plain English ASCII only")
        for what, pattern in FORBIDDEN.items():
            found = re.search(pattern, text)
            if found:
                bad(f"contains {what}: {found[0]!r}")
        if role == "background":
            continue
        s, regions, window = by_ref[slot], d["regions"], d["time_window"]
        if regions is None or len(regions) != 1 or window is None:
            bad("a document written for a slot names one region and has a time window")
            continue
        region, months = regions[0], months_of(window)
        first = dt.date.fromisoformat(window["start"])
        if region not in text or f"{_MONTH_NAMES[first.month - 1]}" not in text or str(first.year) not in text:
            bad("the text must name its region, month and year")
        if role == "evidence":
            if s["class"] != "documented":
                bad(f"{slot} is unexplained: it gets no evidence")
            if region != s["region"] or window != month_window(s["month"]):
                bad("evidence is labelled with the slot's region and exactly its month")
        elif role == "other_matter":
            if region != s["region"] or s["month"] not in months:
                bad("other_matter is the slot's region and overlaps its month")
        elif role == "other_time":
            if region != s["region"] or any((region, m) in slot_cells for m in months):
                bad("other_time is the slot's region in months no slot has")
        elif role == "other_region":
            if region == s["region"] or s["month"] not in months or any((region, m) in slot_cells for m in months):
                bad("other_region is another region, the slot's month, and not a slot itself")

    count = Counter((d["slot"], d["role"]) for d in usable if d["slot"])
    for ref, s in by_ref.items():
        evidence, matter = count[ref, "evidence"], count[ref, "other_matter"]
        if ref in documented and not 1 <= evidence <= 3:
            problems.append(f"{ref}: a documented slot has 1-3 evidence documents")
        if matter < 1 or not 2 <= evidence + matter <= 4:
            problems.append(f"{ref}: 2-4 documents on its own region and month, at least one other_matter")
        for role in ("other_time", "other_region"):
            if count[ref, role] != 1:
                problems.append(f"{ref}: exactly one {role} document")

    background = [d for d in usable if d["role"] == "background"]
    if not BACKGROUND[0] <= len(background) <= BACKGROUND[1]:
        problems.append(f"background: {BACKGROUND[0]}-{BACKGROUND[1]} documents, found {len(background)}")
    cells, covered = Counter(), set()
    for d in background:
        regions, window = d["regions"] or list(REGIONS), d["time_window"]
        if window is None:
            continue
        covered |= {(r, m) for r in regions for m in months_of(window)}
        only = sorted(months_of(window))
        if d["regions"] and len(d["regions"]) == 1 and len(only) == 1 and window == month_window(only[0]):
            cells[(d["regions"][0], only[0])] += 1
    single = sum(cells.values())
    busy = sum(n >= 2 for cell, n in cells.items() if cell not in slot_cells)
    untimed = sum(d["time_window"] is None for d in background)
    everywhere = sum(d["regions"] is None for d in background)
    missing = len(REGIONS) * len(YEARS) * 12 - len(covered)
    for bad_if, message in (
            (single < MIN_SINGLE_MONTH, f"background: {single} one-region one-month documents, need {MIN_SINGLE_MONTH}"),
            (busy < MIN_BUSY_CELLS, f"background: {busy} non-slot region-months with two such documents, "
                                    f"need {MIN_BUSY_CELLS}"),
            (untimed > MAX_UNTIMED, f"background: {untimed} without a time window, at most {MAX_UNTIMED}"),
            (everywhere > MAX_ALL_REGIONS, f"background: {everywhere} for all regions, at most {MAX_ALL_REGIONS}"),
            (missing > 0, f"background: {missing} region-months are covered by no document")):
        if bad_if:
            problems.append(message)

    for role, need in MIN_WITH_WORD.items():
        for word in SHARED_WORDS:
            found = sum(bool(re.search(rf"(?i)\b{word}s?\b", d["text"])) for d in usable if d["role"] == role)
            if found < need:
                problems.append(f"{role}: {found} documents use '{word}', need {need}")

    shingles = [(d["file"], _shingles(d["text"])) for d in usable]
    for i, (a, x) in enumerate(shingles):
        for b, y in shingles[i + 1:]:
            if x and y and len(x & y) / len(x | y) > 0.5:
                problems.append(f"{a} and {b}: nearly the same text")

    if set(causes) != documented:
        problems.append(f"causes.json has one sentence for each of {sorted(documented)} and nothing else")
    for ref, sentence in causes.items():
        if not isinstance(sentence, str) or not 5 <= len(sentence.split()) <= 40 or re.search(r"\d|doc_", sentence):
            problems.append(f"causes.json {ref}: one sentence of 5-40 words without digits or ids")
    return problems


def length_report(docs: list[dict]) -> str:
    """Words per document by role: documents, shortest, median, longest."""
    lines = ["words by role (documents, min, median, max):"]
    for role in ROLES:
        sizes = [len(d["text"].split()) for d in docs if d.get("role") == role]
        if sizes:
            lines.append(f"  {role}: {len(sizes)}, {min(sizes)}, {statistics.median(sizes):g}, {max(sizes)}")
    return "\n".join(lines)


def build(docs: list[dict], out: Path, seed: int) -> None:
    rng = random.Random(seed)
    numbers = rng.sample(range(1, 10_000), len(docs))
    (out / "corpus").mkdir(parents=True)
    (out / "background").mkdir()
    labels, roles = [], []
    for number, d in sorted(zip(numbers, docs), key=lambda pair: pair[0]):
        doc_id = f"doc_{number:04d}"
        data = (d["text"].strip() + "\n").encode("ascii")
        (out / "corpus" / f"{doc_id}.txt").write_bytes(data)
        if d["role"] == "background":
            shutil.copy(out / "corpus" / f"{doc_id}.txt", out / "background" / f"{doc_id}.txt")
        labels.append({"schema_version": "eventbench2.doc_labels/1", "doc_id": doc_id,
                       "content_sha256": hashlib.sha256(data).hexdigest(),
                       "regions": d["regions"], "time_window": d["time_window"]})
        roles.append({"doc_id": doc_id, "role": d["role"], "slot": d["slot"]})
    for name, rows in (("labels.jsonl", labels), ("roles.jsonl", roles)):
        (out / name).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="ascii")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--drafts", required=True, type=Path)
    ap.add_argument("--slots", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--id-seed", type=int, help="for tests; otherwise drawn from the system")
    args = ap.parse_args(argv)
    if args.out.exists():
        ap.error("--out exists; remove it first")
    slots = json.loads(args.slots.read_text(encoding="utf-8"))
    rows = [json.loads(x) for x in (args.drafts / "manifest.jsonl").read_text(encoding="utf-8").splitlines() if x]
    causes = json.loads((args.drafts / "causes.json").read_text(encoding="utf-8"))
    problems = []
    listed = [r.get("file") for r in rows]
    on_disk = {p.name for p in args.drafts.glob("*.txt")}
    if len(set(listed)) != len(listed) or set(listed) != on_disk:
        problems.append("manifest.jsonl lists every .txt file in drafts/ exactly once")
    docs = [{**r, "text": (args.drafts / r["file"]).read_text(encoding="utf-8")}
            for r in rows if r.get("file") in on_disk]
    problems += check(docs, causes, slots)
    print(length_report(docs))
    if problems:
        print("\n".join(problems))
        print(f"{len(problems)} problems; nothing written")
        return 1
    build(docs, args.out, args.id_seed if args.id_seed is not None else random.SystemRandom().randrange(2**62))
    (args.out / "causes.json").write_text(json.dumps(causes, indent=1) + "\n", encoding="ascii")
    print(f"passed: {len(docs)} documents, {sum(len(d['text'].split()) for d in docs)} words")
    return 0


if __name__ == "__main__":
    sys.exit(main())
