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

A slot row of ``slot_data.json`` may carry ``void`` (``kind``, ``measure``,
``direction`` and, unless cancelled, ``to_month`` or ``to_region``). Such a slot
has one ``void_notice`` and one ``void_record``; their manifest lines, and their
lines in ``roles.jsonl``, also give the arrangement's ``name``.

``void`` may also have ``"record": "buried"``: the record is then a longer
document about other matters that states the voiding in one or two sentences.

``--withhold s01 ...`` (with ``--base``) leaves out the base corpus's evidence
documents and causes of those slots, which the slot data then calls unexplained.

``--base`` adds the drafts to a finished corpus: its documents, ids and causes
are kept, ``drafts/`` needs no ``causes.json``, the new ids are unused ones, and
the combined corpus is checked as a whole.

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
VOID_ROLES = ("void_notice", "void_record")  # a notice that never took effect, and what says so
ROLES = ("evidence", "other_matter", "other_time", "other_region", *VOID_ROLES, "background")
LENGTH = {role: (120, 300) for role in ROLES} | {"background": (100, 300)}
BACKGROUND = (190, 210)
BURIED_LENGTH = (250, 300)  # a void record that hides its statement among other matters
BURIED_AFTER = 0.4  # share of the words that come before the statement, at least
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


def _buried_statement(text: str, name: str, needed: list[str]) -> str | None:
    """The one or two sentences that void a buried record's arrangement."""
    sentences = [" ".join(s.split()) for s in re.split(r"(?<=[.!?])\s+|\n\s*\n", text) if s.strip()]
    name = " ".join(name.split()).lower()
    with_name = [i for i, s in enumerate(sentences) if name in s.lower()]
    if not with_name or with_name[-1] - with_name[0] > 1:
        return "a buried record names the arrangement in one or two adjoining sentences only"
    first = with_name[0]
    before = sum(len(s.split()) for s in sentences[:first])
    if before < BURIED_AFTER * len(text.split()):
        return "a buried record states the voiding in the middle or later"
    spans = [" ".join(sentences[a:a + 2]) for a in {max(first - 1, 0), first}
             if a <= first and with_name[-1] <= a + 1]
    if not any(all(item in span for item in needed) for span in spans):
        return f"those one or two sentences give all of {needed}"
    return None


def _void_labels(d: dict, slot: dict, slot_cells: set) -> str | None:
    """What is wrong with the labels or the text of a void document, if anything."""
    void, region, month, text = slot["void"], slot["region"], slot["month"], d["text"]
    own = month_window(month)
    regions, window, named = [region], own, [region, month]
    if d["role"] == "void_record" and void["kind"] == "postponed":
        to = void["to_month"]
        if to <= month or (region, to) in slot_cells:
            return "a postponed arrangement moves to a later month that no slot of the region has"
        window, named = {"start": own["start"], "end": month_window(to)["end"]}, named + [to]
    elif d["role"] == "void_record" and void["kind"] == "corrected":
        to = void["to_region"]
        if to == region or (to, month) in slot_cells:
            return "a corrected notice meant another region that is not a slot that month"
        regions, named = sorted([region, to]), named + [to]
    buried = d["role"] == "void_record" and void.get("record") == "buried"
    if buried:  # its window starts in the month it is dated, before the slot's month
        start = str((d["time_window"] or {}).get("start"))
        if not (start.endswith("-01") and start[:7] < month):
            return "a buried record's window starts on the first day of an earlier month, the one it is dated in"
        window = {**window, "start": start}
    if d["regions"] != regions or d["time_window"] != window:
        return f"{d['role']} of a {void['kind']} arrangement is labelled {regions} {window}"
    for item in named:
        if item in REGIONS:
            if item not in text:
                return f"the text must name the {item} region"
        elif _MONTH_NAMES[int(item[5:]) - 1] not in text or item[:4] not in text:
            return f"the text must name the month and year of {item}"
    flat = " ".join(text.split()).lower()
    if " ".join(d["name"].split()).lower() not in flat:
        return f"the text must name the arrangement, {d['name']!r}"
    if buried:
        def words(month_):
            return [_MONTH_NAMES[int(month_[5:7]) - 1], month_[:4]]

        dated = " ".join(words(window["start"][:7]))
        if dated not in " ".join(text.split()):
            return f"a buried record gives its date ({dated})"
        needed = [x for item in named for x in ([item] if item in REGIONS else words(item))]
        return _buried_statement(text, d["name"], needed)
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

        named = {"name"} if role in VOID_ROLES else set()
        if set(d) != {"file", "role", "slot", "regions", "time_window", "text"} | named:
            bad("manifest keys are file, role, slot, regions, time_window" + (", name" if named else ""))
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
        if role == "void_record" and by_ref.get(slot, {}).get("void", {}).get("record") == "buried":
            low, high = BURIED_LENGTH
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
        if role in VOID_ROLES:
            if "void" not in s:
                bad(f"{slot} has no void arrangement in the slot data")
            elif not isinstance(d["name"], str) or not d["name"].strip():
                bad("name is the arrangement's name")
            elif _void_labels(d, s, slot_cells):
                bad(_void_labels(d, s, slot_cells))
            continue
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

    for ref, s in by_ref.items():
        if "void" not in s:
            continue
        for role in VOID_ROLES:
            if count[ref, role] != 1:
                problems.append(f"{ref}: exactly one {role} document")
        names = {d["name"] for d in usable if d["slot"] == ref and d["role"] in VOID_ROLES
                 and isinstance(d.get("name"), str)}
        if len(names) > 1:
            problems.append(f"{ref}: the notice and the record give the same name")
        for name in sorted(names):
            flat = " ".join(name.split()).lower()
            others = [d["file"] for d in usable if flat and flat in " ".join(d["text"].split()).lower()
                      and not (d["slot"] == ref and d["role"] in VOID_ROLES)]
            if others:
                problems.append(f"{ref}: the name {name!r} is also used by {others[0]}")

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


def read_base(folder: Path) -> tuple[list[dict], dict]:
    """``(docs, causes)`` of a finished corpus, each document with its ``doc_id``."""

    def rows(name):
        return [json.loads(x) for x in (folder / name).read_text(encoding="utf-8").splitlines()]

    labels = {r["doc_id"]: r for r in rows("labels.jsonl")}
    docs = []
    for r in rows("roles.jsonl"):
        data = (folder / "corpus" / f"{r['doc_id']}.txt").read_bytes()
        label = labels[r["doc_id"]]
        if hashlib.sha256(data).hexdigest() != label["content_sha256"]:
            raise ValueError(f"{r['doc_id']} of the base corpus is not the listed text")
        docs.append({**r, "file": f"{r['doc_id']}.txt", "regions": label["regions"],
                     "time_window": label["time_window"], "text": data.decode("ascii")})
    return docs, json.loads((folder / "causes.json").read_text(encoding="utf-8"))


def withhold(docs: list[dict], causes: dict, refs: list[str]) -> tuple[list[dict], dict]:
    """A finished corpus without the reasons of ``refs``."""
    unknown = set(refs) - set(causes)
    if unknown:
        raise ValueError(f"no recorded reason to withhold for {sorted(unknown)}")
    return ([d for d in docs if not (d["role"] == "evidence" and d["slot"] in refs)],
            {ref: cause for ref, cause in causes.items() if ref not in refs})


def build(docs: list[dict], out: Path, seed: int, taken: set[str] = frozenset()) -> None:
    """Documents that already have a ``doc_id`` keep it; ``taken`` ids are not drawn."""
    rng = random.Random(seed)
    kept = {int(d["doc_id"][4:]) for d in docs if "doc_id" in d} | {int(i[4:]) for i in taken}
    new = sum("doc_id" not in d for d in docs)
    drawn = iter(rng.sample([n for n in range(1, 10_000) if n not in kept], new))
    numbers = [int(d["doc_id"][4:]) if "doc_id" in d else next(drawn) for d in docs]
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
        roles.append({"doc_id": doc_id, "role": d["role"], "slot": d["slot"]}
                     | ({"name": d["name"]} if d["role"] in VOID_ROLES else {}))
    for name, rows in (("labels.jsonl", labels), ("roles.jsonl", roles)):
        (out / name).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="ascii")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--drafts", required=True, type=Path)
    ap.add_argument("--slots", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--base", type=Path, help="a finished corpus to add the drafts to")
    ap.add_argument("--withhold", nargs="+", default=[], help="slots whose base evidence is left out")
    ap.add_argument("--id-seed", type=int, help="for tests; otherwise drawn from the system")
    args = ap.parse_args(argv)
    if args.withhold and not args.base:
        ap.error("--withhold needs --base")
    if args.out.exists():
        ap.error("--out exists; remove it first")
    slots = json.loads(args.slots.read_text(encoding="utf-8"))
    rows = [json.loads(x) for x in (args.drafts / "manifest.jsonl").read_text(encoding="utf-8").splitlines() if x]
    base, causes = read_base(args.base) if args.base else (
        [], json.loads((args.drafts / "causes.json").read_text(encoding="utf-8")))
    taken = {d["doc_id"] for d in base}
    if args.withhold:
        base, causes = withhold(base, causes, args.withhold)
    problems = []
    listed = [r.get("file") for r in rows]
    on_disk = {p.name for p in args.drafts.glob("*.txt")}
    if len(set(listed)) != len(listed) or set(listed) != on_disk:
        problems.append("manifest.jsonl lists every .txt file in drafts/ exactly once")
    docs = [{**r, "text": (args.drafts / r["file"]).read_text(encoding="utf-8")}
            for r in rows if r.get("file") in on_disk]
    # doc_id is how a base document is told apart, not a manifest key
    problems += check([{k: v for k, v in d.items() if k != "doc_id"} for d in base] + docs, causes, slots)
    docs = base + docs
    print(length_report(docs))
    if problems:
        print("\n".join(problems))
        print(f"{len(problems)} problems; nothing written")
        return 1
    build(docs, args.out, args.id_seed if args.id_seed is not None else random.SystemRandom().randrange(2**62),
          taken)
    (args.out / "causes.json").write_text(json.dumps(causes, indent=1) + "\n", encoding="ascii")
    print(f"passed: {len(docs)} documents, {sum(len(d['text'].split()) for d in docs)} words")
    return 0


if __name__ == "__main__":
    sys.exit(main())
