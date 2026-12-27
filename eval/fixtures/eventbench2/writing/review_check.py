#!/usr/bin/env python3
"""Keeps the place of a review that may run over many sessions.

Standard library only: the reviewer has this file, ``REVIEW_BRIEF.md``,
``documents/``, ``slot_data.json`` and ``causes.json``.

    python3 review_check.py --status    what to do next
    python3 review_check.py --done      check the notes for it, and record it

Three kinds of work, in this order:

1. **read**: documents not yet read, at most 40 at a time, one note each in
   ``notes.jsonl``;
2. **cells**: for a few cells at a time, every document whose note touches the
   cell, whoever read it, to be judged together;
3. **disputes**: findings the writer disputes (``disputes.jsonl``), each to get
   a verdict in ``verdicts.jsonl``.

``progress.json`` records what has been done, by the content of the documents:
a document that changes is read again, and so are the cells it touches.
Nothing here knows what a document was written for.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

READ_AT_MOST = 40
CELLS_AT_MOST = 6
REGIONS = ("Central", "East", "North", "South", "West")
MONTHS = ("January", "February", "March", "April", "May", "June", "July", "August",
          "September", "October", "November", "December")
PROBLEMS = ("explains_unexplained", "competing_reason", "reason_missing", "reason_unclear", "reason_wrong_kind",
            "states_outcome", "chain_unclear", "terms_unclear", "reveals_setup")
NOTE_KEYS = {"file", "affects", "names", "regions", "from", "to", "terms", "date", "summary"}


def resolve(reference: dict, group, year, period) -> tuple[str, str] | None:
    """The region and month that the reference tables give these terms."""
    if not isinstance(year, int):
        return None
    change = int(reference["directories"][1]["in_force_from"].split()[-1])
    calendar_ = reference["calendars"][0 if 2017 <= year <= 2020 else 1]
    name = calendar_["periods"].get(str(period))
    if name is None:
        return None
    month = MONTHS.index(name) + 1
    first = MONTHS.index(calendar_["periods"]["1"]) + 1
    real = year - (month >= first) if year <= 2020 else year + (month < first)
    groups = reference["directories"][real >= change]["supply_groups"]
    return (groups[str(group)], f"{real}-{month:02d}") if str(group) in groups else None


def _lines(path: Path) -> tuple[list[dict], list[str]]:
    rows, problems = [], []
    if path.exists():
        for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError
                rows.append(row)
            except ValueError:
                problems.append(f"{path.name} line {i} is not a whole entry")
    return rows, problems


def _month(value) -> bool:
    return value is None or (isinstance(value, str) and len(value) == 7 and value[:4].isdigit()
                             and value[4] == "-" and value[5:].isdigit() and 1 <= int(value[5:]) <= 12)


def note_problem(note: dict) -> str | None:
    if note.get("affects") is False:
        return None if set(note) <= {"file", "affects", "summary"} else "a note with affects false has nothing else"
    if note.get("affects") is not True or set(note) != NOTE_KEYS:
        return f"a note with affects true has {sorted(NOTE_KEYS)}"
    if not isinstance(note["names"], list) or not all(isinstance(n, str) for n in note["names"]):
        return "names is a list"
    regions = note["regions"]
    if not (regions is None or regions == "all" or (isinstance(regions, list) and set(regions) <= set(REGIONS))):
        return 'regions is a list, "all" or null'
    if not (_month(note["from"]) and _month(note["to"])):
        return "from and to are YYYY-MM or null"
    terms = note["terms"]
    if terms is not None and (not isinstance(terms, dict) or set(terms) != {"group", "year", "period"}):
        return "terms is null or {group, year, period}"
    return None


def touches(note: dict, cell: tuple[str, str], reference: dict) -> bool:
    if note.get("affects") is not True:
        return False
    region, month = cell
    if note["terms"]:
        return resolve(reference, *(note["terms"].get(k) for k in ("group", "year", "period"))) == cell
    if note["regions"] is None or note["from"] is None:
        return False
    if note["regions"] != "all" and region not in note["regions"]:
        return False
    return note["from"] <= month and (note["to"] is None or month <= note["to"])


class Review:
    def __init__(self, folder: Path):
        self.folder = folder
        self.data = json.loads((folder / "slot_data.json").read_text(encoding="utf-8"))
        self.causes = json.loads((folder / "causes.json").read_text(encoding="utf-8"))
        self.documents = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in sorted((folder / "documents").glob("*.txt"))}
        path = folder / "progress.json"
        self.progress = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"read": {}, "cells": {}}
        notes, self.problems = _lines(folder / "notes.jsonl")
        self.notes = {n.get("file"): n for n in notes}  # the last line for a file counts
        self.findings, more = _lines(folder / "findings.jsonl")
        self.disputes, also = _lines(folder / "disputes.jsonl")
        verdicts, too = _lines(folder / "verdicts.jsonl")
        self.verdicts = {v.get("id"): v for v in verdicts}
        self.problems += more + also + too

    # -- what is left -------------------------------------------------------
    def unread(self) -> list[str]:
        return [f for f, sha in self.documents.items() if self.progress["read"].get(f) != sha]

    def cell_files(self, slot: dict) -> list[str]:
        """Documents that touch the cell, and those that share a name with one."""
        cell, reference = (slot["region"], slot["month"]), self.data["reference"]
        notes = {f: n for f, n in self.notes.items() if f in self.documents and n.get("affects") is True}
        found = {f for f, n in notes.items() if touches(n, cell, reference)}
        names = {x.lower() for f in found for x in notes[f]["names"]}
        found |= {f for f, n in notes.items() if names & {x.lower() for x in n["names"]}}
        return sorted(found)

    def state(self, slot: dict) -> str:
        files = [(f, self.documents[f], self.notes[f]) for f in self.cell_files(slot)]
        return hashlib.sha256(json.dumps([files, self.causes.get(slot["ref"])], sort_keys=True).encode()).hexdigest()

    def pending_cells(self) -> list[dict]:
        return [s for s in self.data["slots"] if self.progress["cells"].get(s["ref"]) != self.state(s)]

    def open_disputes(self) -> list[dict]:
        return [d for d in self.disputes if d["id"] not in self.verdicts]

    def next(self) -> tuple[str, list]:
        if self.unread():
            return "read", self.unread()[:READ_AT_MOST]
        if self.pending_cells():
            return "cells", self.pending_cells()[:CELLS_AT_MOST]
        if self.open_disputes():
            return "disputes", self.open_disputes()
        return "nothing", []

    # -- checks -------------------------------------------------------------
    def finding_problems(self) -> list[str]:
        out = []
        for i, f in enumerate(self.findings, 1):
            if (not {"file", "problem", "sure", "note"} <= set(f) <= {"file", "ref", "problem", "sure", "note"}
                    or f["problem"] not in PROBLEMS or not isinstance(f["sure"], bool)
                    or (f["file"] is not None and f["file"] not in self.documents)):
                out.append(f"findings.jsonl line {i}: file (or null), problem, sure (true or false), note, "
                           "and ref if you have one")
        return out

    def work_problems(self, kind: str, work: list) -> list[str]:
        out = list(self.problems) + self.finding_problems()
        if kind == "read":
            for f in work:
                note = self.notes.get(f)
                problem = "no note" if note is None else note_problem(note)
                if problem:
                    out.append(f"{f}: {problem}")
        elif kind == "cells":
            for slot in work:
                for f in self.cell_files(slot):
                    if note_problem(self.notes[f]):
                        out.append(f"{f}: {note_problem(self.notes[f])}")
        elif kind == "disputes":
            for d in work:
                v = self.verdicts.get(d["id"])
                if not v or not isinstance(v.get("upheld"), bool) or len(str(v.get("reason", "")).split()) < 5:
                    out.append(f"{d['id']}: a verdict has upheld (true or false) and a reason of five words or more")
        return out

    def record(self, kind: str, work: list) -> None:
        if kind == "read":
            self.progress["read"].update({f: self.documents[f] for f in work})
        elif kind == "cells":
            self.progress["cells"].update({s["ref"]: self.state(s) for s in work})
        (self.folder / "progress.json").write_text(json.dumps(self.progress) + "\n", encoding="ascii")


def status(review: Review) -> None:
    kind, work = review.next()
    print(f"documents: {len(review.documents)}, {len(review.unread())} to read; "
          f"cells: {len(review.data['slots'])}, {len(review.pending_cells())} to check; "
          f"findings so far: {len(review.findings)}; disputes open: {len(review.open_disputes())}")
    if kind == "read":
        noted = [f for f in work if f in review.notes]
        print(f"next: read these {len(work)} documents ({len(noted)} have a note already)")
        print(" ".join(f for f in work if f not in review.notes))
    elif kind == "cells":
        print(f"next: check these {len(work)} cells, each with all its documents together")
        for slot in work:
            print(f"\n== {slot['ref']}: {json.dumps({k: v for k, v in slot.items() if k != 'ref'})}")
            if slot["ref"] in review.causes:
                print(f"   recorded reason: {review.causes[slot['ref']]}")
            for f in review.cell_files(slot):
                n = review.notes[f]
                print(f"   {f} {n['date'] or 'undated'} {', '.join(n['names'])}: {n['summary']}")
    elif kind == "disputes":
        print(f"next: judge these {len(work)} disputed findings")
        for d in work:
            print(json.dumps(d))
    else:
        print("nothing left to do")
    for line in review.problems + review.finding_problems():
        print(line)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--done", action="store_true")
    ap.add_argument("--folder", type=Path, default=Path("."))
    args = ap.parse_args(argv)
    if args.status == args.done:
        ap.error("--status or --done")
    review = Review(args.folder)
    if args.status:
        status(review)
        return 0
    kind, work = review.next()
    if kind == "nothing":
        print("nothing left to do")
        return 0
    problems = review.work_problems(kind, work)
    if problems:
        print("\n".join(problems))
        print(f"failed: {len(problems)} problems; nothing recorded")
        return 1
    review.record(kind, work)
    print(f"recorded: {len(work)} {kind}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
