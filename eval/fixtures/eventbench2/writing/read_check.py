#!/usr/bin/env python3
"""Keeps the place of a reading that may run over many sessions.

Standard library only: the reader has this file, ``READ_BRIEF.md``,
``arrangements.json`` and ``documents/<id>/``.

    python3 read_check.py --status    what to do next
    python3 read_check.py --done      check the answers for it, and record them

``progress.json`` records what has been answered, by the content of the
documents.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

AT_MOST = 8
ANSWERS = ("applied", "not_applied", "unclear")


class Reading:
    def __init__(self, folder: Path):
        self.folder = folder
        rows = json.loads((folder / "arrangements.json").read_text(encoding="utf-8"))
        self.arrangements = {r["id"]: r for r in rows}
        path = folder / "progress.json"
        self.progress = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        self.answers, self.problems = {}, []
        path = folder / "answers.jsonl"
        lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
        for i, line in enumerate(lines, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                self.answers[row["id"]] = row  # the last line for an arrangement counts
            except (ValueError, KeyError, TypeError):
                self.problems.append(f"answers.jsonl line {i} is not a whole entry")

    def files(self, key: str) -> list[str]:
        return sorted(p.name for p in (self.folder / "documents" / key).glob("*.txt"))

    def state(self, key: str) -> str:
        texts = [(f, (self.folder / "documents" / key / f).read_text(encoding="utf-8")) for f in self.files(key)]
        return hashlib.sha256(json.dumps([self.arrangements[key], texts], sort_keys=True).encode()).hexdigest()

    def pending(self) -> list[str]:
        return [k for k in self.arrangements if self.progress.get(k) != self.state(k)]

    def problem(self, key: str) -> str | None:
        row = self.answers.get(key)
        if row is None:
            return "no answer"
        if set(row) != {"id", "answer", "document", "why"} or row["answer"] not in ANSWERS:
            return f"an answer has id, answer ({', '.join(ANSWERS)}), document and why"
        if row["document"] not in self.files(key):
            return "document is one of this arrangement's files"
        if not isinstance(row["why"], str) or len(row["why"].split()) < 5:
            return "why is a sentence of five words or more"
        return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--done", action="store_true")
    ap.add_argument("--folder", type=Path, default=Path("."))
    args = ap.parse_args(argv)
    if args.status == args.done:
        ap.error("--status or --done")
    reading = Reading(args.folder)
    pending = reading.pending()
    work = pending[:AT_MOST]
    if args.status:
        print(f"arrangements: {len(reading.arrangements)}, {len(pending)} to answer")
        for key in work:
            row = reading.arrangements[key]
            answered = " (has a line already)" if key in reading.answers else ""
            print(f"  {key}: {row['name']}; {row['region']}, {row['month']}{answered}")
            print("    " + " ".join(f"documents/{key}/{f}" for f in reading.files(key)))
        for line in reading.problems:
            print(line)
        return 0
    if not work:
        print("nothing left to do")
        return 0
    problems = reading.problems + [f"{k}: {reading.problem(k)}" for k in work if reading.problem(k)]
    if problems:
        print("\n".join(problems))
        print(f"failed: {len(problems)} problems; nothing recorded")
        return 1
    reading.progress.update({k: reading.state(k) for k in work})
    (reading.folder / "progress.json").write_text(json.dumps(reading.progress) + "\n", encoding="ascii")
    print(f"recorded: {len(work)} answers")
    return 0


if __name__ == "__main__":
    sys.exit(main())
