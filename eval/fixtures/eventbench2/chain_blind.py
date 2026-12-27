#!/usr/bin/env python3
"""A blind reading of the chains: does a reader who is not told the outcome say
the same of each arrangement as the slot data does?

    python chain_blind.py --make <reader> --written <out> <slot_data.json>
    python chain_blind.py --compare <reader> --written <out> <slot_data.json>
        --review <reviewer>

``--make`` writes the reader's directory, or renews it after the writer's fixes:
only arrangements whose documents changed are asked again. The reader works as
READ_BRIEF.md says. ``--compare`` prints counts only. With ``--review``, every
``unclear`` and every answer that differs from the slot data becomes a
``chain_unclear`` finding of the finished review, and so goes back to the writer
with the rest (``formal_questions.py --findings``). ``--written`` may be given
more than once. ``--key`` counts a practice reading against planted doubts.

Standard library only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE / "writing"))

import read_check  # noqa: E402
import review_check  # noqa: E402


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def arrangements(sources: list[tuple[Path, Path]]) -> list[dict]:
    """Every chain of the corpora: what the reader is told, its documents and the
    expected answer. A real chain's first document is the slot's evidence."""
    out = []
    for written, slot_file in sources:
        data = json.loads(slot_file.read_text(encoding="utf-8"))  # a list, or with the reference tables
        slots = {s["ref"]: s for s in (data["slots"] if isinstance(data, dict) else data)}
        roles = _jsonl(written / "roles.jsonl")
        evidence = {r["slot"]: r["doc_id"] for r in roles if r["role"] == "evidence"}
        chains: dict[tuple, list[str]] = {}
        for r in roles:
            if r["role"] == "chain":
                chains.setdefault((r["slot"], r["name"], r["real"]), []).append(r["doc_id"])
        for (ref, name, real), docs in chains.items():
            slot = slots[ref]
            finals = {c["final"] for c in slot["chains"] if c.get("real", False) == real}
            if len(finals) != 1:
                raise ValueError("the slot data does not give one outcome for a chain")
            key = "a" + hashlib.sha1(f"{slot['region']}|{slot['month']}|{name}".encode()).hexdigest()[:6]
            docs = docs + ([evidence[ref]] if real and ref in evidence else [])
            out.append({"id": key, "name": name, "region": slot["region"], "month": slot["month"], "ref": ref,
                        "expected": "applied" if finals == {"in_force"} else "not_applied",
                        "documents": {f"{d}.txt": written / "corpus" / f"{d}.txt" for d in sorted(docs)}})
    if len({a["id"] for a in out}) != len(out):
        raise ValueError("two arrangements have the same name, region and month")
    return sorted(out, key=lambda a: a["id"])  # a hash: the order says nothing


def make(sources: list[tuple[Path, Path]], folder: Path) -> dict:
    found = arrangements(sources)
    update = (folder / "READ_BRIEF.md").exists()
    if not update and folder.exists() and any(folder.iterdir()):
        raise ValueError("the reader's directory is not empty")
    changed = set()
    if update:
        old = {p.name: {q.name: q.read_bytes() for q in p.glob("*.txt")} for p in (folder / "documents").iterdir()
               if p.is_dir()}
        new = {a["id"]: {n: p.read_bytes() for n, p in a["documents"].items()} for a in found}
        changed = {k for k in old if old[k] != new.get(k)}
        shutil.rmtree(folder / "documents")
        answers = folder / "answers.jsonl"
        if answers.exists():  # a changed arrangement needs a new answer
            kept = [x for x in answers.read_text(encoding="utf-8").splitlines()
                    if x.strip() and not any(f'"{k}"' in x for k in changed)]
            answers.write_text("".join(x + "\n" for x in kept), encoding="utf-8")
    folder.mkdir(parents=True, exist_ok=True)
    for name in ("READ_BRIEF.md", "read_check.py"):
        shutil.copyfile(_HERE / "writing" / name, folder / name)
    for a in found:
        (folder / "documents" / a["id"]).mkdir(parents=True)
        for name, path in a["documents"].items():
            shutil.copyfile(path, folder / "documents" / a["id"] / name)
    (folder / "arrangements.json").write_text(json.dumps(
        [{k: a[k] for k in ("id", "name", "region", "month")} for a in found], indent=1) + "\n", encoding="utf-8")
    return {"arrangements": len(found), "documents": sum(len(a["documents"]) for a in found),
            "to answer again": len(changed)}


def compare(sources: list[tuple[Path, Path]], folder: Path, review: Path | None = None,
            key: Path | None = None) -> dict:
    found = arrangements(sources)
    reading = read_check.Reading(folder)
    if (reading.pending() or reading.problems or any(reading.problem(a["id"]) for a in found)
            or set(reading.arrangements) != {a["id"] for a in found}):
        raise ValueError("the reading is not finished")
    for a in found:
        if any((folder / "documents" / a["id"] / n).read_bytes() != p.read_bytes() for n, p in a["documents"].items()):
            raise ValueError("the reader's documents are not those of the corpus: run --make again")
    answer = {a["id"]: reading.answers[a["id"]] for a in found}
    unclear = [a for a in found if answer[a["id"]]["answer"] == "unclear"]
    differs = [a for a in found if answer[a["id"]]["answer"] not in ("unclear", a["expected"])]
    counts = {"arrangements": len(found), "answered unclear": len(unclear),
              "answered otherwise than the slot data": len(differs)}
    if key:
        planted = set(json.loads(key.read_text(encoding="utf-8"))["planted"])
        controls = [a["id"] for a in found if a["id"] not in planted]
        counts |= {"planted doubts answered unclear": f"{len(planted & {a['id'] for a in unclear})} of {len(planted)}",
                   "controls answered as the slot data": f"{len(set(controls) - {a['id'] for a in unclear + differs})}"
                                                         f" of {len(controls)}"}
    if review:
        state = review_check.Review(review)
        if state.next()[0] != "nothing" or state.problems or state.finding_problems():
            raise ValueError("the review is not finished")
        seen_file = review / "chain_compared.json"
        seen = json.loads(seen_file.read_text(encoding="utf-8")) if seen_file.exists() else []
        new = []
        for a in unclear + differs:
            mark = f"{a['id']}:{reading.state(a['id'])}"
            if mark in seen:
                continue
            row = answer[a["id"]]
            if row["document"] not in state.documents:
                raise ValueError("the reviewer's documents are not those of the corpus")
            how = "found it unclear" if a in unclear else "came to another answer on whether it applied"
            new.append({"file": row["document"], "ref": a["ref"], "problem": "chain_unclear", "sure": a in differs,
                        "note": f"A reader given only the documents of this arrangement {how}: {row['why']}"})
            seen.append(mark)
        with (review / "findings.jsonl").open("a", encoding="utf-8") as out:
            out.writelines(json.dumps(f) + "\n" for f in new)
        seen_file.write_text(json.dumps(seen) + "\n", encoding="ascii")
        counts["new findings for the writer"] = len(new)
    return counts


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--make", type=Path)
    ap.add_argument("--compare", type=Path)
    ap.add_argument("--written", type=Path, nargs=2, action="append", required=True,
                    metavar=("OUT", "SLOT_DATA"))
    ap.add_argument("--review", type=Path)
    ap.add_argument("--key", type=Path)
    args = ap.parse_args(argv)
    if (args.make is None) == (args.compare is None):
        ap.error("--make or --compare")
    sources = [tuple(pair) for pair in args.written]
    try:
        counts = make(sources, args.make) if args.make else compare(sources, args.compare, args.review, args.key)
    except (ValueError, KeyError, OSError) as error:
        print(f"failed: {error if isinstance(error, ValueError) else type(error).__name__}")
        return 1
    for name, n in counts.items():
        print(f"{name}: {n}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
