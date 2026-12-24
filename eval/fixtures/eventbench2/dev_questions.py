#!/usr/bin/env python3
"""Development questions of the event benchmark: specs, truth and writer slot data.

Built from a development plan (``event_slots.py --split dev``):

* ``question_specs.jsonl``: one ``eventbench2.question_spec/1`` record per
  question: an attribution question for every one of the 15 slots and a
  localization question for every event that has a localization scope.
* ``truth.jsonl``: what maeda-owner's ``judge_events.py`` reads. Until
  ``--written`` supplies them, it has no ``cause``, ``evidence_docs`` or
  ``distractor_docs`` keys, so that a judging run without causes is refused.
  Documents are named twice, ``doc_id`` for the second version and
  ``source_file`` for the first. Evidence is the slot's own ``evidence``
  documents; distractors are the documents written for the same slot in the
  roles ``other_matter``, ``other_time`` and ``other_region``. Documents of
  other slots and background documents are neither.

``--written`` is checked first: ``corpus/`` is exactly the list in
``labels.jsonl``, ``roles.jsonl`` names the same documents, every rule of
``writing/check_corpus.py`` holds on the finished files, and the slot data in
``--out`` is the one this plan gives (the one the writer had).
Hard questions: ``--void`` names a design file that maps a writer ref to a
notice that never took effect (``kind`` cancelled, postponed or corrected;
``measure``; ``direction``; ``to_month`` or ``to_region``). The slot data then
carries it as ``void``, and the truth rows of such a slot get ``void_kind`` and
``void_docs`` (``part`` notice or record). The two documents are neither evidence
nor distractors. ``--hard-only`` keeps only the attribution questions of the
slots in the design. ``"record": "buried"`` in an entry asks for the longer
record that states the voiding in passing. ``"reason": "withheld"`` on a
documented slot takes its recorded reason away for this set: the slot data calls
it unexplained and the truth undocumented; the writer is not told.

* ``slot_data.json``: the only slot information the document writer gets. It
  has no ids, magnitudes or localization membership, and does not tell an
  unrecorded event from a "no change" slot.

Development data only.

Usage::

    python dev_questions.py --plan data/eventbench2/dev_seed1/plan.json --out dev
    python dev_questions.py --plan <plan.json> --written <check_corpus.py --out dir> --out dev
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Mapping

_HERE = Path(__file__).resolve().parent
for _p in (str(_HERE), str(_HERE / "writing"), str(_HERE.parents[2] / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import check_corpus  # noqa: E402
import eb2_corpus_hash  # noqa: E402
import event_slots  # noqa: E402
import slot_plan  # noqa: E402
from question_spec import QuestionSpec  # noqa: E402

CLASS_OF = {"documented": "documented", "unrecorded": "undocumented", "no_change": "no_change"}


def _spec(spec_id: str, kind: str, slot: Mapping, region: str | None, start: str, end: str) -> QuestionSpec:
    year = int(start[:4])
    return QuestionSpec(
        schema_version="eventbench2.question_spec/1", spec_id=spec_id, language="en", kind=kind,
        measure=slot["metric"], aggregation="trimmed_mean", count_object=None, region=region,
        months={"start": start, "end": end},
        baseline={"years": [y for y in slot_plan.YEARS if y != year], "combine": "mean"},
        missing_values="exclude", trim_share_each_tail=slot_plan.TRIM_SHARE, rounding=None, tolerance=None)


def _slots(plan: Mapping) -> list[dict]:
    """Events and "no change" slots together, in id order."""
    events = [dict(e) for e in plan["events"]]
    quiet = [{**s, "direction": None, "scope": None} for s in plan["no_change"]]
    return sorted(events + quiet, key=lambda s: s["id"])


def refs(plan: Mapping) -> dict[str, dict]:
    """``s01``..: the writer's names for the slots, in calendar order."""
    ordered = sorted(_slots(plan), key=lambda s: (s["month"], s["region"]))
    return {f"s{i:02d}": s for i, s in enumerate(ordered, 1)}


VOID_KINDS = {"cancelled": None, "postponed": "to_month", "corrected": "to_region"}


def _check_void(ref: str, void: Mapping, slot: Mapping) -> None:
    kind = void.get("kind")
    if kind not in VOID_KINDS:
        raise ValueError(f"{ref}: kind is one of {sorted(VOID_KINDS)}")
    extra = {VOID_KINDS[kind]} - {None}
    if set(void) - {"record", "reason"} != {"kind", "measure", "direction"} | extra:
        raise ValueError(f"{ref}: a {kind} arrangement has kind, measure, direction {sorted(extra)}")
    if void.get("record", "buried") != "buried":
        raise ValueError(f"{ref}: record is buried or left out")
    if "reason" in void and (void["reason"] != "withheld" or slot["type"] != "documented"):
        raise ValueError(f"{ref}: only a documented slot's reason can be withheld")
    if void["measure"] != slot["metric"] or void["direction"] not in ("up", "down"):
        raise ValueError(f"{ref}: the arrangement changes the measure the question asks about, up or down")
    if slot["direction"] and void["direction"] != slot["direction"]:
        raise ValueError(f"{ref}: the arrangement goes the way the data does")


def _withheld(void: Mapping | None, ref: str) -> bool:
    return bool(void) and void.get(ref, {}).get("reason") == "withheld"


def slot_data(plan: Mapping, void: Mapping[str, Mapping] | None = None) -> list[dict]:
    out = []
    if void and set(void) - set(refs(plan)):
        raise ValueError("the void design names a slot the plan does not have")
    for ref, s in refs(plan).items():
        documented = s["type"] == "documented" and not _withheld(void, ref)
        row = {"ref": ref, "class": "documented" if documented else "unexplained",
               "region": s["region"], "month": s["month"]}
        if documented:
            row |= {"measure": s["metric"], "direction": s["direction"]}
        if void and ref in void:
            _check_void(ref, void[ref], s)
            row["void"] = {k: v for k, v in void[ref].items() if k != "reason"}
        out.append(row)
    return out


DISTRACTOR_ROLES = ("other_matter", "other_time", "other_region")


def _documents(roles: list[Mapping], ref: str, wanted: tuple[str, ...]) -> list[dict]:
    ids = sorted(r["doc_id"] for r in roles if r["slot"] == ref and r["role"] in wanted)
    return [{"doc_id": i, "source_file": f"{i}.txt"} for i in ids]


def build(
    plan: Mapping, causes: Mapping[str, str] | None = None, roles: list[Mapping] | None = None,
    void: Mapping[str, Mapping] | None = None, hard_only: bool = False
) -> tuple[list[QuestionSpec], list[dict]]:
    """``(specs, truth rows)``. Both or neither of ``causes`` (writer ref to the
    recorded cause) and ``roles`` (the checker's ``roles.jsonl``)."""
    ref_of = {s["id"]: ref for ref, s in refs(plan).items()}
    documented = {ref_of[s["id"]] for s in _slots(plan)
                  if s["type"] == "documented" and not _withheld(void, ref_of[s["id"]])}
    if (causes is None) != (roles is None):
        raise ValueError("causes and document roles come together")
    if causes is not None:
        if set(causes) != documented:
            raise ValueError("causes must be given for exactly the documented slots")
        if {r["slot"] for r in roles if r["role"] == "evidence"} != documented:
            raise ValueError("evidence documents must be those of exactly the documented slots")
    specs, truth, loc = [], [], 0
    for number, s in enumerate(_slots(plan), 1):
        recorded = ref_of[s["id"]] in documented
        row = {"class": "undocumented" if _withheld(void, ref_of[s["id"]]) else CLASS_OF[s["type"]], "region": s["region"], "month": s["month"],
               "direction": s["direction"], "event_id": s["id"]}
        if causes is not None:
            ref = ref_of[s["id"]]
            if recorded:
                row["cause"] = causes[ref]
            row["evidence_docs"] = _documents(roles, ref, ("evidence",))
            row["distractor_docs"] = _documents(roles, ref, DISTRACTOR_ROLES)
        hard = bool(void) and ref_of[s["id"]] in void
        if hard:
            row["void_kind"] = void[ref_of[s["id"]]]["kind"]
            if causes is not None:
                row["void_docs"] = [{**doc, "part": role.removeprefix("void_")}
                                    for role in check_corpus.VOID_ROLES
                                    for doc in _documents(roles, ref_of[s["id"]], (role,))]
        asked = [_spec(f"dev-att-{number:04d}", "attribution", s, s["region"], s["month"], s["month"])]
        if s["scope"]:
            loc += 1
            cells = event_slots.scope_cells(s["scope"], s["region"], *map(int, s["month"].split("-")))
            months = sorted({month for _, month in cells})
            region = None if s["scope"] == "quarter_all_regions" else s["region"]
            asked.append(_spec(f"dev-loc-{loc:04d}", "localization", s, region, months[0], months[-1]))
        if hard_only:  # ids were given out above, so they are those of the full set
            asked = asked[:1] if hard else []
        for spec in asked:
            specs.append(spec)
            truth.append({"spec_id": spec.spec_id, **row})
    specs.sort(key=lambda x: x.spec_id)
    truth.sort(key=lambda x: x["spec_id"])
    if len({x.dedup_key() for x in specs}) != len(specs):
        raise ValueError("two questions are the same")
    return specs, truth


def read_written(folder: Path, plan: Mapping, void: Mapping | None = None) -> tuple[dict, list[dict]]:
    """``(causes, roles)`` of a finished corpus, after checking it again as a whole."""
    documents = eb2_corpus_hash.read_corpus(folder / "corpus", folder / "labels.jsonl")

    def rows(name):
        return [json.loads(x) for x in (folder / name).read_text(encoding="utf-8").splitlines()]

    labels = {r["doc_id"]: r for r in rows("labels.jsonl")}
    roles = rows("roles.jsonl")
    if sorted(r["doc_id"] for r in roles) != [name.removesuffix(".txt") for name, _ in documents]:
        raise ValueError("roles.jsonl does not name exactly the documents of the corpus")
    causes = json.loads((folder / "causes.json").read_text(encoding="utf-8"))
    docs = [{"file": f"{r['doc_id']}.txt", "role": r["role"], "slot": r["slot"],
             "regions": labels[r["doc_id"]]["regions"], "time_window": labels[r["doc_id"]]["time_window"],
             "text": (folder / "corpus" / f"{r['doc_id']}.txt").read_text(encoding="utf-8")}
            | ({"name": r["name"]} if "name" in r else {}) for r in roles]
    problems = check_corpus.check(docs, causes, slot_data(plan, void))
    if problems:
        raise ValueError(f"the corpus has {len(problems)} problems: " + "; ".join(problems[:5]))
    return causes, roles


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", required=True, type=Path)
    ap.add_argument("--written", type=Path, help="the --out directory of check_corpus.py")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--void", type=Path, help="the design of the hard questions")
    ap.add_argument("--hard-only", action="store_true", help="only the questions of the hard slots")
    args = ap.parse_args(argv)
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    if plan["split"] != "dev":
        ap.error("development plans only")
    if args.hard_only and not args.void:
        ap.error("--hard-only needs --void")
    void = json.loads(args.void.read_text(encoding="utf-8")) if args.void else None
    causes = roles = None
    if args.written:
        given = args.out / "slot_data.json"
        if given.exists() and json.loads(given.read_text(encoding="utf-8")) != slot_data(plan, void):
            ap.error("the slot data in --out is not this plan's")
        causes, roles = read_written(args.written, plan, void)
    specs, truth = build(plan, causes, roles, void, args.hard_only)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "question_specs.jsonl").write_text(
        "".join(s.model_dump_json() + "\n" for s in specs), encoding="utf-8")
    (args.out / "truth.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in truth), encoding="utf-8")
    (args.out / "slot_data.json").write_text(json.dumps(slot_data(plan, void), indent=1) + "\n", encoding="utf-8")
    print(f"{len(specs)} questions")
    return 0


if __name__ == "__main__":
    sys.exit(main())
