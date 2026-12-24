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

Harder forms: ``--design`` names a file with ``questions`` (``slot``, ``kind``
and, for localization over all regions and a calendar year, ``year``),
``withheld`` slots and, per slot, ``chains`` or ``indirect`` terms, which go
into the slot data. Only the listed questions are written; ``--data`` then
checks on the table that each localization answer is the largest deviation.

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
        asked = [_spec(f"{plan['split']}-att-{number:04d}", "attribution", s, s["region"], s["month"], s["month"])]
        if s["scope"]:
            loc += 1
            cells = event_slots.scope_cells(s["scope"], s["region"], *map(int, s["month"].split("-")))
            months = sorted({month for _, month in cells})
            region = None if s["scope"] == "quarter_all_regions" else s["region"]
            asked.append(_spec(f"{plan['split']}-loc-{loc:04d}", "localization", s, region, months[0], months[-1]))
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


def design_slot_data(plan: Mapping, design: Mapping) -> list[dict]:
    """The writer's slot data for a design of chains and indirect documents."""
    by_ref = refs(plan)
    named = set(design.get("withheld", [])) | set(design.get("slots", {}))
    if named - set(by_ref):
        raise ValueError("the design names a slot the plan does not have")
    rows = slot_data(plan)
    for row in rows:
        ref, slot = row["ref"], by_ref[row["ref"]]
        if ref in design.get("withheld", []):
            if slot["type"] != "documented":
                raise ValueError(f"{ref}: only a documented slot's reason can be withheld")
            row["class"] = "unexplained"
            del row["measure"], row["direction"]
        entry = design.get("slots", {}).get(ref, {})
        if set(entry) - {"chains", "indirect"}:
            raise ValueError(f"{ref}: chains or indirect")
        looks = list(entry.get("chains", []))
        if "indirect" in entry:
            looks.append(entry["indirect"])
        for item in looks:
            if item.get("real"):
                if row["class"] != "documented" or item != {"real": True, "final": "in_force"}:
                    raise ValueError(f"{ref}: the real chain of a documented slot ends in force")
                continue
            if item["measure"] != slot["metric"] or item["direction"] not in ("up", "down") \
                    or (slot["direction"] and item["direction"] != slot["direction"]):
                raise ValueError(f"{ref}: an arrangement looks like the cause: the question's measure, the data's way")
            if "group" not in item and item.get("final") != "not_in_force":
                raise ValueError(f"{ref}: any other chain ends not in force")
        row.update(entry)
    return rows


FORM_DOCS = ("evidence", "indirect")


def build_design(
    plan: Mapping, design: Mapping, causes: Mapping[str, str] | None = None, roles: list[Mapping] | None = None
) -> tuple[list[QuestionSpec], list[dict]]:
    """The listed questions of a design and their truth."""
    by_ref = refs(plan)
    slots = {r["ref"]: r for r in design_slot_data(plan, design)}
    full_specs, full_truth = build(plan)
    attribution = {t["event_id"]: s for s, t in zip(full_specs, full_truth) if s.kind == "attribution"}
    loc = sum(s.kind == "localization" for s in full_specs)  # new ids follow the plan's
    specs, truth = [], []
    for q in design["questions"]:
        ref, slot = q["slot"], by_ref[q["slot"]]
        if q["kind"] == "attribution":
            spec = attribution[slot["id"]]
        elif q["kind"] == "localization" and slot["direction"] and str(q["year"]) == slot["month"][:4]:
            loc += 1
            spec = _spec(f"{plan['split']}-loc-{loc:04d}", "localization", slot, None, f"{q['year']}-01", f"{q['year']}-12")
        else:
            raise ValueError(f"{ref}: attribution, or localization in the year of a slot with a change")
        row = {"spec_id": spec.spec_id,
               "class": "undocumented" if ref in design.get("withheld", []) else CLASS_OF[slot["type"]],
               "region": slot["region"], "month": slot["month"], "direction": slot["direction"],
               "event_id": slot["id"]}
        row["form"] = [k for k in ("chains", "indirect") if k in slots[ref]]
        if causes is not None:
            if (ref in causes) != (row["class"] == "documented"):
                raise ValueError(f"{ref}: causes must be given for exactly the documented slots")
            if ref in causes:
                row["cause"] = causes[ref]
            mine = [r for r in roles if r["slot"] == ref]
            proof = sorted(r["doc_id"] for r in mine
                           if r["role"] in FORM_DOCS or (r["role"] == "chain" and r["real"]))
            row["evidence_docs"] = [{"doc_id": i, "source_file": f"{i}.txt"} for i in proof]
            row["distractor_docs"] = _documents(roles, ref, DISTRACTOR_ROLES)
        specs.append(spec)
        truth.append(row)
    if len({x.dedup_key() for x in specs}) != len(specs):
        raise ValueError("two questions are the same")
    return specs, truth


def check_localization(specs: list[QuestionSpec], truth: list[dict], data: Path) -> list[dict]:
    """Each localization answer is the largest deviation on the table, by the
    spec's own statistic. Returns the lead over the runner-up."""
    import pandas as pd

    import measures

    table = pd.read_csv(data)
    out = []
    for spec, row in zip(specs, truth):
        if spec.kind != "localization":
            continue
        kept = table[table[spec.measure].notna()]
        cells = measures.cell_values(
            kept["region"].to_numpy(), kept["date"].str[:7].to_numpy(), kept[spec.measure].to_numpy(float),
            spec.aggregation, trim_share=spec.trim_share_each_tail)
        scope = [c for c in cells if spec.months.start <= c[1] <= spec.months.end
                 and spec.region in (None, c[0])]
        found = {c: measures.deviation(cells, c, years=spec.baseline.years, combine=spec.baseline.combine)
                 for c in scope}
        first, second = measures.rank(found)[:2]
        if first != (row["region"], row["month"]) or (found[first] > 0) != (row["direction"] == "up"):
            raise ValueError(f"{spec.spec_id}: the largest deviation is {first}")
        out.append({"spec_id": spec.spec_id, "cells": len(found), "first": first, "deviation": found[first],
                    "second": second, "second_deviation": found[second],
                    "ratio": measures.lead_ratio(found, first)})
    return out


def read_written(folder: Path, plan: Mapping, void: Mapping | None = None,
                 slots: list[dict] | None = None) -> tuple[dict, list[dict]]:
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
            | {k: r[k] for k in ("name", "step", "real", "terms") if k in r} for r in roles]
    problems = check_corpus.check(docs, causes, slot_data(plan, void) if slots is None else slots)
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
    ap.add_argument("--design", type=Path, help="chains, indirect documents and yearly localization")
    ap.add_argument("--data", type=Path, help="with --design: the table the localization answers are checked on")
    args = ap.parse_args(argv)
    if args.design and (args.void or args.hard_only):
        ap.error("--design does not go with --void or --hard-only")
    if args.data and not args.design:
        ap.error("--data needs --design")
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    if plan["split"] != "dev":
        ap.error("development plans only")
    if args.hard_only and not args.void:
        ap.error("--hard-only needs --void")
    void = json.loads(args.void.read_text(encoding="utf-8")) if args.void else None
    design = json.loads(args.design.read_text(encoding="utf-8")) if args.design else None
    writer = design_slot_data(plan, design) if design else slot_data(plan, void)
    causes = roles = None
    if args.written:
        given = args.out / "slot_data.json"
        if given.exists() and json.loads(given.read_text(encoding="utf-8")) != writer:
            ap.error("the slot data in --out is not this plan's")
        causes, roles = read_written(args.written, plan, slots=writer)
    specs, truth = (build_design(plan, design, causes, roles) if design
                    else build(plan, causes, roles, void, args.hard_only))
    if args.data:
        for r in check_localization(specs, truth, args.data):
            print(f"{r['spec_id']}: {r['first']} {r['deviation']:+.2%}, then {r['second']} "
                  f"{r['second_deviation']:+.2%}, ratio {r['ratio']:.2f} of {r['cells']} cells")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "question_specs.jsonl").write_text(
        "".join(s.model_dump_json() + "\n" for s in specs), encoding="utf-8")
    (args.out / "truth.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in truth), encoding="utf-8")
    (args.out / "slot_data.json").write_text(json.dumps(writer, indent=1) + "\n", encoding="utf-8")
    print(f"{len(specs)} questions")
    return 0


if __name__ == "__main__":
    sys.exit(main())
