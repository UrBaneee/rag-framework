#!/usr/bin/env python3
"""The formal question set: writer slot data, question specs and truth (#126).

From a test plan (``event_slots.py --split test``), which already says how each
event is told (``form``) and with which internal terms:

* ``slot_data.json``: what the isolated writer and reviewer get. The reference
  tables (supply groups, trading calendars) and, per region and month, the
  recorded measure and direction, the chains with how each ends, or the terms of
  an indirect reason and of its two look-alikes. No ids, magnitudes,
  localization membership or forms by name.
* With ``--written`` (the finished corpus of ``check_corpus.py --pool``):
  ``question_specs.jsonl`` (80 attribution, 20 localization) and ``truth.jsonl``.
  A truth row has ``form`` (chain_applied, chain_not_applied, indirect or
  no_change); the two questions of an event share ``event_id``. These two fields
  are what maeda-dabstep's statistics group by. ``void_docs`` (#128, appendix
  SS.30; empty where there is none) lists the documents of the event's
  arrangement that ends not in force, all but its last, which says so.

The corpus is checked again as a whole, and its new documents are compared with
every development corpus: none may be nearly the same text. With ``--data`` each
localization answer must be the largest deviation on the table.

Everything printed is pass or fail and counts. ``--show`` prints what failed,
which names events, regions and months: for the isolated session only.

Order of work for the isolated session that builds the set:

1. ``event_slots.py --split test --seed <plan seed> --table-seed <base seed> --out <plan dir>``
2. ``formal_questions.py --plan <plan dir>/plan.json --out <set dir>``
3. The writer, alone in a directory with ``writing/BRIEF.md``,
   ``writing/check_corpus.py`` and ``<set dir>/slot_data.json``.
4. The reviewer, alone with ``writing/REVIEW_BRIEF.md``, the ``corpus/`` of the
   writer's ``out/`` as ``documents/``, ``slot_data.json`` and ``causes.json``.
5. ``writing/check_corpus.py --drafts <writer>/drafts --slots <set dir>/slot_data.json
   --pool dev --out <corpus dir> --redact``
6. ``formal_questions.py --plan <plan dir>/plan.json --out <set dir>
   --written <corpus dir> --data <plan dir>/sales_data.csv``

    python formal_questions.py --plan <plan.json> --out <dir>
    python formal_questions.py --plan <plan.json> --out <dir> --written <corpus dir> --data <sales_data.csv>
"""

from __future__ import annotations

import argparse
import calendar
import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Mapping

_HERE = Path(__file__).resolve().parent
for _p in (str(_HERE), str(_HERE / "writing")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import check_corpus  # noqa: E402
import dev_questions  # noqa: E402
import event_slots  # noqa: E402
import formal_terms  # noqa: E402

ENDINGS = ("cancelled", "moved", "restored_withdrawn")
DEV_CORPORA = tuple(_HERE / name for name in ("dev", "dev_hard", "dev_hard2", "dev_hard3"))
MOVE_AT_MOST = 6  # months


def _later(month: str, n: int) -> str:
    year, m = map(int, month.split("-"))
    i = year * 12 + m - 1 + n
    return f"{i // 12}-{i % 12 + 1:02d}"


def _date(month: str, day: int) -> str:
    year, m = map(int, month.split("-"))
    return f"{day} {calendar.month_name[m]} {year}"


def reference(terms: Mapping) -> dict:
    """The tables the reference documents give, as the writer reads them."""
    groups, cal = terms["groups"], terms["calendar"]
    change = int(groups["new_from"][:4])

    def directory(order, start, end):
        return {"in_force_from": start, "in_force_to": end,
                "supply_groups": {str(i): region for i, region in enumerate(order, 1)}}

    def months(first):
        return {str(i + 1): calendar.month_name[(first - 1 + i) % 12 + 1] for i in range(12)}

    a, b = cal["old_first_month"], cal["new_first_month"]
    return {
        "depots": dict(check_corpus.DEPOTS),
        "directories": [
            directory(groups["old"], _date("2017-01", 1), _date(f"{change - 1}-12", 31)),
            directory(groups["new"], _date(f"{change}-01", 1), None)],
        "calendars": [
            {"trading_years": "trading years 2017 to 2020", "named_after": "the calendar year in which it ENDS",
             "periods": months(a)},
            {"trading_years": "from trading year 2021", "named_after": "the calendar year in which it BEGINS",
             "periods": months(b)}],
        "no_period": {"from": f"{calendar.month_name[a]} 2020", "to": f"{calendar.month_name[b - 1]} 2021"},
    }


def _endings(events: list[Mapping], cells: set, rng: random.Random) -> list[dict]:
    """One ending per event, the three as even as they go; a moved one with its month."""
    endings = [ENDINGS[i % len(ENDINGS)] for i in range(len(events))]
    free = []
    for e in events:
        later = [_later(e["month"], n) for n in range(1, MOVE_AT_MOST + 1)]
        free.append([m for m in later if int(m[:4]) <= max(check_corpus.YEARS) and (e["region"], m) not in cells])
    for _ in range(1000):
        rng.shuffle(endings)
        if all(ending != "moved" or months for ending, months in zip(endings, free)):
            return [{"ending": x} | ({"to_month": rng.choice(months)} if x == "moved" else {})
                    for x, months in zip(endings, free)]
    raise ValueError("the moved arrangements do not fit")


def _look_alikes(event: Mapping, terms: Mapping, cells: set, used: set, rng: random.Random) -> list[dict]:
    """Two sets of terms that share two of group, year and period with the
    event's and resolve to a region and month that are no slot: one with another
    group and one of another year. Where one of the two has no place left, the
    other kind stands in, or another period of the same group and year."""
    own = formal_terms.term(terms, event["region"], event["month"])
    alike: dict[str, list] = {"group": [], "year": [], "period": []}
    for year in check_corpus.YEARS:
        for m in range(1, 13):
            for region in formal_terms.REGIONS:
                cell = (region, f"{year}-{m:02d}")
                found = formal_terms.term(terms, *cell)
                differs = [k for k in alike if found and found[k] != own[k]]
                if len(differs) == 1:
                    alike[differs[0]].append(cell)
    out = []
    for order in (("group", "year", "period"), ("year", "group", "period")):
        for kind in order:
            choice = [c for c in alike[kind] if c not in cells and c not in used]
            if choice:
                break
        else:
            raise ValueError("no place for a look-alike")
        cell = rng.choice(choice)
        used.add(cell)
        out.append(formal_terms.term(terms, *cell))
    return out


def slot_data(plan: Mapping) -> dict:
    """The writer's slot data. The same plan gives the same data."""
    if plan["split"] != "test" or len(plan["no_change"]) != event_slots.COUNTS["test"]["no_change"]:
        raise ValueError("a complete test plan is needed")
    rng = random.Random(f"design:{plan['seed']}:{plan['attempt']}")
    by_ref = dev_questions.refs(plan)
    rows = dev_questions.slot_data(plan)
    cells = {(s["region"], s["month"]) for s in by_ref.values()}
    endings = {}
    for form in ("chain_applied", "chain_not_applied"):
        mine = [ref for ref, s in by_ref.items() if s.get("form") == form]
        endings |= dict(zip(mine, _endings([by_ref[ref] for ref in mine], cells, rng)))
    used: set = set()
    for row in rows:
        ref, s = row["ref"], by_ref[row["ref"]]
        form = s.get("form")
        if form in ("chain_applied", "chain_not_applied"):
            void = {"measure": s["metric"], "direction": s["direction"], "final": "not_in_force"} | endings[ref]
            real = [{"real": True, "final": "in_force"}] if form == "chain_applied" else []
            row["chains"] = real + [void]
        elif form == "indirect":
            row["indirect"] = formal_terms.term(plan["terms"], s["region"], s["month"]) | {
                "measure": s["metric"], "direction": s["direction"],
                "look_alikes": _look_alikes(s, plan["terms"], cells, used, rng)}
    return {"format": check_corpus.FORMAL_FORMAT, "reference": reference(plan["terms"]), "slots": rows}


def void_documents(links: list[Mapping]) -> list[str]:
    """Ids of the chain that ends not in force, without its last link: that one
    says how it ends, so citing it is right. The real chain stays evidence."""
    void = sorted((r for r in links if r["role"] == "chain" and not r["real"]), key=lambda r: r["step"])
    return sorted(r["doc_id"] for r in void[:-1])


def build(plan: Mapping, causes: Mapping[str, str], roles: list[Mapping]) -> tuple[list, list[dict]]:
    """``(specs, truth rows)`` of the finished corpus."""
    by_ref = dev_questions.refs(plan)
    ref_of = {s["id"]: ref for ref, s in by_ref.items()}
    documented = {ref for ref, s in by_ref.items() if s["type"] == "documented"}
    if set(causes) != documented:
        raise ValueError("causes must be given for exactly the documented slots")
    specs, rows = dev_questions.build(plan)
    truth = []
    for row in rows:
        ref = ref_of[row["event_id"]]
        mine = [r for r in roles if r["slot"] == ref]
        proof = sorted(r["doc_id"] for r in mine
                       if r["role"] in dev_questions.FORM_DOCS or (r["role"] == "chain" and r["real"]))
        if bool(proof) != (ref in documented):
            raise ValueError("evidence documents must be those of exactly the documented slots")
        out = row | {"form": by_ref[ref].get("form", "no_change")}
        if ref in documented:
            out["cause"] = causes[ref]
        out["evidence_docs"] = [{"doc_id": i, "source_file": f"{i}.txt"} for i in proof]
        out["distractor_docs"] = dev_questions._documents(roles, ref, dev_questions.DISTRACTOR_ROLES)
        out["void_docs"] = [{"doc_id": i, "source_file": f"{i}.txt"} for i in void_documents(mine)]
        truth.append(out)
    return specs, truth


def copied(docs: list[Mapping], corpora=DEV_CORPORA) -> int:
    """Documents that are not of the public pool but nearly the same as a development document."""
    def digest(text):
        return hashlib.sha256((text.strip() + "\n").encode("utf-8")).hexdigest()

    old, public = {}, set()
    for i, folder in enumerate(corpora):  # the first is the public pool's corpus
        for path in sorted((folder / "corpus").glob("*.txt")):
            text = path.read_text(encoding="utf-8")
            old[digest(text)] = check_corpus._shingles(text)
            if not i:
                public.add(digest(text))
    found = 0
    for d in docs:
        if d["role"] == "background" and digest(d["text"]) in public:
            continue
        mine = check_corpus._shingles(d["text"])
        found += any(mine and x and len(mine & x) / len(mine | x) > 0.5 for x in old.values())
    return found


def read_written(folder: Path, writer: Mapping) -> tuple[dict, list[dict]]:
    """``(causes, documents with their roles)`` of a finished corpus, after checking it as a whole."""
    number, problems = check_corpus._finished(folder, writer["slots"], writer["reference"])
    if problems:
        raise ValueError(f"the corpus has {len(problems)} problems: " + "; ".join(problems))
    docs, causes = check_corpus.read_base(folder)
    return causes, docs


def writing_load(writer: Mapping) -> dict[str, tuple[int, int]]:
    """Fewest and most documents the writer's rules allow, by kind."""
    rows = writer["slots"]
    chains = [c for r in rows for c in r.get("chains", [])]
    real = sum(bool(c.get("real")) for c in chains)
    indirect = sum("indirect" in r for r in rows)
    evidence = sum(r["class"] == "documented" and "indirect" not in r and "chains" not in r for r in rows)
    looks = sum(len(r["indirect"]["look_alikes"]) for r in rows if "indirect" in r)
    out = {
        "on the slot's own region and month (evidence, other_matter)": (2 * len(rows), 4 * len(rows)),
        "other_time and other_region": (2 * len(rows), 2 * len(rows)),
        "chain links": (2 * real + 3 * (len(chains) - real), 3 * real + 4 * (len(chains) - real)),
        "indirect and look_alike": (indirect + looks, indirect + looks),
        "reference": (4, 4),
        "background": check_corpus.BACKGROUND,
    }
    if evidence:
        raise ValueError("a documented slot without a form")
    return out


def summary(writer: Mapping, specs: list, truth: list[dict]) -> list[str]:
    kinds = Counter(s.kind for s in specs)
    lines = [f"questions: {len(specs)} ({', '.join(f'{k} {n}' for k, n in sorted(kinds.items()))})"]
    for kind in sorted(kinds):
        forms = Counter(t["form"] for s, t in zip(specs, truth) if s.kind == kind)
        lines.append(f"{kind} by form: " + ", ".join(f"{k} {n}" for k, n in sorted(forms.items())))
    return lines


def _write_jsonl(path: Path, rows) -> None:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def _run(args) -> list[str]:
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    writer = slot_data(plan)
    args.out.mkdir(parents=True, exist_ok=True)
    given = args.out / "slot_data.json"
    if given.exists() and json.loads(given.read_text(encoding="utf-8")) != writer:
        raise ValueError("the slot data in --out is not this plan's")
    given.write_text(json.dumps(writer, indent=1) + "\n", encoding="utf-8")
    if not args.written:
        load = writing_load(writer)
        low, high = (sum(x[i] for x in load.values()) for i in (0, 1))
        return [f"slots: {len(writer['slots'])}"] + [f"{k}: {a}-{b}" for k, (a, b) in load.items()] + [
            f"documents to write: {low}-{high}"]
    causes, docs = read_written(args.written, writer)
    found = copied(docs)
    if found:
        raise ValueError(f"{found} documents are nearly the same as a development document")
    specs, truth = build(plan, causes, docs)
    if args.data:
        dev_questions.check_localization(specs, truth, args.data)
    (args.out / "question_specs.jsonl").write_text(
        "".join(s.model_dump_json() + "\n" for s in specs), encoding="utf-8")
    _write_jsonl(args.out / "truth.jsonl", truth)
    return [f"documents: {len(docs)}"] + summary(writer, specs, truth)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--written", type=Path, help="the finished corpus, public pool included")
    ap.add_argument("--data", type=Path, help="with --written: the table the localization answers are checked on")
    ap.add_argument("--show", action="store_true", help="on failure, say what failed (names slots)")
    args = ap.parse_args(argv)
    if args.data and not args.written:
        ap.error("--data needs --written")
    try:
        lines = _run(args)
    except Exception as exc:
        if args.show:
            raise
        print(f"failed ({type(exc).__name__}); --show says why, to the isolated session only")
        return 1
    print("\n".join(["passed"] + lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
