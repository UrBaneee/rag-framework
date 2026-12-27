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

The writer works in batches (``batches`` in the slot data: at most 40
documents, each slot whole in one, the background labels given). ``--package``
makes the writer's directory, ``--review`` the reviewer's from the writer's
``out/``, ``--drafts`` counts drafts that are nearly a development document
(the writer's own check cannot, having none). A trial of a few slots:
``--subset s04,s07 --background 10`` with the same plan at every step.

Everything printed is pass or fail and counts. ``--show`` prints what failed,
which names events, regions and months: for the isolated session only.

Who runs what, in order. "Builder" is the isolated session that may see the
sealed material; writer and reviewer sessions each work alone in their folder.
``Q`` stands for ``formal_questions.py --plan <plan dir>/plan.json --out <set dir>``.

====  ========  ===============================================================
step  session   command
====  ========  ===============================================================
1     builder   ``event_slots.py --split test --seed <plan seed> --table-seed
                <base seed> --out <plan dir>``
2     builder   ``Q --package <writer>``
3     writer    ``check_corpus.py ... --status``, ``--batch N``, ``--done`` as
                BRIEF.md says; at the end ``--out out`` (as many sessions as
                it takes)
4     builder   ``formal_questions.py --drafts <writer>/drafts`` (near-copies of
                development documents; also between batches)
5     builder   ``Q --written <writer>/out --review <reviewer>``
6     reviewer  ``review_check.py --status``, ``--done`` as REVIEW_BRIEF.md says
                (as many sessions as it takes)
6b    builder   ``chain_blind.py --make <reader> --written <writer>/out
                <writer>/slot_data.json``
6c    reader    ``read_check.py --status``, ``--done`` as READ_BRIEF.md says; a
                session that has seen no other folder
6d    builder   ``chain_blind.py --compare <reader> --written <writer>/out
                <writer>/slot_data.json --review <reviewer>`` (after step 6)
7     builder   ``formal_questions.py --findings <reviewer> --written
                <writer>/out``: if it carries no finding, go to step 9
8     writer    fixes or disputes, ``check_corpus.py ... --responses``, removes
                ``out/`` and runs the final check again; then step 5, which
                takes the changes and disputes to the reviewer, and 6 to 7.
                If every finding is disputed and none upheld, step 7 carries
                nothing and the loop ends
9     builder   ``check_corpus.py --drafts <writer>/drafts --slots
                <set dir>/slot_data.json --pool dev --out <corpus dir> --redact``
10    builder   ``Q --written <corpus dir> --data <plan dir>/sales_data.csv``
====  ========  ===============================================================

Outside the writer's, reviewer's and reader's folders, steps 4, 5, 6b, 6d, 7, 9
and 10 print only pass or fail and counts.

    python formal_questions.py --plan <plan.json> --out <dir>
    python formal_questions.py --plan <plan.json> --out <dir> --written <corpus dir> --data <sales_data.csv>
"""

from __future__ import annotations

import argparse
import calendar
import hashlib
import json
import random
import shutil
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
import review_check  # noqa: E402

ENDINGS = ("cancelled", "moved", "restored_withdrawn")
DEV_CORPORA = tuple(_HERE / name for name in ("dev", "dev_hard", "dev_hard2", "dev_hard3"))
MOVE_AT_MOST = 6  # months
BATCH_AT_MOST = 40  # documents
BATCH_SLOTS_AT_MOST = 30  # of them for slots and tables; the rest is background
#: Background documents of the whole set by kind of label, and how many of them
#: take the form of a programme.
BACKGROUND_KINDS = {"pair": 40, "single": 40, "year": 8, "untimed": 22, "quarter_region": 30, "quarter_all": 20}
BACKGROUND_SCHEMES = 15
WORD_DOCUMENTS = 24  # background documents that must use each shared word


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


def _leaves_room(cell: tuple[str, str], cells: set, barred: set) -> bool:
    """Whether ``cell`` can be taken by a moved arrangement or a look-alike: a
    month with slots keeps a region where its ``other_region`` documents can be."""
    region, month = cell
    return not any(m == month for _, m in cells) or any(
        r != region and (r, month) not in cells | barred for r in check_corpus.REGIONS)


def _endings(events: list[Mapping], cells: set, barred: set, rng: random.Random) -> list[dict]:
    """One ending per event, the three as even as they go; a moved one with its month."""
    endings = [ENDINGS[i % len(ENDINGS)] for i in range(len(events))]
    free = []
    for e in events:
        later = [_later(e["month"], n) for n in range(1, MOVE_AT_MOST + 1)]
        free.append([m for m in later if int(m[:4]) <= max(check_corpus.YEARS) and (e["region"], m) not in cells])
    for _ in range(1000):
        rng.shuffle(endings)
        if all(ending != "moved" or months for ending, months in zip(endings, free)):
            out, taken = [], set(barred)
            for x, e, months in zip(endings, events, free):
                if x != "moved":
                    out.append({"ending": x})
                    continue
                room = [m for m in months if _leaves_room((e["region"], m), cells, taken)]
                if not room:
                    break
                out.append({"ending": x, "to_month": rng.choice(room)})
                taken.add((e["region"], out[-1]["to_month"]))
            else:
                barred |= taken
                return out
    raise ValueError("the moved arrangements do not fit")


def _look_alikes(event: Mapping, terms: Mapping, cells: set, used: set, barred: set,
                 rng: random.Random) -> list[dict]:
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
            choice = [c for c in alike[kind] if c not in cells and c not in used and _leaves_room(c, cells, barred)]
            if choice:
                break
        else:
            raise ValueError("no place for a look-alike")
        cell = rng.choice(choice)
        used.add(cell)
        barred.add(cell)
        out.append(formal_terms.term(terms, *cell))
    return out


def allot(rows: list[dict], rng: random.Random) -> None:
    """How many documents each slot gets, drawn the same way for every kind of
    slot (within the writing rules' ranges), so that a count tells nothing."""
    for row in rows:
        own = rng.choice((2, 3, 4))  # evidence and other_matter
        counts = {}
        for chain in row.get("chains", []):
            chain["links"] = rng.choice((2, 3) if chain.get("real") else (3, 4))
        if row["class"] == "documented" and "chains" in row:
            counts["evidence"] = 1
        counts["other_matter"] = own - counts.get("evidence", 0)
        counts |= {"other_time": 1, "other_region": 1}
        if "indirect" in row:
            counts |= {"indirect": 1, "look_alike": len(row["indirect"]["look_alikes"])}
        row["documents"] = counts


def _window(first: str, last: str) -> dict:
    return {"start": f"{first}-01", "end": check_corpus.month_window(last)["end"]}


def background_entries(kinds: Mapping[str, int], cells: set, rng: random.Random) -> list[dict]:
    """The labels of the background documents. ``pair``: two documents each on a
    region-month that is no slot; ``single``: one each on any other region-month."""
    months = [f"{y}-{m:02d}" for y in check_corpus.YEARS for m in range(1, 13)]
    every = [(r, m) for m in months for r in check_corpus.REGIONS]
    quarters = [(months[i], months[i + 2]) for i in range(0, len(months), 3)]
    pairs = rng.sample([c for c in every if c not in cells], kinds["pair"])
    singles = rng.sample([c for c in every if c not in pairs], kinds["single"])
    out = [([r], _window(m, m)) for r, m in pairs + pairs + singles]
    out += [(None, _window(f"{y}-01", f"{y}-12")) for y in list(check_corpus.YEARS)[:kinds["year"]]]
    out += [(None if i % 2 else [rng.choice(check_corpus.REGIONS)], None) for i in range(kinds["untimed"])]
    out += [([check_corpus.REGIONS[i % 5]], _window(*rng.choice(quarters))) for i in range(kinds["quarter_region"])]
    out += [(None, _window(*rng.choice(quarters))) for _ in range(kinds["quarter_all"])]
    rng.shuffle(out)
    entries = [{"id": f"b{i:03d}", "regions": regions, "time_window": window, "words": [], "scheme": False}
               for i, (regions, window) in enumerate(out, 1)]
    n = len(entries)
    for word in check_corpus.SHARED_WORDS:
        for e in rng.sample(entries, min(n, round(WORD_DOCUMENTS * n / 200))):
            e["words"].append(word)
    for e in rng.sample(entries, max(1, round(BACKGROUND_SCHEMES * n / 200))):
        e["scheme"] = True
    return entries


def batches(rows: list[dict], entries: list[dict], rng: random.Random) -> list[dict]:
    """Slots in a drawn order, each whole in one batch; the reference documents
    in the first; the background spread over all."""
    def size(row):
        return sum(row["documents"].values()) + sum(c["links"] for c in row.get("chains", []))

    order = rng.sample(rows, len(rows))
    out, used = [{"slots": [], "reference": 4}], 4
    for row in order:
        if used + size(row) > BATCH_SLOTS_AT_MOST:
            out.append({"slots": [], "reference": 0})
            used = 0
        out[-1]["slots"].append(row["ref"])
        used += size(row)
    by_ref = {r["ref"]: r for r in rows}
    total = [b["reference"] + sum(size(by_ref[r]) for r in b["slots"]) for b in out]
    for b in out:
        b["background"] = []
    for entry in entries:  # always to the smallest batch
        i = min(range(len(out)), key=lambda k: total[k])
        if total[i] >= BATCH_AT_MOST:
            out.append({"slots": [], "reference": 0, "background": []})
            total.append(0)
            i = len(out) - 1
        out[i]["background"].append(entry)
        total[i] += 1
    return [{"batch": i} | b for i, b in enumerate(out, 1)]


def slot_data(plan: Mapping, subset: list[str] | None = None, background: int | None = None) -> dict:
    """The writer's slot data. The same plan gives the same data.

    ``subset``: a trial with these slots only, with ``background`` background
    documents; each chosen slot is as in the full set."""
    if plan["split"] != "test" or len(plan["no_change"]) != event_slots.COUNTS["test"]["no_change"]:
        raise ValueError("a complete test plan is needed")
    rng = random.Random(f"design:{plan['seed']}:{plan['attempt']}")
    by_ref = dev_questions.refs(plan)
    rows = dev_questions.slot_data(plan)
    cells = {(s["region"], s["month"]) for s in by_ref.values()}
    if max(Counter(month for _, month in cells).values()) == len(formal_terms.REGIONS):
        # no region is left for those slots' other_region documents
        raise ValueError("a month holds a slot in every region")
    endings, barred = {}, set()
    for form in ("chain_applied", "chain_not_applied"):
        mine = [ref for ref, s in by_ref.items() if s.get("form") == form]
        endings |= dict(zip(mine, _endings([by_ref[ref] for ref in mine], cells, barred, rng)))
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
                "look_alikes": _look_alikes(s, plan["terms"], cells, used, barred, rng)}
    seed = f"{plan['seed']}:{plan['attempt']}"
    allot(rows, random.Random(f"counts:{seed}"))
    kinds = BACKGROUND_KINDS
    out = {"format": check_corpus.FORMAL_FORMAT, "reference": reference(plan["terms"])}
    if subset is not None:
        if not subset or set(subset) - {r["ref"] for r in rows} or background is None or background < 6:
            raise ValueError("a trial names slots of the plan and at least six background documents")
        rows = [r for r in rows if r["ref"] in subset]
        pairs = max(1, background // 5)
        kinds = {"pair": pairs, "single": background - 2 * pairs - 3, "year": 1, "untimed": 1,
                 "quarter_region": 1, "quarter_all": 0}
        out["subset"] = True
    entries = background_entries(kinds, cells, random.Random(f"background:{seed}"))
    out["batches"] = batches(rows, entries, random.Random(f"batches:{seed}"))
    out["slots"] = rows
    return out


def void_documents(links: list[Mapping]) -> list[str]:
    """Ids of the chain that ends not in force, without its last link: that one
    says how it ends, so citing it is right. The real chain stays evidence."""
    void = sorted((r for r in links if r["role"] == "chain" and not r["real"]), key=lambda r: r["step"])
    return sorted(r["doc_id"] for r in void[:-1])


def build(plan: Mapping, causes: Mapping[str, str], roles: list[Mapping],
          subset: list[str] | None = None) -> tuple[list, list[dict]]:
    """``(specs, truth rows)`` of the finished corpus, or of a trial's slots."""
    by_ref = dev_questions.refs(plan)
    ref_of = {s["id"]: ref for ref, s in by_ref.items()}
    chosen = set(by_ref) if subset is None else set(subset)
    documented = {ref for ref, s in by_ref.items() if s["type"] == "documented" and ref in chosen}
    if set(causes) != documented:
        raise ValueError("causes must be given for exactly the documented slots")
    specs, rows = dev_questions.build(plan)
    kept = [(s, r) for s, r in zip(specs, rows) if ref_of[r["event_id"]] in chosen]
    specs, rows = [s for s, _ in kept], [r for _, r in kept]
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
    number, problems = check_corpus._finished(folder, writer["slots"], writer["reference"],
                                              not writer.get("subset"))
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
        "background": check_corpus.BACKGROUND if not writer.get("subset") else (
            (sum(len(b["background"]) for b in writer["batches"]),) * 2),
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


def planned(writer: Mapping) -> Counter:
    """Documents by role as allotted."""
    out = Counter()
    for row in writer["slots"]:
        out.update(row["documents"])
        out["chain"] += sum(c["links"] for c in row.get("chains", []))
    out["reference"] = sum(b["reference"] for b in writer["batches"])
    out["background"] = sum(len(b["background"]) for b in writer["batches"])
    return out


def _empty(folder: Path) -> None:
    if folder.exists() and any(folder.iterdir()):
        raise ValueError("the directory is not empty")
    folder.mkdir(parents=True, exist_ok=True)


def writer_package(writer: Mapping, folder: Path) -> None:
    """The writer's directory: the brief, the check and the slot data, nothing else."""
    _empty(folder)
    for name in ("BRIEF.md", "check_corpus.py"):
        shutil.copyfile(_HERE / "writing" / name, folder / name)
    (folder / "slot_data.json").write_text(json.dumps(writer, indent=1) + "\n", encoding="utf-8")


def _jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def _draft_of(documents: Path, drafts: Path) -> dict[str, str]:
    """``{document file: draft file}``, told apart by their text."""
    by_text = {p.read_text(encoding="utf-8").strip(): p.name for p in drafts.glob("*.txt")}
    return {p.name: by_text[p.read_text(encoding="utf-8").strip()] for p in documents.glob("*.txt")
            if p.read_text(encoding="utf-8").strip() in by_text}


def _rename(text: str, names: Mapping[str, str]) -> str:
    for old in sorted(names, key=len, reverse=True):
        text = text.replace(old, names[old])
    return text


def _answered(home: Path) -> tuple[dict, dict]:
    """``(carried.json, latest response by id)``; the last round must be answered."""
    carried = json.loads((home / "carried.json").read_text(encoding="utf-8")) if (home / "carried.json").exists() \
        else {"ids": [], "last": []}
    responses = {r["id"]: r for r in _jsonl(home / "responses.jsonl")}
    if carried["last"]:
        round_ = [f for f in _jsonl(home / "review_findings.jsonl") if f["id"] in carried["last"]]
        problems = check_corpus.response_problems(
            round_, [r for i, r in responses.items() if i in carried["last"]],
            check_corpus.draft_state(home / "drafts") != carried["state"])
        if problems:
            raise ValueError(f"the writer has not answered the findings: {len(problems)} problems")
    return carried, responses


def review_package(written: Path, writer: Mapping, folder: Path) -> dict:
    """The reviewer's directory from the writer's ``out/``: what REVIEW_BRIEF.md
    names. A second time, the changed documents and the disputes go into it; the
    notes of what has not changed stay."""
    home = written.parent
    update = (folder / "REVIEW_BRIEF.md").exists()
    if not update:
        _empty(folder)
    old = {p.name: p.read_bytes() for p in (folder / "documents").glob("*.txt")} if update else {}
    new = {p.name: p.read_bytes() for p in (written / "corpus").glob("*.txt")}
    disputes = []
    if update:
        if (home / "drafts").exists() and len(_draft_of(written / "corpus", home / "drafts")) != len(new):
            raise ValueError("out/ is not what drafts/ holds: run the final check again")
        _, responses = _answered(home)
        ids = json.loads((home / "ids.json").read_text(encoding="utf-8"))
        names = {draft: f"{doc_id}.txt" for draft, doc_id in ids.items()}
        sent = {d["id"] for d in _jsonl(folder / "disputes.jsonl")}
        for f in _jsonl(home / "review_findings.jsonl"):
            r = responses.get(f["id"])
            if r and r["action"] == "disputed" and f["id"] not in sent:
                disputes.append({"id": f["id"], "file": names.get(f["file"]), "ref": f.get("ref"),
                                 "problem": f["problem"], "note": _rename(f["note"], names),
                                 "writer_reason": _rename(r["reason"], names)})
    for name in ("REVIEW_BRIEF.md", "review_check.py"):
        shutil.copyfile(_HERE / "writing" / name, folder / name)
    (folder / "documents").mkdir(exist_ok=True)
    for name in set(old) - set(new):
        (folder / "documents" / name).unlink()
    for name, data in new.items():
        (folder / "documents" / name).write_bytes(data)
    slots = [{k: v for k, v in row.items() if k != "documents"} for row in writer["slots"]]
    for row in slots:
        if "chains" in row:
            row["chains"] = [{k: v for k, v in c.items() if k != "links"} for c in row["chains"]]
    (folder / "slot_data.json").write_text(
        json.dumps({"reference": writer["reference"], "slots": slots}, indent=1) + "\n", encoding="utf-8")
    shutil.copyfile(written / "causes.json", folder / "causes.json")
    changed = {n for n in set(old) & set(new) if old[n] != new[n]}
    gone = changed | (set(old) - set(new))
    if gone and (folder / "notes.jsonl").exists():  # a changed document needs a new note
        kept = [x for x in (folder / "notes.jsonl").read_text(encoding="utf-8").splitlines()
                if x.strip() and not any(f'"{name}"' in x for name in gone)]
        (folder / "notes.jsonl").write_text("".join(x + "\n" for x in kept), encoding="utf-8")
    if disputes:
        with (folder / "disputes.jsonl").open("a", encoding="utf-8") as out:
            out.writelines(json.dumps(d) + "\n" for d in disputes)
    return {"documents": len(new), "changed": len(changed), "added": len(set(new) - set(old)) if update else 0,
            "removed": len(set(old) - set(new)), "disputes": len(disputes)}


def carry_findings(folder: Path, written: Path) -> dict:
    """The reviewer's findings, and disputed ones it upheld, into the writer's
    directory under the draft file names. Only a finished review is carried."""
    home = written.parent
    review = review_check.Review(folder)
    if review.next()[0] != "nothing" or review.problems or review.finding_problems():
        raise ValueError("the review is not finished")
    carried, _ = _answered(home)
    names = _draft_of(folder / "documents", home / "drafts")
    if len(names) != len(review.documents):
        raise ValueError("drafts/ has changed since the reviewer's documents were made")
    ids = dict(names) | {k.removesuffix(".txt"): v for k, v in names.items()}
    found = []
    for line, f in enumerate(review.findings, 1):
        key = "F" + hashlib.sha1(f"{line}:{json.dumps(f, sort_keys=True)}".encode()).hexdigest()[:8]
        found.append((key, f, f["note"]))
    for d in review.disputes:
        v = review.verdicts[d["id"]]
        if v["upheld"]:
            f = {"file": d["file"], "ref": d.get("ref"), "problem": d["problem"], "sure": True}
            found.append((d["id"] + "+", f, v["reason"]))
    new = [{"id": key, "file": names.get(f["file"]) if f["file"] else None, "ref": f.get("ref"),
            "problem": f["problem"], "sure": f["sure"], "note": _rename(note, ids)}
           for key, f, note in found if key not in carried["ids"]]
    if new:
        with (home / "review_findings.jsonl").open("a", encoding="utf-8") as out:
            out.writelines(json.dumps(f) + "\n" for f in new)
    carried = {"ids": carried["ids"] + [f["id"] for f in new], "last": [f["id"] for f in new],
               "state": check_corpus.draft_state(home / "drafts")}
    (home / "carried.json").write_text(json.dumps(carried) + "\n", encoding="utf-8")
    return {"findings carried": len(new), "of them upheld disputes": sum(f["id"].endswith("+") for f in new),
            "doubts": sum(not f["sure"] for f in new)}


def _run(args) -> list[str]:
    if args.drafts:
        docs = [{"role": "draft", "text": p.read_text(encoding="utf-8")} for p in sorted(args.drafts.glob("*.txt"))]
        found = copied(docs)
        if found:
            raise ValueError(f"{found} drafts are nearly the same as a development document")
        return [f"drafts compared with the development corpora: {len(docs)}, none nearly the same"]
    if args.findings:
        return [f"{k}: {n}" for k, n in carry_findings(args.findings, args.written).items()]
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    subset = args.subset.split(",") if args.subset else None
    writer = slot_data(plan, subset, args.background)
    args.out.mkdir(parents=True, exist_ok=True)
    given = args.out / "slot_data.json"
    if given.exists() and json.loads(given.read_text(encoding="utf-8")) != writer:
        raise ValueError("the slot data in --out is not this plan's")
    given.write_text(json.dumps(writer, indent=1) + "\n", encoding="utf-8")
    if args.package:
        writer_package(writer, args.package)
        roles = planned(writer)
        return [f"writer's directory made; documents allotted: {sum(roles.values())}"] + [
            f"{k}: {n}" for k, n in sorted(roles.items())] + [
            "batches: " + ", ".join(str(b["reference"] + len(b["background"]) + sum(
                sum(r["documents"].values()) + sum(c["links"] for c in r.get("chains", []))
                for r in writer["slots"] if r["ref"] in b["slots"])) for b in writer["batches"])]
    if args.review:
        if not args.written:
            raise ValueError("--review needs --written")
        counts = review_package(args.written, writer, args.review)
        return ["reviewer's directory written"] + [f"{k}: {n}" for k, n in counts.items()]
    if not args.written:
        load = writing_load(writer)
        low, high = (sum(x[i] for x in load.values()) for i in (0, 1))
        return [f"slots: {len(writer['slots'])}"] + [f"{k}: {a}-{b}" for k, (a, b) in load.items()] + [
            f"documents to write: {low}-{high}"]
    causes, docs = read_written(args.written, writer)
    found = copied(docs)
    if found:
        raise ValueError(f"{found} documents are nearly the same as a development document")
    specs, truth = build(plan, causes, docs, subset)
    if args.data:
        dev_questions.check_localization(specs, truth, args.data)
    (args.out / "question_specs.jsonl").write_text(
        "".join(s.model_dump_json() + "\n" for s in specs), encoding="utf-8")
    _write_jsonl(args.out / "truth.jsonl", truth)
    return [f"documents: {len(docs)}"] + summary(writer, specs, truth)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--written", type=Path, help="the finished corpus, public pool included")
    ap.add_argument("--data", type=Path, help="with --written: the table the localization answers are checked on")
    ap.add_argument("--subset", help="a trial: comma-separated slots of the plan")
    ap.add_argument("--background", type=int, help="with --subset: how many background documents")
    ap.add_argument("--package", type=Path, help="also make the writer's directory here")
    ap.add_argument("--review", type=Path, help="with --written: make the reviewer's directory here")
    ap.add_argument("--findings", type=Path, help="with --written: carry the findings of this reviewer's directory")
    ap.add_argument("--drafts", type=Path, help="only count drafts that are nearly a development document")
    ap.add_argument("--show", action="store_true", help="on failure, say what failed (names slots)")
    args = ap.parse_args(argv)
    if args.findings and not args.written:
        ap.error("--findings needs --written")
    if not (args.drafts or args.findings) and not (args.plan and args.out):
        ap.error("--plan and --out, or --drafts, or --findings")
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
