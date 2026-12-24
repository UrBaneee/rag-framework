#!/usr/bin/env python3
"""Check the drafts of the event benchmark's documents and, if they pass, build the corpus.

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

A slot row may carry ``chains`` (arrangements told in three or four dated
documents, of which only the last says whether it applied) or ``indirect`` (the
documents name a supply group, trading year and period, not a region or month).
Their roles are ``chain``, ``indirect``, ``look_alike`` and ``reference``.
``--drop doc_NNNN ...`` (with ``--base``) leaves single base documents out.

The formal set's slot data is an object ``{"format", "reference", "slots"}``
instead of a list. Its rules are stricter (names of the development set are
refused, the reference documents must give exactly its tables, every chain ends
as ``ending`` says, each look-alike uses the terms listed for it).
``--pool DIR`` adds the background documents of a finished corpus (the public
pool) after the drafts have passed, and writes the combined corpus with all ids
drawn anew. ``--built DIR`` checks a finished corpus again, as a whole.
``--redact`` prints only pass or fail and counts: no file, slot, region, month
or name.

    python3 check_corpus.py --drafts drafts --slots slot_data.json --out out --pool <public corpus>
    python3 check_corpus.py --built out --slots slot_data.json --redact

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
TERM_ROLES = ("indirect", "look_alike")
ROLES = ("evidence", "other_matter", "other_time", "other_region", *VOID_ROLES, "chain", *TERM_ROLES,
         "reference", "background")
EXTRA_KEYS = {"void_notice": ("name",), "void_record": ("name",), "chain": ("name", "step", "real"),
              "indirect": ("name", "terms"), "look_alike": ("name", "terms")}
NO_SLOT = ("background", "reference")
LENGTH = {role: (120, 300) for role in ROLES} | {role: (100, 300) for role in ("background", "chain", "reference")}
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


FORMAL_FORMAT = "eventbench2.formal_slots/1"
#: The company's depot towns. Facts of the company, as the public background
#: documents use them: the formal set keeps them.
DEPOTS = {"Central": "Dunmore Junction", "East": "Brackwater", "North": "Hallerton", "South": "Marl Bend",
          "West": "Tolliver"}
_DEPOT_WORDS = r"(?i)\b(Dunmore|Brackwater|Hallerton|Marl Bend|Tolliver)\b"
#: Capitalised words that can stand before "depot" without being its name.
_NOT_A_NAME = {"a", "all", "an", "and", "another", "any", "at", "both", "but", "by", "dear", "each", "every", "for",
               "from", "her", "his", "home", "if", "in", "its", "last", "my", "new", "next", "no", "of", "old", "on",
               "one", "only", "or", "other", "our", "same", "some", "that", "the", "their", "this", "to", "when",
               "which", "whose", "your",
               "company", "group", "head", "local", "main", "regional", "supply"} | {r.lower() for r in REGIONS} | {m.lower() for m in _MONTH_NAMES}
#: Names the development documents use, refused in the formal set.
RESERVED_NAMES = (
    "Alder Extra", "Anvil Minimum", "Badger Ration", "Breakwater", "Cinder Path", "Copperfield",
    "Cormorant Double", "Curlew Minimum", "Damson Limit", "Dormouse Share", "Finch Sixes", "Gannet Minimum",
    "Harbour Case", "Hornbeam Large Pack", "Ibex Share", "Kestrel", "Kingfisher Threes", "Lantern Notice",
    "Lapwing Short Pack", "Larkspur", "Linnet Cap", "Magnolia Minimum", "Maple Fives", "Marten Limit",
    "Nightjar Limit", "Otter Twofold", "Pared Set", "Pewter Ceiling", "Plover Sixes", "Rowan Case",
    "Saffron Step", "Silver Pine", "Siskin Share", "Sycamore Trays", "Teasel Holdback", "Tessera",
    "Thimble Case", "Walnut Trio")
FORMAL_FORBIDDEN = {
    "a slot's number": r"\bs\d{2}\b",
    "a name of the development documents": r"(?i)\b(" + "|".join(RESERVED_NAMES) + r")\b",
}


def _depot_problem(text: str) -> str | None:
    """A depot name that is not the company's, or one given to another region."""
    flat = " ".join(text.split())
    known = {name.lower() for name in DEPOTS.values()}
    named = re.findall(r"\b((?:[A-Z][a-z]+ )?[A-Z][a-z]+) (?:depot|Depot)\b", flat)
    named += re.findall(r"\b[Dd]epot (?:at|in|of) ((?:[A-Z][a-z]+ )?[A-Z][a-z]+)\b", flat)
    for found in named:
        words = found.split()
        while words and words[0].lower() in _NOT_A_NAME:
            words = words[1:]
        said = " ".join(words).lower()
        if words and not any(said == k or said.endswith(" " + k) for k in known):
            return f"not one of the company's depot names: {' '.join(words)!r}"
    for region, name in DEPOTS.items():
        others = "|".join(r for r in REGIONS if r != region)
        if re.search(rf"\b{name}(?: depot| office)?(?:,| in| of| for| \()? ?(?:the )?({others}) region\b", flat) \
                or re.search(rf"\b({others}) region(?:'s)? (?:depot (?:at |in |of )?)?{name}\b", flat):
            return f"{name} is the depot of the {region} region"
    return None


def parse_slot_data(data) -> tuple[list[dict], dict | None]:
    """``(slots, reference)``: a list of slots, or the formal set's object."""
    if isinstance(data, list):
        return data, None
    if data.get("format") != FORMAL_FORMAT:
        raise ValueError("slot data is a list, or the formal set's object")
    return data["slots"], data["reference"]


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


def _dated(text: str) -> dt.date | None:
    """The first full date of a text, "D Month YYYY": the date of the document."""
    found = re.search(rf"\b(\d{{1,2}}) ({'|'.join(_MONTH_NAMES)}) (\d{{4}})\b", " ".join(text.split()))
    return dt.date(int(found[3]), _MONTH_NAMES.index(found[2]) + 1, int(found[1])) if found else None


def _names(text: str, name: str) -> bool:
    return " ".join(name.split()).lower() in " ".join(text.split()).lower()


def _chain_problem(d: dict, slot: dict) -> str | None:
    """What is wrong with one link of a chain."""
    region, month, window = slot["region"], slot["month"], d["time_window"]
    if d["regions"] != [region] or window is None:
        return "a chain link is labelled with the slot's region and a time window"
    start, end = str(window["start"]), str(window["end"])
    if not (start.endswith("-01") and start[:7] < month and end >= month_window(month)["end"]
            and end == month_window(end[:7])["end"]):
        return "a chain link's window runs from the month it is dated in to the last month it names"
    dated = _dated(d["text"])
    if dated is None or f"{dated:%Y-%m}" != start[:7]:
        return "a chain link gives its date first, as D Month YYYY, in the month its window starts"
    if not _names(d["text"], d["name"]):
        return f"the text must name the arrangement, {d['name']!r}"
    if d["step"] == 1 and any(x not in d["text"] for x in (region, _MONTH_NAMES[int(month[5:]) - 1], month[:4])):
        return "the first link names its region, month and year"
    return None


def _term_problem(d: dict, slot: dict, slot_cells: set) -> str | None:
    """What is wrong with a document that speaks in internal terms."""
    terms, text = d["terms"], d["text"]
    if d["regions"] is not None or d["time_window"] is not None:
        return "a document in internal terms has null regions and a null time window"
    if set(terms) != {"group", "year", "period", "region", "month"}:
        return "terms are group, year, period, region, month"
    for phrase in (f"supply group {terms['group']}", f"trading year {terms['year']}", f"period {terms['period']}"):
        if not re.search(rf"(?i)\b{phrase}\b", " ".join(text.split())):
            return f"the text must say {phrase!r}"
    if re.search(rf"\b({'|'.join(REGIONS + _MONTH_NAMES)})\b|\d{{4}}-\d\d", text):
        return "a document in internal terms names no region, no month and no date"
    if not _names(text, d["name"]):
        return f"the text must name the arrangement, {d['name']!r}"
    own = (slot["region"], slot["month"])
    cell = (terms["region"], terms["month"])
    wanted = {k: slot["indirect"][k] for k in ("group", "year", "period")}
    if d["role"] == "indirect":
        if cell != own or {k: terms[k] for k in wanted} != wanted:
            return "the indirect document uses the slot's own terms"
    elif cell in slot_cells or {k: terms[k] for k in wanted} == wanted:
        return "a look-alike resolves to a region and month that are no slot"
    else:
        listed = slot["indirect"]["look_alikes"]
        if isinstance(listed, list) and {k: terms[k] for k in wanted} not in [
                {k: x[k] for k in wanted} for x in listed]:
            return "a look-alike uses the terms the slot data lists for it"
    return None


def _form_counts(docs: list[dict], by_ref: dict) -> list[str]:
    """Counts, order and names for the chains and the documents in internal terms."""
    problems = []
    for ref, s in by_ref.items():
        own = [d for d in docs if d["slot"] == ref]
        first = dt.date.fromisoformat(s["month"] + "-01")
        chains = {}
        for d in own:
            if d["role"] == "chain" and isinstance(d.get("name"), str):
                chains.setdefault(d["name"], []).append(d)
        planned = s.get("chains", [])
        real = 0
        for name, links in sorted(chains.items()):
            earlier = [d for d in own if d["role"] == "evidence" and _names(d["text"], name)]
            is_real = bool(earlier)
            real += is_real
            if any(d["real"] is not is_real for d in links):
                problems.append(f"{ref} {name!r}: real says whether an evidence document announces it")
            links.sort(key=lambda d: d["step"])
            start = 2 if is_real else 1
            if [d["step"] for d in links] != list(range(start, start + len(links))) \
                    or not 3 <= len(links) + is_real <= 4:
                problems.append(f"{ref} {name!r}: a chain has steps in order, three or four documents in all")
            # an evidence document may be undated and give only its period
            dates = [x for x in (_dated(d["text"]) for d in earlier[:1]) if x and x < first]
            dates += [x for x in (_dated(d["text"]) for d in links) if x]
            if dates != sorted(set(dates)) or (dates and dates[-1] >= first):
                problems.append(f"{ref} {name!r}: each link is dated after the one before and before the month")
        if len(chains) != len(planned) or real != sum(bool(c.get("real")) for c in planned):
            problems.append(f"{ref}: {len(planned)} chains as the slot data says, found {len(chains)}")

        found = Counter(d["role"] for d in own)
        plan = s.get("indirect")
        if plan:
            want = int(s["class"] == "documented")
            listed = plan["look_alikes"]
            number = len(listed) if isinstance(listed, list) else listed
            if found["indirect"] != want or found["look_alike"] != number:
                problems.append(f"{ref}: {want} indirect and {number} look_alike documents")
            elif isinstance(listed, list):
                used = {tuple(d["terms"].get(k) for k in ("group", "year", "period"))
                        for d in own if d["role"] == "look_alike" and isinstance(d.get("terms"), dict)}
                if len(used) != number:
                    problems.append(f"{ref}: one look_alike document for each of the listed terms")
            if want and found["evidence"]:
                problems.append(f"{ref}: the indirect document replaces the evidence documents")

    for d in docs:
        if d["role"] in ("chain", *TERM_ROLES) and isinstance(d.get("name"), str):
            others = [o["file"] for o in docs if _names(o["text"], d["name"])
                      and not (o["slot"] == d["slot"] and (o.get("name") == d["name"] or o["role"] == "evidence"))]
            if others:
                problems.append(f"{d['file']}: the name {d['name']!r} is also used by {others[0]}")
    meanings = {}
    for d in docs:
        if d["role"] in TERM_ROLES and isinstance(d.get("terms"), dict):
            t = d["terms"]
            meanings.setdefault((t.get("group"), t.get("year"), t.get("period")), set()).add(
                (t.get("region"), t.get("month")))
    problems += [f"terms {k}: given two meanings" for k, v in sorted(meanings.items()) if len(v) > 1]
    if any("indirect" in s for s in by_ref.values()) and sum(d["role"] == "reference" for d in docs) < 2:
        problems.append("reference: documents that explain the supply groups and the periods")
    return problems


def _ending_problems(docs: list[dict], by_ref: dict) -> list[str]:
    """Formal set: how long each chain's labels run, and one evidence per real chain."""
    problems = []
    for ref, s in by_ref.items():
        if "chains" not in s:
            continue
        own = [d for d in docs if d["slot"] == ref]
        if any(c.get("real") for c in s["chains"]) and sum(d["role"] == "evidence" for d in own) != 1:
            problems.append(f"{ref}: a real chain has exactly one evidence document")
        (other,) = [c for c in s["chains"] if not c.get("real")]
        last = month_window(s["month"])["end"]
        for real in (True, False):
            links = [d for d in own if d["role"] == "chain" and d.get("real") is real and d["time_window"]]
            to = None if real else other.get("to_month")
            ends = {d["time_window"]["end"] for d in links}
            if not links:
                continue
            if to is None and ends != {last}:
                problems.append(f"{ref}: the links of this chain name no later month")
            if to is not None:
                end = month_window(to)["end"]
                naming = [d for d in links if d["time_window"]["end"] == end
                          and _MONTH_NAMES[int(to[5:]) - 1] in d["text"] and to[:4] in d["text"]]
                if not naming or ends - {last, end}:
                    problems.append(f"{ref}: a moved arrangement has a link naming {to}, labelled up to its end")
    return problems


def _table(pattern: str, text: str) -> dict:
    """``{number: entry}`` of the lines of one table."""
    return {n: rest[0] if len(rest) == 1 else tuple(rest) for n, *rest in re.findall(pattern, text)}


def _reference_problems(docs: list[dict], reference: dict) -> list[str]:
    """Formal set: one document for each table of the reference, saying exactly it."""
    texts = [d["text"] for d in docs if d["role"] == "reference"]
    tables = []
    for directory in reference["directories"]:
        phrases = [f"from {directory['in_force_from']}"]
        if directory["in_force_to"]:
            phrases.append(f"to {directory['in_force_to']}")
        pattern = rf"(?m)^\W*supply group (\d)\s*:\s*(.+?) depot, ({'|'.join(REGIONS)}) region\b"
        wanted = {n: (reference["depots"][region], region) for n, region in directory["supply_groups"].items()}
        tables.append(("directory of supply groups", pattern, wanted, phrases))
    gap = reference["no_period"]
    for i, calendar_ in enumerate(reference["calendars"]):
        phrases = [calendar_["trading_years"]] + ([gap["from"], gap["to"]] if i else [])
        pattern = rf"(?m)^\W*period (\d{{1,2}})\s*:\s*({'|'.join(_MONTH_NAMES)})\b"
        tables.append(("trading calendar", pattern, calendar_["periods"], phrases))
    problems = []
    for number, (what, pattern, wanted, phrases) in enumerate(tables, 1):
        matching = [t for t in texts if _table(pattern, t) == wanted
                    and all(p in " ".join(t.split()) for p in phrases)]
        if len(matching) != 1:
            problems.append(f"reference table {number} ({what}): exactly one document gives it, "
                            f"with {phrases} and one line for each entry")
    if len(texts) != len(tables):
        problems.append(f"reference: {len(tables)} documents, found {len(texts)}")
    return problems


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


def check(docs: list[dict], causes: dict, slots: list[dict], *, reference: dict | None = None,
          pools: int = 1) -> list[str]:
    """``docs``: manifest rows with ``text`` added. Returns the problems found.

    ``reference``: the formal set's tables, which also turns on its rules.
    ``pools``: how many background pools the documents hold; the limits on
    background documents are per pool.
    """
    problems: list[str] = []
    by_ref = {s["ref"]: s for s in slots}
    slot_cells = {(s["region"], s["month"]) for s in slots}
    documented = {s["ref"] for s in slots if s["class"] == "documented"}
    usable = []
    for d in docs:
        name, role, slot = d.get("file"), d.get("role"), d.get("slot")

        def bad(message, name=name):
            problems.append(f"{name}: {message}")

        extra = EXTRA_KEYS.get(role, ())
        if set(d) != {"file", "role", "slot", "regions", "time_window", "text", *extra}:
            bad("manifest keys are file, role, slot, regions, time_window" + "".join(f", {k}" for k in extra))
            continue
        if role not in ROLES or (slot is None) != (role in NO_SLOT) or (slot and slot not in by_ref):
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
        # The public pool was written with the development set and uses its depot
        # names, so a combined corpus is not held to the formal rules there: its
        # own background documents passed them as drafts.
        formal = reference and not (pools > 1 and role == "background")
        for what, pattern in (FORBIDDEN | (FORMAL_FORBIDDEN if formal else {})).items():
            found = re.search(pattern, text)
            if found:
                bad(f"contains {what}: {found[0]!r}")
        if formal:
            if role in TERM_ROLES and re.search(_DEPOT_WORDS, text):
                bad("a document in internal terms names no depot")
            elif _depot_problem(text):
                bad(_depot_problem(text))
        if role == "reference" and (d["regions"] is not None or d["time_window"] is not None):
            bad("a reference document has null regions and a null time window")
        if role in NO_SLOT:
            continue
        if role == "chain" or role in TERM_ROLES:
            s = by_ref[slot]
            if role == "chain" and "chains" not in s:
                bad(f"{slot} has no chain in the slot data")
            elif role in TERM_ROLES and "indirect" not in s:
                bad(f"{slot} has no indirect entry in the slot data")
            elif not isinstance(d["name"], str) or not d["name"].strip():
                bad("name is the arrangement's name")
            else:
                found = _chain_problem(d, s) if role == "chain" else _term_problem(d, s, slot_cells)
                if found:
                    bad(found)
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
        if ref in documented and "indirect" not in s and not 1 <= evidence <= 3:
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

    problems += _form_counts(usable, by_ref)
    if reference:
        problems += _ending_problems(usable, by_ref) + _reference_problems(usable, reference)
    background = [d for d in usable if d["role"] == "background"]
    low, high = BACKGROUND[0] * pools, BACKGROUND[1] * pools
    if not low <= len(background) <= high:
        problems.append(f"background: {low}-{high} documents, found {len(background)}")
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
            (single < MIN_SINGLE_MONTH * pools,
             f"background: {single} one-region one-month documents, need {MIN_SINGLE_MONTH * pools}"),
            (busy < MIN_BUSY_CELLS, f"background: {busy} non-slot region-months with two such documents, "
                                    f"need {MIN_BUSY_CELLS}"),
            (untimed > MAX_UNTIMED * pools,
             f"background: {untimed} without a time window, at most {MAX_UNTIMED * pools}"),
            (everywhere > MAX_ALL_REGIONS * pools,
             f"background: {everywhere} for all regions, at most {MAX_ALL_REGIONS * pools}"),
            (missing > 0, f"background: {missing} region-months are covered by no document")):
        if bad_if:
            problems.append(message)

    for role, need in MIN_WITH_WORD.items():
        for word in SHARED_WORDS:
            found = sum(bool(re.search(rf"(?i)\b{word}s?\b", d["text"])) for d in usable if d["role"] == role)
            wanted = need * (pools if role == "background" else 1)
            if found < wanted:
                problems.append(f"{role}: {found} documents use '{word}', need {wanted}")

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
                     | {k: d[k] for k in EXTRA_KEYS.get(d["role"], ())})
    for name, rows in (("labels.jsonl", labels), ("roles.jsonl", roles)):
        (out / name).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="ascii")


def _finished(folder: Path, slots: list[dict], reference: dict | None) -> tuple[int, list[str]]:
    """``(documents, problems)`` of a finished corpus: folder, lists and every rule."""
    docs, causes = read_base(folder)
    present = {p.name for p in (folder / "corpus").iterdir() if not p.name.startswith(".")}
    listed = [json.loads(x)["doc_id"] for x in (folder / "labels.jsonl").read_text(encoding="utf-8").splitlines()]
    problems = []
    if present != {d["file"] for d in docs} or sorted(listed) != sorted(d["doc_id"] for d in docs):
        problems.append("corpus/, labels.jsonl and roles.jsonl do not name the same documents")
    background = sum(d["role"] == "background" for d in docs)
    problems += check([{k: v for k, v in d.items() if k != "doc_id"} for d in docs], causes, slots,
                      reference=reference, pools=2 if background > BACKGROUND[1] else 1)
    return len(docs), problems


def _run(args, ap) -> int:
    slots, reference = parse_slot_data(json.loads(args.slots.read_text(encoding="utf-8")))

    def failed(problems):
        if not args.redact:
            print("\n".join(problems))
        print(f"failed: {len(problems)} problems; nothing written")
        return 1

    if args.built:
        number, problems = _finished(args.built, slots, reference)
        if problems:
            return failed(problems)
        print(f"passed: {number} documents")
        return 0

    rows = [json.loads(x) for x in (args.drafts / "manifest.jsonl").read_text(encoding="utf-8").splitlines() if x]
    base, causes = read_base(args.base) if args.base else (
        [], json.loads((args.drafts / "causes.json").read_text(encoding="utf-8")))
    taken = {d["doc_id"] for d in base}
    if args.withhold:
        base, causes = withhold(base, causes, args.withhold)
    if args.drop:
        missing = set(args.drop) - {d["doc_id"] for d in base}
        if missing:
            ap.error(f"--drop: {len(missing)} of these are not in the base corpus")
        base = [d for d in base if d["doc_id"] not in args.drop]
    problems = []
    listed = [r.get("file") for r in rows]
    on_disk = {p.name for p in args.drafts.glob("*.txt")}
    if len(set(listed)) != len(listed) or set(listed) != on_disk:
        problems.append("manifest.jsonl lists every .txt file in drafts/ exactly once")
    docs = [{**r, "text": (args.drafts / r["file"]).read_text(encoding="utf-8")}
            for r in rows if r.get("file") in on_disk]
    # doc_id is how a base document is told apart, not a manifest key
    combined = [{k: v for k, v in d.items() if k != "doc_id"} for d in base] + docs
    problems += check(combined, causes, slots, reference=reference)
    docs = base + docs
    pools = 1
    if args.pool and not problems:
        pool = [{k: v for k, v in d.items() if k != "doc_id"} for d in read_base(args.pool)[0]
                if d["role"] == "background"]
        docs, pools = docs + pool, 2
        problems += check(docs, causes, slots, reference=reference, pools=pools)
    if not args.redact:
        print(length_report(docs))
    if problems:
        return failed(problems)
    build(docs, args.out, args.id_seed if args.id_seed is not None else random.SystemRandom().randrange(2**62),
          taken)
    (args.out / "causes.json").write_text(json.dumps(causes, indent=1) + "\n", encoding="ascii")
    print(f"passed: {len(docs)} documents, {sum(len(d['text'].split()) for d in docs)} words")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--drafts", type=Path)
    ap.add_argument("--slots", required=True, type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--built", type=Path, help="check a finished corpus again, writing nothing")
    ap.add_argument("--base", type=Path, help="a finished corpus to add the drafts to")
    ap.add_argument("--pool", type=Path, help="formal set: a finished corpus whose background documents to add")
    ap.add_argument("--withhold", nargs="+", default=[], help="slots whose base evidence is left out")
    ap.add_argument("--drop", nargs="+", default=[], help="base documents to leave out, by id")
    ap.add_argument("--id-seed", type=int, help="for tests; otherwise drawn from the system")
    ap.add_argument("--redact", action="store_true", help="print pass or fail and counts only")
    args = ap.parse_args(argv)
    if (args.withhold or args.drop) and not args.base:
        ap.error("--withhold and --drop need --base")
    if args.built:
        if args.drafts or args.out or args.base or args.pool:
            ap.error("--built goes with --slots and --redact only")
    elif not (args.drafts and args.out):
        ap.error("--drafts and --out, or --built")
    elif args.pool and args.base:
        ap.error("--pool does not go with --base")
    elif args.out.exists():
        ap.error("--out exists; remove it first")
    try:
        return _run(args, ap)
    except Exception as exc:
        if not args.redact:
            raise
        print(f"failed: could not run ({type(exc).__name__})")
        return 1


if __name__ == "__main__":
    sys.exit(main())
