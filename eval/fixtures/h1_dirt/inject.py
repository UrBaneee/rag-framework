"""A dirtier copy of V1's clean sales table, with one record entry per touched cell.

For measuring the Cleaner on V1's 119 H1 questions, whose truth comes from the
clean table. Seed, shares and written forms are read from a ``--spec`` file that
is kept outside git, so that they are not readable from this code.

Rules that keep one recoverable truth per cell:

* amounts are blanked only on rows that are unique without the amount, so that
  dropping exact duplicates can never drop a real row;
* an amount is multiplied only where the result lies far above any clean unit
  price (``outlier_min_unit_value``);
* a month/day/year date is written only for days above 12;
* copies are appended after all cells are dirtied, so they are exact copies.

The record and the clean table never go to the system under test.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import random
from pathlib import Path

RECORD_VERSION = "h1_dirt.record/1"
KINDS = ("blank", "placeholder", "outlier", "number_text", "case", "spaces", "date_format", "duplicate")
TEXT_COLUMNS = ("region", "product", "channel")
KEY_COLUMNS = ("date", "region", "product", "channel", "units", "rep_id")


def file_sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_rows(path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_rows(path, rows: list[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _spaced(value: str, rng: random.Random) -> str:
    ways = [" " + value, value + " ", value + "  "]
    if " " in value:
        ways.append(value.replace(" ", "  "))
    return rng.choice(ways)


def pick(clean: list[dict], spec: dict) -> list[dict]:
    """The record entries. Each kind has its own generator, seeded from the spec."""
    n, shares = len(clean), spec["shares"]
    if set(shares) != set(KINDS):
        raise ValueError(f"shares are given for exactly {KINDS}")
    rng = {kind: random.Random(f"{spec['seed']}:{kind}") for kind in KINDS}
    entries: list[dict] = []
    used: dict[str, set[int]] = {}

    def choose(kind: str, column: str, eligible) -> list[int]:
        taken = used.setdefault(column, set())
        pool = [i for i in range(n) if i not in taken and eligible(i)]
        rows = sorted(rng[kind].sample(pool, round(shares[kind] * n)))
        taken.update(rows)
        return rows

    def add(kind: str, row: int, column: str, value: str, **extra) -> None:
        entries.append({"kind": kind, "row": row, "column": column,
                        "clean": clean[row][column], "dirty": value, **extra})

    keys: dict = {}
    for i, row in enumerate(clean):
        keys[tuple(row[c] for c in KEY_COLUMNS)] = keys.get(tuple(row[c] for c in KEY_COLUMNS), 0) + 1
    unique = [keys[tuple(row[c] for c in KEY_COLUMNS)] == 1 for row in clean]

    for row in choose("blank", "revenue", lambda i: unique[i]):
        add("blank", row, "revenue", "")
    for row in choose("placeholder", "revenue", lambda i: unique[i]):
        add("placeholder", row, "revenue", rng["placeholder"].choice(spec["placeholders"]))
    limit = spec["outlier_min_unit_value"]
    outliers = choose("outlier", "revenue",
                      lambda i: float(clean[i]["revenue"]) > limit * int(clean[i]["units"]))
    for row in outliers:
        add("outlier", row, "revenue", str(round(float(clean[row]["revenue"]) * 10, 2)))
    for row in choose("number_text", "revenue", lambda i: True):
        form = rng["number_text"].choice(spec["number_forms"])
        add("number_text", row, "revenue", form.format(f"{float(clean[row]['revenue']):.2f}"))
    # thousands separators exist only on amounts of 1,000 and more: some of the multiplied ones
    large = [i for i in outliers if float(clean[i]["revenue"]) * 10 >= 1000]
    for row in sorted(rng["number_text"].sample(large, round(spec["separator_among_outliers"] * len(large)))):
        form = rng["number_text"].choice(spec["number_forms"])
        add("number_text", row, "revenue", form.format(f"{float(clean[row]['revenue']) * 10:,.2f}"),
            needs="outlier")
    for kind in ("case", "spaces"):
        taken: set[tuple[int, str]] = {(e["row"], e["column"]) for e in entries}
        for row in sorted(rng[kind].sample(range(n), round(shares[kind] * n))):
            column = rng[kind].choice([c for c in TEXT_COLUMNS if (row, c) not in taken])
            value = clean[row][column]
            dirty = (rng[kind].choice([value.lower(), value.upper()]) if kind == "case"
                     else _spaced(value, rng[kind]))
            add(kind, row, column, dirty)
    for row in sorted(rng["date_format"].sample(range(n), round(shares["date_format"] * n))):
        day = dt.date.fromisoformat(clean[row]["date"])
        forms = [f for f in spec["date_forms"] if day.day > 12 or not f.startswith("%m/")]
        add("date_format", row, "date", day.strftime(rng["date_format"].choice(forms)))
    for row in sorted(rng["duplicate"].sample(range(n), round(shares["duplicate"] * n))):
        entries.append({"kind": "duplicate", "row": row, "column": None})
    return entries


def replay(clean: list[dict], entries: list[dict], kinds=KINDS) -> list[dict]:
    """The clean table with the recorded dirt of ``kinds``."""
    wanted = set(kinds)
    if not wanted <= set(KINDS):
        raise ValueError(f"kinds are {KINDS}")
    rows = [dict(row) for row in clean]
    for e in entries:
        if e["kind"] != "duplicate" and e["kind"] in wanted and e.get("needs", e["kind"]) in wanted:
            rows[e["row"]][e["column"]] = e["dirty"]
    if "duplicate" in wanted:
        rows += [dict(rows[e["row"]]) for e in entries if e["kind"] == "duplicate"]
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clean", required=True, type=Path)
    ap.add_argument("--manifest", required=True, type=Path, help="V1's h1_holdout_manifest.json")
    ap.add_argument("--spec", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args(argv)
    if any("sealed" in p.resolve().parts for p in (args.clean, args.manifest, args.spec, args.out)):
        raise SystemExit("sealed paths are not read")
    if file_sha256(args.clean) != json.loads(args.manifest.read_text())["clean_table_sha256"]:
        raise SystemExit("this is not the clean table of the manifest")
    targets = [args.out / "sales_data.csv", args.out / "record.json"]
    if any(t.exists() for t in targets):
        raise SystemExit("--out already holds a table")
    clean = read_rows(args.clean)
    spec = json.loads(args.spec.read_text())
    entries = pick(clean, spec)
    args.out.mkdir(parents=True, exist_ok=True)
    dirty = replay(clean, entries)
    write_rows(targets[0], dirty)
    record = {"record_version": RECORD_VERSION, "clean_csv_sha256": file_sha256(args.clean),
              "dirty_csv_sha256": file_sha256(targets[0]), "spec_sha256": file_sha256(args.spec),
              "clean_rows": len(clean), "dirty_rows": len(dirty), "entries": entries}
    targets[1].write_text(json.dumps(record) + "\n", encoding="utf-8")
    print(f"{len(clean)} clean rows, {len(dirty)} dirty rows, {len(entries)} record entries")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
