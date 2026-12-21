"""Injection record of the quality noise, and its replay (V2 handoff 4.4 R4b).

The renderer picks rows for three kinds of noise, in this order: blank 3% of
``revenue``, append copies of 2% of the rows, multiply ``revenue`` by 10 on 1%
of the enlarged table. ``render_base`` notes the picks while it renders, and
writes one entry per picked row. **The format is a proposal, not frozen.**

Row numbers are 0-based data rows. ``source_row`` is a row of the clean table;
``dirty_row`` a row of the dirty table. ``changed`` separates a pick that
altered a value from one that did not (blank x 10 is still blank); an appended
copy always counts as changed. The record holds no event content.

``replay`` rebuilds the dirty table from the clean one, with all classes or with
some of them (the single-class references of 2.7 #17).
"""

from __future__ import annotations

import collections
from typing import Iterable, Mapping, Sequence

RECORD_VERSION = "eventbench2.injection_record/0.1-proposal"
CLASSES = ("missing", "duplicate", "outlier")
OUTLIER_FACTOR = 10


def build_record(clean, picks: Mapping[str, Sequence[int]]) -> dict:
    """``clean`` is the table before noise; ``picks`` the renderer's row choices,
    for ``outlier`` as positions in the table that already holds the copies."""
    n = len(clean)
    revenue = clean["revenue"].to_numpy()

    def has_value(row: int) -> bool:
        return revenue[row] == revenue[row]  # not NaN

    blanked = {int(i) for i in picks["missing"]}
    copies = [int(i) for i in picks["duplicate"]]
    entries = [{"class": "missing", "dirty_row": i, "source_row": i, "column": "revenue",
                "changed": bool(has_value(i))} for i in (int(x) for x in picks["missing"])]
    entries += [{"class": "duplicate", "dirty_row": n + k, "source_row": i, "column": None, "changed": True}
                for k, i in enumerate(copies)]
    for row in (int(x) for x in picks["outlier"]):
        source = row if row < n else copies[row - n]
        changed = source not in blanked and has_value(source) and revenue[source] != 0
        entries.append({"class": "outlier", "dirty_row": row, "source_row": source, "column": "revenue",
                        "changed": bool(changed)})

    cells = list(zip(clean["region"], (str(d)[:7] for d in clean["date"])))
    per_cell: dict = collections.defaultdict(lambda: dict.fromkeys(CLASSES, 0))
    for e in entries:
        if e["changed"]:
            per_cell["|".join(cells[e["source_row"]])][e["class"]] += 1
    return {
        "injection_record_version": RECORD_VERSION,
        "clean_rows": n,
        "dirty_rows": n + len(copies),
        "outlier_factor": OUTLIER_FACTOR,
        "counts": {c: {"picked": sum(e["class"] == c for e in entries),
                       "changed": sum(e["class"] == c and e["changed"] for e in entries)} for c in CLASSES},
        "changed_per_cell": dict(sorted(per_cell.items())),
        "entries": entries,
    }


def replay(clean, record: Mapping, classes: Iterable[str] = CLASSES):
    """The table with the recorded noise of ``classes``, applied in render order.

    Without ``duplicate`` the appended rows do not exist, so outlier entries
    that point at them are left out.
    """
    import pandas as pd

    wanted = set(classes)
    if not wanted <= set(CLASSES):
        raise ValueError(f"classes are {CLASSES}")
    if len(clean) != record["clean_rows"]:
        raise ValueError("the clean table does not have the recorded number of rows")
    rows = {c: [e for e in record["entries"] if e["class"] == c] for c in CLASSES}
    df = clean.reset_index(drop=True).copy()
    if "missing" in wanted:
        df.loc[[e["dirty_row"] for e in rows["missing"]], "revenue"] = float("nan")
    if "duplicate" in wanted:
        df = pd.concat([df, df.iloc[[e["source_row"] for e in rows["duplicate"]]]], ignore_index=True)
    if "outlier" in wanted:
        at = [e["dirty_row"] for e in rows["outlier"] if e["dirty_row"] < len(df)]
        df.loc[at, "revenue"] = df.loc[at, "revenue"] * record["outlier_factor"]
    return df


def read_table(path):
    """A rendered CSV, with floats read back exactly."""
    import pandas as pd

    return pd.read_csv(path, float_precision="round_trip")


def check_record(clean_csv, dirty_csv, record: Mapping) -> bool:
    """True when replaying the record on the clean table gives the dirty table."""
    dirty = read_table(dirty_csv)
    return len(dirty) == record["dirty_rows"] and replay(read_table(clean_csv), record).equals(dirty)
