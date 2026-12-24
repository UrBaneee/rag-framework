"""The formal set's internal terms: supply groups and trading periods, drawn by seed.

The same scheme as the reference documents of ``dev_hard3`` (two editions of a
directory of supply groups, two trading calendars with a bridging stretch), with
other numbers: no group number of an edition means what it means in either
development edition of the same place, and neither calendar starts in the month
of a development calendar.

The old calendar's trading years 2017-2020 are named by the year they end in,
the calendar from 2021 by the year they begin in. Months from the start of the
old calendar's year 2021 to the start of the new one carry no period.
"""

from __future__ import annotations

import random

REGIONS = ("Central", "East", "North", "South", "West")
#: ``dev_hard3``: region of supply group 1..5 in the old and the new edition.
DEV_GROUPS = (("Central", "East", "North", "South", "West"), ("West", "South", "East", "North", "Central"))
DEV_OLD_START, DEV_NEW_START = 11, 4
CHANGEOVER_YEARS = (2020, 2021, 2023)


def make_terms(seed: int) -> dict:
    rng = random.Random(f"terms:{seed}")

    def edition(*avoid):
        while True:
            order = rng.sample(REGIONS, len(REGIONS))
            if all(a != b for other in avoid for a, b in zip(order, other)):
                return order

    old = edition(DEV_GROUPS[0])
    new = edition(DEV_GROUPS[1], old)
    # Bridging stretch of one to seven months.
    old_start, new_start = rng.choice(
        [(a, b) for a in range(7, 13) for b in range(2, 8)
         if a != DEV_OLD_START and b != DEV_NEW_START and a - b >= 5])
    return {"groups": {"old": old, "new": new, "new_from": f"{rng.choice(CHANGEOVER_YEARS)}-01"},
            "calendar": {"old_first_month": old_start, "new_first_month": new_start}}


def term(terms: dict, region: str, month: str) -> dict | None:
    """``{group, year, period}`` of a region and month, ``None`` in the bridging stretch."""
    year, m = map(int, month.split("-"))
    a, b = terms["calendar"]["old_first_month"], terms["calendar"]["new_first_month"]
    if (year, m) < (2020, a):
        named, period = year + (m >= a), (m - a) % 12 + 1
    elif (year, m) >= (2021, b):
        named, period = year - (m < b), (m - b) % 12 + 1
    else:
        return None
    edition = "old" if month < terms["groups"]["new_from"] else "new"
    return {"group": terms["groups"][edition].index(region) + 1, "year": named, "period": period}
