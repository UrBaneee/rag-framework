"""Question specification for the event benchmark and the numeric set.

Version 1 (V2 handoff 2.6 (b), 2.7 #3, #13, #16, #35, #37), frozen once the
handoff records it with this file's hash. Questions are in English. One spec is
the single source for the question wording (``question_templates.py``), the
reference values on the clean and dirty tables (R4a-2) and the scorer
(maeda-owner).

No thresholds, slots or default values are set here: every choice is written
out in the spec. ``tolerance`` takes the form maeda-owner proposed (handoff
appendix S.2): ``{"relative": x}`` for numeric questions, null otherwise; the
value of x is set in T7-0, not here. The comparison itself belongs to the
scorer: with R = the reference rounded by ``rounding`` and A the answer as
given, ``|A - R| <= max(x * |R|, 0.5 * 10**-decimals)``; counts need A == R.

Fixed definitions the fields refer to:

* A month range is inclusive; a row belongs to a month by ``date[:7]``.
* ``missing_values="exclude"``: rows whose measure is empty are dropped before
  aggregating. They still count as rows for ``count_object="rows"``.
* A count is always a count of rows: there is no "non-empty values" count,
  because the clean reference table has no empty values (2.7 #37).
* ``trimmed_mean``: sort the n remaining values, drop ``floor(n * s)`` at each
  end (``s = trim_share_each_tail``, in exact decimal arithmetic), average the rest.
* ``median`` of an even count: the mean of the two middle values.
* Baseline (per region): the same statistic over the same calendar months in
  each listed year, combined by ``combine``. Deviation = value / baseline - 1.
  Whether the target year takes part is stated by listing it or not.
* Localization: candidate cells are (region in scope) x (month in the range).
  Rank by |deviation|; the sign gives the direction; an exact tie goes to the
  earlier month, then to the region name first in alphabetical order.
* ``rounding`` applies to the final reference value of a numeric question only,
  never to the answer and never before ranking. "Rounded down" in a trimmed mean
  is about the number of records dropped, nothing else.
* Numeric questions slice by region and month range only.
* Attribution: the wording asks about the average per sales record against "the
  same months in other years", so the aggregation is ``mean`` or
  ``trimmed_mean`` and the baseline lists every year of the table except the
  target year.
* An attribution window of several months is one value: the statistic over all its records
  together, and likewise for the same months of each baseline year.
"""

from __future__ import annotations

import hashlib
import json
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

SCHEMA_VERSION = "eventbench2.question_spec/1"
FIRST_YEAR, LAST_YEAR = 2017, 2024  # the 8-year table
Region = Literal["Central", "East", "North", "South", "West"]
_MONTH = r"^20(1[7-9]|2[0-4])-(0[1-9]|1[0-2])$"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)


class MonthRange(_Strict):
    start: str = Field(pattern=_MONTH)
    end: str = Field(pattern=_MONTH)

    @model_validator(mode="after")
    def _ordered(self):
        if self.end < self.start:
            raise ValueError("month range ends before it starts")
        return self


class Baseline(_Strict):
    years: list[int] = Field(min_length=1)
    combine: Literal["mean", "median"]

    @model_validator(mode="after")
    def _years(self):
        if self.years != sorted(set(self.years)) or not all(FIRST_YEAR <= y <= LAST_YEAR for y in self.years):
            raise ValueError("baseline years must be sorted, unique and inside the table")
        return self


class Rounding(_Strict):
    decimals: int = Field(ge=0, le=6)
    mode: Literal["half_even", "half_up"]


class Tolerance(_Strict):
    relative: float = Field(ge=0, lt=1)


class QuestionSpec(_Strict):
    schema_version: Literal["eventbench2.question_spec/1"]
    spec_id: str = Field(pattern=r"^(dev|test)-(num|loc|att)-[0-9]{4}$")
    language: Literal["en"]
    kind: Literal["numeric", "localization", "attribution"]
    measure: Literal["revenue", "units"] | None
    aggregation: Literal["sum", "mean", "median", "trimmed_mean", "count"]
    count_object: Literal["rows"] | None
    region: Region | None  # null = all regions
    months: MonthRange
    baseline: Baseline | None
    missing_values: Literal["exclude", "not_applicable"]
    trim_share_each_tail: float | None = Field(gt=0, lt=0.5)
    rounding: Rounding | None
    tolerance: Tolerance | None  # numeric only; the value is T7-0's

    @model_validator(mode="after")
    def _consistent(self):
        def need(condition: bool, message: str) -> None:
            if not condition:
                raise ValueError(message)

        counting_rows = self.aggregation == "count"
        need((self.count_object is not None) == (self.aggregation == "count"),
             "count_object is set exactly when aggregation is count")
        need((self.measure is None) == counting_rows, "measure is null exactly when counting rows")
        need((self.missing_values == "not_applicable") == counting_rows,
             "missing_values is not_applicable exactly when counting rows")
        need((self.trim_share_each_tail is not None) == (self.aggregation == "trimmed_mean"),
             "trim_share_each_tail is set exactly when aggregation is trimmed_mean")
        if self.kind == "numeric":
            need(self.baseline is None, "numeric questions have no baseline")
            need(self.rounding is not None, "numeric questions need rounding")
            need(self.aggregation != "count" or self.rounding.decimals == 0, "a count has 0 decimals")
            need(self.tolerance is not None, "numeric questions need a tolerance")
            need(self.aggregation != "count" or self.tolerance.relative == 0, "a count must match exactly")
        else:
            need(self.baseline is not None, "localization and attribution need a baseline")
            need(self.rounding is None, "the answer is not a number: rounding must be null")
            need(self.tolerance is None, "the answer is not a number: tolerance must be null")
            need(self.aggregation in ("mean", "median", "trimmed_mean"), "use a per-row central statistic")
            need(self.months.start[:4] == self.months.end[:4], "the target range stays inside one year")
            need(any(y != int(self.months.start[:4]) for y in self.baseline.years),
                 "the baseline needs a year other than the target year")
        if self.kind == "attribution":
            need(self.aggregation in ("mean", "trimmed_mean"), "the wording asks for an average")
            target = int(self.months.start[:4])
            need(self.baseline.years == [y for y in range(FIRST_YEAR, LAST_YEAR + 1) if y != target],
                 "attribution compares with every other year")
        if self.kind == "localization":
            need(self.region is None or self.months.start != self.months.end,
                 "localization needs at least two candidate cells")
        need(self.spec_id.split("-")[1] == self.kind[:3], "spec_id does not match kind")
        return self

    def dedup_key(self) -> str:
        """Same question, ignoring id, language and tolerance (dev/test de-duplication, 2.7 #13)."""
        body = self.model_dump(exclude={"spec_id", "language", "schema_version", "tolerance"})
        return hashlib.sha256(json.dumps(body, sort_keys=True).encode("utf-8")).hexdigest()


def parse_spec(line: str) -> QuestionSpec:
    """Parse one JSON line."""
    return QuestionSpec.model_validate_json(line)
