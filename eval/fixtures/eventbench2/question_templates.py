"""Deterministic question wording from a ``QuestionSpec`` (V2 handoff 2.7 #3).

Version 1, English only. Frozen once the handoff records it with this file's
hash. The wording is built from the spec and nothing else: no answer format
(the harness adds that) and no hint about data quality or cleaning.

What each kind says:

* numeric: every choice in the spec except the empty-value rule (2.7 #35: the
  reference comes from the clean table, which has no empty values).
* localization: every choice in the spec (2.6 (b)).
* attribution: natural wording (user rulings, 2026-12-21). It names the
  average of the measure per sales record, region, period and the comparison
  with the same months in other years; no trimming, formula or data-quality
  hint. The spec still fixes those for the reference values, and its
  aggregation is a mean or a trimmed mean.

Requirements on the slot plan, which follow from that wording (thresholds are
the slot plan's; ``measures.py`` has both checks):

* The readings a window is checked under: the plain and the trimmed mean on the
  clean table and the trimmed mean on the dirty table, each with the other
  years combined by mean and by median. The plain mean on the dirty table is
  left out: failing to handle outliers is what the benchmark is to detect.
* A "no change" window stays within the no-change threshold under all of them.
* An event window exceeds the detection threshold with the event's sign under
  all of them.
"""

from __future__ import annotations

from decimal import Decimal

from question_spec import QuestionSpec

TEMPLATE_VERSION = "eventbench2.templates/1"

_MONTHS_EN = ("January", "February", "March", "April", "May", "June", "July", "August",
              "September", "October", "November", "December")
_MEASURE = {"revenue": "revenue", "units": "units sold"}


def _month(value: str) -> str:
    year, month = value.split("-")
    return f"{_MONTHS_EN[int(month) - 1]} {year}"


def _period(spec: QuestionSpec) -> str:
    a, b = _month(spec.months.start), _month(spec.months.end)
    return f"in {a}" if a == b else f"from {a} through {b}"


def _percent(share: float) -> str:
    return format((Decimal(str(share)) * 100).normalize(), "f")


def _statistic(spec: QuestionSpec) -> str:
    if spec.aggregation == "count":
        return "number of sales records"
    what = _MEASURE[spec.measure]
    return {"sum": f"total {what}", "mean": f"mean {what} per sales record",
            "median": f"median {what} per sales record",
            "trimmed_mean": f"trimmed mean of {what} per sales record"}[spec.aggregation]


def _rules(spec: QuestionSpec) -> list[str]:
    out = []
    if spec.missing_values == "exclude" and spec.kind != "numeric":
        out.append(f"Leave out records whose {spec.measure} value is empty.")
    if spec.aggregation == "trimmed_mean":
        p = _percent(spec.trim_share_each_tail)
        out.append(
            f"Trimmed mean: sort the values, drop the lowest {p}% and the highest {p}% "
            f"(the number dropped at each end is {p}% of the count, rounded down), and average the rest.")
    return out


def _rounding(spec: QuestionSpec) -> str:
    d = spec.rounding.decimals
    how = {"half_even": "round half to even", "half_up": "round half up"}[spec.rounding.mode]
    return "Answer with a whole number." if d == 0 else f"Give the answer to {d} decimal places ({how})."


def _baseline(spec: QuestionSpec, months_phrase: str) -> str:
    years = [str(y) for y in spec.baseline.years]
    if len(years) == 1:
        return f"The baseline is the same statistic for {months_phrase} in {years[0]}"
    listed = ", ".join(years[:-1]) + " and " + years[-1]
    how = {"mean": "mean", "median": "median"}[spec.baseline.combine]
    return f"The baseline is the {how} of the same statistic for {months_phrase} in each of {listed}"


def render_question(spec: QuestionSpec) -> str:
    region = "all regions combined" if spec.region is None else f"the {spec.region} region"
    period = _period(spec)

    if spec.kind == "numeric":
        head = f"What is the {_statistic(spec)} for {region} {period}?"
        return " ".join([head, *_rules(spec), _rounding(spec)])

    if spec.kind == "attribution":
        months = "month" if spec.months.start == spec.months.end else "months"
        return " ".join([
            f"Did the average {_MEASURE[spec.measure]} per sales record for {region} {period} change "
            f"noticeably compared with the same {months} in other years?",
            "If it did, what reason do the documents record for the change?",
            "If there was no noticeable change, say so. If there was a change but the documents record "
            "no reason for it, say that no recorded reason was found."])

    stat = _statistic(spec)
    all_regions = spec.region is None
    unit = "region-month" if all_regions else "month"
    scope = "all regions" if all_regions else region
    return " ".join([
        f"Looking at {scope} {period}, take each {unit} separately and compute its {stat}.",
        _baseline(spec, "the same region and calendar month" if all_regions else "the same calendar month")
        + "; the deviation is value / baseline - 1.",
        *_rules(spec),
        f"Which {unit} has the largest deviation in absolute value, and is it up or down "
        "(the sign of the deviation)? "
        + ("On an exact tie take the earlier month, then the region name that comes first alphabetically."
           if all_regions else "On an exact tie take the earlier month."),
        "Then give the reason the documents record for that change; if they record none, "
        "say that no recorded reason was found."])
