"""Document label sidecar for the event benchmark corpus. PROPOSAL, NOT FROZEN.

Version ``0.1-proposal``. A shared interface: R3 filters on these labels,
``search_documents`` returns them to the agent (MAEDA reads the result), and
the isolated writing session fills them from its slot plan (never extracted
from the text).

One JSON object per document, in ``labels.jsonl`` next to the corpus::

    {"schema_version": "eventbench2.doc_labels/0.1-proposal",
     "doc_id": "doc_0001", "content_sha256": "<64 hex>",
     "regions": ["North"],            # null: applies to every region
     "time_window": {"start": "2019-03-01", "end": "2019-03-31"}}   # null: untimed

``time_window`` is the period the content is *about* (inclusive), not the date
the document was sent. Unknown keys are rejected on purpose: an event id, a
document class (evidence / distractor / routine) or a slot number in the
sidecar would give the answer away.
"""

from __future__ import annotations

import datetime as dt
import re
from typing import Iterable, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

SCHEMA_VERSION = "eventbench2.doc_labels/0.1-proposal"
Region = Literal["Central", "East", "North", "South", "West"]
REGIONS: tuple[str, ...] = ("Central", "East", "North", "South", "West")


class TimeWindow(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    start: dt.date
    end: dt.date

    @field_validator("start", "end", mode="before")
    @classmethod
    def _iso_date_only(cls, v):
        # pydantic's lax mode would also take timestamps and datetime strings
        if type(v) is dt.date or (isinstance(v, str) and re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", v)):
            return v
        raise ValueError("write dates as YYYY-MM-DD")

    @model_validator(mode="after")
    def _ordered(self) -> "TimeWindow":
        if self.end < self.start:
            raise ValueError("time_window ends before it starts")
        return self


class DocLabels(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["eventbench2.doc_labels/0.1-proposal"]
    doc_id: str = Field(pattern=r"^doc_[0-9]{4,6}$")
    content_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    regions: list[Region] | None  # required key; null = every region
    time_window: TimeWindow | None  # required key; null = untimed

    @field_validator("regions")
    @classmethod
    def _canonical_regions(cls, v):
        if v is None:
            return v
        if not v or v != sorted(set(v)):
            raise ValueError("regions must be a non-empty, sorted list without repeats")
        if len(v) == len(REGIONS):
            raise ValueError("write null, not all five regions")
        return v


def validate_corpus_labels(records: Iterable[dict]) -> list[DocLabels]:
    """Validate every record and require unique ``doc_id``."""
    labels = [DocLabels.model_validate(r) for r in records]
    ids = [x.doc_id for x in labels]
    if len(ids) != len(set(ids)):
        raise ValueError("doc_id is not unique")
    return labels


def matches(
    labels: DocLabels,
    *,
    region: str | None = None,
    window: TimeWindow | None = None,
    include_untimed: bool = False,
) -> bool:
    """Proposed filter semantics. No filter means no restriction; never falls back.

    Region: the document lists it, or applies to every region. Time: the two
    inclusive windows intersect; untimed documents are left out once a time
    filter is set, unless ``include_untimed``.
    """
    if region is not None:
        if region not in REGIONS:
            raise ValueError("unknown region")  # R3 maps this to INVALID_FILTER
        if labels.regions is not None and region not in labels.regions:
            return False
    if window is not None:
        if labels.time_window is None:
            return include_untimed
        if labels.time_window.end < window.start or labels.time_window.start > window.end:
            return False
    return True
