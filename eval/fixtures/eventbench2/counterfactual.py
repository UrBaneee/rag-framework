"""Counterfactual renders: each event alone, against the no-event table (V2 R4b).

Proposal 19.3.1 (d): if events do not interact, the change of the joint render
equals the sum of the changes of the single-event renders, up to rounding. This
reports that residual; the limit belongs to ``verify`` v3, not here.

The caller passes the events; nothing here reads an event script. A report on
sealed events names them, so it stays with the sealed material.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
import injection  # noqa: E402
import render_base  # noqa: E402

MEASURES = ("revenue", "units")
#: Ids for which the pinned renderer changes the effect by product.
_RENDERER_SPECIAL_IDS = (
    "EVT-2022-11-NORTH-PROMO", "EVT-2022-06-WEST-WIDGETB-LAUNCH", "EVT-2024-05-NORTH-GADGETPRO-EOL",
)


def check_events(events: list[dict]) -> None:
    """Refuse what the renderer would silently ignore or treat specially."""
    ids = [e.get("event_id") for e in events]
    if not events or len(set(ids)) != len(ids) or not all(ids):
        raise ValueError("need events with unique, non-empty event_id")
    for e in events:
        if (e.get("data_signal") or {}).get("metric") not in MEASURES:
            raise ValueError(f"{e['event_id']}: data_signal.metric must be revenue or units")
        if e["event_id"] in _RENDERER_SPECIAL_IDS:
            raise ValueError(f"{e['event_id']}: the renderer gives this id its own product weights")


def additivity(base, joint, singles: dict) -> dict:
    """sum|joint - sum of singles| / sum|joint|, changes taken against ``base``."""
    out = {}
    for col in MEASURES:
        zero = base[col].to_numpy(float)
        together = joint[col].to_numpy(float) - zero
        apart = sum(t[col].to_numpy(float) - zero for t in singles.values())
        total = abs(together).sum()
        out[col] = float(abs(together - apart).sum() / total) if total else 0.0
    return out


def render_counterfactuals(out_dir: Path, events: list[dict], *, seed: int = render_base.SEED, **kwargs) -> dict:
    """Writes the joint render (tables, receipt, injection record) into ``out_dir``;
    the no-event and single-event renders are temporary. ``kwargs`` go to
    ``render_base.render_base``."""
    check_events(events)
    render_base.render_base(out_dir, seed=seed, synthetic_events=events, **kwargs)
    read = injection.read_table
    joint = read(Path(out_dir) / "sales_data_clean.csv")
    with tempfile.TemporaryDirectory(prefix="eb2_counterfactual_") as tmp:
        def clean(name: str, one: list[dict]):
            render_base.render_base(Path(tmp) / name, seed=seed, synthetic_events=one, **kwargs)
            return read(Path(tmp) / name / "sales_data_clean.csv")

        base = clean("base", [])
        singles = {e["event_id"]: clean(f"e{i}", [e]) for i, e in enumerate(events)}
    return {
        "events": {
            event_id: {f"{col}_rows_changed": int((t[col] != base[col]).sum()) for col in MEASURES}
            for event_id, t in singles.items()
        },
        "additivity_residual": additivity(base, joint, singles),
    }
