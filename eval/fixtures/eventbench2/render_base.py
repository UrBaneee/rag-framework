#!/usr/bin/env python3
"""No-event base tables for the event benchmark (V2 handoff 4.4 R4b, first half).

Runs MAEDA's pinned renderer (``d557e52``, sha256-checked, file unchanged) with
two things replaced on the imported module: its event loader returns no events,
and its ``pd.date_range`` call gets this wrapper's date window. The row count
and seed are the renderer's own parameters. No event script, public or sealed,
is read.

Writes into ``--out-dir``:

``sales_data.csv``        dirty table (the renderer's quality noise included)
``sales_data_clean.csv``  the same rows before the quality-noise block
``injection_record.json`` which rows the noise picked (``injection.py``)
``base_receipt.json``     parameters, hashes, counts, library versions

The receipt holds no paths or timestamps, so the same parameters in the same
environment give a byte-identical receipt. Noise row *positions* come from fixed
``random_state`` values inside the renderer: ``--seed`` changes the values, not
which row numbers are blanked, duplicated or multiplied.

Usage::

    python render_base.py --out-dir data/eventbench2/base8y_seed42
"""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import io
import json
import os
import platform
import shutil
import sys
import tempfile
from datetime import date
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[3]
_EVENT_SCRIPT_DIR = _ROOT / "eval" / "fixtures" / "event_script"
for _p in (str(_ROOT), str(_EVENT_SCRIPT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import injection  # noqa: E402
import render_v2  # noqa: E402  (renderer pin, consistency check; loads nothing at import)
from rag.eval.split_guard import refuse_sealed_path  # noqa: E402

START = date(2017, 1, 1)
END = date(2024, 12, 31)
ROWS = 128_000  # 16,000 per year, the density of the 3-year 48,000-row table
SEED = 42

#: The renderer's three noise picks: random_state -> (class, frac).
_NOISE_PICKS = {1: ("missing", 0.03), 2: ("duplicate", 0.02), 3: ("outlier", 0.01)}
#: The literal call in the pinned renderer's ``generate_sales``.
_RENDERER_DATE_ARGS = ("2022-01-01", "2024-12-31")


class _PandasWithWindow:
    """``pandas`` as the renderer sees it, with its date window replaced."""

    def __init__(self, pandas, start: date, end: date):
        self._pandas, self._start, self._end = pandas, start, end
        self.calls = 0

    def __getattr__(self, name):
        return getattr(self._pandas, name)

    def date_range(self, *args, **kwargs):
        if args != _RENDERER_DATE_ARGS or set(kwargs) != {"periods"}:
            raise RuntimeError("the renderer's date_range call is not the one this wrapper replaces")
        self.calls += 1
        return self._pandas.date_range(self._start.isoformat(), self._end.isoformat(), periods=kwargs["periods"])


def _load_renderer(directory: Path):
    """A fresh module object every time, never cached in ``sys.modules``."""
    spec = importlib.util.spec_from_file_location("_eb2_pinned_renderer", directory / "generate_demo_data.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def render_base(
    out_dir: Path,
    *,
    start: date = START,
    end: date = END,
    rows: int = ROWS,
    seed: int = SEED,
    maeda_repo: Path = render_v2.DEFAULT_MAEDA_REPO,
    synthetic_events: list[dict] | None = None,
) -> dict:
    """``synthetic_events`` are invented by the caller to measure an effect; the
    command line has no way to pass them and nothing here reads an event script.
    """
    events = list(synthetic_events or [])
    refuse_sealed_path(out_dir, label="--out-dir")
    refuse_sealed_path(maeda_repo, label="maeda_repo")
    if rows <= 0 or end <= start:
        raise ValueError("need rows > 0 and end after start")
    out_dir = Path(out_dir).resolve()
    render_v2.refuse_forbidden_out_dir(out_dir)

    import numpy as np
    import pandas as pd

    tmp = Path(tempfile.mkdtemp(prefix="eb2_renderer_"))
    cwd = Path.cwd()
    original_sample = pd.DataFrame.sample
    bytecode = sys.dont_write_bytecode
    try:
        directory, commit = render_v2.materialize_pinned_renderer(
            maeda_repo, render_v2.PINNED_RENDERER_REF, render_v2.PINNED_RENDERER_SHA256, tmp
        )
        out_dir.mkdir(parents=True, exist_ok=True)
        os.chdir(out_dir)  # the renderer writes the relative path data/demo
        sys.dont_write_bytecode = True
        renderer = _load_renderer(directory)
        renderer.load_frozen_events = lambda: events
        renderer.pd = window = _PandasWithWindow(pd, start, end)
        captured: dict = {}
        picks: dict = {}

        def spy_sample(self, *a, **kw):
            # the quality-noise block starts with df.sample(frac=0.03, random_state=1)
            if kw.get("random_state") == 1 and "clean" not in captured:
                captured["clean"] = self.copy()
            out = original_sample(self, *a, **kw)
            if kw.get("random_state") in _NOISE_PICKS:
                name, frac = _NOISE_PICKS[kw["random_state"]]
                if name in picks or kw.get("frac") != frac:
                    raise RuntimeError("the renderer's noise picks are not the ones this wrapper records")
                picks[name] = list(out.index)
            return out

        pd.DataFrame.sample = spy_sample
        with contextlib.redirect_stdout(io.StringIO()):  # the renderer prints progress
            renderer.generate_sales(n=rows, seed=seed)
        if window.calls != 1 or "clean" not in captured or len(picks) != len(_NOISE_PICKS):
            raise RuntimeError("the renderer did not take the expected path")
        dirty_path, clean_path = out_dir / "sales_data.csv", out_dir / "sales_data_clean.csv"
        (out_dir / "data" / "demo" / "sales_data.csv").replace(dirty_path)
        captured["clean"].to_csv(clean_path, index=False)
        for d in (out_dir / "data" / "demo", out_dir / "data"):
            with contextlib.suppress(OSError):
                d.rmdir()
    finally:
        pd.DataFrame.sample = original_sample
        sys.dont_write_bytecode = bytecode
        os.chdir(cwd)
        shutil.rmtree(tmp, ignore_errors=True)

    consistency = render_v2.check_clean_consistency(clean_path, dirty_path)
    if not consistency["consistent"]:
        raise RuntimeError("dirty and clean tables are not related by the expected quality noise")
    record = injection.build_record(captured["clean"], picks, clean_csv=clean_path, dirty_csv=dirty_path)
    if not injection.check_record(clean_path, dirty_path, record):
        raise RuntimeError("replaying the injection record does not give the dirty table")
    record_path = out_dir / "injection_record.json"
    record_path.write_text(json.dumps(record, separators=(",", ":")) + "\n", encoding="utf-8")
    receipt = {
        "kind": "synthetic-event render" if events else "no-event base table",
        "parameters": {"start": start.isoformat(), "end": end.isoformat(), "rows": rows, "seed": seed},
        "events_rendered": len(events),
        "renderer_ref": render_v2.PINNED_RENDERER_REF,
        "renderer_commit": commit,
        "renderer_sha256": render_v2.PINNED_RENDERER_SHA256,
        "environment": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__},
        "csv_sha256": render_v2.sha256_file(dirty_path),
        "csv_rows": consistency["dirty_rows"],
        "clean_csv_sha256": render_v2.sha256_file(clean_path),
        "clean_csv_rows": consistency["clean_rows"],
        "consistency": consistency,
        "injection_record_sha256": render_v2.sha256_file(record_path),
        "injection_counts": record["counts"],
    }
    (out_dir / "base_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--start", type=date.fromisoformat, default=START)
    ap.add_argument("--end", type=date.fromisoformat, default=END)
    ap.add_argument("--rows", type=int, default=ROWS)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()
    print(json.dumps(render_base(args.out_dir, start=args.start, end=args.end, rows=args.rows, seed=args.seed), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
