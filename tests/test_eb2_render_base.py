"""The no-event wrapper around the pinned renderer (synthetic base data only)."""

from __future__ import annotations

import csv
import importlib.util
import sys
from datetime import date
from pathlib import Path

import pytest

pytest.importorskip("pandas")

_ROOT = Path(__file__).resolve().parents[1]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


_EB2 = _ROOT / "eval" / "fixtures" / "eventbench2"
sys.path.insert(0, str(_EB2))  # render_base imports its neighbours by name
base = _load("eb2_render_base", _EB2 / "render_base.py")

pytestmark = pytest.mark.skipif(
    not (base.render_v2.DEFAULT_MAEDA_REPO / ".git").exists(), reason="MAEDA repository not available"
)


def test_defaults_reproduce_and_cover_eight_years(tmp_path):
    a = base.render_base(tmp_path / "a")
    b = base.render_base(tmp_path / "b")
    assert a == b
    for name in ("sales_data.csv", "sales_data_clean.csv", "base_receipt.json"):
        assert (tmp_path / "a" / name).read_bytes() == (tmp_path / "b" / name).read_bytes()
    assert (a["clean_csv_rows"], a["csv_rows"], a["events_rendered"]) == (128_000, 130_560, 0)
    with (tmp_path / "a" / "sales_data_clean.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert rows[0]["date"] == "2017-01-01" and rows[-1]["date"] == "2024-12-31"
    assert len({r["date"][:7] for r in rows}) == 96
    assert len({(r["region"], r["date"][:7]) for r in rows}) == 480
    assert all(r["revenue"] != "" and float(r["revenue"]) >= 0 and int(r["units"]) >= 1 for r in rows)


def test_three_year_window_matches_the_unwrapped_baseline_render(tmp_path):
    base.render_base(tmp_path / "w", start=date(2022, 1, 1), end=date(2024, 12, 31), rows=48_000)
    base.render_v2.render("baseline", tmp_path / "r", with_clean=True)
    for name in ("sales_data.csv", "sales_data_clean.csv"):
        assert (tmp_path / "w" / name).read_bytes() == (tmp_path / "r" / name).read_bytes(), name


def test_seed_changes_values_but_not_noise_positions(tmp_path):
    def blanks(d: Path) -> list[int]:
        with (d / "sales_data.csv").open(newline="") as f:
            return [i for i, r in enumerate(csv.DictReader(f)) if r["revenue"] == ""]

    a = base.render_base(tmp_path / "a", rows=4_000, seed=1)
    b = base.render_base(tmp_path / "b", rows=4_000, seed=2)
    assert a["csv_sha256"] != b["csv_sha256"]
    assert blanks(tmp_path / "a") == blanks(tmp_path / "b")


def test_unexpected_renderer_date_call_is_refused():
    import pandas as pd

    shim = base._PandasWithWindow(pd, base.START, base.END)
    with pytest.raises(RuntimeError):
        shim.date_range("2020-01-01", "2024-12-31", periods=3)


def test_refuses_sealed_and_foreign_output_directories(tmp_path):
    from rag.eval.split_guard import SealedPathError

    with pytest.raises(SealedPathError):
        base.render_base(tmp_path / "eval" / "sealed" / "x")
    assert not (tmp_path / "eval").exists()
    with pytest.raises(SystemExit):
        base.render_base(Path.home() / "MAEDA" / "data" / "x")


def test_synthetic_events_change_only_their_rows(tmp_path):
    event = {"event_id": "SYNTHETIC", "valid_from": "2018-01-01", "valid_to": "2018-12-31",
             "data_signal": {"metric": "revenue", "segment": {"region": "North"}, "direction": "up",
                             "magnitude": 0.5, "shape": "step"}}
    base.render_base(tmp_path / "a", rows=8_000)
    receipt = base.render_base(tmp_path / "b", rows=8_000, synthetic_events=[event])
    assert (receipt["kind"], receipt["events_rendered"]) == ("synthetic-event render", 1)
    with (tmp_path / "a" / "sales_data_clean.csv").open(newline="") as f, \
            (tmp_path / "b" / "sales_data_clean.csv").open(newline="") as g:
        for before, after in zip(csv.DictReader(f), csv.DictReader(g), strict=True):
            hit = before["region"] == "North" and before["date"].startswith("2018")
            ratio = float(after["revenue"]) / float(before["revenue"])
            assert ratio == pytest.approx(1.5 if hit else 1.0, rel=1e-3)
