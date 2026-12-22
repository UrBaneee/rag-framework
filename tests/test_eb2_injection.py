"""Injection record, replay and counterfactual renders, on invented data only."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_EB2 = Path(__file__).resolve().parents[1] / "eval" / "fixtures" / "eventbench2"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, _EB2 / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


inj = _load("injection")
cf = _load("counterfactual")


def _clean() -> pd.DataFrame:
    return pd.DataFrame({
        "date": [f"2018-0{1 + i // 3}-01" for i in range(6)],
        "region": ["North", "South"] * 3,
        "revenue": [10.0, 20.0, 30.0, 40.0, 0.0, 60.0],
        "units": [1, 2, 3, 4, 5, 6],
    })


#: row 1 blanked; rows 1 and 3 copied; x10 on rows 0, 1 (blank), 4 (zero) and on both copies
PICKS = {"missing": [1], "duplicate": [3, 1], "outlier": [0, 1, 4, 6, 7]}


def _record(directory: Path) -> dict:
    """The record of the invented table, with the two files it describes."""
    clean_csv, dirty_csv = directory / "clean.csv", directory / "dirty.csv"
    _clean().to_csv(clean_csv, index=False)
    dirty_csv.write_text("dirty", encoding="utf-8")
    return inj.build_record(_clean(), PICKS, clean_csv=clean_csv, dirty_csv=dirty_csv)


def test_record_has_exactly_the_described_keys(tmp_path):
    record = _record(tmp_path)
    assert list(record) == ["injection_record_version", "clean_csv_sha256", "dirty_csv_sha256", "clean_rows",
                            "dirty_rows", "outlier_factor", "counts", "changed_per_cell", "entries"]
    assert record["injection_record_version"] == "eventbench2.injection_record/1"
    assert record["clean_csv_sha256"] == inj.file_sha256(tmp_path / "clean.csv")
    assert all(set(e) == {"class", "dirty_row", "source_row", "column", "changed"} for e in record["entries"])
    classes = [e["class"] for e in record["entries"]]
    assert classes == sorted(classes, key=inj.CLASSES.index)
    appended = [e["dirty_row"] for e in record["entries"] if e["class"] == "duplicate"]
    assert appended == list(range(6, 6 + len(appended)))


def test_record_separates_picked_from_changed(tmp_path):
    record = _record(tmp_path)
    assert record["dirty_rows"] == 8
    assert record["counts"] == {"missing": {"picked": 1, "changed": 1}, "duplicate": {"picked": 2, "changed": 2},
                                "outlier": {"picked": 5, "changed": 2}}
    outliers = {e["dirty_row"]: (e["source_row"], e["changed"]) for e in record["entries"] if e["class"] == "outlier"}
    assert outliers == {0: (0, True), 1: (1, False), 4: (4, False), 6: (3, True), 7: (1, False)}
    assert record["changed_per_cell"]["South|2018-02"] == {"missing": 0, "duplicate": 1, "outlier": 1}


def test_replay_all_classes_and_one_at_a_time(tmp_path):
    clean = _clean()
    record = _record(tmp_path)
    nan = np.nan
    np.testing.assert_array_equal(inj.replay(clean, record)["revenue"], [100, nan, 30, 40, 0, 60, 400, nan])
    np.testing.assert_array_equal(inj.replay(clean, record, ["missing"])["revenue"], [10, nan, 30, 40, 0, 60])
    assert list(inj.replay(clean, record, ["duplicate"])["units"]) == [1, 2, 3, 4, 5, 6, 4, 2]
    # The x10 picks on appended rows have no row without the copies.
    np.testing.assert_array_equal(inj.replay(clean, record, ["outlier"])["revenue"], [100, 200, 30, 40, 0, 60])
    assert inj.replay(clean, record, []).equals(clean)
    with pytest.raises(ValueError):
        inj.replay(clean, record, ["noise"])
    with pytest.raises(ValueError):
        inj.replay(clean.iloc[:5], record)


def _event(event_id: str, region: str, month: int, direction: str) -> dict:
    return {"event_id": event_id, "valid_from": f"2018-{month:02d}-01", "valid_to": f"2018-{month:02d}-28",
            "data_signal": {"metric": "revenue", "segment": {"region": region}, "direction": direction,
                            "magnitude": 0.2, "shape": "step"}}


def test_events_the_renderer_would_mishandle_are_refused():
    good = _event("SYN-1", "North", 3, "up")
    for bad in ([], [good, good], [{**good, "event_id": "EVT-2022-11-NORTH-PROMO"}],
                [{**good, "data_signal": {**good["data_signal"], "metric": "profit"}}]):
        with pytest.raises(ValueError):
            cf.check_events(bad)
    cf.check_events([good])


def _maeda_available() -> bool:
    ref = f"{cf.render_base.render_v2.PINNED_RENDERER_REF}:{cf.render_base.render_v2.RENDERER_PATH_IN_REPO}"
    repo = cf.render_base.render_v2.DEFAULT_MAEDA_REPO
    return subprocess.run(["git", "-C", str(repo), "cat-file", "-e", ref], capture_output=True).returncode == 0


@pytest.mark.skipif(not _maeda_available(), reason="pinned renderer not available")
def test_render_writes_a_record_that_rebuilds_the_dirty_table_and_events_add_up(tmp_path):
    events = [_event("SYN-1", "North", 3, "up"), _event("SYN-2", "South", 7, "down")]
    window = dict(start=cf.render_base.date(2018, 1, 1), end=cf.render_base.date(2018, 12, 31), rows=4000)
    report = cf.render_counterfactuals(tmp_path / "a", events, **window)
    record = json.loads((tmp_path / "a" / "injection_record.json").read_text())
    assert inj.check_record(tmp_path / "a" / "sales_data_clean.csv", tmp_path / "a" / "sales_data.csv", record)
    other = {**record, "dirty_csv_sha256": "0" * 64}
    assert not inj.check_record(tmp_path / "a" / "sales_data_clean.csv", tmp_path / "a" / "sales_data.csv", other)
    assert record["counts"]["missing"]["picked"] == 120 and record["counts"]["duplicate"]["picked"] == 80
    assert not list((tmp_path / "a").glob("*event*"))
    assert all(v["revenue_rows_changed"] > 0 for v in report["events"].values())
    # Disjoint events: nothing but rounding is left over.
    assert report["additivity_residual"]["revenue"] < 1e-4
    cf.render_base.render_base(tmp_path / "b", synthetic_events=events, **window)
    for name in ("injection_record.json", "base_receipt.json", "sales_data.csv"):
        assert (tmp_path / "a" / name).read_bytes() == (tmp_path / "b" / name).read_bytes()
