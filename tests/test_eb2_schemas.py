"""Label schema (2.7 #38), question spec and templates, on invented data only."""

from __future__ import annotations

import datetime as dt
import importlib.util
import json
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

_EB2 = Path(__file__).resolve().parents[1] / "eval" / "fixtures" / "eventbench2"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, _EB2 / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


lab = _load("label_schema")
qs = _load("question_spec")
tpl = _load("question_templates")


def _lines(name: str) -> list[str]:
    return (_EB2 / "examples" / name).read_text(encoding="utf-8").splitlines()


SPECS = [qs.parse_spec(line) for line in _lines("question_specs.dev.jsonl")]
BY_ID = {s.spec_id: s for s in SPECS}


def test_examples_validate_and_render_deterministically():
    assert len({s.dedup_key() for s in SPECS}) == len(SPECS)
    for s in SPECS:
        text = tpl.render_question(s)
        assert text == tpl.render_question(s) and "None" not in text and "null" not in text


def test_numeric_wording_is_exact():
    assert tpl.render_question(BY_ID["dev-num-0001"]) == (
        "What is the total revenue for the South region from February 2018 through April 2018? "
        "Give the answer to 2 decimal places (round half to even).")
    assert tpl.render_question(BY_ID["dev-num-0002"]) == (
        "What is the number of sales records for all regions combined in February 2018? "
        "Answer with a whole number.")


def test_numeric_wording_never_says_what_to_do_with_empty_values():
    """2.7 #35; the spec still records the rule for the reference algorithm."""
    for aggregation, share in (("sum", None), ("mean", None), ("median", None), ("trimmed_mean", 0.05)):
        spec = qs.parse_spec(json.dumps({**_raw("dev-num-0001"), "aggregation": aggregation,
                                         "trim_share_each_tail": share}))
        assert spec.missing_values == "exclude"
        assert "empty" not in tpl.render_question(spec).lower()
    for spec_id in ("dev-loc-0001", "dev-loc-0002"):
        assert "value is empty" in tpl.render_question(BY_ID[spec_id])


def test_localization_wording_states_every_choice():
    text = tpl.render_question(BY_ID["dev-loc-0001"])
    for needle in ("from January 2018 through March 2018", "trimmed mean", "5%", "rounded down", "2017, 2019",
                   "the mean of", "absolute value", "up or down", "exact tie", "no recorded reason", "is empty"):
        assert needle in text, needle
    one_region = tpl.render_question(BY_ID["dev-loc-0002"])
    assert "take each month separately" in one_region and "alphabetically" not in one_region


def test_attribution_wording_is_natural():
    """User ruling on Q.7 item 3: no statistic, no formula."""
    ending = (" If it did, what reason do the documents record for the change? If there was no noticeable "
              "change, say so. If there was a change but the documents record no reason for it, say that "
              "no recorded reason was found.")
    assert tpl.render_question(BY_ID["dev-att-0001"]) == (
        "Did revenue for the North region in May 2018 change noticeably compared with the same month "
        "in other years?" + ending)
    wider = qs.parse_spec(json.dumps({**_raw("dev-att-0001"), "measure": "units", "region": None,
                                      "months": {"start": "2018-05", "end": "2018-07"}}))
    assert tpl.render_question(wider) == (
        "Did units sold for all regions combined from May 2018 through July 2018 change noticeably "
        "compared with the same months in other years?" + ending)
    other_statistic = qs.parse_spec(json.dumps({**_raw("dev-att-0001"), "aggregation": "median",
                                                "trim_share_each_tail": None}))
    assert tpl.render_question(other_statistic) == tpl.render_question(BY_ID["dev-att-0001"])


def test_questions_are_english_only():
    with pytest.raises(ValidationError):
        qs.parse_spec(json.dumps({**_raw("dev-num-0001"), "language": "zh"}))
    assert all(tpl.render_question(s).isascii() for s in SPECS)


def test_versions():
    assert qs.SCHEMA_VERSION == "eventbench2.question_spec/1"
    assert tpl.TEMPLATE_VERSION == "eventbench2.templates/1"


def _raw(spec_id: str) -> dict:
    return json.loads(next(x for x in _lines("question_specs.dev.jsonl") if spec_id in x))


@pytest.mark.parametrize("spec_id,change", [
    ("dev-num-0001", {"tolerance": None}),
    ("dev-num-0001", {"tolerance": {"relative": -0.001}}),
    ("dev-num-0001", {"tolerance": {"relative": 0.001, "absolute": 1}}),
    ("dev-num-0002", {"tolerance": {"relative": 0.001}}),
    ("dev-loc-0001", {"tolerance": {"relative": 0.001}}),
    ("dev-num-0001", {"rounding": None}),
    ("dev-num-0001", {"trim_share_each_tail": 0.05}),
    ("dev-num-0001", {"measure": None}),
    ("dev-num-0001", {"months": {"start": "2016-12", "end": "2017-01"}}),
    ("dev-num-0001", {"cause": "x"}),
    ("dev-num-0001", {"region": "Northwest"}),
    ("dev-num-0002", {"measure": "revenue"}),
    ("dev-loc-0001", {"baseline": None}),
    ("dev-att-0001", {"baseline": {"years": [2017, 2019], "combine": "mean"}}),
    ("dev-att-0001", {"baseline": {"years": [2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024], "combine": "mean"}}),
    ("dev-loc-0001", {"aggregation": "sum", "trim_share_each_tail": None}),
    ("dev-loc-0001", {"months": {"start": "2018-11", "end": "2019-01"}}),
    ("dev-loc-0001", {"baseline": {"years": [2018], "combine": "mean"}}),
    ("dev-loc-0001", {"region": "North", "months": {"start": "2018-02", "end": "2018-02"}}),
    ("dev-loc-0001", {"spec_id": "dev-num-0009"}),
])
def test_inconsistent_specs_are_rejected(spec_id, change):
    with pytest.raises(ValidationError):
        qs.parse_spec(json.dumps({**_raw(spec_id), **change}))


def test_non_empty_value_counts_are_not_a_question_type():
    """2.7 #37: a count counts rows, and nothing else."""
    for measure, missing in (("revenue", "exclude"), (None, "not_applicable")):
        with pytest.raises(ValidationError):
            qs.parse_spec(json.dumps({**_raw("dev-num-0002"), "count_object": "non_null_values",
                                      "measure": measure, "missing_values": missing}))


def test_frozen_label_version():
    record = json.loads(_lines("doc_labels.dev.jsonl")[0])
    assert lab.SCHEMA_VERSION == record["schema_version"] == "eventbench2.doc_labels/1"
    with pytest.raises(ValidationError):
        lab.DocLabels.model_validate({**record, "schema_version": "eventbench2.doc_labels/0.1-proposal"})


def test_every_spec_field_is_required():
    for key in _raw("dev-num-0001"):
        raw = _raw("dev-num-0001")
        del raw[key]
        with pytest.raises(ValidationError):
            qs.parse_spec(json.dumps(raw))


def test_labels_validate_and_reject_leaky_or_uncanonical_fields():
    records = [json.loads(x) for x in _lines("doc_labels.dev.jsonl")]
    assert len(lab.validate_corpus_labels(records)) == 3
    for change in ({"event_id": "EVT-X"}, {"doc_class": "distractor"}, {"regions": []},
                   {"regions": ["West", "North"]}, {"regions": list(lab.REGIONS)},
                   {"time_window": {"start": "2018-06-01", "end": "2018-05-01"}}, {"doc_id": "EVT-2018-NORTH"}):
        with pytest.raises(ValidationError):
            lab.DocLabels.model_validate({**records[0], **change})
    with pytest.raises(ValueError):
        lab.validate_corpus_labels(records + records[:1])


@pytest.mark.parametrize("start", [0, "2018-05-01T00:00:00", "20180501", "2018-5-1"])
def test_label_dates_must_be_iso_dates(start):
    record = json.loads(_lines("doc_labels.dev.jsonl")[0])
    with pytest.raises(ValidationError):
        lab.DocLabels.model_validate({**record, "time_window": {"start": start, "end": "2018-05-31"}})


def test_tolerance_does_not_make_a_different_question():
    other = qs.parse_spec(json.dumps({**_raw("dev-num-0001"), "tolerance": {"relative": 0.01}}))
    assert other.dedup_key() == BY_ID["dev-num-0001"].dedup_key()


def test_filter_semantics():
    north, company, untimed = lab.validate_corpus_labels(json.loads(x) for x in _lines("doc_labels.dev.jsonl"))
    may = lab.TimeWindow(start=dt.date(2018, 5, 31), end=dt.date(2018, 7, 1))
    assert all(lab.matches(d) for d in (north, company, untimed))
    assert [lab.matches(d, region="South") for d in (north, company, untimed)] == [False, True, True]
    assert [lab.matches(d, window=may) for d in (north, company, untimed)] == [True, True, False]
    assert lab.matches(untimed, window=may, include_untimed=True)
    with pytest.raises(ValueError):
        lab.matches(north, region="Mars")
