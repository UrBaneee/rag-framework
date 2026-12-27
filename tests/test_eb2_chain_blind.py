"""The blind reading of chains: the reader's folder, the comparison, the way back."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

_EB2 = Path(__file__).resolve().parents[1] / "eval" / "fixtures" / "eventbench2"
sys.path.insert(0, str(_EB2))

import chain_blind as cb  # noqa: E402
import formal_questions as fq  # noqa: E402

_CHAINS = [("doc_0001", "s01", "Aster Limit", True), ("doc_0002", "s01", "Aster Limit", True),
           ("doc_0003", "s01", "Birch Pack", False), ("doc_0004", "s02", "Cedar Case", False)]


@pytest.fixture()
def home(tmp_path):
    home = tmp_path / "writer"
    (home / "out" / "corpus").mkdir(parents=True)
    (home / "drafts").mkdir()
    roles = [{"doc_id": d, "role": "chain", "slot": s, "name": n, "real": r} for d, s, n, r in _CHAINS]
    roles.append({"doc_id": "doc_0005", "role": "evidence", "slot": "s01"})
    roles.append({"doc_id": "doc_0006", "role": "other_matter", "slot": "s01"})
    (home / "out" / "roles.jsonl").write_text("".join(json.dumps(r) + "\n" for r in roles))
    for i, r in enumerate(roles):
        (home / "out" / "corpus" / f"{r['doc_id']}.txt").write_text(f"text {i}\n")
        (home / "drafts" / f"d{i}.txt").write_text(f"text {i}\n")
    other = {"final": "not_in_force", "ending": "cancelled"}
    (home / "slot_data.json").write_text(json.dumps({"slots": [
        {"ref": "s01", "region": "West", "month": "2019-05", "chains": [{"real": True, "final": "in_force"}, other]},
        {"ref": "s02", "region": "East", "month": "2020-06", "chains": [other]}]}))
    return home


def _run_in(folder, *args):
    out = subprocess.run([sys.executable, "read_check.py", *args], cwd=folder, capture_output=True, text=True)
    return out.returncode, out.stdout + out.stderr


def _answer(folder, by_name):
    for row in json.loads((folder / "arrangements.json").read_text()):
        if row["name"] in by_name:
            document = sorted(p.name for p in (folder / "documents" / row["id"]).glob("*.txt"))[0]
            with (folder / "answers.jsonl").open("a") as out:
                out.write(json.dumps({"id": row["id"], "answer": by_name[row["name"]], "document": document,
                                      "why": "the last dated note says so"}) + "\n")


def _review(tmp_path, home):
    """A finished review of documents that affect nothing."""
    review = tmp_path / "review"
    (review / "documents").mkdir(parents=True)
    for p in (home / "out" / "corpus").glob("*.txt"):
        (review / "documents" / p.name).write_bytes(p.read_bytes())
    (review / "slot_data.json").write_text('{"slots": [], "reference": {}}')
    (review / "causes.json").write_text("{}")
    (review / "progress.json").write_text(json.dumps({"cells": {}, "read": {
        p.name: __import__("hashlib").sha256(p.read_bytes()).hexdigest()
        for p in (review / "documents").glob("*.txt")}}))
    return review


def test_reading_comparison_and_the_way_back(home, tmp_path, capsys):
    folder = tmp_path / "reader"
    source = ["--written", str(home / "out"), str(home / "slot_data.json")]
    assert cb.main(["--make", str(folder), *source]) == 0
    assert "arrangements: 3" in capsys.readouterr().out
    assert sorted(p.name for p in folder.iterdir()) == ["READ_BRIEF.md", "arrangements.json", "documents",
                                                        "read_check.py"]
    assert len(list(folder.glob("documents/*/*.txt"))) == 5  # the evidence with its chain; no other_matter
    told = (folder / "arrangements.json").read_text() + (folder / "READ_BRIEF.md").read_text()
    assert not re.search(r"(?i)\b(final|real|ending|documented|unexplained|in_force|slot)\b", told)

    assert "3 to answer" in _run_in(folder, "--status")[1]
    assert cb.main(["--compare", str(folder), *source]) == 1
    _answer(folder, {"Aster Limit": "applied"})
    code, said = _run_in(folder, "--done")
    assert code == 1 and "no answer" in said and not (folder / "progress.json").exists()
    _answer(folder, {"Birch Pack": "unclear", "Cedar Case": "applied"})
    assert _run_in(folder, "--done")[0] == 0
    capsys.readouterr()

    review = _review(tmp_path, home)
    assert cb.main(["--compare", str(folder), *source, "--review", str(review)]) == 0
    printed = capsys.readouterr().out
    assert "unclear: 1" in printed and "slot data: 1" in printed and "new findings for the writer: 2" in printed
    assert not re.search(r"doc_|not_applied|Birch|Cedar|s0\d", printed)
    findings = [json.loads(x) for x in (review / "findings.jsonl").read_text().splitlines()]
    assert {(f["ref"], f["problem"], f["sure"]) for f in findings} == {("s01", "chain_unclear", False),
                                                                      ("s02", "chain_unclear", True)}
    assert cb.main(["--compare", str(folder), *source, "--review", str(review)]) == 0
    assert "new findings for the writer: 0" in capsys.readouterr().out
    assert fq.carry_findings(review, home / "out")["findings carried"] == 2
    carried = (home / "review_findings.jsonl").read_text()
    assert ".txt" in carried and "doc_" not in carried

    # a fix: only that arrangement is asked again
    (home / "out" / "corpus" / "doc_0004.txt").write_text("text changed\n")
    assert cb.main(["--make", str(folder), *source]) == 0
    assert "to answer again: 1" in capsys.readouterr().out
    assert "1 to answer" in _run_in(folder, "--status")[1] and "Cedar Case" in _run_in(folder, "--status")[1]
    assert _run_in(folder, "--done")[0] == 1
