"""Index build and corpus hash, with a stub in place of the embedding service.

The builds run in subprocesses because each system imports ``rag`` from its own
root. Invented documents only; nothing is sent anywhere.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
V1 = REPO.parent / "rag-framework-v1-final"
SCRIPTS = REPO / "scripts"
sys.path.insert(0, str(SCRIPTS))
import eb2_build_index as build  # noqa: E402
import eb2_corpus_hash as ch  # noqa: E402

_RUNNER = """
import hashlib, json, sys
sys.path.insert(0, {scripts!r})
import eb2_build_index as b
if {skip_code_check}:  # the working tree may have uncommitted changes while developing
    b.check_code = lambda system, root: "test"
log = open({log!r}, "a")
def sender(texts):
    log.write(json.dumps(len(texts)) + "\\n"); log.flush()
    if {fail_at} and sum(1 for _ in open({log!r})) >= {fail_at}:
        raise ConnectionError("down")
    out = []
    for t in texts:
        h = hashlib.sha256(t.encode()).digest()
        out.append([h[i % 32] / 255.0 for i in range(1536)])
    return out, sum(len(t.split()) for t in texts)
code = b.main(sys.argv[1:], sender=sender)
import rag
print("RAG", rag.__file__)
sys.exit(code)
"""


@pytest.fixture()
def corpus(tmp_path):
    folder = tmp_path / "corpus"
    folder.mkdir()
    topics = ["canteen menu and parking", "a new minimum order programme", "staff training in the warehouse"]
    labels = []
    for i, topic in enumerate(topics, 1):
        text = f"Internal note {i} about {topic}. " + " ".join(f"word{i}x{k}" for k in range(120)) + "\n"
        (folder / f"doc_{i:04d}.txt").write_text(text, encoding="ascii")
        labels.append({"schema_version": "eventbench2.doc_labels/1", "doc_id": f"doc_{i:04d}",
                       "content_sha256": hashlib.sha256(text.encode()).hexdigest(),
                       "regions": ["North"], "time_window": {"start": "2019-03-01", "end": "2019-03-31"}})
    (tmp_path / "labels.jsonl").write_text("".join(json.dumps(x) + "\n" for x in labels))
    (tmp_path / "key.env").write_text("OTHER=1\nOPENAI_API_KEY='not-a-real-key'\n")
    return tmp_path


def _run(tmp, system, out="built", max_usd="0.01", fail_at=0, extra=()):
    log = tmp / f"{out}.requests"
    runner = tmp / f"{out}.py"
    runner.write_text(_RUNNER.format(scripts=str(SCRIPTS), log=str(log), fail_at=fail_at,
                                     skip_code_check=system == "v2"))
    args = ["--system", system, "--phase", "dev", "--corpus", str(tmp / "corpus"), "--labels",
            str(tmp / "labels.jsonl"), "--out", str(tmp / out), "--key-file", str(tmp / "key.env"),
            "--max-usd", max_usd, "--ledger", str(tmp / "ledger.jsonl"), *extra]
    if system == "v1":
        args += ["--rag-root", str(V1)]
    done = subprocess.run([sys.executable, str(runner), *args], capture_output=True, text=True, cwd=str(tmp),
                          env={"PATH": "/usr/bin:/bin", "HOME": str(Path.home()), "TMPDIR": str(tmp)})
    requests = len(log.read_text().splitlines()) if log.exists() else 0
    return done, requests


def _receipt(tmp, out="built") -> dict:
    return json.loads((tmp / out / "index_receipt.json").read_text())


@pytest.mark.parametrize("system", [
    "v2", pytest.param("v1", marks=pytest.mark.skipif(not V1.is_dir(), reason="no v1-final worktree"))])
def test_build(corpus, system):
    done, requests = _run(corpus, system)
    assert done.returncode == 0, done.stderr[-2000:]
    root = V1 if system == "v1" else REPO
    assert f"RAG {root}/rag/__init__.py" in done.stdout
    assert requests == 3  # one request per document, although the pipeline asks twice
    receipt = _receipt(corpus)
    assert receipt["complete"] and receipt["index"]["documents"] == receipt["index"]["chunks"] == 3
    assert receipt["usage"]["requests"] == 3 and receipt["usage"]["tokens"] > 300
    assert ("labels.jsonl" in receipt["index"]["files"]) == (system == "v2")
    text = json.dumps(receipt)
    assert str(corpus) not in text and "not-a-real-key" not in text + done.stdout + done.stderr
    # a copy somewhere else has the same digests
    shutil.copytree(corpus / "built", corpus / "copy")
    documents = ch.read_corpus(corpus / "corpus", corpus / "labels.jsonl")
    assert ch.corpus_digest(documents) == receipt["index"]["corpus_digest"]
    check = subprocess.run([sys.executable, str(SCRIPTS / "eb2_corpus_hash.py"), "--corpus", str(corpus / "corpus"),
                            "--labels", str(corpus / "labels.jsonl"), "--built", str(corpus / "copy")],
                           capture_output=True, text=True)
    assert check.returncode == 0, check.stdout + check.stderr[-2000:]
    again, more = _run(corpus, system)
    assert again.returncode != 0 and "--out exists" in again.stderr and more == 3


def test_two_builds_have_the_same_digests(corpus):
    assert _run(corpus, "v2", "a")[0].returncode == 0
    assert _run(corpus, "v2", "b")[0].returncode == 0
    first, second = (_receipt(corpus, x)["index"] for x in ("a", "b"))
    for key in ("corpus_digest", "chunk_text_digest", "docstore_digest"):
        assert first[key] == second[key]


def test_nothing_is_sent_when_the_bound_passes_the_limit(corpus):
    done, requests = _run(corpus, "v2", max_usd="0.00000001")
    assert done.returncode != 0 and "nothing was sent" in done.stderr and requests == 0
    assert not (corpus / "built").exists()


def test_a_failed_request_is_not_retried(corpus):
    done, requests = _run(corpus, "v2", fail_at=2)
    assert done.returncode != 0 and requests == 2
    receipt = _receipt(corpus)
    assert receipt["complete"] is False and "index" not in receipt and receipt["usage"]["requests"] == 2


def test_a_dry_run_reads_no_key_and_creates_nothing(corpus):
    (corpus / "key.env").unlink()
    done, requests = _run(corpus, "v2", extra=("--dry-run",))
    assert done.returncode == 0, done.stderr[-2000:]
    assert '"documents": 3' in done.stdout and requests == 0
    assert not (corpus / "built").exists() and not (corpus / "ledger.jsonl").exists()


def test_the_total_limit_holds_across_runs_and_failures(corpus):
    assert _run(corpus, "v2", "a", max_usd="0.02", fail_at=1)[0].returncode != 0
    assert _run(corpus, "v2", "b", max_usd="0.02")[0].returncode == 0
    done, requests = _run(corpus, "v2", "c", max_usd="0.02")
    assert done.returncode != 0 and "nothing was sent" in done.stderr and requests == 0
    assert not (corpus / "c").exists()
    assert len((corpus / "ledger.jsonl").read_text().splitlines()) == 2


def test_the_limit_is_checked_before_every_request():
    sent = []
    meter = build.Meter(lambda texts: (sent.append(texts) or [[0.0]] * len(texts), 10_000), 0.0002 + 1e-9, 0.02)
    meter.embed(["a" * 100])
    with pytest.raises(build.SpendLimit):
        meter.embed(["b" * 100])
    assert len(sent) == 1 and meter.stopped


@pytest.mark.parametrize("damage", ["extra", "changed", "twice"])
def test_the_folder_must_be_the_list(corpus, damage):
    if damage == "extra":
        (corpus / "corpus" / "doc_9999.txt").write_text("x")
    elif damage == "changed":
        (corpus / "corpus" / "doc_0001.txt").write_text("x")
    else:
        lines = (corpus / "labels.jsonl").read_text().splitlines()
        (corpus / "labels.jsonl").write_text("\n".join(lines + lines[:1]) + "\n")
    with pytest.raises(ch.CorpusError):
        ch.read_corpus(corpus / "corpus", corpus / "labels.jsonl")


def test_sealed_paths_are_refused(tmp_path):
    with pytest.raises(ch.CorpusError):
        ch.refuse_sealed(tmp_path / "sealed" / "corpus")
