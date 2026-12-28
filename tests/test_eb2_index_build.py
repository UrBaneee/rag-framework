"""Index build and corpus hash, with a stub in place of the embedding service.

The builds run in subprocesses because each system imports ``rag`` from its own
root. Invented documents only; nothing is sent anywhere.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sqlite3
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
if {today}:  # the build as it was before repeated entries were dropped
    b.drop_repeated_entries = lambda db, bm25: {{}}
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


def _run(tmp, system, out="built", max_usd="0.01", fail_at=0, extra=(), today=False):
    log = tmp / f"{out}.requests"
    runner = tmp / f"{out}.py"
    runner.write_text(_RUNNER.format(scripts=str(SCRIPTS), log=str(log), fail_at=fail_at,
                                     skip_code_check=system == "v2", today=today))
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


# -- documents that share a tiny chunk -----------------------------------------

V2_SERVE = REPO.parent / "rag-framework-v2-serve"
_SYSTEMS = ["v2", pytest.param("v1", marks=pytest.mark.skipif(not V1.is_dir(), reason="no v1-final worktree"))]

# Loads an index with the code under argv[1], as that service would.
_LOAD = """
import hashlib, json, sys
sys.dont_write_bytecode = True
root, built, system = sys.argv[1:4]
sys.path.insert(0, root)
from rag.infra.indexes.index_manager import IndexManager
import rag
assert rag.__file__.startswith(root + "/")
manager = IndexManager(built + "/indexes")
queries = ["Best", "Cheers", "alpha note", "word1x3 canteen", "Note 2 staff"]
out = {"bm25": [[(c.stable_text[:40], c.bm25_score) for c in manager.bm25.search(q, top_k=20)] for q in queries],
       "entries": len(manager.bm25._chunks), "vectors": len(manager.faiss._id_order)}
if system == "v2":
    from rag.app.mcp_server.agent_retrieval import open_stage_index
    try:
        index = open_stage_index(built + "/rag.db", built + "/indexes")
    except Exception as exc:
        out["refused"] = type(exc).__name__
    else:
        out["passages"] = {index.labels[d].doc_id: len(c) for d, c in index.chunks_of.items()}
else:
    from rag.infra.stores.tracestore_sqlite import SQLiteTraceStore
    from rag.pipelines.query_pipeline import QueryPipeline

    class Fake:
        def embed(self, texts):
            return [[hashlib.sha256(t.encode()).digest()[i % 32] / 255.0 for i in range(1536)] for t in texts]

    result = QueryPipeline(keyword_index=manager.bm25, vector_index=manager.faiss, embedding_provider=Fake(),
                           trace_store=SQLiteTraceStore(built + "/trace.db"), top_k=20).query("Best")
    assert not result.error, result.error
    out["query"] = [(c.stable_text, c.rrf_score) for c in result.candidates]
print(json.dumps(out))
"""


def _load(root: Path, built: Path, system: str) -> dict:
    done = subprocess.run([sys.executable, "-c", _LOAD, str(root), str(built), system], capture_output=True,
                          text=True, cwd=str(built.parent), env={"PATH": "/usr/bin:/bin", "HOME": str(Path.home())})
    assert done.returncode == 0, done.stderr[-3000:]
    return json.loads(done.stdout.splitlines()[-1])


@pytest.fixture()
def shared(tmp_path):
    """Two pairs of documents that each end in the same tiny chunk."""
    folder = tmp_path / "corpus"
    folder.mkdir()
    labels = []
    for i, tail in enumerate(["Best", "Best", "Cheers", "Cheers", None], 1):
        # long enough that the closing word cannot join the first chunk
        text = f"Note {i}. " + " ".join(["alpha"] * 508) + (f"\n\n{tail}" if tail else "") + "\n"
        (folder / f"doc_{i:04d}.txt").write_text(text, encoding="ascii")
        labels.append({"schema_version": "eventbench2.doc_labels/1", "doc_id": f"doc_{i:04d}",
                       "content_sha256": hashlib.sha256(text.encode()).hexdigest(),
                       "regions": ["North"], "time_window": {"start": "2019-03-01", "end": "2019-03-31"}})
    (tmp_path / "labels.jsonl").write_text("".join(json.dumps(x) + "\n" for x in labels))
    (tmp_path / "key.env").write_text("OPENAI_API_KEY='not-a-real-key'\n")
    return tmp_path


@pytest.mark.parametrize("system", _SYSTEMS)
def test_documents_that_share_a_tiny_chunk(shared, system):
    service = V1 if system == "v1" else V2_SERVE
    if not service.is_dir():
        pytest.skip("no service worktree")
    before, _ = _run(shared, system, "before", today=True)
    assert before.returncode != 0 and "keyword index does not hold the stored chunks" in before.stderr
    as_before = _load(service, shared / "before", system)
    assert (as_before["entries"], as_before["vectors"]) == (9, 7)
    done, _ = _run(shared, system, "after")
    assert done.returncode == 0, done.stderr[-2000:]
    receipt = _receipt(shared, "after")
    assert receipt["keyword_repeats"] == {"entries_dropped": 2, "documents": 2}
    assert receipt["index"]["chunks"] == 7 and "keyword_repeats" not in receipt["index"]
    loaded = _load(service, shared / "after", system)
    assert (loaded["entries"], loaded["vectors"]) == (7, 7)
    if system == "v2":
        assert "refused" in as_before
        # the earlier document of each pair has lost its closing passage
        assert loaded["passages"] == {"doc_0001": 1, "doc_0002": 2, "doc_0003": 1, "doc_0004": 2, "doc_0005": 1}
    else:  # before, the repeated entry counted twice in the fused ranking
        score = lambda reply: max(v for text, v in reply["query"] if text == "Best")  # noqa: E731
        assert score(loaded) < score(as_before)


@pytest.mark.parametrize("system", _SYSTEMS)
def test_without_repeats_the_keyword_index_is_as_before(corpus, system):
    assert _run(corpus, system, "before", today=True)[0].returncode == 0
    assert _run(corpus, system, "after")[0].returncode == 0
    assert _receipt(corpus, "after")["keyword_repeats"] == {"entries_dropped": 0, "documents": 0}
    service = V1 if system == "v1" else REPO
    first, second = (_load(service, corpus / x, system) for x in ("before", "after"))
    assert first["bm25"] == second["bm25"] and first["entries"] == second["entries"] == 3


def test_only_a_copy_of_the_stored_chunk_is_dropped(tmp_path):
    from rag.core.contracts.chunk import Chunk
    from rag.infra.indexes.bm25_local import BM25LocalIndex

    def chunk(chunk_id, doc_id, text):
        return Chunk(chunk_id=chunk_id, doc_id=doc_id, stable_text=text, display_text=text, chunk_signature=chunk_id,
                     block_hashes=[], token_count=1, metadata={})

    with sqlite3.connect(tmp_path / "rag.db") as conn:
        conn.execute("CREATE TABLE chunks (chunk_id, doc_id, stable_text, display_text)")
        conn.executemany("INSERT INTO chunks VALUES (?, ?, ?, ?)",
                         [("same", "d2", "hi", "hi"), ("differs", "d2", "yo", "yo"), ("elsewhere", "d9", "ok", "ok")])
    index = BM25LocalIndex()
    index.add([chunk("same", "d1", "hi"), chunk("differs", "d1", "yo "), chunk("elsewhere", "d1", "ok"),
               chunk("same", "d2", "hi"), chunk("differs", "d2", "yo"), chunk("elsewhere", "d2", "ok"),
               chunk("unstored", "d1", "a"), chunk("unstored", "d2", "a")])
    assert build.drop_repeated_entries(str(tmp_path / "rag.db"), index) == {"entries_dropped": 1, "documents": 1}
    assert [(c.chunk_id, c.doc_id) for c in index._chunks] == [
        ("differs", "d1"), ("elsewhere", "d1"), ("same", "d2"), ("differs", "d2"), ("elsewhere", "d2"),
        ("unstored", "d1"), ("unstored", "d2")]
