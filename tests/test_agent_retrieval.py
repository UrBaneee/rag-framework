"""R3 core: filters, frozen stage index, trace split, path allowlist, deadline.

Invented documents only; no embedding or rerank service is called.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import shutil
import sqlite3
import threading
import time
from pathlib import Path

import pytest

from rag.app.mcp_server import agent_retrieval as ar
from rag.app.mcp_server.schemas import IngestToolInput
from rag.app.mcp_server.server import mcp, rag_ingest
from rag.core.errors import (
    IndexConfigMismatchError,
    IndexNotFoundError,
    InvalidFilterError,
    RetrievalInternalError,
    RetrievalTimeoutError,
)
from rag.infra.indexes.index_manager import IndexManager
from rag.infra.stores.docstore_readonly import ReadOnlyDocStore, freeze_docstore

_MARCH = {"start": "2019-03-01", "end": "2019-03-31"}
_JULY = {"start": "2019-07-01", "end": "2019-07-31"}
# file stem = the opaque doc_id: (text, regions, time_window)
_DOCS = {
    "doc_0001": ("The north warehouse moved and deliveries slipped.", ["North"], _MARCH),
    "doc_0002": ("A partner dispute in the south delayed deliveries.", ["South"], _MARCH),
    "doc_0003": ("The company changed its return policy for deliveries.", None, _JULY),
    "doc_0004": ("仓库盘点流程说明，与任何月份无关。", None, None),
    "doc_0005": ("A promotion calendar for the west region.", ["West"], _JULY),
    "doc_0006": ("Canteen menu and parking notice.", None, None),
}


def _label(stem: str, path: Path) -> dict:
    _, regions, window = _DOCS[stem]
    return {
        "schema_version": "eventbench2.doc_labels/1",
        "doc_id": stem,
        "content_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "regions": regions,
        "time_window": window,
    }


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    root = tmp_path_factory.mktemp("stage")
    (root / "corpus").mkdir()
    paths = {"db_path": str(root / "docs.db"), "index_dir": str(root / "index")}
    labels = []
    for stem, (text, _, _) in _DOCS.items():
        doc = root / "corpus" / f"{stem}.txt"
        doc.write_text(text, encoding="utf-8")
        out = rag_ingest(IngestToolInput(source_path=str(doc), embedding_provider="none", **paths))
        assert out.error is None, out.error
        labels.append(_label(stem, doc))
    (root / "index" / ar.LABELS_FILENAME).write_text(
        "".join(json.dumps(x) + "\n" for x in labels), encoding="utf-8"
    )
    freeze_docstore(paths["db_path"])
    return root


@pytest.fixture()
def stage(built, tmp_path):
    """A private copy, so a test may damage it."""
    shutil.copytree(built, tmp_path / "s")
    root = tmp_path / "s"
    return {"root": root, "db_path": str(root / "docs.db"), "index_dir": str(root / "index"),
            "trace_db_path": str(tmp_path / "run" / "trace.db")}


def _request(stage, query="deliveries", top_k=8, **kwargs):
    paths = {k: stage[k] for k in ("db_path", "index_dir", "trace_db_path")}
    kwargs.setdefault("embedding_provider", "none")
    kwargs.setdefault("reranker_provider", "none")
    return ar.SearchRequest(query=query, top_k=top_k, client_call_id="run_r01", attempt=1,
                            **paths, **kwargs)


def _search(stage, *, deadline_s=ar.DEADLINE_S, **kwargs):
    return asyncio.run(ar.search(_request(stage, **kwargs), deadline_s=deadline_s))


def _docs(outcome) -> set[str]:
    return {h.label.doc_id for h in outcome.hits}


def _trace_rows(stage) -> list[tuple[str, dict]]:
    with sqlite3.connect(stage["trace_db_path"]) as conn:
        rows = conn.execute("SELECT run_type, metadata_json FROM runs ORDER BY rowid").fetchall()
    return [(kind, json.loads(meta)) for kind, meta in rows]


def _message(excinfo) -> str:
    return str(excinfo.value)


class TestFilters:
    @pytest.mark.parametrize(
        "filters,expected",
        [
            ({}, {"doc_0001", "doc_0002", "doc_0003", "doc_0004", "doc_0005", "doc_0006"}),
            ({"region": "North"}, {"doc_0001", "doc_0003", "doc_0004", "doc_0006"}),
            ({"time_window": _MARCH}, {"doc_0001", "doc_0002"}),
            ({"region": "South", "time_window": _MARCH}, {"doc_0002"}),
            ({"time_window": {"start": "2019-03-31", "end": "2019-07-01"}},
             {"doc_0001", "doc_0002", "doc_0003", "doc_0005"}),
            ({"time_window": {"start": "2021-01-01", "end": "2021-01-31"}}, set()),
        ],
    )
    def test_scope(self, stage, filters, expected):
        outcome = _search(stage, **filters)
        assert _docs(outcome) == expected
        assert outcome.candidates_in_scope == len(expected)

    def test_filtering_happens_before_the_per_index_cut(self, stage, monkeypatch):
        """With a pool of one, the best match overall is out of scope."""
        one = ar.load_retrieval_params().__class__(1, 1, 1, 8, 60)
        monkeypatch.setattr(ar, "load_retrieval_params", lambda: one)
        assert _docs(_search(stage, query="promotion calendar west", top_k=1)) == {"doc_0005"}
        narrowed = _search(stage, query="promotion calendar west", top_k=1, region="South",
                           time_window=_MARCH)
        assert _docs(narrowed) == {"doc_0002"}

    def test_no_language_filter_and_both_scores_reported(self, stage):
        """A Chinese query over English text keeps every chunk in scope."""
        outcome = _search(stage, query="仓库", region="South", time_window=_MARCH)
        (hit,) = outcome.hits
        assert hit.candidate.bm25_score == 0.0
        assert hit.candidate.vector_score is None
        assert (hit.retrieval_source, outcome.retrieval_mode) == ("bm25_only", "bm25_only")

    def test_exclusions_keep_the_scope_count(self, stage):
        first = _search(stage, region="South", time_window=_MARCH)
        ids = tuple(h.chunk_id for h in first.hits)
        strangers = ("doc_0002#7", "doc_9999#0", "doc_0002#00", first.hits[0].candidate.chunk_id)
        again = _search(stage, region="South", time_window=_MARCH,
                        exclude_chunk_ids=ids + strangers)
        assert (again.hits, again.candidates_in_scope) == ([], 1)
        assert ids == ("doc_0002#0",) and again.unknown_exclude_ids == strangers

    @pytest.mark.parametrize(
        "filters,field",
        [
            ({"region": "north"}, "region"),
            ({"region": ""}, "region"),
            ({"time_window": {"start": "2019-03-01"}}, "time_window"),
            ({"time_window": {**_MARCH, "extra": "x"}}, "time_window"),
            ({"time_window": {"start": "2019-3-1", "end": "2019-03-31"}}, "time_window"),
            ({"time_window": {"start": "2019-02-30", "end": "2019-03-31"}}, "time_window"),
            ({"time_window": {"start": "2019-03-31", "end": "2019-03-01"}}, "time_window"),
            ({"time_window": {"start": None, "end": None}}, "time_window"),
        ],
    )
    def test_bad_values(self, stage, filters, field):
        with pytest.raises(InvalidFilterError) as excinfo:
            _search(stage, **filters)
        assert _message(excinfo).startswith(f"INVALID_FILTER: retryable=false; field={field};")


class TestStageIndex:
    def test_searching_changes_nothing_in_the_index(self, stage):
        def snapshot():
            return {
                str(p.relative_to(stage["root"])): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted(stage["root"].rglob("*")) if p.is_file()
            }

        before = snapshot()
        for region in ("North", "South", None):
            _search(stage, region=region)
        assert snapshot() == before
        assert Path(stage["trace_db_path"]).is_file()

    def test_positions_round_trip(self, stage):
        index = ar.open_stage_index(stage["db_path"], stage["index_dir"])
        for chunk_id in index.doc_of:
            label, ordinal = index.position(chunk_id)
            assert re.fullmatch(r"doc_[0-9]{4}", label.doc_id)
            assert index.find(label.doc_id, ordinal) == chunk_id
        assert index.find("doc_0001", 99) is None and index.find("doc_9999", 0) is None

    @pytest.mark.parametrize("db,index_dir", [("nowhere.db", None), (None, "nowhere")])
    def test_missing_store_or_index(self, stage, db, index_dir):
        broken = dict(stage)
        if db:
            broken["db_path"] = str(stage["root"] / db)
        if index_dir:
            broken["index_dir"] = str(stage["root"] / index_dir)
        with pytest.raises(IndexNotFoundError) as excinfo:
            _search(broken)
        assert _message(excinfo).startswith("INDEX_NOT_FOUND: retryable=false;")
        assert str(stage["root"]) not in _message(excinfo)
        assert not (stage["root"] / "nowhere.db").exists()

    def _mismatch(self, stage, **filters):
        with pytest.raises(IndexConfigMismatchError) as excinfo:
            _search(stage, **filters)
        assert _message(excinfo) == (
            "INDEX_CONFIG_MISMATCH: retryable=false; the index does not match its configuration"
        )

    def _labels(self, stage) -> tuple[Path, list[str]]:
        path = Path(stage["index_dir"]) / ar.LABELS_FILENAME
        return path, path.read_text(encoding="utf-8").splitlines()

    @pytest.mark.parametrize("filters", [{}, {"region": "North"}])
    def test_no_sidecar(self, stage, filters):
        self._labels(stage)[0].unlink()
        self._mismatch(stage, **filters)

    @pytest.mark.parametrize("damage", ["drop", "other_hash", "bad_json", "old_version"])
    def test_labels_that_do_not_fit(self, stage, damage):
        path, lines = self._labels(stage)
        if damage == "drop":
            lines = lines[1:]
        elif damage == "other_hash":
            lines[0] = json.dumps({**json.loads(lines[0]), "content_sha256": "0" * 64})
        elif damage == "bad_json":
            lines[0] = "{"
        else:
            lines[0] = lines[0].replace("doc_labels/1", "doc_labels/0.1-proposal")
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        self._mismatch(stage)

    def test_index_from_another_corpus(self, stage):
        manager = IndexManager(stage["index_dir"])
        manager.bm25.remove(manager.bm25.chunk_ids[0])
        manager.bm25.save(stage["index_dir"])
        self._mismatch(stage)

    def test_uncheckpointed_writes_are_refused(self, stage):
        conn = sqlite3.connect(stage["db_path"])
        try:
            conn.execute("UPDATE documents SET mime_type = 'x'")
            conn.commit()
            assert Path(stage["db_path"] + "-wal").stat().st_size > 0
            self._mismatch(stage)
        finally:
            conn.close()

    def test_reader_cannot_write(self, stage):
        store = ReadOnlyDocStore(stage["db_path"])
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            store._rows("DELETE FROM chunks")

    @pytest.mark.parametrize("where", ["docs.db", "index/trace.db"])
    def test_trace_store_must_be_separate(self, stage, where):
        before = Path(stage["db_path"]).read_bytes()
        with pytest.raises(IndexConfigMismatchError):
            _search({**stage, "trace_db_path": str(stage["root"] / where)})
        assert Path(stage["db_path"]).read_bytes() == before

    def test_trace_records_identify_the_attempt(self, stage):
        _search(stage, region="North")
        rows = dict(_trace_rows(stage))
        done = rows["agent_search_complete"]
        assert (done["client_call_id"], done["attempt"], done["abandoned"]) == ("run_r01", 1, False)
        assert done["region"] == "North" and done["chunk_ids"]


class TestAllowedRoots:
    def test_inside_outside_and_empty(self, stage, tmp_path, monkeypatch):
        monkeypatch.setenv(ar.ALLOWED_ROOTS_ENV, str(stage["root"]))
        assert _search(stage).hits
        for value in (str(tmp_path / "elsewhere"), ""):
            monkeypatch.setenv(ar.ALLOWED_ROOTS_ENV, value)
            with pytest.raises(IndexNotFoundError) as excinfo:
                _search(stage)
            assert str(stage["root"]) not in _message(excinfo)

    def test_symlink_out_of_the_root_is_refused(self, stage, tmp_path, monkeypatch):
        allowed = tmp_path / "allowed"
        allowed.mkdir()
        (allowed / "link").symlink_to(stage["index_dir"])
        monkeypatch.setenv(ar.ALLOWED_ROOTS_ENV, str(allowed))
        with pytest.raises(IndexNotFoundError):
            ar.check_allowed_paths(allowed / "link")


class _Vectors:
    """A stand-in embedding provider whose first call can be held up."""

    def __init__(self, gate: threading.Event | None = None, fail: Exception | None = None):
        self.gate, self.fail = gate, fail
        self.calls = 0

    def embed(self, texts):
        self.calls += 1
        if self.fail:
            raise self.fail
        if self.gate is not None and self.calls == 1:
            self.gate.wait(10)
        return [[1.0, 0.0] for _ in texts]


@pytest.fixture()
def hybrid(stage, monkeypatch):
    """Give the copied index synthetic vectors and stub the provider."""
    manager = IndexManager(stage["index_dir"])
    chunks = manager.bm25._chunks
    manager.faiss.add(
        [c.model_copy(update={"embedding": [1.0, float(i)]}) for i, c in enumerate(chunks)]
    )
    manager.record_embedding_config("openai", "text-embedding-3-small", 2)
    manager.save()
    state = {"provider": _Vectors(), "options": []}

    def build(resolved, **options):
        state["options"].append(options)
        return state["provider"]

    monkeypatch.setattr(ar, "build_embedding_provider", build)
    return state


_HYBRID = {"embedding_provider": "openai", "vector_dimension": 2}


class TestDeadline:
    def test_hybrid_reports_both_scores_and_bounds_the_client(self, stage, hybrid):
        outcome = _search(stage, **_HYBRID)
        assert outcome.retrieval_mode == "hybrid" and outcome.hits
        assert all(h.candidate.bm25_score is not None for h in outcome.hits)
        assert all(h.candidate.vector_score is not None for h in outcome.hits)
        (options,) = hybrid["options"]
        assert options["max_retries"] == 0 and 0 < options["timeout"] <= ar.DEADLINE_S

    def test_empty_scope_makes_no_embedding_call(self, stage, hybrid):
        outcome = _search(
            stage, time_window={"start": "2021-01-01", "end": "2021-01-02"}, **_HYBRID
        )
        assert (outcome.hits, outcome.candidates_in_scope, outcome.embed_tokens) == ([], 0, 0)
        assert hybrid["provider"].calls == 0 and outcome.retrieval_mode == "hybrid"

    def test_late_thread_runs_beside_the_retry(self, stage, hybrid):
        gate = threading.Event()
        hybrid["provider"] = _Vectors(gate=gate)

        async def two_attempts():
            start = time.monotonic()
            with pytest.raises(RetrievalTimeoutError) as excinfo:
                await ar.search(_request(stage, **_HYBRID), deadline_s=1.0)
            waited = time.monotonic() - start
            retry = await ar.search(_request(stage, **_HYBRID), deadline_s=5.0)
            still_blocked = not gate.is_set()
            gate.set()  # now let the first thread finish
            return excinfo, waited, retry, still_blocked

        excinfo, waited, retry, still_blocked = asyncio.run(two_attempts())
        assert _message(excinfo) == (
            "RETRIEVAL_TIMEOUT: retryable=true; stage=embedding; deadline_s=1"
        )
        assert waited < 3 and still_blocked and retry.hits
        done = [m for kind, m in _trace_rows(stage) if kind == "agent_search_complete"]
        assert [m["abandoned"] for m in done] == [False, True]

    def test_event_loop_stays_responsive(self, stage, hybrid):
        gate = threading.Event()
        hybrid["provider"] = _Vectors(gate=gate)

        async def run():
            task = asyncio.create_task(ar.search(_request(stage, **_HYBRID), deadline_s=5.0))
            start = time.monotonic()
            await asyncio.sleep(0.05)
            ticked = time.monotonic() - start
            gate.set()
            return ticked, await task

        ticked, outcome = asyncio.run(run())
        assert ticked < 1 and outcome.hits

    def test_no_rerank_is_started_after_the_deadline(self, stage, hybrid, monkeypatch):
        gate = threading.Event()
        hybrid["provider"] = _Vectors(gate=gate)
        calls = []

        class Rerank:
            def rerank(self, query, candidates, top_k):
                calls.append(1)
                return candidates[:top_k]

        monkeypatch.setattr(ar, "build_reranker", lambda resolved, **o: Rerank())

        async def run():
            with pytest.raises(RetrievalTimeoutError):
                await ar.search(
                    _request(stage, **{**_HYBRID, "reranker_provider": "voyage"}), deadline_s=1.0
                )
            gate.set()

        asyncio.run(run())  # returns only after the worker thread has finished
        assert calls == []

    @pytest.mark.parametrize(
        "failure,error,prefix",
        [
            (type("APITimeoutError", (Exception,), {})("t"), RetrievalTimeoutError,
             "RETRIEVAL_TIMEOUT: retryable=true; stage=embedding;"),
            (ConnectionError("/secret/path refused"), RetrievalInternalError,
             "RETRIEVAL_INTERNAL_ERROR: retryable=true; retrieval failed"),
        ],
    )
    def test_provider_failures(self, stage, hybrid, failure, error, prefix):
        hybrid["provider"] = _Vectors(fail=failure)
        with pytest.raises(error) as excinfo:
            _search(stage, **_HYBRID)
        assert _message(excinfo).startswith(prefix) and "/secret" not in _message(excinfo)

    def test_an_incompatible_index_is_reported_without_detail(self, stage):
        with pytest.raises(IndexNotFoundError) as excinfo:
            _search(stage, embedding_provider="openai")
        assert _message(excinfo) == (
            "INDEX_NOT_FOUND: retryable=false; no usable index for this request"
        )
