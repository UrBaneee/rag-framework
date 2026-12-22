"""search_documents and read_chunks as MCP tools (V2 handoff 2.7 #47, appendix JJ.1)."""

from __future__ import annotations

import asyncio
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from mcp.shared.memory import create_connected_server_and_client_session as session

from rag.app.mcp_server import agent_retrieval as ar
from rag.app.mcp_server.server import mcp
from rag.infra.embedding.openai_embedding import OpenAIEmbeddingProvider

_spec = importlib.util.spec_from_file_location("agent_fixtures", Path(__file__).with_name("test_agent_retrieval.py"))
_core = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_core)
_MARCH, built, hybrid, stage = _core._MARCH, _core.built, _core.hybrid, _core.stage  # fixtures


def _call(tool: str, arguments: dict):
    async def run():
        async with session(mcp._mcp_server) as client:
            return await client.call_tool(tool, arguments)

    return asyncio.run(run())


def _paths(stage) -> dict:
    return {k: stage[k] for k in ("db_path", "index_dir", "trace_db_path")}


def _search(stage, **fields):
    body = {"query": "deliveries", "client_call_id": "run_r01", "attempt": 1, "embedding_provider": "none",
            "reranker_provider": "none", **_paths(stage), **fields}
    return _call("search_documents", {"input": body})


def _read(stage, ids, **fields):
    return _call("read_chunks", {"input": {"chunk_ids": ids, "client_call_id": "run_r02", **_paths(stage), **fields}})


def _ok(result) -> dict:
    assert not result.isError, result.content[0].text
    return json.loads(result.content[0].text)


def _error(result) -> str:
    assert result.isError
    return result.content[0].text


def test_search_output_fields_and_order(stage):
    out = _ok(_search(stage, region="South", time_window=_MARCH, exclude_chunk_ids=["doc_0001#5"]))
    assert list(out) == ["candidates_in_scope", "retrieval_mode", "embedding_provider", "embedding_model",
                         "reranker_provider", "degraded_reason", "embed_tokens", "rerank_calls", "rerank_tokens",
                         "unknown_exclude_ids", "chunks"]
    (hit,) = out["chunks"]
    assert list(hit) == ["chunk_id", "doc_id", "regions", "time_window", "retrieval_source", "rrf_score",
                         "bm25_score", "vector_score", "rerank_score", "truncated", "content"]
    assert (hit["chunk_id"], hit["doc_id"], hit["regions"], hit["time_window"]) == (
        "doc_0002#0", "doc_0002", ["South"], _MARCH)
    assert hit["vector_score"] is None and hit["rerank_score"] is None and hit["truncated"] is False
    assert (out["embed_tokens"], out["rerank_calls"], out["rerank_tokens"]) == (0, 0, 0)
    assert out["unknown_exclude_ids"] == ["doc_0001#5"]


def test_empty_scope_is_a_success(stage):
    out = _ok(_search(stage, time_window={"start": "2021-01-01", "end": "2021-01-31"}))
    assert (out["candidates_in_scope"], out["chunks"]) == (0, [])


@pytest.mark.parametrize("fields,field", [({"region": "north"}, "region"),
                                          ({"time_window": {"start": "2019-03-01"}}, "time_window")])
def test_bad_filters_keep_the_frozen_text(stage, fields, field):
    assert _error(_search(stage, **fields)).startswith(
        f"Error executing tool search_documents: INVALID_FILTER: retryable=false; field={field};")


@pytest.mark.parametrize("fields", [
    {"collection": "x"}, {"top_k": 9}, {"top_k": 0}, {"max_chars": 199}, {"max_chars": 2001}, {"query": "  "},
    {"query": "x" * 1001}, {"exclude_chunk_ids": ["doc_0001#0"] * 101}, {"attempt": 3},
    {"client_call_id": "has space"}, {"db_path": ""},
])
def test_arguments_outside_the_model_are_rejected_without_a_code(stage, fields):
    text = _error(_search(stage, **fields))
    assert "validation error" in text and "retryable=" not in text


def test_read_in_request_order_with_neighbours_and_missing_ids(stage):
    out = _ok(_read(stage, ["doc_0005#0", "doc_0002#0", "doc_0005#0", "doc_0002#1", "nonsense"]))
    assert list(out) == ["missing_chunk_ids", "chunks"]
    assert out["missing_chunk_ids"] == ["doc_0002#1", "nonsense"]
    assert [c["chunk_id"] for c in out["chunks"]] == ["doc_0005#0", "doc_0002#0"]
    first = out["chunks"][0]
    assert list(first) == ["chunk_id", "doc_id", "regions", "time_window", "prev_chunk_id", "next_chunk_id",
                           "truncated", "content"]
    assert (first["prev_chunk_id"], first["next_chunk_id"], first["truncated"]) == (None, None, False)


@pytest.mark.parametrize("fields", [{"chunk_ids": []}, {"chunk_ids": ["doc_0001#0"] * 6}, {"max_chars": 4001},
                                    {"attempt": 1}])
def test_read_arguments(stage, fields):
    body = {"chunk_ids": ["doc_0001#0"], "client_call_id": "run_r02", **_paths(stage), **fields}
    assert "validation error" in _error(_call("read_chunks", {"input": body}))


def test_read_errors_carry_the_read_prefix(stage):
    (Path(stage["index_dir"]) / ar.LABELS_FILENAME).unlink()
    assert _error(_read(stage, ["doc_0001#0"])) == (
        "Error executing tool read_chunks: INDEX_CONFIG_MISMATCH: retryable=false; "
        "the index does not match its configuration")


def test_long_passages_are_cut_and_neighbours_named(stage, monkeypatch):
    index = ar.open_stage_index(stage["db_path"], stage["index_dir"])
    first = index.find("doc_0001", 0)
    index.texts[first] = "a" * 500
    index.chunks_of[index.doc_of[first]].append("second")
    index.doc_of["second"], index.texts["second"] = index.doc_of[first], "b"
    monkeypatch.setattr(ar, "open_stage_index", lambda db, directory: index)
    (a, b) = _ok(_read(stage, ["doc_0001#0", "doc_0001#1"], max_chars=200))["chunks"]
    assert (a["content"], a["truncated"], a["next_chunk_id"]) == ("a" * 200, True, "doc_0001#1")
    assert (b["prev_chunk_id"], b["next_chunk_id"], b["truncated"]) == ("doc_0001#0", None, False)


_HYBRID = {"embedding_provider": "openai", "vector_dimension": 2}


@pytest.mark.parametrize("reported,expected", [(37, 37), (None, None)])
def test_rerank_tokens_from_a_remote_reranker(stage, hybrid, monkeypatch, reported, expected):
    class Remote:
        last_total_tokens = None

        def rerank(self, query, candidates, top_k):
            self.last_total_tokens = reported
            return [c.model_copy(update={"rerank_score": 1.0, "final_score": 1.0}) for c in candidates[:top_k]]

    monkeypatch.setattr(ar, "build_reranker", lambda resolved, **o: Remote())
    out = _ok(_search(stage, reranker_provider="voyage", **_HYBRID))
    assert (out["retrieval_mode"], out["rerank_calls"], out["rerank_tokens"]) == ("hybrid_rerank", 1, expected)
    local = _ok(_search(stage, reranker_provider="crossencoder", **_HYBRID))
    assert (local["rerank_calls"], local["rerank_tokens"]) == (1, 0)


def test_unreported_embedding_usage_is_null(stage, hybrid):
    # the stub has no embed_with_usage, so nothing is reported
    assert _ok(_search(stage, **_HYBRID))["embed_tokens"] is None


@pytest.mark.parametrize("optional", [True, False])
def test_openai_provider_without_usage(monkeypatch, optional):
    provider = OpenAIEmbeddingProvider(api_key="test", dim=2, usage_optional=optional)
    response = SimpleNamespace(usage=None, data=[SimpleNamespace(index=0, embedding=[1.0, 0.0])])
    monkeypatch.setattr(provider, "_client",
                        SimpleNamespace(embeddings=SimpleNamespace(create=lambda **k: response)))
    if optional:
        assert provider.embed(["x"]) == [[1.0, 0.0]] and provider.usage_missing
    else:  # unchanged for every other caller
        with pytest.raises(AttributeError):
            provider.embed(["x"])
