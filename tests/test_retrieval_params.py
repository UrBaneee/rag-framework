"""RAG-2: candidate pools sized separately from the number of results."""

from __future__ import annotations

from typing import Optional

import pytest

from rag.core.contracts.candidate import Candidate, RetrievalSource
from rag.pipelines.query_pipeline import QueryPipeline
from rag.pipelines.retrieval_params import RetrievalParams, load_retrieval_params

PARAMS = RetrievalParams(
    bm25_top_k=20, vector_top_k=15, fusion_pool_size=30, rerank_top_k=8, rrf_k=60
)


def _cand(i: int, *, text: Optional[str] = None, **scores) -> Candidate:
    text = text or f"chunk {i}"
    return Candidate(
        chunk_id=f"c{i:03d}",
        doc_id=f"d{i:03d}",
        display_text=text,
        stable_text=text,
        **scores,
    )


class _Index:
    """Returns the first top_k of a fixed ranking and remembers each call."""

    def __init__(self, ranked: list[Candidate]) -> None:
        self.ranked = ranked
        self.asked: list[int] = []

    def search(self, query, top_k, collection=None):
        self.asked.append(top_k)
        return self.ranked[:top_k]


class _Embedder:
    def embed(self, texts):
        return [[0.0] for _ in texts]


class _ReversingReranker:
    def __init__(self) -> None:
        self.seen: list[int] = []
        self.asked: list[int] = []

    def rerank(self, query, candidates, top_k):
        self.seen.append(len(candidates))
        self.asked.append(top_k)
        return list(reversed(candidates))[:top_k]


class _Trace:
    def __init__(self) -> None:
        self.runs: list[tuple[str, dict]] = []

    def save_run(self, run_type, metadata):
        self.runs.append((run_type, metadata))
        return f"run{len(self.runs)}"


def _indexes(n: int = 100):
    bm25 = _Index(
        [_cand(i, bm25_score=float(n - i), retrieval_source=RetrievalSource.BM25) for i in range(n)]
    )
    vec = _Index(
        [_cand(i, vector_score=-float(n - i), retrieval_source=RetrievalSource.VECTOR)
         for i in reversed(range(n))]
    )
    return bm25, vec


def _run(top_k: int, params=None, reranker=None, query: str = "q", **kwargs):
    bm25, vec = _indexes()
    trace = _Trace()
    pipeline = QueryPipeline(
        keyword_index=bm25,
        vector_index=vec,
        embedding_provider=_Embedder(),
        trace_store=trace,
        reranker=reranker,
        top_k=top_k,
        params=params,
        **kwargs,
    )
    result = pipeline.query(query)
    assert result.error is None
    return result, bm25, vec, trace


class TestWithoutParams:
    def test_every_stage_is_sized_by_top_k(self):
        reranker = _ReversingReranker()
        result, bm25, vec, trace = _run(5, reranker=reranker)
        assert (bm25.asked, vec.asked) == ([5], [5])
        assert (reranker.seen, reranker.asked) == ([5], [5])
        assert len(result.candidates) == 5
        assert "retrieval_params" not in trace.runs[0][1]


class TestWithParams:
    def test_pool_is_larger_than_the_result(self):
        reranker = _ReversingReranker()
        result, bm25, vec, trace = _run(5, params=PARAMS, reranker=reranker)
        assert (bm25.asked, vec.asked) == ([20], [15])
        assert (reranker.seen, reranker.asked) == ([30], [8])
        assert len(result.candidates) == 5
        assert len(result.citations) == 5
        assert trace.runs[0][1]["retrieval_params"] == PARAMS.as_dict()

    def test_rerank_top_k_caps_the_result_when_reranking(self):
        result, *_ = _run(12, params=PARAMS, reranker=_ReversingReranker())
        assert len(result.candidates) == 8

    def test_rerank_top_k_is_ignored_without_a_reranker(self):
        result, *_ = _run(12, params=PARAMS)
        assert len(result.candidates) == 12

    def test_pools_are_never_smaller_than_top_k(self):
        result, bm25, vec, _ = _run(50, params=PARAMS)
        assert (bm25.asked, vec.asked) == ([50], [50])
        assert len(result.candidates) == 50

    def test_language_filter_runs_on_the_pool_so_the_result_refills(self):
        # Ranks 0-2 are Latin text with no keyword overlap, so a Chinese query
        # drops them. Sized by top_k that leaves 2; from a pool it leaves 5.
        ranked = [
            _cand(i, text=("english only" if i < 3 else "中文内容"), bm25_score=0.0)
            for i in range(30)
        ]
        counts = []
        for params in (None, PARAMS):
            pipeline = QueryPipeline(
                keyword_index=_Index(ranked), trace_store=_Trace(), top_k=5, params=params
            )
            counts.append(len(pipeline.query("中文问题").candidates))
        assert counts == [2, 5]


class TestConfig:
    def test_settings_yaml_values_are_read(self):
        assert load_retrieval_params().as_dict() == {
            "bm25_top_k": 20,
            "vector_top_k": 20,
            "fusion_pool_size": 40,
            "rerank_top_k": 8,
            "rrf_k": 60,
        }

    def test_profile_overrides_apply(self):
        params = load_retrieval_params("local_fast")
        assert (params.bm25_top_k, params.vector_top_k, params.rerank_top_k) == (10, 10, 5)

    @pytest.mark.parametrize("bad", [0, -1, 2.5, "20", True])
    def test_non_positive_or_non_integer_values_are_rejected(self, bad):
        with pytest.raises(ValueError):
            RetrievalParams.from_config({**PARAMS.as_dict(), "bm25_top_k": bad})

    def test_missing_key_is_rejected(self):
        section = PARAMS.as_dict()
        del section["fusion_pool_size"]
        with pytest.raises(ValueError, match="fusion_pool_size"):
            RetrievalParams.from_config(section)


class TestCallers:
    """The two real callers opt in explicitly; by default nothing changes."""

    @pytest.fixture()
    def corpus(self, tmp_path):
        from rag.app.mcp_server.schemas import IngestToolInput
        from rag.app.mcp_server.server import rag_ingest

        doc = tmp_path / "doc.txt"
        doc.write_text("The west region warehouse moved in December.")
        paths = {"db_path": str(tmp_path / "rag.db"), "index_dir": str(tmp_path / "idx")}
        assert rag_ingest(IngestToolInput(source_path=str(doc), **paths)).error is None
        return paths

    def test_shared_retrieval_core_passes_the_opt_ins(self, corpus):
        from rag.app.mcp_server.schemas import RetrieveInput
        from rag.app.mcp_server.server import _run_retrieval

        request = RetrieveInput(query="仓库搬迁", **corpus)
        assert len(_run_retrieval(request).query_result.candidates) == 1
        opted = _run_retrieval(request, params=PARAMS, min_results=0)
        assert opted.query_result.candidates == []

    def test_wiring_builds_the_pipeline_with_or_without_params(self, corpus):
        from rag.app.mcp_server.wiring import build_query_pipeline

        common = {**corpus, "top_k": 5, "enable_generation": False}
        assert build_query_pipeline(**common)._params is None
        assert build_query_pipeline(**common, retrieval_params=PARAMS)._params == PARAMS
