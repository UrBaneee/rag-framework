"""RAG-4: a way to say "nothing found", and the signals to judge a result by."""

from __future__ import annotations

import pytest

from rag.app.mcp_server.schemas import RetrievalScores
from rag.core.contracts.candidate import Candidate
from rag.core.contracts.chunk import Chunk
from rag.infra.indexes.bm25_local import BM25LocalIndex
from rag.infra.indexes.faiss_local import FaissLocalIndex
from rag.pipelines.query_pipeline import QueryPipeline
from rag.pipelines.retrieval_params import RetrievalParams


class _Trace:
    def __init__(self) -> None:
        self.runs: list[tuple[str, dict]] = []

    def save_run(self, run_type, metadata):
        self.runs.append((run_type, metadata))
        return f"run{len(self.runs)}"


class _Embedder:
    def embed(self, texts):
        return [[1.0, 0.0] for _ in texts]


class _KeepOrderReranker:
    def rerank(self, query, candidates, top_k):
        return [
            c.model_copy(update={"rerank_score": 0.5, "final_score": 0.5})
            for c in candidates[:top_k]
        ]


def _chunk(i: int, text: str, vector: list[float]) -> Chunk:
    return Chunk(
        chunk_id=f"c{i}",
        doc_id=f"d{i}",
        display_text=text,
        stable_text=text,
        chunk_signature=f"sig{i}",
        embedding=vector,
        token_count=len(text.split()),
    )


CHUNKS = [
    _chunk(0, "warehouse move in the west region", [1.0, 0.0]),
    _chunk(1, "return policy update for central", [0.0, 1.0]),
    _chunk(2, "promotion calendar for the north", [-1.0, 0.0]),
    _chunk(3, "stockout report from the east", [0.0, -1.0]),
    _chunk(4, "partner dispute meeting notes", [0.6, 0.8]),
]


@pytest.fixture()
def indexes():
    bm25, vec = BM25LocalIndex(), FaissLocalIndex()
    bm25.add(CHUNKS)
    vec.add(CHUNKS)
    return bm25, vec


class TestMinResults:
    # A Chinese query over English text with no shared token: the language
    # filter drops everything, and only the backstop brings one back.
    QUERY = "仓库搬迁"

    def _query(self, bm25, **kwargs):
        trace = _Trace()
        result = QueryPipeline(keyword_index=bm25, trace_store=trace, top_k=3, **kwargs).query(
            self.QUERY
        )
        assert result.error is None
        return result, trace

    def test_default_keeps_one_result(self, indexes):
        result, trace = self._query(indexes[0])
        assert len(result.candidates) == 1
        assert "min_results" not in trace.runs[0][1]

    def test_zero_allows_an_empty_result(self, indexes):
        result, trace = self._query(indexes[0], min_results=0)
        assert result.candidates == []
        assert result.citations == []
        assert trace.runs[0][1]["min_results"] == 0

    def test_negative_is_rejected(self, indexes):
        with pytest.raises(ValueError):
            QueryPipeline(keyword_index=indexes[0], trace_store=_Trace(), min_results=-1)


class TestScores:
    def _query(self, indexes, reranker=None):
        bm25, vec = indexes
        params = RetrievalParams(
            bm25_top_k=2, vector_top_k=3, fusion_pool_size=10, rerank_top_k=8, rrf_k=60
        )
        pipeline = QueryPipeline(
            keyword_index=bm25,
            vector_index=vec,
            embedding_provider=_Embedder(),
            trace_store=_Trace(),
            reranker=reranker,
            top_k=2,
            params=params,
        )
        result = pipeline.query("warehouse west")
        assert result.error is None
        return result.candidates

    def test_both_scores_survive_fusion(self, indexes):
        best = self._query(indexes)[0]
        scores = RetrievalScores.from_candidate(best)
        assert best.chunk_id == "c0"
        assert scores.retrieval_source == "both"
        assert scores.bm25_score > 0
        assert scores.vector_score == pytest.approx(0.0)
        assert scores.rrf_score > 0
        assert scores.rerank_score is None

    def test_both_scores_survive_reranking(self, indexes):
        scores = RetrievalScores.from_candidate(
            self._query(indexes, reranker=_KeepOrderReranker())[0]
        )
        assert scores.rerank_score == 0.5
        assert scores.bm25_score > 0 and scores.vector_score is not None

    def test_vector_score_is_negated_squared_l2(self, indexes):
        hits = {c.chunk_id: c for c in indexes[1].search([1.0, 0.0], top_k=5)}
        for chunk_id, cosine in (("c0", 1.0), ("c4", 0.6), ("c1", 0.0), ("c2", -1.0)):
            assert 1 + hits[chunk_id].vector_score / 2 == pytest.approx(cosine)

    def test_single_source_results_report_a_null_for_the_other(self):
        one = Candidate(
            chunk_id="c", doc_id="d", display_text="t", stable_text="t", bm25_score=0.0
        )
        scores = RetrievalScores.from_candidate(one)
        assert (scores.retrieval_source, scores.bm25_score, scores.vector_score) == (
            "bm25_only",
            0.0,
            None,
        )
