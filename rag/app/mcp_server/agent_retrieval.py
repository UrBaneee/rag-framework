"""Core of the agent-facing retrieval tools ``search_documents`` and ``read_chunks``.

Frozen interface: V2 handoff 2.7 #47 and #62, appendix JJ.1 with line 11 from
appendix MM; the 12 lines have SHA-256
b7c41888e80781bb8bdfc8a70880a5d61d72c21a46324277991f41c10d35ce9f.
Filters, error codes and ``retryable`` flag are those of 2.7 #38. The stage index is read without
writing to it; the trace store is a separate database. The MCP models are in
``schemas.py``; the two existing retrieval tools do not use this module.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional

from rag.core.contracts.candidate import Candidate
from rag.core.contracts.doc_labels import (
    REGIONS,
    DocLabels,
    TimeWindow,
    matches,
    validate_corpus_labels,
)
from rag.core.errors import (
    IndexConfigMismatchError,
    IndexNotFoundError,
    InvalidFilterError,
    RagMCPError,
    RetrievalInternalError,
    RetrievalTimeoutError,
)
from rag.app.mcp_server.index_validation import validate_index_compatibility
from rag.app.mcp_server.retrieval_config import (
    build_embedding_provider,
    build_reranker,
    resolve_embedding_config,
    resolve_reranker_config,
)
from rag.infra.indexes.index_manager import IndexManager
from rag.infra.stores.docstore_readonly import ReadOnlyDocStore
from rag.infra.stores.tracestore_sqlite import SQLiteTraceStore
from rag.pipelines.query_pipeline import QueryPipeline
from rag.pipelines.retrieval_params import load_retrieval_params

logger = logging.getLogger(__name__)

DEADLINE_S = 12.0
LABELS_FILENAME = "labels.jsonl"  # sits in the index directory
ALLOWED_ROOTS_ENV = "RAG_ALLOWED_INDEX_ROOTS"  # os.pathsep-separated

# What the agent is told. The text must not carry filesystem paths, so the
# original exception message only goes to the server log.
_SAFE_DETAIL = {
    "INDEX_NOT_FOUND": "no usable index for this request",
    "INDEX_CONFIG_MISMATCH": "the index does not match its configuration",
    "EMBEDDING_PROVIDER_UNAVAILABLE": "the embedding provider is unavailable",
    "RERANKER_UNAVAILABLE": "the reranker is unavailable",
    "RETRIEVAL_INTERNAL_ERROR": "retrieval failed",
}
_RETRYABLE = {"RETRIEVAL_TIMEOUT", "RETRIEVAL_INTERNAL_ERROR"}
_PUBLIC_ID = re.compile(r"(doc_[0-9]{4,6})#(0|[1-9][0-9]*)")


def tool_error(cls: type[RagMCPError], detail: str = "") -> RagMCPError:
    """``<CODE>: retryable=<true|false>; <detail>`` (appendix W.2 (1) item 2)."""
    flag = "true" if cls.error_code in _RETRYABLE else "false"
    return cls(f"retryable={flag}; {detail or _SAFE_DETAIL.get(cls.error_code, '')}")


# ── Paths and filters ────────────────────────────────────────────────────────


def check_allowed_paths(*paths: str | Path) -> None:
    """Refuse index paths outside ``RAG_ALLOWED_INDEX_ROOTS``; unset allows all."""
    raw = os.environ.get(ALLOWED_ROOTS_ENV)
    if raw is None:
        return
    # Set but empty allows nothing rather than everything.
    roots = [Path(p).resolve() for p in raw.split(os.pathsep) if p]
    for path in paths:
        resolved = Path(path).resolve()
        if not any(resolved.is_relative_to(root) for root in roots):
            logger.warning("path outside %s: %s", ALLOWED_ROOTS_ENV, resolved)
            raise tool_error(IndexNotFoundError, "the index is outside the allowed roots")


@dataclass(frozen=True)
class Filters:
    region: Optional[str] = None
    window: Optional[TimeWindow] = None

    @property
    def active(self) -> bool:
        return self.region is not None or self.window is not None

    def as_dict(self) -> dict[str, Any]:
        return {
            "region": self.region,
            "time_window": self.window.model_dump(mode="json") if self.window else None,
        }


def parse_filters(region: Optional[str], time_window: Optional[Mapping[str, Any]]) -> Filters:
    """Check the two frozen filter values; bad ones raise ``INVALID_FILTER``."""
    if region is not None and region not in REGIONS:
        raise tool_error(InvalidFilterError, f"field=region; allowed={','.join(REGIONS)}")
    window = None
    if time_window is not None:
        bad = "field=time_window; give start and end as YYYY-MM-DD, end not before start"
        if set(time_window) != {"start", "end"} or not all(
            isinstance(v, str) for v in time_window.values()
        ):
            raise tool_error(InvalidFilterError, bad)
        try:
            window = TimeWindow(**time_window)
        except ValueError:
            raise tool_error(InvalidFilterError, bad) from None
    return Filters(region=region, window=window)


# ── Stage index ──────────────────────────────────────────────────────────────


@dataclass
class StageIndex:
    """A frozen index with its labels, checked to belong together."""

    manager: IndexManager
    labels: dict[str, DocLabels]  # internal doc_id -> label (its doc_id is the opaque one)
    texts: dict[str, str]  # chunk_id -> display text
    doc_of: dict[str, str]  # chunk_id -> internal doc_id
    chunks_of: dict[str, list[str]]  # internal doc_id -> chunk ids in document order

    def in_scope(self, filters: Filters) -> set[str]:
        return {
            chunk_id
            for chunk_id, doc_id in self.doc_of.items()
            if matches(self.labels[doc_id], region=filters.region, window=filters.window)
        }

    def position(self, chunk_id: str) -> tuple[DocLabels, int]:
        doc_id = self.doc_of[chunk_id]
        return self.labels[doc_id], self.chunks_of[doc_id].index(chunk_id)

    def public_id(self, chunk_id: str) -> str:
        """``doc_0007#2``: opaque document id and 0-based position in it."""
        label, ordinal = self.position(chunk_id)
        return f"{label.doc_id}#{ordinal}"

    def resolve(self, public_id: str) -> Optional[str]:
        """The chunk a public id names, or None."""
        match = _PUBLIC_ID.fullmatch(public_id)
        return self.find(match[1], int(match[2])) if match else None

    def find(self, opaque_doc_id: str, ordinal: int) -> Optional[str]:
        """The chunk at a position of a labelled document, or None."""
        for doc_id, label in self.labels.items():
            if label.doc_id == opaque_doc_id:
                chunks = self.chunks_of.get(doc_id, [])
                return chunks[ordinal] if 0 <= ordinal < len(chunks) else None
        return None


def open_stage_index(db_path: str | Path, index_dir: str | Path) -> StageIndex:
    """Open an index read-only and check document store, indexes and labels agree.

    Raises ``INDEX_NOT_FOUND`` when the store or BM25 index is missing and
    ``INDEX_CONFIG_MISMATCH`` for anything that does not fit together: no label
    sidecar, labels not one-to-one with the documents by content hash, or index
    chunks that differ from the store's.
    """
    check_allowed_paths(db_path, index_dir)

    def mismatch(why: str) -> RagMCPError:
        logger.error("stage index rejected: %s", why)
        return tool_error(IndexConfigMismatchError)

    index_dir = Path(index_dir)
    if not Path(db_path).is_file() or not (index_dir / "bm25.pkl").is_file():
        raise tool_error(IndexNotFoundError)
    sidecar = index_dir / LABELS_FILENAME
    if not sidecar.is_file():
        raise mismatch("no label sidecar")
    try:
        records = sidecar.read_text(encoding="utf-8").splitlines()
        labels = validate_corpus_labels(json.loads(x) for x in records if x.strip())
        store = ReadOnlyDocStore(db_path)
        hashes = store.content_hashes()
        chunks = store.chunks()
        manager = IndexManager(index_dir=index_dir)
    except Exception as exc:
        raise mismatch(f"unreadable: {exc}") from None

    by_hash = {label.content_sha256: label for label in labels}
    if len(by_hash) != len(labels) or len(set(hashes.values())) != len(hashes):
        raise mismatch("two documents have the same content")
    if set(by_hash) != set(hashes.values()):
        raise mismatch("labels and documents are not one-to-one")

    stored = {c.chunk_id for c in chunks}
    if any(c.doc_id not in hashes for c in chunks):
        raise mismatch("chunks without a document")
    indexed = [manager.bm25.chunk_ids]
    if manager.faiss.dimension:
        indexed.append(manager.faiss.chunk_ids)
    # A repeated id means two documents share a chunk, and the store kept one.
    if any(len(ids) != len(stored) or set(ids) != stored for ids in indexed):
        raise mismatch("index chunks differ from the document store")

    chunks_of: dict[str, list[str]] = {}
    for chunk in chunks:
        chunks_of.setdefault(chunk.doc_id, []).append(chunk.chunk_id)
    return StageIndex(
        manager=manager,
        labels={doc_id: by_hash[h] for doc_id, h in hashes.items()},
        texts={c.chunk_id: c.display_text for c in chunks},
        doc_of={c.chunk_id: c.doc_id for c in chunks},
        chunks_of=chunks_of,
    )


# ── Search ───────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class SearchRequest:
    """Internal request. Paths and provider settings come from the harness."""

    query: str
    top_k: int
    db_path: str
    index_dir: str
    trace_db_path: str
    client_call_id: str
    attempt: int
    region: Optional[str] = None
    time_window: Optional[Mapping[str, Any]] = None
    exclude_chunk_ids: tuple[str, ...] = ()  # public ids
    embedding_provider: Optional[str] = "server_default"
    embedding_model: str = "text-embedding-3-small"
    vector_dimension: int = 1536
    reranker_provider: Optional[str] = "server_default"
    reranker_model: str = ""


@dataclass
class Hit:
    candidate: Candidate  # bm25_score always set; vector_score set whenever vector search ran
    label: DocLabels
    ordinal: int  # position of the chunk within its document
    chunk_id: str  # public id
    retrieval_source: str  # which candidate list(s) brought it in


@dataclass
class SearchOutcome:
    hits: list[Hit]
    candidates_in_scope: int  # chunks passing region/time, before exclusions
    retrieval_mode: str
    embedding_provider: Optional[str]
    embedding_model: Optional[str]
    reranker_provider: Optional[str]
    degraded_reason: Optional[str]
    embed_tokens: Optional[int] = 0  # None: the provider reported no usage
    rerank_calls: int = 0
    rerank_tokens: Optional[int] = 0  # 0 for a local reranker
    unknown_exclude_ids: tuple[str, ...] = ()


class _Attempt:
    """Deadline and progress of one call, shared with its worker thread."""

    def __init__(self, deadline_s: float) -> None:
        self.deadline_s = deadline_s
        self.end = time.monotonic() + deadline_s
        self.abandoned = threading.Event()
        self.stage = "loading"

    def timeout(self) -> RagMCPError:
        return tool_error(
            RetrievalTimeoutError, f"stage={self.stage}; deadline_s={self.deadline_s:g}"
        )

    def remaining(self) -> float:
        left = self.end - time.monotonic()
        if left <= 0 or self.abandoned.is_set():
            raise self.timeout()
        return left


def _is_timeout(exc: BaseException) -> bool:
    # Matches openai.APITimeoutError and voyageai.error.Timeout without importing either.
    return isinstance(exc, TimeoutError) or any(
        c.__name__ in ("APITimeoutError", "Timeout") for c in type(exc).__mro__
    )


class _Scoped:
    """An index restricted to some chunks *before* the per-index cut.

    The whole ranking is fetched, so every chunk's score is known and results
    can report both scores.
    """

    def __init__(self, index, size: int, allowed: set[str]) -> None:
        self._index, self._size, self._allowed = index, size, allowed
        self.scores: dict[str, float] = {}

    def search(self, query, top_k, collection=None):
        ranked = self._index.search(query, top_k=self._size)
        for c in ranked:
            self.scores[c.chunk_id] = c.bm25_score if c.vector_score is None else c.vector_score
        return [c for c in ranked if c.chunk_id in self._allowed][:top_k]


class _Embedder:
    """Records usage and keeps the exception the pipeline would reduce to a string."""

    def __init__(self, provider, attempt: _Attempt) -> None:
        self._provider, self._attempt = provider, attempt
        self.tokens: Optional[int] = 0
        self.error: Optional[BaseException] = None

    def embed(self, texts):
        self._attempt.stage = "embedding"
        self._attempt.remaining()
        try:
            if hasattr(self._provider, "embed_with_usage"):
                result = self._provider.embed_with_usage(texts)
                if getattr(self._provider, "usage_missing", False) or self.tokens is None:
                    self.tokens = None
                else:
                    self.tokens += result.prompt_tokens
                return result.vectors
            self.tokens = None
            return self._provider.embed(texts)
        except Exception as exc:
            self.error = exc
            raise


class _Reranker:
    def __init__(self, reranker, attempt: _Attempt) -> None:
        self._reranker, self._attempt = reranker, attempt
        self.calls = 0
        self.tokens: Optional[int] = None
        self.error: Optional[BaseException] = None

    def rerank(self, query, candidates, top_k):
        self._attempt.stage = "rerank"
        self._attempt.remaining()  # do not start a billed call for an abandoned attempt
        self.calls += 1
        try:
            result = self._reranker.rerank(query, candidates, top_k=top_k)
            self.tokens = getattr(self._reranker, "last_total_tokens", None)
            return result
        except Exception as exc:
            self.error = exc
            raise


def _trace_path(request: SearchRequest) -> Path:
    trace = Path(request.trace_db_path).resolve()
    store = Path(request.db_path).resolve()
    same = trace == store or (trace.exists() and store.exists() and trace.samefile(store))
    if same or trace.is_relative_to(Path(request.index_dir).resolve()):
        raise tool_error(IndexConfigMismatchError, "the trace store must be separate from the index")
    return trace


def _search(request: SearchRequest, attempt: _Attempt) -> SearchOutcome:
    filters = parse_filters(request.region, request.time_window)
    trace_path = _trace_path(request)
    index = open_stage_index(request.db_path, request.index_dir)

    resolved_embed = resolve_embedding_config(
        request.embedding_provider, request.embedding_model, request.vector_dimension
    )
    validation = validate_index_compatibility(index.manager, resolved_embed)
    resolved_rerank = resolve_reranker_config(request.reranker_provider, request.reranker_model)
    embedder = reranker = None
    if validation.use_vector_search:
        embedder = _Embedder(
            build_embedding_provider(
                resolved_embed, timeout=attempt.remaining(), max_retries=0, usage_optional=True
            ),
            attempt,
        )
    if resolved_rerank.provider is not None:
        reranker = _Reranker(build_reranker(resolved_rerank, timeout=attempt.remaining()), attempt)

    mode = "bm25_only"
    if embedder is not None:
        mode = "hybrid_rerank" if reranker is not None else "hybrid"
    in_scope = index.in_scope(filters)
    resolved_ids = {x: index.resolve(x) for x in request.exclude_chunk_ids}
    excluded = {chunk_id for chunk_id in resolved_ids.values() if chunk_id is not None}
    allowed = in_scope - excluded
    outcome = SearchOutcome(
        hits=[],
        candidates_in_scope=len(in_scope),
        retrieval_mode=mode,
        embedding_provider=resolved_embed.provider if embedder else None,
        embedding_model=resolved_embed.model if embedder else None,
        reranker_provider=resolved_rerank.provider,
        degraded_reason=validation.degraded_reason,
        unknown_exclude_ids=tuple(x for x, found in resolved_ids.items() if found is None),
    )

    trace = SQLiteTraceStore(trace_path)
    record = {
        "client_call_id": request.client_call_id,
        "attempt": request.attempt,
        "query": request.query,
        **filters.as_dict(),
        "candidates_in_scope": len(in_scope),
        "excluded": len(request.exclude_chunk_ids),
    }
    trace.save_run(run_type="agent_search", metadata=record)

    if allowed:  # an empty scope needs no embedding call
        size = len(index.doc_of)
        bm25 = _Scoped(index.manager.bm25, size, allowed)
        vector = _Scoped(index.manager.faiss, size, allowed) if embedder else None
        attempt.stage = "search"
        result = QueryPipeline(
            keyword_index=bm25,
            trace_store=trace,
            vector_index=vector,
            embedding_provider=embedder,
            reranker=reranker,
            top_k=request.top_k,
            params=load_retrieval_params(),
            language_filter=False,  # empty only when nothing is in scope
        ).query(request.query)
        if result.error:
            cause = next((p.error for p in (embedder, reranker) if p and p.error), None)
            if cause is not None and _is_timeout(cause):
                raise attempt.timeout()
            attempt.remaining()  # a stage refused because the deadline had passed
            logger.error("agent search failed: %s", result.error)
            raise tool_error(RetrievalInternalError)
        for candidate in result.candidates:
            scores = {"bm25_score": bm25.scores[candidate.chunk_id]}
            if vector is not None:
                scores["vector_score"] = vector.scores[candidate.chunk_id]
            label, ordinal = index.position(candidate.chunk_id)
            source = candidate.source_label  # before the missing score is filled in
            outcome.hits.append(Hit(candidate.model_copy(update=scores), label, ordinal,
                                    index.public_id(candidate.chunk_id), source))
        outcome.embed_tokens = embedder.tokens if embedder else 0
        outcome.rerank_calls = reranker.calls if reranker else 0
        if outcome.rerank_calls and resolved_rerank.provider == "voyage":
            outcome.rerank_tokens = reranker.tokens

    trace.save_run(
        run_type="agent_search_complete",
        metadata={
            **record,
            "chunk_ids": [h.candidate.chunk_id for h in outcome.hits],
            "embed_tokens": outcome.embed_tokens,
            "rerank_calls": outcome.rerank_calls,
            "rerank_tokens": outcome.rerank_tokens,
            # True when the caller had already been told this attempt timed out.
            "abandoned": attempt.abandoned.is_set() or time.monotonic() > attempt.end,
        },
    )
    return outcome


def _guarded(call):
    """Run ``call``; a tool error leaves with the frozen text and no detail.

    Timeouts pass through for the caller to name; other exceptions become
    ``RETRIEVAL_INTERNAL_ERROR``.
    """
    try:
        return call()
    except RagMCPError as exc:
        if exc.detail.startswith("retryable="):
            raise
        # Raised by a shared helper: its detail is not safe to pass on.
        logger.error("agent retrieval failed: %s", exc)
        raise tool_error(type(exc)) from exc
    except Exception as exc:
        logger.exception("agent retrieval failed")
        if _is_timeout(exc):
            raise
        raise tool_error(RetrievalInternalError) from exc


async def search(request: SearchRequest, *, deadline_s: float = DEADLINE_S) -> SearchOutcome:
    """Run one search attempt under the deadline, off the event loop.

    On timeout the worker thread cannot be stopped and may still be running
    when the retry arrives. Each attempt loads its own index objects and
    clients, so the two share nothing but the trace database; the late one
    starts no further billed call and marks its record ``abandoned``.
    """
    attempt = _Attempt(deadline_s)

    def run() -> SearchOutcome:
        try:
            return _guarded(lambda: _search(request, attempt))
        except RagMCPError:
            raise
        except Exception as exc:
            if _is_timeout(exc):
                raise attempt.timeout() from None
            raise tool_error(RetrievalInternalError) from exc

    try:
        outcome = await asyncio.wait_for(asyncio.to_thread(run), timeout=deadline_s)
    except TimeoutError:
        attempt.abandoned.set()
        raise attempt.timeout() from None
    if time.monotonic() > attempt.end:
        raise attempt.timeout()
    return outcome


# ── Read ─────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class ReadRequest:
    chunk_ids: tuple[str, ...]  # public ids
    db_path: str
    index_dir: str
    trace_db_path: str
    client_call_id: str


@dataclass
class Passage:
    chunk_id: str
    label: DocLabels
    prev_chunk_id: Optional[str]
    next_chunk_id: Optional[str]
    text: str


@dataclass
class ReadOutcome:
    missing_chunk_ids: list[str]
    passages: list[Passage]  # in request order


def _read(request: ReadRequest) -> ReadOutcome:
    trace_path = _trace_path(request)
    index = open_stage_index(request.db_path, request.index_dir)
    outcome = ReadOutcome([], [])
    for public_id in dict.fromkeys(request.chunk_ids):
        chunk_id = index.resolve(public_id)
        if chunk_id is None:
            outcome.missing_chunk_ids.append(public_id)
            continue
        label, ordinal = index.position(chunk_id)
        siblings = index.chunks_of[index.doc_of[chunk_id]]
        outcome.passages.append(Passage(
            chunk_id=public_id,
            label=label,
            prev_chunk_id=f"{label.doc_id}#{ordinal - 1}" if ordinal > 0 else None,
            next_chunk_id=f"{label.doc_id}#{ordinal + 1}" if ordinal + 1 < len(siblings) else None,
            text=index.texts[chunk_id],
        ))
    SQLiteTraceStore(trace_path).save_run(run_type="agent_read", metadata={
        "client_call_id": request.client_call_id,
        "chunk_ids": [p.chunk_id for p in outcome.passages],
        "missing_chunk_ids": outcome.missing_chunk_ids,
    })
    return outcome


async def read(request: ReadRequest) -> ReadOutcome:
    """Read passages by public id. No external call and no deadline."""

    def run() -> ReadOutcome:
        try:
            return _guarded(lambda: _read(request))
        except RagMCPError:
            raise
        except Exception as exc:  # a timeout from the filesystem
            raise tool_error(RetrievalInternalError) from exc

    return await asyncio.to_thread(run)
