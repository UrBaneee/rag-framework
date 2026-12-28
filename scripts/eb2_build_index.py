#!/usr/bin/env python3
"""Build the event-benchmark development index for one of the two systems. PAID.

``--system v1`` builds with the code of the ``v1-final`` worktree (``--rag-root``,
read and run only, commit 7809b83), ``--system v2`` with this repository, which
adds ``labels.jsonl`` to the index directory and freezes the document store.
Both use ``text-embedding-3-small``, 1536 dimensions and 512-token chunks, with
no LLM enrichment.

Spending: the key is read from ``--key-file`` into memory only (never the
environment). Before every request the script adds an upper bound of its tokens
(one per UTF-8 byte) to what was already counted and refuses if that could pass
``--max-usd``. Before anything is sent it also refuses if the documents' bytes
alone pass the limit (chunks overlap, so slightly more than that is sent).
No request is retried. Before sending, the run adds its whole
``--max-usd`` to ``--ledger`` and is refused if the entries would exceed
``--total-usd``, so all runs sharing one ledger, failed ones included, stay
within that total. Both limits assume ``--price-per-million`` is the price the
service charges. ``--dry-run`` checks the code and the corpus, prints the upper
bound and stops: no key is read, nothing is created or sent. The
pipeline asks for each document's vectors twice; they are sent once.

Documents that share a whole (tiny) chunk share its id. The store keeps one
copy; so, after ingestion, does BM25 (``drop_repeated_entries``), in both
systems. The receipt's ``keyword_repeats`` counts what was dropped.

``--out`` must not exist. It gets ``rag.db``, ``indexes/`` and
``index_receipt.json`` (hashes and counts only). A failed run leaves a receipt
with ``"complete": false``; remove the directory before another attempt.

    python scripts/eb2_build_index.py --system v1 --phase dev \
        --rag-root /Users/yintianyi/rag-framework-v1-final \
        --corpus <corpus dir> --labels <labels.jsonl> --out <dir> \
        --key-file <env file> --max-usd 0.012 --total-usd 0.05 \\
        --ledger <file> [--base-url URL] [--dry-run]
"""

from __future__ import annotations

import argparse
import fcntl
import json
import platform
import shutil
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parent
sys.path.insert(0, str(_HERE))
import eb2_corpus_hash as ch  # noqa: E402

V1_COMMIT = "7809b83af55315778ab01375404856f5a40d3773"
MODEL, DIMENSION, TOKEN_BUDGET, BATCH = "text-embedding-3-small", 1536, 512, 64
USD_PER_MILLION = 0.02  # rag/infra/llm/pricing.py; pass --price-per-million for another service
DEFAULT_BASE_URL = "https://api.openai.com/v1"


class SpendLimit(RuntimeError):
    pass


def read_key(path: Path, name: str) -> str:
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        key, sep, value = line.strip().removeprefix("export ").partition("=")
        if sep and key.strip() == name:
            value = value.strip().strip("\"'")
            if value:
                return value
    raise SystemExit(f"{name} is not set in the key file")


class Meter:
    """The embedding provider the ingest pipeline gets: one request per batch,
    no retries, and a spending limit checked before each request."""

    model = MODEL
    dim = DIMENSION

    def __init__(self, send, max_usd: float, price: float):
        self._send = send  # texts -> (vectors, prompt tokens or None)
        self._limit, self._price = max_usd, price
        self.requests = self.tokens = 0
        self.usage_reported = True
        self.stopped: str | None = None
        self._last: tuple[list[str], object] | None = None

    @property
    def cost(self) -> float:
        return self.tokens * self._price / 1e6

    def bound(self, texts) -> float:
        return sum(len(t.encode("utf-8")) for t in texts) * self._price / 1e6

    def embed_with_usage(self, texts):
        from rag.infra.embedding.base_embedding import EmbeddingResult

        if self._last and self._last[0] == texts:
            return self._last[1]
        vectors, tokens = [], 0
        for i in range(0, len(texts), BATCH):
            batch = texts[i:i + BATCH]
            if self.stopped:
                raise SpendLimit(self.stopped)
            if self.cost + self.bound(batch) > self._limit:
                self.stopped = "the next request could pass the spending limit"
                raise SpendLimit(self.stopped)
            self.requests += 1
            try:
                got, used = self._send(batch)
            except Exception as exc:
                self.stopped = f"a request failed: {type(exc).__name__}"
                raise
            if used is None:  # count the upper bound, so the limit still holds
                self.usage_reported = False
                used = sum(len(t.encode("utf-8")) for t in batch)
            self.tokens += used
            tokens += used
            vectors += got
        result = EmbeddingResult(vectors=vectors, model=MODEL, prompt_tokens=tokens)
        self._last = (list(texts), result)
        return result

    def embed(self, texts):
        return self.embed_with_usage(texts).vectors


def openai_sender(key: str, base_url: str):
    from openai import OpenAI

    client = OpenAI(api_key=key, base_url=base_url, max_retries=0, timeout=60.0)

    def send(texts):
        response = client.embeddings.create(model=MODEL, input=texts)
        vectors = [item.embedding for item in sorted(response.data, key=lambda item: item.index)]
        return vectors, response.usage.prompt_tokens if response.usage else None

    return send


def reserve(ledger: Path, system: str, phase: str, amount: float, total: float) -> None:
    """Charge a run's whole limit to the ledger before it sends anything."""
    ledger.parent.mkdir(parents=True, exist_ok=True)
    with open(ledger, "a+", encoding="utf-8") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        handle.seek(0)
        spent = sum(json.loads(line)["reserved_usd"] for line in handle if line.strip())
        if spent + amount > total + 1e-12:
            raise SystemExit(f"the ledger already holds {spent:.6f} USD of {total}; nothing was sent")
        handle.write(json.dumps({"system": system, "phase": phase, "reserved_usd": amount}) + "\n")


def _git(root: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, check=True).stdout.strip()


def check_code(system: str, root: Path) -> str:
    """The commit of the code that will build the index; refuses anything else."""
    commit = _git(root, "rev-parse", "HEAD")
    if system == "v1":
        if commit != V1_COMMIT or _git(root, "status", "--porcelain"):
            raise SystemExit("--rag-root is not the clean v1-final worktree")
    elif root != _REPO or _git(root, "status", "--porcelain", "--", "rag", "scripts"):
        raise SystemExit("the v2 index is built by this repository's committed code")
    return commit


def import_from(root: Path) -> None:
    """Make ``rag`` come from ``root``, ahead of the installed package, and check."""
    if any(name == "rag" or name.startswith("rag.") for name in sys.modules):
        raise SystemExit("rag was imported before its root was chosen")
    sys.dont_write_bytecode = True  # nothing is written into a worktree
    sys.path.insert(0, str(root))
    check_imports(root)


def check_imports(root: Path) -> None:
    import rag

    outside = [name for name, module in sys.modules.items()
               if (name == "rag" or name.startswith("rag.")) and getattr(module, "__file__", None)
               and not Path(module.__file__).resolve().is_relative_to(root)]
    if outside or not Path(rag.__file__).resolve().is_relative_to(root):
        raise SystemExit(f"rag is not imported from the chosen root: {outside[:3]}")


def drop_repeated_entries(db_path: str, bm25) -> dict:
    """Leave the keyword index one entry for each chunk id, as the store has.

    A chunk id is a hash of the chunk's text blocks, so documents that share a
    whole chunk share its id. The store and the vector index keep the last one
    written; BM25 keeps all, and v2 refuses to open such an index. An id is
    repaired only if every copy has the stored chunk's text: the copy of the
    stored chunk's document stays. Anything else is left for the check to fail.
    """
    with closing(sqlite3.connect(db_path)) as conn:
        stored = {row[0]: row[1:] for row in
                  conn.execute("SELECT chunk_id, doc_id, stable_text, display_text FROM chunks")}
    chunks = bm25._chunks  # neither version has a public way to remove one copy
    positions: dict[str, list[int]] = {}
    for i, chunk in enumerate(chunks):
        positions.setdefault(chunk.chunk_id, []).append(i)
    dropped: set[int] = set()
    for chunk_id, copies in positions.items():
        if len(copies) < 2 or chunk_id not in stored:
            continue
        doc_id, *texts = stored[chunk_id]
        own = [i for i in copies if chunks[i].doc_id == doc_id]
        if own and all([chunks[i].stable_text, chunks[i].display_text] == texts for i in copies):
            dropped.update(i for i in copies if i != own[-1])
    documents = len({chunks[i].doc_id for i in dropped})
    if dropped:
        bm25._chunks = [c for i, c in enumerate(chunks) if i not in dropped]
        bm25.rebuild()  # the statistics, the way this version computes them
    return {"entries_dropped": len(dropped), "documents": documents}


def ingest(system: str, corpus: Path, labels: Path, out: Path, names: list[str], meter: Meter) -> dict:
    """Returns what ``drop_repeated_entries`` did."""
    from rag.infra.indexes.index_manager import IndexManager
    from rag.infra.stores.docstore_sqlite import SQLiteDocStore
    from rag.infra.stores.tracestore_sqlite import SQLiteTraceStore
    from rag.pipelines.ingest_pipeline import IngestPipeline

    db_path, index_dir = str(out / "rag.db"), out / "indexes"
    manager = IndexManager(index_dir=index_dir)
    manager.record_embedding_config("openai", MODEL, DIMENSION)
    # The composition of wiring.build_ingest_pipeline, with the metered provider.
    pipeline = IngestPipeline(doc_store=SQLiteDocStore(db_path), trace_store=SQLiteTraceStore(db_path),
                              token_budget=TOKEN_BUDGET, embedding_provider=meter,
                              vector_index=manager.faiss, keyword_index=manager.bm25)
    pipeline.begin_batch()
    for number, name in enumerate(names, 1):
        result = pipeline.ingest(str(corpus / name))
        if meter.stopped:
            raise SystemExit(f"stopped at document {number}: {meter.stopped}")
        if result.error or result.skipped or result.status != "ok" or not result.chunk_count:
            raise SystemExit(f"stopped at document {number}: ingest status {result.status}")
    pipeline.end_batch()
    repeats = drop_repeated_entries(db_path, manager.bm25)
    manager.save()
    if system == "v2":
        from rag.infra.stores.docstore_readonly import freeze_docstore

        shutil.copy(labels, index_dir / "labels.jsonl")
        freeze_docstore(db_path)
    else:
        with closing(sqlite3.connect(db_path)) as conn:
            busy, _, _ = conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
        if busy:
            raise SystemExit("the document store is still in use")
    return repeats


def main(argv=None, sender=None) -> int:
    """``sender`` replaces the service in tests; a real run leaves it unset."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--system", required=True, choices=["v1", "v2"])
    ap.add_argument("--phase", required=True, choices=["dev", "formal"])
    ap.add_argument("--rag-root", type=Path, help="v1: the v1-final worktree; v2: this repository (default)")
    ap.add_argument("--corpus", required=True, type=Path)
    ap.add_argument("--labels", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--key-file", required=True, type=Path)
    ap.add_argument("--key-name", default="OPENAI_API_KEY")
    ap.add_argument("--base-url", default=DEFAULT_BASE_URL)
    ap.add_argument("--max-usd", required=True, type=float)
    ap.add_argument("--price-per-million", type=float, default=USD_PER_MILLION)
    ap.add_argument("--total-usd", type=float, default=0.05, help="limit for all runs sharing --ledger")
    ap.add_argument("--ledger", type=Path, help="required unless --dry-run")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    if not args.dry_run and args.ledger is None:
        ap.error("a real run needs --ledger")
    if args.system == "v1" and args.rag_root is None:
        ap.error("--system v1 needs --rag-root")
    if args.max_usd <= 0 or args.total_usd <= 0 or args.price_per_million <= 0:
        ap.error("the limit and the price are positive")
    root = (args.rag_root or _REPO).resolve()
    ch.refuse_sealed(args.corpus, args.labels, args.out, args.key_file, root,
                     *([args.ledger] if args.ledger else []))
    if args.out.exists():
        raise SystemExit("--out exists")

    commit = check_code(args.system, root)
    corpus, out = args.corpus.resolve(), args.out.resolve()
    documents = ch.read_corpus(corpus, args.labels)
    names = [name for name, _ in documents]
    texts = [(corpus / name).read_text(encoding="utf-8") for name in names]
    meter = Meter(None, args.max_usd, args.price_per_million)
    bound = meter.bound(texts)
    print(json.dumps({"documents": len(names), "document_bytes": sum(len(t.encode()) for t in texts),
                      "usd_if_one_token_per_byte": round(bound, 6), "limit_usd": args.max_usd}))
    if bound > args.max_usd:
        raise SystemExit("the corpus could cost more than the limit; nothing was sent")
    if args.dry_run:
        return 0
    meter._send = sender or openai_sender(read_key(args.key_file, args.key_name), args.base_url)
    import_from(root)
    reserve(args.ledger, args.system, args.phase, args.max_usd, args.total_usd)

    out.mkdir(parents=True)
    receipt = {
        "complete": False, "system": args.system, "phase": args.phase,
        "recipe": {"rag_commit": commit, "script_sha256": ch.file_sha256(__file__),
                   "embedding_model": MODEL, "dimension": DIMENSION, "token_budget": TOKEN_BUDGET,
                   "enrichment": False, "python": platform.python_version()},
        "service": args.base_url.split("//")[-1].split("/")[0],
    }
    try:
        receipt["keyword_repeats"] = ingest(args.system, corpus, args.labels, out, names, meter)
        check_imports(root)
        receipt["recipe"]["tokenizer_sha256"] = ch.file_sha256(root / "rag/infra/indexes/bm25_local.py")
        receipt["index"] = ch.index_digests(out / "rag.db", out / "indexes", documents)
        if args.system == "v2":
            from rag.app.mcp_server.agent_retrieval import open_stage_index

            open_stage_index(out / "rag.db", out / "indexes")
        receipt["complete"] = True
    finally:
        receipt["usage"] = {"requests": meter.requests, "tokens": meter.tokens,
                            "reported_by_service": meter.usage_reported, "cost_usd": round(meter.cost, 6),
                            "limit_usd": args.max_usd, "usd_per_million": args.price_per_million}
        (out / "index_receipt.json").write_text(json.dumps(receipt, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"chunks": receipt["index"]["chunks"], "corpus_digest": receipt["index"]["corpus_digest"],
                      **receipt["usage"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
