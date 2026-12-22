#!/usr/bin/env python3
"""Digests of an event-benchmark corpus and of an index built from it (R9, the
part R5 and R8 need for their receipts).

The corpus is the list in ``labels.jsonl``, never "whatever is in the folder".
Nothing here depends on where the files are: documents are named by file name,
so a copy of an index has the same digests (internal ``doc_id`` and
``chunk_id`` contain the absolute path and are not hashed). The index files'
own byte hashes are recorded as well, to check copies against the original.

No text, path or file name is printed.

    python scripts/eb2_corpus_hash.py --corpus <dir> --labels <labels.jsonl>
    python scripts/eb2_corpus_hash.py --corpus <dir> --labels <labels.jsonl> --built <out of eb2_build_index.py>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

INDEX_FILES = ("bm25.pkl", "faiss.index", "faiss_mapping.pkl", "index_manifest.json", "labels.jsonl")
#: Chunk and document metadata that say where the files were.
_PLACE_KEYS = ("source_path",)


class CorpusError(ValueError):
    """The corpus or the index does not match its list."""


def refuse_sealed(*paths: Path) -> None:
    for path in paths:
        if "sealed" in (part.lower() for part in Path(path).resolve().parts):
            raise CorpusError("sealed paths are not for this tool")


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=True).encode("ascii")).hexdigest()


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_corpus(corpus: Path, labels: Path) -> list[tuple[str, str]]:
    """``(file name, sha256)`` in name order, after checking the folder is exactly the list."""
    refuse_sealed(corpus, labels)
    listed: dict[str, str] = {}
    for line in Path(labels).read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        name = f"{row['doc_id']}.txt"
        if name in listed:
            raise CorpusError("a document is listed twice")
        listed[name] = row["content_sha256"]
    present = {p.name for p in Path(corpus).iterdir() if not p.name.startswith(".")}
    if not listed or present != set(listed):
        raise CorpusError(f"the folder and the list differ: {len(present - set(listed))} unlisted, "
                          f"{len(set(listed) - present)} missing")
    wrong = sum(file_sha256(Path(corpus) / name) != sha for name, sha in listed.items())
    if wrong:
        raise CorpusError(f"{wrong} files do not have their listed hash")
    if len(set(listed.values())) != len(listed):
        raise CorpusError("two documents have the same content")
    return sorted(listed.items())


def corpus_digest(documents: list[tuple[str, str]]) -> str:
    return digest(documents)


def _placeless(metadata: str) -> dict:
    return {k: v for k, v in json.loads(metadata).items() if k not in _PLACE_KEYS}


def index_digests(db_path: Path, index_dir: Path, documents: list[tuple[str, str]]) -> dict:
    """Check store and indexes against the list and each other, then digest them.

    Uses whichever ``rag`` package is already importable to read the indexes.
    """
    from rag.infra.indexes.index_manager import IndexManager

    refuse_sealed(db_path, index_dir)
    uri = f"{Path(db_path).resolve().as_uri()}?mode=ro&immutable=1"
    wal = Path(f"{db_path}-wal")
    if wal.exists() and wal.stat().st_size:
        raise CorpusError("the document store has uncheckpointed writes")
    with closing(sqlite3.connect(uri, uri=True)) as conn:
        stored = conn.execute("SELECT doc_id, source_path, metadata_json FROM documents").fetchall()
        chunks = conn.execute("SELECT chunk_id, doc_id, stable_text, display_text, metadata_json "
                              "FROM chunks ORDER BY rowid").fetchall()

    names = {doc_id: Path(source).name for doc_id, source, _ in stored}
    found = sorted((names[doc_id], json.loads(meta).get("content_hash", "")) for doc_id, _, meta in stored)
    if found != documents:
        raise CorpusError("the stored documents are not the listed ones")
    ids = sorted(row[0] for row in chunks)
    manager = IndexManager(index_dir)
    # v1's index classes have no public accessor for the ids.
    if sorted(c.chunk_id or "" for c in manager.bm25._chunks) != ids:
        raise CorpusError("the keyword index does not hold the stored chunks")
    if sorted(manager.faiss._id_order) != ids:
        raise CorpusError("the vector index does not hold the stored chunks")
    if {doc_id for _, doc_id, *_ in chunks} != set(names):
        raise CorpusError("a document has no chunk")

    by_document: dict[str, list] = {}
    for _, doc_id, stable, display, metadata in chunks:
        by_document.setdefault(names[doc_id], []).append((stable, display, _placeless(metadata)))
    ordered = [(name, by_document[name]) for name, _ in documents]
    text = lambda s: hashlib.sha256(s.encode("utf-8")).hexdigest()  # noqa: E731
    metadata = {names[doc_id]: _placeless(meta) for doc_id, _, meta in stored}
    return {
        "documents": len(stored),
        "chunks": len(chunks),
        "corpus_digest": corpus_digest(documents),
        "chunk_text_digest": digest([(name, [text(s) for s, _, _ in rows]) for name, rows in ordered]),
        "docstore_digest": digest([(name, metadata[name], [(text(s), text(d), m) for s, d, m in rows])
                                   for name, rows in ordered]),
        "files": {name: file_sha256(Path(index_dir) / name)
                  for name in INDEX_FILES if (Path(index_dir) / name).is_file()},
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", required=True, type=Path)
    ap.add_argument("--labels", required=True, type=Path)
    ap.add_argument("--built", type=Path, help="an index to compare with its receipt")
    args = ap.parse_args(argv)
    documents = read_corpus(args.corpus, args.labels)
    if args.built is None:
        print(json.dumps({"documents": len(documents), "corpus_digest": corpus_digest(documents)}))
        return 0
    root = Path(__file__).resolve().parents[1]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    receipt = json.loads((args.built / "index_receipt.json").read_text(encoding="utf-8"))
    now = index_digests(args.built / "rag.db", args.built / "indexes", documents)
    differing = sorted(k for k, v in now.items() if receipt["index"].get(k) != v)
    print(json.dumps({"matches_receipt": not differing, "differing": differing}))
    return 1 if differing else 0


if __name__ == "__main__":
    sys.exit(main())
