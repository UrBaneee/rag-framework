"""Read-only view of a DocStore built once and then frozen (V2 handoff 4.4, R3).

``SQLiteDocStore`` creates tables and switches journal mode on construction, so
merely opening it writes to the file. This reader opens the database with
``immutable=1``: no write, no lock, no ``-wal``/``-shm`` files. That is only
sound when nothing is pending in a write-ahead log, so it refuses otherwise.
Whatever builds a stage index must call ``freeze_docstore`` when it is done:
the writer's connections are not necessarily closed, so its log may not have
been folded back into the database yet.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path


class DocStoreNotFrozenError(RuntimeError):
    """The database has writes that are not yet in the main file."""


def freeze_docstore(db_path: str | Path) -> None:
    """Fold the write-ahead log into the database file, ready for read-only use."""
    with closing(sqlite3.connect(db_path)) as conn:
        busy, _, _ = conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
    if busy:
        raise DocStoreNotFrozenError("another connection is still using the document store")


@dataclass(frozen=True)
class FrozenChunk:
    chunk_id: str
    doc_id: str
    display_text: str


class ReadOnlyDocStore:
    def __init__(self, db_path: str | Path) -> None:
        self._path = Path(db_path).resolve()
        if not self._path.is_file():
            raise FileNotFoundError("document store not found")
        wal = self._path.with_name(self._path.name + "-wal")
        if wal.exists() and wal.stat().st_size:
            raise DocStoreNotFrozenError("the document store has uncheckpointed writes")

    def _rows(self, sql: str) -> list[tuple]:
        uri = f"{self._path.as_uri()}?mode=ro&immutable=1"
        with closing(sqlite3.connect(uri, uri=True)) as conn:
            return conn.execute(sql).fetchall()

    def content_hashes(self) -> dict[str, str]:
        """``doc_id`` -> the content hash ingest wrote into the metadata."""
        rows = self._rows("SELECT doc_id, metadata_json FROM documents")
        return {doc_id: json.loads(meta).get("content_hash", "") for doc_id, meta in rows}

    def chunks(self) -> list[FrozenChunk]:
        """All chunks in the order they were written (document order within a document)."""
        rows = self._rows("SELECT chunk_id, doc_id, display_text FROM chunks ORDER BY rowid")
        return [FrozenChunk(*row) for row in rows]
