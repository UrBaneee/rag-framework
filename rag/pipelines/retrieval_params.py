"""Candidate-pool sizes for retrieval (RAG-2), read from ``configs/settings.yaml``.

Opt-in. A ``QueryPipeline`` built without ``RetrievalParams`` behaves as in V1:
every stage is sized by the request's ``top_k``. With params, the candidate
pool is sized separately from the number of results returned:

- ``bm25_top_k`` / ``vector_top_k``: candidates taken from each index.
- ``fusion_pool_size``: candidates kept after RRF fusion (what a reranker sees).
- ``rerank_top_k``: most results a reranker hands back. It caps the result
  count only when a reranker runs.
- ``rrf_k``: RRF smoothing constant.

The three pool sizes are never smaller than the requested ``top_k``. None of
these values affects what is embedded or indexed, so no index is rebuilt.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from typing import Any, Mapping, Optional

from rag.core.registry.config_loader import load_config


@dataclass(frozen=True)
class RetrievalParams:
    bm25_top_k: int
    vector_top_k: int
    fusion_pool_size: int
    rerank_top_k: int
    rrf_k: int

    def __post_init__(self) -> None:
        for f in fields(self):
            value = getattr(self, f.name)
            if type(value) is not int or value < 1:
                raise ValueError(f"retrieval.{f.name} must be a positive integer, got {value!r}")

    @classmethod
    def from_config(cls, section: Mapping[str, Any]) -> "RetrievalParams":
        """Build from the ``retrieval`` section of the merged config."""
        missing = [f.name for f in fields(cls) if f.name not in section]
        if missing:
            raise ValueError(f"retrieval config is missing: {', '.join(missing)}")
        return cls(**{f.name: section[f.name] for f in fields(cls)})

    def as_dict(self) -> dict[str, int]:
        return asdict(self)


def load_retrieval_params(profile: Optional[str] = None) -> RetrievalParams:
    """Read the params from ``settings.yaml``, optionally with a profile on top."""
    return RetrievalParams.from_config(load_config(profile).get("retrieval", {}))
