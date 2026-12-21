"""Document label sidecar, ``eventbench2.doc_labels/1`` (V2 handoff 2.7 #38).

The schema lives in ``rag/core/contracts/doc_labels.py`` because retrieval reads
it at query time; this file keeps the fixture-side import name.
"""

from rag.core.contracts.doc_labels import (  # noqa: F401
    REGIONS,
    SCHEMA_VERSION,
    DocLabels,
    Region,
    TimeWindow,
    matches,
    validate_corpus_labels,
)
