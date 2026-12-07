"""The engine: running search statements, and what they give back.

`Engine`, `SearchableIndex`, `VectorScan`, `LookupScan`, `search`, `union`, `fan_out`,
`scan`, `Window` and the stages callers build are exported from the package's top
level. Here are the names callers receive, annotate or implement: the `Statement` a
statement ends as, the `PreparedStatement` that `Engine.prepare` returns, the
`SearchResult` it returns, with its `Passage`s, their trail entries and its
`Stretch`es, and the `Validity` port with `AlwaysValid`. For a fan-out, the
`DecomposedStatement` `fan_out` returns, the `PreparedDecomposedStatement` it is
prepared into, and the `DecomposedSearchResult` that returns, one `DecomposedQuery`
per decomposed query, each labelled `Decomposed` in the trail.

No `execute` function is exported: `PreparedStatement.execute` and
`PreparedDecomposedStatement.execute` are the ways to run a statement, so none runs
without being prepared.
"""

from salemdex_retrieval.engine.engine import (
    PreparedDecomposedStatement,
    PreparedStatement,
)
from salemdex_retrieval.engine.results import (
    AsAsked,
    Decomposed,
    DecomposedQuery,
    DecomposedSearchResult,
    Found,
    Fused,
    Passage,
    Reranked,
    RewriteFailure,
    Rewritten,
    SearchResult,
    Stretch,
    TrailEntry,
)
from salemdex_retrieval.engine.sources import SearchableIndex
from salemdex_retrieval.engine.stages import Window
from salemdex_retrieval.engine.statements import DecomposedStatement, Statement
from salemdex_retrieval.engine.validity import AlwaysValid, Validity

__all__ = [
    "AlwaysValid",
    "AsAsked",
    "Decomposed",
    "DecomposedQuery",
    "DecomposedSearchResult",
    "DecomposedStatement",
    "Found",
    "Fused",
    "Passage",
    "PreparedDecomposedStatement",
    "PreparedStatement",
    "Reranked",
    "RewriteFailure",
    "Rewritten",
    "SearchResult",
    "SearchableIndex",
    "Statement",
    "Stretch",
    "TrailEntry",
    "Validity",
    "Window",
]
