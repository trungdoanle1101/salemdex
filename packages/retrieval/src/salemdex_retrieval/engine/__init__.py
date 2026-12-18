"""The engine: running search statements, and what they give back.

`Engine`, `search`, `union`, `fan_out`, `coalesce`, `scan`, `Window` and the stages
callers build are exported from the package's top level. Here are the names callers
receive, annotate or implement: the `Statement` a statement ends as, the `PreparedStatement` that
`Engine.prepare` returns, the `ExecutionResult` it returns, holding a `SearchResult` per
search, with its `Passage`s, their trail entries, its `Stretch`es and its
`StageTiming`s, and the `Validity` port with `AlwaysValid`. For a fan-out, the
`DecomposedStatement` `fan_out` returns, and the `PreparedDecomposedStatement` it is
prepared into, whose `ExecutionResult` holds a `SearchResult` per decomposed query, each
labelled `Decomposed` in the trail. For statements tried in order, the
`CoalescedStatement` `coalesce` returns, and the `PreparedCoalescedStatement` it is
prepared into, whose `ExecutionResult` holds a `SearchResult` per statement that ran.

No `execute` function is exported: the prepared statements' `execute` methods are the
ways to run a statement, so none runs without being prepared.
"""

from salemdex_retrieval.engine.engine import (
    PreparedCoalescedStatement,
    PreparedDecomposedStatement,
    PreparedStatement,
)
from salemdex_retrieval.engine.results import (
    AsAsked,
    Decomposed,
    ExecutionResult,
    Found,
    Fused,
    Passage,
    Reranked,
    RewriteFailure,
    Rewritten,
    SearchResult,
    StageTiming,
    Stretch,
    TrailEntry,
)
from salemdex_retrieval.engine.stages import Window
from salemdex_retrieval.engine.statements import (
    CoalescedStatement,
    DecomposedStatement,
    Statement,
)
from salemdex_retrieval.engine.validity import AlwaysValid, Validity

__all__ = [
    "AlwaysValid",
    "AsAsked",
    "CoalescedStatement",
    "Decomposed",
    "DecomposedStatement",
    "ExecutionResult",
    "Found",
    "Fused",
    "Passage",
    "PreparedCoalescedStatement",
    "PreparedDecomposedStatement",
    "PreparedStatement",
    "Reranked",
    "RewriteFailure",
    "Rewritten",
    "SearchResult",
    "StageTiming",
    "Statement",
    "Stretch",
    "TrailEntry",
    "Validity",
    "Window",
]
