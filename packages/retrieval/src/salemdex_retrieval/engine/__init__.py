"""Running search statements: the types of statements, prepared statements and results.

The functions that build statements, such as `search`, are exported from the package's
top level, and so is `Engine`.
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
    RetrievedChunk,
    RewriteFailure,
    Rewritten,
    SearchResult,
    StageTiming,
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
    "RetrievedChunk",
    "RewriteFailure",
    "Rewritten",
    "SearchResult",
    "StageTiming",
    "Statement",
    "TrailEntry",
    "Validity",
    "Window",
]
