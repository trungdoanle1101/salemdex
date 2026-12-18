"""Salemdex retrieval: storing chunks in an index and searching them safely.

The app registers its indexes and its rerankers on one engine, prepares each
statement once, then runs it for every query, with a filter applied inside every read
of the index and validity checked before passages are returned. Each index gives the
scans a statement may run on it: one per vector of its schema, named after the
vector, and one per entry of its `lookups`:

    engine = Engine(
        validity=validity,  # the app's adapter, or engine.AlwaysValid()
        indexes={"chunks": index},
        rerankers={},
    )
    prepared = engine.prepare(
        search("chunks").retrieve(scan("dense", depth=20)).take(limit=10)
    )
    result = prepared.execute(query, where=Everything())
    result.passages  # best first

Each public name has one import path:

- here: what callers build or call to use the package, the vocabulary at many call
  sites: schemas, chunks, filters, statements and their `Window`, and the `Engine`;
- its own module or subpackage: what callers receive, annotate, catch or implement,
  where the path tells the reader what it is: `errors.SchemaMismatchError`,
  `filters.Filter`, `engine.PreparedStatement`, `embedders.DenseEmbedder`,
  `index.Index`;
- a module of its own for what needs an extra (`index.qdrant`) or is only for tests
  (`embedders.fake`, `rerankers.fake`), so the import line says so.

No `execute` function is exported anywhere: `PreparedStatement.execute` is the one way
to run a statement, so none runs unchecked, and none without a filter.
"""

from salemdex_retrieval.chunks import Chunk
from salemdex_retrieval.engine.engine import Engine
from salemdex_retrieval.engine.stages import Rrf, Window, scan
from salemdex_retrieval.engine.statements import coalesce, fan_out, search, union
from salemdex_retrieval.filters import Everything, and_, not_, or_
from salemdex_retrieval.schema import Many, One, Schema
from salemdex_retrieval.vectors import Dense, Sparse

__all__ = [
    "Chunk",
    "Dense",
    "Engine",
    "Everything",
    "Many",
    "One",
    "Rrf",
    "Schema",
    "Sparse",
    "Window",
    "and_",
    "coalesce",
    "fan_out",
    "not_",
    "or_",
    "scan",
    "search",
    "union",
]
