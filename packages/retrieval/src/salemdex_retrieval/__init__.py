"""Salemdex retrieval: store chunks in an index, and search them.

Register your indexes and models on an engine, prepare each statement once, then run it
for every query:

    engine = Engine(
        validity=validity,  # your own check, or engine.AlwaysValid()
        indexes={"chunks": index},
        rerankers={},
    )
    prepared = engine.prepare(
        search("chunks").retrieve(scan("dense", depth=20)).take(limit=10)
    )
    result = prepared.execute(query, where=Everything())
    result.passages  # best first

What you build and call is imported from here. Everything else is imported from its own
module: the types you receive or implement, such as `engine.PreparedStatement` and
`index.Index`, the errors, what needs an extra, such as `index.qdrant`, and the fakes
for tests, such as `embedders.fake`.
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
