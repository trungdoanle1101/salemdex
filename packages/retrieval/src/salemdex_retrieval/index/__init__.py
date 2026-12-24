"""Indexes, which store chunks and find them.

Import a backend that needs an optional extra, such as Qdrant, from its own module.
"""

from salemdex_retrieval.index.in_memory import InMemoryIndex
from salemdex_retrieval.index.protocol import Index

__all__ = ["InMemoryIndex", "Index"]
