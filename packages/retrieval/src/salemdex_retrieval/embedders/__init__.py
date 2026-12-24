"""Embedders, the models that turn chunks and queries into vectors.

Import an adapter that needs an optional extra, such as Hugging Face, from its own
module.
"""

from salemdex_retrieval.embedders.bm25 import BM25Embedder, measure_average_length
from salemdex_retrieval.embedders.protocol import (
    DenseEmbedder,
    SparseEmbedder,
)
from salemdex_retrieval.embedders.words import split_words

__all__ = [
    "BM25Embedder",
    "DenseEmbedder",
    "SparseEmbedder",
    "measure_average_length",
    "split_words",
]
