"""Embedders: the models turning chunks and queries into vector values.

`BM25Embedder` needs no extra, so it's exported here with its helpers. Adapters needing
an optional extra (Hugging Face) aren't imported here; import them from their own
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
