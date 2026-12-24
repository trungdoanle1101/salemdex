"""Rerankers, the models that score how well texts match a query.

Import an adapter that needs an optional extra, such as Hugging Face, from its own
module.
"""

from salemdex_retrieval.rerankers.protocol import Reranker

__all__ = ["Reranker"]
