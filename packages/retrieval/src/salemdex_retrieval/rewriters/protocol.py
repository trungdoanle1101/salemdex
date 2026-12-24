"""The interface of a query rewriter.

People ask in everyday words, while documents use their own. A rewriter turns the
query into other texts to search with: a clearer query, several rewordings, or a
passage written like the documents (HyDE).
"""

from collections.abc import Sequence
from typing import Protocol


class QueryRewriter(Protocol):
    """A model that rewrites a query into one or more texts."""

    @property
    def max_queries(self) -> int:
        """The most texts to use from one reply; at least 1.

        Keep it fixed. A plain attribute is enough.
        """
        ...

    def rewrite(self, query: str) -> Sequence[str]:
        """Return the texts `query` is rewritten into, best first.

        Args:
            query: The query, as asked.

        Returns:
            A list or tuple of texts, never a bare `str`. It may hold empty texts,
            repeats, or more texts than `max_queries`.

        Raises:
            RewriteError: The model gave no usable reply.
        """
        ...
