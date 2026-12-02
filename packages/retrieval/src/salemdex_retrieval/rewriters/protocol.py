"""The interfaces every query rewriter adapter implements.

A rewriter turns the query into other texts to search with or judge against: a clearer
query, a passage in the corpus's style (HyDE), several rewordings (multi-query). People
ask in everyday words and documents answer in their own, so a rewrite can find what the
query as asked misses.

The app supplies each rewriter as an adapter, usually over an LLM, with its prompts in
the app's language, and registers it under a role ("clarify", "hyde"); statements name
the role. Adapters speak plain data only: a query in, texts out.

There are two protocols because the two kinds can't stand in for each other. One text
can be read by a rerank and keeps a single scan to one list; several texts give one list
each and need merging. A statement says which kind it reads, so each role needs only one
of the methods.
"""

from collections.abc import Sequence
from typing import Protocol


class QueryRewriter(Protocol):
    """A model rewriting the query into one text.

    The text may be a better query (clarified, corrected), which a rerank can judge
    against, or a text only to search with, such as a hypothetical passage (HyDE).
    """

    def rewrite(self, query: str) -> str:
        """Return the query rewritten into one text.

        Args:
            query: The query, as asked.

        Returns:
            The rewritten text, not empty.

        Raises:
            RewriteError: The model gave no usable text.
        """
        ...


class MultiQueryRewriter(Protocol):
    """A model rewriting the query into several queries, each searched on its own.

    Each query gives its own list from every scan, and the lists are merged, so a
    chunk found by several rewordings ranks higher. No rerank reads these queries: a
    cross-encoder judges one query against each passage.
    """

    def rewrite_into_queries(self, query: str) -> Sequence[str]:
        """Return several queries rewording `query`.

        Args:
            query: The query, as asked.

        Returns:
            One or more queries, none empty and no two alike: the same query twice would
            give the same lists twice, and count double when they are merged. At most
            the engine's `max_multi_queries`. Their order carries no meaning.

        Raises:
            RewriteError: The model gave no usable queries. Trimming, removing
                duplicates and turning empty output into this error are the
                adapter's job: the engine raises on a broken contract instead of
                searching without the rewrite.
        """
        ...
