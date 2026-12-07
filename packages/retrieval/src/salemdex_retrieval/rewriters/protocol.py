"""The interface every query rewriter adapter implements.

A rewriter turns the query into other texts to search with or judge against: a clearer
query, a passage in the corpus's style (HyDE), several rewordings (multi-query). People
ask in everyday words and documents answer in their own, so a rewrite can find what the
query as asked misses.

The app supplies each rewriter as an adapter, usually over an LLM, with its prompts in
the app's language, and registers it under a role ("clarify", "hyde"); statements name
the role. Adapters speak plain data only: a query in, texts out.

One protocol serves every role: one text is a list of one. The statement's step says
how the texts are read: `with_single_query` and a rerank read the main text, the first;
`with_multi_query` searches with every text and merges the lists.
"""

from collections.abc import Sequence
from typing import Protocol


class QueryRewriter(Protocol):
    """A model rewriting the query into one or more texts, in order of preference.

    A text may be a better query (clarified, corrected), which a rerank can judge
    against, or a text only to search with, such as a hypothetical passage (HyDE).

    The engine normalizes every reply, so an adapter needn't: it strips each text,
    drops empty ones and repeats, and keeps the first `max_queries`. A reply left with
    no text fails as `"error"`, like `RewriteError`.
    """

    @property
    def max_queries(self) -> int:
        """The most texts the engine keeps from one reply, the first ones; at least 1.

        Checked when the engine is built, and read again by every search and by
        `PreparedStatement.max_candidates`: keep it fixed. A plain attribute does.
        """
        ...

    def rewrite(self, query: str) -> Sequence[str]:
        """Return the query rewritten into texts, the main one first.

        Args:
            query: The query, as asked.

        Returns:
            The texts, in order of preference: `with_single_query` and a rerank read
            only the first. A list or tuple, never a bare `str`, which the engine
            refuses as a bug. Extra, empty or repeated texts are dropped by the
            engine, not refused.

        Raises:
            RewriteError: The model gave no usable reply; the search goes on with
                the query as asked. Any other error is a bug and passes through.
        """
        ...
