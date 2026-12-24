"""A reranker for tests, which needs no model."""

import re
import unicodedata
from collections.abc import Sequence


class FakeReranker:
    """A reranker for tests that scores a text by how many of the query's words it has.

    Tests can rely on this:

    - The score is the share of the query's different words that the text has.
    - Repeating a word or making the text longer doesn't change the score.
    - Case and punctuation don't change the score.
    - A query without words scores every text 0.0.

    Scores are often equal, so a test that checks an order should use texts that score
    differently.
    """

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        """Return one score for each text, in the same order.

        Args:
            query: The query.
            texts: The texts to score.

        Returns:
            One score per text, from 0.0 (no words) to 1.0 (all of them).
        """
        query_words = set(_words(query))
        return [_score(query_words, set(_words(text))) for text in texts]


def _words(text: str) -> list[str]:
    """Return the words of `text`, in lower case."""
    # NFC first: a Vietnamese letter such as "ạ" can be one character or a letter
    # plus a combining mark, and both must compare alike
    return re.findall(r"\w+", unicodedata.normalize("NFC", text).casefold())


def _score(query_words: set[str], text_words: set[str]) -> float:
    """Return the share of `query_words` that are in `text_words`."""
    if not query_words:
        return 0.0
    return len(query_words & text_words) / len(query_words)
