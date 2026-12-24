"""The interface of a reranker, and a function that checks its scores."""

from collections.abc import Sequence
from typing import Protocol

from salemdex_retrieval.checks import to_finite_float


class Reranker(Protocol):
    """Scores how well each text matches a query. Higher is better.

    Compare scores only within one call, never between queries or models.
    """

    def score(self, query: str, texts: Sequence[str]) -> Sequence[float]:
        """Return one score for each text, in the same order.

        Args:
            query: The query.
            texts: The texts to score.

        Returns:
            One score per text.
        """
        ...


def score_texts(query: str, texts: Sequence[str], *, reranker: Reranker) -> list[float]:
    """Score texts with a reranker, and check the scores.

    Args:
        query: The query.
        texts: The texts to score. If empty, the reranker isn't called.
        reranker: The reranker.

    Returns:
        One score per text, in the same order.

    Raises:
        ValueError: The reranker returned the wrong number of scores, or one that isn't
            finite.
        TypeError: A score isn't a number.

    Example:
        scores = score_texts(query, texts, reranker=reranker)
    """
    if not texts:
        return []

    scores = reranker.score(query, texts)
    # Scores pair with texts by position: a wrong count would swap candidates' scores
    if len(texts) != len(scores):
        raise ValueError(
            f"the reranker returned {len(scores)} scores for {len(texts)} texts"
        )
    # A nan compares false with everything, so sorting would go wrong silently
    return [
        to_finite_float(score, name=f"the rerank score for texts[{position}]")
        for position, score in enumerate(scores)
    ]
