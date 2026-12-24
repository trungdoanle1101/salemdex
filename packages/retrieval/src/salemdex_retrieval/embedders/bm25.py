"""BM25 as a sparse embedder, which needs no model."""

import hashlib
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from salemdex_retrieval.checks import to_finite_float
from salemdex_retrieval.embedders.words import split_words


@dataclass(frozen=True, kw_only=True)
class BM25Embedder:
    """A sparse embedder that weighs terms as BM25 does.

    A term weighs more the more often a passage has it, and less in a long passage. How
    rare the term is isn't counted here, so use it with a `Sparse(modifier="idf")`
    vector.

    Changing any setting changes the weights, so the chunks must be indexed again.

    Attributes:
        average_length: The average number of terms in a passage. Get it from
            `measure_average_length`; a rough value is good enough.
        k1: How much repeating a term adds. At 0, repeats add nothing.
        b: How much a passage's length counts, from 0 (not at all) to 1 (fully).
        tokenize: The function that splits a text into terms.

    Example:
        bm25 = BM25Embedder(average_length=402.5)
        bm25.embed_passages(["Annual leave is twelve days"])
    """

    average_length: float = 256.0
    k1: float = 1.2
    b: float = 0.75
    tokenize: Callable[[str], Sequence[str]] = field(default=split_words, repr=False)

    def __post_init__(self) -> None:
        """Check the settings.

        Raises:
            TypeError: A setting isn't a number.
            ValueError: A setting isn't finite, `average_length` isn't above 0, `k1` is
                below 0, or `b` isn't from 0 to 1.
        """
        if to_finite_float(self.average_length, name="average_length") <= 0:
            raise ValueError(
                f"average_length must be above 0, got {self.average_length}"
            )
        if to_finite_float(self.k1, name="k1") < 0:
            raise ValueError(f"k1 must be at least 0, got {self.k1}")
        if not (0 <= to_finite_float(self.b, name="b") <= 1):
            raise ValueError(f"b must be from 0 to 1, got {self.b}")

    def embed_passages(self, texts: Sequence[str]) -> list[dict[int, float]]:
        """Return the weights of each passage by id, in the same order.

        Args:
            texts: The passages.

        Returns:
            One mapping per text, empty for a text without terms.
        """
        result: list[dict[int, float]] = []
        for text in texts:
            terms = self.tokenize(text)
            # BM25's term-frequency part: tf * (k1 + 1) / (tf + norm)
            norm = self.k1 * (1 - self.b + self.b * len(terms) / self.average_length)
            term_frequencies = Counter(_term_id(term) for term in terms)
            weights = {
                term_id: frequency * (self.k1 + 1) / (frequency + norm)
                for term_id, frequency in term_frequencies.items()
            }
            result.append(weights)
        return result

    def embed_queries(self, texts: Sequence[str]) -> list[dict[int, float]]:
        """Return the terms of each query by id, in the same order. Each term weighs 1.

        Args:
            texts: The queries.

        Returns:
            One mapping per text, empty for a text without terms.
        """
        result: list[dict[int, float]] = []
        for text in texts:
            term_ids = {_term_id(term) for term in self.tokenize(text)}
            weights = {term_id: 1.0 for term_id in term_ids}
            result.append(weights)
        return result


def measure_average_length(
    texts: Sequence[str], *, tokenize: Callable[[str], Sequence[str]] = split_words
) -> float:
    """Return the average number of terms in a set of texts.

    Args:
        texts: The passages, as they will be embedded.
        tokenize: The function that splits a text into terms. Use the embedder's own.

    Returns:
        The average.

    Raises:
        ValueError: `texts` is empty.

    Example:
        average_length = measure_average_length([chunk.embedded_text for chunk in
        chunks])
    """
    if not texts:
        raise ValueError("no text is provided for averaging")
    return sum(len(tokenize(text)) for text in texts) / len(texts)


def _term_id(term: str) -> int:
    """Return the id of `term`, a hash that's the same in every process."""
    # hashlib, not hash(): the built-in is salted per process, and ids must match
    # between the process that indexed and the one that searches. Two terms rarely
    # share an id (about one pair in 100,000 terms), and then only count as one
    digest = hashlib.blake2b(term.encode("utf-8"), digest_size=4).digest()
    return int.from_bytes(digest, "little")
