"""A dense embedder for tests, which needs no model."""

import hashlib
import math
from collections.abc import Sequence
from typing import Final

from salemdex_retrieval.checks import check_positive_int
from salemdex_retrieval.embedders.words import split_words


class FakeDenseEmbedder:
    """A dense embedder for tests that builds each row from the words of the text.

    Tests can rely on this:

    - The same text always gets the same row, as a query or as a passage.
    - The more words two texts share, the higher they score, up to 1.0.
    - Case and punctuation don't change the row.
    - A text without words gets a row of zeros.

    Two different words can sometimes count as the same one. A test that checks a
    ranking should use a large `size`, such as 256, to make that rare.

    Attributes:
        size: How many numbers each row has.
    """

    def __init__(self, *, size: int) -> None:
        """Build the embedder.

        Args:
            size: How many numbers each row has, the same as the vector's `size`.

        Raises:
            ValueError: `size` isn't a positive `int`.
        """
        check_positive_int(size, name="size")
        self.size: Final = size

    def embed_queries(self, texts: Sequence[str]) -> list[list[float]]:
        """Return one row of numbers for each query, in the same order.

        Args:
            texts: The queries.

        Returns:
            One row of `size` numbers per text, of length 1, or all zeros without words.
        """
        return [self._embed_text(text) for text in texts]

    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
        """Return one row of numbers for each passage, in the same order.

        Args:
            texts: The passages.

        Returns:
            One row of `size` numbers per text, of length 1, or all zeros without words.
        """
        return [self._embed_text(text) for text in texts]

    def _embed_text(self, text: str) -> list[float]:
        """Return the row for `text`."""
        row = [0.0] * self.size
        for word in split_words(text):
            position, sign = _hash_word(word, size=self.size)
            row[position] += sign
        # A text without words has no direction, so its row stays all zeros
        norm = math.hypot(*row)
        return [x / norm for x in row] if norm > 0 else row


def _hash_word(word: str, *, size: int) -> tuple[int, float]:
    """Return the position in the row that `word` adds to, and its sign."""
    # hashlib, not hash(): the built-in is salted per process
    digest = hashlib.blake2b(word.encode("utf-8"), digest_size=8).digest()
    number = int.from_bytes(digest, "little")
    position = number % size
    # The top bit picks the sign, so collisions between unrelated words cancel on
    # average instead of always adding similarity
    sign = 1.0 if number >> 63 == 0 else -1.0
    return position, sign
