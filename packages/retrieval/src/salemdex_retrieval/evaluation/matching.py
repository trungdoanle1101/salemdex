"""Checking whether a chunk holds a quote."""

import unicodedata
from collections.abc import Callable
from dataclasses import dataclass
from typing import Self

from salemdex_retrieval.chunks import Chunk
from salemdex_retrieval.evaluation.questions import Quote
from salemdex_retrieval.filters import build_chunk_matcher


@dataclass(frozen=True, kw_only=True)
class QuoteMatcher:
    """A quote, ready to be looked for in many chunks.

    Attributes:
        text: The quote's text, normalised.
        chunk_matcher: Returns whether a chunk is one that may hold the quote.

    Example:
        matcher = QuoteMatcher.from_quote(quote)
        matcher.found_in_chunk(chunk, normalized_text=normalize_text(chunk.text))
    """

    text: str
    chunk_matcher: Callable[[Chunk], bool]

    @classmethod
    def from_quote(cls, quote: Quote) -> Self:
        """Return the matcher of a quote.

        Args:
            quote: The quote.

        Returns:
            The matcher.
        """
        return cls(
            text=normalize_text(quote.text),
            chunk_matcher=build_chunk_matcher(quote.where),
        )

    def found_in_chunk(self, chunk: Chunk, *, normalized_text: str) -> bool:
        """Return whether a chunk holds the quote.

        Args:
            chunk: The chunk.
            normalized_text: The chunk's text, from `normalize_text`.

        Returns:
            True if the chunk is one that may hold the quote, and its text does.

        Raises:
            SchemaMismatchError: The quote's filter uses a field the chunk doesn't have.
        """
        # The place first: reading a field is cheaper than searching the text
        chunk_matched = self.chunk_matcher(chunk)
        return chunk_matched and self.text in normalized_text


def normalize_text(text: str) -> str:
    """Return a text in the form used to compare quotes with chunks.

    Case, spacing and line breaks no longer matter, nor does how accents are encoded.
    Accents and punctuation are kept, because they change the meaning.

    Args:
        text: The text of a quote or a chunk.

    Returns:
        The normalised text.

    Example:
        normalize_text("Được  CHO   phép")   # "được cho phép"
    """
    text = unicodedata.normalize("NFC", text).casefold()
    # `split()` also splits on non-breaking spaces, common in documents
    text = " ".join(text.split())
    # Case-folding can undo NFC (Turkish "İ" folds to "i" and a combining dot)
    return unicodedata.normalize("NFC", text)
