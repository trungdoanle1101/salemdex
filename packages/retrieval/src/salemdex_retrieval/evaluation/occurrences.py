"""Finding where each quote is in the documents."""

import uuid
from collections.abc import Iterable
from dataclasses import dataclass

from salemdex_retrieval.chunks import Chunk
from salemdex_retrieval.evaluation.matching import QuoteMatcher, normalize_text
from salemdex_retrieval.evaluation.questions import Question


@dataclass(frozen=True, kw_only=True)
class QuoteOccurrences:
    """Where one quote was found.

    It holds ids and positions, never text, so it's safe to log.

    Attributes:
        question_id: The id of the quote's question.
        key_point: The position of the quote's key point in the question.
        quote: The position of the quote in the key point.
        chunk_ids_in_place: The chunks that hold the quote, among those its filter
            allows.
        chunk_ids_elsewhere: Other chunks that hold it. If it's found only there, its
            filter is probably wrong.
    """

    question_id: str
    key_point: int
    quote: int
    chunk_ids_in_place: tuple[uuid.UUID, ...]
    chunk_ids_elsewhere: tuple[uuid.UUID, ...]

    @property
    def is_found(self) -> bool:
        """Whether the quote was found where its filter allows."""
        return bool(self.chunk_ids_in_place)


def find_quote_occurrences(
    questions: Iterable[Question], *, chunks: Iterable[Chunk]
) -> list[QuoteOccurrences]:
    """Look for every quote of a question set in the chunks.

    A quote found nowhere was copied wrongly, is split between two chunks, or comes from
    a document that isn't there.

    Args:
        questions: The questions. Their ids must be unique.
        chunks: The chunks to look in.

    Returns:
        One record per quote, in the order of the questions.

    Raises:
        SchemaMismatchError: A quote's filter uses a field that a chunk doesn't have.

    Example:
        occurrences = find_quote_occurrences(questions, chunks=chunks)
        broken = [found for found in occurrences if not found.is_found]
    """
    quote_matchers = {
        (question.id, key_point_pos, quote_pos): QuoteMatcher.from_quote(quote)
        for question in questions
        for key_point_pos, key_point in enumerate(question.key_points)
        for quote_pos, quote in enumerate(key_point.quotes)
    }
    occurrences: list[QuoteOccurrences] = []

    normalized_chunks = [(chunk, normalize_text(chunk.text)) for chunk in chunks]
    for (question_id, key_point, quote_position), matcher in quote_matchers.items():
        in_place: list[uuid.UUID] = []
        elsewhere: list[uuid.UUID] = []
        for chunk, normalized_text in normalized_chunks:
            # The text first: a chunk without it is in neither list, wherever it sits
            if matcher.text not in normalized_text:
                continue
            if matcher.chunk_matcher(chunk):
                in_place.append(chunk.id)
            else:
                elsewhere.append(chunk.id)
        occurrences.append(
            QuoteOccurrences(
                question_id=question_id,
                key_point=key_point,
                quote=quote_position,
                chunk_ids_in_place=tuple(in_place),
                chunk_ids_elsewhere=tuple(elsewhere),
            )
        )
    return occurrences
