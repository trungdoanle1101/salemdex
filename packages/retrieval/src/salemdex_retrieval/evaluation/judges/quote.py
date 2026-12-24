"""A judge that looks for quotes, which needs no model."""

from collections.abc import Iterable

from salemdex_retrieval.chunks import Chunk
from salemdex_retrieval.evaluation.judges.protocol import Judgment
from salemdex_retrieval.evaluation.matching import QuoteMatcher, normalize_text
from salemdex_retrieval.evaluation.questions import Question


class QuoteJudge:
    """A judge that grades a chunk "evidence" if it holds a quote of the question.

    Any other chunk is "unrelated"; it never says "related". It misses an answer given
    in other words, so scores from it may be too low.

    Example:
        judgments = QuoteJudge().judge(question, chunks)
    """

    @property
    def name(self) -> str:
        """The judge's name, "quote"."""
        return "quote"

    def judge(self, question: Question, chunks: Iterable[Chunk]) -> list[Judgment]:
        """Judge every chunk for a question.

        Args:
            question: The question.
            chunks: The chunks to judge.

        Returns:
            One judgment per chunk, in the same order, with the key points it supplies.

        Raises:
            SchemaMismatchError: A quote's filter uses a field that a chunk doesn't
                have.
        """
        # Shaped like the question, so each position is the key point's in the question
        quote_matchers_per_key_points = tuple(
            tuple(QuoteMatcher.from_quote(quote) for quote in key_point.quotes)
            for key_point in question.key_points
        )

        judgments: list[Judgment] = []
        for chunk in chunks:
            normalized_text = normalize_text(chunk.text)
            found_key_points = tuple(
                key_point_position
                for key_point_position, quote_matchers in enumerate(
                    quote_matchers_per_key_points
                )
                if any(
                    quote.found_in_chunk(chunk, normalized_text=normalized_text)
                    for quote in quote_matchers
                )
            )

            judgments.append(
                Judgment(
                    question_id=question.id,
                    chunk_id=chunk.id,
                    grade="evidence" if len(found_key_points) > 0 else "unrelated",
                    key_points=found_key_points,
                    judge=self.name,
                )
            )

        return judgments
