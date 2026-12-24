"""The scores of one run.

Every score looks at the top `k` passages of each question. It counts a passage by all
the chunks of its window, which is what a reader gets, or by its ranked chunk only,
which is what the search ranked.
"""

from __future__ import annotations

import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cached_property
from typing import Literal, assert_never

from salemdex_retrieval.checks import check_positive_int
from salemdex_retrieval.engine import Statement
from salemdex_retrieval.evaluation.judges.protocol import Judgment
from salemdex_retrieval.evaluation.questions import Question
from salemdex_retrieval.evaluation.runs import ReturnedPassage

# What is graded at each rank: a passage's whole window, or only its ranked chunk.
# "window" asks whether the text a reader is given holds the answer; "chunk" asks
# whether the search ranked the chunk that holds it
type GradedUnit = Literal["window", "chunk"]


@dataclass(frozen=True, kw_only=True)
class RankedPassage:
    """A passage that a run returned, with the judgments of its chunks.

    Attributes:
        returned: The passage.
        window_judgments: The judgment of each chunk of its window, in order.
    """

    returned: ReturnedPassage
    window_judgments: tuple[Judgment, ...]

    def __post_init__(self) -> None:
        """Check that the judgments are for the window's chunks.

        Raises:
            ValueError: They aren't, or are in another order.
        """
        judged_ids = tuple(judgment.chunk_id for judgment in self.window_judgments)
        if judged_ids != self.returned.window_chunk_ids:
            raise ValueError(
                f"chunk {self.returned.chunk_id}: the window judgments must be for the "
                "passage's window chunks, one each, in window order"
            )

    @cached_property
    def judgment(self) -> Judgment:
        """The judgment of the ranked chunk."""
        for judgment in self.window_judgments:
            if judgment.chunk_id == self.returned.chunk_id:
                return judgment
        # __post_init__ checked the window judgments match the window, which holds
        # the passage's own chunk
        raise AssertionError(
            f"chunk {self.returned.chunk_id}: its window holds no judgment of it"
        )

    def has_evidence(self, *, graded_unit: GradedUnit) -> bool:
        """Return whether the passage helps to answer the question.

        Args:
            graded_unit: What to look at in each passage: `"window"` for all its chunks,
                or `"chunk"` for the ranked chunk only.

        Returns:
            True if a chunk looked at is graded "evidence".
        """
        match graded_unit:
            case "chunk":
                return self.judgment.grade == "evidence"
            case "window":
                return any(
                    judgment.grade == "evidence" for judgment in self.window_judgments
                )
            case _:
                assert_never(graded_unit)

    def key_points(self, *, graded_unit: GradedUnit) -> tuple[int, ...]:
        """Return the key points that the passage supplies.

        Args:
            graded_unit: What to look at in each passage: `"window"` for all its chunks,
                or `"chunk"` for the ranked chunk only.

        Returns:
            Their positions in the question's `key_points`, sorted.
        """
        match graded_unit:
            case "chunk":
                return self.judgment.key_points
            case "window":
                key_points: set[int] = set()
                for judgment in self.window_judgments:
                    key_points.update(judgment.key_points)
                return tuple(sorted(key_points))
            case _:
                assert_never(graded_unit)


@dataclass(frozen=True, kw_only=True)
class ScoredQuestion:
    """A question, with the judged passages that a run returned for it.

    Attributes:
        question: The question.
        passages: The passages, best first.
    """

    question: Question
    passages: tuple[RankedPassage, ...]

    def first_evidence_rank(self, *, graded_unit: GradedUnit) -> int | None:
        """Return the rank of the first passage with evidence.

        Args:
            graded_unit: What to look at in each passage: `"window"` for all its chunks,
                or `"chunk"` for the ranked chunk only.

        Returns:
            The rank, from 1, or None if no passage has evidence.
        """
        for rank, passage in enumerate(self.passages, start=1):
            if passage.has_evidence(graded_unit=graded_unit):
                return rank
        return None

    def complete_rank(self, *, graded_unit: GradedUnit) -> int | None:
        """Return the rank by which every key point has been supplied.

        Args:
            graded_unit: What to look at in each passage: `"window"` for all its chunks,
                or `"chunk"` for the ranked chunk only.

        Returns:
            The rank, from 1, or None if some key point is never supplied.
        """
        seen_key_points: set[int] = set()
        all_key_points = set(range(len(self.question.key_points)))
        for rank, passage in enumerate(self.passages, start=1):
            if not passage.has_evidence(graded_unit=graded_unit):
                continue
            seen_key_points.update(passage.key_points(graded_unit=graded_unit))
            if seen_key_points >= all_key_points:
                return rank

        return None

    def is_hit_within(self, k: int, *, graded_unit: GradedUnit) -> bool:
        """Return whether one of the top `k` passages has evidence.

        Args:
            k: How many of the top passages to look at.
            graded_unit: What to look at in each passage: `"window"` for all its chunks,
                or `"chunk"` for the ranked chunk only.

        Returns:
            True if one does.
        """
        rank = self.first_evidence_rank(graded_unit=graded_unit)
        return rank is not None and rank <= k

    def first_evidence_rank_within(
        self, k: int, *, graded_unit: GradedUnit
    ) -> int | None:
        """Return the rank of the first passage with evidence in the top `k`.

        Args:
            k: How many of the top passages to look at.
            graded_unit: What to look at in each passage: `"window"` for all its chunks,
                or `"chunk"` for the ranked chunk only.

        Returns:
            The rank, from 1, or None if none of them has evidence.
        """
        rank = self.first_evidence_rank(graded_unit=graded_unit)
        return rank if rank is not None and rank <= k else None

    def is_complete_within(self, k: int, *, graded_unit: GradedUnit) -> bool:
        """Return whether the top `k` passages supply every key point together.

        Args:
            k: How many of the top passages to look at.
            graded_unit: What to look at in each passage: `"window"` for all its chunks,
                or `"chunk"` for the ranked chunk only.

        Returns:
            True if they do.
        """
        rank = self.complete_rank(graded_unit=graded_unit)
        return rank is not None and rank <= k


@dataclass(frozen=True, kw_only=True)
class Scorecard:
    """The scores of one run.

    Build one with `Evaluator.score`. The scores count only the questions that the
    documents can answer, except `mean_chunks_delivered_at`, which counts them all.

    Attributes:
        statement: The statement that was run.
        questions: The scored questions, including those the documents can't answer.
        questions_left_out: The questions that couldn't be scored, because no quote of
            some key point was found.
        judged_depth: How many passages were judged for each question. `k` can't be
            larger.

    Example:
        scorecard = evaluator.score(run, assessment=assessment)
        scorecard.hit_rate_at(5, graded_unit="window")
        scorecard.for_tag("paraphrase").questions_missed_at(10, graded_unit="chunk")
    """

    statement: Statement
    questions: tuple[ScoredQuestion, ...]
    questions_left_out: tuple[Question, ...]
    judged_depth: int

    def hit_rate_at(self, k: int, *, graded_unit: GradedUnit) -> float:
        """Return the share of questions with evidence in the top `k` passages.

        Evidence for one key point is enough.

        Args:
            k: How many of the top passages to look at.
            graded_unit: What to look at in each passage: `"window"` for all its chunks,
                or `"chunk"` for the ranked chunk only.

        Returns:
            The share, from 0 to 1.

        Raises:
            ValueError: `k` isn't a positive `int` or is above the judged depth, or
                there is no answerable question.
        """
        self._check_for_rank_metrics(k)
        return sum(
            question.is_hit_within(k, graded_unit=graded_unit)
            for question in self.answerable_questions
        ) / len(self.answerable_questions)

    def complete_rate_at(self, k: int, *, graded_unit: GradedUnit) -> float:
        """Return the share of questions fully answered by the top `k` passages.

        The passages must supply every key point together.

        Args:
            k: How many of the top passages to look at.
            graded_unit: What to look at in each passage: `"window"` for all its chunks,
                or `"chunk"` for the ranked chunk only.

        Returns:
            The share, from 0 to 1.

        Raises:
            ValueError: `k` isn't a positive `int` or is above the judged depth, there
                is no answerable question, or the judge didn't say which key points a
                chunk supplies.
        """
        self._check_for_rank_metrics(k)
        self._check_key_points_named()
        return sum(
            question.is_complete_within(k, graded_unit=graded_unit)
            for question in self.answerable_questions
        ) / len(self.answerable_questions)

    def mean_reciprocal_rank_at(self, k: int, *, graded_unit: GradedUnit) -> float:
        """Return how high the first evidence ranks, on average.

        A question scores 1 if its first evidence is at rank 1, 1/2 at rank 2, and so
        on, or 0 if there is none in the top `k`.

        Args:
            k: How many of the top passages to look at.
            graded_unit: What to look at in each passage: `"window"` for all its chunks,
                or `"chunk"` for the ranked chunk only.

        Returns:
            The average, from 0 to 1. Higher is better.

        Raises:
            ValueError: `k` isn't a positive `int` or is above the judged depth, or
                there is no answerable question.
        """
        self._check_for_rank_metrics(k)
        score = 0.0
        for question in self.answerable_questions:
            rank = question.first_evidence_rank_within(k, graded_unit=graded_unit)
            if rank is not None:
                score += 1.0 / rank

        return score / len(self.answerable_questions)

    def questions_missed_at(
        self, k: int, *, graded_unit: GradedUnit
    ) -> tuple[ScoredQuestion, ...]:
        """Return the questions with no evidence in the top `k` passages.

        Args:
            k: How many of the top passages to look at.
            graded_unit: What to look at in each passage: `"window"` for all its chunks,
                or `"chunk"` for the ranked chunk only.

        Returns:
            The questions with their passages, to look into.

        Raises:
            ValueError: `k` isn't a positive `int` or is above the judged depth, or
                there is no answerable question.
        """
        self._check_for_rank_metrics(k)
        return tuple(
            question
            for question in self.answerable_questions
            if not question.is_hit_within(k, graded_unit=graded_unit)
        )

    def mean_chunks_delivered_at(self, k: int) -> float:
        """Return how many different chunks the top `k` passages hold, on average.

        Look at it when comparing runs with different windows: a larger window scores
        higher just by holding more text.

        Args:
            k: How many of the top passages to look at.

        Returns:
            The average per question.

        Raises:
            ValueError: `k` isn't a positive `int` or is above the judged depth, or
                there are no questions.
        """
        self._check_cut_off(k)
        if not self.questions:
            raise ValueError("this card has no question to count")

        chunks_delivered = 0
        for row in self.questions:
            chunk_ids: set[uuid.UUID] = set()
            for passage in row.passages[:k]:
                chunk_ids.update(passage.returned.window_chunk_ids)
            chunks_delivered += len(chunk_ids)
        return chunks_delivered / len(self.questions)

    def first_evidence_ranks_within(
        self, k: int, *, graded_unit: GradedUnit
    ) -> Mapping[str, int | None]:
        """Return the rank of the first evidence in the top `k`, for each question.

        Args:
            k: How many of the top passages to look at.
            graded_unit: What to look at in each passage: `"window"` for all its chunks,
                or `"chunk"` for the ranked chunk only.

        Returns:
            The ranks by question id, None where there is no evidence.

        Raises:
            ValueError: `k` isn't a positive `int` or is above the judged depth, or
                there is no answerable question.
        """
        self._check_for_rank_metrics(k)
        return {
            row.question.id: row.first_evidence_rank_within(k, graded_unit=graded_unit)
            for row in self.answerable_questions
        }

    def for_tag(self, tag: str) -> Scorecard:
        """Return the scores of the questions with a tag.

        Args:
            tag: The tag.

        Returns:
            A scorecard of those questions only.

        Raises:
            ValueError: No question has the tag.
        """
        questions = tuple(
            scored for scored in self.questions if tag in scored.question.tags
        )
        left_out = tuple(
            question for question in self.questions_left_out if tag in question.tags
        )
        if not questions and not left_out:
            raise ValueError(
                f"no question on this card has the tag {tag!r}: "
                f"its tags are {self.tags}"
            )

        return Scorecard(
            statement=self.statement,
            questions=questions,
            questions_left_out=left_out,
            judged_depth=self.judged_depth,
        )

    @cached_property
    def tags(self) -> tuple[str, ...]:
        """Every tag of the questions, sorted."""
        questions = [row.question for row in self.questions]
        questions.extend(self.questions_left_out)
        return tuple(sorted({tag for question in questions for tag in question.tags}))

    @cached_property
    def answerable_questions(self) -> tuple[ScoredQuestion, ...]:
        """The scored questions that the documents can answer."""
        return tuple(row for row in self.questions if row.question.is_answerable)

    def _check_for_rank_metrics(self, k: int) -> None:
        """Check `k`, and that there is a question to score.

        Raises:
            ValueError: `k` isn't a positive `int` or is above the judged depth, or
                there is no answerable question.
        """
        self._check_cut_off(k)
        if not self.answerable_questions:
            raise ValueError("this card has no answerable questions to rank")

    def _check_cut_off(self, k: int) -> None:
        """Check `k`.

        Raises:
            ValueError: `k` isn't a positive `int` or is above the judged depth.
        """
        check_positive_int(k, name="k")
        if k > self.judged_depth:
            raise ValueError(
                f"k can only be at most {self.judged_depth} (judged_depth), got {k}"
            )

    def _check_key_points_named(self) -> None:
        """Check that the judge said which key points each "evidence" chunk supplies.

        Raises:
            ValueError: A chunk graded "evidence" has no key points.
        """
        for row in self.answerable_questions:
            for passage in row.passages:
                for judgment in passage.window_judgments:
                    if judgment.grade == "evidence" and not judgment.key_points:
                        raise ValueError(
                            f"question {row.question.id!r}: judge {judgment.judge!r} "
                            f"graded a chunk 'evidence' without naming its key points"
                        )
