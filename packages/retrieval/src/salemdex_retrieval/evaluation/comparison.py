"""Comparing two runs, question by question."""

from __future__ import annotations

from dataclasses import dataclass

from salemdex_retrieval.evaluation.questions import Question
from salemdex_retrieval.evaluation.scorecard import GradedUnit, Scorecard


@dataclass(frozen=True, kw_only=True)
class RankChange:
    """Where the first evidence for a question ranked in two runs.

    Attributes:
        question: The question.
        baseline_rank: The rank in the baseline, from 1, or None if there was no
            evidence.
        candidate_rank: The rank in the candidate, from 1, or None if there was no
            evidence.

    Example:
        for change in comparison.questions_worsened_at(5, graded_unit="window"):
            print(change.question.id, change.baseline_rank, change.candidate_rank)
    """

    question: Question
    baseline_rank: int | None
    candidate_rank: int | None

    @property
    def is_improvement(self) -> bool:
        """Whether the candidate ranks the evidence higher, or alone finds it."""
        if self.candidate_rank is None:
            return False
        return self.baseline_rank is None or self.candidate_rank < self.baseline_rank

    @property
    def is_regression(self) -> bool:
        """Whether the candidate ranks the evidence lower, or alone misses it."""
        if self.baseline_rank is None:
            return False
        return self.candidate_rank is None or self.baseline_rank < self.candidate_rank


@dataclass(frozen=True, kw_only=True)
class Comparison:
    """Two runs compared, question by question.

    Build one with `Evaluator.compare`. It counts only the questions that the documents
    can answer.

    Attributes:
        candidate: The scores of the run being tried.
        baseline: The scores of the run it's compared with.

    Example:
        comparison = evaluator.compare(reranked, baseline=dense, assessment=assessment)
        comparison.questions_improved_at(5, graded_unit="window")
        comparison.for_tag("paraphrase").questions_worsened_at(5, graded_unit="chunk")
    """

    candidate: Scorecard
    baseline: Scorecard

    def questions_improved_at(
        self, k: int, *, graded_unit: GradedUnit
    ) -> tuple[RankChange, ...]:
        """Return the questions that the candidate does better on.

        Its first evidence in the top `k` ranks higher than the baseline's, or only the
        candidate has any.

        Args:
            k: How many of the top chunks to look at.
            graded_unit: What to look at for each one: `"window"` for the chunk and its
                neighbours, or `"chunk"` for the chunk alone.

        Returns:
            The questions, with both ranks.

        Raises:
            ValueError: `k` isn't a positive `int` or is above the judged depth, or
                there is no answerable question.
        """
        return tuple(
            change
            for change in self._rank_changes_at(k, graded_unit=graded_unit)
            if change.is_improvement
        )

    def questions_worsened_at(
        self, k: int, *, graded_unit: GradedUnit
    ) -> tuple[RankChange, ...]:
        """Return the questions that the candidate does worse on.

        Its first evidence in the top `k` ranks lower than the baseline's, or only the
        baseline has any.

        Args:
            k: How many of the top chunks to look at.
            graded_unit: What to look at for each one: `"window"` for the chunk and its
                neighbours, or `"chunk"` for the chunk alone.

        Returns:
            The questions, with both ranks.

        Raises:
            ValueError: `k` isn't a positive `int` or is above the judged depth, or
                there is no answerable question.
        """
        return tuple(
            change
            for change in self._rank_changes_at(k, graded_unit=graded_unit)
            if change.is_regression
        )

    def questions_unchanged_at(
        self, k: int, *, graded_unit: GradedUnit
    ) -> tuple[RankChange, ...]:
        """Return the questions that both runs do equally well on.

        Their first evidence in the top `k` has the same rank, or neither has any.

        Args:
            k: How many of the top chunks to look at.
            graded_unit: What to look at for each one: `"window"` for the chunk and its
                neighbours, or `"chunk"` for the chunk alone.

        Returns:
            The questions, with both ranks.

        Raises:
            ValueError: `k` isn't a positive `int` or is above the judged depth, or
                there is no answerable question.
        """
        return tuple(
            change
            for change in self._rank_changes_at(k, graded_unit=graded_unit)
            if not (change.is_improvement or change.is_regression)
        )

    def for_tag(self, tag: str) -> Comparison:
        """Return the comparison for the questions with a tag.

        Args:
            tag: The tag.

        Returns:
            A comparison of those questions only.

        Raises:
            ValueError: No question has the tag.
        """
        return Comparison(
            candidate=self.candidate.for_tag(tag), baseline=self.baseline.for_tag(tag)
        )

    def _rank_changes_at(
        self, k: int, *, graded_unit: GradedUnit
    ) -> tuple[RankChange, ...]:
        """Return both ranks of every answerable question.

        Raises:
            ValueError: `k` isn't a positive `int` or is above the judged depth, or
                there is no answerable question.
        """
        candidate_ranks = self.candidate.first_evidence_ranks_within(
            k, graded_unit=graded_unit
        )
        baseline_ranks = self.baseline.first_evidence_ranks_within(
            k, graded_unit=graded_unit
        )

        return tuple(
            RankChange(
                question=row.question,
                baseline_rank=baseline_ranks[row.question.id],
                candidate_rank=candidate_ranks[row.question.id],
            )
            for row in self.candidate.answerable_questions
        )
