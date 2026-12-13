"""The metrics over one run and its judgments, question by question.

`Evaluator.score` joins a run, an assessment and the questions once, into one row per
gradable question, so every metric reads the rows and nothing else. Rows hold only the
top `judged_depth` passages of each question, every chunk of their windows judged, and
no metric's cut-off may pass that depth: below it, a chunk may be judged only because
another run ranked it higher, so a score read there would depend on which runs were
judged together.

Each grading metric reads the card one of two ways (`GradedUnit`): by each passage's
whole window, what a reader is given, or by its ranked chunk alone, what the search
ranked. The formulas are the same; only what counts as evidence at a rank changes.
Without a window the two agree, since a passage's window is then its chunk alone.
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
    """A passage a run returned for a question, with its window's judgments for it.

    Its rank is its position in its row's `passages`, counted from 1. The ranked
    chunk's own judgment is among the window's, read through `judgment`, so the two
    graded units can't disagree about it.

    Attributes:
        returned: The passage as the run returned it: its chunk's id, its window's
            chunk ids, and its trail.
        window_judgments: The assessment's judgment of each window chunk for the row's
            question, in window order: one each, the ranked chunk's included.
    """

    returned: ReturnedPassage
    window_judgments: tuple[Judgment, ...]

    def __post_init__(self) -> None:
        """Check the judgments are of the window's chunks.

        Raises:
            ValueError: `window_judgments` aren't one judgment of each of
                `returned.window_chunk_ids`, in that order.
        """
        judged_ids = tuple(judgment.chunk_id for judgment in self.window_judgments)
        if judged_ids != self.returned.window_chunk_ids:
            raise ValueError(
                f"chunk {self.returned.chunk_id}: the window judgments must be for the "
                "passage's window chunks, one each, in window order"
            )

    @cached_property
    def judgment(self) -> Judgment:
        """The judgment of the passage's ranked chunk, from among its window's."""
        for judgment in self.window_judgments:
            if judgment.chunk_id == self.returned.chunk_id:
                return judgment
        # __post_init__ checked the window judgments match the window, which holds
        # the passage's own chunk
        raise AssertionError(
            f"chunk {self.returned.chunk_id}: its window holds no judgment of it"
        )

    def has_evidence(self, *, graded_unit: GradedUnit) -> bool:
        """Return whether the passage holds evidence, graded by `graded_unit`.

        A window holds evidence when any of its chunks was graded "evidence"; a ranked
        chunk when it was. Evidence may supply one key point of several: whether a
        question is complete is read across passages (`complete_rank`).

        Args:
            graded_unit: What is graded at each rank: `"window"`, the passage's whole
                window, or `"chunk"`, only its ranked chunk.

        Returns:
            Whether the unit graded holds a chunk graded "evidence".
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
        """Return the key points the passage supplies, graded by `graded_unit`.

        A window supplies every key point its chunks' judgments name, so a rule in the
        ranked chunk and its exception beside it complete a question together. Only
        "evidence" judgments name key points, so every chunk can be read.

        Args:
            graded_unit: What is graded at each rank: `"window"`, the passage's whole
                window, or `"chunk"`, only its ranked chunk.

        Returns:
            The positions, in the question's `key_points`, of those supplied, sorted.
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
    """One question of a scorecard: the question and its top passages, judged.

    Every rank reads one `GradedUnit`, given to each method: rows are public, so a row
    looked at on its own says how it's read.

    Attributes:
        question: The question, whole.
        passages: The run's passages for it, best first, at most the judged depth.
    """

    question: Question
    passages: tuple[RankedPassage, ...]

    def first_evidence_rank(self, *, graded_unit: GradedUnit) -> int | None:
        """Return the rank of the first passage with evidence, from 1.

        Args:
            graded_unit: What is graded at each rank: `"window"`, the passage's whole
                window, or `"chunk"`, only its ranked chunk.

        Returns:
            The rank, or None if no passage holds evidence.
        """
        for rank, passage in enumerate(self.passages, start=1):
            if passage.has_evidence(graded_unit=graded_unit):
                return rank
        return None

    def complete_rank(self, *, graded_unit: GradedUnit) -> int | None:
        """Return the rank at which the passages so far supply every key point.

        Read only from the key points each judgment names, so a judge that names none
        never completes a question.

        Args:
            graded_unit: What is graded at each rank: `"window"`, the passage's whole
                window, or `"chunk"`, only its ranked chunk.

        Returns:
            The rank, from 1, or None if the passages never supply them all.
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
        """Return whether a passage among the top `k` holds evidence: a hit.

        Args:
            k: The cut-off: how many of each question's top passages to read.
            graded_unit: What is graded at each rank: `"window"`, the passage's whole
                window, or `"chunk"`, only its ranked chunk.

        Returns:
            Whether the first evidence rank is at most `k`.
        """
        rank = self.first_evidence_rank(graded_unit=graded_unit)
        return rank is not None and rank <= k

    def first_evidence_rank_within(
        self, k: int, *, graded_unit: GradedUnit
    ) -> int | None:
        """Return the rank of the first passage with evidence, if it's in the top `k`.

        Args:
            k: The cut-off: how many of each question's top passages to read.
            graded_unit: What is graded at each rank: `"window"`, the passage's whole
                window, or `"chunk"`, only its ranked chunk.

        Returns:
            The rank, from 1, or None if no passage in the top `k` holds evidence.
        """
        rank = self.first_evidence_rank(graded_unit=graded_unit)
        return rank if rank is not None and rank <= k else None

    def is_complete_within(self, k: int, *, graded_unit: GradedUnit) -> bool:
        """Return whether the top `k` passages together supply every key point.

        Args:
            k: The cut-off: how many of each question's top passages to read.
            graded_unit: What is graded at each rank: `"window"`, the passage's whole
                window, or `"chunk"`, only its ranked chunk.

        Returns:
            Whether the complete rank is at most `k`.
        """
        rank = self.complete_rank(graded_unit=graded_unit)
        return rank is not None and rank <= k


@dataclass(frozen=True, kw_only=True)
class Scorecard:
    """One run's top passages joined with their judgments, with the metrics over them.

    Build it with `Evaluator.score`. Every grading metric takes a cut-off `k` and a
    `GradedUnit`, counts only the answerable questions, refuses a `k` past
    `judged_depth`, and refuses a card with no answerable question rather than
    returning 0. `mean_chunks_delivered_at` grades nothing, so it takes no unit and
    counts every row. A card of unanswerable questions, or of none, can still be built.

    Attributes:
        statement: The statement the run ran.
        questions: One row per gradable question, in question order; unanswerable
            questions included.
        questions_left_out: The questions with a key point whose quotes no chunk
            holds, in question order: no metric counts them.
        judged_depth: How deep each question's chunks were judged; every cut-off is
            at most this.

    Example:
        scorecard = evaluator.score(run, assessment=assessment)
        scorecard.hit_rate_at(5, graded_unit="window")
        scorecard.mean_chunks_delivered_at(5)  # the text that hit rate was read on
        scorecard.for_tag("paraphrase").questions_missed_at(10, graded_unit="chunk")
    """

    statement: Statement
    questions: tuple[ScoredQuestion, ...]
    questions_left_out: tuple[Question, ...]
    judged_depth: int

    def hit_rate_at(self, k: int, *, graded_unit: GradedUnit) -> float:
        """Return the share of answerable questions with evidence within the top `k`.

        A hit needs evidence for one key point, not all of them: see
        `complete_rate_at`.

        Args:
            k: The cut-off: how many of each question's top passages to read.
            graded_unit: What is graded at each rank: `"window"`, the passage's whole
                window, or `"chunk"`, only its ranked chunk.

        Raises:
            ValueError: `k` isn't a positive `int` or is past the judged depth, or the
                card has no answerable question.
        """
        self._check_for_rank_metrics(k)
        return sum(
            question.is_hit_within(k, graded_unit=graded_unit)
            for question in self.answerable_questions
        ) / len(self.answerable_questions)

    def complete_rate_at(self, k: int, *, graded_unit: GradedUnit) -> float:
        """Return the share of answerable questions with every key point in the top `k`.

        Stricter than the hit rate: a question needing three key points counts only
        once all three are in, from one passage or several.

        Args:
            k: The cut-off: how many of each question's top passages to read.
            graded_unit: What is graded at each rank: `"window"`, the passage's whole
                window, or `"chunk"`, only its ranked chunk.

        Raises:
            ValueError: `k` isn't a positive `int` or is past the judged depth, the card
                has no answerable question, or a chunk graded "evidence", in any
                window, names no key points: its judge doesn't link them, so the rate
                can't be read by either unit.
        """
        self._check_for_rank_metrics(k)
        self._check_key_points_named()
        return sum(
            question.is_complete_within(k, graded_unit=graded_unit)
            for question in self.answerable_questions
        ) / len(self.answerable_questions)

    def mean_reciprocal_rank_at(self, k: int, *, graded_unit: GradedUnit) -> float:
        """Return the mean of 1 / the first evidence rank, over answerable questions.

        A question with no evidence in the top `k` counts 0.

        Args:
            k: The cut-off: how many of each question's top passages to read.
            graded_unit: What is graded at each rank: `"window"`, the passage's whole
                window, or `"chunk"`, only its ranked chunk.

        Raises:
            ValueError: `k` isn't a positive `int` or is past the judged depth, or the
                card has no answerable question.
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
        """Return the answerable rows with no passage answering in the top `k`.

        The rows themselves, in question order, so a miss can be looked into: its
        passages, their judgments and their trails.

        Args:
            k: The cut-off: how many of each question's top passages to read.
            graded_unit: What is graded at each rank: `"window"`, the passage's whole
                window, or `"chunk"`, only its ranked chunk.

        Raises:
            ValueError: `k` isn't a positive `int` or is past the judged depth, or the
                card has no answerable question.
        """
        self._check_for_rank_metrics(k)
        return tuple(
            question
            for question in self.answerable_questions
            if not question.is_hit_within(k, graded_unit=graded_unit)
        )

    def mean_chunks_delivered_at(self, k: int) -> float:
        """Return how many chunks the top `k` passages give a reader, per question.

        Each chunk counts once, however many windows hold it, as when the windows are
        arranged into stretches. Read it beside a metric graded on windows: a wider
        window can only raise those, so two runs compare fairly only when they deliver
        about as much text. Counted in chunks, so the runs compared should share a
        chunk size. Every row counts, unanswerable questions included: they are given
        text too.

        Args:
            k: The cut-off: how many of each question's top passages to read.

        Returns:
            The mean number of distinct window chunks in each question's top `k`
            passages.

        Raises:
            ValueError: `k` isn't a positive `int` or is past the judged depth, or the
                card has no rows.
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
        """Return each answerable question's first evidence rank in the top `k`, by id.

        Keyed by question id, so two cards' ranks pair up by question rather than by
        position; None where no passage in the top `k` holds evidence.

        Args:
            k: The cut-off: how many of each question's top passages to read.
            graded_unit: What is graded at each rank: `"window"`, the passage's whole
                window, or `"chunk"`, only its ranked chunk.

        Raises:
            ValueError: `k` isn't a positive `int` or is past the judged depth, or the
                card has no answerable question.
        """
        self._check_for_rank_metrics(k)
        return {
            row.question.id: row.first_evidence_rank_within(k, graded_unit=graded_unit)
            for row in self.answerable_questions
        }

    def for_tag(self, tag: str) -> Scorecard:
        """Return the card over only the questions tagged `tag`, left out ones too.

        Every metric then works per tag. A tag whose questions were all left out gives
        a card with no rows, which shows its labels need fixing.

        Raises:
            ValueError: No question on the card, scored or left out, has the tag.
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
        """Every tag on the card's questions, scored or left out, sorted, each once."""
        questions = [row.question for row in self.questions]
        questions.extend(self.questions_left_out)
        return tuple(sorted({tag for question in questions for tag in question.tags}))

    @cached_property
    def answerable_questions(self) -> tuple[ScoredQuestion, ...]:
        """The rows the metrics with a cut-off count."""
        return tuple(row for row in self.questions if row.question.is_answerable)

    def _check_for_rank_metrics(self, k: int) -> None:
        """Check `k` is a cut-off this card can be read at, and it has a row to count.

        Raises:
            ValueError: `k` isn't a positive `int` or is past the judged depth, or the
                card has no answerable question.
        """
        self._check_cut_off(k)
        if not self.answerable_questions:
            raise ValueError("this card has no answerable questions to rank")

    def _check_cut_off(self, k: int) -> None:
        """Check `k` is a cut-off this card can be read at.

        Raises:
            ValueError: `k` isn't a positive `int` or is past the judged depth.
        """
        check_positive_int(k, name="k")
        if k > self.judged_depth:
            raise ValueError(
                f"k can only be at most {self.judged_depth} (judged_depth), got {k}"
            )

    def _check_key_points_named(self) -> None:
        """Check every evidence chunk names its key points, on the whole card.

        The whole card, not the top `k`, and every window chunk, whatever unit is
        graded: whether a judge names key points is the judge's way, so the rate is
        readable at every `k` and by both units, or not at all.

        Raises:
            ValueError: An evidence chunk of an answerable question names none.
        """
        for row in self.answerable_questions:
            for passage in row.passages:
                for judgment in passage.window_judgments:
                    if judgment.grade == "evidence" and not judgment.key_points:
                        raise ValueError(
                            f"question {row.question.id!r}: judge {judgment.judge!r} "
                            f"graded a chunk 'evidence' without naming its key points"
                        )
