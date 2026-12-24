"""Running statements on a question set, and scoring what they return."""

import uuid
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property
from types import MappingProxyType
from typing import Self

from salemdex_retrieval.checks import check_positive_int
from salemdex_retrieval.chunks import Chunk
from salemdex_retrieval.engine import PreparedStatement
from salemdex_retrieval.evaluation.comparison import Comparison
from salemdex_retrieval.evaluation.judges.protocol import Assessment, Judge, Judgment
from salemdex_retrieval.evaluation.occurrences import (
    QuoteOccurrences,
    find_quote_occurrences,
)
from salemdex_retrieval.evaluation.questions import Question
from salemdex_retrieval.evaluation.runs import Run, run_statement
from salemdex_retrieval.evaluation.scorecard import (
    RankedPassage,
    Scorecard,
    ScoredQuestion,
)
from salemdex_retrieval.filters import Everything, Filter
from salemdex_retrieval.index import Index
from salemdex_retrieval.index.protocol import check_filter_matches_schema
from salemdex_retrieval.schema import Schema

# A module-level default: a call in the signature would build one per definition (B008)
_EVERYTHING = Everything()


@dataclass(frozen=True, kw_only=True)
class Evaluator:
    """Runs statements on a question set, and scores and compares them.

    Build one with `Evaluator.from_index`. It reads the chunks once, so chunks indexed
    later aren't seen. The statements must search the same index, which isn't checked.

    Attributes:
        questions: The questions.
        corpus: Every chunk of the index, by id.
        quote_occurrences: Where each quote was found, in the order of the questions.
        fingerprint: The evaluator's id. It's on every run it makes, and runs from
            another evaluator are refused.

    Example:
        evaluator = Evaluator.from_index(questions, index=index)
        evaluator.quotes_not_found
        run = evaluator.run_statement(engine.prepare(dense_then_rerank))
    """

    questions: tuple[Question, ...]
    corpus: Mapping[uuid.UUID, Chunk]
    quote_occurrences: tuple[QuoteOccurrences, ...]
    fingerprint: uuid.UUID

    @classmethod
    def from_index(cls, questions: Iterable[Question], *, index: Index) -> Self:
        """Build an evaluator, and look for every quote in the index.

        Args:
            questions: The questions. Their ids must be unique.
            index: The index the statements search.

        Returns:
            The evaluator.

        Raises:
            ValueError: There are no questions, or two have the same id.
            SchemaMismatchError: A quote's filter uses a field the index doesn't have.
        """
        questions = tuple(questions)
        _check_questions(questions, schema=index.schema)

        corpus = {chunk.id: chunk for chunk in index.find(where=_EVERYTHING)}
        occurrences = find_quote_occurrences(questions, chunks=corpus.values())

        return cls(
            questions=questions,
            corpus=MappingProxyType(corpus),
            quote_occurrences=tuple(occurrences),
            fingerprint=uuid.uuid4(),
        )

    @cached_property
    def quotes_not_found(self) -> tuple[QuoteOccurrences, ...]:
        """The quotes that weren't found, so their questions may need fixing."""
        return tuple(found for found in self.quote_occurrences if not found.is_found)

    @cached_property
    def gradable_questions(self) -> tuple[Question, ...]:
        """The questions that can be scored.

        Every key point of theirs has a quote that was found. Questions that the
        documents can't answer are included.
        """
        found = {
            (occurrence.question_id, occurrence.key_point)
            for occurrence in self.quote_occurrences
            if occurrence.is_found
        }
        return tuple(
            question
            for question in self.questions
            if all(
                (question.id, key_point) in found
                for key_point in range(len(question.key_points))
            )
        )

    def judge_top_chunks(
        self, runs: Iterable[Run], *, depth: int, judge: Judge
    ) -> Assessment:
        """Judge the top passages of several runs together.

        Every chunk of a passage's window is judged. A chunk that several runs returned
        is judged once, so the runs are graded alike.

        Args:
            runs: The runs to judge, at least one.
            depth: How many of each run's top passages to judge for each question.
                Scores can't look further than this.
            judge: The judge.

        Returns:
            The judgments.

        Raises:
            ValueError: `depth` isn't a positive `int`, there are no runs, a run was
                made by another evaluator, a run returned a chunk that isn't in the
                corpus, or the judge returned wrong or missing judgments.
        """
        check_positive_int(depth, name="depth")
        runs = tuple(runs)
        self._check_runs(runs)

        judgments: dict[tuple[str, uuid.UUID], Judgment] = {}
        for question in self.questions:
            pool = _pool_top_chunks(question.id, runs=runs, depth=depth)
            judged = judge.judge(
                question, [self._chunk_in_corpus(chunk_id) for chunk_id in pool]
            )
            _check_judged(judged, question=question, pool=pool, judge=judge.name)

            for judgment in judged:
                judgments[(judgment.question_id, judgment.chunk_id)] = judgment

        return Assessment(
            judge=judge.name, judgments=MappingProxyType(judgments), judged_depth=depth
        )

    def run_statement(
        self, prepared: PreparedStatement, *, where: Filter = _EVERYTHING
    ) -> Run:
        """Run a statement on every question.

        Args:
            prepared: The statement, prepared by an engine that searches the same index
                and uses `AlwaysValid`.
            where: Which chunks may be found. Give a user's filter to see what they
                would get.

        Returns:
            The run, not yet scored.

        Raises:
            SchemaMismatchError: `where` uses a field that an index doesn't have.
        """
        return run_statement(
            prepared,
            questions=self.questions,
            fingerprint=self.fingerprint,
            where=where,
        )

    def score(self, run: Run, *, assessment: Assessment) -> Scorecard:
        """Score a run.

        Args:
            run: The run.
            assessment: The judgments, from a call to `judge_top_chunks` that included
                the run.

        Returns:
            The scorecard.

        Raises:
            ValueError: The run was made by another evaluator, or a passage in the
                judged depth wasn't judged in `assessment`.
        """
        self._check_runs([run])
        rows: list[ScoredQuestion] = []
        left_out: list[Question] = []
        gradable_ids = {question.id for question in self.gradable_questions}
        for question in self.questions:
            if question.id not in gradable_ids:
                left_out.append(question)
                continue

            rows.append(_score_question(question, run=run, assessment=assessment))

        return Scorecard(
            statement=run.statement,
            questions=tuple(rows),
            questions_left_out=tuple(left_out),
            judged_depth=assessment.judged_depth,
        )

    def compare(
        self, candidate: Run, *, baseline: Run, assessment: Assessment
    ) -> Comparison:
        """Compare two runs, question by question.

        Args:
            candidate: The run to try.
            baseline: The run to compare it with.
            assessment: The judgments, from a call to `judge_top_chunks` that included
                both runs.

        Returns:
            The comparison.

        Raises:
            ValueError: A run was made by another evaluator, or a passage in the judged
                depth wasn't judged in `assessment`.

        Example:
            assessment = evaluator.judge_top_chunks(
                [dense, reranked], depth=10, judge=QuoteJudge()
            )
            comparison = evaluator.compare(reranked, baseline=dense,
            assessment=assessment)
        """
        self._check_runs([candidate, baseline])
        return Comparison(
            candidate=self.score(candidate, assessment=assessment),
            baseline=self.score(baseline, assessment=assessment),
        )

    def _check_runs(self, runs: Sequence[Run]) -> None:
        """Check that there are runs, all made by this evaluator.

        Raises:
            ValueError: There are no runs, or a run was made by another evaluator.
        """
        if not runs:
            raise ValueError("no runs to judge")
        for run in runs:
            if run.evaluator_fingerprint != self.fingerprint:
                raise ValueError(
                    "a run was made by another evaluator: judge and score runs with "
                    "the evaluator that ran them"
                )

    def _chunk_in_corpus(self, chunk_id: uuid.UUID) -> Chunk:
        """Return the chunk with an id.

        Raises:
            ValueError: The chunk isn't in the corpus.
        """
        chunk = self.corpus.get(chunk_id)
        if chunk is None:
            raise ValueError(
                f"a run returned chunk {chunk_id}, which isn't in the corpus: was the "
                f"statement prepared on another index than the evaluator read?"
            )
        return chunk


def _check_questions(questions: tuple[Question, ...], *, schema: type[Schema]) -> None:
    """Check the questions.

    Raises:
        ValueError: There are no questions, or two have the same id.
        SchemaMismatchError: A quote's filter uses a field that isn't in the schema.
    """
    if not questions:
        raise ValueError("no questions to evaluate: the question set is empty")

    seen_ids: set[str] = set()
    for question in questions:
        if question.id in seen_ids:
            raise ValueError(f"two questions share the id {question.id!r}")
        seen_ids.add(question.id)

        for key_point in question.key_points:
            for quote in key_point.quotes:
                check_filter_matches_schema(quote.where, schema=schema)


def _pool_top_chunks(
    question_id: str, *, runs: Iterable[Run], depth: int
) -> list[uuid.UUID]:
    """Return the ids of the chunks in every run's top passages, each once."""
    # A dict, not a set: it keeps the order first seen, the ranked chunk before its
    # window, so a judge reads what was ranked first and the same runs always give
    # the same pool. Setting a key already there changes nothing
    pool: dict[uuid.UUID, None] = {}
    for run in runs:
        for returned in run.passages_by_question[question_id][:depth]:
            pool[returned.chunk_id] = None
            for chunk_id in returned.window_chunk_ids:
                pool[chunk_id] = None

    return list(pool)


def _check_judged(
    judged: Sequence[Judgment],
    *,
    question: Question,
    pool: Sequence[uuid.UUID],
    judge: str,
) -> None:
    """Check that the judge judged each chunk once, for this question.

    Raises:
        ValueError: A judgment is missing, extra, repeated, for another question or from
            another judge, or has a key point the question doesn't have.
    """
    seen: set[uuid.UUID] = set()
    for judgment in judged:
        if judgment.question_id != question.id:
            raise ValueError(
                f"judge {judge!r}, question {question.id!r}: returned a judgment for "
                f"question {judgment.question_id!r}"
            )
        if judgment.judge != judge:
            raise ValueError(
                f"judge {judge!r}, question {question.id!r}: returned a judgment "
                f"named for judge {judgment.judge!r}"
            )
        if judgment.chunk_id in seen:
            raise ValueError(
                f"judge {judge!r}, question {question.id!r}: judged chunk "
                f"{judgment.chunk_id} twice"
            )

        max_key_point_index = max(judgment.key_points, default=-1)
        if max_key_point_index >= len(question.key_points):
            raise ValueError(
                f"judge {judge!r}, question {question.id!r}: returned a judgment "
                f"with a key point index of {max_key_point_index}, "
                f"but the question only has {len(question.key_points)} key points"
            )

        seen.add(judgment.chunk_id)

    if seen != set(pool):
        raise ValueError(
            f"judge {judge!r}, question {question.id!r}: judged "
            f"{len(seen - set(pool))} chunks it wasn't given and left "
            f"{len(set(pool) - seen)} of the {len(pool)} given unjudged"
        )


def _score_question(
    question: Question, *, run: Run, assessment: Assessment
) -> ScoredQuestion:
    """Return a question's top passages with their judgments.

    Raises:
        ValueError: A chunk of a passage wasn't judged.
    """
    ranked_passages: list[RankedPassage] = []
    passages = run.passages_by_question[question.id][: assessment.judged_depth]
    for returned in passages:
        window_judgments: list[Judgment] = []
        for chunk_id in returned.window_chunk_ids:
            judgment = assessment.judgment_of(question.id, chunk_id)
            if judgment is None:
                raise ValueError(
                    f"question {question.id!r}, chunk {chunk_id}: this run wasn't "
                    "judged in this assessment: pass it to judge_top_chunks"
                )
            window_judgments.append(judgment)

        ranked = RankedPassage(
            returned=returned,
            window_judgments=tuple(window_judgments),
        )
        ranked_passages.append(ranked)
    return ScoredQuestion(question=question, passages=tuple(ranked_passages))
