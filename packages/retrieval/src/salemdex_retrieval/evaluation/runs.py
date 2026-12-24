"""Running a statement on every question, and recording what it returns."""

import uuid
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from types import MappingProxyType

from salemdex_retrieval.engine import PreparedStatement, Statement
from salemdex_retrieval.engine.results import Trail
from salemdex_retrieval.evaluation.questions import Question
from salemdex_retrieval.filters import Filter


@dataclass(frozen=True, kw_only=True)
class ReturnedPassage:
    """A passage that a statement returned.

    It holds ids, never text, so it's safe to log.

    Attributes:
        chunk_id: The id of the ranked chunk.
        window_chunk_ids: The ids of all the passage's chunks, in order, including the
            ranked one. Without a window, only the ranked one.
        trail: How the passage was found and ranked at each stage.
    """

    chunk_id: uuid.UUID
    window_chunk_ids: tuple[uuid.UUID, ...]
    trail: Trail

    def __post_init__(self) -> None:
        """Check the window.

        Raises:
            ValueError: The window has a chunk twice, or doesn't have the ranked chunk.
        """
        if len(self.window_chunk_ids) != len(set(self.window_chunk_ids)):
            raise ValueError("a passage's window must hold each chunk only once")
        if self.chunk_id not in self.window_chunk_ids:
            raise ValueError("a passage's window must hold its own chunk")


@dataclass(frozen=True, kw_only=True)
class Run:
    """What one statement returned for each question.

    Attributes:
        statement: The statement.
        passages_by_question: The passages returned for each question, by its id, best
            first.
        evaluator_fingerprint: The fingerprint of the evaluator that made the run.

    Example:
        for passage in run.passages_by_question["kt-07"]:
            print(passage.chunk_id)
    """

    statement: Statement
    passages_by_question: Mapping[str, tuple[ReturnedPassage, ...]]
    evaluator_fingerprint: uuid.UUID


def run_statement(
    prepared: PreparedStatement,
    *,
    questions: Iterable[Question],
    fingerprint: uuid.UUID,
    where: Filter,
) -> Run:
    """Run a statement on every question.

    Args:
        prepared: The statement, prepared by an engine that uses `AlwaysValid`.
        questions: The questions. Their ids must be unique.
        fingerprint: The evaluator's fingerprint, to record on the run.
        where: Which chunks may be found.

    Returns:
        The run.

    Raises:
        SchemaMismatchError: `where` uses a field that an index doesn't have.

    Example:
        run = run_statement(
            engine.prepare(dense_then_rerank),
            questions=questions,
            fingerprint=fingerprint,
            where=Everything(),
        )
    """
    record: dict[str, tuple[ReturnedPassage, ...]] = {}
    for question in questions:
        search_result = prepared.execute(question.text, where=where)
        record[question.id] = tuple(
            ReturnedPassage(
                chunk_id=passage.chunk.id,
                window_chunk_ids=tuple(chunk.id for chunk in passage.window_chunks),
                trail=passage.trail,
            )
            for passage in search_result.passages
        )
    return Run(
        statement=prepared.statement,
        passages_by_question=MappingProxyType(record),
        evaluator_fingerprint=fingerprint,
    )
