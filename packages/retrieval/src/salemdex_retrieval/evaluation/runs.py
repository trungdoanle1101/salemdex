"""Running a statement on every question, and recording what it returns."""

import uuid
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from types import MappingProxyType

from salemdex_retrieval.chunks import Chunk
from salemdex_retrieval.engine import (
    ExecutionResult,
    Passage,
    PreparedStatement,
    Statement,
    Window,
)
from salemdex_retrieval.engine.results import Trail
from salemdex_retrieval.engine.stages import Take
from salemdex_retrieval.evaluation.questions import Question
from salemdex_retrieval.filters import Filter


@dataclass(frozen=True, kw_only=True)
class ReturnedChunk:
    """A chunk that a statement retrieved, with its window.

    It holds ids, never text, so it's safe to log.

    Attributes:
        chunk_id: The id of the retrieved chunk.
        window_chunk_ids: The ids of the chunks in its window, in reading order,
            including its own. Without a window, only its own.
        trail: How the chunk was found and ranked at each stage.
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
            raise ValueError("a window must hold each chunk only once")
        if self.chunk_id not in self.window_chunk_ids:
            raise ValueError("a chunk's window must hold the chunk itself")


@dataclass(frozen=True, kw_only=True)
class Run:
    """What one statement returned for each question.

    Attributes:
        statement: The statement.
        chunks_by_question: The chunks retrieved for each question, by its id, best
            first.
        evaluator_fingerprint: The fingerprint of the evaluator that made the run.

    Example:
        for returned in run.chunks_by_question["kt-07"]:
            print(returned.chunk_id)
    """

    statement: Statement
    chunks_by_question: Mapping[str, tuple[ReturnedChunk, ...]]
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
    window = _window_of(prepared.statement)
    record: dict[str, tuple[ReturnedChunk, ...]] = {}
    for question in questions:
        result = prepared.execute(question.text, where=where)
        record[question.id] = _returned_chunks(result, window=window)
    return Run(
        statement=prepared.statement,
        chunks_by_question=MappingProxyType(record),
        evaluator_fingerprint=fingerprint,
    )


def _window_of(statement: Statement) -> Window | None:
    """Return the window a statement takes its chunks with, if any."""
    last = statement.stages[-1]
    return last.window if isinstance(last, Take) else None


def _returned_chunks(
    result: ExecutionResult, *, window: Window | None
) -> tuple[ReturnedChunk, ...]:
    """Return every retrieved chunk with its own window, best first."""
    # Passages join chunks that sit near each other; metrics need each one's own rank
    retrieved = sorted(
        (
            (retrieved, passage)
            for passage in result.passages
            for retrieved in passage.retrieved_chunks
        ),
        key=lambda pair: pair[0].rank,
    )
    return tuple(
        ReturnedChunk(
            chunk_id=retrieved_chunk.chunk.id,
            window_chunk_ids=_window_chunk_ids(
                retrieved_chunk.chunk, passage=passage, window=window
            ),
            trail=retrieved_chunk.trail,
        )
        for retrieved_chunk, passage in retrieved
    )


def _window_chunk_ids(
    chunk: Chunk, *, passage: Passage, window: Window | None
) -> tuple[uuid.UUID, ...]:
    """Return the ids of the passage's chunks that are in `chunk`'s own window."""
    if window is None:
        return (chunk.id,)
    position = chunk[window.order_by]
    return tuple(
        other.id
        for other in passage.chunks
        if abs(other[window.order_by] - position) <= window.chunks_each_side
    )
