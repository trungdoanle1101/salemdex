"""What a statement returned for each question, recorded before any grading.

A run is one prepared statement executed once per question, with what came back kept
as passages of ids: each ranked chunk's id, its window's chunk ids, and its trail. It
says nothing about whether a chunk answers: judges decide that afterwards, and metrics
read the run and the judgments together (TREC's runs and qrels). So a judge added
later can grade an old run, and a slow judge grades each chunk once for every metric
and comparison.

A run holds every candidate the statement found, not only the top few: each metric
takes its own cut-off, and per-stage metrics need the chunks a rerank left low. It keeps
each passage's window, since a reader is given the window, and a neighbour can hold the
answer its ranked chunk lacks. It holds no text, so it can be logged and diffed; judges
read a chunk's text by its id from the corpus.
"""

import uuid
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import assert_never

from salemdex_retrieval.engine import PreparedStatement, Statement
from salemdex_retrieval.engine.results import Trail
from salemdex_retrieval.engine.stages import (
    Merge,
    Rerank,
    Retrieve,
    Stage,
    Take,
    Union,
    WithQuery,
)
from salemdex_retrieval.evaluation.questions import Question
from salemdex_retrieval.filters import Filter


@dataclass(frozen=True, kw_only=True)
class ReturnedPassage:
    """A passage a statement returned, held by ids, with the trail of how it ranked.

    The engine's `Passage` without its chunks: ids are enough to match judgments or
    read the text from the corpus, and leaving the chunks out keeps text out of the
    run. Its rank is its position in the question's tuple.

    Attributes:
        chunk_id: The ranked chunk's id, as `Chunk.id` gives it.
        window_chunk_ids: The ids of the passage's window chunks, in window order,
            `chunk_id` among them exactly once; only `chunk_id` when the statement has
            no window.
        trail: Every entry the stages added, in order: which source found it at what
            rank, then its place after fusion and after the rerank.
    """

    chunk_id: uuid.UUID
    window_chunk_ids: tuple[uuid.UUID, ...]
    trail: Trail

    def __post_init__(self) -> None:
        """Check the window holds the ranked chunk, and each chunk once.

        Raises:
            ValueError: `window_chunk_ids` holds an id twice or doesn't hold
                `chunk_id`.
        """
        if len(self.window_chunk_ids) != len(set(self.window_chunk_ids)):
            raise ValueError("a passage's window must hold each chunk only once")
        if self.chunk_id not in self.window_chunk_ids:
            raise ValueError("a passage's window must hold its own chunk")


@dataclass(frozen=True, kw_only=True)
class Run:
    """What one statement returned for each question of an evaluation.

    Attributes:
        statement: The statement that ran, naming its stages, roles and depths; it tells
            two runs apart in a comparison.
        passages_by_question: Each question's id, mapped to the passages returned for
            it, best first: one for every candidate the statement found. Read-only.
        evaluator_fingerprint: Names the evaluator whose questions and corpus the run
            used, so scoring or comparing refuses a run from another.

    Example:
        for returned in run.passages_by_question["kt-07"]:
            assessment.judgment_of("kt-07", returned.chunk_id)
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
    """Return what `prepared` returns for each of `questions`, ungraded.

    Each question is asked once, for every candidate the statement can find: the sum of
    its sources' depths. Unanswerable questions are asked like the others; their top
    scores serve abstention. It trusts the evaluator: question ids are unique (a second
    question with an id would replace the first's chunks), and the engine keeps every
    chunk (`AlwaysValid`), so no gate hides one.

    Args:
        prepared: The statement to run, prepared by the engine.
        questions: The questions to ask, in the order the run keeps them.
        fingerprint: The evaluator's fingerprint, recorded on the run.
        where: Which chunks may be found, e.g. `Everything()`, or one asker's access
            filter to evaluate under it.

    Returns:
        The run: the statement, each question's returned chunks, and the fingerprint.

    Raises:
        SchemaMismatchError: `where` uses a field that isn't in the schema of an index
            the statement searches.

    Example:
        run = run_statement(
            engine.prepare(dense_then_rerank),
            questions=questions,
            fingerprint=fingerprint,
            where=Everything(),
        )
    """
    every_candidate = _count_candidates(prepared.statement.stages)
    record: dict[str, tuple[ReturnedPassage, ...]] = {}
    for question in questions:
        search_result = prepared.execute(
            question.text, limit=every_candidate, where=where
        )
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


def _count_candidates(stages: Iterable[Stage]) -> int:
    """Return the most candidates `stages` can find: their scans' depths, summed.

    A union's branches count too, every scan in each.
    """
    count = 0
    for stage in stages:
        match stage:
            case Retrieve(scans=scans):
                # A merge's union can exceed any one depth, never their sum
                count += sum(scan.depth for scan in scans)
            case Merge() | Rerank() | Take() | WithQuery():
                continue
            case Union(branches=branches):
                for branch in branches:
                    count += _count_candidates(branch)
            case _:
                assert_never(stage)

    return count
