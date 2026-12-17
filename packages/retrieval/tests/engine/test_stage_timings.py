"""Stage timings: which stages a result times, the branch each ran in, and how long."""

import time
import uuid
from collections.abc import Sequence

import pytest

import salemdex_retrieval.engine
from salemdex_retrieval.chunks import Chunk
from salemdex_retrieval.engine.engine import Engine
from salemdex_retrieval.engine.results import SearchResult
from salemdex_retrieval.engine.stages import (
    Merge,
    Rerank,
    Retrieve,
    Rrf,
    Stage,
    Take,
)
from salemdex_retrieval.engine.statements import Statement, fan_out, search, union
from tests.engine.test_engine import DENSE, PUBLIC, TITLE, A, B, scripted
from tests.engine.test_rewrites import ScriptedRewriter

# Whole numbers, whose sums are exact, and no two stages alike
RERANK_SECONDS = 5.0
VALIDITY_SECONDS = 1.0

chunks = search("chunks")
MERGE = Merge(fusion=Rrf())
RERANK = Rerank(reranker="slow")


class Clock:
    """A clock that moves only when told to, in place of `time.perf_counter`."""

    def __init__(self) -> None:
        self.now = 0.0

    def read(self) -> float:
        return self.now


class SlowReranker:
    """A reranker taking `RERANK_SECONDS` on `clock` for every call."""

    def __init__(self, clock: Clock) -> None:
        self._clock = clock

    def score(self, query: str, texts: Sequence[str]) -> Sequence[float]:
        self._clock.now += RERANK_SECONDS
        return [0.0 for _ in texts]


class SlowValidity:
    """A validity check keeping every chunk, taking `VALIDITY_SECONDS` on `clock`.

    The engine checks validity once in each retrieve and once in the take.
    """

    def __init__(self, clock: Clock) -> None:
        self._clock = clock

    def valid_ids(self, chunks: Sequence[Chunk]) -> set[uuid.UUID]:
        self._clock.now += VALIDITY_SECONDS
        return {chunk.id for chunk in chunks}


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> Clock:
    """Return the clock the engine reads for the length of the test."""
    clock = Clock()
    monkeypatch.setattr(time, "perf_counter", clock.read)
    return clock


def slow_engine(clock: Clock, *, rewriter: ScriptedRewriter | None = None) -> Engine:
    """Return an engine whose reranker and validity check take time on `clock`.

    `rewriter`, if given, is registered as "rewriter".
    """
    return Engine(
        validity=SlowValidity(clock),
        indexes={"chunks": scripted(dense=[A, B], title=[B])},
        rerankers={"slow": SlowReranker(clock)},
        query_rewriters={"rewriter": rewriter} if rewriter is not None else {},
    )


def run(statement: Statement, *, engine: Engine) -> SearchResult:
    """Prepare `statement` on `engine`, run it once, and return its one search."""
    [search_result] = (
        engine.prepare(statement).execute("q", limit=5, where=PUBLIC).searches
    )
    return search_result


def places(result: SearchResult) -> list[tuple[tuple[int, ...], Stage]]:
    """Return the branch and stage of each timing, in order."""
    return [(timing.branch, timing.stage) for timing in result.stage_timings]


def test_every_stage_is_timed_in_the_order_it_ran_the_take_included(
    clock: Clock,
) -> None:
    statement = chunks.retrieve(DENSE, TITLE).merge(Rrf()).rerank("slow").take()

    result = run(statement, engine=slow_engine(clock))

    assert places(result) == [
        ((), Retrieve(scans=(DENSE, TITLE))),
        ((), MERGE),
        ((), RERANK),
        ((), Take()),
    ]


def test_each_stages_seconds_are_the_time_it_took_itself(clock: Clock) -> None:
    statement = chunks.retrieve(DENSE, TITLE).merge(Rrf()).rerank("slow").take()

    result = run(statement, engine=slow_engine(clock))

    assert [timing.seconds for timing in result.stage_timings] == [
        VALIDITY_SECONDS,
        0.0,
        RERANK_SECONDS,
        VALIDITY_SECONDS,
    ]


def test_a_unions_stages_name_their_branch_and_the_union_itself_isnt_timed(
    clock: Clock,
) -> None:
    statement = (
        union(
            chunks.retrieve(DENSE).rerank("slow"),
            chunks.retrieve(TITLE).rerank("slow"),
        )
        .merge(Rrf())
        .take()
    )

    result = run(statement, engine=slow_engine(clock))

    assert places(result) == [
        ((0,), Retrieve(scans=(DENSE,))),
        ((0,), RERANK),
        ((1,), Retrieve(scans=(TITLE,))),
        ((1,), RERANK),
        ((), MERGE),
        ((), Take()),
    ]


def test_a_union_inside_a_union_adds_its_branch_to_the_outer_ones(
    clock: Clock,
) -> None:
    inner = (
        union(chunks.retrieve(DENSE), chunks.retrieve(TITLE))
        .merge(Rrf())
        .rerank("slow")
    )
    statement = union(inner, chunks.retrieve(TITLE)).merge(Rrf()).take()

    result = run(statement, engine=slow_engine(clock))

    assert places(result) == [
        ((0, 0), Retrieve(scans=(DENSE,))),
        ((0, 1), Retrieve(scans=(TITLE,))),
        ((0,), MERGE),
        ((0,), RERANK),
        ((1,), Retrieve(scans=(TITLE,))),
        ((), MERGE),
        ((), Take()),
    ]


def test_the_timings_of_nested_unions_add_up_to_the_time_the_search_took(
    clock: Clock,
) -> None:
    # Timing a union as well as its branches would count every branch twice
    inner = (
        union(chunks.retrieve(DENSE), chunks.retrieve(TITLE))
        .merge(Rrf())
        .rerank("slow")
    )
    statement = union(inner, chunks.retrieve(TITLE)).merge(Rrf()).take()

    result = run(statement, engine=slow_engine(clock))

    assert sum(timing.seconds for timing in result.stage_timings) == clock.now


def test_each_run_of_a_prepared_statement_has_its_own_timings(clock: Clock) -> None:
    # The server shares one prepared statement between requests
    prepared = slow_engine(clock).prepare(chunks.retrieve(DENSE).take())

    [first] = prepared.execute("q", limit=5, where=PUBLIC).searches
    [second] = prepared.execute("q", limit=5, where=PUBLIC).searches

    assert len(first.stage_timings) == len(second.stage_timings) == 2


def test_two_results_that_differ_only_in_their_times_are_equal(clock: Clock) -> None:
    statement = chunks.retrieve(DENSE).rerank("slow").take()
    slow = run(statement, engine=slow_engine(clock))
    # A clock the engine doesn't read: every stage takes 0 seconds
    fast = run(statement, engine=slow_engine(Clock()))

    assert [t.seconds for t in slow.stage_timings] != [
        t.seconds for t in fast.stage_timings
    ]
    assert slow == fast


@pytest.mark.parametrize(
    "statement",
    [
        pytest.param(
            chunks.with_single_query(rewritten_by="rewriter").retrieve(DENSE).take(),
            id="a single query",
        ),
        pytest.param(
            chunks.with_multi_query(rewritten_by="rewriter")
            .retrieve(DENSE)
            .merge(Rrf())
            .take(),
            id="several queries",
        ),
    ],
)
def test_searching_with_a_rewrite_adds_no_timing_of_its_own(
    clock: Clock, statement: Statement
) -> None:
    # The rewriter runs before the stages: a time here would make it look free
    with slow_engine(clock, rewriter=ScriptedRewriter()) as engine:
        result = run(statement, engine=engine)

    assert result.stage_timings[0].stage == Retrieve(scans=(DENSE,))


def test_each_decomposed_query_has_the_timings_of_its_own_run(clock: Clock) -> None:
    splitter = ScriptedRewriter(("first", "second"))
    statement = chunks.retrieve(DENSE).take()

    with slow_engine(clock, rewriter=splitter) as engine:
        result = engine.prepare(
            fan_out(statement, query_decomposed_by="rewriter")
        ).execute("q", limit=5, where=PUBLIC)

    assert [places(query.result) for query in result.decomposed_queries] == [
        [((), Retrieve(scans=(DENSE,))), ((), Take())],
        [((), Retrieve(scans=(DENSE,))), ((), Take())],
    ]


def test_callers_can_import_the_type_of_a_timing() -> None:
    assert "StageTiming" in salemdex_retrieval.engine.__all__
