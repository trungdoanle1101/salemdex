"""Rewrites at once: a search's rewrites run together in the engine's call pool, wait
until one deadline, and are refused when every slot is taken."""

import math
import threading
from collections.abc import Iterator, Sequence

import pytest

from salemdex_retrieval.engine.results import AsAsked, Found, QueryLabel, SearchResult
from salemdex_retrieval.engine.stages import Rrf
from salemdex_retrieval.engine.statements import union
from tests.engine.test_engine import DENSE, PUBLIC
from tests.engine.test_rewrites import (
    ASKED_BRANCH,
    CLARIFIED,
    HYDE_BRANCH,
    HYDE_TEXT,
    QUERY,
    REWORDED_BRANCH,
    REWORDINGS,
    ScriptedRewriter,
    chunks,
    rewriting_engine,
)

# Long enough for a slow machine: a test that waits this long has already failed
WAIT_SECONDS = 5.0
# Short, so the tests that reach it stay fast
DEADLINE_SECONDS = 0.05


class BarrierRewriter:
    """A rewriter of both kinds, giving its texts only once every rewriter sharing its
    barrier is waiting.

    Run one after another, the first would wait alone until the barrier breaks.
    """

    def __init__(self, barrier: threading.Barrier) -> None:
        self.barrier = barrier

    def rewrite(self, query: str) -> str:
        self.barrier.wait()
        return HYDE_TEXT

    def rewrite_into_queries(self, query: str) -> Sequence[str]:
        self.barrier.wait()
        return REWORDINGS


class HangingRewriter:
    """A rewriter of both kinds that gives its texts only once released, as a hung
    model would, recording each query it reads."""

    def __init__(self) -> None:
        self.released = threading.Event()
        self.queries: list[str] = []

    def rewrite(self, query: str) -> str:
        self.queries.append(query)
        self.released.wait(WAIT_SECONDS)
        return HYDE_TEXT

    def rewrite_into_queries(self, query: str) -> Sequence[str]:
        self.queries.append(query)
        self.released.wait(WAIT_SECONDS)
        return REWORDINGS


@pytest.fixture
def hanging() -> Iterator[HangingRewriter]:
    rewriter = HangingRewriter()
    yield rewriter
    # Ends the call a search left running, so no thread outlives the test
    rewriter.released.set()


def found_queries(result: SearchResult) -> set[QueryLabel]:
    """Return the query labels of every `Found` entry on `result`'s passages."""
    return {
        entry.query
        for passage in result.passages
        for entry in passage.trail
        if isinstance(entry, Found)
    }


# Running together


def test_the_rewrites_of_a_search_run_at_once_whatever_their_kind() -> None:
    barrier = threading.Barrier(2, timeout=WAIT_SECONDS)
    rewriter = BarrierRewriter(barrier)
    engine = rewriting_engine(
        query_rewriters={"hyde": rewriter},
        multi_query_rewriters={"rewordings": rewriter},
    )
    statement = union(HYDE_BRANCH, REWORDED_BRANCH).merge(Rrf()).take()

    result = engine.prepare(statement).execute(QUERY, limit=5, where=PUBLIC)

    assert result.rewrites == {"hyde": HYDE_TEXT}
    assert result.multi_rewrites == {"rewordings": REWORDINGS}
    assert result.failed_rewrites == {}


# The deadline


def test_a_rewrite_past_the_deadline_fails_as_late_and_the_query_as_asked_searches(
    hanging: HangingRewriter,
) -> None:
    engine = rewriting_engine(
        query_rewriters={"hyde": hanging}, rewrite_timeout_seconds=DEADLINE_SECONDS
    )
    statement = union(ASKED_BRANCH, HYDE_BRANCH).merge(Rrf()).take()

    result = engine.prepare(statement).execute(QUERY, limit=5, where=PUBLIC)

    assert result.failed_rewrites == {"hyde": "late"}
    assert result.rewrites == {}
    assert found_queries(result) == {AsAsked()}


def test_a_multi_query_rewrite_past_the_deadline_fails_as_late(
    hanging: HangingRewriter,
) -> None:
    engine = rewriting_engine(
        query_rewriters={},
        multi_query_rewriters={"rewordings": hanging},
        rewrite_timeout_seconds=DEADLINE_SECONDS,
    )
    statement = union(ASKED_BRANCH, REWORDED_BRANCH).merge(Rrf()).take()

    result = engine.prepare(statement).execute(QUERY, limit=5, where=PUBLIC)

    assert result.failed_rewrites == {"rewordings": "late"}
    assert result.multi_rewrites == {}
    assert found_queries(result) == {AsAsked()}


def test_a_late_rewrite_doesnt_stop_the_others_of_its_search(
    hanging: HangingRewriter,
) -> None:
    engine = rewriting_engine(
        query_rewriters={"hyde": hanging, "clarify": ScriptedRewriter(CLARIFIED)},
        rewrite_timeout_seconds=DEADLINE_SECONDS,
    )
    clarified = chunks.with_query(rewritten_by="clarify").retrieve(DENSE)
    statement = union(HYDE_BRANCH, clarified).merge(Rrf()).take()

    result = engine.prepare(statement).execute(QUERY, limit=5, where=PUBLIC)

    assert result.failed_rewrites == {"hyde": "late"}
    assert result.rewrites == {"clarify": CLARIFIED}


# Slots


def test_a_rewrite_finding_every_slot_taken_is_refused_without_running(
    hanging: HangingRewriter,
) -> None:
    clarify = ScriptedRewriter(CLARIFIED)
    engine = rewriting_engine(
        query_rewriters={"hyde": hanging, "clarify": clarify},
        rewrite_timeout_seconds=DEADLINE_SECONDS,
        max_concurrent_rewrites=1,
    )
    clarified = chunks.with_query(rewritten_by="clarify").retrieve(DENSE)
    # The first search's late rewrite keeps the only slot until it ends
    engine.prepare(HYDE_BRANCH.take()).execute(QUERY, limit=5, where=PUBLIC)

    result = engine.prepare(union(ASKED_BRANCH, clarified).merge(Rrf()).take()).execute(
        QUERY, limit=5, where=PUBLIC
    )

    assert result.failed_rewrites == {"clarify": "refused"}
    assert clarify.queries == []
    assert found_queries(result) == {AsAsked()}


# Closing the engine


def test_a_closed_engine_refuses_to_run_a_rewrite() -> None:
    engine = rewriting_engine(query_rewriters={"hyde": ScriptedRewriter()})
    prepared = engine.prepare(HYDE_BRANCH.take())

    engine.close()

    with pytest.raises(RuntimeError, match="closed"):
        prepared.execute(QUERY, limit=5, where=PUBLIC)


def test_an_engine_closes_when_its_with_block_ends() -> None:
    with rewriting_engine(query_rewriters={"hyde": ScriptedRewriter()}) as engine:
        prepared = engine.prepare(HYDE_BRANCH.take())
        result = prepared.execute(QUERY, limit=5, where=PUBLIC)
        assert result.rewrites == {"hyde": HYDE_TEXT}

    with pytest.raises(RuntimeError, match="closed"):
        prepared.execute(QUERY, limit=5, where=PUBLIC)


def test_an_error_inside_an_engines_with_block_passes_through() -> None:
    with (
        pytest.raises(KeyError, match="bug"),
        rewriting_engine(query_rewriters={}),
    ):
        raise KeyError("bug")


# The engine's settings


def test_the_engine_takes_a_rewrite_timeout_in_whole_seconds() -> None:
    engine = rewriting_engine(
        query_rewriters={"hyde": ScriptedRewriter()}, rewrite_timeout_seconds=2
    )

    result = engine.prepare(HYDE_BRANCH.take()).execute(QUERY, limit=5, where=PUBLIC)

    assert result.rewrites == {"hyde": HYDE_TEXT}


@pytest.mark.parametrize(
    ("timeout", "error"),
    [
        pytest.param(0.0, ValueError, id="zero"),
        pytest.param(-1.0, ValueError, id="negative"),
        pytest.param(math.nan, ValueError, id="NaN"),
        pytest.param(math.inf, ValueError, id="infinite"),
        pytest.param("2", TypeError, id="a str"),
        pytest.param(True, TypeError, id="a bool"),
    ],
)
def test_the_engine_refuses_a_rewrite_timeout_that_isnt_a_positive_finite_number(
    timeout: object, error: type[Exception]
) -> None:
    with pytest.raises(error, match="rewrite_timeout_seconds"):
        rewriting_engine(
            query_rewriters={},
            rewrite_timeout_seconds=timeout,  # type: ignore[arg-type]
        )


@pytest.mark.parametrize("slots", [0, -1, True, 2.0])
def test_the_engine_refuses_a_rewrite_slot_count_that_isnt_a_positive_int(
    slots: object,
) -> None:
    with pytest.raises(ValueError, match="max_concurrent_rewrites"):
        rewriting_engine(
            query_rewriters={},
            max_concurrent_rewrites=slots,  # type: ignore[arg-type]
        )
