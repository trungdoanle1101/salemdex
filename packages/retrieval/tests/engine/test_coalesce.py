"""Tests for `coalesce`: complete statements tried in order, until one finds something.

Building and checking it, then preparing and running it.
"""

import dataclasses
import re

import pytest

import salemdex_retrieval
from salemdex_retrieval.engine.engine import Engine, PreparedCoalescedStatement
from salemdex_retrieval.engine.stages import scan
from salemdex_retrieval.engine.statements import (
    CoalescedStatement,
    Statement,
    coalesce,
    fan_out,
    search,
)
from salemdex_retrieval.engine.validity import AlwaysValid
from salemdex_retrieval.errors import RewriteError, SchemaMismatchError, StatementError
from tests.engine.test_engine import (
    DENSE,
    PUBLIC,
    TITLE,
    A,
    B,
    Chunks,
    Other,
    ScriptedIndex,
    SpyValidity,
    build_engine,
    scripted,
)
from tests.engine.test_rewrites import ScriptedRewriter

NAMED = search("chunks").retrieve(scan("outline_reference", depth=50)).take()
RANKED = search("chunks").retrieve(scan("dense", depth=50)).take(limit=5)
EVERYWHERE = search("archive").retrieve(scan("dense", depth=50)).take(limit=5)


# Building one


def test_coalesce_keeps_its_statements_in_the_order_given() -> None:
    assert coalesce(NAMED, RANKED).statements == (NAMED, RANKED)


def test_coalesce_takes_more_than_two_statements() -> None:
    coalesced = coalesce(NAMED, RANKED, EVERYWHERE)

    assert coalesced.statements == (NAMED, RANKED, EVERYWHERE)


def test_coalesced_statements_may_search_different_indexes() -> None:
    # Nothing is merged, so a fallback to another index is allowed, unlike in a union
    coalesced = coalesce(RANKED, EVERYWHERE)

    assert [statement.index for statement in coalesced.statements] == [
        "chunks",
        "archive",
    ]


def test_coalesced_statements_are_equal_when_their_statements_are() -> None:
    assert coalesce(NAMED, RANKED) == coalesce(NAMED, RANKED)
    assert coalesce(NAMED, RANKED) != coalesce(RANKED, NAMED)


def test_a_coalesce_cannot_be_changed() -> None:
    coalesced = coalesce(NAMED, RANKED)

    with pytest.raises(dataclasses.FrozenInstanceError):
        coalesced.statements = (RANKED, NAMED)  # type: ignore[misc]


def test_coalesce_is_exported_from_the_package() -> None:
    assert salemdex_retrieval.coalesce is coalesce


# Checking it, the same whether `coalesce` or a caller built it


@pytest.mark.parametrize("count", [0, 1])
def test_a_coalesce_needs_at_least_two_statements(count: int) -> None:
    with pytest.raises(ValueError, match=f"at least 2 statements, got {count}"):
        CoalescedStatement(statements=(NAMED, RANKED)[:count])


def test_a_coalesce_built_from_a_list_is_refused() -> None:
    # As config might give it: a frozen statement holding a list could still change
    with pytest.raises(TypeError, match="statements is a list"):
        CoalescedStatement(statements=[NAMED, RANKED])  # type: ignore[arg-type]


def test_a_coalesce_needs_complete_statements_naming_the_one_that_isnt() -> None:
    unfinished = search("chunks").retrieve(scan("dense", depth=50))

    with pytest.raises(TypeError, match=r"statements\[1\].*got Candidates"):
        coalesce(NAMED, unfinished)  # type: ignore[arg-type]


def test_a_fan_out_cant_be_coalesced() -> None:
    # A fan-out wraps a coalesce, not the other way: coalescing fan-outs would fall
    # back for every decomposed query at once
    fanned_out = fan_out(RANKED, query_decomposed_by="subquestions")

    with pytest.raises(TypeError, match="got DecomposedStatement"):
        coalesce(NAMED, fanned_out)  # type: ignore[arg-type]


def test_a_coalesce_cant_be_coalesced_again() -> None:
    # coalesce(a, coalesce(b, c)) finds what coalesce(a, b, c) finds
    with pytest.raises(TypeError, match="got CoalescedStatement"):
        coalesce(NAMED, coalesce(RANKED, EVERYWHERE))  # type: ignore[arg-type]


def test_the_same_statement_twice_is_refused_naming_both_places() -> None:
    # The second would run only after the first found nothing, and find nothing again
    with pytest.raises(StatementError, match=r"statements\[0\] and statements\[2\]"):
        coalesce(NAMED, RANKED, NAMED)


def test_statements_equal_but_built_apart_count_as_the_same() -> None:
    rebuilt = search("chunks").retrieve(scan("outline_reference", depth=50)).take()

    with pytest.raises(StatementError, match="identical"):
        coalesce(NAMED, rebuilt)


def test_statements_differing_only_by_limit_are_not_the_same() -> None:
    cut = search("chunks").retrieve(scan("outline_reference", depth=50)).take(limit=3)

    assert coalesce(NAMED, cut).statements == (NAMED, cut)


# Written out, for a log line


def test_a_coalesce_is_written_as_the_call_that_builds_it() -> None:
    assert str(coalesce(NAMED, RANKED)) == (
        "coalesce("
        "search('chunks').retrieve(scan('outline_reference', depth=50)).take(), "
        "search('chunks').retrieve(scan('dense', depth=50)).take(limit=5))"
    )


def test_a_statement_held_by_hand_is_still_a_statement() -> None:
    # A statement built without the steps is checked when prepared, not here
    by_hand = Statement(index="chunks", stages=RANKED.stages)

    assert coalesce(NAMED, by_hand).statements[1] == RANKED


# Preparing one

BY_TITLE = search("chunks").retrieve(TITLE).take()
BY_DENSE = search("chunks").retrieve(DENSE).take(limit=5)
HYDE_BY_DENSE = (
    search("chunks").with_single_query(rewritten_by="hyde").retrieve(DENSE).take()
)


def test_preparing_a_coalesce_gives_a_prepared_coalesce_holding_it() -> None:
    built = coalesce(BY_TITLE, BY_DENSE)

    prepared = build_engine(scripted()).prepare(built)

    assert isinstance(prepared, PreparedCoalescedStatement)
    assert prepared.statement == built


def test_a_fallback_the_engine_cant_run_is_refused_when_prepared() -> None:
    # Refused at startup, not on the day the first statement first finds nothing
    unregistered = search("archive").retrieve(DENSE).take()

    with pytest.raises(StatementError, match="'archive' was not registered"):
        build_engine(scripted()).prepare(coalesce(BY_TITLE, unregistered))


def test_a_prepared_coalesce_cannot_be_built_but_by_prepare() -> None:
    with pytest.raises(TypeError, match=re.escape("engine.prepare(statement)")):
        PreparedCoalescedStatement()


def test_a_prepared_coalesce_cannot_be_changed() -> None:
    prepared = build_engine(scripted()).prepare(coalesce(BY_TITLE, BY_DENSE))

    # Refused by mypy too: `statement` is a read-only property
    with pytest.raises(AttributeError, match="can't be changed"):
        prepared.statement = coalesce(BY_DENSE, BY_TITLE)  # type: ignore[misc]


# Running one


def test_a_statement_that_finds_something_is_the_last_to_run() -> None:
    index = scripted(title=[A], dense=[B])

    result = (
        build_engine(index)
        .prepare(coalesce(BY_TITLE, BY_DENSE))
        .execute("q", where=PUBLIC)
    )

    [search_result] = result.searches
    assert search_result.statement == BY_TITLE
    assert [passage.retrieved_chunks[0].chunk for passage in result.passages] == [A]
    assert [vector for vector, _, _ in index.searches] == [Chunks.vectors()["title"]]


def test_a_statement_that_finds_nothing_falls_back_to_the_next() -> None:
    result = (
        build_engine(scripted(dense=[B]))
        .prepare(coalesce(BY_TITLE, BY_DENSE))
        .execute("q", where=PUBLIC)
    )

    assert [search.statement for search in result.searches] == [BY_TITLE, BY_DENSE]
    assert [len(search.passages) for search in result.searches] == [0, 1]
    assert [passage.retrieved_chunks[0].chunk for passage in result.passages] == [B]


def test_the_statements_after_the_one_that_finds_something_dont_run() -> None:
    by_title_deeper = search("chunks").retrieve(scan("title", depth=20)).take()

    result = (
        build_engine(scripted(dense=[B]))
        .prepare(coalesce(BY_TITLE, BY_DENSE, by_title_deeper))
        .execute("q", where=PUBLIC)
    )

    assert [search.statement for search in result.searches] == [BY_TITLE, BY_DENSE]


def test_when_every_statement_finds_nothing_every_search_is_listed() -> None:
    result = (
        build_engine(scripted())
        .prepare(coalesce(BY_TITLE, BY_DENSE))
        .execute("q", where=PUBLIC)
    )

    assert [search.statement for search in result.searches] == [BY_TITLE, BY_DENSE]
    assert all(search.passages == () for search in result.searches)
    assert result.passages == ()


def test_found_means_found_after_validity() -> None:
    # The title scan finds A, but A isn't valid: nothing was found, so it falls back
    engine = build_engine(scripted(title=[A], dense=[B]), validity=SpyValidity(A))

    result = engine.prepare(coalesce(BY_TITLE, BY_DENSE)).execute("q", where=PUBLIC)

    assert [search.statement for search in result.searches] == [BY_TITLE, BY_DENSE]
    assert [passage.retrieved_chunks[0].chunk for passage in result.passages] == [B]


def test_every_statement_runs_for_the_same_query_stripped() -> None:
    result = (
        build_engine(scripted())
        .prepare(coalesce(BY_TITLE, BY_DENSE))
        .execute("  q  ", where=PUBLIC)
    )

    assert [search.query for search in result.searches] == ["q", "q"]


def test_a_coalesce_decomposes_nothing() -> None:
    result = (
        build_engine(scripted())
        .prepare(coalesce(BY_TITLE, BY_DENSE))
        .execute("q", where=PUBLIC)
    )

    assert result.failed_decompositions == {}


# Checking the inputs


def test_a_filter_a_later_statement_cant_read_is_refused_before_any_search() -> None:
    # Even though the first statement would find something: the second is checked
    # on every run, not only on the day it first runs
    chunks, other = scripted(title=[A]), ScriptedIndex({}, schema=Other)
    engine = Engine(
        validity=AlwaysValid(),
        indexes={"chunks": chunks, "other": other},
        rerankers={},
    )
    prepared = engine.prepare(
        coalesce(BY_TITLE, search("other").retrieve(DENSE).take())
    )

    with pytest.raises(SchemaMismatchError, match="not in schema Other"):
        prepared.execute("q", where=PUBLIC)
    assert chunks.searches == []
    assert other.searches == []


def test_an_empty_query_is_refused_before_any_search() -> None:
    index = scripted(title=[A])
    prepared = build_engine(index).prepare(coalesce(BY_TITLE, BY_DENSE))

    with pytest.raises(ValueError, match="query"):
        prepared.execute("   ", where=PUBLIC)
    assert index.searches == []


# Rewrites


def rewriting(index: ScriptedIndex, hyde: ScriptedRewriter) -> Engine:
    """Return an engine registering `index` as "chunks" and `hyde` as "hyde"."""
    return Engine(
        validity=AlwaysValid(),
        indexes={"chunks": index},
        rerankers={},
        query_rewriters={"hyde": hyde},
    )


def test_a_fallbacks_rewriter_isnt_called_when_an_earlier_statement_finds() -> None:
    hyde = ScriptedRewriter()

    with rewriting(scripted(title=[A], dense=[B]), hyde) as engine:
        engine.prepare(coalesce(BY_TITLE, HYDE_BY_DENSE)).execute("q", where=PUBLIC)

    assert hyde.queries == []


def test_a_fallbacks_rewriter_is_called_when_it_runs() -> None:
    hyde = ScriptedRewriter()

    with rewriting(scripted(dense=[B]), hyde) as engine:
        result = engine.prepare(coalesce(BY_TITLE, HYDE_BY_DENSE)).execute(
            "q", where=PUBLIC
        )

    assert hyde.queries == ["q"]
    assert [passage.retrieved_chunks[0].chunk for passage in result.passages] == [B]


def test_a_statement_whose_rewrite_failed_falls_back_to_the_next() -> None:
    hyde = ScriptedRewriter(error=RewriteError("down"))

    with rewriting(scripted(title=[A], dense=[B]), hyde) as engine:
        result = engine.prepare(coalesce(HYDE_BY_DENSE, BY_TITLE)).execute(
            "q", where=PUBLIC
        )

    first, second = result.searches
    assert first.failed_rewrites == {"hyde": "error"}
    assert first.passages == ()
    assert [passage.retrieved_chunks[0].chunk for passage in second.passages] == [A]
