"""Fan-out: `fan_out` runs a statement once for each query a rewriter decomposes the
query into, labels each run's trail with its decomposed query, and falls back to the
query as asked when the decomposition fails. A fanned-out coalesce falls back for each
decomposed query on its own."""

import time
from collections.abc import Iterator, Sequence

import pytest

from salemdex_retrieval.engine.engine import Engine, PreparedDecomposedStatement
from salemdex_retrieval.engine.results import (
    AsAsked,
    Decomposed,
    ExecutionResult,
    Found,
    QueryLabel,
    Reranked,
    Rewritten,
    SearchResult,
)
from salemdex_retrieval.engine.stages import Retrieve, Rrf, Take, scan
from salemdex_retrieval.engine.statements import (
    DecomposedStatement,
    Statement,
    coalesce,
    fan_out,
    search,
    union,
)
from salemdex_retrieval.engine.validity import AlwaysValid
from salemdex_retrieval.errors import (
    RewriteError,
    SchemaMismatchError,
    StatementError,
)
from salemdex_retrieval.filters import Everything
from salemdex_retrieval.index import InMemoryIndex
from tests.engine.test_engine import DENSE, PUBLIC, Other, SpyEmbedder
from tests.engine.test_lookup import (
    EMBEDDER,
    LEAVE,
    LEAVE_MORE,
    LOOKUP,
    Rules,
    stored_index,
)
from tests.engine.test_lookup import Other as NoGroup
from tests.engine.test_rewrites import (
    ASKED_BRANCH,
    HYDE_BRANCH,
    HYDE_TEXT,
    QUERY,
    QuerySpyReranker,
    ScriptedRewriter,
    rewriting_engine,
)
from tests.engine.test_rewrites_at_once import (
    DEADLINE_SECONDS,
    HangingRewriter,
)

FIRST = "thủ tục cấp lại giấy phép kinh doanh"
SECOND = "lệ phí cấp lại giấy phép kinh doanh"


@pytest.fixture
def hanging() -> Iterator[HangingRewriter]:
    rewriter = HangingRewriter()
    yield rewriter
    # Ends the call a search left running, so no thread outlives the test
    rewriter.released.set()


def decomposer(
    texts: object = (FIRST, SECOND), *, max_queries: int = 5
) -> ScriptedRewriter:
    """Return a rewriter splitting any query into `texts`."""
    return ScriptedRewriter(texts, max_queries=max_queries)


class EchoRewriter:
    """A rewriter giving one text naming the query it read."""

    max_queries = 5

    def rewrite(self, query: str) -> Sequence[str]:
        return [f"{query} (hyde)"]


class SlowRewriter:
    """A rewriter giving one text after `seconds`, as a slow model would."""

    max_queries = 5

    def __init__(self, seconds: float) -> None:
        self.seconds = seconds

    def rewrite(self, query: str) -> Sequence[str]:
        time.sleep(self.seconds)
        return [HYDE_TEXT]


def found_labels(result: SearchResult) -> set[QueryLabel]:
    """Return the query labels of every `Found` entry on `result`'s passages."""
    return {
        entry.query
        for passage in result.passages
        for entry in passage.retrieved_chunks[0].trail
        if isinstance(entry, Found)
    }


def reranked_labels(result: SearchResult) -> set[QueryLabel]:
    """Return the query labels of every `Reranked` entry on `result`'s passages."""
    return {
        entry.query
        for passage in result.passages
        for entry in passage.retrieved_chunks[0].trail
        if isinstance(entry, Reranked)
    }


def queries(result: ExecutionResult) -> list[str]:
    """Return the text each search ran for, in order."""
    return [search_result.query for search_result in result.searches]


# Building a fan-out


def test_fan_out_wraps_a_complete_statement_with_its_decomposer() -> None:
    statement = fan_out(ASKED_BRANCH.take(), query_decomposed_by="subquestions")

    assert statement == DecomposedStatement(
        statement=ASKED_BRANCH.take(), query_decomposed_by="subquestions"
    )


def test_a_decomposers_name_is_stripped() -> None:
    statement = fan_out(ASKED_BRANCH.take(), query_decomposed_by=" subquestions ")

    assert statement.query_decomposed_by == "subquestions"


@pytest.mark.parametrize("name", ["", "   "])
def test_a_fan_out_needs_a_decomposers_name(name: str) -> None:
    with pytest.raises(ValueError, match="query_decomposed_by"):
        fan_out(ASKED_BRANCH.take(), query_decomposed_by=name)


def test_a_fan_out_needs_a_complete_statement() -> None:
    with pytest.raises(
        TypeError, match="a Statement or a CoalescedStatement, got Candidates"
    ):
        fan_out(ASKED_BRANCH, query_decomposed_by="subquestions")  # type: ignore[arg-type]


def test_a_fan_out_cant_be_fanned_out_again() -> None:
    inner = fan_out(ASKED_BRANCH.take(), query_decomposed_by="subquestions")

    with pytest.raises(TypeError, match="got DecomposedStatement"):
        fan_out(inner, query_decomposed_by="subquestions")  # type: ignore[arg-type]


def test_a_fan_out_built_by_hand_is_checked_as_fan_outs_is() -> None:
    with pytest.raises(ValueError, match="query_decomposed_by"):
        DecomposedStatement(statement=ASKED_BRANCH.take(), query_decomposed_by=" ")


def test_a_fan_out_is_written_as_the_call_that_builds_it() -> None:
    statement = fan_out(
        union(ASKED_BRANCH, HYDE_BRANCH).merge(Rrf()).take(),
        query_decomposed_by="subquestions",
    )

    assert str(statement) == (
        "fan_out(union(search('chunks').retrieve(scan('dense', depth=10)), "
        "search('chunks').with_single_query(rewritten_by='hyde')"
        ".retrieve(scan('dense', depth=10))).merge(Rrf(k=60)).take(), "
        "query_decomposed_by='subquestions')"
    )


# Preparing a fan-out


def test_a_decomposer_the_engine_didnt_register_is_refused_when_prepared() -> None:
    engine = rewriting_engine(query_rewriters={"hyde": ScriptedRewriter()})
    statement = fan_out(ASKED_BRANCH.take(), query_decomposed_by="subquestions")

    with pytest.raises(StatementError, match="'subquestions'.*registered: 'hyde'"):
        engine.prepare(statement)


def test_the_statement_a_fan_out_wraps_is_checked_when_prepared() -> None:
    engine = rewriting_engine(query_rewriters={"subquestions": decomposer()})
    statement = fan_out(HYDE_BRANCH.take(), query_decomposed_by="subquestions")

    with pytest.raises(StatementError, match="'hyde'"):
        engine.prepare(statement)


def test_a_prepared_fan_out_holds_the_fan_out_with_its_statement_replayed() -> None:
    engine = rewriting_engine(query_rewriters={"subquestions": decomposer()})
    by_hand = Statement(index="chunks", stages=(Retrieve(scans=(DENSE,)), Take()))

    prepared = engine.prepare(fan_out(by_hand, query_decomposed_by="subquestions"))

    assert isinstance(prepared, PreparedDecomposedStatement)
    assert prepared.statement == fan_out(
        ASKED_BRANCH.take(), query_decomposed_by="subquestions"
    )


def test_a_prepared_fan_out_can_only_be_built_by_the_engine() -> None:
    with pytest.raises(TypeError, match=r"engine\.prepare"):
        PreparedDecomposedStatement()


def test_a_prepared_fan_out_cannot_be_changed() -> None:
    engine = rewriting_engine(query_rewriters={"subquestions": decomposer()})
    prepared = engine.prepare(
        fan_out(ASKED_BRANCH.take(), query_decomposed_by="subquestions")
    )

    with pytest.raises(AttributeError, match="can't be changed"):
        prepared.statement = prepared.statement  # type: ignore[misc]


# Running a fan-out


def test_each_decomposed_querys_search_names_the_statement_fan_out_wraps() -> None:
    engine = rewriting_engine(query_rewriters={"subquestions": decomposer()})
    each = ASKED_BRANCH.take()

    result = engine.prepare(fan_out(each, query_decomposed_by="subquestions")).execute(
        QUERY, where=PUBLIC
    )

    # The option each ran, never the fan-out around it: `query` says which part
    assert [search_result.statement for search_result in result.searches] == [
        each,
        each,
    ]


def test_the_statement_runs_once_for_each_decomposed_query_in_the_decomposers_order() -> (
    None
):
    splitter = decomposer()
    embedder = SpyEmbedder()
    engine = rewriting_engine(
        query_rewriters={"subquestions": splitter}, embedder=embedder
    )
    statement = fan_out(ASKED_BRANCH.take(), query_decomposed_by="subquestions")

    result = engine.prepare(statement).execute(QUERY, where=PUBLIC)

    assert splitter.queries == [QUERY]
    assert embedder.calls == [("queries", [FIRST]), ("queries", [SECOND])]
    assert queries(result) == [FIRST, SECOND]
    assert result.failed_decompositions == {}


def test_what_each_decomposed_query_found_is_labelled_with_its_place() -> None:
    engine = rewriting_engine(query_rewriters={"subquestions": decomposer()})
    statement = fan_out(ASKED_BRANCH.take(), query_decomposed_by="subquestions")

    result = engine.prepare(statement).execute(QUERY, where=PUBLIC)

    first, second = result.searches
    assert found_labels(first) == {Decomposed(rewriter="subquestions", position=0)}
    assert found_labels(second) == {Decomposed(rewriter="subquestions", position=1)}


def test_a_rewrite_under_a_fan_out_reads_each_decomposed_query_and_names_it() -> None:
    hyde = ScriptedRewriter()
    engine = rewriting_engine(
        query_rewriters={"subquestions": decomposer(), "hyde": hyde}
    )
    statement = fan_out(HYDE_BRANCH.take(), query_decomposed_by="subquestions")

    result = engine.prepare(statement).execute(QUERY, where=PUBLIC)

    # The rewrites run at once, on threads, so they may start in either order
    assert sorted(hyde.queries) == sorted([FIRST, SECOND])
    for position, search_result in enumerate(result.searches):
        assert found_labels(search_result) == {
            Rewritten(
                rewriter="hyde",
                position=0,
                original=Decomposed(rewriter="subquestions", position=position),
            )
        }
        assert search_result.rewrites == {"hyde": (HYDE_TEXT,)}


def test_a_rerank_under_a_fan_out_judges_against_each_decomposed_query() -> None:
    reranker = QuerySpyReranker()
    engine = rewriting_engine(
        query_rewriters={"subquestions": decomposer()}, reranker=reranker
    )
    statement = fan_out(
        ASKED_BRANCH.rerank("spy").take(), query_decomposed_by="subquestions"
    )

    result = engine.prepare(statement).execute(QUERY, where=PUBLIC)

    assert reranker.queries == [FIRST, SECOND]
    first, second = result.searches
    assert reranked_labels(first) == {Decomposed(rewriter="subquestions", position=0)}
    assert reranked_labels(second) == {Decomposed(rewriter="subquestions", position=1)}


def test_a_rerank_whose_rewrite_failed_judges_against_the_decomposed_query() -> None:
    reranker = QuerySpyReranker()
    engine = rewriting_engine(
        query_rewriters={
            "subquestions": decomposer((FIRST,)),
            "hyde": ScriptedRewriter(error=RewriteError("no reply")),
        },
        reranker=reranker,
    )
    per_query = ASKED_BRANCH.rerank("spy", query_rewritten_by="hyde").take()
    statement = fan_out(per_query, query_decomposed_by="subquestions")

    result = engine.prepare(statement).execute(QUERY, where=PUBLIC)

    assert reranker.queries == [FIRST]
    [only] = result.searches
    assert reranked_labels(only) == {Decomposed(rewriter="subquestions", position=0)}


def test_a_decomposed_querys_failed_rewrite_stays_on_its_own_result() -> None:
    engine = rewriting_engine(
        query_rewriters={
            "subquestions": decomposer(),
            "hyde": ScriptedRewriter(error=RewriteError("no reply")),
        }
    )
    per_query = union(ASKED_BRANCH, HYDE_BRANCH).merge(Rrf()).take()
    statement = fan_out(per_query, query_decomposed_by="subquestions")

    result = engine.prepare(statement).execute(QUERY, where=PUBLIC)

    assert result.failed_decompositions == {}
    for search_result in result.searches:
        assert search_result.failed_rewrites == {"hyde": "error"}


def test_each_decomposed_query_waits_for_its_own_rewrites_the_whole_timeout() -> None:
    # Together the two rewrites take longer than the timeout, each alone doesn't: a
    # wait shared by the decomposed queries would leave the second one late
    engine = rewriting_engine(
        query_rewriters={"subquestions": decomposer(), "hyde": SlowRewriter(0.3)},
        rewrite_timeout_seconds=0.5,
    )
    statement = fan_out(HYDE_BRANCH.take(), query_decomposed_by="subquestions")

    result = engine.prepare(statement).execute(QUERY, where=PUBLIC)

    for search_result in result.searches:
        assert search_result.failed_rewrites == {}
        assert search_result.rewrites == {"hyde": (HYDE_TEXT,)}


def test_each_decomposed_query_holds_the_rewrites_of_its_own_text() -> None:
    engine = rewriting_engine(
        query_rewriters={"subquestions": decomposer(), "hyde": EchoRewriter()}
    )
    statement = fan_out(HYDE_BRANCH.take(), query_decomposed_by="subquestions")

    result = engine.prepare(statement).execute(QUERY, where=PUBLIC)

    assert [search_result.rewrites for search_result in result.searches] == [
        {"hyde": (f"{FIRST} (hyde)",)},
        {"hyde": (f"{SECOND} (hyde)",)},
    ]


def test_the_decomposers_texts_are_cut_to_its_max_queries() -> None:
    engine = rewriting_engine(
        query_rewriters={
            "subquestions": decomposer((FIRST, SECOND, "third"), max_queries=2)
        }
    )
    statement = fan_out(ASKED_BRANCH.take(), query_decomposed_by="subquestions")

    result = engine.prepare(statement).execute(QUERY, where=PUBLIC)

    assert queries(result) == [FIRST, SECOND]


def test_a_decomposition_giving_one_text_runs_it_and_reports_no_failure() -> None:
    engine = rewriting_engine(query_rewriters={"subquestions": decomposer((FIRST,))})
    statement = fan_out(ASKED_BRANCH.take(), query_decomposed_by="subquestions")

    result = engine.prepare(statement).execute(QUERY, where=PUBLIC)

    assert queries(result) == [FIRST]
    assert result.failed_decompositions == {}


def test_the_limit_applies_to_each_decomposed_query() -> None:
    engine = rewriting_engine(query_rewriters={"subquestions": decomposer()})
    statement = fan_out(ASKED_BRANCH.take(limit=1), query_decomposed_by="subquestions")

    result = engine.prepare(statement).execute(QUERY, where=PUBLIC)

    assert [len(search_result.passages) for search_result in result.searches] == [1, 1]


# A decomposition that fails


@pytest.mark.parametrize(
    "splitter",
    [
        pytest.param(ScriptedRewriter(error=RewriteError("no reply")), id="raised"),
        pytest.param(ScriptedRewriter(["  ", ""]), id="no text left"),
    ],
)
def test_a_failed_decomposition_runs_the_statement_once_on_the_query_as_asked(
    splitter: ScriptedRewriter,
) -> None:
    embedder = SpyEmbedder()
    engine = rewriting_engine(
        query_rewriters={"subquestions": splitter}, embedder=embedder
    )
    statement = fan_out(ASKED_BRANCH.take(), query_decomposed_by="subquestions")

    result = engine.prepare(statement).execute(QUERY, where=PUBLIC)

    assert result.failed_decompositions == {"subquestions": "error"}
    assert queries(result) == [QUERY]
    assert embedder.calls == [("queries", [QUERY])]
    [only] = result.searches
    assert found_labels(only) == {AsAsked()}


def test_a_decomposition_past_the_deadline_fails_as_late(
    hanging: HangingRewriter,
) -> None:
    engine = rewriting_engine(
        query_rewriters={"subquestions": hanging},
        rewrite_timeout_seconds=DEADLINE_SECONDS,
    )
    statement = fan_out(ASKED_BRANCH.take(), query_decomposed_by="subquestions")

    result = engine.prepare(statement).execute(QUERY, where=PUBLIC)

    assert result.failed_decompositions == {"subquestions": "late"}
    assert queries(result) == [QUERY]


def test_a_late_decompositions_fallback_still_waits_for_its_own_rewrites(
    hanging: HangingRewriter,
) -> None:
    hyde = ScriptedRewriter()
    engine = rewriting_engine(
        query_rewriters={"subquestions": hanging, "hyde": hyde},
        rewrite_timeout_seconds=DEADLINE_SECONDS,
    )
    per_query = union(ASKED_BRANCH, HYDE_BRANCH).merge(Rrf()).take()
    statement = fan_out(per_query, query_decomposed_by="subquestions")

    result = engine.prepare(statement).execute(QUERY, where=PUBLIC)

    # The decomposition used its whole wait; the query as asked gets a wait of its own
    assert result.failed_decompositions == {"subquestions": "late"}
    assert hyde.queries == [QUERY]
    [only] = result.searches
    assert only.failed_rewrites == {}
    assert only.rewrites == {"hyde": (HYDE_TEXT,)}
    assert AsAsked() in found_labels(only)


def test_a_decomposition_finding_every_slot_taken_is_refused(
    hanging: HangingRewriter,
) -> None:
    splitter = decomposer()
    engine = rewriting_engine(
        query_rewriters={"subquestions": splitter, "hyde": hanging},
        rewrite_timeout_seconds=DEADLINE_SECONDS,
        max_concurrent_rewrites=1,
    )
    # The first search's late rewrite keeps the only slot until it ends
    engine.prepare(HYDE_BRANCH.take()).execute(QUERY, where=PUBLIC)
    statement = fan_out(ASKED_BRANCH.take(), query_decomposed_by="subquestions")

    result = engine.prepare(statement).execute(QUERY, where=PUBLIC)

    assert result.failed_decompositions == {"subquestions": "refused"}
    assert splitter.queries == []
    assert queries(result) == [QUERY]


def test_a_decomposer_error_other_than_a_rewrite_error_passes_through() -> None:
    engine = rewriting_engine(
        query_rewriters={"subquestions": ScriptedRewriter(error=KeyError("bug"))}
    )
    statement = fan_out(ASKED_BRANCH.take(), query_decomposed_by="subquestions")

    with pytest.raises(KeyError, match="bug"):
        engine.prepare(statement).execute(QUERY, where=PUBLIC)


# Checking a run's inputs


@pytest.mark.parametrize(
    ("query", "where", "error"),
    [
        pytest.param("   ", PUBLIC, ValueError, id="empty query"),
        pytest.param(
            QUERY, Other.group.eq("public"), SchemaMismatchError, id="wrong schema"
        ),
    ],
)
def test_a_fan_outs_inputs_are_checked_before_the_decomposer_runs(
    query: str, where: object, error: type[Exception]
) -> None:
    splitter = decomposer()
    engine = rewriting_engine(query_rewriters={"subquestions": splitter})
    prepared = engine.prepare(
        fan_out(ASKED_BRANCH.take(), query_decomposed_by="subquestions")
    )

    with pytest.raises(error):
        prepared.execute(query, where=where)  # type: ignore[arg-type]

    assert splitter.queries == []


# The result and its labels


def test_a_chunk_two_decomposed_queries_found_is_one_passage_of_the_whole_result() -> (
    None
):
    engine = rewriting_engine(query_rewriters={"subquestions": decomposer()})
    statement = fan_out(ASKED_BRANCH.take(), query_decomposed_by="subquestions")

    result = engine.prepare(statement).execute(QUERY, where=PUBLIC)

    first, second = result.searches
    found_first = {passage.retrieved_chunks[0].chunk.id for passage in first.passages}
    assert found_first
    assert found_first == {
        passage.retrieved_chunks[0].chunk.id for passage in second.passages
    }
    assert result.passages == first.passages


def test_the_failed_decompositions_on_a_result_cannot_be_changed() -> None:
    engine = rewriting_engine(query_rewriters={"subquestions": decomposer()})
    statement = fan_out(ASKED_BRANCH.take(), query_decomposed_by="subquestions")

    result = engine.prepare(statement).execute(QUERY, where=PUBLIC)

    with pytest.raises(TypeError):
        result.failed_decompositions["subquestions"] = "late"  # type: ignore[index]


def test_a_decomposed_label_needs_a_position_of_at_least_0() -> None:
    with pytest.raises(ValueError, match="position"):
        Decomposed(rewriter="subquestions", position=-1)


def test_a_rewrite_reads_the_query_as_asked_unless_told_otherwise() -> None:
    assert Rewritten(rewriter="hyde", position=0).original == AsAsked()


# Fanning out a coalesce: each decomposed query looks up the article it names, or
# else searches by meaning

NAMING = "what does article 12 of book staff say"
NAMING_NOTHING = "who approves late payment"
LOOKED_UP = search("chunks").retrieve(LOOKUP).take()
BY_MEANING = search("chunks").retrieve(scan("dense", depth=10)).take(limit=1)
LOOKED_UP_OR_BY_MEANING = coalesce(LOOKED_UP, BY_MEANING)


def coalescing_engine(splitter: ScriptedRewriter) -> Engine:
    """Return an engine over the stored rules, with `splitter` as "subquestions"."""
    return Engine(
        validity=AlwaysValid(),
        indexes={"chunks": stored_index()},
        rerankers={},
        query_rewriters={"subquestions": splitter},
    )


def fanned_out_coalesce() -> DecomposedStatement:
    return fan_out(LOOKED_UP_OR_BY_MEANING, query_decomposed_by="subquestions")


def test_fan_out_wraps_a_coalesce() -> None:
    assert fanned_out_coalesce() == DecomposedStatement(
        statement=LOOKED_UP_OR_BY_MEANING, query_decomposed_by="subquestions"
    )


def test_a_fanned_out_coalesce_is_written_as_the_calls_that_build_it() -> None:
    assert str(fanned_out_coalesce()) == (
        f"fan_out({LOOKED_UP_OR_BY_MEANING}, query_decomposed_by='subquestions')"
    )


def test_a_fanned_out_coalesce_is_prepared_holding_the_coalesce() -> None:
    prepared = coalescing_engine(decomposer()).prepare(fanned_out_coalesce())

    assert isinstance(prepared, PreparedDecomposedStatement)
    assert prepared.statement == fanned_out_coalesce()


def test_a_fanned_out_coalesces_fallback_is_checked_when_prepared() -> None:
    unregistered = search("archive").retrieve(DENSE).take()
    statement = fan_out(
        coalesce(LOOKED_UP, unregistered), query_decomposed_by="subquestions"
    )

    with pytest.raises(StatementError, match="'archive' was not registered"):
        coalescing_engine(decomposer()).prepare(statement)


def test_each_decomposed_query_falls_back_on_its_own() -> None:
    engine = coalescing_engine(decomposer((NAMING, NAMING_NOTHING)))

    result = engine.prepare(fanned_out_coalesce()).execute(QUERY, where=Everything())

    # The first names an article, so its lookup is all that runs; the second names
    # none, so it falls back to a search by meaning
    assert [(search.query, search.statement) for search in result.searches] == [
        (NAMING, LOOKED_UP),
        (NAMING_NOTHING, LOOKED_UP),
        (NAMING_NOTHING, BY_MEANING),
    ]
    named, nothing_named, by_meaning = result.searches
    assert {passage.retrieved_chunks[0].chunk.id for passage in named.passages} == {
        LEAVE.id,
        LEAVE_MORE.id,
    }
    assert nothing_named.passages == ()
    assert len(by_meaning.passages) == 1


def test_every_search_a_decomposed_query_runs_is_labelled_with_its_place() -> None:
    engine = coalescing_engine(decomposer((NAMING_NOTHING, NAMING)))

    result = engine.prepare(fanned_out_coalesce()).execute(QUERY, where=Everything())

    by_meaning, named = [search for search in result.searches if search.passages]
    assert found_labels(by_meaning) == {Decomposed(rewriter="subquestions", position=0)}
    assert found_labels(named) == {Decomposed(rewriter="subquestions", position=1)}


def test_a_failed_decomposition_runs_the_coalesce_on_the_query_as_asked() -> None:
    engine = coalescing_engine(ScriptedRewriter(error=RewriteError("no reply")))

    result = engine.prepare(fanned_out_coalesce()).execute(NAMING, where=Everything())

    assert result.failed_decompositions == {"subquestions": "error"}
    [only] = result.searches
    assert only.statement == LOOKED_UP
    assert found_labels(only) == {AsAsked()}


def test_a_fanned_out_coalesces_inputs_are_checked_against_every_statement_first() -> (
    None
):
    # The lookup would find something; the fallback's index can't read the filter
    splitter = decomposer((NAMING,))
    engine = Engine(
        validity=AlwaysValid(),
        indexes={
            "chunks": stored_index(),
            "other": InMemoryIndex(schema=NoGroup, embedders={NoGroup.dense: EMBEDDER}),
        },
        rerankers={},
        query_rewriters={"subquestions": splitter},
    )
    statement = fan_out(
        coalesce(LOOKED_UP, search("other").retrieve(DENSE).take()),
        query_decomposed_by="subquestions",
    )
    prepared = engine.prepare(statement)

    with pytest.raises(SchemaMismatchError):
        prepared.execute(QUERY, where=Rules.group.eq("public"))

    assert splitter.queries == []
