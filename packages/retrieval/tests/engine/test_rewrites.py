"""Rewrites: `with_query`, rewriters registered on the engine, and what a failure does."""

from collections.abc import Mapping, Sequence

import pytest

from salemdex_retrieval.engine.engine import Engine
from salemdex_retrieval.engine.results import (
    AsAsked,
    Found,
    Reranked,
    Rewritten,
    SearchResult,
)
from salemdex_retrieval.engine.sources import SearchableIndex
from salemdex_retrieval.engine.stages import Rerank, Retrieve, Rrf, Take, WithQuery
from salemdex_retrieval.engine.statements import Statement, search, union
from salemdex_retrieval.engine.validity import AlwaysValid
from salemdex_retrieval.errors import RewriteError, StatementError
from salemdex_retrieval.rewriters import MultiQueryRewriter, QueryRewriter
from tests.engine.test_engine import (
    DENSE,
    PUBLIC,
    TITLE,
    A,
    B,
    Chunks,
    SpyEmbedder,
    SpyValidity,
    scripted,
    vector_scan,
)

QUERY = "thủ tục cấp lại giấy phép"
HYDE_TEXT = "Hồ sơ đề nghị cấp lại giấy phép gồm đơn và bản sao giấy phép cũ."
CLARIFIED = "Thủ tục cấp lại giấy phép kinh doanh gồm những bước nào?"

chunks = search("chunks")


class ScriptedRewriter:
    """A rewriter giving a fixed text, or raising, and recording each query it reads."""

    def __init__(
        self, text: str = HYDE_TEXT, *, error: Exception | None = None
    ) -> None:
        self.text = text
        self.error = error
        self.queries: list[str] = []

    def rewrite(self, query: str) -> str:
        self.queries.append(query)
        if self.error is not None:
            raise self.error
        return self.text


class ScriptedMultiRewriter:
    """A rewriter giving fixed rewordings."""

    def rewrite_into_queries(self, query: str) -> Sequence[str]:
        return ["một", "hai"]


class QuerySpyReranker:
    """A reranker scoring every text 0.0, recording the query it judges against."""

    def __init__(self) -> None:
        self.queries: list[str] = []

    def score(self, query: str, texts: Sequence[str]) -> Sequence[float]:
        self.queries.append(query)
        return [0.0 for _ in texts]


def rewriting_engine(
    *,
    query_rewriters: Mapping[str, QueryRewriter],
    multi_query_rewriters: Mapping[str, MultiQueryRewriter] | None = None,
    embedder: SpyEmbedder | None = None,
    reranker: QuerySpyReranker | None = None,
) -> Engine:
    """Return an engine with the scans "dense" (finding A, then B) and "title" (B)."""
    return Engine(
        validity=AlwaysValid(),
        indexes={
            "chunks": SearchableIndex(
                index=scripted(dense=[A, B], title=[B]),
                scans={
                    "dense": vector_scan(embedder=embedder),
                    "title": vector_scan(Chunks.title, embedder=embedder),
                },
            )
        },
        rerankers={"spy": reranker} if reranker is not None else {},
        query_rewriters=query_rewriters,
        multi_query_rewriters=multi_query_rewriters or {},
    )


def run(statement: Statement, *, engine: Engine) -> list[Found]:
    """Run `statement` for QUERY and return each passage's `Found` entries, in order."""
    result = engine.prepare(statement).execute(QUERY, limit=5, where=PUBLIC)
    return [
        entry
        for passage in result.passages
        for entry in passage.trail
        if isinstance(entry, Found)
    ]


def reranked_entries(result: SearchResult) -> list[Reranked]:
    """Return each passage's `Reranked` entries, in order."""
    return [
        entry
        for passage in result.passages
        for entry in passage.trail
        if isinstance(entry, Reranked)
    ]


HYDE_BRANCH = chunks.with_query(rewritten_by="hyde").retrieve(DENSE)
ASKED_BRANCH = chunks.retrieve(DENSE)


# Searching with a rewrite


def test_a_chain_with_a_rewrite_searches_with_the_rewritten_text() -> None:
    embedder = SpyEmbedder()
    rewriter = ScriptedRewriter()
    engine = rewriting_engine(query_rewriters={"hyde": rewriter}, embedder=embedder)

    found = run(HYDE_BRANCH.take(), engine=engine)

    assert rewriter.queries == [QUERY]
    assert embedder.calls == [("queries", [HYDE_TEXT])]
    assert {entry.query for entry in found} == {Rewritten(rewriter="hyde")}


def test_a_chain_without_a_rewrite_searches_with_the_query_as_asked() -> None:
    embedder = SpyEmbedder()
    engine = rewriting_engine(
        query_rewriters={"hyde": ScriptedRewriter()}, embedder=embedder
    )

    found = run(ASKED_BRANCH.take(), engine=engine)

    assert embedder.calls == [("queries", [QUERY])]
    assert {entry.query for entry in found} == {AsAsked()}


def test_each_branch_of_a_union_labels_what_it_found_with_its_own_text() -> None:
    engine = rewriting_engine(query_rewriters={"hyde": ScriptedRewriter()})

    found = run(union(ASKED_BRANCH, HYDE_BRANCH).merge(Rrf()).take(), engine=engine)

    assert {entry.query for entry in found} == {AsAsked(), Rewritten(rewriter="hyde")}


def test_a_rerank_after_a_rewrite_judges_against_the_query_as_asked() -> None:
    reranker = QuerySpyReranker()
    engine = rewriting_engine(
        query_rewriters={"hyde": ScriptedRewriter()}, reranker=reranker
    )

    result = engine.prepare(HYDE_BRANCH.rerank("spy").take()).execute(
        QUERY, limit=5, where=PUBLIC
    )

    assert reranker.queries == [QUERY]
    assert {reranked.query for reranked in reranked_entries(result)} == {AsAsked()}


# Reranking against a rewrite


def test_a_rerank_judges_against_the_rewrite_it_names() -> None:
    reranker = QuerySpyReranker()
    engine = rewriting_engine(
        query_rewriters={"clarify": ScriptedRewriter(CLARIFIED)}, reranker=reranker
    )
    statement = ASKED_BRANCH.rerank("spy", query_rewritten_by="clarify").take()

    result = engine.prepare(statement).execute(QUERY, limit=5, where=PUBLIC)

    assert reranker.queries == [CLARIFIED]
    assert {entry.query for entry in reranked_entries(result)} == {
        Rewritten(rewriter="clarify")
    }


def test_a_rerank_may_read_a_rewrite_no_branch_searches_with() -> None:
    embedder = SpyEmbedder()
    engine = rewriting_engine(
        query_rewriters={"clarify": ScriptedRewriter(CLARIFIED)},
        embedder=embedder,
        reranker=QuerySpyReranker(),
    )
    statement = ASKED_BRANCH.rerank("spy", query_rewritten_by="clarify").take()

    result = engine.prepare(statement).execute(QUERY, limit=5, where=PUBLIC)

    # The scans searched with the query as asked; the rerank read the rewrite
    assert embedder.calls == [("queries", [QUERY])]
    assert result.rewrites == {"clarify": CLARIFIED}


def test_a_rewrite_read_by_a_branch_and_a_rerank_runs_once() -> None:
    rewriter = ScriptedRewriter(CLARIFIED)
    engine = rewriting_engine(
        query_rewriters={"clarify": rewriter}, reranker=QuerySpyReranker()
    )
    clarified = chunks.with_query(rewritten_by="clarify").retrieve(DENSE)
    statement = (
        union(ASKED_BRANCH, clarified)
        .merge(Rrf())
        .rerank("spy", query_rewritten_by="clarify")
        .take()
    )

    engine.prepare(statement).execute(QUERY, limit=5, where=PUBLIC)

    assert rewriter.queries == [QUERY]


def test_a_rerank_whose_rewrite_failed_judges_against_the_query_as_asked() -> None:
    reranker = QuerySpyReranker()
    engine = rewriting_engine(
        query_rewriters={"clarify": ScriptedRewriter(error=RewriteError("timed out"))},
        reranker=reranker,
    )
    statement = ASKED_BRANCH.rerank("spy", query_rewritten_by="clarify").take()

    result = engine.prepare(statement).execute(QUERY, limit=5, where=PUBLIC)

    assert reranker.queries == [QUERY]
    # The trail says what was read; failed_rewrites says why
    assert {entry.query for entry in reranked_entries(result)} == {AsAsked()}
    assert result.failed_rewrites == {"clarify"}


def test_a_rerank_reading_a_rewriter_the_engine_didnt_register_is_refused() -> None:
    engine = rewriting_engine(
        query_rewriters={"hyde": ScriptedRewriter()}, reranker=QuerySpyReranker()
    )
    statement = ASKED_BRANCH.rerank("spy", query_rewritten_by="clarify").take()

    with pytest.raises(StatementError, match="'clarify'.*registered: 'hyde'"):
        engine.prepare(statement)


def test_a_rerank_cant_read_a_multi_query_rewriter() -> None:
    # A cross-encoder judges one query against each passage
    engine = rewriting_engine(
        query_rewriters={},
        multi_query_rewriters={"rewordings": ScriptedMultiRewriter()},
        reranker=QuerySpyReranker(),
    )
    statement = ASKED_BRANCH.rerank("spy", query_rewritten_by="rewordings").take()

    with pytest.raises(StatementError, match="'rewordings'"):
        engine.prepare(statement)


def test_a_rerank_inside_a_union_branch_is_checked_when_prepared() -> None:
    engine = rewriting_engine(query_rewriters={}, reranker=QuerySpyReranker())
    reranked = ASKED_BRANCH.rerank("spy", query_rewritten_by="clarify")
    statement = union(reranked, chunks.retrieve(TITLE)).merge(Rrf()).take()

    with pytest.raises(StatementError, match="'clarify'"):
        engine.prepare(statement)


@pytest.mark.parametrize("name", ["", "   "])
def test_a_rerank_needs_a_rewriter_name_when_it_names_one(name: str) -> None:
    with pytest.raises(ValueError, match="query_rewritten_by"):
        ASKED_BRANCH.rerank("spy", query_rewritten_by=name)


def test_a_reranks_rewriter_name_is_stripped() -> None:
    statement = ASKED_BRANCH.rerank("spy", query_rewritten_by=" clarify ")

    assert statement.stages[-1] == Rerank(reranker="spy", query_rewritten_by="clarify")


def test_a_rerank_without_a_rewrite_is_written_as_before() -> None:
    assert str(ASKED_BRANCH.rerank("spy").take()) == (
        "search('chunks').retrieve(scan('dense', depth=10)).rerank('spy').take()"
    )


def test_a_rerank_reading_a_rewrite_is_written_with_it() -> None:
    statement = ASKED_BRANCH.rerank("spy", query_rewritten_by="clarify").take()

    assert str(statement) == (
        "search('chunks').retrieve(scan('dense', depth=10))"
        ".rerank('spy', query_rewritten_by='clarify').take()"
    )


def test_a_rerank_reading_a_rewrite_built_by_hand_prepares_as_the_steps_would() -> None:
    engine = rewriting_engine(
        query_rewriters={"clarify": ScriptedRewriter(CLARIFIED)},
        reranker=QuerySpyReranker(),
    )
    by_hand = Statement(
        index="chunks",
        stages=(
            Retrieve(scans=(DENSE,)),
            Rerank(reranker="spy", query_rewritten_by="clarify"),
            Take(),
        ),
    )

    assert engine.prepare(by_hand).statement == (
        ASKED_BRANCH.rerank("spy", query_rewritten_by="clarify").take()
    )


# Running each rewriter once, and only those named


def test_a_rewriter_runs_once_per_search_however_many_branches_name_it() -> None:
    rewriter = ScriptedRewriter()
    engine = rewriting_engine(query_rewriters={"hyde": rewriter})
    title_branch = chunks.with_query(rewritten_by="hyde").retrieve(TITLE)

    run(union(HYDE_BRANCH, title_branch).merge(Rrf()).take(), engine=engine)

    assert rewriter.queries == [QUERY]


def test_only_the_rewriters_a_statement_names_run() -> None:
    named = ScriptedRewriter()
    unnamed = ScriptedRewriter()
    engine = rewriting_engine(query_rewriters={"hyde": named, "clarify": unnamed})

    run(HYDE_BRANCH.take(), engine=engine)

    assert unnamed.queries == []


# A rewrite that fails


def test_a_failed_rewrite_leaves_its_branch_empty_and_the_others_still_run() -> None:
    engine = rewriting_engine(
        query_rewriters={"hyde": ScriptedRewriter(error=RewriteError("timed out"))}
    )

    found = run(union(ASKED_BRANCH, HYDE_BRANCH).merge(Rrf()).take(), engine=engine)

    assert {entry.query for entry in found} == {AsAsked()}


HYDE = chunks.with_query(rewritten_by="hyde")


@pytest.mark.parametrize(
    "statement",
    [
        pytest.param(HYDE.retrieve(DENSE).take(), id="one scan"),
        pytest.param(HYDE.retrieve(DENSE).rerank("spy").take(), id="rerank"),
        pytest.param(
            HYDE.retrieve(DENSE).rerank("spy", query_rewritten_by="hyde").take(),
            id="rerank against the failed rewrite",
        ),
        pytest.param(HYDE.retrieve(DENSE, TITLE).merge(Rrf()).take(), id="two scans"),
        pytest.param(
            union(HYDE.retrieve(DENSE), HYDE.retrieve(TITLE))
            .merge(Rrf())
            .rerank("spy")
            .take(),
            id="every branch on the rewrite",
        ),
    ],
)
def test_a_statement_whose_every_chain_reads_a_failed_rewrite_finds_nothing(
    statement: Statement,
) -> None:
    embedder = SpyEmbedder()
    reranker = QuerySpyReranker()
    validity = SpyValidity()
    index = scripted(dense=[A, B], title=[B])
    engine = Engine(
        validity=validity,
        indexes={
            "chunks": SearchableIndex(
                index=index,
                scans={
                    "dense": vector_scan(embedder=embedder),
                    "title": vector_scan(Chunks.title, embedder=embedder),
                },
            )
        },
        rerankers={"spy": reranker},
        query_rewriters={"hyde": ScriptedRewriter(error=RewriteError("timed out"))},
    )

    result = engine.prepare(statement).execute(QUERY, limit=5, where=PUBLIC)

    # Nothing to search with: an empty result, and no work spent on getting it
    assert result.passages == ()
    assert result.stretches == ()
    assert result.failed_rewrites == {"hyde"}
    assert embedder.calls == []
    assert index.searches == []
    assert validity.calls == []
    assert reranker.queries == []


def test_a_rewriter_error_other_than_a_rewrite_error_passes_through() -> None:
    engine = rewriting_engine(
        query_rewriters={"hyde": ScriptedRewriter(error=KeyError("bug"))}
    )

    with pytest.raises(KeyError, match="bug"):
        run(HYDE_BRANCH.take(), engine=engine)


@pytest.mark.parametrize("text", ["", "   "])
def test_an_empty_rewrite_is_refused_as_a_broken_contract(text: str) -> None:
    engine = rewriting_engine(query_rewriters={"hyde": ScriptedRewriter(text)})

    with pytest.raises(ValueError, match="hyde"):
        run(HYDE_BRANCH.take(), engine=engine)


# The rewrites on the result


def test_the_result_holds_each_rewrite_by_its_rewriters_name_stripped() -> None:
    engine = rewriting_engine(
        query_rewriters={"hyde": ScriptedRewriter(f"  {HYDE_TEXT}\n")}
    )

    result = engine.prepare(HYDE_BRANCH.take()).execute(QUERY, limit=5, where=PUBLIC)

    assert result.rewrites == {"hyde": HYDE_TEXT}
    assert result.failed_rewrites == frozenset()


def test_the_result_names_each_failed_rewrite_and_holds_no_text_for_it() -> None:
    engine = rewriting_engine(
        query_rewriters={
            "hyde": ScriptedRewriter(),
            "clarify": ScriptedRewriter(error=RewriteError("timed out")),
        }
    )
    clarified = chunks.with_query(rewritten_by="clarify").retrieve(TITLE)
    statement = union(HYDE_BRANCH, clarified).merge(Rrf()).take()

    result = engine.prepare(statement).execute(QUERY, limit=5, where=PUBLIC)

    assert result.rewrites == {"hyde": HYDE_TEXT}
    assert result.failed_rewrites == {"clarify"}


def test_a_statement_without_rewrites_gives_a_result_without_any() -> None:
    engine = rewriting_engine(query_rewriters={"hyde": ScriptedRewriter()})

    result = engine.prepare(ASKED_BRANCH.take()).execute(QUERY, limit=5, where=PUBLIC)

    assert result.rewrites == {}
    assert result.failed_rewrites == frozenset()


def test_the_rewrites_on_a_result_cannot_be_changed() -> None:
    engine = rewriting_engine(query_rewriters={"hyde": ScriptedRewriter()})
    result = engine.prepare(HYDE_BRANCH.take()).execute(QUERY, limit=5, where=PUBLIC)

    with pytest.raises(TypeError):
        result.rewrites["hyde"] = "something else"  # type: ignore[index]


# Checking a statement's rewrites


def test_a_rewriter_the_engine_didnt_register_is_refused_when_prepared() -> None:
    engine = rewriting_engine(query_rewriters={"clarify": ScriptedRewriter()})

    with pytest.raises(StatementError, match="'hyde'.*registered: 'clarify'"):
        engine.prepare(HYDE_BRANCH.take())


def test_a_multi_query_rewriter_cant_be_read_as_one_text() -> None:
    engine = rewriting_engine(
        query_rewriters={}, multi_query_rewriters={"hyde": ScriptedMultiRewriter()}
    )

    with pytest.raises(StatementError, match="'hyde'"):
        engine.prepare(HYDE_BRANCH.take())


def test_a_rewriter_inside_a_union_branch_is_checked_when_prepared() -> None:
    engine = rewriting_engine(query_rewriters={})

    with pytest.raises(StatementError, match="'hyde'"):
        engine.prepare(union(ASKED_BRANCH, HYDE_BRANCH).merge(Rrf()).take())


def test_a_second_rewrite_on_one_chain_is_refused() -> None:
    with pytest.raises(StatementError):
        chunks.with_query(rewritten_by="hyde").with_query(rewritten_by="clarify")


@pytest.mark.parametrize("name", ["", "   "])
def test_a_rewrite_needs_a_rewriter_name(name: str) -> None:
    with pytest.raises(ValueError, match="rewritten_by"):
        chunks.with_query(rewritten_by=name)


def test_a_rewriter_name_is_stripped() -> None:
    statement = chunks.with_query(rewritten_by=" hyde ")

    assert statement.stages == (WithQuery(rewritten_by="hyde"),)


def test_a_statement_with_a_rewrite_is_written_as_its_steps() -> None:
    assert str(HYDE_BRANCH.take()) == (
        "search('chunks').with_query(rewritten_by='hyde')"
        ".retrieve(scan('dense', depth=10)).take()"
    )


def test_a_statement_with_a_rewrite_built_by_hand_prepares_as_the_steps_would() -> None:
    engine = rewriting_engine(query_rewriters={"hyde": ScriptedRewriter()})
    by_hand = Statement(
        index="chunks",
        stages=(WithQuery(rewritten_by="hyde"), Retrieve(scans=(DENSE,)), Take()),
    )

    assert engine.prepare(by_hand).statement == HYDE_BRANCH.take()


# Registering rewriters


@pytest.mark.parametrize("name", ["", " hyde", "hyde\n"])
def test_an_engine_refuses_a_rewriter_name_no_statement_could_give(name: str) -> None:
    with pytest.raises(ValueError, match="rewriter's name"):
        rewriting_engine(query_rewriters={name: ScriptedRewriter()})


def test_an_engine_refuses_a_name_registered_as_both_kinds_of_rewriter() -> None:
    # The result and the trail name a rewrite by its name alone
    with pytest.raises(ValueError, match="'hyde'"):
        rewriting_engine(
            query_rewriters={"hyde": ScriptedRewriter()},
            multi_query_rewriters={"hyde": ScriptedMultiRewriter()},
        )
