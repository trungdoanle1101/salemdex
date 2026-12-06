"""Rewrites: `with_single_query`, `with_multi_query`, a rerank reading a rewrite,
rewriters registered on the engine, how their replies are normalized, and what a
failure does."""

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
from salemdex_retrieval.engine.stages import (
    Rerank,
    Retrieve,
    Rrf,
    Take,
    WithMultiQuery,
    WithSingleQuery,
    scan,
)
from salemdex_retrieval.engine.statements import (
    CandidateLists,
    Statement,
    search,
    union,
)
from salemdex_retrieval.engine.validity import AlwaysValid
from salemdex_retrieval.errors import RewriteError, StatementError
from salemdex_retrieval.rewriters import QueryRewriter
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


REWORDINGS = ("cấp lại giấy phép", "thủ tục xin lại giấy phép")


class ScriptedRewriter:
    """A rewriter giving fixed texts, or raising, and recording each query it reads."""

    def __init__(
        self,
        texts: object = (HYDE_TEXT,),
        *,
        max_queries: int = 5,
        error: Exception | None = None,
    ) -> None:
        # `object`: the tests also give what breaks the protocol's contract
        self.texts = texts
        self.max_queries = max_queries
        self.error = error
        self.queries: list[str] = []

    def rewrite(self, query: str) -> Sequence[str]:
        self.queries.append(query)
        if self.error is not None:
            raise self.error
        return self.texts  # type: ignore[return-value]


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
    embedder: SpyEmbedder | None = None,
    reranker: QuerySpyReranker | None = None,
    validity: SpyValidity | None = None,
    rewrite_timeout_seconds: float = 30.0,
    max_concurrent_rewrites: int = 8,
) -> Engine:
    """Return an engine with the scans "dense" (finding A, then B) and "title" (B)."""
    return Engine(
        validity=validity if validity is not None else AlwaysValid(),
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
        rewrite_timeout_seconds=rewrite_timeout_seconds,
        max_concurrent_rewrites=max_concurrent_rewrites,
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


HYDE_BRANCH = chunks.with_single_query(rewritten_by="hyde").retrieve(DENSE)
ASKED_BRANCH = chunks.retrieve(DENSE)


# Searching with a rewrite


def test_a_chain_with_a_rewrite_searches_with_the_rewritten_text() -> None:
    embedder = SpyEmbedder()
    rewriter = ScriptedRewriter()
    engine = rewriting_engine(query_rewriters={"hyde": rewriter}, embedder=embedder)

    found = run(HYDE_BRANCH.take(), engine=engine)

    assert rewriter.queries == [QUERY]
    assert embedder.calls == [("queries", [HYDE_TEXT])]
    assert {entry.query for entry in found} == {Rewritten(rewriter="hyde", position=0)}


def test_with_single_query_searches_with_only_the_main_text_of_several() -> None:
    embedder = SpyEmbedder()
    engine = rewriting_engine(
        query_rewriters={"rewordings": ScriptedRewriter(REWORDINGS)}, embedder=embedder
    )
    statement = chunks.with_single_query(rewritten_by="rewordings").retrieve(DENSE)

    result = engine.prepare(statement.take()).execute(QUERY, limit=5, where=PUBLIC)

    assert embedder.calls == [("queries", [REWORDINGS[0]])]
    found = [e for p in result.passages for e in p.trail if isinstance(e, Found)]
    assert {entry.query for entry in found} == {
        Rewritten(rewriter="rewordings", position=0)
    }
    # The result keeps every text, though this chain read one
    assert result.rewrites == {"rewordings": REWORDINGS}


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

    assert {entry.query for entry in found} == {
        AsAsked(),
        Rewritten(rewriter="hyde", position=0),
    }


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
        query_rewriters={"clarify": ScriptedRewriter([CLARIFIED])}, reranker=reranker
    )
    statement = ASKED_BRANCH.rerank("spy", query_rewritten_by="clarify").take()

    result = engine.prepare(statement).execute(QUERY, limit=5, where=PUBLIC)

    assert reranker.queries == [CLARIFIED]
    assert {entry.query for entry in reranked_entries(result)} == {
        Rewritten(rewriter="clarify", position=0)
    }


def test_a_rerank_reading_a_rewriter_giving_several_texts_judges_the_main_one() -> None:
    reranker = QuerySpyReranker()
    engine = rewriting_engine(
        query_rewriters={"rewordings": ScriptedRewriter(REWORDINGS)}, reranker=reranker
    )
    statement = ASKED_BRANCH.rerank("spy", query_rewritten_by="rewordings").take()

    result = engine.prepare(statement).execute(QUERY, limit=5, where=PUBLIC)

    assert reranker.queries == [REWORDINGS[0]]
    assert {entry.query for entry in reranked_entries(result)} == {
        Rewritten(rewriter="rewordings", position=0)
    }


def test_a_rerank_may_read_a_rewrite_no_branch_searches_with() -> None:
    embedder = SpyEmbedder()
    engine = rewriting_engine(
        query_rewriters={"clarify": ScriptedRewriter([CLARIFIED])},
        embedder=embedder,
        reranker=QuerySpyReranker(),
    )
    statement = ASKED_BRANCH.rerank("spy", query_rewritten_by="clarify").take()

    result = engine.prepare(statement).execute(QUERY, limit=5, where=PUBLIC)

    # The scans searched with the query as asked; the rerank read the rewrite
    assert embedder.calls == [("queries", [QUERY])]
    assert result.rewrites == {"clarify": (CLARIFIED,)}


def test_a_rewrite_read_by_a_branch_and_a_rerank_runs_once() -> None:
    rewriter = ScriptedRewriter([CLARIFIED])
    engine = rewriting_engine(
        query_rewriters={"clarify": rewriter}, reranker=QuerySpyReranker()
    )
    clarified = chunks.with_single_query(rewritten_by="clarify").retrieve(DENSE)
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
    assert result.failed_rewrites == {"clarify": "error"}


def test_a_rerank_reading_a_rewriter_the_engine_didnt_register_is_refused() -> None:
    engine = rewriting_engine(
        query_rewriters={"hyde": ScriptedRewriter()}, reranker=QuerySpyReranker()
    )
    statement = ASKED_BRANCH.rerank("spy", query_rewritten_by="clarify").take()

    with pytest.raises(StatementError, match="'clarify'.*registered: 'hyde'"):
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
        query_rewriters={"clarify": ScriptedRewriter([CLARIFIED])},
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
    title_branch = chunks.with_single_query(rewritten_by="hyde").retrieve(TITLE)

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


HYDE = chunks.with_single_query(rewritten_by="hyde")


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
    assert result.failed_rewrites == {"hyde": "error"}
    assert embedder.calls == []
    assert index.searches == []
    assert validity.calls == []
    assert reranker.queries == []


@pytest.mark.parametrize(
    "texts",
    [
        pytest.param([], id="no texts"),
        pytest.param(["", "   "], id="only blanks"),
    ],
)
def test_a_rewrite_left_with_no_text_fails_as_an_error_and_the_others_still_run(
    texts: list[str],
) -> None:
    engine = rewriting_engine(query_rewriters={"hyde": ScriptedRewriter(texts)})
    statement = union(ASKED_BRANCH, HYDE_BRANCH).merge(Rrf()).take()

    result = engine.prepare(statement).execute(QUERY, limit=5, where=PUBLIC)

    assert result.failed_rewrites == {"hyde": "error"}
    assert result.rewrites == {}
    found = [e for p in result.passages for e in p.trail if isinstance(e, Found)]
    assert {entry.query for entry in found} == {AsAsked()}


def test_a_rewriter_error_other_than_a_rewrite_error_passes_through() -> None:
    engine = rewriting_engine(
        query_rewriters={"hyde": ScriptedRewriter(error=KeyError("bug"))}
    )

    with pytest.raises(KeyError, match="bug"):
        run(HYDE_BRANCH.take(), engine=engine)


# The rewrites on the result


def test_the_result_holds_each_rewrite_by_its_rewriters_name_stripped() -> None:
    engine = rewriting_engine(
        query_rewriters={"hyde": ScriptedRewriter([f"  {HYDE_TEXT}\n"])}
    )

    result = engine.prepare(HYDE_BRANCH.take()).execute(QUERY, limit=5, where=PUBLIC)

    assert result.rewrites == {"hyde": (HYDE_TEXT,)}
    assert result.failed_rewrites == {}


def test_the_result_names_each_failed_rewrite_and_holds_no_text_for_it() -> None:
    engine = rewriting_engine(
        query_rewriters={
            "hyde": ScriptedRewriter(),
            "clarify": ScriptedRewriter(error=RewriteError("timed out")),
        }
    )
    clarified = chunks.with_single_query(rewritten_by="clarify").retrieve(TITLE)
    statement = union(HYDE_BRANCH, clarified).merge(Rrf()).take()

    result = engine.prepare(statement).execute(QUERY, limit=5, where=PUBLIC)

    assert result.rewrites == {"hyde": (HYDE_TEXT,)}
    assert result.failed_rewrites == {"clarify": "error"}


def test_a_statement_without_rewrites_gives_a_result_without_any() -> None:
    engine = rewriting_engine(query_rewriters={"hyde": ScriptedRewriter()})

    result = engine.prepare(ASKED_BRANCH.take()).execute(QUERY, limit=5, where=PUBLIC)

    assert result.rewrites == {}
    assert result.failed_rewrites == {}


def test_the_rewrites_on_a_result_cannot_be_changed() -> None:
    engine = rewriting_engine(query_rewriters={"hyde": ScriptedRewriter()})
    result = engine.prepare(HYDE_BRANCH.take()).execute(QUERY, limit=5, where=PUBLIC)

    with pytest.raises(TypeError):
        result.rewrites["hyde"] = ("something else",)  # type: ignore[index]


# Checking a statement's rewrites


def test_a_rewriter_the_engine_didnt_register_is_refused_when_prepared() -> None:
    engine = rewriting_engine(query_rewriters={"clarify": ScriptedRewriter()})

    with pytest.raises(StatementError, match="'hyde'.*registered: 'clarify'"):
        engine.prepare(HYDE_BRANCH.take())


def test_a_rewriter_inside_a_union_branch_is_checked_when_prepared() -> None:
    engine = rewriting_engine(query_rewriters={})

    with pytest.raises(StatementError, match="'hyde'"):
        engine.prepare(union(ASKED_BRANCH, HYDE_BRANCH).merge(Rrf()).take())


def test_a_second_rewrite_on_one_chain_is_refused() -> None:
    with pytest.raises(StatementError):
        chunks.with_single_query(rewritten_by="hyde").with_single_query(
            rewritten_by="clarify"
        )


@pytest.mark.parametrize("name", ["", "   "])
def test_a_rewrite_needs_a_rewriter_name(name: str) -> None:
    with pytest.raises(ValueError, match="rewritten_by"):
        chunks.with_single_query(rewritten_by=name)


def test_a_rewriter_name_is_stripped() -> None:
    statement = chunks.with_single_query(rewritten_by=" hyde ")

    assert statement.stages == (WithSingleQuery(rewritten_by="hyde"),)


def test_a_statement_with_a_rewrite_is_written_as_its_steps() -> None:
    assert str(HYDE_BRANCH.take()) == (
        "search('chunks').with_single_query(rewritten_by='hyde')"
        ".retrieve(scan('dense', depth=10)).take()"
    )


def test_a_statement_with_a_rewrite_built_by_hand_prepares_as_the_steps_would() -> None:
    engine = rewriting_engine(query_rewriters={"hyde": ScriptedRewriter()})
    by_hand = Statement(
        index="chunks",
        stages=(WithSingleQuery(rewritten_by="hyde"), Retrieve(scans=(DENSE,)), Take()),
    )

    assert engine.prepare(by_hand).statement == HYDE_BRANCH.take()


# Registering rewriters


@pytest.mark.parametrize("name", ["", " hyde", "hyde\n"])
def test_an_engine_refuses_a_rewriter_name_no_statement_could_give(name: str) -> None:
    with pytest.raises(ValueError, match="rewriter's name"):
        rewriting_engine(query_rewriters={name: ScriptedRewriter()})


@pytest.mark.parametrize("max_queries", [0, -1, True, 2.0])
def test_an_engine_refuses_a_rewriter_whose_max_queries_isnt_a_positive_int(
    max_queries: object,
) -> None:
    # max_candidates counts with it, so a wrong one must stop the app at startup
    rewriter = ScriptedRewriter(max_queries=max_queries)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="max_queries of rewriter 'hyde'"):
        rewriting_engine(query_rewriters={"hyde": rewriter})


# Searching with several texts: with_multi_query


REWORDED = chunks.with_multi_query(rewritten_by="rewordings")
REWORDED_BRANCH = REWORDED.retrieve(DENSE).merge(Rrf())


def multi_engine(
    rewriter: ScriptedRewriter | None = None,
    *,
    embedder: SpyEmbedder | None = None,
    validity: SpyValidity | None = None,
) -> Engine:
    """Return the rewriting engine with `rewriter` registered as "rewordings"."""
    return rewriting_engine(
        query_rewriters={"rewordings": rewriter or ScriptedRewriter(REWORDINGS)},
        embedder=embedder,
        validity=validity,
    )


def found_in_order(result: SearchResult, chunk_text: str) -> list[tuple[str, object]]:
    """Return the scan and query label of each `Found` entry of one passage, in order."""
    [passage] = [p for p in result.passages if p.chunk.text == chunk_text]
    return [
        (entry.scan, entry.query) for entry in passage.trail if isinstance(entry, Found)
    ]


def test_a_multi_query_chain_searches_with_every_text_its_rewriter_gives() -> None:
    embedder = SpyEmbedder()
    rewriter = ScriptedRewriter(REWORDINGS)

    run(REWORDED_BRANCH.take(), engine=multi_engine(rewriter, embedder=embedder))

    assert rewriter.queries == [QUERY]
    embedded = [text for kind, texts in embedder.calls for text in texts]
    assert sorted(embedded) == sorted(REWORDINGS)


def test_each_text_labels_what_it_found_with_its_position() -> None:
    found = run(REWORDED_BRANCH.take(), engine=multi_engine())

    assert {entry.query for entry in found} == {
        Rewritten(rewriter="rewordings", position=0),
        Rewritten(rewriter="rewordings", position=1),
    }


def test_a_multi_query_retrieve_gives_one_list_per_text_and_scan_text_by_text() -> None:
    statement = REWORDED.retrieve(DENSE, TITLE).merge(Rrf()).take()

    result = multi_engine().prepare(statement).execute(QUERY, limit=5, where=PUBLIC)

    # B is in every list ("dense" finds A, B; "title" finds B): its trail shows them all
    first = Rewritten(rewriter="rewordings", position=0)
    second = Rewritten(rewriter="rewordings", position=1)
    assert found_in_order(result, B.text) == [
        ("dense", first),
        ("title", first),
        ("dense", second),
        ("title", second),
    ]


def test_a_multi_query_retrieve_with_one_scan_still_needs_a_merge() -> None:
    assert isinstance(REWORDED.retrieve(DENSE), CandidateLists)


def test_a_multi_query_retrieve_checks_validity_once_for_every_text() -> None:
    reworded = SpyValidity()
    asked = SpyValidity()

    run(REWORDED_BRANCH.take(), engine=multi_engine(validity=reworded))
    run(ASKED_BRANCH.take(), engine=multi_engine(validity=asked))

    # One call for the retrieve, one for the final gate, however many texts
    assert len(reworded.calls) == len(asked.calls) == 2


def test_a_multi_query_rewriter_runs_once_per_search_however_many_branches_name_it() -> (
    None
):
    rewriter = ScriptedRewriter(REWORDINGS)
    title_branch = REWORDED.retrieve(TITLE)

    run(
        union(REWORDED_BRANCH, title_branch).merge(Rrf()).take(),
        engine=multi_engine(rewriter),
    )

    assert rewriter.queries == [QUERY]


def test_the_result_holds_every_text_by_the_rewriters_name() -> None:
    result = (
        multi_engine()
        .prepare(REWORDED_BRANCH.take())
        .execute(QUERY, limit=5, where=PUBLIC)
    )

    assert result.rewrites == {"rewordings": REWORDINGS}
    assert result.failed_rewrites == {}


def test_a_union_holds_the_query_as_asked_beside_the_rewordings() -> None:
    statement = union(ASKED_BRANCH, REWORDED_BRANCH).merge(Rrf()).take()

    found = run(statement, engine=multi_engine())

    assert {entry.query for entry in found} == {
        AsAsked(),
        Rewritten(rewriter="rewordings", position=0),
        Rewritten(rewriter="rewordings", position=1),
    }


# A multi-query rewrite that fails, or breaks its contract


def test_a_failed_multi_query_rewrite_is_named_with_the_other_failures() -> None:
    engine = rewriting_engine(
        query_rewriters={
            "hyde": ScriptedRewriter(error=RewriteError("timed out")),
            "rewordings": ScriptedRewriter(error=RewriteError("timed out")),
        },
    )
    statement = union(ASKED_BRANCH, HYDE_BRANCH, REWORDED_BRANCH).merge(Rrf()).take()

    result = engine.prepare(statement).execute(QUERY, limit=5, where=PUBLIC)

    assert result.failed_rewrites == {"hyde": "error", "rewordings": "error"}
    assert result.rewrites == {}
    found = [e for p in result.passages for e in p.trail if isinstance(e, Found)]
    assert {entry.query for entry in found} == {AsAsked()}


@pytest.mark.parametrize(
    "statement",
    [
        pytest.param(REWORDED_BRANCH.take(), id="one scan"),
        pytest.param(REWORDED.retrieve(DENSE, TITLE).merge(Rrf()).take(), id="two"),
    ],
)
def test_a_chain_whose_multi_query_rewrite_failed_finds_nothing(
    statement: Statement,
) -> None:
    embedder = SpyEmbedder()
    engine = multi_engine(
        ScriptedRewriter(error=RewriteError("timed out")), embedder=embedder
    )

    result = engine.prepare(statement).execute(QUERY, limit=5, where=PUBLIC)

    assert result.passages == ()
    assert result.failed_rewrites == {"rewordings": "error"}
    assert embedder.calls == []


@pytest.mark.parametrize(
    ("texts", "message"),
    [
        pytest.param("một hai", "a sequence of texts", id="one str, not a sequence"),
        pytest.param(None, "a sequence of texts", id="nothing returned"),
        pytest.param(
            (text for text in ["một", "hai"]),
            "a sequence of texts",
            id="a generator, not a sequence",
        ),
        pytest.param({"một", "hai"}, "a sequence of texts", id="a set, unordered"),
        pytest.param(
            ["một", 2],
            "query rewriter 'rewordings' returned a int at position 1",
            id="a text that isn't a str",
        ),
    ],
)
def test_a_rewriter_returning_what_isnt_a_sequence_of_texts_raises_as_a_bug(
    texts: object, message: str
) -> None:
    # No model's reply makes these, only a bug in the adapter, so it isn't hidden
    engine = multi_engine(ScriptedRewriter(texts))

    with pytest.raises(TypeError, match=message):
        run(REWORDED_BRANCH.take(), engine=engine)


def test_a_multi_query_rewriter_error_other_than_a_rewrite_error_passes_through() -> (
    None
):
    engine = multi_engine(ScriptedRewriter(error=KeyError("bug")))

    with pytest.raises(KeyError, match="bug"):
        run(REWORDED_BRANCH.take(), engine=engine)


# Normalizing a reply


@pytest.mark.parametrize(
    ("texts", "max_queries", "kept"),
    [
        pytest.param([" một ", "hai\n"], 5, ("một", "hai"), id="stripped"),
        pytest.param(["một", "  ", ""], 5, ("một",), id="blanks dropped"),
        pytest.param(["một", " một "], 5, ("một",), id="repeats dropped"),
        pytest.param(
            ["hai", "một", "hai"], 5, ("hai", "một"), id="repeats keep first place"
        ),
        pytest.param(["một", "hai", "ba"], 2, ("một", "hai"), id="cut to max_queries"),
        pytest.param(
            ["", "một", " một", "hai", "ba"],
            2,
            ("một", "hai"),
            id="cut after dropping",
        ),
    ],
)
def test_the_engine_normalizes_a_rewriters_reply_instead_of_refusing_it(
    texts: list[str], max_queries: int, kept: tuple[str, ...]
) -> None:
    engine = multi_engine(ScriptedRewriter(texts, max_queries=max_queries))

    result = engine.prepare(REWORDED_BRANCH.take()).execute(
        QUERY, limit=5, where=PUBLIC
    )

    assert result.rewrites == {"rewordings": kept}
    assert result.failed_rewrites == {}


def test_only_the_texts_kept_are_searched_and_their_positions_count_them() -> None:
    embedder = SpyEmbedder()
    rewriter = ScriptedRewriter(["", "một", "một", "hai", "ba"], max_queries=2)

    found = run(
        REWORDED_BRANCH.take(), engine=multi_engine(rewriter, embedder=embedder)
    )

    embedded = [text for kind, texts in embedder.calls for text in texts]
    assert sorted(embedded) == ["hai", "một"]
    # Positions index result.rewrites, not the reply as the rewriter gave it
    assert {entry.query for entry in found} == {
        Rewritten(rewriter="rewordings", position=0),
        Rewritten(rewriter="rewordings", position=1),
    }


# Building and preparing a multi-query statement


def test_with_multi_query_after_with_single_query_is_refused() -> None:
    with pytest.raises(StatementError, match="already searches with a rewrite"):
        chunks.with_single_query(rewritten_by="hyde").with_multi_query(
            rewritten_by="rewordings"
        )


@pytest.mark.parametrize("name", ["", "   "])
def test_with_multi_query_needs_a_rewriter_name(name: str) -> None:
    with pytest.raises(ValueError, match="rewritten_by"):
        chunks.with_multi_query(rewritten_by=name)


def test_a_multi_query_rewriter_name_is_stripped() -> None:
    assert chunks.with_multi_query(rewritten_by=" rewordings ").stages == (
        WithMultiQuery(rewritten_by="rewordings"),
    )


def test_a_multi_query_statement_is_written_as_its_steps() -> None:
    assert str(REWORDED_BRANCH.take()) == (
        "search('chunks').with_multi_query(rewritten_by='rewordings')"
        ".retrieve(scan('dense', depth=10)).merge(Rrf(k=60)).take()"
    )


def test_a_multi_query_statement_built_by_hand_prepares_as_the_steps_would() -> None:
    by_hand = Statement(
        index="chunks",
        stages=(
            WithMultiQuery(rewritten_by="rewordings"),
            Retrieve(scans=(DENSE,)),
            *REWORDED_BRANCH.take().stages[2:],
        ),
    )

    assert multi_engine().prepare(by_hand).statement == REWORDED_BRANCH.take()


def test_a_multi_query_built_by_hand_after_a_rewrite_is_refused() -> None:
    by_hand = Statement(
        index="chunks",
        stages=(
            WithSingleQuery(rewritten_by="hyde"),
            WithMultiQuery(rewritten_by="rewordings"),
            Retrieve(scans=(DENSE,)),
            *REWORDED_BRANCH.take().stages[2:],
        ),
    )

    with pytest.raises(StatementError):
        multi_engine().prepare(by_hand)


def test_a_multi_query_rewriter_the_engine_didnt_register_is_refused() -> None:
    engine = multi_engine()
    statement = (
        chunks.with_multi_query(rewritten_by="variants")
        .retrieve(DENSE)
        .merge(Rrf())
        .take()
    )

    with pytest.raises(StatementError, match="'variants'.*registered: 'rewordings'"):
        engine.prepare(statement)


def test_one_rewriter_serves_every_step_reading_a_rewrite_and_runs_once() -> None:
    reranker = QuerySpyReranker()
    rewriter = ScriptedRewriter(REWORDINGS)
    engine = rewriting_engine(
        query_rewriters={"rewordings": rewriter}, reranker=reranker
    )
    single = chunks.with_single_query(rewritten_by="rewordings").retrieve(TITLE)
    statement = (
        union(single, REWORDED_BRANCH)
        .merge(Rrf())
        .rerank("spy", query_rewritten_by="rewordings")
        .take()
    )

    result = engine.prepare(statement).execute(QUERY, limit=5, where=PUBLIC)

    assert rewriter.queries == [QUERY]
    assert reranker.queries == [REWORDINGS[0]]
    # B: "title" with the main text, then "dense" with each text
    first = Rewritten(rewriter="rewordings", position=0)
    second = Rewritten(rewriter="rewordings", position=1)
    assert found_in_order(result, B.text) == [
        ("title", first),
        ("dense", first),
        ("dense", second),
    ]


def test_a_multi_query_rewriter_in_a_union_branch_is_checked_when_prepared() -> None:
    engine = multi_engine()
    variants = chunks.with_multi_query(rewritten_by="variants").retrieve(DENSE)
    statement = union(ASKED_BRANCH, variants).merge(Rrf()).take()

    with pytest.raises(StatementError, match="'variants'"):
        engine.prepare(statement)


# The most candidates a statement can find


@pytest.mark.parametrize(
    ("statement", "candidates"),
    [
        pytest.param(ASKED_BRANCH.take(), 10, id="one text"),
        pytest.param(HYDE_BRANCH.take(), 10, id="a rewrite: one text"),
        pytest.param(
            chunks.with_single_query(rewritten_by="rewordings").retrieve(DENSE).take(),
            10,
            id="several texts read as one",
        ),
        pytest.param(REWORDED_BRANCH.take(), 30, id="up to three texts"),
        pytest.param(
            REWORDED.retrieve(DENSE, scan("title", depth=5)).merge(Rrf()).take(),
            45,
            id="three texts, two scans",
        ),
        pytest.param(
            union(ASKED_BRANCH, REWORDED.retrieve(DENSE)).merge(Rrf()).take(),
            40,
            id="a union: each branch its own texts",
        ),
        pytest.param(
            union(
                REWORDED.retrieve(DENSE),
                chunks.with_multi_query(rewritten_by="variants").retrieve(DENSE),
            )
            .merge(Rrf())
            .take(),
            50,
            id="each rewriter its own max_queries",
        ),
    ],
)
def test_the_most_candidates_count_every_text_each_rewriter_may_keep(
    statement: Statement, candidates: int
) -> None:
    engine = rewriting_engine(
        query_rewriters={
            "hyde": ScriptedRewriter(max_queries=1),
            "rewordings": ScriptedRewriter(REWORDINGS, max_queries=3),
            "variants": ScriptedRewriter(REWORDINGS, max_queries=2),
        },
    )

    assert engine.prepare(statement).max_candidates == candidates
