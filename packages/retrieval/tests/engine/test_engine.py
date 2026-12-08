import dataclasses
import math
import re
import uuid
from collections.abc import Iterable, Mapping, Sequence
from typing import Any, ClassVar

import pytest

from salemdex_retrieval.chunks import Chunk, EmbeddedChunk, Hit
from salemdex_retrieval.embedders.fake import FakeDenseEmbedder
from salemdex_retrieval.embedders.protocol import (
    DenseBinding,
    SparseBinding,
    embed_chunks,
)
from salemdex_retrieval.engine.engine import Engine, PreparedStatement
from salemdex_retrieval.engine.results import AsAsked, Found, Fused, Passage, Reranked
from salemdex_retrieval.engine.sources import (
    RegisteredScan,
    SearchableIndex,
    VectorScan,
)
from salemdex_retrieval.engine.stages import Retrieve, Rrf, Take, scan
from salemdex_retrieval.engine.statements import Statement, search, union
from salemdex_retrieval.engine.validity import AlwaysValid, Validity
from salemdex_retrieval.errors import SchemaMismatchError, StatementError
from salemdex_retrieval.filters import Everything, Filter, and_, not_
from salemdex_retrieval.index.in_memory import InMemoryIndex
from salemdex_retrieval.index.protocol import Index
from salemdex_retrieval.rerankers.protocol import Reranker
from salemdex_retrieval.schema import One, Schema
from salemdex_retrieval.vectors import Dense, Sparse, Vector, VectorQuery

SIZE = 16


class Chunks(Schema):
    group = One(str, indexed=True)
    dense = Dense(size=SIZE, distance="cosine")
    title = Dense(size=SIZE, distance="cosine")


class Other(Schema):
    group = One(str, indexed=True)
    dense = Dense(size=SIZE, distance="cosine")


PUBLIC = Chunks.group.eq("public")
DENSE = scan("dense", depth=10)
TITLE = scan("title", depth=10)


def build_chunk(text: str, *, group: str = "public") -> Chunk:
    """Return a chunk of `group` whose embedded text is `text` with a heading."""
    return Chunk(
        id=uuid.uuid4(),
        text=text,
        embedded_text=f"Điều 1. {text}",
        field_values=[Chunks.group.value(group)],
    )


A, B, C, D = (build_chunk(text) for text in ["a", "b", "c", "d"])


# Fakes that record what the engine asks of them


class SpyEmbedder(FakeDenseEmbedder):
    """A fake embedder recording what it embedded, as queries or as passages."""

    def __init__(self) -> None:
        super().__init__(size=SIZE)
        self.calls: list[tuple[str, list[str]]] = []

    def embed_queries(self, texts: Sequence[str]) -> list[list[float]]:
        self.calls.append(("queries", list(texts)))
        return super().embed_queries(texts)

    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
        self.calls.append(("passages", list(texts)))
        return super().embed_passages(texts)


class ScriptedIndex:
    """An index of `schema` returning fixed hits per vector, whatever the query, and
    recording each search."""

    def __init__(
        self, hits: dict[Vector, list[Hit]], *, schema: type[Schema] = Chunks
    ) -> None:
        self.hits = hits
        self._schema = schema
        self.searches: list[tuple[Vector, Filter, int]] = []

    @property
    def schema(self) -> type[Schema]:
        return self._schema

    def search(self, query: VectorQuery, *, where: Filter, limit: int) -> list[Hit]:
        self.searches.append((query.vector, where, limit))
        return self.hits.get(query.vector, [])[:limit]

    def put(self, embedded_chunks: Iterable[EmbeddedChunk]) -> None:
        raise NotImplementedError

    def find(self, *, where: Filter) -> list[Chunk]:
        raise NotImplementedError

    def delete(self, *, where: Filter) -> None:
        raise NotImplementedError

    def replace(self, *, where: Filter, with_: Iterable[EmbeddedChunk]) -> None:
        raise NotImplementedError


class SpyValidity:
    """A validity check dropping chosen chunks, from a chosen call on, and recording
    the ids it's asked about."""

    def __init__(self, *drop: Chunk, from_call: int = 1) -> None:
        self.drop = {chunk.id for chunk in drop}
        self.from_call = from_call
        self.calls: list[list[uuid.UUID]] = []

    def valid_ids(self, chunks: Sequence[Chunk]) -> set[uuid.UUID]:
        self.calls.append([chunk.id for chunk in chunks])
        dropped = self.drop if len(self.calls) >= self.from_call else set()
        return {chunk.id for chunk in chunks} - dropped


class SpyReranker:
    """A reranker scoring texts from a table (0.0 otherwise), recording what it reads."""

    def __init__(self, scores: dict[str, float] | None = None) -> None:
        self.scores = scores or {}
        self.texts: list[list[str]] = []

    def score(self, query: str, texts: Sequence[str]) -> Sequence[float]:
        self.texts.append(list(texts))
        return [self.scores.get(text, 0.0) for text in texts]


def scripted(**hits_by_vector: list[Chunk]) -> ScriptedIndex:
    """Return an index giving each named vector's chunks, scored 0.9, 0.8, …"""
    return ScriptedIndex(
        {
            Chunks.vectors()[name]: [
                Hit(chunk=chunk, score=round(0.9 - 0.1 * position, 1))
                for position, chunk in enumerate(chunks)
            ]
            for name, chunks in hits_by_vector.items()
        }
    )


def vector_scan(
    vector: Dense = Chunks.dense, *, embedder: FakeDenseEmbedder | None = None
) -> VectorScan:
    """Return a registered scan searching `vector`."""
    return VectorScan(
        binding=DenseBinding(
            vector=vector, embedder=embedder or FakeDenseEmbedder(size=SIZE)
        ),
    )


def engine_on(
    index: Index,
    scans: Mapping[str, RegisteredScan],
    *,
    validity: Validity | None = None,
    rerankers: Mapping[str, Reranker] | None = None,
) -> Engine:
    """Return an engine registering `index` as "chunks", with `scans` on it."""
    return Engine(
        validity=validity or AlwaysValid(),
        indexes={"chunks": SearchableIndex(index=index, scans=scans)},
        rerankers=rerankers or {},
    )


def build_engine(
    index: Index,
    *,
    validity: Validity | None = None,
    rerankers: Mapping[str, Reranker] | None = None,
    embedder: FakeDenseEmbedder | None = None,
) -> Engine:
    """Return an engine registering `index` as "chunks", with "dense" and "title"."""
    return engine_on(
        index,
        {
            "dense": vector_scan(Chunks.dense, embedder=embedder),
            "title": vector_scan(Chunks.title, embedder=embedder),
        },
        validity=validity,
        rerankers=rerankers,
    )


def run(
    statement: Statement,
    *,
    engine: Engine,
    query: str = "q",
    limit: int | None = 5,
    where: Filter = PUBLIC,
) -> list[Passage]:
    """Prepare `statement` on `engine`, run it once, and return its passages."""
    result = engine.prepare(statement).execute(query, limit=limit, where=where)
    return list(result.passages)


def ids(passages: Iterable[Passage]) -> list[uuid.UUID]:
    """Return the chunk id of each passage, in order."""
    return [passage.chunk.id for passage in passages]


# Building an engine


def chunks_index(index: Index) -> SearchableIndex:
    """Return `index` with the scan "dense" on it."""
    return SearchableIndex(index=index, scans={"dense": vector_scan()})


@pytest.mark.parametrize("name", ["", "  ", " chunks", "chunks\n"])
def test_an_engine_refuses_an_index_name_no_statement_could_give(name: str) -> None:
    # Statements strip their names, so an unstripped one could never be matched
    with pytest.raises(ValueError, match="index's name"):
        Engine(
            validity=AlwaysValid(),
            indexes={name: chunks_index(scripted())},
            rerankers={},
        )


@pytest.mark.parametrize("name", ["", "  ", " bge", "bge\n"])
def test_an_engine_refuses_a_reranker_name_no_statement_could_give(name: str) -> None:
    with pytest.raises(ValueError, match="reranker's name"):
        Engine(validity=AlwaysValid(), indexes={}, rerankers={name: SpyReranker()})


def test_an_engine_refuses_a_name_that_isnt_a_str() -> None:
    with pytest.raises(TypeError, match="index's name"):
        Engine(
            validity=AlwaysValid(),
            indexes={None: chunks_index(scripted())},  # type: ignore[dict-item]
            rerankers={},
        )


def test_changing_the_mappings_given_doesnt_change_what_the_engine_registered() -> None:
    first, second = scripted(dense=[A]), scripted(dense=[B])
    indexes = {"chunks": chunks_index(first)}
    engine = Engine(validity=AlwaysValid(), indexes=indexes, rerankers={})

    indexes["chunks"] = chunks_index(second)

    assert ids(run(search("chunks").retrieve(DENSE).take(), engine=engine)) == [A.id]
    assert second.searches == []


def test_an_engine_cannot_be_changed() -> None:
    engine = build_engine(scripted())

    with pytest.raises(dataclasses.FrozenInstanceError):
        setattr(engine, "_validity", SpyValidity(A))  # noqa: B010


def test_an_engine_exposes_none_of_what_it_registered() -> None:
    # Indexes are reached only through a prepared statement, which adds the filter
    engine = build_engine(scripted())

    # On the instance: a defaulted InitVar leaves its empty default on the class,
    # which holds nothing registered
    for name in ["validity", "indexes", "rerankers", "query_rewriters"]:
        assert name not in vars(engine), name


# Preparing a statement


def test_preparing_gives_a_prepared_statement_holding_the_statement() -> None:
    statement = search("chunks").retrieve(DENSE).take()

    prepared = build_engine(scripted()).prepare(statement)

    assert isinstance(prepared, PreparedStatement)
    assert prepared.statement == statement


def test_preparing_a_statement_built_by_hand_holds_it_as_the_steps_would() -> None:
    # As config might give it: a list, not a tuple
    by_hand = Statement(index="chunks", stages=[Retrieve(scans=(DENSE,)), Take()])  # type: ignore[arg-type]

    prepared = build_engine(scripted()).prepare(by_hand)

    assert prepared.statement == search("chunks").retrieve(DENSE).take()


def test_a_statement_out_of_order_is_refused_when_prepared() -> None:
    statement = Statement(index="chunks", stages=(Take(), Retrieve(scans=(DENSE,))))

    with pytest.raises(StatementError, match="can't follow Query"):
        build_engine(scripted()).prepare(statement)


@pytest.mark.parametrize(
    "statement",
    [
        pytest.param(
            search("chunks").retrieve(scan("sparse", depth=10)).take(),
            id="the only scan",
        ),
        pytest.param(
            search("chunks")
            .retrieve(scan("sparse", depth=10), DENSE)
            .merge(Rrf())
            .take(),
            id="the first of several",
        ),
        pytest.param(
            search("chunks")
            .retrieve(DENSE, scan("sparse", depth=10))
            .merge(Rrf())
            .take(),
            id="a later one",
        ),
    ],
)
def test_a_scan_the_engine_didnt_register_is_refused(statement: Statement) -> None:
    # The message lists what is registered there, so a typo is a one-glance fix
    with pytest.raises(
        StatementError,
        match="scan 'sparse' was not registered on index 'chunks'; "
        "registered there: 'dense', 'title'$",
    ):
        build_engine(scripted()).prepare(statement)


def test_a_reranker_the_engine_didnt_register_is_refused() -> None:
    engine = build_engine(
        scripted(), rerankers={"bge": SpyReranker(), "minilm": SpyReranker()}
    )

    with pytest.raises(
        StatementError,
        match="reranker 'other' was not registered in the engine; "
        "registered: 'bge', 'minilm'$",
    ):
        engine.prepare(search("chunks").retrieve(DENSE).rerank("other").take())


def test_a_reranker_refused_when_none_is_registered_says_so() -> None:
    with pytest.raises(StatementError, match="registered: none$"):
        build_engine(scripted()).prepare(
            search("chunks").retrieve(DENSE).rerank("bge").take()
        )


def test_an_index_the_engine_didnt_register_is_refused() -> None:
    with pytest.raises(
        StatementError,
        match="index 'entries' was not registered in the engine; registered: 'chunks'$",
    ):
        build_engine(scripted()).prepare(search("entries").retrieve(DENSE).take())


def test_a_scan_registered_on_another_index_is_refused() -> None:
    # A statement's candidates are chunks of its one index, so only that index's
    # scans may find them
    engine = Engine(
        validity=AlwaysValid(),
        indexes={
            "chunks": chunks_index(scripted()),
            "entries": SearchableIndex(
                index=scripted(), scans={"elsewhere": vector_scan(Chunks.title)}
            ),
        },
        rerankers={},
    )
    statement = (
        search("chunks")
        .retrieve(DENSE, scan("elsewhere", depth=10))
        .merge(Rrf())
        .take()
    )

    with pytest.raises(
        StatementError,
        match="'elsewhere' was not registered on index 'chunks'; "
        "registered there: 'dense'$",
    ):
        engine.prepare(statement)


def test_a_statement_reads_only_the_index_it_names() -> None:
    chunks, entries = scripted(dense=[A]), scripted(dense=[B])
    engine = Engine(
        validity=AlwaysValid(),
        indexes={"chunks": chunks_index(chunks), "entries": chunks_index(entries)},
        rerankers={},
    )

    passages = run(search("entries").retrieve(DENSE).take(), engine=engine)

    assert ids(passages) == [B.id]
    assert chunks.searches == []


def test_a_filter_is_checked_against_the_schema_of_the_index_named() -> None:
    # Each index has its own schema; `where` must fit the one the statement reads
    engine = Engine(
        validity=AlwaysValid(),
        indexes={
            "chunks": chunks_index(scripted(dense=[A])),
            "other": SearchableIndex(
                index=ScriptedIndex({}, schema=Other),
                scans={"dense": vector_scan(Other.dense)},
            ),
        },
        rerankers={},
    )
    prepared = engine.prepare(search("other").retrieve(DENSE).take())

    with pytest.raises(SchemaMismatchError, match="not in schema Other"):
        prepared.execute("q", limit=5, where=PUBLIC)


def test_a_retrieve_searching_one_vector_under_two_names_is_refused() -> None:
    # The shallower list would be the start of the deeper one, counted twice by fusion
    index = scripted()
    engine = engine_on(index, {"dense": vector_scan(), "dense_again": vector_scan()})
    statement = (
        search("chunks")
        .retrieve(DENSE, scan("dense_again", depth=50))
        .merge(Rrf())
        .take()
    )

    with pytest.raises(StatementError, match="search vector 'dense'"):
        engine.prepare(statement)


def test_a_refused_statement_calls_no_model_and_reads_no_index() -> None:
    embedder, reranker, index = SpyEmbedder(), SpyReranker(), scripted(dense=[A])
    engine = build_engine(index, embedder=embedder, rerankers={"bge": reranker})

    with pytest.raises(StatementError):
        engine.prepare(search("chunks").retrieve(DENSE).rerank("other").take())

    assert embedder.calls == []
    assert reranker.texts == []
    assert index.searches == []


# A prepared statement: built only by prepare, never changed


def test_a_prepared_statement_cannot_be_built_but_by_prepare() -> None:
    with pytest.raises(TypeError, match=re.escape("engine.prepare(statement)")):
        PreparedStatement()


def test_a_prepared_statement_cannot_be_changed() -> None:
    prepared = build_engine(scripted()).prepare(search("chunks").retrieve(DENSE).take())
    unchecked = Statement(
        index="chunks", stages=(Retrieve(scans=(scan("sparse", depth=10),)), Take())
    )

    # Refused by mypy too: `statement` is a read-only property
    with pytest.raises(AttributeError, match="can't be changed"):
        prepared.statement = unchecked  # type: ignore[misc]


def test_a_prepared_statement_cannot_be_copied_with_another_statement() -> None:
    # `dataclasses.replace` would build a copy that skipped the checks
    prepared = build_engine(scripted()).prepare(search("chunks").retrieve(DENSE).take())

    with pytest.raises(TypeError):
        dataclasses.replace(prepared, statement=search("chunks").retrieve(TITLE).take())  # type: ignore[type-var]


def test_one_prepared_statement_runs_for_every_query_limit_and_filter() -> None:
    embedder, index = SpyEmbedder(), scripted(dense=[A, B, C])
    prepared = build_engine(index, embedder=embedder).prepare(
        search("chunks").retrieve(DENSE).take()
    )

    first = prepared.execute("first", limit=1, where=PUBLIC).passages
    second = prepared.execute("second", limit=3, where=Everything()).passages

    assert ids(first) == [A.id]
    assert ids(second) == [A.id, B.id, C.id]
    assert [texts for _, texts in embedder.calls] == [["first"], ["second"]]
    assert [where for _, where, _ in index.searches] == [PUBLIC, Everything()]


# Running: the inputs, checked before any model is called or any index is read


@pytest.mark.parametrize(
    ("inputs", "error", "message"),
    [
        pytest.param({"query": "  "}, ValueError, "query", id="an empty query"),
        pytest.param(
            {"query": None}, TypeError, "query", id="a query that isn't a str"
        ),
        pytest.param({"limit": 0}, ValueError, "limit", id="a zero limit"),
        pytest.param({"limit": True}, ValueError, "limit", id="a bool limit"),
        pytest.param(
            # What comparing a field with == gives, since fields don't define __eq__
            {"where": Chunks.group == "public"},  # type: ignore[comparison-overlap]
            TypeError,
            "execute: bool is not a valid Filter",
            id="a comparison as the filter",
        ),
        pytest.param(
            {"where": None},
            TypeError,
            "execute: NoneType is not a valid Filter",
            id="no filter",
        ),
        pytest.param(
            {"where": Other.group.eq("public")},
            SchemaMismatchError,
            "not in schema Chunks",
            id="a filter of another schema",
        ),
        pytest.param(
            {"where": and_(PUBLIC, not_(Other.group.eq("hr")))},
            SchemaMismatchError,
            "not in schema Chunks",
            id="a filter nesting another schema's field after a fitting one",
        ),
    ],
)
def test_wrong_inputs_are_refused_before_any_model_or_index_is_used(
    inputs: dict[str, Any], error: type[Exception], message: str
) -> None:
    embedder, index = SpyEmbedder(), scripted(dense=[A])
    prepared = build_engine(index, embedder=embedder).prepare(
        search("chunks").retrieve(DENSE).take()
    )
    given: dict[str, Any] = {"query": "q", "limit": 5, "where": PUBLIC, **inputs}

    with pytest.raises(error, match=re.escape(message)):
        prepared.execute(**given)

    assert embedder.calls == []
    assert index.searches == []


def test_the_query_is_stripped_before_it_is_embedded() -> None:
    embedder = SpyEmbedder()

    run(
        search("chunks").retrieve(DENSE).take(),
        engine=build_engine(scripted(), embedder=embedder),
        query=" q\n",
    )

    assert embedder.calls == [("queries", ["q"])]


# The filter: inside every scan's search


def test_a_hidden_chunk_never_appears_even_when_it_matches_best() -> None:
    hidden = build_chunk("thời hạn nộp hồ sơ", group="finance")
    visible = build_chunk("lương cơ bản")
    embedder = FakeDenseEmbedder(size=SIZE)
    index = InMemoryIndex(schema=Chunks)
    index.put(
        embed_chunks(
            [hidden, visible],
            bindings=[
                DenseBinding(vector=Chunks.dense, embedder=embedder),
                DenseBinding(vector=Chunks.title, embedder=embedder),
            ],
        )
    )

    passages = run(
        search("chunks").retrieve(DENSE).take(),
        engine=build_engine(index),
        query="thời hạn nộp hồ sơ",
    )

    assert ids(passages) == [visible.id]


def test_every_scan_searches_with_the_filter() -> None:
    index = scripted(dense=[A], title=[B])

    run(
        search("chunks").retrieve(DENSE, TITLE).merge(Rrf()).take(),
        engine=build_engine(index),
    )

    assert [where for _, where, _ in index.searches] == [PUBLIC, PUBLIC]


def test_everything_as_the_filter_reaches_every_scan_as_it_is() -> None:
    index = scripted(dense=[A], title=[B])

    run(
        search("chunks").retrieve(DENSE, TITLE).merge(Rrf()).take(),
        engine=build_engine(index),
        where=Everything(),
    )

    assert [where for _, where, _ in index.searches] == [Everything(), Everything()]


# Retrieve


def test_each_scan_searches_its_own_vector_to_its_depth() -> None:
    index = scripted()

    run(
        search("chunks")
        .retrieve(scan("dense", depth=50), scan("title", depth=20))
        .merge(Rrf())
        .take(),
        engine=build_engine(index),
    )

    assert [(vector, limit) for vector, _, limit in index.searches] == [
        (Chunks.dense, 50),
        (Chunks.title, 20),
    ]


def test_the_query_is_embedded_by_embed_queries_not_as_a_passage() -> None:
    embedder = SpyEmbedder()

    run(
        search("chunks").retrieve(DENSE).take(),
        engine=build_engine(scripted(), embedder=embedder),
    )

    assert [kind for kind, _ in embedder.calls] == ["queries"]


def test_an_embedder_giving_no_row_for_the_query_is_refused() -> None:
    class Silent(FakeDenseEmbedder):
        def embed_queries(self, texts: Sequence[str]) -> list[list[float]]:
            return []

    with pytest.raises(ValueError, match="returned 0 rows for one query"):
        run(
            search("chunks").retrieve(DENSE).take(),
            engine=build_engine(scripted(), embedder=Silent(size=SIZE)),
        )


def test_one_scan_gives_its_hits_in_order_each_found_by_it() -> None:
    passages = run(
        search("chunks").retrieve(DENSE).take(),
        engine=build_engine(scripted(dense=[A, B, C])),
    )

    assert ids(passages) == [A.id, B.id, C.id]
    assert [passage.trail for passage in passages] == [
        (Found(scan="dense", query=AsAsked(), rank=1, score=0.9),),
        (Found(scan="dense", query=AsAsked(), rank=2, score=0.8),),
        (Found(scan="dense", query=AsAsked(), rank=3, score=0.7),),
    ]


def test_the_trail_names_each_scan_as_the_engine_registered_it() -> None:
    # The name, not the vector: two engines may register one vector differently
    index = scripted(dense=[A])
    engine = engine_on(index, {"semantic": vector_scan()})

    [passage] = run(
        search("chunks").retrieve(scan("semantic", depth=10)).take(), engine=engine
    )

    assert passage.trail == (
        Found(scan="semantic", query=AsAsked(), rank=1, score=0.9),
    )


# Validity: where candidates enter, and again before take


def test_a_chunk_validity_drops_at_retrieve_never_appears() -> None:
    passages = run(
        search("chunks").retrieve(DENSE).take(),
        engine=build_engine(scripted(dense=[A, B, C]), validity=SpyValidity(B)),
    )

    assert ids(passages) == [A.id, C.id]


def test_found_ranks_are_the_scans_own_whatever_validity_drops() -> None:
    passages = run(
        search("chunks").retrieve(DENSE).take(),
        engine=build_engine(scripted(dense=[A, B, C]), validity=SpyValidity(B)),
    )

    assert [passage.trail[0].rank for passage in passages] == [1, 3]


def test_a_stale_chunk_is_never_reranked() -> None:
    reranker = SpyReranker()
    engine = build_engine(
        scripted(dense=[A, B]), validity=SpyValidity(B), rerankers={"spy": reranker}
    )

    run(search("chunks").retrieve(DENSE).rerank("spy").take(), engine=engine)

    assert reranker.texts == [[A.embedded_text]]


def test_a_chunk_turning_invalid_during_the_search_never_appears() -> None:
    # Valid when retrieved, deleted before the final gate
    passages = run(
        search("chunks").retrieve(DENSE).take(),
        engine=build_engine(
            scripted(dense=[A, B]), validity=SpyValidity(A, from_call=2)
        ),
    )

    assert ids(passages) == [B.id]


def test_validity_is_asked_once_per_gate_however_many_scans() -> None:
    validity = SpyValidity()
    engine = build_engine(
        scripted(dense=[A, B], title=[C]),
        validity=validity,
        rerankers={"spy": SpyReranker()},
    )

    run(
        search("chunks").retrieve(DENSE, TITLE).merge(Rrf()).rerank("spy").take(),
        engine=engine,
    )

    assert len(validity.calls) == 2


def test_a_chunk_several_scans_found_is_asked_about_once() -> None:
    validity = SpyValidity()
    engine = build_engine(scripted(dense=[A, B], title=[B, A]), validity=validity)

    run(search("chunks").retrieve(DENSE, TITLE).merge(Rrf()).take(), engine=engine)

    assert sorted(validity.calls[0]) == sorted([A.id, B.id])


def test_validity_isnt_asked_when_nothing_was_found() -> None:
    validity = SpyValidity()

    passages = run(
        search("chunks").retrieve(DENSE).take(),
        engine=build_engine(scripted(), validity=validity),
    )

    assert passages == []
    assert validity.calls == []


# Merge


def test_merging_ranks_by_rrf_over_the_lists_that_have_each_chunk() -> None:
    passages = run(
        search("chunks").retrieve(DENSE, TITLE).merge(Rrf(k=60)).take(),
        engine=build_engine(scripted(dense=[A, B], title=[C, A])),
    )

    assert ids(passages) == [A.id, C.id, B.id]
    assert [passage.score for passage in passages] == pytest.approx(
        [1 / 61 + 1 / 62, 1 / 61, 1 / 62]
    )


def test_a_merged_trail_holds_each_scan_that_found_it_then_the_fusion() -> None:
    [first, *_] = run(
        search("chunks").retrieve(DENSE, TITLE).merge(Rrf(k=60)).take(),
        engine=build_engine(scripted(dense=[A, B], title=[C, A])),
    )

    assert first.trail == (
        Found(scan="dense", query=AsAsked(), rank=1, score=0.9),
        Found(scan="title", query=AsAsked(), rank=2, score=0.8),
        # Summed as the engine does, in list order, so the floats match exactly
        Fused(rank=1, score=1 / 61 + 1 / 62),
    )


def test_fusion_ties_keep_the_order_of_first_appearance() -> None:
    passages = run(
        search("chunks").retrieve(DENSE, TITLE).merge(Rrf()).take(),
        engine=build_engine(scripted(dense=[A], title=[B])),
    )

    assert ids(passages) == [A.id, B.id]


# Rerank


def test_a_rerank_scores_every_candidate_by_its_embedded_text() -> None:
    reranker = SpyReranker()
    engine = build_engine(scripted(dense=[A, B, C]), rerankers={"spy": reranker})

    run(search("chunks").retrieve(DENSE).rerank("spy").take(), engine=engine, limit=1)

    assert reranker.texts == [[A.embedded_text, B.embedded_text, C.embedded_text]]


def test_a_rerank_orders_by_its_scores_and_adds_them_to_the_trail() -> None:
    reranker = SpyReranker({C.embedded_text: 0.95, A.embedded_text: 0.5})
    engine = build_engine(scripted(dense=[A, B, C]), rerankers={"spy": reranker})

    passages = run(search("chunks").retrieve(DENSE).rerank("spy").take(), engine=engine)

    assert ids(passages) == [C.id, A.id, B.id]
    assert [passage.trail[-1] for passage in passages] == [
        Reranked(rank=1, score=0.95, query=AsAsked()),
        Reranked(rank=2, score=0.5, query=AsAsked()),
        Reranked(rank=3, score=0.0, query=AsAsked()),
    ]


def test_each_rerank_uses_the_reranker_its_name_was_registered_for() -> None:
    first = SpyReranker({A.embedded_text: 0.1, B.embedded_text: 0.9})
    second = SpyReranker()
    engine = build_engine(
        scripted(dense=[A, B]), rerankers={"first": first, "second": second}
    )

    run(
        search("chunks").retrieve(DENSE).rerank("first").rerank("second").take(),
        engine=engine,
    )

    # The second reads the first's order
    assert first.texts == [[A.embedded_text, B.embedded_text]]
    assert second.texts == [[B.embedded_text, A.embedded_text]]


def test_rerank_ties_keep_their_earlier_order() -> None:
    engine = build_engine(scripted(dense=[A, B, C]), rerankers={"spy": SpyReranker()})

    passages = run(search("chunks").retrieve(DENSE).rerank("spy").take(), engine=engine)

    assert ids(passages) == [A.id, B.id, C.id]


def test_a_reranker_giving_a_score_that_isnt_finite_is_refused() -> None:
    reranker = SpyReranker({A.embedded_text: math.nan})
    engine = build_engine(scripted(dense=[A]), rerankers={"spy": reranker})

    with pytest.raises(ValueError, match="finite"):
        run(search("chunks").retrieve(DENSE).rerank("spy").take(), engine=engine)


# Take


def test_take_keeps_the_best_limit() -> None:
    passages = run(
        search("chunks").retrieve(DENSE).take(),
        engine=build_engine(scripted(dense=[A, B, C, D])),
        limit=2,
    )

    assert ids(passages) == [A.id, B.id]


def test_take_fills_its_limit_past_a_chunk_the_final_gate_drops() -> None:
    passages = run(
        search("chunks").retrieve(DENSE).take(),
        engine=build_engine(
            scripted(dense=[A, B, C]), validity=SpyValidity(A, from_call=2)
        ),
        limit=2,
    )

    assert ids(passages) == [B.id, C.id]


def test_take_without_a_limit_keeps_every_candidate_past_the_final_gate() -> None:
    found = [build_chunk(str(number)) for number in range(30)]
    dropped = found[7]

    passages = run(
        search("chunks").retrieve(scan("dense", depth=50)).take(),
        engine=build_engine(
            scripted(dense=found), validity=SpyValidity(dropped, from_call=2)
        ),
        limit=None,
    )

    assert ids(passages) == [chunk.id for chunk in found if chunk is not dropped]


# Union: branches side by side


def test_a_union_of_one_scan_branches_ranks_as_one_retrieve_of_both_scans() -> None:
    engine = build_engine(scripted(dense=[A, B], title=[C, A]))
    chunks = search("chunks")

    by_union = run(
        union(chunks.retrieve(DENSE), chunks.retrieve(TITLE)).merge(Rrf()).take(),
        engine=engine,
    )
    by_retrieve = run(chunks.retrieve(DENSE, TITLE).merge(Rrf()).take(), engine=engine)

    assert by_union == by_retrieve


def test_a_branch_of_unmerged_lists_adds_each_of_them_to_the_union() -> None:
    # dense [A, B], title [B], title [B]: B gets three votes
    passages = run(
        union(search("chunks").retrieve(DENSE, TITLE), search("chunks").retrieve(TITLE))
        .merge(Rrf(k=60))
        .take(),
        engine=build_engine(scripted(dense=[A, B], title=[B])),
    )

    assert ids(passages) == [B.id, A.id]
    assert passages[0].score == pytest.approx(1 / 62 + 1 / 61 + 1 / 61)


def test_merging_inside_a_branch_makes_it_one_list_of_the_union() -> None:
    # (dense, title) merged to [B, A], then title [B]: B gets two votes
    passages = run(
        union(
            search("chunks").retrieve(DENSE, TITLE).merge(Rrf(k=60)),
            search("chunks").retrieve(TITLE),
        )
        .merge(Rrf(k=60))
        .take(),
        engine=build_engine(scripted(dense=[A, B], title=[B])),
    )

    assert ids(passages) == [B.id, A.id]
    assert passages[0].score == pytest.approx(1 / 61 + 1 / 61)


def test_a_nested_union_ranks_as_one_union_of_all_its_branches() -> None:
    engine = build_engine(
        scripted(dense=[A, B], title=[C, A]), rerankers={"spy": SpyReranker()}
    )
    dense = search("chunks").retrieve(DENSE)
    title = search("chunks").retrieve(TITLE)
    reranked = search("chunks").retrieve(DENSE).rerank("spy")

    nested = run(
        union(union(dense, title), reranked).merge(Rrf()).take(), engine=engine
    )
    flat = run(union(dense, title, reranked).merge(Rrf()).take(), engine=engine)

    assert nested == flat


def test_a_rerank_inside_a_branch_scores_only_that_branchs_candidates() -> None:
    reranker = SpyReranker()
    engine = build_engine(
        scripted(dense=[A, B], title=[C]), rerankers={"spy": reranker}
    )

    run(
        union(
            search("chunks").retrieve(DENSE).rerank("spy"),
            search("chunks").retrieve(TITLE),
        )
        .merge(Rrf())
        .take(),
        engine=engine,
    )

    assert reranker.texts == [[A.embedded_text, B.embedded_text]]


def test_a_stale_chunk_is_never_reranked_inside_a_branch() -> None:
    reranker = SpyReranker()
    engine = build_engine(
        scripted(dense=[A, B], title=[C]),
        validity=SpyValidity(B),
        rerankers={"spy": reranker},
    )

    passages = run(
        union(
            search("chunks").retrieve(DENSE).rerank("spy"),
            search("chunks").retrieve(TITLE),
        )
        .merge(Rrf())
        .take(),
        engine=engine,
    )

    assert reranker.texts == [[A.embedded_text]]
    assert B.id not in ids(passages)


def test_each_branchs_retrieve_asks_validity_once_then_take_asks_again() -> None:
    validity = SpyValidity()
    engine = build_engine(scripted(dense=[A, B], title=[C]), validity=validity)

    run(
        union(search("chunks").retrieve(DENSE), search("chunks").retrieve(TITLE))
        .merge(Rrf())
        .take(),
        engine=engine,
    )

    assert validity.calls == [[A.id, B.id], [C.id], [A.id, C.id, B.id]]


@pytest.mark.parametrize(
    ("branch", "message"),
    [
        pytest.param(
            search("chunks").retrieve(scan("sparse", depth=10)),
            "scan 'sparse' was not registered on index 'chunks'",
            id="a scan",
        ),
        pytest.param(
            search("chunks").retrieve(DENSE).rerank("missing"),
            "reranker 'missing' was not registered",
            id="a reranker",
        ),
    ],
)
def test_a_name_the_engine_didnt_register_is_refused_inside_a_branch(
    branch: Any, message: str
) -> None:
    statement = union(search("chunks").retrieve(TITLE), branch).merge(Rrf()).take()

    with pytest.raises(StatementError, match=message):
        build_engine(scripted()).prepare(statement)


def test_one_vector_searched_twice_in_a_branchs_retrieve_is_refused() -> None:
    statement = (
        union(
            search("chunks").retrieve(TITLE),
            search("chunks")
            .retrieve(DENSE, scan("dense_again", depth=10))
            .merge(Rrf()),
        )
        .merge(Rrf())
        .take()
    )
    engine = engine_on(
        scripted(),
        {
            "dense": vector_scan(Chunks.dense),
            "dense_again": vector_scan(Chunks.dense),
            "title": vector_scan(Chunks.title),
        },
    )

    with pytest.raises(StatementError, match="search vector 'dense'"):
        engine.prepare(statement)


def test_two_branches_may_each_search_the_same_vector() -> None:
    # Different retrieves; only identical branches are refused
    statement = (
        union(
            search("chunks").retrieve(DENSE),
            search("chunks").retrieve(scan("dense", depth=3)),
        )
        .merge(Rrf())
        .take()
    )

    assert build_engine(scripted()).prepare(statement).statement == statement


# Sparse scans: the same frame, a sparse binding


class Hybrid(Schema):
    group = One(str, indexed=True)
    dense = Dense(size=256, distance="cosine")
    terms = Sparse(modifier="none")


class WordCounter:
    """A sparse embedder counting words: a passage weighs each word by its count, a
    query by 1, and a word's id is its place in a fixed vocabulary.

    "fee" counts as "interest", as a learned model's expansion would, so a query can
    reach a chunk that dense search, reading words only, ranks lower.
    """

    VOCABULARY = ("annual", "leave", "days", "late", "payment", "interest", "scope")
    SYNONYMS: ClassVar[dict[str, str]] = {"fee": "interest"}

    def __init__(self) -> None:
        self.query_batches: list[list[str]] = []

    def embed_queries(self, texts: Sequence[str]) -> list[dict[int, float]]:
        self.query_batches.append(list(texts))
        return [dict.fromkeys(self._ids(text), 1.0) for text in texts]

    def embed_passages(self, texts: Sequence[str]) -> list[dict[int, float]]:
        counts: list[dict[int, float]] = []
        for text in texts:
            weights: dict[int, float] = {}
            for word_id in self._ids(text):
                weights[word_id] = weights.get(word_id, 0.0) + 1.0
            counts.append(weights)
        return counts

    def _ids(self, text: str) -> list[int]:
        words = [
            self.SYNONYMS.get(word, word) for word in re.findall(r"\w+", text.lower())
        ]
        return [
            self.VOCABULARY.index(word) for word in words if word in self.VOCABULARY
        ]


LEAVE = "Annual leave is twelve days, and leave days carry over"
LATE = "Late payment is charged interest"
SCOPE = "Scope of application"


def hybrid_engine(*, counter: WordCounter | None = None) -> tuple[Engine, list[Chunk]]:
    """Return an engine registering "dense" and "terms" over one in-memory index of
    the three texts, and the chunks in it."""
    dense = DenseBinding(vector=Hybrid.dense, embedder=FakeDenseEmbedder(size=256))
    terms = SparseBinding(vector=Hybrid.terms, embedder=counter or WordCounter())
    chunks = [
        Chunk(id=uuid.uuid4(), text=text, field_values=[Hybrid.group.value("public")])
        for text in [LEAVE, LATE, SCOPE]
    ]
    index = InMemoryIndex(schema=Hybrid)
    index.put(embed_chunks(chunks, bindings=[dense, terms]))
    engine = engine_on(
        index, {"dense": VectorScan(binding=dense), "terms": VectorScan(binding=terms)}
    )
    return engine, chunks


TERMS = scan("terms", depth=10)


def test_a_sparse_scan_embeds_the_query_through_its_binding() -> None:
    counter = WordCounter()
    engine, _ = hybrid_engine(counter=counter)

    run(
        search("chunks").retrieve(TERMS).take(),
        engine=engine,
        query="late payment",
        where=Hybrid.group.eq("public"),
    )

    assert counter.query_batches == [["late payment"]]


def test_a_sparse_scan_finds_only_the_chunks_sharing_the_query_terms() -> None:
    engine, [leave, _, _] = hybrid_engine()

    passages = run(
        search("chunks").retrieve(TERMS).take(),
        engine=engine,
        query="How many leave days do I get?",
        where=Hybrid.group.eq("public"),
    )

    assert ids(passages) == [leave.id]


def test_a_hybrid_statement_fuses_dense_and_sparse_hits_by_rank() -> None:
    engine, [leave, late, scope] = hybrid_engine()
    statement = search("chunks").retrieve(DENSE, TERMS).merge(Rrf()).take()

    query = "twelve fee"
    where = Hybrid.group.eq("public")

    dense_only = run(
        search("chunks").retrieve(DENSE).take(),
        engine=engine,
        query=query,
        where=where,
    )
    fused = run(statement, engine=engine, query=query, where=where)

    # Dense reads "twelve" and ranks `leave` first; only the sparse scan finds `late`
    # (fee counts as interest), and a chunk in both lists outranks one in a single list
    assert ids(dense_only)[0] == leave.id
    assert set(ids(fused)) == {leave.id, late.id, scope.id}
    assert ids(fused)[0] == late.id


@pytest.mark.parametrize("rows", [0, 2])
def test_a_sparse_embedder_giving_other_than_one_mapping_for_the_query_is_refused(
    rows: int,
) -> None:
    class Miscounting(WordCounter):
        def embed_queries(self, texts: Sequence[str]) -> list[dict[int, float]]:
            return [{0: 1.0}] * rows

    engine, _ = hybrid_engine(counter=Miscounting())

    with pytest.raises(
        ValueError, match=f"vector 'terms' returned {rows} rows for one query"
    ):
        run(
            search("chunks").retrieve(TERMS).take(),
            engine=engine,
            where=Hybrid.group.eq("public"),
        )
