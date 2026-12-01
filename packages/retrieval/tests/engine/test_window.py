"""`Take(window=…)`: returning the chunks around each passage's chunk, read once,
after the gate, and `result.stretches`, the same chunks arranged for reading.

Runs on an in-memory index of numbered chunks, each named `<document>.<version>.
<position>`, with a lookup that finds the chunks a query names and a reranker
ranking them in the order it names them, so every test chooses its passages and their
ranks exactly.
"""

import uuid
from collections.abc import Sequence

import pytest

from salemdex_retrieval import (
    Chunk,
    Dense,
    Engine,
    Everything,
    LookupScan,
    One,
    Schema,
    SearchableIndex,
    Window,
    scan,
    search,
)
from salemdex_retrieval.embedders import DenseBinding
from salemdex_retrieval.embedders.fake import FakeDenseEmbedder
from salemdex_retrieval.embedders.protocol import embed_chunks
from salemdex_retrieval.engine import (
    AlwaysValid,
    Found,
    Passage,
    Reranked,
    SearchResult,
    Validity,
)
from salemdex_retrieval.engine.results import AsAsked
from salemdex_retrieval.errors import SchemaMismatchError
from salemdex_retrieval.filters import Filter, and_, not_, or_
from salemdex_retrieval.index.in_memory import InMemoryIndex


class Docs(Schema):
    document = One(str, indexed=True)
    version = One(int, indexed=True)
    position = One(int, indexed=True)
    dense = Dense(size=8, distance="cosine")


class Other(Schema):
    position = One(int)


EMBEDDER = FakeDenseEmbedder(size=8)

# Neighbours share the passage's document and version: the server numbers chunks per
# version, so a window must never mix two versions of a document
WINDOW = Window(
    partition_by=(Docs.document, Docs.version),
    order_by=Docs.position,
    chunks_each_side=1,
)


class CountingIndex(InMemoryIndex):
    """An in-memory index recording how many chunks each `find` returned."""

    def __init__(self) -> None:
        super().__init__(schema=Docs)
        self.finds: list[int] = []

    def find(self, *, where: Filter) -> list[Chunk]:
        found = super().find(where=where)
        self.finds.append(len(found))
        return found


class DroppingValidity:
    """A validity check dropping the chunks named, recording the names it's asked
    about."""

    def __init__(self, *drop: str) -> None:
        self.drop = set(drop)
        self.calls: list[list[str]] = []

    def valid_ids(self, chunks: Sequence[Chunk]) -> set[uuid.UUID]:
        self.calls.append(sorted(chunk.text for chunk in chunks))
        return {chunk.id for chunk in chunks if chunk.text not in self.drop}


class QueryOrder:
    """A reranker ranking the chunks in the order the query names them.

    The lookup alone ranks by chunk id, which `build_chunk` draws at random.
    """

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        named = query.split()
        return [float(len(named) - named.index(text)) for text in texts]


def build_chunk(document: str, version: int, position: int) -> Chunk:
    return Chunk(
        id=uuid.uuid4(),
        text=f"{document}.{version}.{position}",
        field_values=[
            Docs.document.value(document),
            Docs.version.value(version),
            Docs.position.value(position),
        ],
    )


def stored_index(chunks: Sequence[Chunk] | None = None) -> CountingIndex:
    """Return an index of `chunks`; by default, documents a and b, version 1, and a
    version 2 of a, each numbered 0 to 9."""
    if chunks is None:
        chunks = [
            build_chunk(document, version, position)
            for document, version in [("a", 1), ("b", 1), ("a", 2)]
            for position in range(10)
        ]
    index = CountingIndex()
    index.put(
        embed_chunks(
            chunks, bindings=[DenseBinding(vector=Docs.dense, embedder=EMBEDDER)]
        )
    )
    return index


def parse_hits(query: str) -> Filter | None:
    """Read "a.1.3 b.1.7" as the chunks it names: the hits of a lookup."""
    named = [name.split(".") for name in query.split()]
    if not named:
        return None
    return or_(
        *(
            and_(
                Docs.document.eq(document),
                Docs.version.eq(int(version)),
                Docs.position.eq(int(position)),
            )
            for document, version, position in named
        )
    )


def build_engine(index: InMemoryIndex, *, validity: Validity | None = None) -> Engine:
    return Engine(
        validity=validity if validity is not None else AlwaysValid(),
        indexes={
            "docs": SearchableIndex(
                index=index, scans={"lookup": LookupScan(parse_filter=parse_hits)}
            )
        },
        rerankers={"query_order": QueryOrder()},
    )


def take(
    query: str,
    *,
    window: Window | None = WINDOW,
    index: InMemoryIndex | None = None,
    validity: Validity | None = None,
    where: Filter | None = None,
    limit: int = 10,
) -> list[Passage]:
    """Return the passages a lookup of `query` takes with `window`."""
    result = run(
        query,
        window=window,
        index=index,
        validity=validity,
        where=where,
        limit=limit,
    )
    return list(result.passages)


def run(
    query: str,
    *,
    window: Window | None = WINDOW,
    index: InMemoryIndex | None = None,
    validity: Validity | None = None,
    where: Filter | None = None,
    limit: int = 10,
) -> SearchResult:
    """Return the result of a lookup of `query` taken with `window`."""
    engine = build_engine(
        index if index is not None else stored_index(), validity=validity
    )
    prepared = engine.prepare(
        search("docs")
        .retrieve(scan("lookup", depth=10))
        .rerank("query_order")
        .take(window=window)
    )
    return prepared.execute(
        query,
        limit=limit,
        where=where if where is not None else Everything(),
    )


def windows(passages: Sequence[Passage]) -> dict[str, list[str]]:
    """Return each passage's window as names, keyed by its chunk's name."""
    return {
        passage.chunk.text: [chunk.text for chunk in passage.window_chunks]
        for passage in passages
    }


def stretches(result: SearchResult) -> list[tuple[list[str], list[str]]]:
    """Return each stretch as the names of its chunks and of its passages' chunks."""
    return [
        (
            [chunk.text for chunk in stretch.chunks],
            [passage.chunk.text for passage in stretch.passages],
        )
        for stretch in result.stretches
    ]


# What a window holds


def test_without_a_window_each_passage_holds_its_own_chunk_alone() -> None:
    assert windows(take("a.1.3", window=None)) == {"a.1.3": ["a.1.3"]}


def test_a_window_holds_the_passages_chunk_and_its_neighbours_in_order() -> None:
    assert windows(take("a.1.3")) == {"a.1.3": ["a.1.2", "a.1.3", "a.1.4"]}


def test_a_window_holds_as_many_neighbours_each_side_as_asked() -> None:
    wide = Window(
        partition_by=(Docs.document, Docs.version),
        order_by=Docs.position,
        chunks_each_side=2,
    )

    assert windows(take("a.1.5", window=wide)) == {
        "a.1.5": ["a.1.3", "a.1.4", "a.1.5", "a.1.6", "a.1.7"]
    }


def test_a_window_at_the_start_of_a_document_is_shorter() -> None:
    assert windows(take("a.1.0")) == {"a.1.0": ["a.1.0", "a.1.1"]}


def test_a_window_keeps_to_its_passages_document_and_version() -> None:
    # b.1.2 and a.2.2 sit at the same positions, in another document or version
    assert windows(take("a.1.3"))["a.1.3"] == ["a.1.2", "a.1.3", "a.1.4"]


def test_a_window_with_no_partition_runs_across_documents() -> None:
    # The whole index is one sequence, so every chunk at a near position is in it
    across = Window(partition_by=(), order_by=Docs.position, chunks_each_side=1)

    window = windows(take("a.1.0", window=across))["a.1.0"]

    assert sorted(window) == ["a.1.0", "a.1.1", "a.2.0", "a.2.1", "b.1.0", "b.1.1"]
    assert [name.rsplit(".", 1)[1] for name in window] == ["0", "0", "0", "1", "1", "1"]


def test_the_passage_keeps_its_chunk_and_trail() -> None:
    [passage] = take("a.1.3")

    assert passage.chunk.text == "a.1.3"
    assert passage.trail == (
        Found(scan="lookup", query=AsAsked(), rank=1, score=1.0),
        Reranked(rank=1, score=1.0, query=AsAsked()),
    )


# Several passages


def test_far_apart_passages_in_one_document_each_get_their_own_window() -> None:
    assert windows(take("a.1.3 a.1.8")) == {
        "a.1.3": ["a.1.2", "a.1.3", "a.1.4"],
        "a.1.8": ["a.1.7", "a.1.8", "a.1.9"],
    }


def test_passages_in_different_documents_each_get_their_own_documents_window() -> None:
    assert windows(take("a.1.3 b.1.7")) == {
        "a.1.3": ["a.1.2", "a.1.3", "a.1.4"],
        "b.1.7": ["b.1.6", "b.1.7", "b.1.8"],
    }


def test_neighbouring_passages_appear_in_each_others_windows() -> None:
    # Windows may overlap; each holds all of its own chunks, every one once
    assert windows(take("a.1.3 a.1.4")) == {
        "a.1.3": ["a.1.2", "a.1.3", "a.1.4"],
        "a.1.4": ["a.1.3", "a.1.4", "a.1.5"],
    }


def test_the_limit_counts_passages_not_the_chunks_of_their_windows() -> None:
    passages = take("a.1.3 b.1.7", limit=1)

    assert len(passages) == 1
    assert len(passages[0].window_chunks) == 3


# Gaps: the filter and validity apply to every neighbour


def test_a_neighbour_the_filter_hides_leaves_a_gap() -> None:
    where = not_(Docs.position.eq(4))

    assert windows(take("a.1.3", where=where)) == {"a.1.3": ["a.1.2", "a.1.3"]}


def test_a_neighbour_validity_drops_leaves_a_gap() -> None:
    validity = DroppingValidity("a.1.4")

    assert windows(take("a.1.3", validity=validity)) == {"a.1.3": ["a.1.2", "a.1.3"]}


def test_validity_is_asked_about_the_neighbours_but_not_the_passages_again() -> None:
    # The passages' chunks passed the final gate already; asking again could drop
    # one from its own window
    validity = DroppingValidity()

    take("a.1.3 a.1.4", validity=validity)

    assert validity.calls[-1] == ["a.1.2", "a.1.5"]


def test_a_gap_in_the_numbering_only_shortens_a_window() -> None:
    index = stored_index([build_chunk("a", 1, position) for position in [1, 2, 4, 5]])

    assert windows(take("a.1.2", index=index)) == {"a.1.2": ["a.1.1", "a.1.2"]}


def test_chunks_sharing_a_position_are_ordered_by_id() -> None:
    # Allowed, if unusual: the order is then the same on every run
    first, second = build_chunk("a", 1, 4), build_chunk("a", 1, 4)
    index = stored_index([build_chunk("a", 1, 3), first, second])
    by_id = [chunk.text for chunk in sorted([first, second], key=lambda c: c.id)]

    [passage] = take("a.1.3", index=index)

    assert [chunk.id for chunk in passage.window_chunks[1:]] == sorted(
        [first.id, second.id]
    )
    assert [chunk.text for chunk in passage.window_chunks[1:]] == by_id


# Reading the index


def test_the_windows_are_read_in_one_find_of_only_their_chunks() -> None:
    index = stored_index()

    take("a.1.3 a.1.8 b.1.5", index=index)

    # The lookup's own find, then one for every window: 3 passages, 3 chunks each
    assert index.finds == [3, 9]


def test_without_a_window_nothing_more_is_read() -> None:
    index = stored_index()

    take("a.1.3", window=None, index=index)

    assert index.finds == [1]


def test_with_no_passages_nothing_more_is_read() -> None:
    index = stored_index()

    passages = take("a.1.3", index=index, where=Docs.document.eq("z"))

    assert passages == []
    assert index.finds == [0]


def test_a_window_naming_a_field_its_index_doesnt_declare_is_refused_when_prepared() -> (
    None
):
    index = stored_index()
    foreign = Window(partition_by=(), order_by=Other.position, chunks_each_side=1)

    with pytest.raises(SchemaMismatchError, match="not in schema Docs"):
        build_engine(index).prepare(
            search("docs").retrieve(scan("lookup", depth=10)).take(window=foreign)
        )

    assert index.finds == []


# Reading the windows: `result.stretches`


def test_a_lone_passage_reads_as_its_window() -> None:
    assert stretches(run("a.1.3")) == [(["a.1.2", "a.1.3", "a.1.4"], ["a.1.3"])]


def test_overlapping_windows_merge_into_one_stretch_holding_each_chunk_once() -> None:
    assert stretches(run("a.1.3 a.1.4")) == [
        (["a.1.2", "a.1.3", "a.1.4", "a.1.5"], ["a.1.3", "a.1.4"])
    ]


def test_touching_windows_merge_into_one_stretch() -> None:
    # [1, 2, 3] and [4, 5, 6] share no chunk, but no text sits between them
    assert stretches(run("a.1.2 a.1.5")) == [
        (["a.1.1", "a.1.2", "a.1.3", "a.1.4", "a.1.5", "a.1.6"], ["a.1.2", "a.1.5"])
    ]


def test_windows_with_text_between_them_stay_apart() -> None:
    # a.1.4 sits between [1, 2, 3] and [5, 6, 7], and no window holds it
    assert stretches(run("a.1.2 a.1.6")) == [
        (["a.1.1", "a.1.2", "a.1.3"], ["a.1.2"]),
        (["a.1.5", "a.1.6", "a.1.7"], ["a.1.6"]),
    ]


def test_a_stretch_reads_in_document_order_and_lists_its_passages_best_first() -> None:
    assert stretches(run("a.1.5 a.1.2")) == [
        (["a.1.1", "a.1.2", "a.1.3", "a.1.4", "a.1.5", "a.1.6"], ["a.1.5", "a.1.2"])
    ]


def test_a_documents_stretches_stay_together_in_document_order() -> None:
    # b.1.5 outranks a.1.2, but a.1.8 brought document a first
    assert stretches(run("a.1.8 b.1.5 a.1.2")) == [
        (["a.1.1", "a.1.2", "a.1.3"], ["a.1.2"]),
        (["a.1.7", "a.1.8", "a.1.9"], ["a.1.8"]),
        (["b.1.4", "b.1.5", "b.1.6"], ["b.1.5"]),
    ]


def test_documents_come_in_the_order_of_their_best_passage() -> None:
    assert stretches(run("b.1.5 a.1.2")) == [
        (["b.1.4", "b.1.5", "b.1.6"], ["b.1.5"]),
        (["a.1.1", "a.1.2", "a.1.3"], ["a.1.2"]),
    ]


def test_two_versions_of_a_document_never_merge() -> None:
    # Positions 3 and 4 overlap, but in different partitions
    assert stretches(run("a.1.3 a.2.4")) == [
        (["a.1.2", "a.1.3", "a.1.4"], ["a.1.3"]),
        (["a.2.3", "a.2.4", "a.2.5"], ["a.2.4"]),
    ]


def test_a_chunk_the_filter_hides_splits_a_stretch() -> None:
    # Text the asker may not see sits at 4: joining 3 and 5 would hide the break
    where = not_(Docs.position.eq(4))

    assert stretches(run("a.1.3 a.1.5", where=where)) == [
        (["a.1.2", "a.1.3"], ["a.1.3"]),
        (["a.1.5", "a.1.6"], ["a.1.5"]),
    ]


def test_chunks_a_hidden_chunk_cuts_off_from_their_passage_are_dropped() -> None:
    # The window is [1, 2, 3, 5]: 5 is context for nothing on its side of the break
    wide = Window(
        partition_by=(Docs.document, Docs.version),
        order_by=Docs.position,
        chunks_each_side=2,
    )
    result = run("a.1.3", window=wide, where=not_(Docs.position.eq(4)))

    assert windows(result.passages) == {"a.1.3": ["a.1.1", "a.1.2", "a.1.3", "a.1.5"]}
    assert stretches(result) == [(["a.1.1", "a.1.2", "a.1.3"], ["a.1.3"])]


def test_a_gap_in_the_numbering_splits_a_stretch() -> None:
    # No chunk holds 4: the stretches can't tell it from a hidden one, so they break
    index = stored_index([build_chunk("a", 1, position) for position in [2, 3, 5, 6]])

    assert stretches(run("a.1.3 a.1.5", index=index)) == [
        (["a.1.2", "a.1.3"], ["a.1.3"]),
        (["a.1.5", "a.1.6"], ["a.1.5"]),
    ]


def test_chunks_sharing_a_position_appear_once_each_ordered_by_id() -> None:
    first, second = build_chunk("a", 1, 4), build_chunk("a", 1, 4)
    index = stored_index(
        [build_chunk("a", 1, 3), first, second, build_chunk("a", 1, 5)]
    )

    [stretch] = run("a.1.3 a.1.5", index=index).stretches

    assert [chunk.id for chunk in stretch.chunks[1:3]] == sorted([first.id, second.id])
    assert [chunk.text for chunk in stretch.chunks] == [
        "a.1.3",
        "a.1.4",
        "a.1.4",
        "a.1.5",
    ]


def test_without_a_window_each_passage_is_its_own_stretch_in_rank_order() -> None:
    # No window names a partition or an order, so nothing can be merged or sorted
    assert stretches(run("a.1.4 a.1.3", window=None)) == [
        (["a.1.4"], ["a.1.4"]),
        (["a.1.3"], ["a.1.3"]),
    ]


def test_no_passages_read_as_no_stretches() -> None:
    assert stretches(run("a.1.3", where=Docs.document.eq("z"))) == []


def test_overlapping_passages_stay_separate_beside_their_stretch() -> None:
    result = run("a.1.3 a.1.4")

    assert windows(result.passages) == {
        "a.1.3": ["a.1.2", "a.1.3", "a.1.4"],
        "a.1.4": ["a.1.3", "a.1.4", "a.1.5"],
    }
    [stretch] = result.stretches
    assert list(stretch.passages) == list(result.passages)


def test_stretches_hold_only_the_passages_returned() -> None:
    assert stretches(run("a.1.3 b.1.7", limit=1)) == [
        (["a.1.2", "a.1.3", "a.1.4"], ["a.1.3"])
    ]
