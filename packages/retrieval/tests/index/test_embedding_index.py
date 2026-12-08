"""An index paired with its embedders: checked when built, embedding what goes in.

How the plain index stores and selects chunks is in `test_contract.py`; how chunks are
embedded, batch by batch, is in `tests/embedders/test_embed_chunks.py`.
"""

import re
import uuid
from collections.abc import Iterable, Sequence

import pytest

from salemdex_retrieval.chunks import Chunk, EmbeddedChunk
from salemdex_retrieval.embedders import DenseEmbedder, SparseEmbedder
from salemdex_retrieval.errors import SchemaMismatchError
from salemdex_retrieval.filters import Everything, Filter
from salemdex_retrieval.index import InMemoryIndex
from salemdex_retrieval.index.embedding import EmbeddingIndex
from salemdex_retrieval.schema import One, Schema
from salemdex_retrieval.vectors import Dense, Sparse, Vector


class Hybrid(Schema):
    position = One(int)
    body = Dense(size=2, distance="cosine")
    terms = Sparse(modifier="idf")


class Lookalike(Schema):
    """Another schema with a vector of the same name and kind."""

    position = One(int)
    body = Dense(size=2, distance="cosine")


class DenseFake:
    """A dense embedder giving a text `[its length, marker]`, `size` numbers long.

    Records each passage batch, and fails on the side named in `failing` once it's
    set, so a test can break it after the probe.
    """

    def __init__(self, *, size: int = 2, marker: float = 1.0) -> None:
        self.size = size
        self.marker = marker
        self.failing: str | None = None
        self.passage_batches: list[list[str]] = []

    def embed_queries(self, texts: Sequence[str]) -> list[list[float]]:
        self._fail_if("queries")
        return [self._row(text) for text in texts]

    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
        self._fail_if("passages")
        self.passage_batches.append(list(texts))
        return [self._row(text) for text in texts]

    def _row(self, text: str) -> list[float]:
        return [float(len(text)), self.marker, *[0.0] * (self.size - 2)]

    def _fail_if(self, side: str) -> None:
        if self.failing == side:
            raise RuntimeError(f"the model failed embedding {side}")


class SparseFake:
    """A sparse embedder giving a text `{its length: marker}`."""

    def __init__(self, *, marker: float = 1.0) -> None:
        self.marker = marker

    def embed_queries(self, texts: Sequence[str]) -> list[dict[int, float]]:
        return [{len(text): self.marker} for text in texts]

    def embed_passages(self, texts: Sequence[str]) -> list[dict[int, float]]:
        return [{len(text): self.marker} for text in texts]


class RecordingIndex(InMemoryIndex):
    """An in-memory index that also keeps every embedded chunk it was given."""

    def __init__(self, *, schema: type[Schema]) -> None:
        super().__init__(schema=schema)
        self.written: list[EmbeddedChunk] = []

    def put(self, embedded_chunks: Iterable[EmbeddedChunk]) -> None:
        batch = list(embedded_chunks)
        self.written.extend(batch)
        super().put(batch)

    def replace(self, *, where: Filter, with_: Iterable[EmbeddedChunk]) -> None:
        batch = list(with_)
        self.written.extend(batch)
        super().replace(where=where, with_=batch)


def chunk(position: int, *, embedded_text: str = "text") -> Chunk:
    return Chunk(
        id=uuid.uuid4(),
        text=f"text {position}",
        embedded_text=embedded_text,
        field_values=[Hybrid.position.value(position)],
    )


def build(
    index: InMemoryIndex | None = None,
    *,
    body: DenseEmbedder | SparseEmbedder | None = None,
    terms: DenseEmbedder | SparseEmbedder | None = None,
) -> EmbeddingIndex:
    """Return an embedding index of `Hybrid`, with fakes for any embedder not given."""
    return EmbeddingIndex(
        index=index or RecordingIndex(schema=Hybrid),
        embedders={
            Hybrid.body: body or DenseFake(),
            Hybrid.terms: terms or SparseFake(),
        },
    )


def probe_note(vector: Vector) -> str:
    return f"while probing the embedder for vector {vector.name!r}"


# Checked when built: the vectors


def test_a_vector_without_an_embedder_is_refused_naming_it() -> None:
    with pytest.raises(SchemaMismatchError, match="vectors missing: terms"):
        EmbeddingIndex(
            index=InMemoryIndex(schema=Hybrid), embedders={Hybrid.body: DenseFake()}
        )


def test_an_embedder_for_a_same_named_vector_of_another_schema_is_refused() -> None:
    with pytest.raises(
        SchemaMismatchError,
        match=re.escape("vectors not in Hybrid: body (another schema's vector)"),
    ):
        EmbeddingIndex(
            index=InMemoryIndex(schema=Hybrid),
            embedders={Lookalike.body: DenseFake(), Hybrid.terms: SparseFake()},
        )


def test_every_mismatched_vector_is_named_in_one_error() -> None:
    with pytest.raises(SchemaMismatchError) as caught:
        EmbeddingIndex(
            index=InMemoryIndex(schema=Hybrid), embedders={Lookalike.body: DenseFake()}
        )

    assert "body (another schema's vector)" in str(caught.value)
    assert "vectors missing: body, terms" in str(caught.value)


# Checked when built: the probe


def test_a_sparse_embedder_given_a_dense_vector_is_refused_naming_the_vector() -> None:
    with pytest.raises(TypeError, match="mapping of ids to weights") as caught:
        build(body=SparseFake())

    assert probe_note(Hybrid.body) in caught.value.__notes__


def test_a_dense_embedder_given_a_sparse_vector_is_refused_naming_the_vector() -> None:
    with pytest.raises(TypeError, match="mapping of ids to weights") as caught:
        build(terms=DenseFake())

    assert probe_note(Hybrid.terms) in caught.value.__notes__


def test_an_embedder_of_the_wrong_size_is_refused_naming_the_vector() -> None:
    with pytest.raises(ValueError, match="size 3") as caught:
        build(body=DenseFake(size=3))

    assert probe_note(Hybrid.body) in caught.value.__notes__


@pytest.mark.parametrize("side", ["queries", "passages"])
def test_an_embedder_failing_on_one_side_alone_is_refused_with_its_own_error(
    side: str,
) -> None:
    # The worker only embeds passages and the API only queries: each process must
    # find out at startup that its side is broken
    broken = DenseFake()
    broken.failing = side

    with pytest.raises(RuntimeError, match=f"embedding {side}") as caught:
        build(body=broken)

    assert probe_note(Hybrid.body) in caught.value.__notes__


# Writing


def test_put_stores_each_chunk_with_its_vectors_from_their_own_embedders() -> None:
    index = RecordingIndex(schema=Hybrid)
    chunk_index = build(index, body=DenseFake(marker=7.0), terms=SparseFake(marker=3.0))
    first, second = chunk(0, embedded_text="ab"), chunk(1, embedded_text="abcd")

    chunk_index.put([first, second])

    assert [embedded.chunk for embedded in index.written] == [first, second]
    assert [embedded.vector_values for embedded in index.written] == [
        {
            Hybrid.body: Hybrid.body.value([2, 7]),
            Hybrid.terms: Hybrid.terms.value({2: 3}),
        },
        {
            Hybrid.body: Hybrid.body.value([4, 7]),
            Hybrid.terms: Hybrid.terms.value({4: 3}),
        },
    ]
    assert sorted(found.id for found in index.find(where=Everything())) == sorted(
        [first.id, second.id]
    )


def test_put_takes_any_iterable_of_chunks_such_as_a_generator() -> None:
    index = RecordingIndex(schema=Hybrid)

    build(index).put(chunk(position) for position in range(3))

    assert len(index.find(where=Everything())) == 3


def test_replace_swaps_the_matched_chunks_for_the_new_ones_embedded() -> None:
    index = RecordingIndex(schema=Hybrid)
    chunk_index = build(index)
    kept, replaced = chunk(0), chunk(1)
    chunk_index.put([kept, replaced])
    new = chunk(1, embedded_text="new")

    chunk_index.replace(where=Hybrid.position.eq(1), with_=[new])

    assert index.written[-1].chunk == new
    assert index.written[-1].vector_values[Hybrid.body] == Hybrid.body.value([3, 1])
    assert {found.id for found in chunk_index.find(where=Everything())} == {
        kept.id,
        new.id,
    }


def test_replace_leaves_the_stored_chunks_alone_when_embedding_fails() -> None:
    body = DenseFake()
    chunk_index = build(body=body)
    stored = chunk(0)
    chunk_index.put([stored])
    body.failing = "passages"

    with pytest.raises(RuntimeError):
        chunk_index.replace(where=Everything(), with_=[chunk(1)])

    assert chunk_index.find(where=Everything()) == [stored]


class Other(Schema):
    position = One(int)


@pytest.mark.parametrize(
    "wrong",
    [
        pytest.param(
            Chunk(id=uuid.uuid4(), text="t", embedded_text="t", field_values=[]),
            id="a field missing",
        ),
        pytest.param(
            Chunk(
                id=uuid.uuid4(),
                text="t",
                embedded_text="t",
                field_values=[Other.position.value(0)],
            ),
            id="another schema's field",
        ),
    ],
)
@pytest.mark.parametrize("write", ["put", "replace"])
def test_a_chunk_that_doesnt_fit_is_refused_before_any_embedder_runs(
    wrong: Chunk, write: str
) -> None:
    body = DenseFake()
    chunk_index = build(body=body)
    batches_after_the_probe = list(body.passage_batches)

    with pytest.raises(SchemaMismatchError, match=str(wrong.id)):
        if write == "put":
            chunk_index.put([chunk(0), wrong])
        else:
            chunk_index.replace(where=Everything(), with_=[chunk(0), wrong])

    assert body.passage_batches == batches_after_the_probe
    assert chunk_index.find(where=Everything()) == []


def test_delete_removes_the_matched_chunks() -> None:
    chunk_index = build()
    kept = chunk(0)
    chunk_index.put([kept, chunk(1)])

    chunk_index.delete(where=Hybrid.position.eq(1))

    assert chunk_index.find(where=Everything()) == [kept]


# Searching


def test_a_query_is_embedded_by_its_vectors_embedder() -> None:
    chunk_index = build(body=DenseFake(marker=7.0), terms=SparseFake(marker=3.0))

    assert chunk_index.embed_query("abc", vector=Hybrid.body) == Hybrid.body.query(
        [3, 7]
    )
    assert chunk_index.embed_query("abc", vector=Hybrid.terms) == Hybrid.terms.query(
        {3: 3}
    )


def test_a_query_for_a_vector_of_another_schema_is_refused_naming_it() -> None:
    with pytest.raises(ValueError, match=re.escape("vector 'body' isn't in Hybrid")):
        build().embed_query("abc", vector=Lookalike.body)


def test_the_schema_and_the_plain_index_are_those_it_was_built_with() -> None:
    index = RecordingIndex(schema=Hybrid)

    chunk_index = build(index)

    assert chunk_index.schema is Hybrid
    assert chunk_index.index is index
