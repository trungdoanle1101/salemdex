"""The pairing every backend holds: checked when built, embedding chunks and queries.

How a backend writes what it embeds is in `test_contract.py`.
"""

import dataclasses
import re
import uuid
from collections.abc import Sequence

import pytest

from salemdex_retrieval.chunks import Chunk
from salemdex_retrieval.embedders import DenseEmbedder, SparseEmbedder
from salemdex_retrieval.errors import SchemaMismatchError
from salemdex_retrieval.index._embedders import Embedders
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


class Other(Schema):
    position = One(int)


class DenseFake:
    """A dense embedder giving a text `[its length, marker]`, `size` numbers long.

    Records each passage batch, and fails on the side named in `failing` once it's
    set, so a test can break it after the probe.
    """

    def __init__(self, *, size: int = 2, marker: float = 1.0) -> None:
        self.size = size
        self.marker = marker
        self.failing: str | None = None
        self.extra_passage_rows = 0
        self.passage_batches: list[list[str]] = []

    def embed_queries(self, texts: Sequence[str]) -> list[list[float]]:
        self._fail_if("queries")
        return [self._row(text) for text in texts]

    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
        self._fail_if("passages")
        self.passage_batches.append(list(texts))
        rows = [self._row(text) for text in texts]
        if self.extra_passage_rows >= 0:
            return rows + [self._row("")] * self.extra_passage_rows
        return rows[: self.extra_passage_rows]

    def _row(self, text: str) -> list[float]:
        return [float(len(text)), self.marker, *[0.0] * (self.size - 2)]

    def _fail_if(self, side: str) -> None:
        if self.failing == side:
            raise RuntimeError(f"the model failed embedding {side}")


class SparseFake:
    """A sparse embedder giving a text `{its length: marker}`.

    Gives `extra_passage_rows` more passage mappings than texts once it's set (fewer
    when negative), so a test can break it after the probe.
    """

    def __init__(self, *, marker: float = 1.0) -> None:
        self.marker = marker
        self.extra_passage_rows = 0

    def embed_queries(self, texts: Sequence[str]) -> list[dict[int, float]]:
        return [{len(text): self.marker} for text in texts]

    def embed_passages(self, texts: Sequence[str]) -> list[dict[int, float]]:
        rows = [{len(text): self.marker} for text in texts]
        if self.extra_passage_rows >= 0:
            return rows + [{}] * self.extra_passage_rows
        return rows[: self.extra_passage_rows]


def chunk(position: int, *, embedded_text: str = "text") -> Chunk:
    return Chunk(
        id=uuid.uuid4(),
        text=f"text {position}",
        embedded_text=embedded_text,
        field_values=[Hybrid.position.value(position)],
    )


def build(
    *,
    body: DenseEmbedder | SparseEmbedder | None = None,
    terms: DenseEmbedder | SparseEmbedder | None = None,
) -> Embedders:
    """Return the embedders of `Hybrid`, with fakes for any embedder not given."""
    return Embedders(
        {Hybrid.body: body or DenseFake(), Hybrid.terms: terms or SparseFake()},
        schema=Hybrid,
    )


def probe_note(vector: Vector) -> str:
    return f"while probing the embedder for vector {vector.name!r}"


# Checked when built: the vectors


def test_a_vector_without_an_embedder_is_refused_naming_it() -> None:
    with pytest.raises(SchemaMismatchError, match="vectors missing: terms"):
        Embedders({Hybrid.body: DenseFake()}, schema=Hybrid)


def test_an_embedder_for_a_same_named_vector_of_another_schema_is_refused() -> None:
    with pytest.raises(
        SchemaMismatchError,
        match=re.escape("vectors not in Hybrid: body (another schema's vector)"),
    ):
        Embedders(
            {Lookalike.body: DenseFake(), Hybrid.terms: SparseFake()}, schema=Hybrid
        )


def test_every_mismatched_vector_is_named_in_one_error() -> None:
    with pytest.raises(SchemaMismatchError) as caught:
        Embedders({Lookalike.body: DenseFake()}, schema=Hybrid)

    assert "body (another schema's vector)" in str(caught.value)
    assert "vectors missing: body, terms" in str(caught.value)


def test_a_schema_without_vectors_takes_no_embedders() -> None:
    embedders = Embedders({}, schema=Other)

    written = Chunk(id=uuid.uuid4(), text="t", field_values=[Other.position.value(0)])
    [embedded] = embedders.embed_chunks([written])
    assert embedded.chunk == written
    assert embedded.vector_values == {}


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


def test_a_sparse_embedder_giving_ids_that_arent_ints_is_refused_naming_the_vector() -> (
    None
):
    class StringIds(SparseFake):
        def embed_passages(self, texts: Sequence[str]) -> list[dict[int, float]]:
            # Some libraries give ids as strings; the adapter must convert them
            return [{"4865": 1.0} for _ in texts]  # type: ignore[dict-item]

    with pytest.raises(TypeError, match="'4865'") as caught:
        build(terms=StringIds())

    assert probe_note(Hybrid.terms) in caught.value.__notes__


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


@pytest.mark.parametrize("rows", [0, 2])
@pytest.mark.parametrize("vector", [Hybrid.body, Hybrid.terms], ids=["dense", "sparse"])
def test_an_embedder_giving_other_than_one_row_for_a_query_is_refused(
    rows: int, vector: Vector
) -> None:
    class Miscounting:
        def __init__(self, inner: DenseEmbedder | SparseEmbedder) -> None:
            self.inner = inner

        def embed_queries(self, texts: Sequence[str]) -> Sequence[object]:
            [row] = self.inner.embed_queries(texts)
            return [row] * rows

        def embed_passages(self, texts: Sequence[str]) -> Sequence[object]:
            return self.inner.embed_passages(texts)

    fakes: dict[Vector, DenseEmbedder | SparseEmbedder] = {
        Hybrid.body: DenseFake(),
        Hybrid.terms: SparseFake(),
    }
    fakes[vector] = Miscounting(fakes[vector])  # type: ignore[assignment]

    with pytest.raises(
        ValueError, match=f"vector {vector.name!r} returned {rows} rows for one query"
    ) as caught:
        Embedders(fakes, schema=Hybrid)

    assert probe_note(vector) in caught.value.__notes__


# Embedding chunks


def test_each_chunk_gets_its_vectors_from_their_own_embedders() -> None:
    embedders = build(body=DenseFake(marker=7.0), terms=SparseFake(marker=3.0))
    first, second = chunk(0, embedded_text="ab"), chunk(1, embedded_text="abcd")

    embedded = embedders.embed_chunks([first, second])

    assert [e.chunk for e in embedded] == [first, second]
    assert [e.vector_values for e in embedded] == [
        {
            Hybrid.body: Hybrid.body.value([2, 7]),
            Hybrid.terms: Hybrid.terms.value({2: 3}),
        },
        {
            Hybrid.body: Hybrid.body.value([4, 7]),
            Hybrid.terms: Hybrid.terms.value({4: 3}),
        },
    ]


def test_chunks_may_come_from_any_iterable_such_as_a_generator() -> None:
    embedded = build().embed_chunks(chunk(position) for position in range(3))

    assert len(embedded) == 3


def test_each_vectors_texts_are_embedded_in_one_batch() -> None:
    body = DenseFake()
    embedders = build(body=body)
    batches_after_the_probe = len(body.passage_batches)

    embedders.embed_chunks([chunk(0, embedded_text="a"), chunk(1, embedded_text="b")])

    assert body.passage_batches[batches_after_the_probe:] == [["a", "b"]]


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
def test_a_chunk_that_doesnt_fit_is_refused_before_any_embedder_runs(
    wrong: Chunk,
) -> None:
    body = DenseFake()
    embedders = build(body=body)
    batches_after_the_probe = list(body.passage_batches)

    with pytest.raises(SchemaMismatchError, match=str(wrong.id)):
        embedders.embed_chunks([chunk(0), wrong])

    assert body.passage_batches == batches_after_the_probe


def test_no_chunks_give_nothing_without_calling_an_embedder() -> None:
    # Some services refuse an empty batch
    body = DenseFake()
    embedders = build(body=body)
    batches_after_the_probe = list(body.passage_batches)

    assert embedders.embed_chunks([]) == []
    assert body.passage_batches == batches_after_the_probe


@pytest.mark.parametrize("extra_rows", [-1, 1], ids=["too few", "too many"])
@pytest.mark.parametrize("vector", [Hybrid.body, Hybrid.terms], ids=["dense", "sparse"])
def test_an_embedder_giving_the_wrong_number_of_passage_rows_is_refused_naming_it(
    extra_rows: int, vector: Vector
) -> None:
    # Rows paired by position with the wrong chunks would be stored without a sign
    body, terms = DenseFake(), SparseFake()
    embedders = build(body=body, terms=terms)
    if vector is Hybrid.body:
        body.extra_passage_rows = extra_rows
    else:
        terms.extra_passage_rows = extra_rows

    with pytest.raises(
        ValueError, match=f"vector {vector.name!r} returned {3 + extra_rows} rows"
    ):
        embedders.embed_chunks([chunk(0), chunk(1), chunk(2)])


def test_an_embedded_chunks_vector_values_cannot_be_changed() -> None:
    [embedded] = build().embed_chunks([chunk(0)])

    with pytest.raises(TypeError):
        embedded.vector_values[Hybrid.body] = Hybrid.body.value([1, 0])  # type: ignore[index]
    with pytest.raises(dataclasses.FrozenInstanceError):
        embedded.chunk = chunk(1)  # type: ignore[misc]


def test_an_embedded_chunk_doesnt_show_its_text_or_numbers_in_its_repr() -> None:
    # Its repr can reach a log, and the text is a restricted document's
    [embedded] = build(body=DenseFake(marker=0.625)).embed_chunks(
        [chunk(0, embedded_text="secret words")]
    )

    shown = repr(embedded)

    assert "secret words" not in shown
    assert "text 0" not in shown
    assert "0.625" not in shown


def test_two_chunks_sharing_an_id_are_refused_before_any_embedder_runs() -> None:
    body = DenseFake()
    embedders = build(body=body)
    batches_after_the_probe = list(body.passage_batches)
    repeated = chunk(0)

    with pytest.raises(ValueError, match=f"duplicate chunk {repeated.id}"):
        embedders.embed_chunks([repeated, chunk(1), repeated])

    assert body.passage_batches == batches_after_the_probe


# Embedding queries


def test_a_query_is_embedded_by_its_vectors_embedder() -> None:
    embedders = build(body=DenseFake(marker=7.0), terms=SparseFake(marker=3.0))

    assert embedders.embed_query("abc", vector=Hybrid.body) == Hybrid.body.query([3, 7])
    assert embedders.embed_query("abc", vector=Hybrid.terms) == Hybrid.terms.query(
        {3: 3}
    )


def test_a_query_is_embedded_as_a_query_not_as_a_passage() -> None:
    body = DenseFake()
    embedders = build(body=body)
    body.failing = "passages"

    assert embedders.embed_query("abc", vector=Hybrid.body) == Hybrid.body.query([3, 1])


def test_a_query_for_a_vector_of_another_schema_is_refused_naming_it() -> None:
    with pytest.raises(
        SchemaMismatchError,
        match=re.escape("vector 'body' (another schema's vector) not in schema Hybrid"),
    ):
        build().embed_query("abc", vector=Lookalike.body)


def test_the_schema_is_the_one_it_was_built_with() -> None:
    assert build().schema is Hybrid


def test_every_kind_of_vector_can_be_paired_with_an_embedder() -> None:
    # `Vector` isn't a closed union, so mypy won't point at the pairing when a kind is
    # added: this does. A new kind needs its binding and a case in `_create_binding`
    kinds = set(_subclasses(Vector))

    assert kinds == {Dense, Sparse}, "teach index/_embedders.py the new kinds of vector"


def _subclasses(cls: type) -> list[type]:
    """Return every subclass of `cls`, however deep."""
    direct: list[type] = cls.__subclasses__()
    return [*direct, *(deeper for sub in direct for deeper in _subclasses(sub))]
