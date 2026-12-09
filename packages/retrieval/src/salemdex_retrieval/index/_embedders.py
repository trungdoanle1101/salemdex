"""The pairing of an index's vectors with the embedders that fill them.

Every backend holds one, so the checks, the probe and the embedding are written once
and a backend's own code is only storage.
"""

from __future__ import annotations

import uuid
from collections.abc import Iterable, Mapping, Sequence, Sized
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final, assert_never, cast

from salemdex_retrieval.chunks import Chunk
from salemdex_retrieval.embedders import DenseEmbedder, SparseEmbedder
from salemdex_retrieval.errors import SchemaMismatchError
from salemdex_retrieval.schema import Schema, describe_mismatch
from salemdex_retrieval.vectors import Dense, Sparse, Vector, VectorQuery, VectorValue

# Any text does: the probe checks the shape of what comes back, not its meaning
_PROBE = "probing message"


class Embedders:
    """One embedder for each of a schema's vectors, checked and probed when built.

    Attributes:
        schema: The schema whose vectors the embedders fill.
    """

    def __init__(
        self,
        embedders: Mapping[Vector, DenseEmbedder | SparseEmbedder],
        *,
        schema: type[Schema],
    ) -> None:
        """Pair each vector with its embedder, and probe each pair once.

        The probe embeds a short fixed text once as a query and once as a passage,
        so an embedder given to the wrong vector, of the wrong size or failing to run
        stops the process when the index is built, not at its first write or search.

        Raises:
            SchemaMismatchError: `embedders` lacks a vector of `schema`, or holds one
                it doesn't declare; one error names every such vector.
            TypeError: A vector is neither dense nor sparse.
            Exception: The probe failed: whatever the embedder or the vector's check
                raised (most often a `ValueError` for the wrong size), with a note
                naming the vector.
        """
        problems = describe_mismatch(list(embedders), schema=schema, kind="vector")
        if problems:
            raise SchemaMismatchError(
                f"embedders don't match {schema.__name__}: {'; '.join(problems)}"
            )
        self._bindings: Final = {
            vector: _create_binding(vector, embedder)
            for vector, embedder in embedders.items()
        }
        for binding in self._bindings.values():
            _probe(binding)

        self.schema: Final = schema

    def embed_chunks(self, chunks: Iterable[Chunk]) -> list[EmbeddedChunk]:
        """Return `chunks` with a value for each vector, checked before any embedding.

        Raises:
            SchemaMismatchError: A chunk's fields don't fit the schema.
            ValueError: Two chunks share an id, or an embedder's rows don't fit its
                vector.
            TypeError: An embedder returned something that isn't a number or a
                weight.
        """
        chunk_list = list(chunks)
        # Before embedding: a wrong chunk would otherwise be refused only after the
        # whole batch went through the models
        seen: set[uuid.UUID] = set()
        for chunk in chunk_list:
            if chunk.id in seen:
                raise ValueError(f"duplicate chunk {chunk.id} in batch")
            chunk.check_fits(self.schema)
            seen.add(chunk.id)

        # Some services refuse an empty batch
        if not chunk_list:
            return []

        texts = [chunk.embedded_text for chunk in chunk_list]
        values_by_vector = {
            vector: _embed_passages(texts, binding=binding)
            for vector, binding in self._bindings.items()
        }
        return [
            EmbeddedChunk(
                chunk=chunk,
                vector_values=MappingProxyType(
                    {
                        vector: values[position]
                        for vector, values in values_by_vector.items()
                    }
                ),
            )
            for position, chunk in enumerate(chunk_list)
        ]

    def embed_query(self, query: str, *, vector: Vector) -> VectorQuery:
        """Return the query searching `vector` for `query`, embedded by its embedder.

        Raises:
            SchemaMismatchError: `vector` isn't one of the schema's vectors.
            ValueError: The embedder returned other than one row, or a row that
                doesn't fit the vector.
            TypeError: The embedder returned something that isn't a number or a
                weight.
        """
        self.schema.check_declares(vector)
        return _embed_query(query, binding=self._bindings[vector])


@dataclass(frozen=True, kw_only=True)
class EmbeddedChunk:
    """A chunk with its value for each vector, as a backend writes it.

    Only writes take it: reads return the `Chunk` alone, since nothing that reads a
    chunk needs its vectors back.

    Attributes:
        chunk: The chunk itself.
        vector_values: The chunk's value for each of the schema's vectors, keyed by
            the vector. Read-only.
    """

    chunk: Chunk
    vector_values: Mapping[Vector, VectorValue]


@dataclass(frozen=True, kw_only=True)
class DenseBinding:
    """A dense vector of a schema, paired with the embedder that fills it.

    Built once the vector's kind is known, so from then on the embedder's kind is
    too: matching on the binding gives mypy both. The probe checks the pairing.

    Attributes:
        vector: The schema vector the rows are for.
        embedder: The model producing them, for passages and queries alike.
    """

    vector: Dense
    embedder: DenseEmbedder


@dataclass(frozen=True, kw_only=True)
class SparseBinding:
    """A sparse vector of a schema, paired with the embedder that fills it.

    As `DenseBinding` does for dense vectors.

    Attributes:
        vector: The schema vector the mappings are for.
        embedder: The model producing them, for passages and queries alike.
    """

    vector: Sparse
    embedder: SparseEmbedder


# Every kind of binding. A closed union: each `match` over it ends in `assert_never`,
# so mypy points at every place that hasn't learned a new kind.
type VectorBinding = DenseBinding | SparseBinding


def _create_binding(
    vector: Vector, embedder: DenseEmbedder | SparseEmbedder
) -> VectorBinding:
    """Return the binding pairing `vector` with `embedder`, unchecked until the probe.

    Raises:
        TypeError: The vector is neither dense nor sparse.
    """
    # The mapping can't tie a vector's kind to its embedder's, so mypy can't either;
    # the probe right after checks the pairing by calling the embedder
    match vector:
        case Dense():
            return DenseBinding(vector=vector, embedder=cast(DenseEmbedder, embedder))
        case Sparse():
            return SparseBinding(vector=vector, embedder=cast(SparseEmbedder, embedder))
        case _:
            raise TypeError(f"unknown vector type {type(vector).__name__}")


def _probe(binding: VectorBinding) -> None:
    """Call both of `binding`'s embedder methods once, so a mismatch fails at startup.

    Raises:
        Exception: Whatever the embedder or the vector raised, noted with the vector.
    """
    # Both sides: the worker only embeds passages and the API only queries, and an
    # embedder may fail on one side alone
    try:
        _embed_query(_PROBE, binding=binding)
        _embed_passages([_PROBE], binding=binding)
    except Exception as error:
        # A note, not a new error: the type stays what the embedder raised
        error.add_note(f"while probing the embedder for vector {binding.vector.name!r}")
        raise


def _embed_query(query: str, *, binding: VectorBinding) -> VectorQuery:
    """Return the query searching `binding`'s vector for `query`.

    Raises:
        ValueError: The embedder returned other than one row, or the row doesn't fit
            the vector.
        TypeError: A number or weight isn't a real number, or a sparse id isn't an
            integer.
    """
    match binding:
        # One name per kind: mypy gives a variable one type in the whole function
        case DenseBinding(vector=vector, embedder=embedder):
            numbers = embedder.embed_queries([query])
            _check_one_row(numbers, vector=vector)
            return vector.query(numbers[0])
        case SparseBinding(vector=vector, embedder=embedder):
            weights = embedder.embed_queries([query])
            _check_one_row(weights, vector=vector)
            return vector.query(weights[0])
        case _:
            assert_never(binding)


def _embed_passages(
    texts: Sequence[str], *, binding: VectorBinding
) -> list[VectorValue]:
    """Return the values `binding`'s embedder gives `texts`, checked by its vector.

    Raises:
        ValueError: The embedder returned a different number of rows than texts, or a
            row doesn't fit the vector.
        TypeError: A number or weight isn't a real number, or a sparse id isn't an
            integer.
    """
    match binding:
        # One name per kind: mypy gives a variable one type in the whole function
        case DenseBinding(vector=vector, embedder=embedder):
            numbers = embedder.embed_passages(texts)
            _check_row_count(numbers, texts=texts, vector=vector)
            return [vector.value(row) for row in numbers]
        case SparseBinding(vector=vector, embedder=embedder):
            weights = embedder.embed_passages(texts)
            _check_row_count(weights, texts=texts, vector=vector)
            return [vector.value(row) for row in weights]
        case _:
            assert_never(binding)


def _check_one_row(rows: Sized, *, vector: Vector) -> None:
    """Check the embedder for `vector` returned exactly one row for the query.

    Raises:
        ValueError: It returned none or several; the message names the vector, to find
            the embedder among several.
    """
    if len(rows) != 1:
        raise ValueError(
            f"the embedder for vector {vector.name!r} "
            f"returned {len(rows)} rows for one query"
        )


def _check_row_count(rows: Sized, *, texts: Sequence[str], vector: Vector) -> None:
    """Check the embedder for `vector` returned one row for each of `texts`.

    Raises:
        ValueError: It returned another number, which would pair rows with the wrong
            chunks; the message names the vector, to find the embedder among several.
    """
    if len(texts) != len(rows):
        raise ValueError(
            f"the embedder for vector {vector.name!r} "
            f"returned {len(rows)} rows for {len(texts)} texts"
        )
