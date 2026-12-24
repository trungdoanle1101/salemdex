"""The embedders of an index, one for each of its schema's vectors."""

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
    """One embedder for each vector of a schema.

    Attributes:
        schema: The schema.
    """

    def __init__(
        self,
        embedders: Mapping[Vector, DenseEmbedder | SparseEmbedder],
        *,
        schema: type[Schema],
    ) -> None:
        """Pair each vector with its embedder, and try each one out.

        Each embeds a short text once as a query and once as a passage, so a wrong one
        fails now rather than at the first search.

        Args:
            embedders: The embedder for each vector of the schema, by the vector itself.
            schema: The schema.

        Raises:
            SchemaMismatchError: A vector of the schema has no embedder, or an embedder
                is given for a vector the schema doesn't have. The message names them
                all.
            TypeError: A vector is neither dense nor sparse.
            Exception: An embedder failed when it was tried out, most often because its
                vectors have the wrong size. A note on the error names the vector.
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
        """Embed chunks for every vector.

        All the chunks are checked before any is embedded.

        Args:
            chunks: The chunks to embed.

        Returns:
            The chunks with their vectors, in the same order.

        Raises:
            SchemaMismatchError: A chunk doesn't fit the schema.
            ValueError: Two chunks have the same id, or an embedder returned the wrong
                number of rows or one that doesn't fit its vector.
            TypeError: An embedder returned something that isn't a number.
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
        """Embed a query for one vector.

        Args:
            query: The text to embed.
            vector: The vector to search.

        Returns:
            The query for that vector.

        Raises:
            SchemaMismatchError: The schema doesn't have the vector.
            ValueError: The embedder returned the wrong number of rows, or one that
                doesn't fit the vector.
            TypeError: The embedder returned something that isn't a number.
        """
        self.schema.check_declares(vector)
        return _embed_query(query, binding=self._bindings[vector])


@dataclass(frozen=True, kw_only=True)
class EmbeddedChunk:
    """A chunk with its vectors, ready to be stored.

    Attributes:
        chunk: The chunk.
        vector_values: Its value for each vector of the schema.
    """

    chunk: Chunk
    vector_values: Mapping[Vector, VectorValue]


@dataclass(frozen=True, kw_only=True)
class DenseBinding:
    """A dense vector with its embedder.

    Attributes:
        vector: The vector.
        embedder: The embedder, for both chunks and queries.
    """

    vector: Dense
    embedder: DenseEmbedder


@dataclass(frozen=True, kw_only=True)
class SparseBinding:
    """A sparse vector with its embedder.

    Attributes:
        vector: The vector.
        embedder: The embedder, for both chunks and queries.
    """

    vector: Sparse
    embedder: SparseEmbedder


# Every kind of binding. A closed union: each `match` over it ends in `assert_never`,
# so mypy points at every place that hasn't learned a new kind.
type VectorBinding = DenseBinding | SparseBinding


def _create_binding(
    vector: Vector, embedder: DenseEmbedder | SparseEmbedder
) -> VectorBinding:
    """Return `vector` paired with `embedder`, without checking that they match.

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
    """Try out an embedder once as a query and once as a passage.

    Raises:
        Exception: Whatever it raised, with a note naming the vector.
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
    """Embed `query` for the vector of `binding`.

    Raises:
        ValueError: The embedder returned the wrong number of rows, or one that doesn't
            fit the vector.
        TypeError: The embedder returned something that isn't a number.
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
    """Embed `texts` for the vector of `binding`.

    Raises:
        ValueError: The embedder returned the wrong number of rows, or one that doesn't
            fit the vector.
        TypeError: The embedder returned something that isn't a number.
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
    """Check that the embedder of `vector` returned one row for a query.

    Raises:
        ValueError: It returned another number.
    """
    if len(rows) != 1:
        raise ValueError(
            f"the embedder for vector {vector.name!r} "
            f"returned {len(rows)} rows for one query"
        )


def _check_row_count(rows: Sized, *, texts: Sequence[str], vector: Vector) -> None:
    """Check that the embedder of `vector` returned one row for each text.

    Raises:
        ValueError: It returned another number.
    """
    if len(texts) != len(rows):
        raise ValueError(
            f"the embedder for vector {vector.name!r} "
            f"returned {len(rows)} rows for {len(texts)} texts"
        )
