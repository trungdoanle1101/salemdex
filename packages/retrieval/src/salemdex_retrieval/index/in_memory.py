"""An index kept in memory, for tests and small local runs."""

import heapq
import math
import uuid
from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from types import MappingProxyType
from typing import Final, assert_never

from salemdex_retrieval.checks import check_positive_int
from salemdex_retrieval.chunks import Chunk, Hit
from salemdex_retrieval.embedders import DenseEmbedder, SparseEmbedder
from salemdex_retrieval.filters import (
    Filter,
    FilterParser,
    build_chunk_matcher,
)
from salemdex_retrieval.index._embedders import EmbeddedChunk, Embedders
from salemdex_retrieval.index.protocol import check_filter_matches_schema
from salemdex_retrieval.schema import Schema
from salemdex_retrieval.vectors import (
    DenseDistance,
    DenseQuery,
    DenseValue,
    SparseQuery,
    SparseValue,
    Vector,
    VectorQuery,
)


class InMemoryIndex:
    """An index that keeps its chunks in memory.

    It can't be used from several threads or processes at once.

    Attributes:
        schema: The schema of the chunks.
    """

    def __init__(
        self,
        *,
        schema: type[Schema],
        embedders: Mapping[Vector, DenseEmbedder | SparseEmbedder],
        lookups: Mapping[str, FilterParser] = MappingProxyType({}),
    ) -> None:
        """Build an empty index.

        Args:
            schema: The schema of the chunks.
            embedders: The embedder for each vector of the schema, by the vector itself,
                e.g. `KbChunks.dense`. Each is tried out once, so a wrong one fails
                here.
            lookups: The parsers for lookup scans, by name. Each turns a query into a
                filter, or None if the query names nothing.

        Raises:
            SchemaMismatchError: A vector of the schema has no embedder, or an embedder
                is given for a vector the schema doesn't have. The message names them
                all.
            TypeError: A vector is neither dense nor sparse.
            Exception: An embedder failed when it was tried out, most often because its
                vectors have the wrong size. A note on the error names the vector.
        """
        self.schema: Final = schema
        self._embedders = Embedders(embedders, schema=schema)
        # A copy: a later change to the caller's mapping stays out of the index
        self._lookups: Final = MappingProxyType(dict(lookups))
        self._embedded_chunks: dict[uuid.UUID, EmbeddedChunk] = {}

    @property
    def lookups(self) -> Mapping[str, FilterParser]:
        """The parsers for lookup scans, by name. They never change."""
        return self._lookups

    def put(self, chunks: Iterable[Chunk]) -> None:
        """Embed chunks and store them. A stored chunk with the same id is replaced.

        Args:
            chunks: The chunks to store.

        Raises:
            SchemaMismatchError: A chunk doesn't fit the schema. Nothing is stored.
            ValueError: Two chunks have the same id, or an embedder returned the wrong
                number of rows or one that doesn't fit its vector. Nothing is stored.
            TypeError: An embedder returned something that isn't a number. Nothing is
                stored.
        """
        embedded_chunks = self._embedders.embed_chunks(chunks)
        for embedded in embedded_chunks:
            self._embedded_chunks[embedded.chunk.id] = embedded

    def find(self, *, where: Filter) -> list[Chunk]:
        """Return the stored chunks that match a filter, in any order.

        It doesn't limit what an asker may see. To answer a user, run a prepared
        statement instead.

        Args:
            where: Which chunks to return.

        Returns:
            The chunks.

        Raises:
            SchemaMismatchError: `where` uses a field the schema doesn't have.
        """
        check_filter_matches_schema(where, schema=self.schema)
        matches = build_chunk_matcher(where)
        return [
            embedded.chunk
            for embedded in self._embedded_chunks.values()
            if matches(embedded.chunk)
        ]

    def delete(self, *, where: Filter) -> None:
        """Remove the stored chunks that match a filter.

        Args:
            where: Which chunks to remove.

        Raises:
            SchemaMismatchError: `where` uses a field the schema doesn't have. Nothing
                is removed.
        """
        check_filter_matches_schema(where, schema=self.schema)
        matches = build_chunk_matcher(where)
        self._remove(matches)

    def replace(self, *, where: Filter, with_: Iterable[Chunk]) -> None:
        """Remove the chunks that match a filter, and store others instead.

        The new chunks are embedded before any is removed.

        Args:
            where: Which chunks to remove.
            with_: The chunks to store. They don't have to match `where`.

        Raises:
            SchemaMismatchError: `where` uses a field the schema doesn't have, or a new
                chunk doesn't fit it. Nothing changes.
            ValueError: Two new chunks have the same id, or an embedder returned the
                wrong number of rows or one that doesn't fit its vector. Nothing
                changes.
            TypeError: An embedder returned something that isn't a number. Nothing
                changes.
        """
        check_filter_matches_schema(where, schema=self.schema)
        matches = build_chunk_matcher(where)
        batch = self._embedders.embed_chunks(with_)
        self._remove(matches)
        for embedded in batch:
            self._embedded_chunks[embedded.chunk.id] = embedded

    def search(
        self, query: str, *, vector: Vector, where: Filter, limit: int
    ) -> list[Hit]:
        """Return the chunks that best match a query, best first.

        It scores every chunk that matches `where`.

        A sparse vector finds only chunks that share an id with the query, so it may
        return fewer than `limit`.

        Args:
            query: The text to search for.
            vector: The vector to search, e.g. `KbChunks.dense`.
            where: Which chunks may be found, applied before ranking.
            limit: The most chunks to return.

        Returns:
            The chunks with their scores. Equal scores come in any order.

        Raises:
            SchemaMismatchError: `vector` isn't in the schema, or `where` uses a field
                that isn't.
            ValueError: `limit` isn't a positive `int`, or the embedder returned the
                wrong number of rows or one that doesn't fit the vector.
            TypeError: The embedder returned something that isn't a number.
        """
        check_positive_int(limit, name="limit")
        check_filter_matches_schema(where, schema=self.schema)
        matches = build_chunk_matcher(where)
        embedded_query = self._embedders.embed_query(query, vector=vector)

        if (
            isinstance(embedded_query, SparseQuery)
            and embedded_query.vector.modifier == "idf"
        ):
            embedded_query = _weighted_by_idf(
                embedded_query, stored=self._embedded_chunks.values()
            )
        hits = [
            Hit(chunk=embedded.chunk, score=_score(embedded, query=embedded_query))
            for embedded in self._embedded_chunks.values()
            if matches(embedded.chunk) and _shares_an_id(embedded, query=embedded_query)
        ]
        return heapq.nlargest(limit, hits, key=lambda hit: hit.score)

    def _remove(self, matches: Callable[[Chunk], bool]) -> None:
        self._embedded_chunks = {
            chunk_id: embedded
            for chunk_id, embedded in self._embedded_chunks.items()
            if not matches(embedded.chunk)
        }


def _weighted_by_idf(
    query: SparseQuery, *, stored: Iterable[EmbeddedChunk]
) -> SparseQuery:
    """Return `query` with rare ids counting more, as Qdrant does for `modifier="idf"`.

    Every stored chunk with at least one weight is counted.

    Raises:
        TypeError: A stored value isn't sparse.
    """
    values: list[SparseValue] = []
    for chunk in stored:
        value = chunk.vector_values[query.vector]
        if not isinstance(value, SparseValue):
            raise TypeError(
                f"vector {query.vector.name!r} holds a {type(value).__name__}, "
                f"not a value for {type(query).__name__}"
            )
        if value.weights:
            values.append(value)
    document_frequencies = Counter(
        sparse_id
        for sparse_id in query.weights
        for value in values
        if sparse_id in value.weights
    )
    new_weights = {
        sparse_id: weight
        * _idf(document_frequencies[sparse_id], chunk_count=len(values))
        for sparse_id, weight in query.weights.items()
    }

    return SparseQuery(vector=query.vector, weights=MappingProxyType(new_weights))


def _shares_an_id(embedded: EmbeddedChunk, *, query: VectorQuery) -> bool:
    """Return whether the chunk can be found by `query`.

    A sparse value must share an id with the query. A dense one always can be found.

    Raises:
        TypeError: The chunk's value and the query are of different kinds.
    """
    value = embedded.vector_values[query.vector]
    match value, query:
        case DenseValue(), DenseQuery():
            return True
        case SparseValue(weights=stored), SparseQuery(weights=asked):
            return not asked.keys().isdisjoint(stored)
        case _:
            raise TypeError(
                f"vector {query.vector.name!r} holds a {type(value).__name__}, "
                f"not a value for {type(query).__name__}"
            )


def _score(embedded: EmbeddedChunk, *, query: VectorQuery) -> float:
    """Return the chunk's score for `query`.

    Raises:
        TypeError: The chunk's value and the query are of different kinds.
    """
    value = embedded.vector_values[query.vector]
    match value, query:
        case DenseValue(vector=vector, numbers=stored), DenseQuery(numbers=asked):
            return _dense_score(stored, asked, distance=vector.distance)
        case SparseValue(weights=stored), SparseQuery(weights=asked):
            return _sparse_score(stored, asked)
        case _:
            raise TypeError(
                f"vector {query.vector.name!r} holds a {type(value).__name__}, "
                f"not a value for {type(query).__name__}"
            )


def _dense_score(
    stored: tuple[float, ...], asked: tuple[float, ...], *, distance: DenseDistance
) -> float:
    """Return how close two dense vectors are by `distance`; higher is closer."""
    match distance:
        case "dot":
            return math.sumprod(stored, asked)
        case "cosine":
            norms = math.hypot(*stored) * math.hypot(*asked)
            # A zero vector scores 0.0, as it does in Qdrant.
            return math.sumprod(stored, asked) / norms if norms else 0.0
        case _:
            assert_never(distance)


def _sparse_score(stored: Mapping[int, float], asked: Mapping[int, float]) -> float:
    """Return the dot product of two sparse vectors over the ids they share."""
    return sum(
        weight * stored.get(sparse_id, 0.0) for sparse_id, weight in asked.items()
    )


def _idf(document_frequency: int, *, chunk_count: int) -> float:
    """Return how much an id counts, given how many of the chunks have it.

    It uses Qdrant's formula: the more chunks have the id, the less it counts.
    """
    return math.log(
        1 + (chunk_count - document_frequency + 0.5) / (document_frequency + 0.5)
    )
