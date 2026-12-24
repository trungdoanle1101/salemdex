"""An index stored in a Qdrant collection."""

import uuid
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final, Self, assert_never

from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import UnexpectedResponse

from salemdex_retrieval.checks import check_positive_int
from salemdex_retrieval.chunks import Chunk, Hit
from salemdex_retrieval.embedders import DenseEmbedder, SparseEmbedder
from salemdex_retrieval.errors import SchemaMismatchError
from salemdex_retrieval.filters import Filter, FilterParser
from salemdex_retrieval.index._embedders import EmbeddedChunk, Embedders
from salemdex_retrieval.index.protocol import check_filter_matches_schema
from salemdex_retrieval.index.qdrant.filters import build_qdrant_filter
from salemdex_retrieval.index.qdrant.payload import (
    WRITTEN_FIELDS,
    decode_payload,
    encode_payload,
    field_key,
    payload_schema_type,
    written_fields_of,
)
from salemdex_retrieval.schema import Schema
from salemdex_retrieval.vectors import (
    Dense,
    DenseDistance,
    DenseQuery,
    DenseValue,
    Sparse,
    SparseModifier,
    SparseQuery,
    SparseValue,
    Vector,
    VectorQuery,
    VectorValue,
)

# Room for every expected `written_fields` entry and this many others; more means the
# collection holds something else entirely, and listing them wouldn't help.
_MAX_EXTRA_ENTRIES = 100

_QDRANT_DISTANCES: dict[DenseDistance, models.Distance] = {
    "cosine": models.Distance.COSINE,
    "dot": models.Distance.DOT,
}
_QDRANT_SPARSE_MODIFIERS: dict[SparseModifier, models.Modifier] = {
    "none": models.Modifier.NONE,
    "idf": models.Modifier.IDF,
}


# What Qdrant stores under a vector's name, and takes as a query for it. Widens with
# each kind of vector: list[list[float]] for multi-dense.
type _QdrantVectorData = list[float] | models.SparseVector


class QdrantIndex:
    """An index that stores its chunks in a Qdrant collection.

    Open one with `QdrantIndex.open`. Every write waits until Qdrant has applied it, so
    a read right after sees it.

    Attributes:
        schema: The schema of the chunks.
    """

    def __init__(
        self,
        *,
        schema: type[Schema],
        client: QdrantClient,
        collection: str,
        embedders: Mapping[Vector, DenseEmbedder | SparseEmbedder],
        lookups: Mapping[str, FilterParser] = MappingProxyType({}),
    ) -> None:
        """Open the index stored in a collection.

        The collection and its payload indexes are created if they don't exist. Existing
        ones are checked against the schema.

        Args:
            schema: The schema of the chunks.
            client: An open client. The index doesn't close it.
            collection: The collection's name.
            embedders: The embedder for each vector of the schema, by the vector itself,
                e.g. `KbChunks.dense`. Each is tried out once, so a wrong one fails
                here.
            lookups: The parsers for lookup scans, by name. Each turns a query into a
                filter, or None if the query names nothing.

        Raises:
            SchemaMismatchError: The embedders, or the collection's vectors, payload
                indexes or stored chunks, don't fit the schema. The message says what
                differs. If the vectors or the chunks differ, index into a new
                collection. If a payload index does, drop it and open again.
            TypeError: A vector is of a kind this backend can't store.
            Exception: An embedder failed when it was tried out, most often because its
                vectors have the wrong size. A note on the error names the vector.
        """
        self._embedders = Embedders(embedders, schema=schema)
        # A copy: a later change to the caller's mapping stays out of the index
        self._lookups: Final = MappingProxyType(dict(lookups))
        _ensure_collection(client=client, collection=collection, schema=schema)
        _check_vectors_fit_schema(client=client, collection=collection, schema=schema)
        _ensure_payload_indexes(client=client, collection=collection, schema=schema)
        _check_points_fit_schema(client=client, collection=collection, schema=schema)
        self.schema: Final = schema
        self._client: Final = client
        self._collection: Final = collection

    @classmethod
    def open(
        cls,
        *,
        schema: type[Schema],
        client: QdrantClient,
        collection: str,
        embedders: Mapping[Vector, DenseEmbedder | SparseEmbedder],
        lookups: Mapping[str, FilterParser] = MappingProxyType({}),
    ) -> Self:
        """Open the index stored in a collection.

        The collection and its payload indexes are created if they don't exist. Existing
        ones are checked against the schema.

        Args:
            schema: The schema of the chunks.
            client: An open client. The index doesn't close it.
            collection: The collection's name.
            embedders: The embedder for each vector of the schema, by the vector itself,
                e.g. `KbChunks.dense`. Each is tried out once, so a wrong one fails
                here.
            lookups: The parsers for lookup scans, by name. Each turns a query into a
                filter, or None if the query names nothing.

        Returns:
            The index.

        Raises:
            SchemaMismatchError: The embedders, or the collection's vectors, payload
                indexes or stored chunks, don't fit the schema. The message says what
                differs. If the vectors or the chunks differ, index into a new
                collection. If a payload index does, drop it and open again.
            TypeError: A vector is of a kind this backend can't store.
            Exception: An embedder failed when it was tried out, most often because its
                vectors have the wrong size. A note on the error names the vector.
        """
        return cls(
            schema=schema,
            client=client,
            collection=collection,
            embedders=embedders,
            lookups=lookups,
        )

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
        self._store(self._embedders.embed_chunks(chunks))

    def find(self, *, where: Filter) -> list[Chunk]:
        """Return the stored chunks that match a filter, in any order.

        It doesn't limit what an asker may see. To answer a user, run a prepared
        statement instead.

        Args:
            where: Which chunks to return.

        Returns:
            The chunks.

        Raises:
            SchemaMismatchError: `where` uses a field the schema doesn't have, or a
                stored chunk doesn't fit the schema.
        """
        check_filter_matches_schema(where, schema=self.schema)
        records = self._scroll_all(build_qdrant_filter(where))
        return [self._to_chunk(record) for record in records]

    def delete(self, *, where: Filter) -> None:
        """Remove the stored chunks that match a filter.

        Args:
            where: Which chunks to remove.

        Raises:
            SchemaMismatchError: `where` uses a field the schema doesn't have. Nothing
                is removed.
        """
        check_filter_matches_schema(where, schema=self.schema)
        self._delete(build_qdrant_filter(where))

    def replace(self, *, where: Filter, with_: Iterable[Chunk]) -> None:
        """Remove the chunks that match a filter, and store others instead.

        The new chunks are stored first, so a reader may briefly see old and new ones
        together, but never neither. If removing the old ones fails, both stay: call it
        again to finish.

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
        batch = self._embedders.embed_chunks(with_)
        self._store(batch)
        self._delete(_left_over(where, kept=[embedded.chunk.id for embedded in batch]))

    def search(
        self, query: str, *, vector: Vector, where: Filter, limit: int
    ) -> list[Hit]:
        """Return the chunks that best match a query, best first.

        In a large collection the search is approximate: it may miss a close chunk, or
        return fewer than `limit`. Declare the fields you often filter by with
        `indexed=True` to keep it accurate.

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
            SchemaMismatchError: `vector` isn't in the schema, `where` uses a field that
                isn't, or a stored chunk doesn't fit the schema.
            ValueError: `limit` isn't a positive `int`, or the embedder returned the
                wrong number of rows or one that doesn't fit the vector.
            TypeError: The embedder returned something that isn't a number.
        """
        check_positive_int(limit, name="limit")
        check_filter_matches_schema(where, schema=self.schema)
        response = self._client.query_points(
            collection_name=self._collection,
            query=_to_qdrant_query(self._embedders.embed_query(query, vector=vector)),
            query_filter=build_qdrant_filter(where),
            limit=limit,
            using=vector.name,
            with_payload=True,
            with_vectors=False,
        )
        return [
            Hit(
                chunk=self._to_chunk(point),
                score=point.score,
            )
            for point in response.points
        ]

    def _store(self, batch: list[EmbeddedChunk]) -> None:
        """Write chunks that are already checked and embedded."""
        # Qdrant refuses an update with no points.
        if not batch:
            return
        points = [
            models.PointStruct(
                id=embedded.chunk.id,
                payload=encode_payload(embedded.chunk),
                vector={
                    vector.name: _to_qdrant_value(value)
                    for vector, value in embedded.vector_values.items()
                },
            )
            for embedded in batch
        ]
        self._client.upsert(collection_name=self._collection, points=points, wait=True)

    def _scroll_all(self, qdrant_filter: models.Filter) -> list[models.Record]:
        """Return every point that `qdrant_filter` matches."""
        records: list[models.Record] = []
        offset: models.ExtendedPointId | None = None
        while True:
            page, offset = self._client.scroll(
                collection_name=self._collection,
                scroll_filter=qdrant_filter,
                offset=offset,
                with_payload=True,
                with_vectors=False,
                limit=1000,
            )
            records.extend(page)
            if offset is None:
                return records

    def _to_chunk(self, point: models.Record | models.ScoredPoint) -> Chunk:
        """Return the chunk stored in a point.

        Raises:
            SchemaMismatchError: The point doesn't fit the schema.
        """
        # No payload reads as an empty one, so the error names the missing keys.
        return decode_payload(
            point_id=point.id, payload=point.payload or {}, schema=self.schema
        )

    def _delete(self, qdrant_filter: models.Filter) -> None:
        """Remove the points that `qdrant_filter` matches."""
        self._client.delete(
            collection_name=self._collection, points_selector=qdrant_filter, wait=True
        )


@dataclass(frozen=True, kw_only=True)
class _VectorConfigs:
    """The Qdrant settings for a schema's vectors.

    Attributes:
        dense: The settings of the dense vectors, by name.
        sparse: The settings of the sparse vectors, by name.
    """

    dense: Mapping[str, models.VectorParams]
    sparse: Mapping[str, models.SparseVectorParams]


def _ensure_collection(
    *, client: QdrantClient, collection: str, schema: type[Schema]
) -> None:
    """Create the collection if it doesn't exist. An existing one isn't checked.

    Raises:
        TypeError: A vector is of a kind this backend can't store.
    """
    if client.collection_exists(collection):
        return

    try:
        configs = _qdrant_vector_configs(schema)
        client.create_collection(
            collection_name=collection,
            vectors_config=configs.dense,
            sparse_vectors_config=configs.sparse,
        )
    except UnexpectedResponse:
        if client.collection_exists(collection):
            return
        raise


def _ensure_payload_indexes(
    *, client: QdrantClient, collection: str, schema: type[Schema]
) -> None:
    """Create the payload indexes that are missing.

    Raises:
        SchemaMismatchError: An existing one has the wrong type. The message names them
            all, and none is created.
    """
    expected_types = {
        field_key(field): payload_schema_type(field)
        for field in schema.fields().values()
        if field.indexed
    }
    expected_types[WRITTEN_FIELDS] = models.PayloadSchemaType.KEYWORD
    actual_types = {
        field_name: index_info.data_type
        for field_name, index_info in client.get_collection(
            collection
        ).payload_schema.items()
    }
    to_create: list[tuple[str, models.PayloadSchemaType]] = []
    problems: list[str] = []
    for key, expected in expected_types.items():
        actual = actual_types.get(key)
        if actual is None:
            to_create.append((key, expected))
        elif actual != expected:
            problems.append(f"field {key}: expected {expected}, actual: {actual}")

    if problems:
        header = f"collection {collection}: mismatch between Schema {schema.__name__} and Qdrant payload:"
        raise SchemaMismatchError("\n".join([header, *problems]))

    for key, field_type in to_create:
        client.create_payload_index(
            collection_name=collection,
            field_name=key,
            field_schema=field_type,
            wait=True,
        )


def _check_vectors_fit_schema(
    *, client: QdrantClient, collection: str, schema: type[Schema]
) -> None:
    """Check that the collection has exactly the schema's vectors and settings.

    Raises:
        SchemaMismatchError: A vector is missing, extra or different, or the collection
            has a single unnamed vector.
    """
    expected = _qdrant_vector_configs(schema)
    params = client.get_collection(collection).config.params
    actual_dense = _named_dense_params(params, collection=collection, schema=schema)
    actual_sparse = params.sparse_vectors or {}
    problems = [
        *_vector_problems(expected.dense, actual_dense, describe=_describe_dense),
        *_vector_problems(expected.sparse, actual_sparse, describe=_describe_sparse),
    ]

    if problems:
        header = (
            f"collection {collection}: vectors don't match schema {schema.__name__}; "
            "re-index into a new collection"
        )
        raise SchemaMismatchError("\n".join([header, *problems]))


def _qdrant_vector_configs(schema: type[Schema]) -> _VectorConfigs:
    """Return the Qdrant settings for the schema's vectors.

    Raises:
        TypeError: A vector is of a kind this backend can't store.
    """
    schema_vectors = schema.vectors()
    dense: dict[str, models.VectorParams] = {}
    sparse: dict[str, models.SparseVectorParams] = {}
    for name, vector in schema_vectors.items():
        if isinstance(vector, Dense):
            dense[name] = models.VectorParams(
                size=vector.size, distance=_QDRANT_DISTANCES[vector.distance]
            )
        elif isinstance(vector, Sparse):
            sparse[name] = models.SparseVectorParams(
                modifier=_QDRANT_SPARSE_MODIFIERS[vector.modifier]
            )
        else:
            raise TypeError(f"unknown vector type {type(vector).__name__}")
    return _VectorConfigs(dense=dense, sparse=sparse)


def _named_dense_params(
    params: models.CollectionParams, *, collection: str, schema: type[Schema]
) -> dict[str, models.VectorParams]:
    """Return the settings of the collection's dense vectors, by name.

    Raises:
        SchemaMismatchError: The collection has a single unnamed vector.
    """
    match params.vectors:
        case None:
            return {}
        case dict():
            return params.vectors
        case models.VectorParams():
            vector_names = ", ".join(name for name in schema.vectors())
            raise SchemaMismatchError(
                f"collection {collection} holds one unnamed vector, "
                f"but schema {schema.__name__} declares named vectors ({vector_names}); "
                "re-index into a new collection"
            )


def _vector_problems[P](
    expected: Mapping[str, P],
    actual: Mapping[str, P],
    *,
    describe: Callable[[P], str],
) -> list[str]:
    """Return how the collection's vectors differ from the schema's, one message each.

    Two vectors with the same name are compared by what `describe` says of them.
    """
    problems: list[str] = []
    for name, expected_params in expected.items():
        actual_params = actual.get(name)
        if actual_params is None:
            problems.append(f"{name}: the schema declares it; the collection lacks it")
            continue

        expected_settings = describe(expected_params)
        actual_settings = describe(actual_params)
        if expected_settings != actual_settings:
            problems.append(
                f"{name}: schema has {expected_settings}; "
                f"collection has {actual_settings}"
            )
    for name in actual:
        if name not in expected:
            problems.append(
                f"{name}: the collection has it; the schema doesn't declare it"
            )
    return problems


def _describe_dense(params: models.VectorParams) -> str:
    """Return the settings of a dense vector, for error messages."""
    multivector = params.multivector_config
    rows = (
        "one row"
        if multivector is None
        else f"many rows ({multivector.comparator.value})"
    )
    return f"size {params.size}, distance {params.distance.value}, {rows}"


def _describe_sparse(params: models.SparseVectorParams) -> str:
    """Return the settings of a sparse vector, for error messages."""
    # A collection created without a modifier reads back None, not Modifier.NONE.
    modifier = params.modifier or models.Modifier.NONE
    return f"modifier {modifier.value}"


def _check_points_fit_schema(
    *, client: QdrantClient, collection: str, schema: type[Schema]
) -> None:
    """Check that every stored chunk has exactly the schema's fields.

    A chunk deleted during the check can make a correct collection look wrong.

    Raises:
        SchemaMismatchError: Some chunks lack a field, or have one the schema doesn't.
            The message counts them for each field.
    """
    # Counted first, so a chunk written between the two requests does no harm
    total = client.count(
        collection_name=collection,
        exact=True,
    ).count
    expected = written_fields_of(schema)
    limit = len(expected) + _MAX_EXTRA_ENTRIES
    points_by_written_field = _count_points_by_written_field(
        client=client, collection=collection, limit=limit
    )
    if len(points_by_written_field) == limit:
        raise SchemaMismatchError(
            f"collection {collection} has over {_MAX_EXTRA_ENTRIES} {WRITTEN_FIELDS} entries "
            f"schema {schema.__name__} doesn't define; "
            "it holds another schema's points or wasn't written by this index"
        )

    problems: list[str] = []
    for entry in sorted(expected):
        if (count := total - points_by_written_field.get(entry, 0)) > 0:
            problems.append(f"{entry}: {count} points lack it")

    points_by_written_field = dict(sorted(points_by_written_field.items()))
    for entry, count in points_by_written_field.items():
        if entry not in expected:
            problems.append(
                f"{entry}: {count} points have it, but the schema doesn't define it"
            )

    if problems:
        header = f"collection {collection}: {WRITTEN_FIELDS} don't match against schema {schema.__name__}"

        raise SchemaMismatchError("\n".join([header, *problems]))


def _count_points_by_written_field(
    *, client: QdrantClient, collection: str, limit: int
) -> dict[str, int]:
    """Return how many points have each of the first `limit` `written_fields`."""
    hits = client.facet(collection, key=WRITTEN_FIELDS, limit=limit, exact=True).hits
    return {str(hit.value): hit.count for hit in hits}


def _left_over(where: Filter, *, kept: list[uuid.UUID]) -> models.Filter:
    """Return a filter for what `where` matches, except the chunks in `kept`."""
    return models.Filter(
        must=[build_qdrant_filter(where)],
        must_not=[models.HasIdCondition(has_id=kept)],
    )


def _to_qdrant_query(query: VectorQuery) -> _QdrantVectorData:
    """Return `query` as Qdrant expects it."""
    match query:
        case DenseQuery(numbers=numbers):
            return list(numbers)
        case SparseQuery(weights=weights):
            return models.SparseVector(
                indices=list(weights), values=list(weights.values())
            )
        case _:
            assert_never(query)


def _to_qdrant_value(value: VectorValue) -> _QdrantVectorData:
    """Return `value` as Qdrant stores it."""
    match value:
        case DenseValue(numbers=numbers):
            return list(numbers)
        case SparseValue(weights=weights):
            return models.SparseVector(
                indices=list(weights), values=list(weights.values())
            )
        case _:
            assert_never(value)
