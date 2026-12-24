"""The interface of an index, and a check that every backend uses."""

from collections.abc import Iterable, Mapping
from typing import Protocol, assert_never

from salemdex_retrieval.chunks import Chunk, Hit
from salemdex_retrieval.filters import (
    And,
    AnyOf,
    Equals,
    Everything,
    Filter,
    FilterParser,
    In,
    Not,
    Or,
)
from salemdex_retrieval.schema import Schema
from salemdex_retrieval.vectors import Vector


class Index(Protocol):
    """Stores the chunks of one schema, and finds them by filter or by query.

    It embeds chunks when they're stored and queries when they're searched, with the
    same embedder for both. A failed check or embedding never leaves a write half done.
    """

    @property
    def schema(self) -> type[Schema]:
        """The schema of the chunks. It never changes."""
        ...

    @property
    def lookups(self) -> Mapping[str, FilterParser]:
        """The parsers for lookup scans, by name. They never change.

        Each turns a query into a filter, or None if the query names nothing.
        """
        ...

    def put(self, chunks: Iterable[Chunk]) -> None:
        """Embed chunks and store them. A stored chunk with the same id is replaced.

        Storing the same chunks again changes nothing, so a failed call can be repeated.

        Args:
            chunks: The chunks to store.

        Raises:
            SchemaMismatchError: A chunk doesn't fit the schema. Nothing is stored.
            ValueError: Two chunks have the same id, or an embedder returned the wrong
                number of rows or one that doesn't fit its vector. Nothing is stored.
            TypeError: An embedder returned something that isn't a number. Nothing is
                stored.
        """
        ...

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
        ...

    def delete(self, *, where: Filter) -> None:
        """Remove the stored chunks that match a filter.

        Args:
            where: Which chunks to remove.

        Raises:
            SchemaMismatchError: `where` uses a field the schema doesn't have. Nothing
                is removed.
        """
        ...

    def replace(self, *, where: Filter, with_: Iterable[Chunk]) -> None:
        """Remove the chunks that match a filter, and store others instead.

        A reader may briefly see old and new chunks together, but never neither.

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

        Example:
            index.replace(where=KbChunks.document_id.eq(document_id), with_=new_chunks)
        """
        ...

    def search(
        self, query: str, *, vector: Vector, where: Filter, limit: int
    ) -> list[Hit]:
        """Return the chunks that best match a query, best first.

        It doesn't limit what an asker may see. To answer a user, run a prepared
        statement instead.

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

        Example:
            index.search(question, vector=KbChunks.dense, where=where, limit=20)
        """
        ...


def check_filter_matches_schema(where: Filter, *, schema: type[Schema]) -> None:
    """Check that a filter uses only fields of a schema.

    A field with the same name from another schema is refused.

    Args:
        where: The filter.
        schema: The schema.

    Raises:
        SchemaMismatchError: The filter uses another field. The message names the first
            one found.
    """
    match where:
        case Equals(field=field) | AnyOf(field=field) | In(field=field):
            schema.check_declares(field)
        case And(filters=filters) | Or(filters=filters):
            for f in filters:
                check_filter_matches_schema(f, schema=schema)
        case Not(filter=inner):
            check_filter_matches_schema(inner, schema=schema)
        case Everything():
            pass
        case _:
            assert_never(where)
