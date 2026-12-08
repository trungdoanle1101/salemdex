"""The interface every index backend implements, and the checks they share.

Each backend (in memory, Qdrant) must behave as `Index` describes; the shared tests in
`tests/index` hold every backend to it.
"""

from collections.abc import Iterable, Mapping
from types import MappingProxyType
from typing import Protocol, assert_never

from salemdex_retrieval.checks import to_stripped_str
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
    """Chunks of one schema: stored by id, selected by filters, ranked by questions.

    A backend is built with one embedder for each of the schema's vectors, and embeds
    on both sides with it: chunks on the way in, questions in `search`. So passages
    and questions are always embedded by the same model. Reads return chunks without
    their vectors.

    Every filter is checked against the schema before any chunk is read or changed,
    and every write is checked and embedded in full before any chunk is stored: a
    write either happens whole or not at all.

    Apps build a backend (`InMemoryIndex`, `QdrantIndex`) and never name this
    protocol; the engine reads it.
    """

    @property
    def schema(self) -> type[Schema]:
        """The schema every chunk and every filter field must belong to; never changes."""
        ...

    @property
    def lookups(self) -> Mapping[str, FilterParser]:
        """The parser behind each lookup scan a statement may name on this index.

        Each reads a question into a filter on the schema's fields, or `None` when
        the question names nothing to look up. The index only holds them; the engine
        runs them, ANDs the filter with the run's `where` and reads the matches with
        `find`. Read-only, and never changes.
        """
        ...

    def put(self, chunks: Iterable[Chunk]) -> None:
        """Embed `chunks` and store them, overwriting any stored chunk with the same id.

        Every chunk is checked against the schema before any is embedded, so a wrong
        chunk costs no model call. Writing the same chunks again changes nothing, so a
        retried write is safe.

        Args:
            chunks: The chunks to store, without vectors: the index's embedders fill
                them from each chunk's `embedded_text`.

        Raises:
            SchemaMismatchError: A chunk doesn't fit the schema. Nothing is stored.
            ValueError: Two chunks share an id, or an embedder returned a row that
                doesn't fit its vector. Nothing is stored.
            TypeError: An embedder returned something that isn't a number or a
                weight. Nothing is stored.
        """
        ...

    def find(self, *, where: Filter) -> list[Chunk]:
        """Return the stored chunks that `where` matches, in no promised order.

        This reads without any asker's filter. Only indexing code, tests and the
        engine may call it; anything serving a user searches through a prepared
        statement, which the app gives its filter.

        Args:
            where: Which chunks to return.

        Raises:
            SchemaMismatchError: `where` uses a field that isn't in the schema.
        """
        ...

    def delete(self, *, where: Filter) -> None:
        """Remove the stored chunks that `where` matches.

        Args:
            where: Which chunks to remove.

        Raises:
            SchemaMismatchError: `where` uses a field that isn't in the schema.
                Nothing is removed.
        """
        ...

    def replace(self, *, where: Filter, with_: Iterable[Chunk]) -> None:
        """Remove the chunks that `where` matches and store `with_` in their place.

        Like SQL's DELETE … WHERE then INSERT: the new chunks needn't match `where`.
        A stored chunk with a new chunk's id is overwritten, as in `put`. The new
        chunks are embedded before anything is removed, so a failing embedder leaves
        the stored chunks as they were. A backend that can't make the two steps
        atomic (Qdrant) writes the new chunks first: a reader may briefly see old and
        new chunks together, but never neither.

        Example:
            index.replace(where=KbChunks.document_id.eq(doc_id), with_=new_chunks)

        Args:
            where: Which chunks to remove.
            with_: The chunks to store instead, without vectors, as in `put`.

        Raises:
            SchemaMismatchError: `where` uses a field that isn't in the schema, or a
                new chunk doesn't fit it. Nothing is changed.
            ValueError: Two new chunks share an id, or an embedder returned a row
                that doesn't fit its vector. Nothing is changed.
            TypeError: An embedder returned something that isn't a number or a
                weight. Nothing is changed.
        """
        ...

    def search(
        self, query: str, *, vector: Vector, where: Filter, limit: int
    ) -> list[Hit]:
        """Embed `query` for `vector` and return the nearest chunks `where` matches.

        Hits come best first. `query` is embedded by the embedder that filled
        `vector`, so a question is never compared with passages of another model.

        `where` is applied before ranking, never after: a chunk it doesn't match takes
        no place among the hits, so `limit` is filled by matching chunks whenever there
        are enough. Hits with equal scores come in no promised order.

        How the score is read depends on `vector`. A dense one compares by its
        `distance`. A sparse one is the dot product over the ids the query and the chunk
        share, so a chunk sharing none isn't a hit, and `limit` may go unfilled; with
        `modifier="idf"`, each query weight is first multiplied by its id's IDF over
        every stored chunk with at least one weight, whatever `where` matches.

        Like `find`, this applies no asker's filter of its own. The engine passes the
        run's filter in `where`; anything serving a user searches through a prepared
        statement.

        Example:
            index.search(question, vector=KbChunks.dense, where=where, limit=20)

        Args:
            query: The question's text.
            vector: Which of the schema's vectors to search, e.g. `KbChunks.dense`.
            where: Which chunks may be returned. Required, so that no search can
                forget its filter.
            limit: The most hits to return; a positive `int`.

        Returns:
            At most `limit` hits, each holding a chunk without its vectors and its
            score for `query`.

        Raises:
            SchemaMismatchError: `vector` isn't in the schema, or `where` uses a
                field that isn't. Nothing is read.
            ValueError: `limit` isn't a positive `int`, or the embedder returned
                other than one row, or a row that doesn't fit `vector`. Nothing is
                read.
            TypeError: The embedder returned something that isn't a number or a
                weight. Nothing is read.
        """
        ...


def check_filter_matches_schema(where: Filter, *, schema: type[Schema]) -> None:
    """Check that every field `where` uses is one of `schema`'s fields.

    Every backend calls it before reading or changing anything, so a wrong filter
    changes nothing. Fields are compared as objects, not by name, as in
    `Chunk.check_fits`. Values aren't checked again: `eq()` and `any_of()` checked them
    against their field when the filter was built.

    Args:
        where: The filter about to be run.
        schema: The schema of the index it runs on.

    Raises:
        SchemaMismatchError: `where` uses a field that isn't in `schema`, or another
            schema's field with the same name. The message names the first one found.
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


def checked_lookups(
    lookups: Mapping[str, FilterParser], *, schema: type[Schema]
) -> Mapping[str, FilterParser]:
    """Return a read-only copy of `lookups`, after checking each name.

    Every backend calls it when built. A statement names a lookup scan as it names a
    vector scan, so a lookup's name must be one a statement can hold, and must not be
    a vector's: the engine derives a scan from each, and `scan("dense")` must mean one
    of them. The copy keeps a later change to the caller's mapping out of the index.

    Args:
        lookups: The parser behind each lookup scan, by the scan's name.
        schema: The schema of the index the lookups read.

    Returns:
        The same parsers under the same names, read-only.

    Raises:
        TypeError: A name isn't a `str`.
        ValueError: A name is empty, has whitespace at either end, or is the name of
            one of the schema's vectors.
    """
    vectors = schema.vectors()
    for name in lookups:
        if name != to_stripped_str(name, name="lookup's name"):
            raise ValueError("lookup's name must be stripped")
        if name in vectors:
            raise ValueError(
                f"lookup's name {name!r} is already a vector name "
                f"in schema {schema.__name__}"
            )
    return MappingProxyType(dict(lookups))
