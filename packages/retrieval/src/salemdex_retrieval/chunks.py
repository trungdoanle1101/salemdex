"""The pieces of a source that an index stores and search returns."""

import uuid
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, assert_never, overload

from salemdex_retrieval.errors import SchemaMismatchError
from salemdex_retrieval.schema import (
    Field,
    FieldValue,
    Many,
    ManyValues,
    One,
    OneValue,
    Schema,
    describe_mismatch,
)


@dataclass(frozen=True, kw_only=True, init=False)
class Chunk:
    """A piece of a source, as an index stores it and search returns it.

    Attributes:
        id: Unique across the whole index. Derive it from what identifies the piece
            (e.g. document, version, position), so writing it again overwrites it.
        text: The source's own words, returned unchanged by search. Left out of
            `repr`, so it can't reach logs.
        embedded_text: What the model embeds: the text with context added, or the
            text itself. Left out of `repr`.
        field_values: The chunk's value for each field, keyed by the field: one value
            for a `One`, a tuple for a `Many`. Read-only.
    """

    id: uuid.UUID
    text: str = field(repr=False)
    embedded_text: str = field(repr=False)
    field_values: Mapping[Field[Any], Any]

    def __init__(
        self,
        *,
        id: uuid.UUID,
        text: str,
        embedded_text: str | None = None,
        field_values: Iterable[FieldValue],
    ) -> None:
        """Build a chunk, keeping its own read-only copy of the field values.

        Args:
            id: Unique across the whole index.
            text: The source's own words.
            embedded_text: What the model embeds, such as the headings path followed
                by the text. Left out, the text itself is embedded.
            field_values: One value per field, built by `One.value` and `Many.value`.

        Raises:
            TypeError: `id` isn't a `uuid.UUID`.
            ValueError: Two field values have one name: the same field twice, or
                fields from different schemas.
        """
        if type(id) is not uuid.UUID:
            raise TypeError("id must be of type uuid.UUID")

        by_field: dict[Field[Any], Any] = {}
        seen_names: set[str] = set()
        for field_value in field_values:
            name = field_value.field.name
            if name in seen_names:
                raise ValueError(f"duplicate field: {name}")
            seen_names.add(name)

            match field_value:
                case OneValue(field=key, value=value):
                    by_field[key] = value
                case ManyValues(field=key, values=values):
                    by_field[key] = values
                case _:
                    assert_never(field_value)

        object.__setattr__(self, "id", id)
        object.__setattr__(self, "text", text)
        object.__setattr__(
            self, "embedded_text", embedded_text if embedded_text is not None else text
        )
        object.__setattr__(self, "field_values", MappingProxyType(by_field))

    @overload
    def __getitem__[T](self, field: One[T]) -> T: ...

    @overload
    def __getitem__[T](self, field: Many[T]) -> tuple[T, ...]: ...

    def __getitem__(self, field: Field[Any]) -> Any:
        """Return the chunk's value for `field`, typed by the field.

        Example:
            document_id = chunk[KbChunks.document_id]   # UUID
            headings = chunk[KbChunks.headings]         # tuple[str, ...]

        Args:
            field: The field to read. Fields are compared as objects, not by name.

        Returns:
            The value for a `One` field; the values, as a tuple and possibly empty,
            for a `Many` field.

        Raises:
            SchemaMismatchError: The chunk holds no value for `field`, such as another
                schema's field with the same name as one of its own.
        """
        if field not in self.field_values:
            in_another = (
                " (another schema's field)"
                if field.name in {f.name for f in self.field_values}
                else ""
            )
            raise SchemaMismatchError(
                f"chunk {self.id}: no field {field.name!r}{in_another}"
            )
        return self.field_values[field]

    def check_fits(self, schema: type[Schema]) -> None:
        """Check that the chunk has a value for each of `schema`'s fields, and no other.

        Fields are compared as objects, not by name: a field from another schema with
        the same name doesn't fit. An empty `Many` counts as a value.

        Args:
            schema: The schema of the index the chunk is written to or read from.

        Raises:
            SchemaMismatchError: The chunk holds fields `schema` doesn't have, or lacks
                some it has. One error names the chunk id and every such field.
        """
        field_problems = describe_mismatch(
            list(self.field_values),
            schema=schema,
            kind="field",
        )
        if field_problems:
            raise SchemaMismatchError(f"chunk {self.id}: {'; '.join(field_problems)}")


@dataclass(frozen=True, kw_only=True)
class Hit:
    """A chunk a search found, with its score for the query.

    Holds the `Chunk` alone, as `find` returns it: nothing that reads a hit needs its
    vectors.

    Attributes:
        chunk: The chunk found.
        score: How near the chunk is to the query, by the vector's distance: higher
            is nearer, for both cosine and dot. Comparable only with the other hits of
            the same search, never across vectors or queries.
    """

    chunk: Chunk
    score: float
