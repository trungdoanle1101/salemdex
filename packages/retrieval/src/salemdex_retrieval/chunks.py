"""Chunks, the pieces of text that an index stores and a search finds."""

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
    """A piece of text with its fields.

    Read a field with `chunk[KbChunks.document_id]`.

    Attributes:
        id: Unique in the whole index.
        text: The document's own words. Not shown in `repr`, to keep it out of logs.
        embedded_text: The text given to the embedder. Not shown in `repr`.
        field_values: The value of each field: one value for a `One`, a tuple for a
            `Many`.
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
        """Build a chunk.

        Args:
            id: Unique in the whole index. Derive it from what identifies the piece,
                such as its document, version and position, so that writing it again
                replaces it.
            text: The document's own words.
            embedded_text: The text to embed, such as the headings followed by the text;
                None to embed `text`.
            field_values: One value per field, built with `One.value` and `Many.value`.

        Raises:
            TypeError: `id` isn't a `uuid.UUID`.
            ValueError: Two values are for fields with the same name.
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
        """Return the chunk's value for a field.

        Args:
            field: The field to read.

        Returns:
            One value for a `One` field, or a tuple for a `Many` field.

        Raises:
            SchemaMismatchError: The chunk doesn't have this field. One with the same
                name from another schema is a different field.

        Example:
            document_id = chunk[KbChunks.document_id]   # UUID
            headings = chunk[KbChunks.headings]         # tuple[str, ...]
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
        """Check that the chunk has exactly the fields of a schema.

        Args:
            schema: The schema.

        Raises:
            SchemaMismatchError: The chunk lacks a field or has one too many. The
                message lists them all.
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
    """A chunk a search found, with its score.

    Attributes:
        chunk: The chunk.
        score: How well it matches the query; higher is better. It can only be compared
            with other hits of the same search.
    """

    chunk: Chunk
    score: float
