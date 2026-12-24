"""How a chunk is stored in a Qdrant point, and read back.

The chunk's id is the point's id. The rest is its payload:

    {
        "text": "…",
        "embedded_text": "…",
        "field_values": {"document_id": "3f2a…", "version": 2, "groups": ["…"]},
        "written_fields": ["document_id:uuid:one", "groups:uuid:many",
        "version:int:one"],
    }

A `UUID` is stored as a string, a `datetime` in ISO 8601 with its offset, and the values
of a `Many` field as a list. `written_fields` lists the fields the chunk was stored
with, each as `name:type:one|many`.

If you change this layout, every existing collection must be indexed again.
"""

import uuid
from collections.abc import Mapping
from datetime import datetime
from typing import Any

from qdrant_client import models

from salemdex_retrieval.chunks import Chunk
from salemdex_retrieval.errors import SchemaMismatchError
from salemdex_retrieval.schema import Field, FieldValue, Many, One, Schema

TEXT = "text"
EMBEDDED_TEXT = "embedded_text"
# Under their own key, so a field named `text` can't overwrite the chunk's text
FIELD_VALUES = "field_values"
# Qdrant can't tell a missing list from an empty one; this lets it count the points
# that lack a field
WRITTEN_FIELDS = "written_fields"

# What one stored value becomes: a UUID or a datetime is stored as a string.
type _JsonScalar = str | int | float | bool

# Each top-level key, the type its value must have, and that type as a message says it.
_PAYLOAD_KEYS: tuple[tuple[str, type, str], ...] = (
    (TEXT, str, "a string"),
    (EMBEDDED_TEXT, str, "a string"),
    (FIELD_VALUES, Mapping, "a mapping"),
    (WRITTEN_FIELDS, list, "a list"),
)

# The payload index for each value type, matching how `_encode_value` stores it: a UUID
# as its string in a `uuid` index, a datetime as ISO 8601 in a `datetime` index.
_INDEX_TYPES: Mapping[type, models.PayloadSchemaType] = {
    uuid.UUID: models.PayloadSchemaType.UUID,
    str: models.PayloadSchemaType.KEYWORD,
    bool: models.PayloadSchemaType.BOOL,
    int: models.PayloadSchemaType.INTEGER,
    float: models.PayloadSchemaType.FLOAT,
    datetime: models.PayloadSchemaType.DATETIME,
}

# The type part of each `written_fields` entry. It's stored in every point, so renaming
# one means re-indexing; it doesn't follow Python's class names for that reason.
_STORED_TYPE_NAMES: Mapping[type, str] = {
    uuid.UUID: "uuid",
    str: "str",
    bool: "bool",
    int: "int",
    float: "float",
    datetime: "datetime",
}


def encode_payload(chunk: Chunk) -> dict[str, Any]:
    """Return the payload that stores a chunk.

    Args:
        chunk: The chunk, already checked against the schema.

    Returns:
        The payload, made of JSON values only.
    """

    return {
        TEXT: chunk.text,
        EMBEDDED_TEXT: chunk.embedded_text,
        FIELD_VALUES: {
            field.name: _encode_field_value(field, value)
            for field, value in chunk.field_values.items()
        },
        WRITTEN_FIELDS: sorted(written_field(field) for field in chunk.field_values),
    }


def decode_payload(
    *,
    point_id: models.ExtendedPointId,
    payload: Mapping[str, Any],
    schema: type[Schema],
) -> Chunk:
    """Return the chunk stored in a point, checked against the schema.

    Args:
        point_id: The point's id.
        payload: The point's payload.
        schema: The schema of the index.

    Returns:
        The chunk, equal to the one that was stored.

    Raises:
        SchemaMismatchError: The payload lacks a key, has a value of the wrong type, or
            doesn't have exactly the schema's fields. The message names the point.
    """
    id_as_uuid = _decode_point_id(point_id)

    missing = [key for key, _, _ in _PAYLOAD_KEYS if key not in payload]
    if missing:
        raise SchemaMismatchError(
            f"point {point_id}: payload is missing {', '.join(missing)}"
        )

    for key, expected_type, described_as in _PAYLOAD_KEYS:
        if not isinstance(payload[key], expected_type):
            raise SchemaMismatchError(
                f"point {point_id}: {key} is not {described_as}, "
                f"got {type(payload[key]).__name__}"
            )

    _check_written_fields(payload[WRITTEN_FIELDS], schema=schema, point_id=id_as_uuid)

    field_values = _decode_field_values(payload, schema=schema, point_id=id_as_uuid)

    chunk = Chunk(
        id=id_as_uuid,
        text=payload[TEXT],
        embedded_text=payload[EMBEDDED_TEXT],
        field_values=field_values,
    )
    chunk.check_fits(schema)
    return chunk


def field_key(field: Field[Any]) -> str:
    """Return where a field is in the payload, for filters and payload indexes.

    Args:
        field: The field.

    Returns:
        The key, e.g. `field_values.document_id`.
    """
    return f"{FIELD_VALUES}.{field.name}"


def written_field(field: Field[Any]) -> str:
    """Return a field's entry in `written_fields`.

    Args:
        field: The field.

    Returns:
        The entry, e.g. `groups:uuid:many`.

    Raises:
        TypeError: `field` is neither a `One` nor a `Many`.
    """
    name = field.name
    stored_type = _STORED_TYPE_NAMES[field.value_type]
    match field:
        case One():
            field_type = "one"
        case Many():
            field_type = "many"
        case _:
            raise TypeError(
                f"unknown field type {type(field).__name__!r}; must be One or Many"
            )

    return f"{name}:{stored_type}:{field_type}"


def written_fields_of(schema: type[Schema]) -> set[str]:
    """Return the `written_fields` entries of a schema.

    Args:
        schema: The schema.

    Returns:
        One entry per field.
    """
    return {written_field(f) for f in schema.fields().values()}


def payload_schema_type(field: Field[Any]) -> models.PayloadSchemaType:
    """Return the type of payload index a field needs.

    Args:
        field: The field.

    Returns:
        The type, e.g. `uuid` for a `UUID` field.
    """
    return _INDEX_TYPES[field.value_type]


def _check_written_fields(
    written_fields: list[object], *, schema: type[Schema], point_id: uuid.UUID
) -> None:
    """Check that a point was stored with exactly the schema's fields.

    Raises:
        SchemaMismatchError: An entry is missing, extra or not a string. The message
            names the point.
    """
    actual: set[str] = set()
    for entry in written_fields:
        if not isinstance(entry, str):
            raise SchemaMismatchError(
                f"point {point_id}: "
                f"{WRITTEN_FIELDS} contains a non-string: {written_fields}"
            )
        actual.add(entry)
    expected = written_fields_of(schema)
    missing = expected - actual
    extra = actual - expected
    if extra or missing:
        message = f"point {point_id}: {WRITTEN_FIELDS} don't match against schema {schema.__name__}"
        if extra:
            message += "\n" + "extra: " + ", ".join(sorted(extra))
        if missing:
            message += "\n" + "missing: " + ", ".join(sorted(missing))
        raise SchemaMismatchError(message)


def _encode_field_value(
    field: Field[Any], value: Any
) -> _JsonScalar | list[_JsonScalar]:
    """Return a field's value as JSON.

    Raises:
        TypeError: `field` is neither a `One` nor a `Many`.
    """
    match field:
        case One():
            return _encode_value(value)
        case Many():
            return [_encode_value(v) for v in value]
        case _:
            raise TypeError(
                f"unknown field type {type(field).__name__!r}; must be One or Many"
            )


def _encode_value(value: object) -> _JsonScalar:
    """Return one value as JSON.

    Raises:
        TypeError: The value's type isn't supported.
    """
    match value:
        case uuid.UUID():
            return str(value)
        case datetime():
            return value.isoformat()
        # A bool is an int, and is stored as itself.
        case str() | int() | float():
            return value
        case _:
            raise TypeError(f"no JSON form for {type(value).__name__}")


def _decode_field_values(
    payload: Mapping[str, Any], *, schema: type[Schema], point_id: uuid.UUID
) -> list[FieldValue]:
    """Return the field values stored in a payload, each checked by its field.

    Raises:
        SchemaMismatchError: A key isn't a field of the schema, or a value is wrong. The
            message names the point and the key.
    """
    field_values_dict: Mapping[str, object] = payload[FIELD_VALUES]
    schema_fields = schema.fields()
    field_values: list[FieldValue] = []
    mismatched = [key for key in field_values_dict if schema_fields.get(key) is None]
    if mismatched:
        message = (
            f"point {point_id}: keys not in schema {schema.__name__}: "
            + ", ".join(mismatched)
        )
        raise SchemaMismatchError(message)

    for key, raw in field_values_dict.items():
        try:
            field_values.append(_decode_field_value(schema_fields[key], raw))
        except (TypeError, ValueError) as error:
            raise SchemaMismatchError(f"point {point_id}: {key}: {error}") from error
    return field_values


def _decode_field_value(field: Field[Any], raw: object) -> FieldValue:
    """Return a field's value from its JSON, checked by the field.

    Raises:
        TypeError: A value has the wrong type, or `field` is neither a `One` nor a
            `Many`.
        ValueError: A value has the right type but the wrong form.
    """
    match field:
        case One():
            return field.value(_decode_value(raw, value_type=field.value_type))

        case Many():
            if not isinstance(raw, list):
                raise TypeError(f"expected a list, got {type(raw).__name__}")
            return field.value(
                [_decode_value(value, value_type=field.value_type) for value in raw]
            )

        case _:
            raise TypeError(
                f"unknown field type {type(field).__name__!r}; must be One or Many"
            )


def _decode_value(raw: object, *, value_type: type) -> object:
    """Return one value from its JSON.

    Raises:
        TypeError: A `UUID` or `datetime` isn't stored as a string.
        ValueError: A `UUID` or `datetime` string is malformed.
    """
    if value_type not in (uuid.UUID, datetime):
        return raw
    if not isinstance(raw, str):
        raise TypeError(f"expected a string, got {type(raw).__name__}")
    if value_type is uuid.UUID:
        return uuid.UUID(raw)
    return datetime.fromisoformat(raw)


def _decode_point_id(point_id: models.ExtendedPointId) -> uuid.UUID:
    """Return the chunk's id from the point's.

    Raises:
        SchemaMismatchError: The point's id isn't a UUID.
    """
    match point_id:
        case uuid.UUID():
            return point_id
        case str():
            try:
                return uuid.UUID(point_id)
            except ValueError as error:
                raise SchemaMismatchError(
                    f"point {point_id}: id is not a valid UUID"
                ) from error
        case int():
            raise SchemaMismatchError(f"point {point_id}: id is an integer, not a UUID")
