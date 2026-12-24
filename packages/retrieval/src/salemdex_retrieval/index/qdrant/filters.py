"""Turning filters into Qdrant filters."""

import uuid
from collections.abc import Set as AbstractSet
from datetime import datetime
from typing import assert_never

from qdrant_client import models

from salemdex_retrieval.filters import (
    And,
    AnyOf,
    Equals,
    Everything,
    Filter,
    In,
    Not,
    Or,
)
from salemdex_retrieval.index.qdrant.payload import field_key
from salemdex_retrieval.schema import Field

# Not everything: a filter with no conditions matches every chunk, so negate it.
_MATCHES_NOTHING = models.Filter(must_not=[models.Filter()])


def build_qdrant_filter(where: Filter) -> models.Filter:
    """Return the Qdrant filter that matches the same chunks as `where`.

    Args:
        where: The filter, already checked against the schema.

    Returns:
        The Qdrant filter.
    """
    match where:
        case Equals(field=field, value=value):
            return models.Filter(must=[_build_equals_condition(field, value)])
        case In(field=field, values=values) | AnyOf(field=field, values=values):
            return _build_any_value(field, values)
        case And(filters=filters):
            return models.Filter(must=[build_qdrant_filter(f) for f in filters])
        case Or(filters=filters):
            return models.Filter(should=[build_qdrant_filter(f) for f in filters])
        case Not(filter=f):
            return models.Filter(must_not=[build_qdrant_filter(f)])
        case Everything():
            return models.Filter()
        case _:
            assert_never(where)


def _build_any_value[T](field: Field[T], values: AbstractSet[T]) -> models.Filter:
    """Return a filter for chunks with any of the values, or for none if empty."""
    # An empty `should` would match every chunk
    if not values:
        return _MATCHES_NOTHING
    conditions = [_build_equals_condition(field, v) for v in values]
    return models.Filter(should=conditions)


def _build_equals_condition[T](field: Field[T], value: T) -> models.FieldCondition:
    """Return a condition that matches chunks whose field holds `value`.

    Raises:
        TypeError: The value's type isn't supported.
    """
    key = field_key(field)
    match value:
        case uuid.UUID():
            match_uuid = models.MatchValue(value=str(value))
            return models.FieldCondition(key=key, match=match_uuid)
        # int() also matches a bool (a subclass); MatchValue keeps it a bool, so it
        # matches the stored JSON true or false.
        case str() | int():
            return models.FieldCondition(key=key, match=models.MatchValue(value=value))
        # A float field never holds an int: the field turns ints into floats. Qdrant
        # can't match a float exactly, so a range from the value to itself does it.
        case float():
            same_float = models.Range(gte=value, lte=value)
            return models.FieldCondition(key=key, range=same_float)
        case datetime():
            # A range also matches the same instant written with another offset
            same_instant = models.DatetimeRange(gte=value, lte=value)
            return models.FieldCondition(key=key, range=same_instant)
        case _:
            raise TypeError(f"no Qdrant condition for {type(value).__name__}")
