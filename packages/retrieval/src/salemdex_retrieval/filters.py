"""Filters, which choose the chunks that a search, a read or a delete applies to.

Build them from a schema's fields, and combine them with `and_`, `or_` and `not_`:

    and_(KbChunks.document_id.eq(document_id), not_(KbChunks.version.eq(2)))
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, assert_never, get_args, get_origin

if TYPE_CHECKING:
    from salemdex_retrieval.chunks import Chunk
    from salemdex_retrieval.schema import Many, One

# Any filter, whatever its field's type: what searches, writes and backends accept.
type Filter = Equals[Any] | In[Any] | AnyOf[Any] | And | Or | Not | Everything

# The app's function reading a query into a filter on the schema's fields, or None
# when the query names nothing to look up
type FilterParser = Callable[[str], Filter | None]


@dataclass(frozen=True, kw_only=True)
class Equals[T]:
    """Matches the chunks whose value for a field equals `value`.

    Build one with `One.eq`.

    Attributes:
        field: The field to compare.
        value: The value to match.
    """

    field: One[T]
    value: T


@dataclass(frozen=True, kw_only=True)
class In[T]:
    """Matches the chunks whose value for a field is one of `values`.

    Build one with `One.in_`.

    Attributes:
        field: The field to compare.
        values: The values to match. If there are none, no chunk matches.
    """

    field: One[T]
    values: frozenset[T]


@dataclass(frozen=True, kw_only=True)
class AnyOf[T]:
    """Matches the chunks that have at least one of `values` in a field.

    Build one with `Many.any_of`.

    Attributes:
        field: The field to look in.
        values: The values to match. If there are none, no chunk matches.
    """

    field: Many[T]
    values: frozenset[T]


@dataclass(frozen=True, kw_only=True)
class Not:
    """Matches the chunks that `filter` doesn't match.

    Build one with `not_`.

    Attributes:
        filter: The filter to reverse.
    """

    filter: Filter

    def __post_init__(self) -> None:
        check_is_filter(self.filter, owner="Not(...)")


def not_(ft: Filter, /) -> Not:
    """Return a filter for the chunks that `ft` doesn't match.

    Args:
        ft: The filter to reverse.

    Returns:
        The filter.

    Raises:
        TypeError: `ft` isn't a filter.

    Example:
        not_(KbChunks.version.eq(2))
    """
    return Not(filter=ft)


@dataclass(frozen=True, kw_only=True)
class And:
    """Matches the chunks that every one of `filters` matches.

    Build one with `and_`.

    Attributes:
        filters: The filters; at least one.
    """

    filters: tuple[Filter, ...]

    def __post_init__(self) -> None:
        _check_filters(self.filters, owner="And(...)")


def and_(*filters: Filter) -> And:
    """Return a filter for the chunks that every one of `filters` matches.

    An empty `and_()` is refused, so a list of conditions that turns out empty can't
    match every chunk by accident.

    Args:
        filters: The filters that must all match; at least one.

    Returns:
        The filter.

    Raises:
        ValueError: No filter is given.
        TypeError: An argument isn't a filter.

    Example:
        and_(KbChunks.document_id.eq(document_id), not_(KbChunks.version.eq(2)))
    """
    return And(filters=filters)


@dataclass(frozen=True, kw_only=True)
class Or:
    """Matches the chunks that at least one of `filters` matches.

    Build one with `or_`.

    Attributes:
        filters: The filters; at least one.
    """

    filters: tuple[Filter, ...]

    def __post_init__(self) -> None:
        _check_filters(self.filters, owner="Or(...)")


def or_(*filters: Filter) -> Or:
    """Return a filter for the chunks that at least one of `filters` matches.

    Args:
        filters: The filters of which one must match; at least one.

    Returns:
        The filter.

    Raises:
        ValueError: No filter is given.
        TypeError: An argument isn't a filter.

    Example:
        or_(KbChunks.groups.any_of(my_groups), KbChunks.owner_id.eq(me))
    """
    return Or(filters=filters)


@dataclass(frozen=True)
class Everything:
    """Matches every chunk.

    Be careful when deleting: this empties the index.

    Example:
        index.delete(where=Everything())
    """


def check_is_filter(value: object, *, owner: str) -> None:
    """Check that `value` is a filter.

    It catches mistakes mypy can't, such as `KbChunks.version == 2`, which is just
    `False`.

    Args:
        value: The value to check.
        owner: Where it was given, for the error message, e.g. `"Not(...)"`.

    Raises:
        TypeError: `value` isn't a filter.
    """
    if not isinstance(value, _FILTER_CLASSES):
        raise TypeError(f"{owner}: {type(value).__name__} is not a valid Filter")


def build_chunk_matcher(where: Filter) -> Callable[[Chunk], bool]:
    """Return a function that says whether a chunk matches a filter.

    Build it once and use it on every chunk. It doesn't check that the filter fits the
    chunks' schema, so check that first: a field from another schema may go unnoticed.

    Args:
        where: The filter, already checked against the chunks' schema.

    Returns:
        A function that takes a chunk and returns whether it matches.

    Raises:
        SchemaMismatchError: Raised by the returned function, when it reads a field the
            chunk doesn't have.

    Example:
        matches = build_chunk_matcher(KbChunks.document_id.eq(document_id))
        found = [chunk for chunk in chunks if matches(chunk)]
    """
    match where:
        case Equals(field=field, value=value):
            return lambda chunk: chunk[field] == value
        case In(field=field, values=values):
            return lambda chunk: chunk[field] in values
        case AnyOf(field=field, values=values):
            return lambda chunk: not values.isdisjoint(chunk[field])
        case And(filters=filters):
            parts = [build_chunk_matcher(f) for f in filters]
            return lambda chunk: all(part(chunk) for part in parts)
        case Or(filters=filters):
            parts = [build_chunk_matcher(f) for f in filters]
            return lambda chunk: any(part(chunk) for part in parts)
        case Not(filter=f):
            part = build_chunk_matcher(f)
            return lambda chunk: not part(chunk)
        case Everything():
            return lambda chunk: True
        case _:
            assert_never(where)


def _check_filters(filters: tuple[Filter, ...], *, owner: str) -> None:
    """Check that `filters` has at least one filter, and nothing else.

    Raises:
        ValueError: `filters` is empty.
        TypeError: It holds something that isn't a filter.
    """
    if not filters:
        raise ValueError(f"{owner}: needs at least one Filter")
    for i, filter in enumerate(filters):
        check_is_filter(filter, owner=f"{owner}, filters[{i}]")


# The classes in `Filter`, for isinstance; read from the alias so a new node can't be
# missed. Here at the bottom because evaluating the alias needs every class defined.
_FILTER_CLASSES = tuple(get_origin(a) or a for a in get_args(Filter.__value__))
