"""Schemas: the fields and vectors that every chunk of an index has."""

from __future__ import annotations

import math
import uuid
from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime
from types import MappingProxyType
from typing import Any, ClassVar, Final, Literal

from salemdex_retrieval.declarations import Declaration
from salemdex_retrieval.errors import SchemaError, SchemaMismatchError
from salemdex_retrieval.filters import AnyOf, Equals, In
from salemdex_retrieval.vectors import Vector

_VALUE_TYPES = (str, int, float, bool, uuid.UUID, datetime)

# Backends store integers in 64 bits (Qdrant: int64); Python's int has no limit.
_INT64_MIN = -(2**63)
_INT64_MAX = 2**63 - 1


class Field[T](Declaration):
    """A typed field of a schema, named after the attribute it's declared as.

    Values must be exactly of the field's type, except that a `float` field accepts an
    `int`. A `datetime` needs a timezone, a `float` must be finite, and an `int` must
    fit in 64 bits.

    Attributes:
        value_type: The type of the field's values.
        indexed: Whether the index is built to filter by this field quickly.
    """

    _kind: ClassVar[str] = "field"

    def __init__(self, value_type: type[T], *, indexed: bool = False) -> None:
        """Declare a field.

        Args:
            value_type: `str`, `int`, `float`, `bool`, `UUID` or `datetime`. Subclasses,
                such as a `StrEnum`, aren't accepted.
            indexed: Whether to build the index to filter by this field quickly.

        Raises:
            TypeError: `value_type` isn't one of these types.
        """
        super().__init__()
        if value_type not in _VALUE_TYPES:
            supported_types = ", ".join(t.__name__ for t in _VALUE_TYPES)
            raise TypeError(
                f"type {value_type!r} is not supported; expected {supported_types}"
            )
        self.value_type: Final = value_type
        self.indexed: Final = indexed

    def __repr__(self) -> str:
        type_name = type(self).__name__
        arguments = (
            f"{self.value_type.__name__}, name={self._name!r}, indexed={self.indexed}"
        )
        return f"{type_name}({arguments})"

    def _check(self, value: object, *, position: int | None = None) -> T:
        """Return `value` checked against this field, as a `float` if the field is one.

        Args:
            value: The value to check.
            position: Its place among several values, for error messages.

        Raises:
            TypeError: The value isn't exactly of the field's type, or is a `datetime`
                without a timezone.
            ValueError: The value is an infinite or NaN `float`, or an `int` over 64
                bits.
        """
        if type(value) is int and self.value_type is float:
            try:
                value = float(value)
            except OverflowError:
                raise ValueError(
                    f"{self._label(position)} is an int too large for a float; "
                    f"expected a finite number"
                ) from None
        if type(value) is not self.value_type:
            raise TypeError(
                f"{self._label(position)} is {type(value).__name__!r}, "
                f"expected {self.value_type.__name__}"
            )
        if isinstance(value, int) and not _INT64_MIN <= value <= _INT64_MAX:
            raise ValueError(
                f"{self._label(position)} is outside 64 bits; "
                f"expected {_INT64_MIN} to {_INT64_MAX}"
            )
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError(
                f"{self._label(position)} is {value!r}; expected a finite number"
            )

        if isinstance(value, datetime) and value.utcoffset() is None:
            raise TypeError(f"{self._label(position)} is missing a timezone")
        return value

    def _label(self, position: int | None) -> str:
        """Return the field's name for error messages, with any position."""
        return self.name + (f"[{position}]" if position is not None else "")

    def _check_iterable(self, values: Iterable[T], *, owner: str) -> None:
        """Check that `values` is a collection of values, not one text or a mapping.

        Raises:
            TypeError: `values` is a `str`, `bytes` or mapping.
        """
        if isinstance(values, (str, bytes, Mapping)):
            message = (
                f"{owner} needs a collection of values, not {type(values).__name__!r}"
            )
            raise TypeError(message)


class One[T](Field[T]):
    """A field with exactly one value per chunk."""

    def value(self, value: T) -> OneValue[T]:
        """Return a value for this field, to build a `Chunk` with.

        Args:
            value: The chunk's value.

        Returns:
            The checked value, for `Chunk(field_values=…)`.

        Raises:
            TypeError: The value isn't exactly of the field's type, or is a `datetime`
                without a timezone.
            ValueError: The value is an infinite or NaN `float`, or an `int` over 64
                bits.
        """
        return OneValue(field=self, value=self._check(value))

    def eq(self, value: T) -> Equals[T]:
        """Return a filter for the chunks whose value equals `value`.

        Args:
            value: The value to match.

        Returns:
            The filter.

        Raises:
            TypeError: The value isn't exactly of the field's type, or is a `datetime`
                without a timezone.
            ValueError: The value is an infinite or NaN `float`, or an `int` over 64
                bits.
        """
        return Equals(field=self, value=self._check(value))

    def in_(self, values: Iterable[T]) -> In[T]:
        """Return a filter for the chunks whose value is one of `values`.

        Args:
            values: The values to match. If there are none, no chunk matches.

        Returns:
            The filter.

        Raises:
            TypeError: `values` is a `str`, `bytes` or mapping, or holds a value that
                isn't exactly of the field's type, or a `datetime` without a timezone.
            ValueError: A value is an infinite or NaN `float`, or an `int` over 64 bits.
        """
        self._check_iterable(values, owner="in_(...)")
        return In(
            field=self,
            values=frozenset(
                self._check(value, position=i) for i, value in enumerate(values)
            ),
        )


class Many[T](Field[T]):
    """A field with any number of values per chunk, or none."""

    def value(self, values: Iterable[T]) -> ManyValues[T]:
        """Return the values for this field, to build a `Chunk` with.

        Args:
            values: The chunk's values; empty if it has none. Their order and repeats
                are kept.

        Returns:
            The checked values, for `Chunk(field_values=…)`.

        Raises:
            TypeError: `values` is a `str`, `bytes` or mapping, or holds a value that
                isn't exactly of the field's type, or a `datetime` without a timezone.
            ValueError: A value is an infinite or NaN `float`, or an `int` over 64 bits.
        """
        self._check_iterable(values, owner="value(...)")

        return ManyValues(
            field=self,
            values=tuple(
                self._check(value, position=i) for i, value in enumerate(values)
            ),
        )

    def any_of(self, values: Iterable[T]) -> AnyOf[T]:
        """Return a filter for the chunks that have at least one of `values`.

        Args:
            values: The values to match. If there are none, no chunk matches.

        Returns:
            The filter.

        Raises:
            TypeError: `values` is a `str`, `bytes` or mapping, or holds a value that
                isn't exactly of the field's type, or a `datetime` without a timezone.
            ValueError: A value is an infinite or NaN `float`, or an `int` over 64 bits.
        """
        self._check_iterable(values, owner="any_of(...)")

        return AnyOf(
            field=self,
            values=frozenset(
                self._check(value, position=i) for i, value in enumerate(values)
            ),
        )


@dataclass(frozen=True, kw_only=True)
class OneValue[T]:
    """A chunk's value for a `One` field.

    Build one with `One.value`.

    Attributes:
        field: The field.
        value: The value, already checked.
    """

    field: One[T]
    value: T


@dataclass(frozen=True, kw_only=True)
class ManyValues[T]:
    """A chunk's values for a `Many` field.

    Build one with `Many.value`.

    Attributes:
        field: The field.
        values: The values, already checked, in order; possibly none.
    """

    field: Many[T]
    values: tuple[T, ...]


# A chunk holds values for fields of different types, so T is Any here; a backend
# matches on the two classes to tell one value from several.
type FieldValue = OneValue[Any] | ManyValues[Any]


class Schema:
    """The base class for schemas: the fields and vectors of an index's chunks.

    Declare them in the class body. To share some between schemas, declare them in a
    `Schema` and inherit from it; those of any other base class are ignored.

    Example:
        class KbChunks(Schema):
            document_id = One(UUID, indexed=True)
            headings = Many(str)
            groups = Many(UUID, indexed=True)
            dense = Dense(size=1024, distance="cosine")
    """

    _declarations: Mapping[str, Declaration] = MappingProxyType({})
    _fields: Mapping[str, Field[Any]] = MappingProxyType({})
    _vectors: Mapping[str, Vector] = MappingProxyType({})

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Collect the fields and vectors of a new schema, inherited ones first.

        Raises:
            SchemaError: Two base schemas use one name for different things, the class
                body redefines an inherited name or uses a reserved one, or something
                declared is neither a field nor a vector.
        """
        super().__init_subclass__(**kwargs)
        declarations: dict[str, Declaration] = {}
        fields: dict[str, Field[Any]] = {}
        vectors: dict[str, Vector] = {}
        for base in cls.__bases__:
            if not issubclass(base, Schema):
                continue
            for name, declaration in base._declarations.items():
                if name in declarations and declarations[name] is not declaration:
                    raise SchemaError(
                        f"{cls.__name__} inherits two different declarations named {name!r}; "
                        "rename one in its preset"
                    )
                declarations[name] = declaration

        for name, value in vars(cls).items():
            if name in declarations:
                raise SchemaError(
                    f"{cls.__name__}.{name} hides an inherited declaration; "
                    "inherited declarations can't be redefined or hidden"
                )

            if isinstance(value, Declaration):
                if name in dir(Schema):
                    raise SchemaError(f"{name!r} is a reserved name; use another name")
                declarations[name] = value

        for name, declaration in declarations.items():
            if isinstance(declaration, Field):
                fields[name] = declaration
            elif isinstance(declaration, Vector):
                vectors[name] = declaration
            else:
                raise SchemaError(
                    f"{name!r} uses an unknown declaration of type {type(declaration).__name__}"
                )

        cls._declarations = MappingProxyType(declarations)
        cls._fields = MappingProxyType(fields)
        cls._vectors = MappingProxyType(vectors)

    @classmethod
    def fields(cls) -> Mapping[str, Field[Any]]:
        """Return the schema's fields by name, inherited ones first.

        Returns:
            A read-only mapping of names to fields.
        """
        return cls._fields

    @classmethod
    def vectors(cls) -> Mapping[str, Vector]:
        """Return the schema's vectors by name, inherited ones first.

        Returns:
            A read-only mapping of names to vectors.
        """
        return cls._vectors

    @classmethod
    def check_declares(cls, declaration: Declaration) -> None:
        """Check that a field or a vector belongs to this schema.

        One with the same name from another schema doesn't.

        Args:
            declaration: The field or vector.

        Raises:
            SchemaMismatchError: It doesn't belong to this schema.
        """
        name = declaration.name
        if cls._declarations.get(name) is declaration:
            return
        kind = declaration._kind
        in_another = f" (another schema's {kind})" if name in cls._declarations else ""
        raise SchemaMismatchError(
            f"{kind} {name!r}{in_another} not in schema {cls.__name__}"
        )


def describe_mismatch(
    given: Collection[Declaration],
    *,
    schema: type[Schema],
    kind: Literal["field", "vector"],
) -> list[str]:
    """Return how some fields or vectors differ from those of a schema.

    One with the same name from another schema counts as different.

    Args:
        given: The fields or vectors to compare.
        schema: The schema they should match.
        kind: Whether to compare fields or vectors.

    Returns:
        Messages such as "vectors missing: dense": first what the schema doesn't have,
        then what's missing. Empty if they match.
    """
    declared = schema.fields() if kind == "field" else schema.vectors()
    extra = [d for d in given if declared.get(d.name) is not d]
    missing = [d for d in declared.values() if d not in given]

    if not extra and not missing:
        return []

    problems: list[str] = []
    if extra:
        problems.append(
            f"{kind}s not in {schema.__name__}: {_describe_extra(extra, declared, kind)}"
        )
    if missing:
        problems.append(f"{kind}s missing: {', '.join(d.name for d in missing)}")
    return problems


def _describe_extra(
    extra: list[Declaration],
    declared: Mapping[str, Declaration],
    kind: Literal["field", "vector"],
) -> str:
    """Return the names of `extra`, noting those that are also in `declared`."""
    return ", ".join(
        f"{d.name} (another schema's {kind})" if d.name in declared else d.name
        for d in extra
    )
