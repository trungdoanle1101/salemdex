"""The vectors a schema can declare, for searching its chunks.

`Dense` holds a fixed number of floats, and `Sparse` a weight for each of a few ids. A
new kind should inherit from `Vector`, never from another kind.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from numbers import Integral
from types import MappingProxyType
from typing import ClassVar, Final, Literal, get_args

from salemdex_retrieval.checks import to_finite_float
from salemdex_retrieval.declarations import Declaration
from salemdex_retrieval.errors import SchemaError

type DenseDistance = Literal["cosine", "dot"]
type SparseModifier = Literal["none", "idf"]

_DENSE_DISTANCES = get_args(DenseDistance.__value__)
_SPARSE_MODIFIERS = get_args(SparseModifier.__value__)
_UINT32_MAX = (1 << 32) - 1

type VectorValue = DenseValue | SparseValue
type VectorQuery = DenseQuery | SparseQuery


class Vector(Declaration):
    """A vector of a schema, named after the attribute it's declared as.

    Each vector is one way of searching the chunks.
    """

    _kind: ClassVar[str] = "vector"


class Dense(Vector):
    """A vector with a fixed number of floats, such as a sentence embedding.

    Attributes:
        size: How many numbers it has.
        distance: How a query is compared with a chunk.
    """

    def __init__(self, *, size: int, distance: DenseDistance) -> None:
        """Declare a dense vector.

        Args:
            size: How many numbers the embedder gives, e.g. 1024 for bge-m3.
            distance: `"cosine"` or `"dot"`. For `"cosine"`, the numbers don't have to
                be normalised.

        Raises:
            SchemaError: `size` isn't a positive `int`, or `distance` isn't one of
                these.
        """
        super().__init__()
        if not (type(size) is int and size > 0):
            raise SchemaError(f"size must be a positive integer, got {size}")
        if distance not in _DENSE_DISTANCES:
            available_distances = ", ".join(_DENSE_DISTANCES)
            raise SchemaError(f"distance must be one of {available_distances}")
        self.size: Final = size
        self.distance: Final = distance

    def __repr__(self) -> str:
        type_name = type(self).__name__
        arguments = f"size={self.size}, distance={self.distance!r}, name={self._name!r}"

        return f"{type_name}({arguments})"

    def value(self, numbers: Iterable[float]) -> DenseValue:
        """Return a chunk's value for this vector.

        Args:
            numbers: The embedding of the chunk's `embedded_text`. A numpy row is
                accepted.

        Returns:
            The checked value.

        Raises:
            TypeError: `numbers` is a mapping, or holds something that isn't a number.
            ValueError: There aren't exactly `size` numbers, or one isn't finite.
        """
        return DenseValue(vector=self, numbers=self._check(numbers))

    def query(self, numbers: Iterable[float]) -> DenseQuery:
        """Return a query to search this vector with.

        Args:
            numbers: The embedding of the query, from the embedder used for the chunks.

        Returns:
            The checked query.

        Raises:
            TypeError: `numbers` is a mapping, or holds something that isn't a number.
            ValueError: There aren't exactly `size` numbers, or one isn't finite.
        """
        return DenseQuery(vector=self, numbers=self._check(numbers))

    def _check(self, values: Iterable[float]) -> tuple[float, ...]:
        """Return `values` as a tuple of `float`, checked against this vector.

        Raises:
            TypeError: `values` is a mapping, or holds something that isn't a number.
            ValueError: There aren't exactly `size` numbers, or one isn't finite.
        """
        # A mapping is iterable too, over its ids: a sparse embedder's row of the
        # right length would pass as numbers
        if isinstance(values, Mapping):
            raise TypeError(
                "dense values must be numbers in order, got a mapping of ids to weights"
            )
        values = list(values)
        if len(values) != self.size:
            raise ValueError(
                f"values (size {len(values)}) does not match vector size {self.size}"
            )

        return tuple(
            to_finite_float(value, name=f"Dense[{position}]")
            for position, value in enumerate(values)
        )


@dataclass(frozen=True, kw_only=True)
class DenseValue:
    """A chunk's value for a dense vector.

    Build one with `Dense.value`.

    Attributes:
        vector: The vector.
        numbers: The numbers, already checked.
    """

    vector: Dense
    numbers: tuple[float, ...] = field(repr=False)


@dataclass(frozen=True, kw_only=True)
class DenseQuery:
    """A query for a dense vector.

    Build one with `Dense.query`.

    Attributes:
        vector: The vector to search.
        numbers: The numbers, already checked.
    """

    vector: Dense
    numbers: tuple[float, ...] = field(repr=False)


class Sparse(Vector):
    """A vector with weights for a few ids out of many, such as the words of a passage.

    The embedder decides what each id stands for. A query scores a chunk by the ids they
    share, multiplying their weights and adding them up. A chunk that shares none isn't
    found.

    Attributes:
        modifier: How the weights of a query are changed before comparing.
    """

    def __init__(self, *, modifier: SparseModifier) -> None:
        """Declare a sparse vector.

        Args:
            modifier: `"none"` uses the weights as they are, for a learned model such as
                SPLADE. `"idf"` makes ids that are rare in the index count more, for
                BM25.

        Raises:
            SchemaError: `modifier` isn't one of these.
        """
        super().__init__()
        if modifier not in _SPARSE_MODIFIERS:
            available_modifiers = ", ".join(_SPARSE_MODIFIERS)
            raise SchemaError(f"modifier must be one of {available_modifiers}")

        self.modifier: Final = modifier

    def __repr__(self) -> str:
        type_name = type(self).__name__
        arguments = f"modifier={self.modifier!r}, name={self._name!r}"
        return f"{type_name}({arguments})"

    def value(self, weights: Mapping[int, float]) -> SparseValue:
        """Return a chunk's value for this vector.

        Args:
            weights: The weight of each id in the chunk's `embedded_text`. An id left
                out weighs nothing.

        Returns:
            The checked value.

        Raises:
            TypeError: `weights` isn't a mapping, an id isn't an integer, or a weight
                isn't a number.
            ValueError: An id is outside 0 to 2**32 - 1, or a weight isn't finite.
        """
        return SparseValue(vector=self, weights=MappingProxyType(self._check(weights)))

    def query(self, weights: Mapping[int, float]) -> SparseQuery:
        """Return a query to search this vector with.

        Args:
            weights: The weight of each id in the query, from the embedder used for the
                chunks. An id left out weighs nothing.

        Returns:
            The checked query.

        Raises:
            TypeError: `weights` isn't a mapping, an id isn't an integer, or a weight
                isn't a number.
            ValueError: An id is outside 0 to 2**32 - 1, or a weight isn't finite.
        """
        return SparseQuery(vector=self, weights=MappingProxyType(self._check(weights)))

    def _check(self, weights: Mapping[int, float]) -> dict[int, float]:
        """Return a copy of `weights` with plain `int` ids and `float` weights, checked.

        Raises:
            TypeError: `weights` isn't a mapping, an id isn't an integer, or a weight
                isn't a number.
            ValueError: An id is outside 0 to 2**32 - 1, or a weight isn't finite.
        """
        if not isinstance(weights, Mapping):
            raise TypeError(
                "sparse weights must be a mapping of ids to weights, "
                f"got a {type(weights).__name__}"
            )
        checked: dict[int, float] = {}
        for key, value in weights.items():
            sparse_id = _to_sparse_id(key)
            checked[sparse_id] = to_finite_float(value, name=f"Sparse[{sparse_id!r}]")
        return checked


@dataclass(frozen=True, kw_only=True)
class SparseValue:
    """A chunk's value for a sparse vector.

    Build one with `Sparse.value`.

    Attributes:
        vector: The vector.
        weights: The weight of each id, already checked.
    """

    vector: Sparse
    weights: Mapping[int, float] = field(repr=False)


@dataclass(frozen=True, kw_only=True)
class SparseQuery:
    """A query for a sparse vector.

    Build one with `Sparse.query`.

    Attributes:
        vector: The vector to search.
        weights: The weight of each id, already checked.
    """

    vector: Sparse
    weights: Mapping[int, float] = field(repr=False)


def _to_sparse_id(key: object) -> int:
    """Return `key` as a plain `int`, checked to be a valid id.

    Raises:
        TypeError: `key` isn't an integer, or is a `bool`.
        ValueError: `key` is outside 0 to 2**32 - 1.
    """
    if not isinstance(key, Integral) or isinstance(key, bool):
        raise TypeError(f"weight keys must be integers, got {key!r}")
    sparse_id = int(key)
    if not (0 <= sparse_id <= _UINT32_MAX):
        raise ValueError(f"weight keys must satisfy 0 <= key < 2^32, got {sparse_id!r}")
    return sparse_id
