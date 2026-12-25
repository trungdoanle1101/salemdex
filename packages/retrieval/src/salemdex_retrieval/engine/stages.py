"""The stages a search statement is made of, as plain data.

A stage holds settings and names, never the index or a model, so a statement can be
logged and compared. Each stage checks its own settings when it's built.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Any

from salemdex_retrieval.checks import check_positive_int, to_stripped_str
from salemdex_retrieval.chunks import Chunk
from salemdex_retrieval.errors import StatementError
from salemdex_retrieval.schema import Field, One

# Every kind of stage. A closed union: the engine's `match` over it ends in
# `assert_never`, so mypy points at every place that hasn't learned a new kind.
type Stage = WithSingleQuery | WithMultiQuery | Retrieve | Merge | Rerank | Take | Union

# Every way of fusing ranked lists, closed like `Stage`.
type Fusion = Rrf


@dataclass(frozen=True, kw_only=True)
class WithSingleQuery:
    """A stage that makes its chain search with a rewrite of the query.

    Attributes:
        rewritten_by: The name of the rewriter; its first text is used.
    """

    rewritten_by: str


@dataclass(frozen=True, kw_only=True)
class WithMultiQuery:
    """A stage that makes its chain search with several rewrites of the query.

    Attributes:
        rewritten_by: The name of the rewriter; all its texts are used.
    """

    rewritten_by: str


@dataclass(frozen=True, kw_only=True)
class Retrieve:
    """A stage that finds candidates, with one ranked list per scan and text searched.

    Attributes:
        scans: The scans to run, in order; at least one, each with its own name.
    """

    scans: tuple[Scan, ...]

    def __post_init__(self) -> None:
        """Check the scans.

        Raises:
            ValueError: There are no scans, or two have the same name.
            TypeError: A scan isn't a `Scan`.
        """
        if not self.scans:
            raise ValueError("a retrieve needs at least one scan")

        seen_scans: set[str] = set()
        for position, scan in enumerate(self.scans):
            if type(scan) is not Scan:
                raise TypeError(
                    f"scans[{position}] is {type(scan).__name__}; expected a Scan"
                )

            if scan.name in seen_scans:
                raise ValueError(
                    f"two scans in one retrieve share a name: {scan.name!r}"
                )
            seen_scans.add(scan.name)


@dataclass(frozen=True, kw_only=True)
class Scan:
    """One way of finding candidates in an index: by a vector, or by a lookup.

    Build one with `scan`.

    Attributes:
        name: The name of the vector or the lookup, e.g. "dense"; stripped.
        depth: The most candidates to find.
    """

    name: str
    depth: int

    def __post_init__(self) -> None:
        """Strip the name and check the fields.

        Raises:
            TypeError: `name` isn't a `str`.
            ValueError: `name` is blank, or `depth` isn't a positive `int`.
        """
        # The dataclass is frozen; this is the one place its name is set
        object.__setattr__(self, "name", to_stripped_str(self.name, name="name"))
        check_positive_int(self.depth, name="depth")


def scan(name: str, *, depth: int) -> Scan:
    """Return a scan of an index, by a vector or a lookup.

    Args:
        name: The name of the vector, e.g. "dense", or of the lookup.
        depth: The most candidates to find.

    Returns:
        The scan, to pass to `retrieve`.

    Raises:
        TypeError: `name` isn't a `str`.
        ValueError: `name` is blank, or `depth` isn't a positive `int`.

    Example:
        search("chunks").retrieve(scan("dense", depth=50), scan("sparse", depth=50))
    """
    return Scan(name=name, depth=depth)


@dataclass(frozen=True, kw_only=True)
class Merge:
    """A stage that merges several ranked lists into one.

    Attributes:
        fusion: How to merge them, e.g. `Rrf()`.
    """

    fusion: Fusion


@dataclass(frozen=True, kw_only=True)
class Rrf:
    """Reciprocal rank fusion, which merges lists by rank.

    A candidate scores `Σ 1 / (k + rank)` over the lists it's in. This uses ranks only,
    so lists whose scores can't be compared can still be merged. A candidate ranked high
    in several lists beats one ranked first in a single list.

    Attributes:
        k: How much the top ranks count over lower ones; the smaller, the more they
            count. 60 is the usual value.
    """

    k: int = 60

    def __post_init__(self) -> None:
        """Check `k`.

        Raises:
            ValueError: `k` isn't a positive `int`.
        """
        check_positive_int(self.k, name="k")


@dataclass(frozen=True, kw_only=True)
class Rerank:
    """A stage that scores every candidate again and reorders them.

    It scores every candidate it's given, so the more candidates, the longer it takes.

    Attributes:
        reranker: The name of the reranker, stripped.
        query_rewritten_by: The name of a rewriter whose first text the candidates are
            compared with, stripped; None for the query as asked.
    """

    reranker: str
    query_rewritten_by: str | None = None

    def __post_init__(self) -> None:
        """Strip the names and check them.

        Raises:
            TypeError: `reranker` isn't a `str`, or `query_rewritten_by` isn't a `str`
                or None.
            ValueError: Either name is blank.
        """
        # The dataclass is frozen; this is the one place its name is set
        object.__setattr__(
            self, "reranker", to_stripped_str(self.reranker, name="reranker")
        )
        object.__setattr__(
            self,
            "query_rewritten_by",
            to_stripped_str(self.query_rewritten_by, name="query_rewritten_by")
            if self.query_rewritten_by is not None
            else None,
        )


@dataclass(frozen=True, kw_only=True)
class Window:
    """Which neighbours to add around each retrieved chunk, for reading.

    A window holds the chunks of the same partition whose `order_by` value is within
    `chunks_each_side` of the retrieved chunk's. A chunk that may not be shown is left
    out. Windows that overlap or touch become one passage, with each chunk once.

    Attributes:
        partition_by: The fields whose values the chunks of a window must share, e.g.
            the document and its version. Empty if the whole index is one sequence.
        order_by: The field that numbers the chunks of a partition. The numbers should
            be unique and consecutive: a gap makes a window shorter, and a repeat makes
            it longer.
        chunks_each_side: The most chunks before the retrieved one, and after it.

    Example:
        search("chunks").retrieve(scan("dense", depth=50)).take(
            window=Window(
                partition_by=(KbChunks.document_id, KbChunks.document_version),
                order_by=KbChunks.position,
                chunks_each_side=1,
            )
        )
    """

    partition_by: tuple[One[Any], ...]
    order_by: One[int]
    chunks_each_side: int

    def __post_init__(self) -> None:
        """Check the fields.

        Raises:
            TypeError: `partition_by` isn't a tuple of `One` fields, or `order_by` isn't
                a `One[int]`.
            ValueError: `chunks_each_side` isn't a positive `int`.
        """
        if type(self.partition_by) is not tuple:
            raise TypeError("partition_by must be a tuple")

        for partition_field in self.partition_by:
            if not isinstance(partition_field, One):
                raise TypeError(
                    "partition_by must be fields of type One; "
                    f"found a {type(partition_field).__name__} instead"
                )

        if not isinstance(self.order_by, One) or self.order_by.value_type is not int:
            value_type = (
                f"[{self.order_by.value_type.__name__}]"
                if isinstance(self.order_by, Field)
                else ""
            )
            raise TypeError(
                "order_by must be a field of type One[int], "
                f"got {type(self.order_by).__name__}{value_type}"
            )
        check_positive_int(self.chunks_each_side, name="chunks_each_side")

    def partition_of(self, chunk: Chunk) -> tuple[object, ...]:
        """Return the partition a chunk is in, as its `partition_by` values.

        Args:
            chunk: The chunk.

        Returns:
            The chunk's value for each field; empty if there are none.

        Raises:
            SchemaMismatchError: The chunk has no value for one of the fields.
        """
        return tuple(chunk[field] for field in self.partition_by)

    def order_of(self, chunk: Chunk) -> tuple[int, uuid.UUID]:
        """Return a key that sorts the chunks of a partition for reading.

        Args:
            chunk: The chunk.

        Returns:
            Its `order_by` value, then its id, which keeps the order the same on every
            run when two chunks have the same value.

        Raises:
            SchemaMismatchError: The chunk has no value for `order_by`.
        """
        return chunk[self.order_by], chunk.id


@dataclass(frozen=True, kw_only=True)
class Take:
    """The last stage, which keeps the best candidates and returns them as passages.

    Attributes:
        limit: The most chunks to retrieve, neighbours not counted; None for all of
            them. There may be fewer passages, since chunks near each other share one.
            Leave it out for a statement that only looks chunks up, since they have no
            useful order.
        window: Which neighbours to add around each retrieved chunk; None for none.
    """

    limit: int | None = None
    window: Window | None = None

    def __post_init__(self) -> None:
        """Check the fields.

        Raises:
            ValueError: `limit` isn't a positive `int` or None.
            TypeError: `window` isn't a `Window` or None.
        """
        if self.limit is not None:
            check_positive_int(self.limit, name="limit")
        if not (self.window is None or type(self.window) is Window):
            raise TypeError("window must be of type Window or None")


@dataclass(frozen=True, kw_only=True)
class Union:
    """A first stage that puts the lists of several branches side by side.

    A chunk found by several branches stays in each of their lists.

    Attributes:
        branches: The stages of each branch, in order; at least two branches, all
            different.
    """

    branches: tuple[tuple[Stage, ...], ...]

    def __post_init__(self) -> None:
        """Check the branches.

        Raises:
            ValueError: There are fewer than two.
            TypeError: A branch isn't a `tuple`.
            StatementError: Two branches are identical.
        """
        if len(self.branches) < 2:
            raise ValueError("union requires at least two statement branches")

        seen: dict[tuple[Stage, ...], int] = {}
        for position, branch in enumerate(self.branches):
            if type(branch) is not tuple:
                raise TypeError(
                    f"branches[{position}] is a {type(branch).__name__}; "
                    "expected a tuple[Stage, ...]"
                )
            if branch in seen:
                raise StatementError(
                    f"branches[{seen[branch]}] and branches[{position}] are identical; "
                    "the same lists twice would count double in RRF"
                )
            seen[branch] = position
