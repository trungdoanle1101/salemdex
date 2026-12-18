"""The steps a search statement is made of, as plain data: what to do, never with what.

Each stage holds only its own settings, and names the scans and rerankers it uses;
the engine holds what those names stand for (embedders, parsers, models), and gives
the stages meaning when a prepared statement runs them. Holding no objects, a statement
can be logged, compared and replayed, and one built at run time (from config, by an
agent) can name only what the app registered.

A stage checks its own settings when it's built. Checks that need the engine (a scan
is one of the statement's index's, a window's fields are in its schema) run when
the statement is prepared, so a wrong statement still fails before any model is
called or any index is read.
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
    """A stage choosing the text its chain's retrieves search with: a rewrite's main one.

    It finds nothing itself. The retrieves after it, in its chain only, search with the
    rewriter's main text, the first it gave, instead of the query as asked; a rerank
    still judges against the query as asked. If the rewrite fails, those retrieves find
    nothing. That the rewriter is registered is checked when the statement is prepared.

    Attributes:
        rewritten_by: The name the rewriter is registered under, e.g. "hyde".
    """

    rewritten_by: str


@dataclass(frozen=True, kw_only=True)
class WithMultiQuery:
    """A stage choosing the texts its chain's retrieves search with: rewordings.

    It finds nothing itself. The retrieves after it, in its chain only, run each scan
    with every text kept from the rewriter, up to its `max_queries`, instead of the
    query as asked: one list per text and scan. A rerank still judges against the
    query as asked. If the rewrite fails, those retrieves find nothing. That the
    rewriter is registered is checked when the statement is prepared.

    Attributes:
        rewritten_by: The name the rewriter is registered under, e.g. "rewordings".
    """

    rewritten_by: str


@dataclass(frozen=True, kw_only=True)
class Retrieve:
    """A stage finding candidates for the query, one ranked list per scan.

    Each scan reads the statement's index for the query, with the run's filter
    (`where`). Several scans give several lists, which a `Merge` must fuse before any
    other stage; after a `WithMultiQuery`, each scan gives one list per text. Every
    scan reads the same index, so a candidate is known by its chunk id, and one filter
    fits every scan.

    No two scans may share a name: each candidate's trail names the scans that found
    it. That is checked here. That every scan is one of the statement's index's needs
    the engine, so it's checked when the statement is prepared. Since an index gives
    each vector one scan, named after it, no two scans of a retrieve search the same
    vector either: the shallower list would be the start of the deeper one, and
    fusion would count it twice.

    Attributes:
        scans: What to run, in order; at least one.
    """

    scans: tuple[Scan, ...]

    def __post_init__(self) -> None:
        """Check the scans.

        Raises:
            ValueError: There are no scans, or two share a name.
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
    """A scan a retrieve runs, by its name on the statement's index, and how deep.

    Build it with `scan`. It holds only data; when the statement is prepared, the
    engine resolves the name to one of the scans it derived from the statement's
    index: a vector's or a lookup's.

    Attributes:
        name: The scan's name on the index, also what each candidate's trail calls
            it, e.g. "dense"; unique within a retrieve, and stripped of whitespace at
            either end.
        depth: The most candidates this scan returns.
    """

    name: str
    depth: int

    def __post_init__(self) -> None:
        """Strip the name, and check it and the depth.

        Raises:
            TypeError: `name` isn't a `str`.
            ValueError: `name` is empty or only whitespace, or `depth` isn't a
                positive `int`.
        """
        # The dataclass is frozen; this is the one place its name is set
        object.__setattr__(self, "name", to_stripped_str(self.name, name="name"))
        check_positive_int(self.depth, name="depth")


def scan(name: str, *, depth: int) -> Scan:
    """Return the scan named `name` on the index, run for at most `depth` candidates.

    Args:
        name: The scan's name on the statement's index: a vector's name, e.g.
            "dense", or a lookup's.
        depth: The most candidates it returns.

    Returns:
        The scan, ready for a retrieve.

    Raises:
        TypeError: `name` isn't a `str`.
        ValueError: `name` is empty or only whitespace, or `depth` isn't a positive
            `int`.

    Example:
        search("chunks").retrieve(scan("dense", depth=50), scan("sparse", depth=50))
    """
    return Scan(name=name, depth=depth)


@dataclass(frozen=True, kw_only=True)
class Merge:
    """A stage fusing the ranked lists of several scans into one.

    Attributes:
        fusion: How the lists are fused, e.g. `Rrf()`.
    """

    fusion: Fusion


@dataclass(frozen=True, kw_only=True)
class Rrf:
    """Reciprocal rank fusion: each candidate scores `Σ 1 / (k + rank)` over its lists.

    Only ranks count, never the scans' scores, which aren't on one scale (cosine,
    BM25 and max-sim differ). A candidate several scans rank high beats one a single
    scan ranks first.

    Attributes:
        k: How much a top rank outweighs a lower one; smaller favours the top. 60 is
            the usual value (Cormack et al., 2009).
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
    """A stage scoring every candidate again with a reranker, and reordering them.

    It scores all the candidates it receives, so its cost is set by the stages before
    it: each bound in a statement limits what a stage keeps, never what it reads.
    With one scan that's the scan's `depth`; after a merge, the union of the scans'
    lists.

    The reranker judges against the query as asked, unless the stage names a
    rewrite, wherever the stage sits: a rerank in a chain searching with a rewrite
    still reads the query as asked. If the rewrite it names fails, it falls back to
    the query as asked. Any rewriter fits: the reranker reads only its main text, the
    first. That the rewriter is registered is checked when the statement is prepared.

    Attributes:
        reranker: The name of the reranker, as the engine registered it, that scores
            each candidate against the query; stripped of whitespace at either end.
        query_rewritten_by: The name of the rewriter whose main text the reranker
            judges against, e.g. "clarify"; `None` for the query as asked. Stripped of
            whitespace at either end.
    """

    reranker: str
    query_rewritten_by: str | None = None

    def __post_init__(self) -> None:
        """Strip the reranker's and the rewriter's names, and check them.

        Raises:
            TypeError: `reranker` isn't a `str`, or `query_rewritten_by` is neither a
                `str` nor `None`.
            ValueError: `reranker` or `query_rewritten_by` is empty or only
                whitespace.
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
    """The chunks returned around each passage's chunk, in reading order.

    Like a SQL window frame: the chunks of the passage's chunk's partition (the same
    values for every `partition_by` field) whose `order_by` is within
    `chunks_each_side` of its own. Small chunks rank precisely, and their window gives
    the reader the text around them.

    A `Take` finds the windows after the final gate and the cut, for the passages it
    returns only, in one read of the index. The run's filter and validity apply to
    every neighbor, so a window shows nothing a search couldn't; a neighbor either
    hides leaves a gap. Windows of nearby passages may overlap, and each holds all of
    its chunks; `SearchResult.stretches` merges them for reading.

    `order_by` should number each partition's chunks with unique, consecutive
    integers, such as their position in a document's version: a window then holds at
    most `2 * chunks_each_side + 1` chunks. Gaps in the numbering only shorten
    windows. Repeated values are allowed, ordered by chunk id, but then the bound
    doesn't hold. Every field must be one of the schema of the statement's index,
    checked when the statement is prepared.

    Attributes:
        partition_by: The fields whose values every chunk of a window shares with
            the passage's chunk, e.g. `(KbChunks.document_id,
            KbChunks.document_version)`; empty when the whole index is one sequence.
            It has no default, so a window that runs across documents is always
            asked for.
        order_by: The field numbering the chunks of a partition, e.g.
            `KbChunks.position`.
        chunks_each_side: The most neighbors before the passage's chunk, and after
            it.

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
        """Check the fields' kinds, and the number of chunks each side.

        Raises:
            TypeError: `partition_by` isn't a tuple or holds a field that isn't a
                `One`, or `order_by` isn't a `One[int]`.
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
        """Return the partition `chunk` is in: its `partition_by` values, in order.

        Chunks share a window only when they share a partition. The engine and
        `SearchResult.stretches` both group by it.

        Args:
            chunk: A chunk of the index the window reads.

        Returns:
            The chunk's value for each `partition_by` field; empty when the whole
            index is one partition.

        Raises:
            SchemaMismatchError: `chunk` holds no value for a `partition_by` field.
        """
        return tuple(chunk[field] for field in self.partition_by)

    def order_of(self, chunk: Chunk) -> tuple[int, uuid.UUID]:
        """Return where `chunk` sits in its partition: its `order_by` value, then id.

        A sort key: the id breaks ties between chunks sharing a value, so the order
        is the same on every run. The engine orders windows by it and
        `SearchResult.stretches` orders stretches, so neither reorders the other.

        Args:
            chunk: A chunk of the index the window reads.

        Returns:
            The chunk's `order_by` value and its id.

        Raises:
            SchemaMismatchError: `chunk` holds no value for `order_by`.
        """
        return chunk[self.order_by], chunk.id


@dataclass(frozen=True, kw_only=True)
class Take:
    """The last stage: keep the best candidates and return them as passages.

    A limit cuts a ranking, as SQL's `LIMIT` goes with `ORDER BY`. A statement that
    only looks chunks up gives a set in no useful order, so it takes no limit, and
    its scans' depths bound it. The limit counts passages: a window adds chunks to
    each passage, never more passages.

    Attributes:
        limit: The most passages to return; `None` for every candidate that passes the
            final gate, uncut.
        window: The chunks to return around each passage's chunk (see `Window`);
            `None` returns each passage's chunk alone.
    """

    limit: int | None = None
    window: Window | None = None

    def __post_init__(self) -> None:
        """Check the limit and the window.

        Raises:
            ValueError: `limit` is neither `None` nor a positive `int`.
            TypeError: `window` is neither a `Window` nor `None`.
        """
        if self.limit is not None:
            check_positive_int(self.limit, name="limit")
        if not (self.window is None or type(self.window) is Window):
            raise TypeError("window must be of type Window or None")


@dataclass(frozen=True, kw_only=True)
class Union:
    """A first stage putting the candidate lists of several chains side by side.

    SQL's `UNION ALL`: nothing is deduplicated, since a chunk several lists found is
    evidence, which `merge` combines. Each branch adds the lists it ends with. Every
    branch searches the statement's index, so the stage names none (`union()` refuses
    branches on different indexes). Built by `union()`.

    Attributes:
        branches: Each branch's stages, in order; at least two, no two identical.
    """

    branches: tuple[tuple[Stage, ...], ...]

    def __post_init__(self) -> None:
        """Check the branches: at least two, each a tuple, no two identical.

        Raises:
            StatementError: Two branches are identical: the same lists twice would
                count double in RRF.
            ValueError: There are fewer than two branches.
            TypeError: A branch isn't a `tuple`.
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
