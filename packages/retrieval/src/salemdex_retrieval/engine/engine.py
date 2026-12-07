"""The engine and its prepared statements: the one way to run a search statement.

The app builds one `Engine` for its whole life, registering under a name each index
a statement may search, with the scans it may run on it, and each reranker, with the
validity check every run applies. `Engine.prepare` checks a statement against them
once, and returns a `PreparedStatement`, which runs it for any query:

    engine = Engine(
        validity=validity,
        indexes={"chunks": SearchableIndex(index=index, scans={"dense": dense})},
        rerankers={"bge": bge},
    )
    prepared = engine.prepare(
        search("chunks").retrieve(scan("dense", depth=50)).rerank("bge").take()
    )
    result = prepared.execute(query, limit=10, where=where)
    result.passages     # best first, each with its window chunks and trail
    result.stretches    # the same chunks arranged for reading

Each run is given what changes from one search to the next: the query, how many
passages, and a filter (`where`) applied inside every read of the index, before
ranking. The filter is required (`Everything()` matches every chunk), so no search
runs unfiltered by accident. Validity applies at every gate: where candidates enter,
after each retrieve, and again before `Take`; a window's chunks pass both too.

What's registered is private and read-only, and only `prepare` builds a prepared
statement, so a statement runs only with what the app registered, and never
unchecked. Like a prepared statement in SQL, with the slots fixed: the query, the
limit and the filter.

A search's rewrites run at once, in threads the engine keeps for its whole life, and
the search waits for them until one deadline; a rewrite that is late, finds no free
thread, or fails falls back to the query as asked. The app closes the engine when it
stops (`close`, or a `with` block).
"""

from __future__ import annotations

import uuid
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence, Sized
from collections.abc import Set as AbstractSet
from dataclasses import InitVar, dataclass, field
from functools import partial
from types import MappingProxyType, TracebackType
from typing import assert_never, overload

from salemdex_retrieval.checks import (
    check_positive_float,
    check_positive_int,
    to_finite_float,
    to_stripped_str,
)
from salemdex_retrieval.chunks import Chunk, Hit
from salemdex_retrieval.embedders import DenseBinding, SparseBinding, VectorBinding
from salemdex_retrieval.engine.call_pools import (
    CallPool,
    Done,
    Late,
    Outcome,
    Raised,
    Refused,
)
from salemdex_retrieval.engine.results import (
    AS_ASKED,
    Candidate,
    Decomposed,
    DecomposedQuery,
    DecomposedSearchResult,
    Found,
    Fused,
    OriginalQuery,
    Passage,
    QueryLabel,
    Reranked,
    RewriteFailure,
    Rewritten,
    SearchResult,
)
from salemdex_retrieval.engine.sources import (
    LookupScan,
    RegisteredScan,
    SearchableIndex,
    VectorScan,
)
from salemdex_retrieval.engine.stages import (
    Fusion,
    Merge,
    Rerank,
    Retrieve,
    Rrf,
    Scan,
    Stage,
    Take,
    Union,
    Window,
    WithMultiQuery,
    WithSingleQuery,
)
from salemdex_retrieval.engine.statements import (
    DecomposedStatement,
    Statement,
    fan_out,
    replay,
)
from salemdex_retrieval.engine.stretches import arrange_stretches
from salemdex_retrieval.engine.validity import Validity
from salemdex_retrieval.errors import RewriteError, StatementError
from salemdex_retrieval.filters import Filter, and_, check_is_filter, or_
from salemdex_retrieval.index import Index
from salemdex_retrieval.index.protocol import check_filter_matches_schema
from salemdex_retrieval.rerankers import Reranker
from salemdex_retrieval.rerankers.protocol import score_texts
from salemdex_retrieval.rewriters import (
    QueryRewriter,
)
from salemdex_retrieval.vectors import Vector, VectorQuery

# Every lookup hit's score: a chunk matches the parsed filter or it doesn't
_LOOKUP_SCORE = 1.0


@dataclass(frozen=True, kw_only=True, eq=False)
class Engine:
    """A search engine: the indexes, models and validity check statements run with.

    Built once, for the whole life of the app, and closed when the app stops. It's
    frozen and keeps read-only copies of the mappings it's given, so nothing
    registered can change under a statement already prepared. An app with nothing to
    check passes `AlwaysValid()`, which says so explicitly.

    Example:
        with Engine(
            validity=AlwaysValid(),
            indexes={
                "chunks": SearchableIndex(
                    index=index, scans={"dense": VectorScan(binding=binding)}
                ),
            },
            rerankers={"bge": reranker},
            query_rewriters={"hyde": hyde},
            rewrite_timeout_seconds=2.0,
        ) as engine:
            prepared = engine.prepare(statement)
            ...

    Args:
        validity: Which chunks may be served now, asked at every gate.
        indexes: What each index name a statement may use stands for: the index,
            with the scans a statement may run on it.
        rerankers: The reranker each name a statement may use stands for.
        query_rewriters: The rewriter each name a statement may use stands for; none
            by default. Any step reading a rewrite takes any of them:
            `with_single_query` and a rerank read its main text,
            `with_multi_query` every text. Each rewriter's `max_queries` bounds the
            texts kept from it, so a `with_multi_query` searches each scan at most
            that many times.
        rewrite_timeout_seconds: How long a search waits for its rewrites, all
            together; 30 by default. A rewrite past it fails as `"late"` and keeps
            running until it ends, since a thread can't be stopped: a rewriter should
            bound its own work near this, e.g. with an HTTP timeout.
        max_concurrent_rewrites: The most rewrites running at once, across every
            search; 8 by default. A rewrite finding none free fails as `"refused"`
            instead of waiting, so a slow model makes answers worse, never the
            search slower. Allow for the rewriters a statement names times the
            searches run at once, or rewrites are refused under ordinary load.
    """

    validity: InitVar[Validity]
    indexes: InitVar[Mapping[str, SearchableIndex]]
    rerankers: InitVar[Mapping[str, Reranker]]
    query_rewriters: InitVar[Mapping[str, QueryRewriter]] = MappingProxyType({})
    rewrite_timeout_seconds: InitVar[float] = 30.0
    max_concurrent_rewrites: InitVar[int] = 8

    _validity: Validity = field(init=False, repr=False)
    _indexes: Mapping[str, SearchableIndex] = field(init=False, repr=False)
    _rerankers: Mapping[str, Reranker] = field(init=False, repr=False)
    _query_rewriters: Mapping[str, QueryRewriter] = field(init=False, repr=False)
    _rewrite_pool: CallPool = field(init=False, repr=False)

    def __post_init__(
        self,
        validity: Validity,
        indexes: Mapping[str, SearchableIndex],
        rerankers: Mapping[str, Reranker],
        query_rewriters: Mapping[str, QueryRewriter],
        rewrite_timeout_seconds: float,
        max_concurrent_rewrites: int,
    ) -> None:
        """Check the settings and the registered names, and keep read-only copies of
        what's registered.

        Names must be given as statements hold them, stripped, or no statement could
        name them. No rewrite thread starts until a search first rewrites.

        Raises:
            TypeError: A name isn't a `str`, or `rewrite_timeout_seconds` isn't a
                real number.
            ValueError: A name is empty, or has whitespace at either end; or a
                rewriter's `max_queries` or `max_concurrent_rewrites` isn't a
                positive `int`; or `rewrite_timeout_seconds` is NaN, infinite or not
                above 0.
        """
        check_positive_int(max_concurrent_rewrites, name="max_concurrent_rewrites")
        rewrite_timeout_seconds = to_finite_float(
            rewrite_timeout_seconds, name="rewrite_timeout_seconds"
        )
        check_positive_float(rewrite_timeout_seconds, name="rewrite_timeout_seconds")

        to_check = (
            ("index", indexes),
            ("reranker", rerankers),
            ("query rewriter", query_rewriters),
        )
        for key, registered in to_check:
            for name in registered:
                if name != to_stripped_str(name, name=f"{key}'s name"):
                    raise ValueError(
                        f"{key}'s name must be stripped and not empty, got {name!r}"
                    )
        for name, rewriter in query_rewriters.items():
            check_positive_int(
                rewriter.max_queries, name=f"max_queries of rewriter {name!r}"
            )

        object.__setattr__(self, "_validity", validity)
        object.__setattr__(self, "_indexes", MappingProxyType(dict(indexes)))
        object.__setattr__(self, "_rerankers", MappingProxyType(dict(rerankers)))
        object.__setattr__(
            self, "_query_rewriters", MappingProxyType(dict(query_rewriters))
        )

        object.__setattr__(
            self,
            "_rewrite_pool",
            CallPool(
                max_concurrent_calls=max_concurrent_rewrites,
                timeout_seconds=rewrite_timeout_seconds,
                thread_name_prefix="rewrite",
            ),
        )

    def __enter__(self) -> Engine:  # noqa: PYI034
        """Return the engine, to close it when the `with` block ends."""
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Close the engine; an error raised inside the block passes through."""
        self.close()

    @overload
    def prepare(self, statement: Statement) -> PreparedStatement: ...

    @overload
    def prepare(
        self, statement: DecomposedStatement
    ) -> PreparedDecomposedStatement: ...

    def prepare(
        self, statement: Statement | DecomposedStatement
    ) -> PreparedStatement | PreparedDecomposedStatement:
        """Return `statement` checked against this engine, ready to run for any query.

        Checked once, here, so a wrong statement fails before any model is called or
        any index is read, and each run checks only its own inputs. The statement is
        replayed first, so one built at run time is checked like one built by the
        steps, and the replayed one is what runs. A `DecomposedStatement`'s wrapped
        statement is prepared as any statement, and its decomposer checked too.

        Args:
            statement: The statement to prepare, however it was built.

        Returns:
            A `PreparedStatement`, or a `PreparedDecomposedStatement` for a
            `DecomposedStatement`.

        Raises:
            StatementError: The stages come in an order the steps don't allow; the
                index isn't registered, a scan isn't registered on it, or a reranker
                or a rewriter, the decomposer included, isn't registered; or two
                scans of a retrieve search one vector.
            SchemaMismatchError: A window's field isn't one of the index's schema.
            ValueError: The index's name is empty, or a stage's settings are wrong
                (see `replay`).
            TypeError: A name isn't a `str`, or a scan isn't a `Scan`.
        """
        match statement:
            case DecomposedStatement(statement=wrapped, query_decomposed_by=decomposer):
                prepared = self.prepare(wrapped)
                self._check_rewriter(decomposer)
                return PreparedDecomposedStatement._create(
                    prepared, query_decomposed_by=decomposer
                )
            case Statement():
                statement = replay(statement)
                if statement.index not in self._indexes:
                    raise StatementError(
                        f"index {statement.index!r} was not registered in the engine; "
                        f"registered: {_names(self._indexes)}"
                    )
                for stage in statement.stages:
                    self._check_stage(
                        stage,
                        searchable_index=self._indexes[statement.index],
                        index_name=statement.index,
                    )
                return PreparedStatement._create(
                    statement,
                    engine=self,
                    rewriters_used=_rewriters_used(statement.stages),
                )
            case _:
                assert_never(statement)

    def close(self) -> None:
        """Stop the rewrite threads, without waiting for rewrites still running.

        A rewrite still running goes on until it ends. Afterwards, a statement that
        names a rewriter raises when run. Why not wait: a hung rewrite would hold up
        whoever closes the engine, such as a server shutting down.
        """
        self._rewrite_pool.close()

    def _check_stage(
        self, stage: Stage, *, searchable_index: SearchableIndex, index_name: str
    ) -> None:
        """Check that `stage` names only what's registered, and fits what it names.

        Raises:
            StatementError: A scan, a reranker or a rewriter isn't registered, or a
                retrieve's scans search one vector twice.
            SchemaMismatchError: A window's field isn't one of the index's schema.
        """
        match stage:
            case (
                WithSingleQuery(rewritten_by=rewriter)
                | WithMultiQuery(rewritten_by=rewriter)
            ):
                self._check_rewriter(rewriter)
            case Retrieve(scans=scans):
                seen_vectors: set[Vector] = set()
                for scan in scans:
                    if scan.name not in searchable_index.scans:
                        raise StatementError(
                            f"scan {scan.name!r} was not registered on index "
                            f"{index_name!r}; registered there: "
                            f"{_names(searchable_index.scans)}"
                        )
                    registered_scan = searchable_index.scans[scan.name]

                    match registered_scan:
                        case VectorScan(binding=binding):
                            vector = binding.vector
                            if vector in seen_vectors:
                                raise StatementError(
                                    "two scans in the same Retrieve stage search "
                                    f"vector {vector.name!r}; give it once, "
                                    "with the depth you need"
                                )
                            seen_vectors.add(vector)
                        case LookupScan():
                            pass
                        case _:
                            assert_never(registered_scan)
            case Rerank(reranker=reranker, query_rewritten_by=rewriter):
                if reranker not in self._rerankers:
                    raise StatementError(
                        f"reranker {reranker!r} was not registered in the engine; "
                        f"registered: {_names(self._rerankers)}"
                    )
                if rewriter is not None:
                    self._check_rewriter(rewriter)
            case Merge():
                pass
            case Take(window=window):
                if window is not None:
                    schema = searchable_index.index.schema
                    for declared_field in (window.order_by, *window.partition_by):
                        schema.check_declares(declared_field)
            case Union(branches=branches):
                for branch in branches:
                    for branch_stage in branch:
                        self._check_stage(
                            branch_stage,
                            searchable_index=searchable_index,
                            index_name=index_name,
                        )

            case _:
                assert_never(stage)

    def _check_rewriter(self, rewriter: str) -> None:
        """Check that `rewriter` is registered.

        Raises:
            StatementError: It isn't registered.
        """
        if rewriter in self._query_rewriters:
            return
        raise StatementError(
            f"rewriter {rewriter!r} was not registered in the engine; "
            f"registered: {_names(self._query_rewriters)}"
        )


class PreparedStatement:
    """A statement an engine checked, run for any query with `execute`.

    Only `Engine.prepare` builds one: calling the class raises `TypeError`, so holding
    one proves the checks ran. For the same reason it can't be changed: a statement
    swapped in later would run unchecked. Prepare once, when the app starts, and run it
    for every search.

    A plain class, not a dataclass: a dataclass's `__init__` is what's refused here,
    and `dataclasses.replace` would build a changed copy without the checks.

    Attributes:
        statement: The statement it runs, as replayed when it was prepared.
    """

    __slots__ = ("_engine", "_rewriters_used", "_statement")

    _statement: Statement
    _rewriters_used: frozenset[str]
    _engine: Engine

    def __init__(self) -> None:
        """Refuse to build one: `Engine.prepare` is the only way.

        Raises:
            TypeError: Always.
        """
        raise TypeError("build a PreparedStatement with engine.prepare(statement)")

    @property
    def statement(self) -> Statement:
        """The statement it runs, as replayed when it was prepared."""
        # A property, so mypy refuses an assignment as `__setattr__` does at run time
        return self._statement

    def execute(
        self,
        query: str,
        *,
        limit: int | None,
        where: Filter,
    ) -> SearchResult:
        """Run the statement for `query`, and return its best passages, arranged too.

        The inputs are checked before any model is called or any index is read. Each
        rewriter the statement names runs once, before the stages, all of them at
        once, and the search waits for them until the engine's
        `rewrite_timeout_seconds`. Each rewriter's texts are stripped, and empty ones
        and repeats dropped, before the first `max_queries` are kept. A rewrite that
        fails is skipped: past the deadline (`"late"`), finding no free thread
        (`"refused"`), raising `RewriteError` or leaving no text (`"error"`). The chains searching with its texts find nothing, and the rest of
        the statement runs, so a statement with a chain on the query as asked never
        does worse than without the rewrite. A statement whose every chain reads a
        failed rewrite returns no passages, with the rewrite in `failed_rewrites`.

        Args:
            query: The query, as asked; stripped of whitespace at either end.
            limit: The most passages to return; a window adds chunks to each passage,
                never more passages. None for every candidate that passes the final
                gate, uncut, as an evaluation run asks for.
            where: Which chunks may be found, applied inside every read of the index,
                windows included, before ranking; `Everything()` for every chunk. It
                must fit the schema of the statement's index.

        Returns:
            At most `limit` passages (every candidate kept, for None), best first, each with its window chunks and
            trail, and the same chunks arranged into stretches for reading.

        Raises:
            TypeError: `query` isn't a `str`, `where` isn't a filter, a score or
                a vector number isn't a real number, a lookup's parser returned
                something other than a filter or `None`, or a rewriter returned a
                single `str`, something other than a sequence, or a text that isn't
                a `str`.
            ValueError: `query` is empty or only whitespace, or `limit` isn't
                None or a positive `int`; or an embedder or a reranker returned the wrong number
                of rows or scores, or a number that doesn't fit. A rewriter's errors
                other than `RewriteError` pass through.
            SchemaMismatchError: `where` uses a field that isn't in the schema of the
                statement's index, or a lookup's parsed filter does. An error from a
                lookup's parser passes through.
            RuntimeError: The statement names a rewriter and the engine is closed.
        """
        query = to_stripped_str(query, name="query")
        if limit is not None:
            check_positive_int(limit, name="limit")
        self._check_filter(where)
        return self._execute(query, limit=limit, where=where, query_label=AS_ASKED)

    def _execute(
        self,
        query: str,
        *,
        limit: int | None,
        where: Filter,
        query_label: OriginalQuery,
    ) -> SearchResult:
        """Run the statement for `query`, already checked, labelled `query_label`.

        `execute` runs it on the query as asked; a fan-out runs it once per
        decomposed query, labelled `Decomposed`.

        Raises:
            TypeError: A score, a vector number, a lookup's parse or a rewriter's
                reply has the wrong type (see `execute`).
            ValueError: An embedder or a reranker returned the wrong number of rows
                or scores, or a number that doesn't fit (see `execute`).
            SchemaMismatchError: A lookup's parsed filter uses a field outside the
                schema of the statement's index.
            RuntimeError: The statement names a rewriter and the engine is closed.
        """
        searchable_index = self._engine._indexes[self._statement.index]
        *stages, last = self.statement.stages
        rewritten = _rewrite(
            query, rewriters_used=self._rewriters_used, engine=self._engine
        )
        [candidates] = self._execute_stages(
            stages,
            query=query,
            rewritten=rewritten,
            where=where,
            query_label=query_label,
        )
        match last:
            case Take(window=window):
                passages = _take(
                    candidates,
                    where=where,
                    window=window,
                    index=searchable_index.index,
                    validity=self._engine._validity,
                    limit=limit,
                )
                return SearchResult(
                    passages=tuple(passages),
                    stretches=arrange_stretches(passages, window=window),
                    rewrites=MappingProxyType(rewritten.rewrites),
                    failed_rewrites=MappingProxyType(rewritten.failed_rewrites),
                )
            case _:
                raise AssertionError("replay guarantees a Take ends every statement")

    def _execute_stages(
        self,
        stages: Iterable[Stage],
        *,
        query: str,
        rewritten: _Rewrites,
        where: Filter,
        query_label: OriginalQuery,
    ) -> list[list[Candidate]]:
        """Return the candidate lists `stages` leave, a union's branches' side by side.

        Each retrieve gates its own chunks, inside a branch too, so no stage after it
        spends work on a stale one. Each call runs one chain, which starts on the run's
        query; a union's branches each get their own call.

        Args:
            stages: The chain's stages, without the final `Take`.
            query: The run's query: as asked, or a decomposed query under `fan_out`;
                the rewriters read it, and a rerank with no rewrite judges against
                it.
            rewritten: What the statement's rewrites gave; a rewriter missing from
                `rewrites` failed, and its chains find nothing.
            where: The run's filter, applied inside every read of the index.
            query_label: `query`'s label, for the trail, and the `original` of
                every rewrite's label.

        Raises:
            ValueError: An embedder or a reranker returned the wrong number of rows or
                scores, or a number that doesn't fit (see `execute`).
        """
        lists: list[list[Candidate]] = []
        # Every branch searches the statement's index: `union()` refuses others
        searchable_index = self._engine._indexes[self.statement.index]

        # the texts this chain's retrieves search with, each with its label for
        # Found; none once its rewrite failed
        searched: tuple[_QueryText, ...] = (_QueryText(text=query, label=query_label),)
        for stage in stages:
            match stage:
                case WithSingleQuery(rewritten_by=rewriter):
                    texts = rewritten.rewrites.get(rewriter)
                    searched = (
                        ()
                        if texts is None
                        else (
                            _QueryText(
                                text=texts[0],
                                label=Rewritten(
                                    rewriter=rewriter, position=0, original=query_label
                                ),
                            ),
                        )
                    )
                case WithMultiQuery(rewritten_by=rewriter):
                    texts = rewritten.rewrites.get(rewriter)
                    searched = (
                        ()
                        if texts is None
                        else tuple(
                            _QueryText(
                                text=text,
                                label=Rewritten(
                                    rewriter=rewriter,
                                    position=position,
                                    original=query_label,
                                ),
                            )
                            for position, text in enumerate(texts)
                        )
                    )
                case Retrieve(scans=scans):
                    if not searched:
                        # the rewrite failed: one empty list per scan keeps the
                        # chain's shape
                        lists = [[] for _ in scans]
                    else:
                        lists = _retrieve(
                            searched,
                            scans,
                            where=where,
                            searchable_index=searchable_index,
                            validity=self._engine._validity,
                        )
                case Union(branches=branches):
                    lists = [
                        candidates
                        for branch in branches
                        for candidates in self._execute_stages(
                            branch,
                            query=query,
                            rewritten=rewritten,
                            where=where,
                            query_label=query_label,
                        )
                    ]
                case Merge(fusion=fusion):
                    lists = [_fuse(lists, fusion=fusion)]
                case Rerank(reranker=reranker, query_rewritten_by=rewriter):
                    # The rewrite's main text, or the run's query when it names none
                    # or its rewrite failed; never the text this chain searched with
                    if (
                        rewriter is not None
                        and (texts := rewritten.rewrites.get(rewriter)) is not None
                    ):
                        judged: _QueryText = _QueryText(
                            text=texts[0],
                            label=Rewritten(
                                rewriter=rewriter, position=0, original=query_label
                            ),
                        )
                    else:
                        judged = _QueryText(text=query, label=query_label)
                    lists = [
                        _rerank(
                            candidates,
                            query=judged,
                            reranker=self._engine._rerankers[reranker],
                        )
                        for candidates in lists
                    ]
                case Take():
                    raise AssertionError("replay puts Take only at the end")
                case _:
                    assert_never(stage)
        return lists

    def _check_filter(self, where: Filter) -> None:
        """Check that `where` is a filter fitting the statement's index.

        Raises:
            TypeError: `where` isn't a filter.
            SchemaMismatchError: `where` uses a field that isn't in the index's schema.
        """
        check_is_filter(where, owner="execute")
        schema = self._engine._indexes[self.statement.index].index.schema
        check_filter_matches_schema(where, schema=schema)

    @classmethod
    def _create(
        cls,
        statement: Statement,
        *,
        engine: Engine,
        rewriters_used: AbstractSet[str],
    ) -> PreparedStatement:
        """Return `statement` prepared for `engine`; only `Engine.prepare` calls it."""
        # `__new__` skips `__init__`, which refuses every other caller
        prepared = cls.__new__(cls)
        object.__setattr__(prepared, "_statement", statement)
        object.__setattr__(prepared, "_rewriters_used", frozenset(rewriters_used))
        object.__setattr__(prepared, "_engine", engine)
        return prepared

    def __setattr__(self, name: str, value: object) -> None:
        """Refuse every change.

        Raises:
            AttributeError: Always.
        """
        raise AttributeError(f"a PreparedStatement can't be changed ({name})")


class PreparedDecomposedStatement:
    """A fanned-out statement an engine checked, run for any query with `execute`.

    Only `Engine.prepare` builds one, from a `DecomposedStatement`, and it can't be
    changed, for the reasons a `PreparedStatement` can't. It holds the wrapped
    statement prepared as any statement, and runs it once per decomposed query.
    """

    __slots__ = ("_per_query_statement", "_statement")

    _statement: DecomposedStatement
    _per_query_statement: PreparedStatement

    def __init__(self) -> None:
        """Refuse to build one: `Engine.prepare` is the only way.

        Raises:
            TypeError: Always.
        """
        raise TypeError(
            "build a PreparedDecomposedStatement with engine.prepare(statement)"
        )

    @property
    def statement(self) -> DecomposedStatement:
        """The fan-out it runs, its wrapped statement as replayed when prepared."""
        # A property, so mypy refuses an assignment as `__setattr__` does at run time
        return self._statement

    def execute(
        self, query: str, *, limit: int | None, where: Filter
    ) -> DecomposedSearchResult:
        """Decompose `query`, and run the statement once for each decomposed query.

        The inputs are checked before any model is called or any index is read. The
        decomposer runs first, alone; each of its texts, in its order, then runs the
        wrapped statement as `PreparedStatement.execute` does, rewrites included,
        with its trail labels naming it (`Decomposed`). A decomposition that fails
        (`"late"`, `"refused"` or `"error"`, as a rewrite does) runs the statement
        once on the query as asked, with the failure in `decomposition_failure`.

        Args:
            query: The query, as asked; stripped of whitespace at either end.
            limit: The most passages for each decomposed query, not for all of
                them; None for every candidate past the final gate.
            where: Which chunks may be found, applied inside every read of the index
                in every decomposed query's run.

        Returns:
            One result per decomposed query, in the decomposer's order, grouped,
            never merged.

        Raises:
            TypeError: As `PreparedStatement.execute`; the decomposer's reply is
                checked as any rewriter's.
            ValueError: As `PreparedStatement.execute`.
            SchemaMismatchError: As `PreparedStatement.execute`.
            RuntimeError: The engine is closed: the decomposer always runs.
        """
        query = to_stripped_str(query, name="query")
        if limit is not None:
            check_positive_int(limit, name="limit")
        prepared = self._per_query_statement
        prepared._check_filter(where)
        engine = prepared._engine
        decomposer = self._statement.query_decomposed_by
        rewrite_result = _rewrite(query, engine=engine, rewriters_used={decomposer})
        if (texts := rewrite_result.rewrites.get(decomposer)) is not None:
            decomposed_queries = tuple(
                DecomposedQuery(
                    query=text,
                    result=prepared._execute(
                        text,
                        limit=limit,
                        where=where,
                        query_label=Decomposed(rewriter=decomposer, position=position),
                    ),
                )
                for position, text in enumerate(texts)
            )
        else:
            decomposed_queries = (
                DecomposedQuery(
                    query=query,
                    result=prepared._execute(
                        query, limit=limit, where=where, query_label=AS_ASKED
                    ),
                ),
            )

        return DecomposedSearchResult(
            decomposed_queries=decomposed_queries,
            decomposition_failure=rewrite_result.failed_rewrites.get(decomposer),
        )

    @classmethod
    def _create(
        cls, prepared: PreparedStatement, *, query_decomposed_by: str
    ) -> PreparedDecomposedStatement:
        """Return `prepared` fanned out by `query_decomposed_by`, both checked."""
        result = cls.__new__(cls)
        object.__setattr__(
            result,
            "_statement",
            fan_out(prepared.statement, query_decomposed_by=query_decomposed_by),
        )
        object.__setattr__(result, "_per_query_statement", prepared)
        return result

    def __setattr__(self, name: str, value: object) -> None:
        """Refuse every change.

        Raises:
            AttributeError: Always.
        """
        raise AttributeError(f"a PreparedDecomposedStatement can't be changed ({name})")


@dataclass(frozen=True, kw_only=True)
class _Rewrites:
    """What a run's rewrites gave: each rewriter run is in exactly one of the two, by
    its name."""

    rewrites: Mapping[str, tuple[str, ...]]
    failed_rewrites: Mapping[str, RewriteFailure]


@dataclass(frozen=True, kw_only=True)
class _QueryText:
    """A text a stage reads in place of the query, and its label for the trail.

    A retrieve searches with it and labels `Found` with it; a rerank judges against it
    and labels `Reranked` with it.
    """

    text: str
    label: QueryLabel


def _retrieve(
    searched: Sequence[_QueryText],
    scans: Sequence[Scan],
    *,
    where: Filter,
    searchable_index: SearchableIndex,
    validity: Validity,
) -> list[list[Candidate]]:
    """Return one ranked list of valid candidates per text and scan, text by text.

    Every scan searches with each text, labelling its `Found` entries with the text's
    label, and reads the index with the `where` filter; the chunks of all lists, every
    text's, are checked in one call, then each list keeps its valid ones. A candidate's
    `Found` rank is its place in what the scan returned, so a dropped chunk doesn't
    move the others up.

    Raises:
        ValueError: An embedder returned other than one row for the query.
    """
    hits_by_search = [
        (
            query,
            scan.name,
            _search(
                query.text,
                scan,
                where=where,
                index=searchable_index.index,
                registered=searchable_index.scans[scan.name],
            ),
        )
        for query in searched
        for scan in scans
    ]

    valid_ids = _valid_ids(
        [hit.chunk for _, _, hits in hits_by_search for hit in hits], validity=validity
    )
    return [
        [
            Candidate(
                chunk=hit.chunk,
                trail=(
                    Found(
                        scan=scan_name, rank=rank, score=hit.score, query=query.label
                    ),
                ),
            )
            for rank, hit in enumerate(hits, start=1)
            if hit.chunk.id in valid_ids
        ]
        for query, scan_name, hits in hits_by_search
    ]


def _search(
    query: str,
    scan: Scan,
    *,
    where: Filter,
    index: Index,
    registered: RegisteredScan,
) -> list[Hit]:
    """Return what `scan` reads from `index` for `query`, at most its depth.

    A vector scan embeds the query and searches; a lookup scan parses it into a
    filter and fetches what that and `where` both match (`LookupScan`).

    Raises:
        ValueError: The embedder returned other than one row for the query.
        TypeError: A lookup's parser returned something other than a filter or `None`.
        SchemaMismatchError: A lookup's parser filtered by a field the index's schema
            doesn't declare.
    """
    match registered:
        case VectorScan(binding=binding):
            vector_query = _embed_query(query, binding=binding)
            return index.search(vector_query, where=where, limit=scan.depth)
        case LookupScan(parse_filter=parse_filter):
            lookup_filter = parse_filter(query)
            if lookup_filter is None:
                return []
            # Checked on every run: the filter is built from each query
            check_is_filter(
                lookup_filter, owner=f"the parse_filter of scan {scan.name!r}"
            )
            check_filter_matches_schema(lookup_filter, schema=index.schema)
            found = index.find(where=and_(lookup_filter, where))
            # find promises no order; ids give one that's the same on every run
            kept = sorted(found, key=lambda chunk: chunk.id)[: scan.depth]
            return [Hit(chunk=chunk, score=_LOOKUP_SCORE) for chunk in kept]
        case _:
            assert_never(registered)


def _embed_query(query: str, *, binding: VectorBinding) -> VectorQuery:
    """Return the vector query searching `binding`'s vector for `query`.

    Raises:
        ValueError: The embedder returned other than one row, or the row doesn't fit
            the vector.
        TypeError: A number or weight isn't a real number, or a sparse id isn't an
            integer.
    """
    match binding:
        # One name per kind: mypy gives a variable one type in the whole function
        case DenseBinding(vector=vector, embedder=embedder):
            numbers = embedder.embed_queries([query])
            _check_one_row(numbers, vector=vector)
            return vector.query(numbers[0])
        case SparseBinding(vector=vector, embedder=embedder):
            weights = embedder.embed_queries([query])
            _check_one_row(weights, vector=vector)
            return vector.query(weights[0])
        case _:
            assert_never(binding)


def _fuse(lists: list[list[Candidate]], *, fusion: Fusion) -> list[Candidate]:
    """Return the lists fused into one, best first, each candidate's trail joined.

    Candidates are the same chunk when their ids are (a statement searches one index).
    A fused candidate's trail holds the entries of every list that has it, in list
    order, then its `Fused` entry. Ties keep the order of first appearance.
    """
    groups: dict[uuid.UUID, list[Candidate]] = defaultdict(list)
    for candidates in lists:
        for candidate in candidates:
            groups[candidate.chunk.id].append(candidate)

    match fusion:
        case Rrf(k=k):
            scorer = partial(_rrf, k=k)
        case _:
            assert_never(fusion)

    scores = {chunk_id: scorer(group) for chunk_id, group in groups.items()}

    sorted_groups = sorted(
        groups.values(), key=lambda group: scores[group[0].chunk.id], reverse=True
    )

    return [
        Candidate(
            chunk=group[0].chunk,
            trail=tuple(entry for candidate in group for entry in candidate.trail),
        ).followed_by(Fused(rank=rank, score=scores[group[0].chunk.id]))
        for rank, group in enumerate(sorted_groups, start=1)
    ]


def _rrf(group: list[Candidate], *, k: int) -> float:
    """Return the RRF score of one chunk's candidates, one from each list that has it.

    Each counts its current rank in its own list; a list without the chunk counts 0.
    """
    return sum(1 / (k + candidate.trail[-1].rank) for candidate in group)


def _rerank(
    candidates: list[Candidate],
    *,
    query: _QueryText,
    reranker: Reranker,
) -> list[Candidate]:
    """Return `candidates` scored by `reranker` and sorted by its scores, best first.

    The reranker judges `query.text` against each chunk's `embedded_text`, the text
    the index embedded, context included, and each `Reranked` entry is labelled with
    `query.label`. Ties keep their earlier order.

    Raises:
        ValueError: The reranker returned a score count other than the texts', or a
            score that isn't finite.
        TypeError: A score isn't a real number.
    """
    texts = [candidate.chunk.embedded_text for candidate in candidates]
    scores = score_texts(query.text, texts, reranker=reranker)

    reranked = sorted(
        zip(scores, candidates, strict=True), key=lambda pair: pair[0], reverse=True
    )

    return [
        candidate.followed_by(Reranked(rank=rank, score=score, query=query.label))
        for rank, (score, candidate) in enumerate(reranked, start=1)
    ]


def _take(
    candidates: list[Candidate],
    *,
    where: Filter,
    window: Window | None,
    index: Index,
    validity: Validity,
    limit: int | None,
) -> list[Passage]:
    """Return the best `limit` candidates that pass the final gate, as passages; every
    one of them for None.

    The gate runs before the cut, so the limit still fills when it can. Windows are
    found after both, for the passages returned only. This is the one place passages
    are built.
    """
    valid_ids = _valid_ids(
        [candidate.chunk for candidate in candidates], validity=validity
    )
    kept = [c for c in candidates if c.chunk.id in valid_ids][:limit]
    each_window_chunks = _window_chunks(
        [candidate.chunk for candidate in kept],
        window=window,
        where=where,
        index=index,
        validity=validity,
    )

    return [
        Passage.from_candidate(candidate, window_chunks=window_chunks)
        for candidate, window_chunks in zip(kept, each_window_chunks, strict=True)
    ]


def _window_chunks(
    kept: list[Chunk],
    *,
    window: Window | None,
    where: Filter,
    index: Index,
    validity: Validity,
) -> list[tuple[Chunk, ...]]:
    """Return each kept chunk's window chunks, in `kept`'s order, in one index read."""
    if window is None:
        return [(chunk,) for chunk in kept]

    # Nothing kept needs no read, and an empty or_() is refused
    if not kept:
        return []

    neighbors = _find_neighbors(
        kept, window=window, where=where, index=index, validity=validity
    )
    partitions: dict[tuple[object, ...], list[Chunk]] = defaultdict(list)
    for chunk in [*kept, *neighbors]:
        partitions[window.partition_of(chunk)].append(chunk)
    return [
        _window_chunks_of(chunk, partitions[window.partition_of(chunk)], window=window)
        for chunk in kept
    ]


def _find_neighbors(
    kept: list[Chunk],
    *,
    window: Window,
    where: Filter,
    index: Index,
    validity: Validity,
) -> list[Chunk]:
    """Return the valid chunks near `kept` that `where` lets through, `kept` left out."""
    near_any_kept = or_(*(_near(chunk, window=window) for chunk in kept))
    # The kept chunks passed the gate already: asking again could drop one from its
    # own window
    kept_ids = {chunk.id for chunk in kept}
    found = [
        chunk
        for chunk in index.find(where=and_(where, near_any_kept))
        if chunk.id not in kept_ids
    ]
    valid_ids = _valid_ids(found, validity=validity)
    return [chunk for chunk in found if chunk.id in valid_ids]


def _near(chunk: Chunk, *, window: Window) -> Filter:
    """Return a filter matching the chunks of `chunk`'s window."""
    position = chunk[window.order_by]
    each_side = window.chunks_each_side
    same_partition = [field.eq(chunk[field]) for field in window.partition_by]
    in_range = window.order_by.in_(
        range(position - each_side, position + each_side + 1)
    )
    return and_(*same_partition, in_range)


def _window_chunks_of(
    chunk: Chunk, partition: list[Chunk], *, window: Window
) -> tuple[Chunk, ...]:
    """Return the chunks of `partition` within range of `chunk`, in `order_by` order."""
    position = chunk[window.order_by]
    nearby = [
        other
        for other in partition
        if abs(other[window.order_by] - position) <= window.chunks_each_side
    ]
    # Repeated positions (allowed, if unusual) fall back to ids, the same every run
    return tuple(sorted(nearby, key=window.order_of))


def _valid_ids(
    chunks: Sequence[Chunk], *, validity: Validity
) -> AbstractSet[uuid.UUID]:
    """Return the ids of `chunks` that may be served, asking once, and only if needed."""
    # One chunk found by several scans is asked about once
    unique = list({chunk.id: chunk for chunk in chunks}.values())
    if not unique:
        return frozenset()
    return validity.valid_ids(unique)


def _check_one_row(rows: Sized, *, vector: Vector) -> None:
    """Check the embedder for `vector` returned exactly one row for the query.

    Raises:
        ValueError: It returned none or several; the message names the vector, to find
            the embedder among several.
    """
    if len(rows) != 1:
        raise ValueError(
            f"the embedder for vector {vector.name!r} "
            f"returned {len(rows)} rows for one query"
        )


def _names(registered: Iterable[str]) -> str:
    """Return the names `registered`, quoted and sorted, for a message; "none" if none."""
    return ", ".join(repr(name) for name in sorted(registered)) or "none"


def _rewrite(
    query: str, *, rewriters_used: AbstractSet[str], engine: Engine
) -> _Rewrites:
    """Run the rewriters named on `query` at once, and return what each gave.

    A rewriter whose reply leaves no text once normalized fails as `"error"`.

    Raises:
        TypeError: A rewriter returned a single `str`, something other than a
            sequence, or a text that isn't a `str`, breaking its contract.
        RuntimeError: The engine is closed.
        Exception: A rewriter raised something other than `RewriteError` by the
            deadline.
    """
    calls: dict[str, Callable[[], object]] = {}
    for name in rewriters_used:
        rewriter = engine._query_rewriters[name]
        calls[name] = partial(rewriter.rewrite, query)

    try:
        outcomes = engine._rewrite_pool.run_all(calls)
    except RuntimeError as error:
        raise RuntimeError("the engine is closed: no rewrite can start") from error

    rewrites: dict[str, tuple[str, ...]] = {}
    failed_rewrites: dict[str, RewriteFailure] = {}
    for name in rewriters_used:
        done_or_failure = _done_or_failure(outcomes[name])
        if not isinstance(done_or_failure, Done):
            failed_rewrites[name] = done_or_failure
            continue
        texts = _normalized_texts(
            done_or_failure.value,
            rewriter=name,
            max_queries=engine._query_rewriters[name].max_queries,
        )
        if texts:
            rewrites[name] = texts
        else:
            failed_rewrites[name] = "error"
    return _Rewrites(
        rewrites=MappingProxyType(rewrites),
        failed_rewrites=MappingProxyType(failed_rewrites),
    )


def _rewriters_used(stages: Iterable[Stage]) -> set[str]:
    """Return the names of the rewriters `stages` read."""
    rewriters: set[str] = set()
    for stage in stages:
        match stage:
            case (
                WithSingleQuery(rewritten_by=rewriter)
                | WithMultiQuery(rewritten_by=rewriter)
            ):
                rewriters.add(rewriter)
            case Rerank(query_rewritten_by=rewriter):
                if rewriter is not None:
                    rewriters.add(rewriter)
            case Union(branches=branches):
                for branch in branches:
                    rewriters.update(_rewriters_used(branch))
            case Retrieve() | Merge() | Take():
                pass
            case _:
                assert_never(stage)
    return rewriters


def _done_or_failure(outcome: Outcome[object]) -> Done[object] | RewriteFailure:
    """Return the call that finished, or why the rewrite failed.

    Raises:
        Exception: The rewriter raised something other than `RewriteError`.
    """
    # The `Done` itself, not its value: a rewriter wrongly returning None must reach
    # the contract check, not pass for a failed rewrite
    match outcome:
        case Done():
            return outcome
        case Late():
            return "late"
        case Refused():
            return "refused"
        case Raised(error=RewriteError()):
            return "error"
        case Raised(error=error):
            # Not a rewrite failing but a bug: other errors pass through execute
            raise error
        case _:
            assert_never(outcome)


def _normalized_texts(
    value: object, *, rewriter: str, max_queries: int
) -> tuple[str, ...]:
    """Return the texts a rewriter gave, stripped, without empty ones or repeats,
    the first `max_queries` of them; empty when none is left.

    Raises:
        TypeError: `value` is a `str` or isn't a sequence, or one of its texts isn't
            a `str`: a bug in the rewriter, not a model's bad reply.
    """
    # A `str` is a sequence of texts too, one per letter; a set's order would change
    # the positions from run to run
    if isinstance(value, str) or not isinstance(value, Sequence):
        raise TypeError(
            f"query rewriter {rewriter!r} returned a {type(value).__name__}, "
            "expected a sequence of texts"
        )
    stripped: list[str] = []
    for position, text in enumerate(value):
        if not isinstance(text, str):
            raise TypeError(
                f"query rewriter {rewriter!r} returned a {type(text).__name__} "
                f"at position {position}, expected a str"
            )
        stripped.append(text.strip())
    # dict.fromkeys drops repeats and keeps first places: the main text stays first
    kept = dict.fromkeys(text for text in stripped if text)
    return tuple(kept)[:max_queries]
