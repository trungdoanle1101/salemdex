"""The engine and its prepared statements: the one way to run a search statement.

The app builds one `Engine` for its whole life, registering under a name each index
a statement may search and each reranker, with the validity check every run applies.
The scans a statement may run on an index come from the index: one per vector of its
schema, named after the vector, and one per entry of its `lookups`. `Engine.prepare`
checks a statement against them once, and returns a `PreparedStatement`, which runs it
for any query:

    engine = Engine(
        validity=validity,
        indexes={"chunks": index},
        rerankers={"bge": bge},
    )
    prepared = engine.prepare(
        search("chunks").retrieve(scan("dense", depth=50)).rerank("bge").take(limit=10)
    )
    result = prepared.execute(query, where=where)
    result.passages     # best first, each with its window chunks and trail
    result.stretches    # the same chunks arranged for reading

Each run is given what changes from one search to the next: the query, and a filter
(`where`) applied inside every read of the index, before ranking. The filter is
required (`Everything()` matches every chunk), so no search runs unfiltered by
accident. Validity applies at every gate: where candidates enter, after each
retrieve, and again before `Take`; a window's chunks pass both too.

What's registered is private and read-only, and only `prepare` builds a prepared
statement, so a statement runs only with what the app registered, and never
unchecked. Like a prepared statement in SQL, with the slots fixed: the query and
the filter.

A search's rewrites run at once, in threads the engine keeps for its whole life, and
the search waits for them until one deadline; a rewrite that is late, finds no free
thread, or fails falls back to the query as asked. The app closes the engine when it
stops (`close`, or a `with` block).
"""

from __future__ import annotations

import time
from collections.abc import Iterable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import InitVar, dataclass, field
from types import MappingProxyType, TracebackType
from typing import assert_never, overload

from salemdex_retrieval.checks import (
    check_positive_float,
    check_positive_int,
    to_finite_float,
    to_stripped_str,
)
from salemdex_retrieval.engine.call_pools import (
    CallPool,
    Deadline,
)
from salemdex_retrieval.engine.ranking import fuse, rerank
from salemdex_retrieval.engine.results import (
    AS_ASKED,
    Candidate,
    Decomposed,
    ExecutionResult,
    OriginalQuery,
    Rewritten,
    SearchResult,
    StageTiming,
)
from salemdex_retrieval.engine.retrieves import QueryText, retrieve
from salemdex_retrieval.engine.rewrites import Rewrites, rewrite_each, rewriters_used
from salemdex_retrieval.engine.sources import (
    Source,
    derive_source,
)
from salemdex_retrieval.engine.stages import (
    Merge,
    Rerank,
    Retrieve,
    Stage,
    Take,
    Union,
    WithMultiQuery,
    WithSingleQuery,
)
from salemdex_retrieval.engine.statements import (
    CoalescedStatement,
    DecomposedStatement,
    Statement,
    coalesce,
    fan_out,
    replay,
)
from salemdex_retrieval.engine.stretches import arrange_stretches
from salemdex_retrieval.engine.takes import take
from salemdex_retrieval.engine.validity import Validity
from salemdex_retrieval.errors import StatementError
from salemdex_retrieval.filters import Filter, check_is_filter
from salemdex_retrieval.index import Index
from salemdex_retrieval.index.protocol import check_filter_matches_schema
from salemdex_retrieval.rerankers import Reranker
from salemdex_retrieval.rewriters import (
    QueryRewriter,
)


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
            indexes={"chunks": index},
            rerankers={"bge": reranker},
            query_rewriters={"hyde": hyde},
        ) as engine:
            prepared = engine.prepare(statement)
            ...

    Args:
        validity: Which chunks may be served now, asked at every gate.
        indexes: The index each name a statement may use stands for. Its scans
            come from it: one per vector of its schema, named after the vector,
            and one per entry of its `lookups`, under the entry's name.
        rerankers: The reranker each name a statement may use stands for.
        query_rewriters: The rewriter each name a statement may use stands for; none
            by default. Any step reading a rewrite takes any of them:
            `with_single_query` and a rerank read its main text,
            `with_multi_query` every text. Each rewriter's `max_queries` bounds the
            texts kept from it, so a `with_multi_query` searches each scan at most
            that many times.
        rewrite_timeout_seconds: How long a search waits for its rewrites, all
            together; 120 by default, generous so a local model answering one call
            at a time still finishes a fan-out's rewrites: a deployment sets it from
            the rewrites' measured latency. A rewrite past it fails as `"late"` and
            keeps running until it ends, since a thread can't be stopped: a rewriter
            should bound its own work near this, e.g. with an HTTP timeout. A fan-out's
            decomposition and its decomposed queries' rewrites share it: the
            rewrites get what the decomposition left, so a fan-out waits no longer
            than a search without one.
        max_concurrent_rewrites: The most rewrites running at once, across every
            search; 8 by default. A rewrite finding none free fails as `"refused"`
            instead of waiting, so a slow model makes answers worse, never the
            search slower. Allow for the rewriters a statement names times the
            searches run at once, or rewrites are refused under ordinary load. A
            fan-out's rewrites run together, for every decomposed query: up to its
            decomposer's `max_queries` times the rewriters its statement names.
    """

    validity: InitVar[Validity]
    indexes: InitVar[Mapping[str, Index]]
    rerankers: InitVar[Mapping[str, Reranker]] = MappingProxyType({})
    query_rewriters: InitVar[Mapping[str, QueryRewriter]] = MappingProxyType({})
    rewrite_timeout_seconds: InitVar[float] = 120.0
    max_concurrent_rewrites: InitVar[int] = 8

    _validity: Validity = field(init=False, repr=False)
    _sources: Mapping[str, Source] = field(init=False, repr=False)
    _rerankers: Mapping[str, Reranker] = field(init=False, repr=False)
    _query_rewriters: Mapping[str, QueryRewriter] = field(init=False, repr=False)
    _rewrite_timeout_seconds: float = field(init=False, repr=False)
    _rewrite_pool: CallPool = field(init=False, repr=False)

    def __post_init__(
        self,
        validity: Validity,
        indexes: Mapping[str, Index],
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
            TypeError: A name isn't a `str`, an index's lookups' included, or
                `rewrite_timeout_seconds` isn't a real number.
            ValueError: A name is empty, or has whitespace at either end, an index's
                lookups' included; or an index has a lookup with the name of one of
                its vectors; or a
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

        sources: dict[str, Source] = {}
        for index_name, index in indexes.items():
            sources[index_name] = derive_source(index, index_name=index_name)
        object.__setattr__(self, "_validity", validity)
        object.__setattr__(self, "_sources", MappingProxyType(sources))
        object.__setattr__(self, "_rerankers", MappingProxyType(dict(rerankers)))
        object.__setattr__(
            self, "_query_rewriters", MappingProxyType(dict(query_rewriters))
        )
        object.__setattr__(self, "_rewrite_timeout_seconds", rewrite_timeout_seconds)

        object.__setattr__(
            self,
            "_rewrite_pool",
            CallPool(
                max_concurrent_calls=max_concurrent_rewrites,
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

    @overload
    def prepare(self, statement: CoalescedStatement) -> PreparedCoalescedStatement: ...

    def prepare(
        self, statement: Statement | DecomposedStatement | CoalescedStatement
    ) -> PreparedStatement | PreparedDecomposedStatement | PreparedCoalescedStatement:
        """Return `statement` checked against this engine, ready to run for any query.

        Checked once, here, so a wrong statement fails before any model is called or
        any index is read, and each run checks only its own inputs. The statement is
        replayed first, so one built at run time is checked like one built by the
        steps, and the replayed one is what runs. A `DecomposedStatement`'s wrapped
        statement is prepared as any statement, and its decomposer checked too; so is
        each of a `CoalescedStatement`'s statements.

        Args:
            statement: The statement to prepare, however it was built.

        Returns:
            A `PreparedStatement`, a `PreparedDecomposedStatement` for a
            `DecomposedStatement`, or a `PreparedCoalescedStatement` for a
            `CoalescedStatement`.

        Raises:
            StatementError: The stages come in an order the steps don't allow; the
                index isn't registered, a scan isn't one of the index's, or a
                reranker or a rewriter, the decomposer included, isn't registered.
            SchemaMismatchError: A window's field isn't one of the index's schema.
            ValueError: The index's name is empty, or a stage's settings are wrong
                (see `replay`).
            TypeError: A name isn't a `str`, or a scan isn't a `Scan`.
        """
        match statement:
            case CoalescedStatement(statements=statements):
                prepared_statements = tuple(self.prepare(each) for each in statements)
                return PreparedCoalescedStatement._create(prepared_statements)
            case DecomposedStatement(statement=wrapped, query_decomposed_by=decomposer):
                prepared = self.prepare(wrapped)
                self._check_rewriter(decomposer)
                return PreparedDecomposedStatement._create(
                    prepared, query_decomposed_by=decomposer, engine=self
                )
            case Statement():
                statement = replay(statement)
                if statement.index not in self._sources:
                    raise StatementError(
                        f"index {statement.index!r} was not registered in the engine; "
                        f"registered: {_names(self._sources)}"
                    )
                for stage in statement.stages:
                    self._check_stage(
                        stage,
                        source=self._sources[statement.index],
                        index_name=statement.index,
                    )
                return PreparedStatement._create(
                    statement,
                    engine=self,
                    rewriters_used=rewriters_used(statement.stages),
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

    def _rewrite_each(
        self,
        queries: Sequence[str],
        *,
        rewriters_used: AbstractSet[str],
        deadline: Deadline,
    ) -> list[Rewrites]:
        """Run the registered rewriters named in `rewriters_used` on every query at
        once, and return one `Rewrites` per query, in the order of `queries`.

        Raises:
            TypeError: A rewriter broke its contract (see `rewrites.rewrite_each`).
            RuntimeError: The engine is closed.
            Exception: A rewriter raised something other than `RewriteError`.
        """
        return rewrite_each(
            queries,
            rewriters={name: self._query_rewriters[name] for name in rewriters_used},
            pool=self._rewrite_pool,
            deadline=deadline,
        )

    def _check_stage(self, stage: Stage, *, source: Source, index_name: str) -> None:
        """Check that `stage` names only what `source` and the engine hold, and fits it.

        Raises:
            StatementError: A scan isn't one of the source's, or a reranker or a
                rewriter isn't registered.
            SchemaMismatchError: A window's field isn't one of the index's schema.
        """
        index = source.index
        derived_scans = source.scans
        match stage:
            case (
                WithSingleQuery(rewritten_by=rewriter)
                | WithMultiQuery(rewritten_by=rewriter)
            ):
                self._check_rewriter(rewriter)
            case Retrieve(scans=scans):
                for scan in scans:
                    if scan.name not in derived_scans:
                        raise StatementError(
                            f"index {index_name!r} has no scan {scan.name!r}; "
                            f"its scans: {_names(derived_scans)}"
                        )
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
                    for declared_field in (window.order_by, *window.partition_by):
                        index.schema.check_declares(declared_field)
            case Union(branches=branches):
                for branch in branches:
                    for branch_stage in branch:
                        self._check_stage(
                            branch_stage,
                            source=source,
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

    def _rewrite_deadline(self) -> Deadline:
        """Return when a search starting now stops waiting for its rewrites."""
        return Deadline.after(self._rewrite_timeout_seconds)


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
        where: Filter,
    ) -> ExecutionResult:
        """Run the statement for `query`, and return its best passages, arranged too.

        The inputs are checked before any model is called or any index is read. Each
        rewriter the statement names runs once, before the stages, all of them at
        once, and the search waits for them until the engine's
        `rewrite_timeout_seconds`. Each rewriter's texts are stripped, and empty ones
        and repeats dropped, before the first `max_queries` are kept. A rewrite that
        fails is skipped: past the deadline (`"late"`), finding no free thread
        (`"refused"`), raising `RewriteError` or leaving no text (`"error"`). The
        chains searching with its texts find nothing, and the rest of the statement
        runs, so a statement with a chain on the query as asked never
        does worse than without the rewrite. A statement whose every chain reads a
        failed rewrite returns no passages, with the rewrite in its search's
        `failed_rewrites`.

        Args:
            query: The query, as asked; stripped of whitespace at either end.
            where: Which chunks may be found, applied inside every read of the index,
                windows included, before ranking; `Everything()` for every chunk. It
                must fit the schema of the statement's index.

        Returns:
            The one search it ran, in `searches`: at most the statement's limit of
            passages (every candidate kept, without one), best first, each with its
            window chunks and trail, and the same chunks arranged into stretches for
            reading. Its passages are also the result's own `passages`.

        Raises:
            TypeError: `query` isn't a `str`, `where` isn't a filter, a score or
                a vector number isn't a real number, a lookup's parser returned
                something other than a filter or `None`, or a rewriter returned a
                single `str`, something other than a sequence, or a text that isn't
                a `str`.
            ValueError: `query` is empty or only whitespace, or an embedder or a
                reranker returned the wrong number of rows or scores, or a number that
                doesn't fit. A rewriter's errors other than `RewriteError` pass
                through.
            SchemaMismatchError: `where` uses a field that isn't in the schema of the
                statement's index, or a lookup's parsed filter does. An error from a
                lookup's parser passes through.
            RuntimeError: The statement names a rewriter and the engine is closed.
        """
        query = self._check_inputs(query, where=where)
        return self._run(query, where=where, query_label=AS_ASKED)

    def _check_inputs(self, query: str, *, where: Filter) -> str:
        """Return `query` stripped, once the run's inputs are checked.

        Raises:
            TypeError: `query` isn't a `str`, or `where` isn't a filter.
            ValueError: `query` is empty or only whitespace.
            SchemaMismatchError: `where` uses a field outside the schema of the
                statement's index.
        """
        query = to_stripped_str(query, name="query")
        check_is_filter(where, owner="execute")
        schema = self._engine._sources[self.statement.index].index.schema
        check_filter_matches_schema(where, schema=schema)
        return query

    def _run(
        self, query: str, *, where: Filter, query_label: OriginalQuery
    ) -> ExecutionResult:
        """Run the statement for `query`, already checked, labelled `query_label`.

        Waits for its own rewrites, then runs the stages, so a fan-out can run it once
        per decomposed query, labelled as that query.

        Raises:
            TypeError: As `_execute`, or a rewriter's reply has the wrong type.
            ValueError: As `_execute`.
            SchemaMismatchError: As `_execute`.
            RuntimeError: The statement names a rewriter and the engine is closed.
        """
        deadline = self._engine._rewrite_deadline()
        [rewrites] = self._engine._rewrite_each(
            [query], rewriters_used=self._rewriters_used, deadline=deadline
        )
        return ExecutionResult(
            searches=(
                self._execute(
                    query,
                    where=where,
                    rewritten=rewrites,
                    query_label=query_label,
                ),
            ),
            failed_decompositions=MappingProxyType({}),
        )

    def _execute(
        self,
        query: str,
        *,
        where: Filter,
        rewritten: Rewrites,
        query_label: OriginalQuery,
    ) -> SearchResult:
        """Run the statement for `query`, already checked, its rewrites `rewritten`.

        `_run` runs the rewrites first. `query_label` names the query in the trail:
        `AS_ASKED` for the query as asked, `Decomposed` for a decomposed query.

        Raises:
            TypeError: A score, a vector number or a lookup's parse has the wrong
                type (see `execute`).
            ValueError: An embedder or a reranker returned the wrong number of rows
                or scores, or a number that doesn't fit (see `execute`).
            SchemaMismatchError: A lookup's parsed filter uses a field outside the
                schema of the statement's index.
        """
        index = self._engine._sources[self._statement.index].index
        *stages, last = self.statement.stages
        stage_timings: list[StageTiming] = []
        [candidates] = self._execute_stages(
            stages,
            query=query,
            rewritten=rewritten,
            where=where,
            query_label=query_label,
            branch=(),
            stage_timings=stage_timings,
        )
        match last:
            case Take(window=window, limit=limit):
                start = time.perf_counter()
                passages = take(
                    candidates,
                    where=where,
                    window=window,
                    index=index,
                    validity=self._engine._validity,
                    limit=limit,
                )
                stage_timings.append(
                    StageTiming(
                        stage=last, branch=(), seconds=time.perf_counter() - start
                    )
                )
                return SearchResult(
                    query=query,
                    statement=self.statement,
                    passages=tuple(passages),
                    stretches=arrange_stretches(passages, window=window),
                    rewrites=MappingProxyType(rewritten.rewrites),
                    failed_rewrites=MappingProxyType(rewritten.failed_rewrites),
                    stage_timings=tuple(stage_timings),
                )
            case _:
                raise AssertionError("replay guarantees a Take ends every statement")

    def _execute_stages(
        self,
        stages: Iterable[Stage],
        *,
        query: str,
        rewritten: Rewrites,
        where: Filter,
        query_label: OriginalQuery,
        branch: tuple[int, ...],
        stage_timings: list[StageTiming],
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
            branch: The chain's place among the unions around it, as
                `StageTiming.branch`; `()` for the statement's own chain.
            stage_timings: The run's list, which each stage's timing is appended to
                as it ends, a union's branches' included.

        Raises:
            ValueError: An embedder or a reranker returned the wrong number of rows or
                scores, or a number that doesn't fit (see `execute`).
        """
        lists: list[list[Candidate]] = []
        # Every branch searches the statement's index: `union()` refuses others
        index_name = self.statement.index
        source = self._engine._sources[index_name]

        # the texts this chain's retrieves search with, each with its label for
        # Found; none once its rewrite failed
        searched: tuple[QueryText, ...] = (QueryText(text=query, label=query_label),)
        for stage in stages:
            start = time.perf_counter()
            match stage:
                case WithSingleQuery(rewritten_by=rewriter):
                    texts = rewritten.rewrites.get(rewriter)
                    searched = (
                        ()
                        if texts is None
                        else (
                            QueryText(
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
                            QueryText(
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
                        lists = retrieve(
                            searched,
                            scans,
                            where=where,
                            source=source,
                            validity=self._engine._validity,
                        )
                case Union(branches=branches):
                    lists = [
                        candidates
                        for position, stages_of_branch in enumerate(branches)
                        for candidates in self._execute_stages(
                            stages_of_branch,
                            query=query,
                            rewritten=rewritten,
                            where=where,
                            query_label=query_label,
                            branch=(*branch, position),
                            stage_timings=stage_timings,
                        )
                    ]
                case Merge(fusion=fusion):
                    lists = [fuse(lists, fusion=fusion)]
                case Rerank(reranker=reranker, query_rewritten_by=rewriter):
                    # The rewrite's main text, or the run's query when it names none
                    # or its rewrite failed; never the text this chain searched with
                    if (
                        rewriter is not None
                        and (texts := rewritten.rewrites.get(rewriter)) is not None
                    ):
                        judged: QueryText = QueryText(
                            text=texts[0],
                            label=Rewritten(
                                rewriter=rewriter, position=0, original=query_label
                            ),
                        )
                    else:
                        judged = QueryText(text=query, label=query_label)
                    lists = [
                        rerank(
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
            # A union's time is its branches', which time themselves; a rewrite ran
            # before the stages, so its time here would make it look free
            if not isinstance(stage, Union | WithSingleQuery | WithMultiQuery):
                stage_timings.append(
                    StageTiming(
                        stage=stage, branch=branch, seconds=time.perf_counter() - start
                    )
                )
        return lists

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
    statement prepared as any statement, a `PreparedStatement` or a
    `PreparedCoalescedStatement`, and runs it once per decomposed query.
    """

    __slots__ = ("_engine", "_per_query_statement", "_statement")

    _engine: Engine
    _statement: DecomposedStatement
    _per_query_statement: PreparedStatement | PreparedCoalescedStatement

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

    def execute(self, query: str, *, where: Filter) -> ExecutionResult:
        """Decompose `query`, and run the statement once for each decomposed query.

        The inputs are checked before any model is called or any index is read,
        against every index the wrapped statement may search. The decomposer runs
        first, alone, waiting up to the engine's `rewrite_timeout_seconds`. Then each
        decomposed query, in the decomposer's order, runs the wrapped statement as its
        own `execute` does, its rewrites with a wait of their own, and with its trail
        labels naming it (`Decomposed`). A wrapped coalesce thus falls back for each
        decomposed query on its own. The waits aren't shared: the decomposer and each
        decomposed query's rewrites may each take the whole timeout. A decomposition that fails (`"late"`, `"refused"` or `"error"`, as a
        rewrite does) runs the statement once on the query as asked, with the failure
        in `failed_decompositions`.

        Args:
            query: The query, as asked; stripped of whitespace at either end.
            where: Which chunks may be found, applied inside every read of every
                index in every decomposed query's run.

        Returns:
            The searches each decomposed query ran, in `searches`, grouped by
            decomposed query, in the decomposer's order: one each under a statement,
            one per statement that ran under a coalesce.

        Raises:
            TypeError: As `PreparedStatement.execute`; the decomposer's reply is
                checked as any rewriter's.
            ValueError: As `PreparedStatement.execute`.
            SchemaMismatchError: As `PreparedStatement.execute`.
            RuntimeError: The engine is closed: the decomposer always runs.
        """
        inner = self._per_query_statement
        query = inner._check_inputs(query, where=where)
        decomposer = self._statement.query_decomposed_by
        engine = self._engine
        deadline = engine._rewrite_deadline()
        [decomposition] = engine._rewrite_each(
            [query], rewriters_used={decomposer}, deadline=deadline
        )
        if (texts := decomposition.rewrites.get(decomposer)) is not None:
            results = [
                inner._run(
                    text,
                    where=where,
                    query_label=Decomposed(rewriter=decomposer, position=position),
                )
                for position, text in enumerate(texts)
            ]
        else:
            results = [inner._run(query, where=where, query_label=AS_ASKED)]
        searches: list[SearchResult] = []
        for result in results:
            searches.extend(result.searches)

        return ExecutionResult(
            searches=tuple(searches),
            failed_decompositions=decomposition.failed_rewrites,
        )

    @classmethod
    def _create(
        cls,
        prepared: PreparedStatement | PreparedCoalescedStatement,
        *,
        query_decomposed_by: str,
        engine: Engine,
    ) -> PreparedDecomposedStatement:
        """Return `prepared` fanned out by `query_decomposed_by`, both checked."""
        result = cls.__new__(cls)
        object.__setattr__(
            result,
            "_statement",
            fan_out(prepared.statement, query_decomposed_by=query_decomposed_by),
        )
        object.__setattr__(result, "_per_query_statement", prepared)
        object.__setattr__(result, "_engine", engine)
        return result

    def __setattr__(self, name: str, value: object) -> None:
        """Refuse every change.

        Raises:
            AttributeError: Always.
        """
        raise AttributeError(f"a PreparedDecomposedStatement can't be changed ({name})")


class PreparedCoalescedStatement:
    """A coalesced statement an engine checked, run for any query with `execute`.

    Only `Engine.prepare` builds one, from a `CoalescedStatement`, and it can't be
    changed, for the reasons a `PreparedStatement` can't. It holds each statement
    prepared as any statement, so a wrong fallback fails at startup, not on the day
    the statements before it first find nothing.
    """

    __slots__ = ("_prepared_statements", "_statement")

    _prepared_statements: tuple[PreparedStatement, ...]
    _statement: CoalescedStatement

    def __init__(self) -> None:
        """Refuse to build one: `Engine.prepare` is the only way.

        Raises:
            TypeError: Always.
        """
        raise TypeError(
            "build a PreparedCoalescedStatement with engine.prepare(statement)"
        )

    @property
    def statement(self) -> CoalescedStatement:
        """The statements it tries, each as replayed when prepared, in order."""
        # A property, so mypy refuses an assignment as `__setattr__` does at run time
        return self._statement

    def execute(self, query: str, *, where: Filter) -> ExecutionResult:
        """Run the statements for `query` in order, until one finds a passage.

        The inputs are checked against every statement before any model is called or
        any index is read, so a `where` a later statement's schema doesn't fit is
        refused even when an earlier one finds something. Each statement runs as
        `PreparedStatement.execute` runs it, its rewrites included, with its own wait
        of the engine's `rewrite_timeout_seconds`. The ones after the first that
        finds a passage don't run, and their rewriters aren't called. A statement
        whose every chain read a failed rewrite has found nothing, so the next one
        runs.

        Args:
            query: The query, as asked; stripped of whitespace at either end.
            where: Which chunks may be found, applied inside every read of every
                statement that runs. It must fit the schema of every statement's
                index.

        Returns:
            One search per statement that ran, in `searches`, in order: the ones that
            found nothing, then the one that found something, if any did. Its
            passages are the result's own `passages`; none when every statement
            found nothing.

        Raises:
            TypeError: As `PreparedStatement.execute`.
            ValueError: As `PreparedStatement.execute`.
            SchemaMismatchError: As `PreparedStatement.execute`, for any of the
                statements' indexes.
            RuntimeError: A statement that runs names a rewriter and the engine is
                closed.
        """
        query = self._check_inputs(query, where=where)
        return self._run(query, where=where, query_label=AS_ASKED)

    def _check_inputs(self, query: str, *, where: Filter) -> str:
        """Return `query` stripped, once the inputs are checked against every statement.

        Raises:
            TypeError: As `PreparedStatement._check_inputs`.
            ValueError: As `PreparedStatement._check_inputs`.
            SchemaMismatchError: `where` uses a field outside the schema of any of the
                statements' indexes.
        """
        for prepared in self._prepared_statements:
            query = prepared._check_inputs(query, where=where)
        return query

    def _run(
        self, query: str, *, where: Filter, query_label: OriginalQuery
    ) -> ExecutionResult:
        """Run the statements for `query`, already checked, until one finds a passage.

        Every search is labelled `query_label`, so under a fan-out each statement
        that ran names the decomposed query it ran for.

        Raises:
            TypeError: As `PreparedStatement._run`.
            ValueError: As `PreparedStatement._run`.
            SchemaMismatchError: As `PreparedStatement._run`.
            RuntimeError: A statement that runs names a rewriter and the engine is
                closed.
        """
        searches: list[SearchResult] = []
        for prepared in self._prepared_statements:
            result = prepared._run(query, where=where, query_label=query_label)
            searches.extend(result.searches)
            if result.passages:
                break
        return ExecutionResult(
            searches=tuple(searches),
            failed_decompositions=MappingProxyType({}),
        )

    @classmethod
    def _create(
        cls, prepared_statements: tuple[PreparedStatement, ...]
    ) -> PreparedCoalescedStatement:
        """Return `prepared_statements`, each checked, to be tried in order."""
        result = cls.__new__(cls)
        object.__setattr__(
            result,
            "_statement",
            coalesce(*(prepared.statement for prepared in prepared_statements)),
        )
        object.__setattr__(result, "_prepared_statements", prepared_statements)
        return result

    def __setattr__(self, name: str, value: object) -> None:
        """Refuse every change.

        Raises:
            AttributeError: Always.
        """
        raise AttributeError(f"a PreparedCoalescedStatement can't be changed ({name})")


def _names(registered: Iterable[str]) -> str:
    """Return the names `registered`, quoted and sorted, for a message; "none" if none."""
    return ", ".join(repr(name) for name in sorted(registered)) or "none"
