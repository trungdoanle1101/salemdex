"""The engine, which runs search statements.

An app builds one `Engine` with its indexes, rerankers and rewriters, prepares its
statements when it starts, and runs them for each query:

    engine = Engine(
        validity=validity,
        indexes={"chunks": index},
        rerankers={"bge": bge},
    )
    prepared = engine.prepare(
        search("chunks").retrieve(scan("dense", depth=50)).rerank("bge").take(limit=10)
    )
    result = prepared.execute(query, where=where)
    result.passages     # best first, each with how it was ranked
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
    """The indexes, models and validity check that statements run with.

    Build one for the whole life of the app, and close it when the app stops.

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
        validity: Decides which chunks may be shown now. It's asked during every search.
            Use `AlwaysValid()` to show them all.
        indexes: The indexes to search, by name. A statement can scan each vector of an
            index's schema, by the vector's name, and each of the index's lookups.
        rerankers: The rerankers, by name.
        query_rewriters: The rewriters, by name.
        rewrite_timeout_seconds: How long to wait for a set of rewrites that run
            together; 120 by default. One that takes longer fails as `"late"`. Its
            thread stays busy until it ends, so give each rewriter a timeout of its own,
            a little under this one.
        max_concurrent_rewrites: The most rewrites running at once, over all searches; 8
            by default. One that finds no free thread fails at once as `"refused"`.
            Allow for the rewriters one search uses, times the searches running at once.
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
        """Check the settings and keep read-only copies of the mappings.

        Raises:
            TypeError: A name isn't a `str`, or `rewrite_timeout_seconds` isn't a
                number.
            ValueError: A name is empty or has spaces around it, an index has a lookup
                and a vector with the same name, a rewriter's `max_queries` or
                `max_concurrent_rewrites` isn't a positive `int`, or
                `rewrite_timeout_seconds` isn't a finite number above 0.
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
        """Return the engine, which closes when the `with` block ends."""
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Close the engine. An error from the block still passes through."""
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
        """Check a statement and make it ready to run.

        Prepare each statement once, when the app starts: a wrong one fails here, before
        any search.

        Args:
            statement: The statement to prepare.

        Returns:
            The prepared statement, to run with `execute`.

        Raises:
            StatementError: The stages are in a wrong order, or the statement names an
                index, scan, reranker or rewriter the engine doesn't have.
            SchemaMismatchError: A window uses a field its index doesn't have.
            ValueError: The index's name is blank, or a stage's settings are wrong.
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
        """Stop accepting rewrites.

        It doesn't wait for those still running, which go on until they end. Afterwards,
        running a statement that names a rewriter raises `RuntimeError`.
        """
        self._rewrite_pool.close()

    def _rewrite_each(
        self,
        queries: Sequence[str],
        *,
        rewriters_used: AbstractSet[str],
        deadline: Deadline,
    ) -> list[Rewrites]:
        """Run the rewriters named in `rewriters_used` on every query, all at once.

        Returns:
            The rewrites of each query, in the order of `queries`.

        Raises:
            TypeError: A rewriter returned something of the wrong type.
            RuntimeError: The engine is closed.
            Exception: Any error a rewriter raises other than `RewriteError`.
        """
        return rewrite_each(
            queries,
            rewriters={name: self._query_rewriters[name] for name in rewriters_used},
            pool=self._rewrite_pool,
            deadline=deadline,
        )

    def _check_stage(self, stage: Stage, *, source: Source, index_name: str) -> None:
        """Check that the engine and `source` have everything `stage` names.

        Raises:
            StatementError: A scan, reranker or rewriter is missing.
            SchemaMismatchError: A window uses a field the index doesn't have.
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
            StatementError: It isn't.
        """
        if rewriter in self._query_rewriters:
            return
        raise StatementError(
            f"rewriter {rewriter!r} was not registered in the engine; "
            f"registered: {_names(self._query_rewriters)}"
        )

    def _rewrite_deadline(self) -> Deadline:
        """Return when rewrites starting now are no longer waited for."""
        return Deadline.after(self._rewrite_timeout_seconds)


class PreparedStatement:
    """A checked statement, ready to run for any query.

    Build one with `Engine.prepare`. It can't be changed.

    Attributes:
        statement: The statement it runs.
    """

    __slots__ = ("_engine", "_rewriters_used", "_statement")

    _statement: Statement
    _rewriters_used: frozenset[str]
    _engine: Engine

    def __init__(self) -> None:
        """Refuse to build one directly.

        Raises:
            TypeError: Always. Use `Engine.prepare`.
        """
        raise TypeError("build a PreparedStatement with engine.prepare(statement)")

    @property
    def statement(self) -> Statement:
        """The statement it runs."""
        # A property, so mypy refuses an assignment as `__setattr__` does at run time
        return self._statement

    def execute(
        self,
        query: str,
        *,
        where: Filter,
    ) -> ExecutionResult:
        """Run the statement for one query.

        The rewriters the statement names run first, all at once. If one fails, the
        parts of the statement that search with its texts find nothing, and the rest
        still runs.

        Args:
            query: The query, as asked.
            where: Which chunks may be found, applied inside the index before ranking.
                Use `Everything()` for all of them.

        Returns:
            The passages found, best first, and the details of the one search that ran.

        Raises:
            TypeError: `query` isn't a `str`, `where` isn't a filter, or a model, a
                rewriter or a lookup's parser returned something of the wrong type.
            ValueError: `query` is blank, or a model returned the wrong number of rows
                or scores, or a number that can't be used.
            SchemaMismatchError: `where`, or a filter parsed by a lookup, uses a field
                the index doesn't have.
            RuntimeError: The engine is closed and the statement names a rewriter.
            Exception: Any other error a model, a rewriter or a parser raises.
        """
        query = self._check_inputs(query, where=where)
        return self._run(query, where=where, query_label=AS_ASKED)

    def _check_inputs(self, query: str, *, where: Filter) -> str:
        """Check the inputs of a run, and return `query` stripped.

        Raises:
            TypeError: `query` isn't a `str`, or `where` isn't a filter.
            ValueError: `query` is blank.
            SchemaMismatchError: `where` uses a field the index doesn't have.
        """
        query = to_stripped_str(query, name="query")
        check_is_filter(where, owner="execute")
        schema = self._engine._sources[self.statement.index].index.schema
        check_filter_matches_schema(where, schema=schema)
        return query

    def _run(
        self, query: str, *, where: Filter, query_label: OriginalQuery
    ) -> ExecutionResult:
        """Rewrite `query`, already checked, then run the stages.

        `query_label` names the query in every trail.

        Raises:
            TypeError: A model, a rewriter or a lookup's parser returned something of
                the wrong type.
            ValueError: A model returned the wrong number of rows or scores, or a number
                that can't be used.
            SchemaMismatchError: A filter parsed by a lookup uses a field the index
                doesn't have.
            RuntimeError: The engine is closed and the statement names a rewriter.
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
        """Run the stages for `query`, already checked and rewritten.

        `query_label` names the query in every trail.

        Raises:
            TypeError: A model, a rewriter or a lookup's parser returned something of
                the wrong type.
            ValueError: A model returned the wrong number of rows or scores, or a number
                that can't be used.
            SchemaMismatchError: A filter parsed by a lookup uses a field the index
                doesn't have.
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
        """Run one chain of stages, and return the candidate lists it ends with.

        Args:
            stages: The stages, without the final `Take`.
            query: The query, already checked.
            rewritten: The query's rewrites. A chain that searches with a missing one
                finds nothing.
            where: Which chunks may be found.
            query_label: The query's name in every trail.
            branch: Which union branch the chain is in, by position, the outermost union
                first; `()` outside any union.
            stage_timings: Where to add each stage's timing.

        Raises:
            TypeError: A model, a rewriter or a lookup's parser returned something of
                the wrong type.
            ValueError: A model returned the wrong number of rows or scores, or a number
                that can't be used.
            SchemaMismatchError: A filter parsed by a lookup uses a field the index
                doesn't have.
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
        """Return `statement`, already checked, ready to run on `engine`."""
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
    """A checked statement that runs once for each part of a query.

    Build one with `Engine.prepare`. It can't be changed.

    Attributes:
        statement: The statement it runs.
    """

    __slots__ = ("_engine", "_per_query_statement", "_statement")

    _engine: Engine
    _statement: DecomposedStatement
    _per_query_statement: PreparedStatement | PreparedCoalescedStatement

    def __init__(self) -> None:
        """Refuse to build one directly.

        Raises:
            TypeError: Always. Use `Engine.prepare`.
        """
        raise TypeError(
            "build a PreparedDecomposedStatement with engine.prepare(statement)"
        )

    @property
    def statement(self) -> DecomposedStatement:
        """The statement it runs."""
        # A property, so mypy refuses an assignment as `__setattr__` does at run time
        return self._statement

    def execute(self, query: str, *, where: Filter) -> ExecutionResult:
        """Split the query into parts, and run the wrapped statement for each.

        The parts run one after another. If the split fails, the statement runs once on
        the query as asked, and the result's `failed_decompositions` says why.

        The split and each part's rewrites are waited for separately, so the whole run
        may wait longer than one `rewrite_timeout_seconds`.

        Args:
            query: The query, as asked.
            where: Which chunks may be found, applied inside every index before ranking.
                Use `Everything()` for all of them.

        Returns:
            The passages found, and the searches that ran, grouped by part.

        Raises:
            TypeError: `query` isn't a `str`, `where` isn't a filter, or a model, a
                rewriter or a lookup's parser returned something of the wrong type.
            ValueError: `query` is blank, or a model returned the wrong number of rows
                or scores, or a number that can't be used.
            SchemaMismatchError: `where`, or a filter parsed by a lookup, uses a field
                an index doesn't have.
            RuntimeError: The engine is closed.
            Exception: Any other error a model, a rewriter or a parser raises.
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
        """Return `prepared` ready to run for each part of a query."""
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
    """Checked statements, tried in order until one finds something.

    Build one with `Engine.prepare`. It can't be changed.

    Attributes:
        statement: The statement it runs.
    """

    __slots__ = ("_prepared_statements", "_statement")

    _prepared_statements: tuple[PreparedStatement, ...]
    _statement: CoalescedStatement

    def __init__(self) -> None:
        """Refuse to build one directly.

        Raises:
            TypeError: Always. Use `Engine.prepare`.
        """
        raise TypeError(
            "build a PreparedCoalescedStatement with engine.prepare(statement)"
        )

    @property
    def statement(self) -> CoalescedStatement:
        """The statement it runs."""
        # A property, so mypy refuses an assignment as `__setattr__` does at run time
        return self._statement

    def execute(self, query: str, *, where: Filter) -> ExecutionResult:
        """Run the statements in order until one finds a passage.

        The statements after that one don't run, nor do their rewriters. The rewrites of
        each statement are waited for separately, so the whole run may wait longer than
        one `rewrite_timeout_seconds`.

        Args:
            query: The query, as asked.
            where: Which chunks may be found, applied inside every index before ranking.
                It must fit the index of every statement, even one that doesn't run. Use
                `Everything()` for all chunks.

        Returns:
            The passages found, if any, and each search that ran, including those that
            found nothing.

        Raises:
            TypeError: `query` isn't a `str`, `where` isn't a filter, or a model, a
                rewriter or a lookup's parser returned something of the wrong type.
            ValueError: `query` is blank, or a model returned the wrong number of rows
                or scores, or a number that can't be used.
            SchemaMismatchError: `where`, or a filter parsed by a lookup, uses a field
                an index doesn't have.
            RuntimeError: The engine is closed and a statement that runs names a
                rewriter.
            Exception: Any other error a model, a rewriter or a parser raises.
        """
        query = self._check_inputs(query, where=where)
        return self._run(query, where=where, query_label=AS_ASKED)

    def _check_inputs(self, query: str, *, where: Filter) -> str:
        """Check the inputs against every statement, and return `query` stripped.

        Raises:
            TypeError: `query` isn't a `str`, or `where` isn't a filter.
            ValueError: `query` is blank.
            SchemaMismatchError: `where` uses a field one of the indexes doesn't have.
        """
        for prepared in self._prepared_statements:
            query = prepared._check_inputs(query, where=where)
        return query

    def _run(
        self, query: str, *, where: Filter, query_label: OriginalQuery
    ) -> ExecutionResult:
        """Run the statements for `query`, already checked, until one finds a passage.

        `query_label` names the query in every trail.

        Raises:
            TypeError: A model, a rewriter or a lookup's parser returned something of
                the wrong type.
            ValueError: A model returned the wrong number of rows or scores, or a number
                that can't be used.
            SchemaMismatchError: A filter parsed by a lookup uses a field the index
                doesn't have.
            RuntimeError: The engine is closed and a statement that runs names a
                rewriter.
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
        """Return `prepared_statements`, already checked, to be tried in order."""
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
    """Return the names quoted and sorted, for an error message; "none" if empty."""
    return ", ".join(repr(name) for name in sorted(registered)) or "none"
