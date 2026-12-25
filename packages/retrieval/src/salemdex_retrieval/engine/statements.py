"""Search statements, built step by step.

A statement says how to search, for any query. It holds no query and no filter, so one
statement serves every search. It searches one index.

Each step returns a new statement and leaves the old one unchanged. The type a step
returns offers only the steps allowed next, so mypy checks their order:

    search(index)               → Query
    Query.retrieve(scan)        → Candidates
    Query.retrieve(a, b, …)     → CandidateLists   (several lists: merge them)
    CandidateLists.merge(…)     → Candidates
    Candidates.rerank(…)        → Candidates
    Candidates.take(…)          → Statement        (complete)
    union(a, b, …)              → CandidateLists   (every branch's lists)

Example:
    statement = (
        search("chunks")
        .retrieve(scan("dense", depth=50), scan("sparse", depth=50))
        .merge(Rrf())
        .rerank("cross_encoder")
        .take()
    )
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import overload

from salemdex_retrieval.checks import to_stripped_str
from salemdex_retrieval.engine.stages import (
    Fusion,
    Merge,
    Rerank,
    Retrieve,
    Scan,
    Stage,
    Take,
    Union,
    Window,
    WithMultiQuery,
    WithSingleQuery,
)
from salemdex_retrieval.errors import StatementError


@dataclass(frozen=True, kw_only=True)
class _State:
    """A statement being built: the index it searches and its stages so far.

    Subclasses must inherit from it directly, never from one another. Otherwise mypy
    would accept a later state where an earlier one is expected.

    Attributes:
        index: The name of the index, stripped.
        stages: The stages so far, in the order they run.
    """

    index: str
    stages: tuple[Stage, ...]

    def __str__(self) -> str:
        """The statement, written as the steps that build it.

        Example:
            search('chunks').retrieve(scan('dense', depth=50)).rerank('bge').take()
        """
        return _written_as_chain(self.stages, index=self.index)

    def _add_stage[S: _State](self, stage: Stage, *, becomes: type[S]) -> S:
        """Return this statement with `stage` added, as a `becomes`."""
        return becomes(index=self.index, stages=(*self.stages, stage))

    def _check_no_text_chosen(self) -> None:
        """Check that this chain doesn't search with a rewrite yet.

        Raises:
            StatementError: It already does.
        """
        # Only a text chosen before can come before it: nothing else stays a Query
        if self.stages:
            raise StatementError(
                "this chain already searches with a rewrite; "
                "to search with another, add a branch with union(...)"
            )


def search(index: str) -> Query:
    """Start a statement that searches one index.

    Args:
        index: The name the index is registered under, e.g. "chunks".

    Returns:
        A statement with no stages yet.

    Raises:
        TypeError: `index` isn't a `str`.
        ValueError: `index` is blank.
    """
    return Query(index=to_stripped_str(index, name="index"), stages=())


@dataclass(frozen=True, kw_only=True)
class Query(_State):
    """A statement that searches with one text and has retrieved nothing yet."""

    @overload
    def retrieve(self, scan: Scan, /) -> Candidates: ...

    @overload
    def retrieve(self, first: Scan, second: Scan, /, *more: Scan) -> CandidateLists: ...

    def retrieve(self, *scans: Scan) -> Candidates | CandidateLists:
        """Add a stage that runs one or more scans.

        Args:
            scans: The scans to run on the statement's index; at least one, each with
                its own name.

        Returns:
            `Candidates` for one scan. `CandidateLists` for several, one list each,
            which must be merged next.

        Raises:
            ValueError: There are no scans, or two have the same name.
            TypeError: An argument isn't a `Scan`.
        """
        stage = Retrieve(scans=scans)
        if len(scans) == 1:
            return self._add_stage(stage, becomes=Candidates)
        return self._add_stage(stage, becomes=CandidateLists)

    def with_single_query(self, *, rewritten_by: str) -> Query:
        """Search with a rewrite of the query instead of the query as asked.

        Every scan of this chain searches with the first text the rewriter gives. If the
        rewriter fails, the chain finds nothing.

        Args:
            rewritten_by: The name the rewriter is registered under, e.g. "hyde".

        Returns:
            The statement, now searching with the rewrite.

        Raises:
            StatementError: The chain already searches with a rewrite.
            TypeError: `rewritten_by` isn't a `str`.
            ValueError: `rewritten_by` is blank.

        Example:
            chunks = search("chunks")
            asked = chunks.retrieve(scan("dense", depth=50))
            hyde = chunks.with_single_query(rewritten_by="hyde").retrieve(
                scan("dense", depth=50)
            )
            statement = union(asked, hyde).merge(Rrf()).rerank("cross_encoder").take()
        """
        self._check_no_text_chosen()
        return self._add_stage(
            WithSingleQuery(
                rewritten_by=to_stripped_str(rewritten_by, name="rewritten_by")
            ),
            becomes=Query,
        )

    def with_multi_query(self, *, rewritten_by: str) -> MultiQuery:
        """Search with several rewrites of the query instead of the query as asked.

        Every scan of this chain searches with each text the rewriter gives, so a chunk
        that several texts find can be ranked higher when the lists are merged. If the
        rewriter fails, the chain finds nothing.

        A lookup scan is better kept in a branch that searches with the query as asked:
        several texts naming the same reference would count it several times.

        Args:
            rewritten_by: The name the rewriter is registered under, e.g. "rewordings".

        Returns:
            The statement, now searching with the rewrites.

        Raises:
            StatementError: The chain already searches with a rewrite.
            TypeError: `rewritten_by` isn't a `str`.
            ValueError: `rewritten_by` is blank.

        Example:
            chunks = search("chunks")
            asked = chunks.retrieve(scan("dense", depth=50), scan("lookup", depth=10))
            reworded = (
                chunks.with_multi_query(rewritten_by="rewordings")
                .retrieve(scan("dense", depth=30))
                .merge(Rrf())
            )
            statement = union(asked, reworded).merge(Rrf()).rerank("bge").take()
        """
        self._check_no_text_chosen()
        return self._add_stage(
            WithMultiQuery(
                rewritten_by=to_stripped_str(rewritten_by, name="rewritten_by")
            ),
            becomes=MultiQuery,
        )


@dataclass(frozen=True, kw_only=True)
class MultiQuery(_State):
    """A statement that searches with several texts and has retrieved nothing yet."""

    def retrieve(self, first: Scan, /, *more: Scan) -> CandidateLists:
        """Add a stage that runs every scan with every text.

        Args:
            first: A scan to run on the statement's index.
            more: More scans, each with its own name.

        Returns:
            `CandidateLists`, one list per text and scan, even with a single scan.

        Raises:
            ValueError: Two scans have the same name.
            TypeError: An argument isn't a `Scan`.
        """
        return self._add_stage(Retrieve(scans=(first, *more)), becomes=CandidateLists)


@dataclass(frozen=True, kw_only=True)
class CandidateLists(_State):
    """A statement with several ranked lists of candidates, to be merged into one."""

    def merge(self, fusion: Fusion) -> Candidates:
        """Add a stage that merges the lists into one.

        Args:
            fusion: How to merge them, e.g. `Rrf()`.

        Returns:
            The statement, with one ranked list.
        """
        return self._add_stage(Merge(fusion=fusion), becomes=Candidates)


@dataclass(frozen=True, kw_only=True)
class Candidates(_State):
    """A statement with one ranked list of candidates."""

    def rerank(
        self, reranker: str, *, query_rewritten_by: str | None = None
    ) -> Candidates:
        """Add a stage that scores every candidate again and reorders them.

        By default the reranker compares candidates with the query as asked, even in a
        chain that searches with a rewrite. Name a rewriter only if its text is a better
        question, such as a clearer one. If that rewriter fails, the query as asked is
        used.

        Args:
            reranker: The name the reranker is registered under.
            query_rewritten_by: The name of a rewriter whose first text is used instead
                of the query as asked; None for the query as asked.

        Returns:
            The statement, with its candidates reordered.

        Raises:
            TypeError: `reranker` isn't a `str`, or `query_rewritten_by` isn't a `str`
                or None.
            ValueError: Either name is blank.

        Example:
            statement = (
                search("chunks")
                .retrieve(scan("dense", depth=50))
                .rerank("cross_encoder", query_rewritten_by="clarify")
                .take()
            )
        """
        return self._add_stage(
            Rerank(reranker=reranker, query_rewritten_by=query_rewritten_by),
            becomes=Candidates,
        )

    def take(
        self, *, limit: int | None = None, window: Window | None = None
    ) -> Statement:
        """Complete the statement by keeping the best candidates.

        Args:
            limit: The most chunks to retrieve; None for all of them. There may be fewer
                passages, since chunks near each other share one.
            window: Which neighbours to add around each retrieved chunk; None for none.
                They don't count towards `limit`.

        Returns:
            The complete statement.
        """
        return self._add_stage(Take(limit=limit, window=window), becomes=Statement)


@dataclass(frozen=True, kw_only=True)
class Statement(_State):
    """A complete search statement, with no more steps to add."""


@dataclass(frozen=True, kw_only=True)
class DecomposedStatement:
    """A statement run once for each part a rewriter splits the query into.

    Build one with `fan_out`.

    Attributes:
        statement: The statement each part runs.
        query_decomposed_by: The name of the rewriter that splits the query.
    """

    statement: Statement | CoalescedStatement
    query_decomposed_by: str

    def __post_init__(self) -> None:
        """Check the fields.

        Raises:
            TypeError: `statement` isn't a `Statement` or a `CoalescedStatement`, or
                `query_decomposed_by` isn't a `str`.
            ValueError: `query_decomposed_by` is blank.
        """
        if not isinstance(self.statement, Statement | CoalescedStatement):
            raise TypeError(
                "statement must be a Statement or a CoalescedStatement, "
                f"got {type(self.statement).__name__}"
            )
        object.__setattr__(
            self,
            "query_decomposed_by",
            to_stripped_str(self.query_decomposed_by, name="query_decomposed_by"),
        )

    def __str__(self) -> str:
        """The statement, written as the call that builds it.

        Example:
            fan_out(search('chunks').retrieve(scan('dense', depth=50)).take(),
                query_decomposed_by='subquestions')
        """
        return (
            f"fan_out({self.statement}, "
            f"query_decomposed_by={self.query_decomposed_by!r})"
        )


@dataclass(frozen=True, kw_only=True)
class CoalescedStatement:
    """Statements tried in order until one finds something.

    Build one with `coalesce`.

    Attributes:
        statements: The statements, in the order they're tried; at least two, all
            different. They may search different indexes.
    """

    statements: tuple[Statement, ...]

    def __post_init__(self) -> None:
        """Check the statements.

        Raises:
            TypeError: `statements` isn't a `tuple`, or holds something other than a
                `Statement`.
            ValueError: There are fewer than two statements.
            StatementError: Two statements are identical.
        """
        if type(self.statements) is not tuple:
            raise TypeError(
                f"statements is a {type(self.statements).__name__}; expected a "
                "tuple[Statement, ...]"
            )
        if len(self.statements) < 2:
            raise ValueError(
                f"coalesce takes at least 2 statements, got {len(self.statements)}"
            )

        seen: dict[Statement, int] = {}
        for position, statement in enumerate(self.statements):
            if not isinstance(statement, Statement):
                raise TypeError(
                    f"statements[{position}] must be of type Statement, "
                    f"got {type(statement).__name__}"
                )
            if statement in seen:
                raise StatementError(
                    f"statements[{seen[statement]}] and statements[{position}] are "
                    "identical; the second would run only after the first found "
                    "nothing"
                )
            seen[statement] = position

    def __str__(self) -> str:
        """The statement, written as the call that builds it.

        Example:
            coalesce(search('chunks').retrieve(scan('reference', depth=50)).take(),
                search('chunks').retrieve(scan('dense', depth=50)).take(limit=5))
        """
        statements = ", ".join(str(statement) for statement in self.statements)
        return f"coalesce({statements})"


def union(
    first: Candidates | CandidateLists,
    second: Candidates | CandidateLists,
    /,
    *more: Candidates | CandidateLists,
) -> CandidateLists:
    """Put the lists of several branches side by side, to be merged.

    Like SQL's `UNION ALL`, it removes no duplicates: a chunk found by several branches
    stays in each of their lists. A `Candidates` branch adds one list, and a
    `CandidateLists` branch adds all of its own.

    Merge inside a branch to make it count once: a branch with two lists counts twice
    when all the lists are merged.

    Args:
        first: The first branch.
        second: The second branch.
        more: More branches.

    Returns:
        Every branch's lists, in the order of the branches.

    Raises:
        TypeError: A branch isn't `Candidates` or `CandidateLists`. A complete
            `Statement` can't be a branch.
        StatementError: The branches search different indexes, or two are identical.

    Example:
        chunks = search("chunks")
        dense = chunks.retrieve(scan("dense", depth=50)).rerank("cross_encoder")
        sparse = chunks.retrieve(scan("sparse", depth=50))
        statement = union(dense, sparse).merge(Rrf()).take()
    """
    branches = (first, second, *more)
    for position, branch in enumerate(branches):
        if not isinstance(branch, Candidates | CandidateLists):
            raise TypeError(
                "arguments to union() must be of type Candidates or CandidateLists"
            )
        if branch.index != first.index:
            raise StatementError(
                "all statement branches inside union() must use the same index: "
                f"branches[0] uses {first.index!r}, while branches[{position}] uses {branch.index!r}"
            )

    return CandidateLists(
        index=first.index,
        stages=(
            Union(
                branches=tuple(b.stages for b in branches),
            ),
        ),
    )


def fan_out(
    statement: Statement | CoalescedStatement, /, *, query_decomposed_by: str
) -> DecomposedStatement:
    """Split the query into parts, and run a statement once for each.

    Use it for a question that asks several things, such as "compare A and B". Each part
    is searched and ranked on its own, and the rankings are never merged. If the split
    fails, the statement runs once on the query as asked.

    Args:
        statement: The statement each part runs. A coalesced one falls back for each
            part on its own.
        query_decomposed_by: The name of the rewriter that splits the query: each text
            it gives is one part.

    Returns:
        The complete statement.

    Raises:
        TypeError: `statement` isn't a `Statement` or a `CoalescedStatement`, or
            `query_decomposed_by` isn't a `str`.
        ValueError: `query_decomposed_by` is blank.

    Example:
        ranked = search("chunks").retrieve(scan("dense", depth=50)).take(limit=5)
        statement = fan_out(ranked, query_decomposed_by="subquestions")

        # each part reads the article it names, or else runs the ranked search
        statement = fan_out(coalesce(named, ranked), query_decomposed_by="subquestions")
    """
    return DecomposedStatement(
        statement=statement, query_decomposed_by=query_decomposed_by
    )


def coalesce(
    first: Statement, second: Statement, /, *more: Statement
) -> CoalescedStatement:
    """Try statements in order, and keep what the first one to find anything found.

    Like SQL's `COALESCE`, it stops there: the statements after it don't run. Each
    statement keeps its own limit.

    Args:
        first: The statement tried first.
        second: The statement tried if `first` finds nothing.
        more: More statements, each tried if all those before it find nothing.

    Returns:
        The complete statement.

    Raises:
        TypeError: An argument isn't a `Statement`.
        StatementError: Two statements are identical.

    Example:
        named = search("chunks").retrieve(scan("reference", depth=50)).take()
        ranked = search("chunks").retrieve(scan("dense", depth=50)).take(limit=5)
        statement = coalesce(named, ranked)
    """
    return CoalescedStatement(statements=(first, second, *more))


def replay(statement: Statement) -> Statement:
    """Build a statement again step by step, to check the order of its stages.

    Use it for a statement built at run time, whose order mypy couldn't check. Error
    messages say which stage is wrong, e.g. `stages[0].branches[1][2]`.

    Args:
        statement: The statement to check.

    Returns:
        An equal statement, built from checked steps.

    Raises:
        StatementError: A stage can't follow the one before it, the last stage isn't a
            `Take`, or a union's branch is incomplete or already complete.
        ValueError: The index's name is blank, or a stage's settings are wrong.
        TypeError: A name isn't a `str`, or a scan isn't a `Scan`.
    """
    state = _replay_stages(statement.stages, index=statement.index, at="stages")
    if not isinstance(state, Statement):
        raise StatementError(
            f"the statement ends at {type(state).__name__}; end with a Take"
        )
    return state


def _replay_stages(stages: Sequence[Stage], *, index: str, at: str) -> _State:
    """Return the state reached by taking each of `stages` as a step.

    Raises:
        StatementError: A stage can't follow the one before it.
    """
    state, rest = _replay_start(stages, index=index, at=f"{at}[0]")
    for position, stage in rest:
        match state, stage:
            case Query(), WithSingleQuery(rewritten_by=rewriter):
                state = state.with_single_query(rewritten_by=rewriter)
            case Query(), WithMultiQuery(rewritten_by=rewriter):
                state = state.with_multi_query(rewritten_by=rewriter)
            case Query(), Retrieve(scans=scans):
                state = state.retrieve(*scans)
            case MultiQuery(), Retrieve(scans=scans):
                state = state.retrieve(*scans)
            case CandidateLists(), Merge(fusion=fusion):
                state = state.merge(fusion)
            case Candidates(), Rerank(reranker=reranker, query_rewritten_by=rewriter):
                state = state.rerank(reranker, query_rewritten_by=rewriter)
            case Candidates(), Take(limit=limit, window=window):
                state = state.take(limit=limit, window=window)
            case _:
                raise StatementError(
                    f"{at}[{position}] is a {type(stage).__name__}, "
                    f"which can't follow {type(state).__name__}"
                )
    return state


def _replay_branch(
    stages: Sequence[Stage], *, index: str, at: str
) -> Candidates | CandidateLists:
    """Return the state reached by one branch of a union.

    Raises:
        StatementError: A stage can't follow the one before it, or the branch retrieves
            nothing or ends with a `Take`.
    """
    state = _replay_stages(stages, index=index, at=at)
    if not isinstance(state, Candidates | CandidateLists):
        raise StatementError(
            f"{at} ends at {type(state).__name__}; a branch ends before a Take"
        )
    return state


def _replay_start(
    stages: Sequence[Stage], *, index: str, at: str
) -> tuple[_State, Iterator[tuple[int, Stage]]]:
    """Return the state a chain starts from, and its other stages by position.

    A chain starts with a union if its first stage is one, and with `search(index)`
    otherwise.

    Raises:
        StatementError: One of the union's branches is wrong.
    """
    match stages:
        case (Union(branches=branches), *_):
            replayed_branches = [
                _replay_branch(branch, index=index, at=f"{at}.branches[{position}]")
                for position, branch in enumerate(branches)
            ]
            return union(*replayed_branches), enumerate(stages[1:], start=1)
        case _:
            return search(index), enumerate(stages)


def _written_as_chain(stages: Sequence[Stage], *, index: str) -> str:
    """Return `stages` written as the steps that build them."""
    match stages:
        case (Union(branches=branches), *rest):
            written = ", ".join(
                _written_as_chain(branch, index=index) for branch in branches
            )
            start = f"union({written})"
        case _:
            start, rest = f"search({index!r})", list(stages)
    return start + "".join(_written_as_step(stage) for stage in rest)


def _written_as_step(stage: object) -> str:
    """Return `stage` written as the step that adds it, e.g. `.rerank('bge')`."""
    # `object`, not `Stage`: a statement built by hand may hold anything until it's
    # replayed, and printing it must never fail
    match stage:
        case WithSingleQuery(rewritten_by=name):
            return f".with_single_query(rewritten_by={name!r})"
        case WithMultiQuery(rewritten_by=name):
            return f".with_multi_query(rewritten_by={name!r})"
        case Retrieve(scans=scans):
            written = ", ".join(f"scan({s.name!r}, depth={s.depth})" for s in scans)
            return f".retrieve({written})"
        case Merge(fusion=fusion):
            return f".merge({fusion!r})"
        case Rerank(reranker=reranker, query_rewritten_by=rewriter):
            rewriter_arg = (
                f", query_rewritten_by={rewriter!r}" if rewriter is not None else ""
            )
            return f".rerank({reranker!r}{rewriter_arg})"
        case Take(limit=limit, window=window):
            arguments: list[str] = []
            if limit is not None:
                arguments.append(f"limit={limit}")
            if window is not None:
                arguments.append(f"window={_written_window(window)}")
            return f".take({', '.join(arguments)})"
        case _:
            return f".<{stage!r}>"


def _written_window(window: Window) -> str:
    """Return `window` written as the call that builds it."""
    names = [field.name for field in window.partition_by]
    # A one-field tuple keeps its comma, as Python writes it
    partition_by = f"({names[0]},)" if len(names) == 1 else f"({', '.join(names)})"
    return (
        f"Window(partition_by={partition_by}, order_by={window.order_by.name}, "
        f"chunks_each_side={window.chunks_each_side})"
    )
