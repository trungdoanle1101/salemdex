"""Search statements, built step by step: `search(index)`, then the stages in order.

A statement describes how to search, for any query: it holds no query and no
filter, which are given each time it runs, so one statement serves every search, and
can be named, logged and compared. How many passages it returns is its own, set by
`take(limit=…)`. It names the one index its candidates come from,
like SQL's FROM, and every scan it runs is one of that index's. Each step
returns a new statement in a new state, and each state offers only the steps allowed
next, so mypy checks the order:

    search(index)               → Query
    Query.retrieve(scan)        → Candidates
    Query.retrieve(a, b, …)     → CandidateLists   (several lists: merge them)
    CandidateLists.merge(…)     → Candidates
    Candidates.rerank(…)        → Candidates
    Candidates.take(…)          → Statement        (complete: what the engine prepares)
    union(a, b, …)              → CandidateLists   (branches' lists side by side)

Statements are immutable data: a step never changes the statement it starts from, so
one statement can branch into several. A statement built at run time, without these
steps, is checked by `replay`, which takes the steps for it.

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
    """What every state holds: the index searched, and the stages added so far.

    Private, so that no signature can accept any state: only a complete `Statement`
    can be prepared. The states subclass it side by side, never one another, or a
    later state would be accepted where an earlier one is expected.

    Attributes:
        index: The name of the index the candidates come from, as the engine
            registered it; stripped of whitespace at either end.
        stages: The stages so far, in the order they run.
    """

    index: str
    stages: tuple[Stage, ...]

    def __str__(self) -> str:
        """The statement written as the steps that build it, e.g. for a log line.

        Fields print by name, so a window reads `order_by=position`. A statement
        starting with a union is written from `union(…)`, each branch from its own
        `search(…)`. The dataclass `repr` stays the exact form, for debugging.

        Example:
            search('chunks').retrieve(scan('dense', depth=50)).rerank('bge').take()
            union(search('chunks').retrieve(scan('dense', depth=50)),
                search('chunks').retrieve(scan('sparse', depth=50))).merge(Rrf(k=60)).take()
        """
        return _written_as_chain(self.stages, index=self.index)

    def _add_stage[S: _State](self, stage: Stage, *, becomes: type[S]) -> S:
        """Return this statement with `stage` added, as the state `becomes`."""
        return becomes(index=self.index, stages=(*self.stages, stage))

    def _check_no_text_chosen(self) -> None:
        """Check that this chain hasn't chosen its text yet: one rewrite per chain.

        Raises:
            StatementError: A stage came before: the chain already chose its text.
        """
        # Only a text chosen before can come before it: nothing else stays a Query
        if self.stages:
            raise StatementError(
                "this chain already searches with a rewrite; "
                "to search with another, add a branch with union(...)"
            )


def search(index: str) -> Query:
    """Start a statement searching the index registered as `index`.

    Every candidate the statement finds is a chunk of this index, as SQL's FROM names
    the table rows come from, and every scan it runs is one of its scans.

    Args:
        index: The index's name in the engine, e.g. "chunks".

    Returns:
        A statement with no stages yet, ready to retrieve.

    Raises:
        TypeError: `index` isn't a `str`.
        ValueError: `index` is empty or only whitespace.
    """
    return Query(index=to_stripped_str(index, name="index"), stages=())


@dataclass(frozen=True, kw_only=True)
class Query(_State):
    """A statement where exactly one query flows, with nothing retrieved yet.

    One query is what makes a single scan give a single list. It is the query as asked,
    or the main text one rewriter gives for it (`with_single_query`).
    """

    @overload
    def retrieve(self, scan: Scan, /) -> Candidates: ...

    @overload
    def retrieve(self, first: Scan, second: Scan, /, *more: Scan) -> CandidateLists: ...

    def retrieve(self, *scans: Scan) -> Candidates | CandidateLists:
        """Return the statement with a stage running `scans`.

        One scan gives one ranked list, ready for the next stages. Several give one
        list each, which must be merged first.

        Args:
            scans: The scans to run, each by its name on the statement's index (a
                vector's or a lookup's); at least one, no two with the same name.

        Returns:
            `Candidates` for one scan, `CandidateLists` for several.

        Raises:
            ValueError: There are no scans, or two share a name (see `Retrieve`).
            TypeError: An argument isn't a `Scan`.
        """
        stage = Retrieve(scans=scans)
        if len(scans) == 1:
            return self._add_stage(stage, becomes=Candidates)
        return self._add_stage(stage, becomes=CandidateLists)

    def with_single_query(self, *, rewritten_by: str) -> Query:
        """Return the statement with its retrieves searching with one rewritten query.

        "With" as in a copy with one thing changed (`Path.with_name`): the chain's
        scans read the main text, the first, of the rewriter registered as
        `rewritten_by`, instead of the query as asked. Any rewriter fits; one giving
        several texts still gives this chain only its first, which is what "single"
        says: search with all of them with `with_multi_query`. A chain without this step reads the query as asked.
        A rerank later in the chain still judges against the query as asked: name
        the rewrite on the rerank for that. The rewriter runs once per search, however
        many branches name it; if it fails, this chain finds nothing, and a union's
        other branches still run.

        Args:
            rewritten_by: The name a rewriter is registered under, e.g. "hyde";
                stripped of whitespace at either end.

        Returns:
            The statement, its chain now reading the rewrite.

        Raises:
            StatementError: The chain already chose its text: one rewrite per chain.
            TypeError: `rewritten_by` isn't a `str`.
            ValueError: `rewritten_by` is empty or only whitespace.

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
        """Return the statement with its retrieves searching with several rewordings.

        The chain's scans each search with every text the rewriter registered as
        `rewritten_by` keeps (multi-query), up to its `max_queries`, instead of the
        query as asked: one list per text and scan, which a merge fuses, so a chunk several rewordings find
        ranks higher. A rerank later in the chain still judges against the query as
        asked. The rewriter runs once per search, however many branches name it; if
        it fails, this chain finds nothing, and a union's other branches still run.

        A lookup scan in this chain parses each text on its own, so texts naming
        the same reference give the same list, counted once per text in a merge.
        Put a lookup in a branch on the query as asked.

        Args:
            rewritten_by: The name a rewriter is registered under, e.g.
                "rewordings"; stripped of whitespace at either end.

        Returns:
            The statement, its chain now reading the rewordings; its retrieve always
            gives several lists, even with one scan.

        Raises:
            StatementError: The chain already chose its text: one rewrite per chain.
            TypeError: `rewritten_by` isn't a `str`.
            ValueError: `rewritten_by` is empty or only whitespace.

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
    """A statement where several texts flow, rewordings of the query, nothing retrieved.

    Several texts are what make even a single scan give several lists, so the only
    step is a retrieve, and a merge must follow it.
    """

    def retrieve(self, first: Scan, /, *more: Scan) -> CandidateLists:
        """Return the statement with a stage running every scan for every text.

        Each scan searches with each text: one ranked list per text and scan, text
        by text, which a merge must fuse.

        Args:
            first: A scan to run, by its name on the statement's index.
            more: More scans to run; no two with the same name.

        Returns:
            `CandidateLists`, however many scans.

        Raises:
            ValueError: Two scans share a name (see `Retrieve`).
            TypeError: An argument isn't a `Scan`.
        """
        return self._add_stage(Retrieve(scans=(first, *more)), becomes=CandidateLists)


@dataclass(frozen=True, kw_only=True)
class CandidateLists(_State):
    """A statement whose candidates are in several ranked lists, one per text and scan.

    Nothing but a merge can follow: every later stage needs a single ranking.
    """

    def merge(self, fusion: Fusion) -> Candidates:
        """Return the statement with a stage fusing the lists into one.

        Args:
            fusion: How the lists are fused, e.g. `Rrf()`.

        Returns:
            The statement with one ranked list of candidates.
        """
        return self._add_stage(Merge(fusion=fusion), becomes=Candidates)


@dataclass(frozen=True, kw_only=True)
class Candidates(_State):
    """A statement whose candidates are in one ranked list, ready to refine or take."""

    def rerank(
        self, reranker: str, *, query_rewritten_by: str | None = None
    ) -> Candidates:
        """Return the statement with a stage reranking every candidate.

        The reranker judges against the query as asked by default, even in a chain
        that searches with a rewrite (`with_single_query`): a search text such as HyDE's
        passage isn't a question to judge against. Name a rewrite that is a better
        question, such as a clarified one, to judge against it instead. It may be a
        rewrite no chain searches with; it runs once per search all the same. If it
        fails, the reranker judges against the query as asked, and the trail says so.

        Args:
            reranker: The name of the reranker, as the engine registered it, scoring
                each candidate against the query.
            query_rewritten_by: The name of a rewriter whose main text, the first,
                the reranker judges against; `None`, the default, for the query as
                asked.

        Returns:
            The statement with its candidates reordered by the reranker's scores.

        Raises:
            TypeError: `reranker` isn't a `str`, or `query_rewritten_by` is neither a
                `str` nor `None`.
            ValueError: `reranker` or `query_rewritten_by` is empty or only
                whitespace.

        Example:
            chunks = search("chunks")
            statement = (
                chunks.retrieve(scan("dense", depth=50))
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
        """Return the complete statement, ending in a stage keeping the best candidates.

        Args:
            limit: The most passages to return; `None`, the default, for every
                candidate that passes the final gate, uncut, as a lookup's set is
                read. A window adds chunks to each passage, never more passages.
            window: The chunks to return around each passage's chunk (see
                `Window`); `None`, the default, returns each passage's chunk alone.

        Returns:
            The complete statement, ready to be prepared.
        """
        return self._add_stage(Take(limit=limit, window=window), becomes=Statement)


@dataclass(frozen=True, kw_only=True)
class Statement(_State):
    """A complete search statement: the only state the engine prepares.

    It offers no further steps. Preparing it checks it again, through `replay`, so one
    built at run time, without the steps above, is checked the same way.
    """


@dataclass(frozen=True, kw_only=True)
class DecomposedStatement:
    """A complete statement run once for each query a rewriter decomposes the query into.

    `fan_out` builds it; the engine prepares it as it does a `Statement`. It wraps one
    statement or one coalesce, and offers no steps, so a fan-out is always the
    outermost step and is never wrapped again.

    Attributes:
        statement: The statement each decomposed query runs: a `Statement`, or a
            `CoalescedStatement`, which then falls back for each decomposed query on
            its own.
        query_decomposed_by: The rewriter splitting the query: its texts, in its
            order, are the decomposed queries.
    """

    statement: Statement | CoalescedStatement
    query_decomposed_by: str

    def __post_init__(self) -> None:
        """Check the fields, so one built at run time is checked as `fan_out`'s is.

        Raises:
            TypeError: `statement` isn't a `Statement` or a `CoalescedStatement`, or
                `query_decomposed_by` isn't a `str`.
            ValueError: `query_decomposed_by` is empty or only whitespace.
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
        """The fan-out written as the call that builds it, e.g. for a log line.

        The wrapped statement is written as its steps (see `Statement.__str__`). The
        dataclass `repr` stays the exact form, for debugging.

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
    """Complete statements tried in order, until one finds something.

    `coalesce` builds it; the engine prepares it as it does a `Statement`. SQL's
    `COALESCE`: each statement runs only if every one before it found nothing, and
    the rest don't run. It offers no steps; only `fan_out` wraps it, to fall back for
    each decomposed query on its own.

    Attributes:
        statements: The statements, in the order they're tried; at least two, no two
            identical. They may search different indexes: nothing is merged.
    """

    statements: tuple[Statement, ...]

    def __post_init__(self) -> None:
        """Check the statements, so one built at run time is checked as `coalesce`'s is.

        Raises:
            TypeError: `statements` isn't a `tuple`, or one of them isn't a
                `Statement`.
            ValueError: There are fewer than two statements.
            StatementError: Two statements are identical: the second would run only
                after the first found nothing, and find nothing again.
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
        """The coalesce written as the call that builds it, e.g. for a log line.

        Each statement is written as its steps (see `Statement.__str__`). The
        dataclass `repr` stays the exact form, for debugging.

        Example:
            coalesce(search('chunks').retrieve(scan('outline_reference', depth=50))
                .take(), search('chunks').retrieve(scan('dense', depth=50))
                .take(limit=5))
        """
        statements = ", ".join(str(statement) for statement in self.statements)
        return f"coalesce({statements})"


def union(
    first: Candidates | CandidateLists,
    second: Candidates | CandidateLists,
    /,
    *more: Candidates | CandidateLists,
) -> CandidateLists:
    """Return a statement holding every branch's candidate lists side by side.

    SQL's `UNION ALL` (SQLAlchemy's `union_all`): each branch is a chain of its own,
    started by `search(…)`, and nothing is deduplicated; a chunk several lists found is
    evidence, which `merge` combines. Each branch adds the lists it ends with: one for
    `Candidates`, all of them, unmerged, for `CandidateLists`. So merging inside a
    branch is how it's weighed: below, `union(both, sparse)` would count the sparse
    scan twice, as two lists, and `union(both.merge(Rrf()), sparse)` once.

    Args:
        first: The first branch.
        second: The second branch.
        more: Further branches.

    Returns:
        The branches' lists, in branch order, ready to merge; on the branches' index.

    Raises:
        TypeError: A branch is neither `Candidates` nor `CandidateLists` (a
            `Statement` can't be one: `take` ends a statement).
        StatementError: The branches search different indexes, or two are
            identical (see `Union`).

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
    """Return `statement` run once for each query the rewriter decomposes the query into.

    The fan-out pattern: a question asking several things ("compare A and B") is
    split, and each part runs the whole statement, rewrites and rerank included, so
    each part's passages are ranked against that part. The result holds each
    decomposed query's searches, grouped by decomposed query, their rankings never
    fused. A decomposition that fails runs the statement once, on the query as asked.

    Args:
        statement: The complete statement each decomposed query runs, or a coalesce,
            which then falls back for each decomposed query on its own.
        query_decomposed_by: The rewriter splitting the query, by its registered
            name; its texts, at most its `max_queries`, are the decomposed queries.

    Returns:
        The statement fanned out, ready to be prepared.

    Raises:
        TypeError: `statement` isn't a `Statement` or a `CoalescedStatement`, or
            `query_decomposed_by` isn't a `str`.
        ValueError: `query_decomposed_by` is empty or only whitespace.

    Example:
        per_query = union(asked, hyde).merge(Rrf()).rerank("cross_encoder").take()
        statement = fan_out(per_query, query_decomposed_by="subquestions")

        # each decomposed query: the article it names, or else a ranked search
        statement = fan_out(coalesce(named, ranked), query_decomposed_by="subquestions")
    """
    return DecomposedStatement(
        statement=statement, query_decomposed_by=query_decomposed_by
    )


def coalesce(
    first: Statement, second: Statement, /, *more: Statement
) -> CoalescedStatement:
    """Return the statements tried in order, keeping what the first to find any found.

    SQL's `COALESCE`: a statement runs only if every one before it found nothing, and
    the rest don't run. Nothing found is the one reason to go on, so the result never
    holds passages a statement found and another turned down. Each statement keeps its
    own limit: a lookup's `take()` keeps its whole set, a ranked search's
    `take(limit=5)` its best 5.

    Args:
        first: The statement tried first.
        second: The statement tried when `first` finds nothing.
        more: Further statements, each tried when every one before it found nothing.

    Returns:
        The statements coalesced, ready to be prepared.

    Raises:
        TypeError: A statement isn't a `Statement`.
        StatementError: Two statements are identical.

    Example:
        named = search("chunks").retrieve(scan("outline_reference", depth=50)).take()
        ranked = search("chunks").retrieve(scan("dense", depth=50)).take(limit=5)
        statement = coalesce(named, ranked)
    """
    return CoalescedStatement(statements=(first, second, *more))


def replay(statement: Statement) -> Statement:
    """Return `statement` built again through the steps, checking the order of its stages.

    A statement built at run time (from config, by an agent) never went through the
    steps, so mypy never saw its order. Replaying takes the step each stage stands for,
    in order: every stage must be a step the state so far offers, and the last state
    must be a `Statement`. The order rules thus live only in the steps.

    A chain starts from `search(index)`, or from `union(…)` when its first stage is a
    `Union`. Each branch is replayed the same way, from the statement's index, and must
    end before a `Take`. An error names the stage's path, e.g.
    `stages[0].branches[1][2]`.

    Args:
        statement: The statement to check, however it was built.

    Returns:
        An equal statement, built from checked steps; run this one, not the one given.

    Raises:
        StatementError: A stage isn't one the state before it offers (or isn't a stage
            at all), the stages stop before a `Take`, or a union's branch doesn't end
            at `Candidates` or `CandidateLists`.
        ValueError: The index's name is empty, or a stage's settings are wrong,
            found as its step builds it again (see the steps).
        TypeError: The index's name isn't a `str`, a scan isn't a `Scan`, or a
            reranker's name isn't a `str`.
    """
    state = _replay_stages(statement.stages, index=statement.index, at="stages")
    if not isinstance(state, Statement):
        raise StatementError(
            f"the statement ends at {type(state).__name__}; end with a Take"
        )
    return state


def _replay_stages(stages: Sequence[Stage], *, index: str, at: str) -> _State:
    """Return the state `stages` reach, replayed from the start of their chain.

    Raises:
        StatementError: A stage isn't one the state before it offers, or a union's
            branch is wrong (see `_replay_branch`).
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
    """Return one of a union's branches replayed: a chain ending before a `Take`.

    Raises:
        StatementError: A stage isn't one the state before it offers, or the branch
            ends at `Query` (it finds nothing) or at `Statement`.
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
    """Return the state a chain starts from, and the stages left to take, by position.

    A first stage that's a `Union` is the start: its branches are replayed and joined
    by `union(…)`. Otherwise the chain starts at `search(index)`, every stage left.

    Raises:
        StatementError: A branch is wrong (see `_replay_branch`).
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
    """Return `stages` written as the steps that build them, from their chain's start."""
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
    """Return `window` written as its call, its fields by name."""
    names = [field.name for field in window.partition_by]
    # A one-field tuple keeps its comma, as Python writes it
    partition_by = f"({names[0]},)" if len(names) == 1 else f"({', '.join(names)})"
    return (
        f"Window(partition_by={partition_by}, order_by={window.order_by.name}, "
        f"chunks_each_side={window.chunks_each_side})"
    )
