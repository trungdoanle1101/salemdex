"""Running rewrites: every rewriter a run reads, once per query, all at once.

Each rewriter a statement names runs once per query, however many steps read it, in
the engine's call pool. The calls for every query go together, so a fan-out waits for
its decomposed queries' rewrites once, until one deadline, not once per decomposed
query. Replies are normalized here, so an adapter needn't, and each rewriter ends in
exactly one of two places for each query: the texts it gave, or why it failed
(`RewriteFailure`).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from types import MappingProxyType
from typing import assert_never

from salemdex_retrieval.engine.call_pools import (
    CallPool,
    Deadline,
    Done,
    Late,
    Outcome,
    Raised,
    Refused,
)
from salemdex_retrieval.engine.results import RewriteFailure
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
from salemdex_retrieval.errors import RewriteError
from salemdex_retrieval.rewriters import QueryRewriter


@dataclass(frozen=True, kw_only=True)
class Rewrites:
    """What the rewrites of one query gave: each rewriter is in exactly one of the two.

    Attributes:
        rewrites: The texts each rewriter gave, by its name: stripped, without empty
            ones or repeats, at most its `max_queries`, main text first; never empty.
        failed_rewrites: Why each rewriter that failed did, by its name.
    """

    rewrites: Mapping[str, tuple[str, ...]]
    failed_rewrites: Mapping[str, RewriteFailure]


def rewrite_each(
    queries: Sequence[str],
    *,
    rewriters: Mapping[str, QueryRewriter],
    pool: CallPool,
    deadline: Deadline,
) -> list[Rewrites]:
    """Run every rewriter on every query, all at once, and return what each query got.

    The calls for every query go to the pool together, so the wait is the slowest
    call's, not the sum of each query's. A rewriter that is late, finds no free slot,
    raises `RewriteError`, or leaves no text once its reply is normalized fails for
    that query with its code; the others are kept.

    Args:
        queries: The texts the rewriters read: the query as asked, or the decomposed
            queries.
        rewriters: The rewriters to run on each, by their registered names.
        pool: The engine's call pool, which runs them.
        deadline: When the search stops waiting for them; shared with any wait
            before this one in the same search.

    Returns:
        One `Rewrites` per query, in the order of `queries`: each rewriter's texts
        or its failure, by its name.

    Raises:
        TypeError: A rewriter returned a single `str`, something other than a
            sequence, or a text that isn't a `str`, breaking its contract.
        RuntimeError: The pool is closed: the engine was closed.
        Exception: A rewriter raised something other than `RewriteError` by the
            deadline.
    """
    calls: dict[tuple[int, str], Callable[[], object]] = {
        (position, name): partial(rewriter.rewrite, query)
        for position, query in enumerate(queries)
        for name, rewriter in rewriters.items()
    }
    try:
        outcomes = pool.run_all(calls, deadline=deadline)
    except RuntimeError as error:
        raise RuntimeError("the engine is closed: no rewrite can start") from error

    return [
        _rewrites_from(
            {name: outcomes[(position, name)] for name in rewriters},
            rewriters=rewriters,
        )
        for position in range(len(queries))
    ]


def rewriters_used(stages: Iterable[Stage]) -> set[str]:
    """Return the names of the rewriters `stages` read, a union's branches included.

    Args:
        stages: A statement's stages.

    Returns:
        Each rewriter's name once, however many steps read it.
    """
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
                    rewriters.update(rewriters_used(branch))
            case Retrieve() | Merge() | Take():
                pass
            case _:
                assert_never(stage)
    return rewriters


def _rewrites_from(
    outcomes: Mapping[str, Outcome[object]], *, rewriters: Mapping[str, QueryRewriter]
) -> Rewrites:
    """Return what one query's rewrites gave, from each rewriter's call outcome.

    Raises:
        TypeError: A rewriter returned something breaking its contract (see
            `_normalized_texts`).
        Exception: A rewriter raised something other than `RewriteError`.
    """
    rewrites: dict[str, tuple[str, ...]] = {}
    failed_rewrites: dict[str, RewriteFailure] = {}
    for name, rewriter in rewriters.items():
        done_or_failure = _done_or_failure(outcomes[name])
        if not isinstance(done_or_failure, Done):
            failed_rewrites[name] = done_or_failure
            continue
        texts = _normalized_texts(
            done_or_failure.value, rewriter=name, max_queries=rewriter.max_queries
        )
        if texts:
            rewrites[name] = texts
        else:
            failed_rewrites[name] = "error"
    return Rewrites(
        rewrites=MappingProxyType(rewrites),
        failed_rewrites=MappingProxyType(failed_rewrites),
    )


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
