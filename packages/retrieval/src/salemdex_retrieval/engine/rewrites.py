"""Running rewriters, and turning what each returns into usable texts or a failure."""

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
    """What the rewriters gave for one query. Each is in one of the two mappings.

    Attributes:
        rewrites: The texts of each rewriter that succeeded, by its name, best first:
            stripped, without empty ones or repeats, and never none at all.
        failed_rewrites: Why each of the others failed, by its name.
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
    """Run every rewriter on every query, all at the same time.

    Each rewriter's texts are stripped, empty ones and repeats are dropped, and the
    first `max_queries` are kept. A rewriter fails if it's late, finds no free slot,
    raises `RewriteError` or leaves no text.

    Args:
        queries: The texts to rewrite.
        rewriters: The rewriters, by name.
        pool: The pool to run them in.
        deadline: When to stop waiting for them.

    Returns:
        What the rewriters gave for each query, in the order of `queries`.

    Raises:
        TypeError: A rewriter returned something other than a sequence of `str`.
        RuntimeError: The pool is closed.
        Exception: Any error a rewriter raises other than `RewriteError`.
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
    """Return the names of the rewriters that `stages` use, in union branches too.

    Args:
        stages: A statement's stages.

    Returns:
        Each name once.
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
    """Return what the rewriters gave for one query, from what became of each call.

    Raises:
        TypeError: A rewriter returned something other than a sequence of `str`.
        Exception: Any error a rewriter raised other than `RewriteError`.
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
    """Return the call if it finished, or why it failed.

    Raises:
        Exception: Any error the rewriter raised other than `RewriteError`.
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
    """Return the usable texts in what a rewriter returned, at most `max_queries`.

    Raises:
        TypeError: `value` isn't a sequence of `str`.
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
