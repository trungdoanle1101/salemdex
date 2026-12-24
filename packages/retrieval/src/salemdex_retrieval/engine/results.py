"""What a search returns: the passages it found and how each was ranked.

Each passage has a trail: one entry for each stage that ranked it. A trail holds names,
ranks and scores, never text, so it's safe to log.
"""

from __future__ import annotations

import uuid
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from typing import Literal

from salemdex_retrieval.checks import check_non_negative_int, check_positive_int
from salemdex_retrieval.chunks import Chunk
from salemdex_retrieval.engine.stages import Stage
from salemdex_retrieval.engine.statements import Statement

# Every kind of trail entry. A closed union, like `Stage`: a `match` over it ends in
# `assert_never`, so mypy points at every place that hasn't learned a new kind.
type TrailEntry = Found | Fused | Reranked

# A candidate's entries, in the order they were added. A merged candidate has one
# `Found` for each scan that found it, then a `Fused`.
type Trail = tuple[TrailEntry, ...]

# Which text a scan searched with or a reranker judged against, named, never quoted.
# Absolute, never relative to a fan-out's group: a trail read on its own says which
# text it was.
type QueryLabel = AsAsked | Decomposed | Rewritten

# The query a run starts from, which a rewriter reads: the query as asked, or one of
# a fan-out's decomposed queries. Never a rewrite: rewriters don't chain.
type OriginalQuery = AsAsked | Decomposed


@dataclass(frozen=True, kw_only=True)
class Passage:
    """A chunk a search found, with the chunks around it and how it was ranked.

    Attributes:
        chunk: The chunk that was found and ranked. This is the one to cite.
        window_chunks: The chunks to read around `chunk`, in reading order, including
            `chunk` itself. Only `chunk` if the statement has no window. A chunk that
            may not be shown is left out.
        trail: One entry for each stage that ranked the passage, in order; never empty.
    """

    chunk: Chunk
    window_chunks: tuple[Chunk, ...]
    trail: Trail

    def __post_init__(self) -> None:
        """Check the window and the trail.

        Raises:
            ValueError: `window_chunks` holds a chunk twice or doesn't hold `chunk`, or
                `trail` is empty.
        """
        ids = [chunk.id for chunk in self.window_chunks]
        if len(ids) != len(set(ids)):
            raise ValueError("a passage's window must hold each chunk only once")
        if self.chunk.id not in ids:
            raise ValueError("a passage's window must hold its own chunk")
        if not self.trail:
            raise ValueError("a passage needs at least one trail entry")

    @property
    def score(self) -> float:
        """The score from the last stage that ranked the passage.

        It can only be compared with other passages of the same search.
        """
        return self.trail[-1].score

    @classmethod
    def from_candidate(
        cls, candidate: Candidate, *, window_chunks: Iterable[Chunk]
    ) -> Passage:
        """Return a candidate as a passage.

        It doesn't check that the candidate may be shown: do that first.

        Args:
            candidate: The candidate, already checked.
            window_chunks: The chunks to read around it, in order, including its own.

        Returns:
            The passage, with the candidate's chunk and trail.

        Raises:
            ValueError: `window_chunks` holds a chunk twice or doesn't hold the
                candidate's.
        """
        return cls(
            chunk=candidate.chunk,
            window_chunks=tuple(window_chunks),
            trail=candidate.trail,
        )


@dataclass(frozen=True, kw_only=True)
class StageTiming:
    """How long one stage of a search took. Safe to log.

    Unions and rewrites have no timing of their own.

    Attributes:
        stage: The stage.
        branch: Which union branch the stage ran in, by position, the outermost union
            first. `()` outside any union and `(1,)` in a union's second branch.
            `(0, 1)` is the second branch of a union inside another's first branch.
        seconds: How long it took, waiting included.
    """

    stage: Stage
    branch: tuple[int, ...]
    seconds: float


@dataclass(frozen=True, kw_only=True)
class ExecutionResult:
    """What running a statement returns.

    Attributes:
        searches: The result of each search that ran, in order, including those that
            found nothing; never empty. A plain statement runs one. When the query was
            split, they're grouped by part.
        failed_decompositions: Why the query couldn't be split, by the rewriter's name:
            `"late"`, `"refused"` or `"error"`. The query as asked was searched instead.
            Empty if nothing failed. Safe to log.

    Raises:
        ValueError: `searches` is empty.
    """

    searches: tuple[SearchResult, ...]
    failed_decompositions: Mapping[str, RewriteFailure]

    def __post_init__(self) -> None:
        if not self.searches:
            raise ValueError("searches must not be empty")

    @property
    def passages(self) -> tuple[Passage, ...]:
        """The passages of every search, in the order of `searches`, each chunk once.

        A chunk found by several searches comes from the first. The passages of one
        search are best first, but several searches don't form one ranking: their scores
        can't be compared. There may be more passages than the statement's limit, which
        applies to each search.
        """
        seen_ids: set[uuid.UUID] = set()
        passages: list[Passage] = []
        for search in self.searches:
            for passage in search.passages:
                if passage.chunk.id in seen_ids:
                    continue
                seen_ids.add(passage.chunk.id)
                passages.append(passage)
        return tuple(passages)


@dataclass(frozen=True, kw_only=True)
class SearchResult:
    """What one search found.

    Attributes:
        query: The text the search ran for: the query as asked, or one part of it. Don't
            log it, nor this result's `repr`, which shows it.
        statement: The plain statement that ran. Compare it with your own to know which
            one found these passages: `result.statement == named`.
        passages: The passages, best first. Read them to cite or explain what was found.
        stretches: The same chunks and those around them, arranged for reading, each
            chunk once.
        rewrites: The texts used from each rewriter, by its name. They may quote the
            query, so log the names only.
        failed_rewrites: Why each rewriter that failed did, by its name: `"late"`,
            `"refused"` or `"error"`. Safe to log.
        stage_timings: How long each stage took, in the order they ran, without the wait
            for rewrites. Ignored when results are compared.
    """

    query: str
    statement: Statement
    passages: tuple[Passage, ...]
    stretches: tuple[Stretch, ...]
    rewrites: Mapping[str, tuple[str, ...]]
    failed_rewrites: Mapping[str, RewriteFailure]
    stage_timings: tuple[StageTiming, ...] = field(compare=False)


@dataclass(frozen=True, kw_only=True)
class Stretch:
    """Consecutive chunks to read in order.

    Attributes:
        chunks: The chunks, in reading order, each once; never empty.
        passages: The passages whose own chunk is among `chunks`, best first; never
            empty. The other chunks are there for context.
    """

    chunks: tuple[Chunk, ...]
    passages: tuple[Passage, ...]

    def __post_init__(self) -> None:
        """Check the stretch.

        Raises:
            ValueError: `chunks` or `passages` is empty.
        """
        if not self.chunks:
            raise ValueError("a stretch needs at least one chunk")
        if not self.passages:
            raise ValueError("a stretch needs at least one passage")


@dataclass(frozen=True, kw_only=True)
class Candidate:
    """A chunk being ranked while a statement runs.

    Attributes:
        chunk: The chunk found.
        trail: One entry for each stage that has ranked it so far, in order; never
            empty.
    """

    chunk: Chunk
    trail: Trail

    def __post_init__(self) -> None:
        """Check the trail.

        Raises:
            ValueError: `trail` is empty.
        """
        if not self.trail:
            raise ValueError("a passage needs at least one trail entry")

    @property
    def score(self) -> float:
        """The score from the last stage that ranked the candidate."""
        return self.trail[-1].score

    def followed_by(self, entry: TrailEntry) -> Candidate:
        """Return a copy of this candidate with `entry` added to its trail.

        Args:
            entry: The rank and score the latest stage gave it.

        Returns:
            A new candidate; this one is unchanged.
        """
        return replace(self, trail=(*self.trail, entry))


@dataclass(frozen=True, kw_only=True)
class _TrailEntry:
    """A candidate's place and score in one ranking.

    A subclass with its own `__post_init__` must call `super().__post_init__()`.

    Attributes:
        rank: Its place, from 1.
        score: Its score, which can only be compared within the same ranking.
    """

    rank: int
    score: float

    def __post_init__(self) -> None:
        """Check the rank.

        Raises:
            ValueError: `rank` isn't a positive `int`.
        """
        check_positive_int(self.rank, name="rank")


@dataclass(frozen=True, kw_only=True)
class Found(_TrailEntry):
    """A scan found the candidate.

    Attributes:
        scan: The scan's name.
        query: Which text the scan searched with.
        rank: Its place in the scan's list.
        score: The score the index gave it, e.g. cosine similarity.
    """

    scan: str
    query: QueryLabel


@dataclass(frozen=True)
class AsAsked:
    """The query as the person asked it."""


# The one `AsAsked`, `Rewritten.original`'s default: every `AsAsked` is equal, so
# sharing one instance changes nothing
AS_ASKED = AsAsked()


@dataclass(frozen=True, kw_only=True)
class Rewritten:
    """One of the texts a rewriter gave.

    Attributes:
        rewriter: The name the rewriter is registered under, e.g. "hyde".
        position: The text's place among the rewriter's texts, from 0.
        original: What the rewriter rewrote: the query as asked, or one part of it.
    """

    rewriter: str
    position: int
    original: OriginalQuery = AS_ASKED

    def __post_init__(self) -> None:
        """Check the position.

        Raises:
            ValueError: `position` isn't an `int` of at least 0.
        """
        check_non_negative_int(self.position, name="position")


@dataclass(frozen=True, kw_only=True)
class Decomposed:
    """One of the parts a rewriter split the query into.

    Attributes:
        rewriter: The name the rewriter is registered under.
        position: The part's place among the rewriter's texts, from 0.
    """

    rewriter: str
    position: int

    def __post_init__(self) -> None:
        """Check the position.

        Raises:
            ValueError: `position` isn't an `int` of at least 0.
        """
        check_non_negative_int(self.position, name="position")


# Why a rewrite failed, each pointing at a different fix: "late", past the engine's
# deadline (a slow model); "refused", no free rewrite thread (too few, or too much
# load); "error", the rewriter raised `RewriteError` (no usable output). Codes only, so
# they can always be logged.
type RewriteFailure = Literal["late", "refused", "error"]


@dataclass(frozen=True, kw_only=True)
class Fused(_TrailEntry):
    """Several lists were merged into one.

    Attributes:
        rank: Its place in the merged list.
        score: The score the merge gave it, e.g. RRF's `Σ 1 / (k + rank)`.
    """


@dataclass(frozen=True, kw_only=True)
class Reranked(_TrailEntry):
    """A reranker scored the candidate.

    Attributes:
        rank: Its place among the candidates reranked.
        score: The reranker's score.
        query: Which text the candidate was compared with. If the statement named a
            rewriter that failed, this is the text used instead.
    """

    query: QueryLabel
