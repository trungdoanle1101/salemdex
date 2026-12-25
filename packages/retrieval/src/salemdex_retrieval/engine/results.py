"""What a search returns: the passages it found and how each was ranked.

Each retrieved chunk has a trail: one entry for each stage that ranked it. A trail holds
names, ranks and scores, never text, so it's safe to log.
"""

from __future__ import annotations

from collections.abc import Mapping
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
    """Text that a search found: one chunk, or several in a row.

    Attributes:
        chunks: All the chunks of the text, in reading order; never empty. With a
            window, they include the neighbours of the retrieved chunks.
        retrieved_chunks: Those of `chunks` that the search retrieved, best first; never
            empty.

    Example:
        for passage in result.passages:
            print(passage.score, passage.text)
    """

    chunks: tuple[Chunk, ...]
    retrieved_chunks: tuple[RetrievedChunk, ...]

    def __post_init__(self) -> None:
        """Check the chunks.

        Raises:
            ValueError: `chunks` or `retrieved_chunks` is empty or holds a chunk twice,
                or a retrieved chunk isn't in `chunks`.
        """
        if not self.chunks:
            raise ValueError("a passage needs at least one chunk")
        if not self.retrieved_chunks:
            raise ValueError("a passage needs at least one retrieved chunk")

        ids = {chunk.id for chunk in self.chunks}
        retrieved_ids = {retrieved.chunk.id for retrieved in self.retrieved_chunks}
        if len(ids) != len(self.chunks):
            raise ValueError("a passage must hold each chunk only once")
        if len(retrieved_ids) != len(self.retrieved_chunks):
            raise ValueError("a passage must hold each retrieved chunk only once")
        if not retrieved_ids <= ids:
            raise ValueError("a passage's retrieved chunks must be among its chunks")

    @property
    def text(self) -> str:
        """The text of all the chunks, in reading order, with a blank line between."""
        return "\n\n".join(chunk.text for chunk in self.chunks)

    @property
    def score(self) -> float:
        """The score of the best retrieved chunk.

        It can only be compared with other passages of the same search.
        """
        return self.retrieved_chunks[0].score


@dataclass(frozen=True, kw_only=True)
class RetrievedChunk:
    """A chunk that a search retrieved, and how it was ranked.

    The neighbours that a window adds are not retrieved chunks.

    Attributes:
        chunk: The chunk.
        trail: One entry for each stage that ranked it, in order; never empty.
    """

    chunk: Chunk
    trail: Trail

    def __post_init__(self) -> None:
        """Check the trail.

        Raises:
            ValueError: `trail` is empty.
        """
        if not self.trail:
            raise ValueError("a retrieved chunk needs at least one trail entry")

    @property
    def score(self) -> float:
        """The score from the last stage that ranked the chunk.

        It can only be compared with other chunks of the same search.
        """
        return self.trail[-1].score

    @property
    def rank(self) -> int:
        """The chunk's place in the search's final ranking, from 1.

        Some places may be missing, since chunks that may not be shown are left out.
        """
        return self.trail[-1].rank

    @classmethod
    def from_candidate(cls, candidate: Candidate) -> RetrievedChunk:
        """Return a candidate as a retrieved chunk.

        It doesn't check that the candidate may be shown: do that first.

        Args:
            candidate: The candidate, already checked.

        Returns:
            The retrieved chunk, with the candidate's chunk and trail.
        """
        return cls(chunk=candidate.chunk, trail=candidate.trail)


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
        """The passages of every search, in the order of `searches`.

        A passage is left out when another one holds all its chunks; of two with the
        same chunks, the first is kept. Passages that only partly overlap are both kept,
        so a chunk can appear twice.

        The passages of one search are best first, but several searches don't form one
        ranking: their scores can't be compared. There may be more passages than the
        statement's limit, which applies to each search.
        """
        passages = [passage for search in self.searches for passage in search.passages]
        ids = [frozenset(chunk.id for chunk in passage.chunks) for passage in passages]
        return tuple(
            passage
            for position, passage in enumerate(passages)
            if not any(
                # `<` is a proper subset: `other` holds these chunks and more
                ids[position] < other
                or (ids[position] == other and other_position < position)
                for other_position, other in enumerate(ids)
            )
        )


@dataclass(frozen=True, kw_only=True)
class SearchResult:
    """What one search found.

    Attributes:
        query: The text the search ran for: the query as asked, or one part of it. Don't
            log it, nor this result's `repr`, which shows it.
        statement: The plain statement that ran. Compare it with your own to know which
            one found these passages: `result.statement == named`.
        passages: The passages, best first, each chunk once.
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
    rewrites: Mapping[str, tuple[str, ...]]
    failed_rewrites: Mapping[str, RewriteFailure]
    stage_timings: tuple[StageTiming, ...] = field(compare=False)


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
            raise ValueError("a candidate needs at least one trail entry")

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
