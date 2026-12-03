"""What a search produces: passages with the trail of how each was ranked, and
stretches, the same chunks arranged for reading.

While a statement runs, the engine moves candidates from stage to stage, and each
stage that ranks a candidate adds an entry to its trail, never changing an earlier
one. A candidate that passes the final gate becomes a passage. `PreparedStatement.
execute` returns the passages in a `SearchResult`, beside the `Stretch`es their window
chunks are arranged into (`engine.stretches`).

A trail holds scan names, ranks and scores, never text, so it can always be logged,
and it answers "why is this passage here?" stage by stage.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from typing import Literal

from salemdex_retrieval.checks import check_non_negative_int, check_positive_int
from salemdex_retrieval.chunks import Chunk

# Every kind of trail entry. A closed union, like `Stage`: a `match` over it ends in
# `assert_never`, so mypy points at every place that hasn't learned a new kind.
type TrailEntry = Found | Fused | Reranked

# A candidate's entries, in the order they were added. A merged candidate has one
# `Found` for each scan that found it, then a `Fused`.
type Trail = tuple[TrailEntry, ...]


@dataclass(frozen=True, kw_only=True)
class Passage:
    """A chunk a search returns, with its window chunks and how it was ranked.

    Only the engine builds passages, from the candidates that passed the final
    gate. Python can't stop other code from building one, but a passage built
    elsewhere has skipped that gate.

    Attributes:
        chunk: The chunk found and ranked, the one to cite; its text is the source's
            own words.
        window_chunks: The chunks around `chunk` that the statement's `Window` asks
            for, in its order, with `chunk` among them exactly once; only `chunk`
            when the statement has no window. A chunk the search may not show leaves
            a gap.
        trail: Every entry the stages added, in order; at least one.
    """

    chunk: Chunk
    window_chunks: tuple[Chunk, ...]
    trail: Trail

    def __post_init__(self) -> None:
        """Check the window's chunks and the trail.

        Raises:
            ValueError: `window_chunks` holds a chunk twice or doesn't hold the
                passage's own chunk, or the trail is empty.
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

        The reranker's score if there was one, else the fusion's, else its scan's:
        comparable only with the other passages of the same search.
        """
        return self.trail[-1].score

    @classmethod
    def from_candidate(
        cls, candidate: Candidate, *, window_chunks: Iterable[Chunk]
    ) -> Passage:
        """Return a passage holding the candidate's chunk, trail and window chunks.

        It converts, it doesn't check the gate: call it only for a candidate that
        passed it.

        Args:
            candidate: A candidate that passed the final gate.
            window_chunks: The chunks around the candidate's chunk, in order, that
                chunk among them.

        Returns:
            The passage, with the candidate's chunk and trail unchanged.

        Raises:
            ValueError: `window_chunks` holds a chunk twice or doesn't hold the
                candidate's chunk.
        """
        return cls(
            chunk=candidate.chunk,
            window_chunks=tuple(window_chunks),
            trail=candidate.trail,
        )


@dataclass(frozen=True, kw_only=True)
class SearchResult:
    """The passages a search returns, and the same chunks arranged for reading.

    Only the engine builds one, when a statement runs: it arranges the stretches from
    the passages with the statement's own `Window`, so the two views always agree.

    Attributes:
        passages: One per chunk ranked, best first; at most the run's `limit`. Read
            them to cite, score or explain what was found.
        stretches: The passages' window chunks arranged for reading, each chunk once;
            each passage's chunk sits in exactly one stretch. Without a window, one
            stretch per passage, in rank order. How they're arranged:
            `engine.stretches.arrange_stretches`.
        rewrites: The text each rewriter the statement names gave, by its name,
            including one only a rerank read. The trail names a rewrite; its text is
            only here. It is built from the asker's query and may quote it, so log
            the names, not the texts.
        multi_rewrites: The texts each multi-query rewriter the statement names
            gave, by its name, in the order the trail's positions count. Logged like
            `rewrites`: the names, not the texts.
        failed_rewrites: Why each rewriter of either kind that failed did, by its
            name: `"late"`, `"refused"` or `"error"` (`RewriteFailure`). None of them
            is in `rewrites` or `multi_rewrites`: the chains searching with their
            texts found nothing. Safe to log: names and codes, never text.
    """

    passages: tuple[Passage, ...]
    stretches: tuple[Stretch, ...]
    rewrites: Mapping[str, str]
    multi_rewrites: Mapping[str, tuple[str, ...]]
    failed_rewrites: Mapping[str, RewriteFailure]


@dataclass(frozen=True, kw_only=True)
class Stretch:
    """A run of chunks to read in order, with the passages whose chunks sit in it.

    Only `arrange_stretches` builds stretches, for a `SearchResult`.

    Attributes:
        chunks: Consecutive chunks of one partition, in the window's `order_by`
            order, each once.
        passages: The passages whose chunks are among `chunks`, best first; at least
            one. Their chunks are what was ranked, to mark or cite; the others are
            context.
    """

    chunks: tuple[Chunk, ...]
    passages: tuple[Passage, ...]

    def __post_init__(self) -> None:
        """Check the stretch holds chunks and passages.

        Raises:
            ValueError: `chunks` or `passages` is empty.
        """
        if not self.chunks:
            raise ValueError("a stretch needs at least one chunk")
        if not self.passages:
            raise ValueError("a stretch needs at least one passage")


@dataclass(frozen=True, kw_only=True)
class Candidate:
    """A chunk being ranked while a statement runs, with its trail so far.

    Each stage that ranks it adds an entry with `followed_by`; the engine turns the
    candidates that pass the final gate into passages with `Passage.from_candidate`.

    Attributes:
        chunk: The chunk found.
        trail: The entries so far, in order; at least one.
    """

    chunk: Chunk
    trail: Trail

    def __post_init__(self) -> None:
        """Check the trail.

        Raises:
            ValueError: The trail is empty.
        """
        if not self.trail:
            raise ValueError("a passage needs at least one trail entry")

    @property
    def score(self) -> float:
        """The score from the last stage that ranked the candidate.

        The next stage starts from it: a rerank scores the best candidates by it.
        """
        return self.trail[-1].score

    def followed_by(self, entry: TrailEntry) -> Candidate:
        """Return this candidate with `entry` added to the end of its trail.

        Args:
            entry: What the latest stage made of the candidate.

        Returns:
            A new candidate; this one is unchanged.
        """
        return replace(self, trail=(*self.trail, entry))


@dataclass(frozen=True, kw_only=True)
class _TrailEntry:
    """What every trail entry holds: a candidate's place and score in one ranking.

    Private, so that signatures name the closed union `TrailEntry` instead. A
    subclass that defines `__post_init__` must call `super().__post_init__()`, or it
    skips the rank check.

    Attributes:
        rank: The candidate's place in the ranking, from 1.
        score: The candidate's score in that ranking; comparable only within it.
    """

    rank: int
    score: float

    def __post_init__(self) -> None:
        """Check the rank.

        Raises:
            ValueError: `rank` isn't a positive `int`.
        """
        check_positive_int(self.rank, name="rank")


type QueryLabel = AsAsked | Rewritten | MultiRewritten


@dataclass(frozen=True, kw_only=True)
class Found(_TrailEntry):
    """A scan found the candidate: its place and score in that scan's list.

    Attributes:
        scan: The scan's name, as given to `scan`.
        query: Which text the scan searched with: the query as asked, a rewrite of
            it by the rewriter's name, or one of a multi-query rewriter's texts by
            its name and position. Never the text itself, so a trail can be logged.
        rank: Its place in the scan's list.
        score: The index's score for the query, e.g. cosine similarity.
    """

    scan: str
    query: QueryLabel


@dataclass(frozen=True)
class AsAsked:
    """The query as the person asked it, unchanged."""


@dataclass(frozen=True, kw_only=True)
class Rewritten:
    """A rewrite of the query, named by the rewriter that gave it.

    Attributes:
        rewriter: The name the rewriter is registered under, e.g. "hyde".
    """

    rewriter: str


@dataclass(frozen=True, kw_only=True)
class MultiRewritten:
    """One of the texts a multi-query rewriter gave, by its name and place.

    Attributes:
        rewriter: The name the rewriter is registered under, e.g. "rewordings".
        position: The text's place among the rewriter's texts, counted from 0:
            `SearchResult.multi_rewrites[rewriter][position]` is the text.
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
    """A merge fused the scans' lists: the candidate's place and score in the result.

    Attributes:
        rank: Its place in the fused list.
        score: The fusion's score, e.g. RRF's `Σ 1 / (k + rank)`.
    """


@dataclass(frozen=True, kw_only=True)
class Reranked(_TrailEntry):
    """A reranker scored the candidate against the query.

    Attributes:
        rank: Its place among the candidates reranked.
        score: The reranker's score.
        query: Which text the reranker judged against: the query as asked, or a
            rewrite of it, by the rewriter's name. What was read, not what the
            statement named: a rerank whose rewrite failed read the query as asked.
            Never the text itself, so a trail can be logged.
    """

    query: AsAsked | Rewritten
