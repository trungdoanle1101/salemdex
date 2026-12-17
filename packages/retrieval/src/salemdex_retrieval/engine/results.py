"""What a search produces: passages with the trail of how each was ranked, and
stretches, the same chunks arranged for reading.

While a statement runs, the engine moves candidates from stage to stage, and each
stage that ranks a candidate adds an entry to its trail, never changing an earlier
one. A candidate that passes the final gate becomes a passage. A `SearchResult` holds
one search's passages, beside the `Stretch`es their window chunks are arranged into
(`engine.stretches`). `PreparedStatement.execute` returns an `ExecutionResult`, which
holds the result of each search that ran.

A trail holds scan names, ranks and scores, never text, so it can always be logged,
and it answers "why is this passage here?" stage by stage.

A fanned-out statement (`fan_out`) returns a `DecomposedSearchResult` instead: one
`SearchResult` per decomposed query, grouped, never merged.
"""

from __future__ import annotations

import uuid
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from typing import Literal

from salemdex_retrieval.checks import check_non_negative_int, check_positive_int
from salemdex_retrieval.chunks import Chunk
from salemdex_retrieval.engine.stages import Stage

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
class StageTiming:
    """How long one stage of a search took, and the union branch it ran in.

    Safe to log: a stage holds settings and registered names, never the query or a
    chunk's text.

    Attributes:
        stage: The stage, as the statement holds it. Never a `Union`, whose time is
            its branches' stages', nor a `WithSingleQuery` or `WithMultiQuery`, whose
            rewriter ran before the stages.
        branch: Where the stage ran: the position of its branch in each union around
            it, the outermost first. `()` outside any union, `(1,)` in a union's
            second branch, `(0, 1)` in the second branch of a union that is itself in
            the first branch of another.
        seconds: How long it took, waiting included.
    """

    stage: Stage
    branch: tuple[int, ...]
    seconds: float


@dataclass(frozen=True, kw_only=True)
class ExecutionResult:
    """What executing a statement returns: the result of each search that ran.

    Only the engine builds one. A plain statement runs one search.

    Attributes:
        searches: One per search, in the order they ran; never empty. A search that
            found nothing is here too, without passages.

    Raises:
        ValueError: `searches` is empty.
    """

    searches: tuple[SearchResult, ...]

    def __post_init__(self) -> None:
        if not self.searches:
            raise ValueError("searches must not be empty")

    @property
    def passages(self) -> tuple[Passage, ...]:
        """Every search's passages, in the order of `searches`, each chunk once.

        A chunk several searches found is the passage of the first; the others' are on
        their own results. For one search, these are its passages, best first. For
        several, they aren't one ranking: each search scored against its own query, so
        sorting them by score would mean nothing. The run's `limit` applies to each
        search, so together they may hold more.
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
    """The passages one search found, and the same chunks arranged for reading.

    Only the engine builds one, when a statement runs: it arranges the stretches from
    the passages with the statement's own `Window`, so the two views always agree.

    Attributes:
        query: The text the search ran for, stripped of whitespace at either end: the
            query as asked, or one of a decomposer's texts. It is the asker's question
            or built from it, so don't log it. This result's `repr` shows it, so don't
            log that either.
        passages: One per chunk ranked, best first; at most the run's `limit`. Read
            them to cite, score or explain what was found.
        stretches: The passages' window chunks arranged for reading, each chunk once;
            each passage's chunk sits in exactly one stretch. Without a window, one
            stretch per passage, in rank order. How they're arranged:
            `engine.stretches.arrange_stretches`.
        rewrites: The texts each rewriter the statement names gave, by its name,
            main text first, as the engine kept them: stripped, without empty ones
            or repeats, at most its `max_queries`. Includes a rewriter only a rerank
            read. The trail names a text by its rewriter and position
            (`Rewritten`); the text itself is only here. It is built from the
            asker's query and may quote it, so log the names, not the texts.
        failed_rewrites: Why each rewriter that failed did, by its name: `"late"`,
            `"refused"` or `"error"` (`RewriteFailure`). None of them is in
            `rewrites`: the chains searching with their texts found nothing. Safe
            to log: names and codes, never text.
        stage_timings: How long each stage took, in the order they ran, the final
            `Take` last. The time spent waiting for rewriters isn't included. Left
            out when results are compared: the same search never takes exactly the
            same time twice.
    """

    query: str
    passages: tuple[Passage, ...]
    stretches: tuple[Stretch, ...]
    rewrites: Mapping[str, tuple[str, ...]]
    failed_rewrites: Mapping[str, RewriteFailure]
    stage_timings: tuple[StageTiming, ...] = field(compare=False)


@dataclass(frozen=True, kw_only=True)
class DecomposedQuery:
    """One query a fanned-out search ran, and what its statement returned.

    Attributes:
        query: The text the statement ran for: one of the decomposer's texts, or the
            query as asked when the decomposition failed. Built from the asker's
            query and may quote it, so log positions, not texts.
        result: The statement's result for it; its trail labels name this query as
            `Decomposed(rewriter, position)`, or `AsAsked` after a failure.
    """

    query: str
    result: SearchResult


@dataclass(frozen=True, kw_only=True)
class DecomposedSearchResult:
    """What a fanned-out search returns: one result per decomposed query, grouped.

    Only the engine builds one, when a `DecomposedStatement` runs. Results are never
    merged: a passage two decomposed queries found is in both.

    Attributes:
        decomposed_queries: One per query the statement ran for, in the decomposer's
            order (main text first); never empty. A single one is either a question
            that didn't split or a failed decomposition: `decomposition_failure`
            tells them apart.
        decomposition_failure: Why the decomposer failed (`"late"`, `"refused"` or
            `"error"`), the statement then running once on the query as asked; None
            when it gave at least one text. The wrapped statement's own rewrite
            failures are on each result's `failed_rewrites`.
    """

    decomposed_queries: tuple[DecomposedQuery, ...]
    decomposition_failure: RewriteFailure | None

    def __post_init__(self) -> None:
        """Check that it holds at least one decomposed query, and one after a failure.

        Raises:
            ValueError: `decomposed_queries` is empty, or holds more than one while
                `decomposition_failure` is set.
        """
        if not self.decomposed_queries:
            raise ValueError("decomposed_queries must not be empty")
        if self.decomposition_failure is not None and len(self.decomposed_queries) != 1:
            raise ValueError(
                "a failed decomposition runs one query, the query as asked; "
                f"got {len(self.decomposed_queries)}"
            )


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


@dataclass(frozen=True, kw_only=True)
class Found(_TrailEntry):
    """A scan found the candidate: its place and score in that scan's list.

    Attributes:
        scan: The scan's name, as given to `scan`.
        query: Which text the scan searched with: the query as asked, a decomposed
            query, or one of a rewriter's texts, each by name and position (see
            `QueryLabel`). Never the text itself, so a trail can be logged.
        rank: Its place in the scan's list.
        score: The index's score for the query, e.g. cosine similarity.
    """

    scan: str
    query: QueryLabel


@dataclass(frozen=True)
class AsAsked:
    """The query as the person asked it, unchanged."""


# The one `AsAsked`, `Rewritten.original`'s default: every `AsAsked` is equal, so
# sharing one instance changes nothing
AS_ASKED = AsAsked()


@dataclass(frozen=True, kw_only=True)
class Rewritten:
    """One of the texts a rewriter gave, named by the rewriter and its place.

    Attributes:
        rewriter: The name the rewriter is registered under, e.g. "hyde".
        position: The text's place among the rewriter's texts, counted from 0:
            `SearchResult.rewrites[rewriter][position]` is the text, in the result
            of the run it was found in. 0 is the main text, the one
            `with_single_query` and a rerank read.
        original: The query the rewriter read: the query as asked, or, under
            `fan_out`, the decomposed query whose run it belongs to. So two
            decomposed queries' rewrites by one rewriter never share a label.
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
    """One of the queries a fan-out's decomposer split the query into.

    Attributes:
        rewriter: The decomposer's registered name, the statement's
            `query_decomposed_by`.
        position: The query's place among the decomposer's texts, counted from 0:
            `DecomposedSearchResult.decomposed_queries[position]` holds it and its
            result.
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
        query: Which text the reranker judged against: the run's query (as asked,
            or a decomposed query under `fan_out`), or a rewriter's main text, at
            position 0. What was read, not what the statement named: a rerank whose
            rewrite failed read the run's query. Never the text itself, so a trail
            can be logged.
    """

    query: QueryLabel
