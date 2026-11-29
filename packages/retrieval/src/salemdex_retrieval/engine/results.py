"""What a search produces: passages with the trail of how each was ranked, and
stretches, the same chunks arranged for reading.

While a statement runs, the engine moves candidates from stage to stage, and each
stage that ranks a candidate adds an entry to its trail, never changing an earlier
one. A candidate that passes the final gate becomes a passage. `PreparedStatement.
execute` returns the passages in a `SearchResult`, which arranges their windows into
`Stretch`es when asked.

A trail holds scan names, ranks and scores, never text, so it can always be logged,
and it answers "why is this passage here?" stage by stage.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, replace
from functools import cached_property

from salemdex_retrieval.checks import check_positive_int
from salemdex_retrieval.chunks import Chunk
from salemdex_retrieval.engine.stages import Window

# Every kind of trail entry. A closed union, like `Stage`: a `match` over it ends in
# `assert_never`, so mypy points at every place that hasn't learned a new kind.
type TrailEntry = Found | Fused | Reranked

# A candidate's entries, in the order they were added. A merged candidate has one
# `Found` for each scan that found it, then a `Fused`.
type Trail = tuple[TrailEntry, ...]


@dataclass(frozen=True, kw_only=True)
class Passage:
    """A chunk a search returns, with its window and the trail of how it was ranked.

    Only the engine builds passages, from the candidates that passed the final
    gate. Python can't stop other code from building one, but a passage built
    elsewhere has skipped that gate.

    Attributes:
        chunk: The chunk found and ranked, the one to cite; its text is the source's
            own words.
        window: The chunks around `chunk` that the statement's `Window` asks for, in
            its order, with `chunk` among them exactly once; only `chunk` when the
            statement has no window. A chunk the search may not show leaves a gap.
        trail: Every entry the stages added, in order; at least one.
    """

    chunk: Chunk
    window: tuple[Chunk, ...]
    trail: Trail

    def __post_init__(self) -> None:
        """Check the window and the trail.

        Raises:
            ValueError: The window holds a chunk twice or doesn't hold the passage's
                own chunk, or the trail is empty.
        """
        ids = [chunk.id for chunk in self.window]
        if len(ids) != len(set(ids)):
            raise ValueError("a window must hold each chunk only once")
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
        cls, candidate: Candidate, *, window: Iterable[Chunk]
    ) -> Passage:
        """Return a passage holding the candidate's chunk and trail, and its window.

        It converts, it doesn't check the gate: call it only for a candidate that
        passed it.

        Args:
            candidate: A candidate that passed the final gate.
            window: The chunks around the candidate's chunk, in order, that chunk
                among them.

        Returns:
            The passage, with the candidate's chunk and trail unchanged.

        Raises:
            ValueError: The window holds a chunk twice or doesn't hold the candidate's
                chunk.
        """
        return cls(chunk=candidate.chunk, window=tuple(window), trail=candidate.trail)


@dataclass(frozen=True, kw_only=True)
class SearchResult:
    """The passages a search returns, and the same chunks arranged for reading.

    Only the engine builds one, when a statement runs. It holds the passages and the
    window they were taken with, and derives the stretches from both, so the two
    views always agree.

    Attributes:
        passages: One per chunk ranked, best first; at most the run's `limit`. Read
            them to cite, score or explain what was found.
        window: The `Window` the passages were taken with; `None` when the statement
            has none.
    """

    passages: tuple[Passage, ...]
    window: Window | None

    @cached_property
    def stretches(self) -> tuple[Stretch, ...]:
        """The passages' windows arranged for reading, each chunk once.

        Within a partition (the window's `partition_by` values), windows that overlap
        or touch form one stretch, in `order_by` order. A missing value, a chunk never
        read or hidden from the asker, starts a new stretch, so a reader can show the
        break; chunks left beyond such a break with no passage of their own are
        dropped. A partition's stretches come together, in `order_by` order, and
        partitions come in the order of their best passage, since models read the
        start of their context best. Without a window, each passage is its own
        stretch, in rank order. Arranged when first read, then kept.
        """
        return _arrange(self.passages, window=self.window)


@dataclass(frozen=True, kw_only=True)
class Stretch:
    """A run of chunks to read in order, with the passages whose chunks sit in it.

    Only `SearchResult.stretches` builds stretches.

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
        rank: Its place in the scan's list.
        score: The index's score for the question, e.g. cosine similarity.
    """

    scan: str


@dataclass(frozen=True, kw_only=True)
class Fused(_TrailEntry):
    """A merge fused the scans' lists: the candidate's place and score in the result.

    Attributes:
        rank: Its place in the fused list.
        score: The fusion's score, e.g. RRF's `Σ 1 / (k + rank)`.
    """


@dataclass(frozen=True, kw_only=True)
class Reranked(_TrailEntry):
    """A reranker scored the candidate against the question.

    Attributes:
        rank: Its place among the candidates reranked.
        score: The reranker's score.
    """


def _arrange(
    passages: Iterable[Passage], *, window: Window | None
) -> tuple[Stretch, ...]:
    """Return `passages` arranged into stretches (see `SearchResult.stretches`)."""
    # No window names a partition or an order, so nothing can merge
    if window is None:
        return tuple(
            Stretch(chunks=passage.window, passages=(passage,)) for passage in passages
        )

    # Passages come best first and dicts keep their first-seen order, so partitions
    # come in the order of their best passage
    groups: dict[tuple[object, ...], list[Passage]] = defaultdict(list)
    for passage in passages:
        groups[window.partition_of(passage.chunk)].append(passage)

    stretches: list[Stretch] = []
    for group in groups.values():
        for run in _runs_of(group, window=window):
            chunk_ids = {chunk.id for chunk in run}
            in_run = tuple(
                passage for passage in group if passage.chunk.id in chunk_ids
            )
            # A hidden chunk can cut a window in two: the far side is context for
            # nothing shown
            if not in_run:
                continue
            stretches.append(Stretch(chunks=run, passages=in_run))

    return tuple(stretches)


def _runs_of(group: Iterable[Passage], *, window: Window) -> list[tuple[Chunk, ...]]:
    """Return the chunks of `group`'s windows, each once, cut where `order_by` skips."""
    # Overlapping windows hold the same chunks: this is where repeated text goes
    by_id = {chunk.id: chunk for passage in group for chunk in passage.window}
    if not by_id:
        return []

    chunks = sorted(by_id.values(), key=window.order_of)
    runs: list[tuple[Chunk, ...]] = []
    run = [chunks[0]]
    for chunk in chunks[1:]:
        previous = run[-1]
        if chunk[window.order_by] > previous[window.order_by] + 1:
            runs.append(tuple(run))
            run = [chunk]
        else:
            run.append(chunk)
    runs.append(tuple(run))
    return runs
