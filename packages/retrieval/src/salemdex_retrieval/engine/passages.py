"""Joining retrieved chunks and their neighbours into passages."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Sequence

from salemdex_retrieval.chunks import Chunk
from salemdex_retrieval.engine.results import Passage, RetrievedChunk
from salemdex_retrieval.engine.stages import Window


def arrange_passages(
    retrieved_chunks: Sequence[RetrievedChunk],
    *,
    neighbors: Iterable[Chunk],
    window: Window | None,
) -> tuple[Passage, ...]:
    """Join retrieved chunks and their neighbours into passages, with each chunk once.

    Chunks of the same partition with consecutive `order_by` values become one passage.
    A gap in the values starts a new one. Neighbours that a gap cuts off from every
    retrieved chunk are dropped.

    Args:
        retrieved_chunks: The retrieved chunks.
        neighbors: The other chunks in their windows, in any order.
        window: The window that gave the neighbours. If None, each retrieved chunk is a
            passage of its own.

    Returns:
        The passages, best first, by the rank of their best retrieved chunk.
    """
    by_rank = sorted(retrieved_chunks, key=lambda retrieved: retrieved.rank)
    # No window names a partition or an order, so nothing can join
    if window is None:
        return tuple(
            Passage(chunks=(retrieved.chunk,), retrieved_chunks=(retrieved,))
            for retrieved in by_rank
        )

    partitions: dict[tuple[object, ...], list[Chunk]] = defaultdict(list)
    for chunk in [*(retrieved.chunk for retrieved in by_rank), *neighbors]:
        partitions[window.partition_of(chunk)].append(chunk)

    passages: list[Passage] = []
    for partition in partitions.values():
        for run in _runs_of(partition, window=window):
            run_ids = {chunk.id for chunk in run}
            retrieved_in_run = tuple(
                retrieved for retrieved in by_rank if retrieved.chunk.id in run_ids
            )
            # A hidden chunk can cut a window in two: the far side is context for
            # nothing shown
            if retrieved_in_run:
                passages.append(Passage(chunks=run, retrieved_chunks=retrieved_in_run))

    return tuple(sorted(passages, key=lambda passage: passage.retrieved_chunks[0].rank))


def _runs_of(partition: Iterable[Chunk], *, window: Window) -> list[tuple[Chunk, ...]]:
    """Return the chunks of a partition in reading order, split at every gap."""
    runs: list[list[Chunk]] = []
    for chunk in sorted(partition, key=window.order_of):
        # Chunks may share a value, so the next one is at most one further
        if runs and chunk[window.order_by] <= runs[-1][-1][window.order_by] + 1:
            runs[-1].append(chunk)
        else:
            runs.append([chunk])
    return [tuple(run) for run in runs]
