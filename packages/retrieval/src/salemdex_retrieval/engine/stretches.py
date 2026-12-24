"""Arranging passages for reading, without repeating the chunks their windows share."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence

from salemdex_retrieval.chunks import Chunk
from salemdex_retrieval.engine.results import Passage, Stretch
from salemdex_retrieval.engine.stages import Window


def arrange_stretches(
    passages: Sequence[Passage], *, window: Window | None
) -> tuple[Stretch, ...]:
    """Join the windows of passages into stretches, with each chunk once.

    Windows of the same partition that overlap or touch become one stretch. A gap in the
    `order_by` values starts a new one. Chunks that a gap cuts off from every passage
    are dropped.

    Args:
        passages: The passages, best first.
        window: The window they were returned with. If None, each passage is a stretch
            of its own.

    Returns:
        The stretches. Those of the same partition come together, in reading order, and
        the partition of the best passage comes first.
    """
    # No window names a partition or an order, so nothing can merge
    if window is None:
        return tuple(
            Stretch(chunks=passage.window_chunks, passages=(passage,))
            for passage in passages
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


def _runs_of(group: Sequence[Passage], *, window: Window) -> list[tuple[Chunk, ...]]:
    """Return the chunks of these passages, each once, split at every gap."""
    # Overlapping windows hold the same chunks: this is where repeated text goes
    by_id = {chunk.id: chunk for passage in group for chunk in passage.window_chunks}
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
