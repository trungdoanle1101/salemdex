"""Arranging a search's passages for reading: their window chunks merged into
stretches.

Windows of nearby passages overlap, so reading them one after another repeats text.
`PreparedStatement.execute` arranges them once, with the `Window` it took them with,
and returns the stretches beside the passages in its `SearchResult`.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence

from salemdex_retrieval.chunks import Chunk
from salemdex_retrieval.engine.results import Passage, Stretch
from salemdex_retrieval.engine.stages import Window


def arrange_stretches(
    passages: Sequence[Passage], *, window: Window | None
) -> tuple[Stretch, ...]:
    """Return `passages`' window chunks arranged into stretches, each chunk once.

    Within a partition (the window's `partition_by` values), windows that overlap or
    touch form one stretch, in `order_by` order. A missing `order_by` value starts a
    new stretch, so a reader can show the break: a chunk outside every window, hidden
    from the asker, or a value no chunk holds. Chunks left beyond such a break with no
    passage of their own are dropped. A partition's stretches come together, in
    `order_by` order, and partitions come in the order of their best passage, since
    models read the start of their context best.

    Args:
        passages: The passages a `Take` returned, best first.
        window: The `Window` they were taken with; `None` makes each passage its own
            stretch, in rank order.

    Returns:
        The stretches, each with the passages whose chunks sit in it, best first.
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
    """Return the chunks of `group`'s windows, each once, cut where `order_by` skips."""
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
