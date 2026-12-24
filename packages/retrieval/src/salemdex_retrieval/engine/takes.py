"""Turning the best candidates into passages, with the chunks around them."""

from __future__ import annotations

from collections import defaultdict

from salemdex_retrieval.chunks import Chunk
from salemdex_retrieval.engine.gates import valid_ids
from salemdex_retrieval.engine.results import Candidate, Passage
from salemdex_retrieval.engine.stages import Window
from salemdex_retrieval.engine.validity import Validity
from salemdex_retrieval.filters import Filter, and_, or_
from salemdex_retrieval.index import Index


def take(
    candidates: list[Candidate],
    *,
    where: Filter,
    window: Window | None,
    index: Index,
    validity: Validity,
    limit: int | None,
) -> list[Passage]:
    """Return the best candidates that may be shown, as passages.

    Args:
        candidates: The candidates, best first.
        where: Which chunks may be found, applied to the chunks around them too.
        window: Which chunks to return around each passage's own; None for none.
        index: The index to read those chunks from.
        validity: The app's check of which chunks may be shown.
        limit: The most passages; None for all of them.

    Returns:
        The passages, best first.
    """
    kept_ids = valid_ids(
        [candidate.chunk for candidate in candidates], validity=validity
    )
    kept = [c for c in candidates if c.chunk.id in kept_ids][:limit]
    each_window_chunks = _window_chunks(
        [candidate.chunk for candidate in kept],
        window=window,
        where=where,
        index=index,
        validity=validity,
    )

    return [
        Passage.from_candidate(candidate, window_chunks=window_chunks)
        for candidate, window_chunks in zip(kept, each_window_chunks, strict=True)
    ]


def _window_chunks(
    kept: list[Chunk],
    *,
    window: Window | None,
    where: Filter,
    index: Index,
    validity: Validity,
) -> list[tuple[Chunk, ...]]:
    """Return the window of each kept chunk, in the order of `kept`."""
    if window is None:
        return [(chunk,) for chunk in kept]

    # Nothing kept needs no read, and an empty or_() is refused
    if not kept:
        return []

    neighbors = _find_neighbors(
        kept, window=window, where=where, index=index, validity=validity
    )
    partitions: dict[tuple[object, ...], list[Chunk]] = defaultdict(list)
    for chunk in [*kept, *neighbors]:
        partitions[window.partition_of(chunk)].append(chunk)
    return [
        _window_chunks_of(chunk, partitions[window.partition_of(chunk)], window=window)
        for chunk in kept
    ]


def _find_neighbors(
    kept: list[Chunk],
    *,
    window: Window,
    where: Filter,
    index: Index,
    validity: Validity,
) -> list[Chunk]:
    """Return the chunks around those in `kept` that may be shown."""
    near_any_kept = or_(*(_near(chunk, window=window) for chunk in kept))
    # The kept chunks passed the gate already: asking again could drop one from its
    # own window
    kept_ids = {chunk.id for chunk in kept}
    found = [
        chunk
        for chunk in index.find(where=and_(where, near_any_kept))
        if chunk.id not in kept_ids
    ]
    found_valid_ids = valid_ids(found, validity=validity)
    return [chunk for chunk in found if chunk.id in found_valid_ids]


def _near(chunk: Chunk, *, window: Window) -> Filter:
    """Return a filter that matches the chunks in `chunk`'s window."""
    position = chunk[window.order_by]
    each_side = window.chunks_each_side
    same_partition = [field.eq(chunk[field]) for field in window.partition_by]
    in_range = window.order_by.in_(
        range(position - each_side, position + each_side + 1)
    )
    return and_(*same_partition, in_range)


def _window_chunks_of(
    chunk: Chunk, partition: list[Chunk], *, window: Window
) -> tuple[Chunk, ...]:
    """Return the chunks of `partition` in `chunk`'s window, in reading order."""
    position = chunk[window.order_by]
    nearby = [
        other
        for other in partition
        if abs(other[window.order_by] - position) <= window.chunks_each_side
    ]
    # Repeated positions (allowed, if unusual) fall back to ids, the same every run
    return tuple(sorted(nearby, key=window.order_of))
