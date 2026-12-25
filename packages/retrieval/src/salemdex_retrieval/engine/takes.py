"""Turning the best candidates into passages, with their neighbours."""

from __future__ import annotations

from salemdex_retrieval.chunks import Chunk
from salemdex_retrieval.engine.gates import valid_ids
from salemdex_retrieval.engine.passages import arrange_passages
from salemdex_retrieval.engine.results import Candidate, Passage, RetrievedChunk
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
) -> tuple[Passage, ...]:
    """Return the best candidates that may be shown, as passages.

    Args:
        candidates: The candidates, best first.
        where: Which chunks may be found, applied to the neighbours too.
        window: Which neighbours to add around each chunk; None for none.
        index: The index to read the neighbours from.
        validity: The app's check of which chunks may be shown.
        limit: The most candidates to keep; None for all of them.

    Returns:
        The passages, best first. There may be fewer than the candidates kept, since
        chunks near each other share a passage.
    """
    kept_ids = valid_ids(
        [candidate.chunk for candidate in candidates], validity=validity
    )
    kept = [c for c in candidates if c.chunk.id in kept_ids][:limit]

    neighbors: list[Chunk] = []
    # Nothing kept needs no read, and an empty or_() is refused
    if window is not None and kept:
        neighbors = _find_neighbors(
            [candidate.chunk for candidate in kept],
            window=window,
            where=where,
            index=index,
            validity=validity,
        )

    return arrange_passages(
        [RetrievedChunk.from_candidate(candidate) for candidate in kept],
        neighbors=neighbors,
        window=window,
    )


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
    # The kept chunks passed the gate already: asking again could drop one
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
