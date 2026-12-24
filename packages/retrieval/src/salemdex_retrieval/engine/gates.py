"""Checking which of the chunks found may be shown."""

import uuid
from collections.abc import Sequence
from collections.abc import Set as AbstractSet

from salemdex_retrieval.chunks import Chunk
from salemdex_retrieval.engine.validity import Validity


def valid_ids(chunks: Sequence[Chunk], *, validity: Validity) -> AbstractSet[uuid.UUID]:
    """Return the ids of the chunks that may be shown.

    Args:
        chunks: The chunks to check. A chunk given several times is checked once.
        validity: The app's check, asked once for all of them, or not at all if there
            are none.

    Returns:
        The ids of the chunks to keep.
    """
    # One chunk found by several scans is asked about once
    unique = list({chunk.id: chunk for chunk in chunks}.values())
    if not unique:
        return frozenset()
    return validity.valid_ids(unique)
