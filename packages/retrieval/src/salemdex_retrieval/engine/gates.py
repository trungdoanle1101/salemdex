"""The engine's gates: asking the app's validity check which chunks may be served.

A gate stands where candidates enter (after each retrieve) and before `Take`, and a
window's chunks pass one too. Each gate asks once, with every chunk it checks, so an
adapter can answer with one query.
"""

import uuid
from collections.abc import Sequence
from collections.abc import Set as AbstractSet

from salemdex_retrieval.chunks import Chunk
from salemdex_retrieval.engine.validity import Validity


def valid_ids(chunks: Sequence[Chunk], *, validity: Validity) -> AbstractSet[uuid.UUID]:
    """Return the ids of `chunks` that may be served, asking once, and only if needed.

    Args:
        chunks: The chunks the gate checks; one found several times is asked once.
        validity: The app's validity check.

    Returns:
        The ids to keep; empty, without asking, when `chunks` is.
    """
    # One chunk found by several scans is asked about once
    unique = list({chunk.id: chunk for chunk in chunks}.values())
    if not unique:
        return frozenset()
    return validity.valid_ids(unique)
