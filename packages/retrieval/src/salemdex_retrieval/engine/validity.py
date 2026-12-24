"""Deciding which chunks may be shown now.

This can depend on facts outside the index, such as whether a document is still active.
The app supplies the check, which reads its own data.
"""

import uuid
from collections.abc import Sequence
from collections.abc import Set as AbstractSet
from typing import Protocol

from salemdex_retrieval.chunks import Chunk


class Validity(Protocol):
    """A check of which chunks may be shown now.

    It doesn't depend on who is asking. Limit what each person may see with the filter
    given to each search.
    """

    def valid_ids(self, chunks: Sequence[Chunk]) -> AbstractSet[uuid.UUID]:
        """Return the ids of the chunks that may be shown now.

        Args:
            chunks: The chunks to check, all together, so one database query can answer.

        Returns:
            The ids of the chunks to keep. Any chunk whose id is missing is not shown.
        """
        ...


class AlwaysValid:
    """A check that keeps every chunk, for an app with nothing to check."""

    def valid_ids(self, chunks: Sequence[Chunk]) -> set[uuid.UUID]:
        """Return the id of every chunk.

        Args:
            chunks: The chunks to check.

        Returns:
            The ids of all of them.
        """
        return {chunk.id for chunk in chunks}

    def __repr__(self) -> str:
        return f"{type(self).__name__}()"
