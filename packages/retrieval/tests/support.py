"""Embedders for tests that need exact vectors: each known text gets a set row.

Indexes embed every chunk and every query themselves, so a test can't hand them
vectors. These adapters give it back that control: a chunk or query whose text is in
the mapping gets that row, and any other text (the probe an index runs when it's built,
or chunks a test doesn't rank) gets the default. It's also the shape of the adapter an
app writes for vectors computed elsewhere.
"""

from collections.abc import Mapping, Sequence
from typing import Final


class DenseRowsByText:
    """A dense embedder giving each text in `rows` its row, and any other `default`.

    Queries and passages are embedded alike.
    """

    def __init__(
        self,
        rows: Mapping[str, Sequence[float]] | None = None,
        *,
        default: Sequence[float],
    ) -> None:
        self._rows: Final = dict(rows or {})
        self._default: Final = list(default)

    def embed_queries(self, texts: Sequence[str]) -> list[list[float]]:
        """Return each text's row, the default for a text not in the mapping."""
        return [list(self._rows.get(text, self._default)) for text in texts]

    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
        """Return each text's row, as `embed_queries` does."""
        return self.embed_queries(texts)


class SparseWeightsByText:
    """A sparse embedder giving each text in `weights` its weights, and any other none.

    Queries and passages are embedded alike. A text without weights is a valid sparse
    value: it shares no id with anything, so it's never a hit.
    """

    def __init__(
        self, weights: Mapping[str, Mapping[int, float]] | None = None
    ) -> None:
        self._weights: Final = {text: dict(w) for text, w in (weights or {}).items()}

    def embed_queries(self, texts: Sequence[str]) -> list[dict[int, float]]:
        """Return each text's weights, none for a text not in the mapping."""
        return [dict(self._weights.get(text, {})) for text in texts]

    def embed_passages(self, texts: Sequence[str]) -> list[dict[int, float]]:
        """Return each text's weights, as `embed_queries` does."""
        return self.embed_queries(texts)
