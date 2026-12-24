"""The interfaces of dense and sparse embedders."""

from collections.abc import Mapping, Sequence
from typing import Protocol


class DenseEmbedder(Protocol):
    """Turns texts into rows of numbers, one row per text.

    Queries and passages have separate methods because many models treat them
    differently. Both must use the same model.
    """

    def embed_queries(self, texts: Sequence[str]) -> Sequence[Sequence[float]]:
        """Return one row of numbers for each query, in the same order.

        Args:
            texts: The queries.

        Returns:
            One row per text, all of the same length.
        """
        ...

    def embed_passages(self, texts: Sequence[str]) -> Sequence[Sequence[float]]:
        """Return one row of numbers for each passage, in the same order.

        Args:
            texts: The passages.

        Returns:
            One row per text, all of the same length.
        """
        ...


class SparseEmbedder(Protocol):
    """Turns texts into weights for a few ids each, one mapping per text.

    An id stands for a term, such as a token of the model's vocabulary. Queries and
    passages have separate methods because many models treat them differently. Both must
    use the same ids.

    The vector's `modifier` must suit the embedder, and nothing checks it. Use `"idf"`
    when the weights don't count how rare a term is, as with BM25, and `"none"` when
    they do, as with a learned model.
    """

    def embed_queries(self, texts: Sequence[str]) -> Sequence[Mapping[int, float]]:
        """Return the weights of each query by id, in the same order.

        Args:
            texts: The queries.

        Returns:
            One mapping per text. An id that isn't in it weighs nothing.
        """
        ...

    def embed_passages(self, texts: Sequence[str]) -> Sequence[Mapping[int, float]]:
        """Return the weights of each passage by id, in the same order.

        Args:
            texts: The passages.

        Returns:
            One mapping per text. An id that isn't in it weighs nothing.
        """
        ...
