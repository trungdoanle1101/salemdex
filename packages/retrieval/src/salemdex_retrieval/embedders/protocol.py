"""The interfaces every embedder adapter implements.

An embedder turns texts into numbers. The app supplies it as an adapter, a client for a
hosted model or a wrapper around a local one, speaking plain data only, so it never
needs to know the schema. The app gives an index one embedder per vector
(`embedders={KbChunks.dense: bge}`); the index pairs each vector with its embedder in a
binding, and checks every row through that vector (`Dense.value`, `Sparse.value`).

Two kinds exist: dense embedders (`DenseEmbedder`) and sparse ones (`SparseEmbedder`).
Others become further protocols when a vector needs them, each with its binding in
`index/_embedders.py`.
"""

from collections.abc import Mapping, Sequence
from typing import Protocol


class DenseEmbedder(Protocol):
    """A model turning texts into dense rows of numbers, one row per text.

    The app implements it, for a hosted model or a local one. It speaks plain data
    only: the index pairs it with its vector and checks every row there, so an adapter
    needn't check sizes or values itself.

    Queries and passages go through separate methods because many models encode them
    differently (e.g. a `query: ` or `passage: ` prefix). Both must use the same model,
    so queries and passages are compared in one space. Both take batches, because a
    round trip to a hosted model costs more than the work.

    Nothing here names the model. The app chooses it, records which one filled an
    index, and checks that the two agree.
    """

    def embed_queries(self, texts: Sequence[str]) -> Sequence[Sequence[float]]:
        """Return one row of numbers per query in `texts`, in the same order.

        Args:
            texts: The queries, as asked.

        Returns:
            One row per text, each as long as the model's output.
        """
        ...

    def embed_passages(self, texts: Sequence[str]) -> Sequence[Sequence[float]]:
        """Return one row of numbers per passage in `texts`, in the same order.

        Args:
            texts: The passages: each chunk's `embedded_text`.

        Returns:
            One row per text, each as long as the model's output.
        """
        ...


class SparseEmbedder(Protocol):
    """A model turning texts into weights for a few ids out of many, one mapping a text.

    The app implements it: a learned model (SPLADE, bge-m3's lexical weights) or a
    counter such as BM25. An id stands for a dimension of the embedder's own space, a
    token of its vocabulary or a word's hash; turning terms into ids is the embedder's
    job, so the framework never owns a vocabulary. It speaks plain data only: the index
    pairs it with its vector and checks every mapping there, so an adapter needn't
    check ids or weights itself.

    Queries and passages go through separate methods because the two sides often
    differ: BM25 weighs a passage by its term counts and length but a query only by
    its terms, and some models run only on passages. Both take batches.

    The vector's `modifier` must suit the embedder, and nothing checks it: an embedder
    giving BM25's term-frequency part needs `"idf"`, or its weights lack IDF; a learned
    model needs `"none"`, or its weights are scaled twice. As with the model itself, the
    app chooses the pairing and records it.
    """

    def embed_queries(self, texts: Sequence[str]) -> Sequence[Mapping[int, float]]:
        """Return one mapping of id to weight per query in `texts`, in order.

        Args:
            texts: The queries, as asked.

        Returns:
            One mapping per text, holding only the ids that weigh something; an id
            left out weighs nothing.
        """
        ...

    def embed_passages(self, texts: Sequence[str]) -> Sequence[Mapping[int, float]]:
        """Return one mapping of id to weight per passage in `texts`, in order.

        Args:
            texts: The passages: each chunk's `embedded_text`.

        Returns:
            One mapping per text, in the same space of ids as the queries'; an id
            left out weighs nothing.
        """
        ...
