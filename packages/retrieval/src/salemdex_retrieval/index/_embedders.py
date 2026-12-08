"""The pairing of an index's vectors with the embedders that fill them.

Every backend holds one, so the checks, the probe and the embedding are written once
and a backend's own code is only storage.
"""

import uuid
from collections.abc import Iterable, Mapping
from typing import Final, cast

from salemdex_retrieval.chunks import Chunk, EmbeddedChunk
from salemdex_retrieval.embedders import (
    DenseBinding,
    DenseEmbedder,
    SparseBinding,
    SparseEmbedder,
    VectorBinding,
    embed_chunks,
)
from salemdex_retrieval.embedders.protocol import embed_passages, embed_query
from salemdex_retrieval.errors import SchemaMismatchError
from salemdex_retrieval.schema import Schema, describe_mismatch
from salemdex_retrieval.vectors import Dense, Sparse, Vector, VectorQuery

# Any text does: the probe checks the shape of what comes back, not its meaning
_PROBE = "probing message"


class Embedders:
    """One embedder for each of a schema's vectors, checked and probed when built.

    Attributes:
        schema: The schema whose vectors the embedders fill.
    """

    def __init__(
        self,
        embedders: Mapping[Vector, DenseEmbedder | SparseEmbedder],
        *,
        schema: type[Schema],
    ) -> None:
        """Pair each vector with its embedder, and probe each pair once.

        The probe embeds a short fixed text once as a query and once as a passage,
        so an embedder given to the wrong vector, of the wrong size or failing to run
        stops the process when the index is built, not at its first write or search.

        Raises:
            SchemaMismatchError: `embedders` lacks a vector of `schema`, or holds one
                it doesn't declare; one error names every such vector.
            TypeError: A vector is neither dense nor sparse.
            Exception: The probe failed: whatever the embedder or the vector's check
                raised (most often a `ValueError` for the wrong size), with a note
                naming the vector.
        """
        problems = describe_mismatch(list(embedders), schema=schema, kind="vector")
        if problems:
            raise SchemaMismatchError(
                f"embedders don't match {schema.__name__}: {'; '.join(problems)}"
            )
        self._bindings: Final = {
            vector: _create_binding(vector, embedder)
            for vector, embedder in embedders.items()
        }
        for binding in self._bindings.values():
            _probe(binding)

        self.schema: Final = schema

    def embed_chunks(self, chunks: Iterable[Chunk]) -> list[EmbeddedChunk]:
        """Return `chunks` with a value for each vector, checked before any embedding.

        Raises:
            SchemaMismatchError: A chunk's fields don't fit the schema.
            ValueError: Two chunks share an id, or an embedder's rows don't fit its
                vector.
            TypeError: An embedder returned something that isn't a number or a
                weight.
        """
        chunk_list = list(chunks)
        # Before embedding: a wrong chunk would otherwise be refused only after the
        # whole batch went through the models
        seen: set[uuid.UUID] = set()
        for chunk in chunk_list:
            if chunk.id in seen:
                raise ValueError(f"duplicate chunk {chunk.id} in batch")
            chunk.check_fits(self.schema)
            seen.add(chunk.id)
        return embed_chunks(chunk_list, bindings=list(self._bindings.values()))

    def embed_query(self, query: str, *, vector: Vector) -> VectorQuery:
        """Return the query searching `vector` for `query`, embedded by its embedder.

        Raises:
            SchemaMismatchError: `vector` isn't one of the schema's vectors.
            ValueError: The embedder returned other than one row, or a row that
                doesn't fit the vector.
            TypeError: The embedder returned something that isn't a number or a
                weight.
        """
        self.schema.check_declares(vector)
        return embed_query(query, binding=self._bindings[vector])


def _create_binding(
    vector: Vector, embedder: DenseEmbedder | SparseEmbedder
) -> VectorBinding:
    """Return the binding pairing `vector` with `embedder`, unchecked until the probe.

    Raises:
        TypeError: The vector is neither dense nor sparse.
    """
    # The mapping can't tie a vector's kind to its embedder's, so mypy can't either;
    # the probe right after checks the pairing by calling the embedder
    match vector:
        case Dense():
            return DenseBinding(vector=vector, embedder=cast(DenseEmbedder, embedder))
        case Sparse():
            return SparseBinding(vector=vector, embedder=cast(SparseEmbedder, embedder))
        case _:
            raise TypeError(f"unknown vector type {type(vector).__name__}")


def _probe(binding: VectorBinding) -> None:
    """Call both of `binding`'s embedder methods once, so a mismatch fails at startup.

    Raises:
        Exception: Whatever the embedder or the vector raised, noted with the vector.
    """
    # Both sides: the worker only embeds passages and the API only queries, and an
    # embedder may fail on one side alone
    try:
        embed_query(_PROBE, binding=binding)
        embed_passages([_PROBE], binding)
    except Exception as error:
        # A note, not a new error: the type stays what the embedder raised
        error.add_note(f"while probing the embedder for vector {binding.vector.name!r}")
        raise
