"""An index paired with the embedders that fill its vectors, for writing and searching.

Writing and searching must embed each vector with the same model: a passage embedded by
one and a query by another give scores that mean nothing, and no error says so. So the
pairing is given once, here, and both sides read it: the indexing code puts chunks
without embedding them, and the engine embeds queries through the same pairs.
"""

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
from salemdex_retrieval.filters import Filter
from salemdex_retrieval.index.protocol import Index
from salemdex_retrieval.schema import Schema, describe_mismatch
from salemdex_retrieval.vectors import Dense, Sparse, Vector, VectorQuery

# Any text does: the probe checks the shape of what comes back, not its meaning
_PROBE = "probing message"


class EmbeddingIndex:
    """An index with one embedder for each of its vectors, checked when built.

    Chunks go in without vectors: each is embedded by its vectors' embedders on the
    way in. Built once per process, by the indexing code and the search side alike,
    so both embed each vector with the same model.

    Example:
        chunk_index = EmbeddingIndex(
            index=QdrantIndex.open(schema=KbChunks, client=client, collection="chunks"),
            embedders={KbChunks.dense: bge_m3},
        )
        chunk_index.replace(where=KbChunks.document_id.eq(document_id), with_=chunks)
        searchable = SearchableIndex(index=chunk_index)  # the engine's side
    """

    def __init__(
        self,
        *,
        index: Index,
        embedders: Mapping[Vector, DenseEmbedder | SparseEmbedder],
    ) -> None:
        """Pair each of the index's vectors with its embedder, and probe each pair.

        The probe embeds a short text once as a query and once as a passage, so an
        embedder given to the wrong vector, of the wrong size or failing to run stops
        the process at startup instead of failing its first write or search.

        Args:
            index: The index to write to and search, with its schema.
            embedders: The embedder for each of the schema's vectors, keyed by the
                vector itself (`KbChunks.dense`), never by its name: a same-named
                vector of another schema is refused.

        Raises:
            SchemaMismatchError: `embedders` lacks a vector of the schema, or holds
                one the schema doesn't declare; one error names every such vector.
            TypeError: A vector is neither dense nor sparse.
            Exception: The probe failed: whatever the embedder or the vector's check
                raised (most often a `ValueError` for the wrong size), with a note
                naming the vector.
        """
        problems = describe_mismatch(
            list(embedders), schema=index.schema, kind="vector"
        )
        if problems:
            raise SchemaMismatchError(
                f"embedders don't match {index.schema.__name__}: {'; '.join(problems)}"
            )
        self._bindings: Final = {
            vector: _binding(vector, embedder) for vector, embedder in embedders.items()
        }
        for binding in self._bindings.values():
            _probe(binding)

        self._index: Final = index

    @property
    def schema(self) -> type[Schema]:
        """The schema of the index: its fields and vectors."""
        return self._index.schema

    @property
    def index(self) -> Index:
        """The index itself, which stores and searches chunks already embedded."""
        return self._index

    def put(self, chunks: Iterable[Chunk]) -> None:
        """Embed `chunks` and store them, overwriting any stored chunk with the same id.

        Args:
            chunks: The chunks to store, without vectors.

        Raises:
            SchemaMismatchError: A chunk's fields don't fit the schema; checked before
                any chunk is embedded.
            ValueError: An embedder returned a row that doesn't fit its vector, or
                the wrong number of rows.
            TypeError: An embedder returned something that isn't a number or a weight.
        """
        self._index.put(self._embedded(chunks))

    def replace(self, *, where: Filter, with_: Iterable[Chunk]) -> None:
        """Embed `with_`, then remove the chunks `where` matches and store `with_`.

        Embedding comes first, so a failing embedder leaves the stored chunks as they
        were.

        Args:
            where: The chunks to remove, e.g. one version of a document.
            with_: The chunks to store in their place, without vectors.

        Raises:
            SchemaMismatchError: A chunk's fields, or a field in `where`, don't fit
                the schema.
            ValueError: An embedder returned a row that doesn't fit its vector, or
                the wrong number of rows.
            TypeError: An embedder returned something that isn't a number or a weight.
        """
        self._index.replace(where=where, with_=self._embedded(with_))

    def delete(self, *, where: Filter) -> None:
        """Remove the stored chunks that `where` matches; see `Index.delete`."""
        self._index.delete(where=where)

    def find(self, *, where: Filter) -> list[Chunk]:
        """Return the stored chunks that `where` matches; see `Index.find`."""
        return self._index.find(where=where)

    def embed_query(self, query: str, *, vector: Vector) -> VectorQuery:
        """Return the query searching `vector` for `query`, embedded by its embedder.

        Args:
            query: The text to search for.
            vector: The schema vector to search, e.g. `KbChunks.dense`.

        Raises:
            ValueError: `vector` isn't one of the schema's vectors; or the embedder
                returned other than one row, or a row that doesn't fit the vector.
            TypeError: The embedder returned something that isn't a number or a
                weight.
        """
        binding = self._bindings.get(vector)
        if binding is None:
            raise ValueError(f"vector {vector.name!r} isn't in {self.schema.__name__}")
        return embed_query(query, binding=binding)

    def _embedded(self, chunks: Iterable[Chunk]) -> list[EmbeddedChunk]:
        """Return `chunks` with their vector values, each checked to fit first.

        Raises:
            SchemaMismatchError: A chunk's fields don't fit the schema.
            ValueError: An embedder's rows don't fit its vector.
            TypeError: An embedder returned something that isn't a number or a weight.
        """
        chunk_list = list(chunks)
        # Before embedding: a wrong chunk would otherwise be refused only after the
        # whole batch went through the models
        for chunk in chunk_list:
            chunk.check_fits(self.schema)
        return embed_chunks(chunk_list, bindings=list(self._bindings.values()))


def _binding(vector: Vector, embedder: DenseEmbedder | SparseEmbedder) -> VectorBinding:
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
