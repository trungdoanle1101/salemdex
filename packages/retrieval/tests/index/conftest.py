"""Fixtures shared by the index tests: the backends every contract test runs against.

Qdrant always runs in the client's in-memory mode, and against a server too when
KB_TEST_QDRANT_URL is set (e.g. http://localhost:6333 after
`docker compose -f docker/docker-compose.yml up -d qdrant`).
"""

import os
import uuid
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from types import MappingProxyType
from typing import Protocol

import pytest
from qdrant_client import QdrantClient

from salemdex_retrieval.embedders import DenseEmbedder, SparseEmbedder
from salemdex_retrieval.filters import FilterParser
from salemdex_retrieval.index import Index, InMemoryIndex
from salemdex_retrieval.index.qdrant import QdrantIndex
from salemdex_retrieval.schema import Schema
from salemdex_retrieval.vectors import Vector

type Embedders = Mapping[Vector, DenseEmbedder | SparseEmbedder]


class OpenIndex(Protocol):
    """Opens an empty index of `schema` on one backend, as each backend's builder does."""

    def __call__(
        self,
        schema: type[Schema],
        *,
        embedders: Embedders,
        lookups: Mapping[str, FilterParser] = MappingProxyType({}),
    ) -> Index: ...


QDRANT_URL = os.environ.get("KB_TEST_QDRANT_URL")

# A server on a slow disk can take over 5 seconds, the client's default, to create a
# payload index; a timeout then fails whichever test happened to be waiting.
QDRANT_TIMEOUT_SECONDS = 30


def pytest_configure(config: pytest.Config) -> None:
    """Silence the local client's warning that payload indexes do nothing there.

    `QdrantIndex.open` creates them on every backend; only the server uses them.
    """
    config.addinivalue_line(
        "filterwarnings",
        "ignore:Payload indexes have no effect in the local Qdrant:UserWarning",
    )


# One entry per backend.
BACKENDS = [
    pytest.param("in-memory", id="in-memory"),
    pytest.param("qdrant-local", id="qdrant-local"),
    pytest.param(
        "qdrant-server",
        id="qdrant-server",
        marks=pytest.mark.skipif(
            QDRANT_URL is None, reason="KB_TEST_QDRANT_URL is not set"
        ),
    ),
]


@pytest.fixture(params=BACKENDS)
def new_index(request: pytest.FixtureRequest) -> Iterator[OpenIndex]:
    """Return a function opening an empty index of a schema, once per backend."""
    match request.param:
        case "in-memory":
            yield _open_in_memory
        case "qdrant-local":
            with _opening_qdrant_indexes(QdrantClient(":memory:")) as open_index:
                yield open_index
        case "qdrant-server":
            server = QdrantClient(url=QDRANT_URL, timeout=QDRANT_TIMEOUT_SECONDS)
            with _opening_qdrant_indexes(server) as open_index:
                yield open_index
        case other:
            raise ValueError(f"unknown backend {other!r}")


def _open_in_memory(
    schema: type[Schema],
    *,
    embedders: Embedders,
    lookups: Mapping[str, FilterParser] = MappingProxyType({}),
) -> Index:
    """Return an empty in-memory index of `schema`."""
    return InMemoryIndex(schema=schema, embedders=embedders, lookups=lookups)


@contextmanager
def _opening_qdrant_indexes(client: QdrantClient) -> Iterator[OpenIndex]:
    """Yield a function opening Qdrant indexes, each in a new collection.

    The collections are dropped and the client closed afterwards, so tests sharing a
    server never see each other's chunks.
    """
    collections: list[str] = []

    def open_index(
        schema: type[Schema],
        *,
        embedders: Embedders,
        lookups: Mapping[str, FilterParser] = MappingProxyType({}),
    ) -> Index:
        collection = f"test_{uuid.uuid4().hex}"
        collections.append(collection)
        return QdrantIndex.open(
            schema=schema,
            client=client,
            collection=collection,
            embedders=embedders,
            lookups=lookups,
        )

    try:
        yield open_index
    finally:
        for collection in collections:
            client.delete_collection(collection)
        client.close()
