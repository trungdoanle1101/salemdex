"""What `QdrantIndex.open` creates and what it refuses to open.

The checks on vectors and stored points run on both Qdrant backends. The payload index
tests need a server (KB_TEST_QDRANT_URL): the local client keeps no payload indexes.
"""

import re
import uuid
from collections.abc import Iterator
from typing import Any

import pytest
from qdrant_client import QdrantClient, models

from salemdex_retrieval.chunks import Chunk
from salemdex_retrieval.errors import SchemaMismatchError
from salemdex_retrieval.index.qdrant import QdrantIndex
from salemdex_retrieval.index.qdrant.payload import encode_payload
from salemdex_retrieval.schema import Many, One, Schema
from salemdex_retrieval.vectors import Dense, Sparse
from tests.support import DenseRowsByText, SparseWeightsByText

from .conftest import QDRANT_TIMEOUT_SECONDS, QDRANT_URL


class Docs(Schema):
    document_id = One(uuid.UUID, indexed=True)
    version = One(int)
    groups = Many(uuid.UUID, indexed=True)
    dense = Dense(size=2, distance="cosine")


# The vectors a collection of Docs is created with.
DOCS_VECTORS = {"dense": models.VectorParams(size=2, distance=models.Distance.COSINE)}


class Hybrid(Schema):
    position = One(int)
    dense = Dense(size=2, distance="cosine")
    counted = Sparse(modifier="idf")
    learned = Sparse(modifier="none")


# Every chunk of these tests is embedded from this text; any other text gets the
# default row, or no weights.
TEXT = "Article 1. Scope"


def open_hybrid(client: QdrantClient, collection: str) -> QdrantIndex:
    return QdrantIndex.open(
        schema=Hybrid,
        client=client,
        collection=collection,
        embedders={
            Hybrid.dense: DenseRowsByText(default=(1.0, 0.0)),
            Hybrid.counted: SparseWeightsByText({TEXT: {3: 1.0}}),
            Hybrid.learned: SparseWeightsByText({TEXT: {7: 0.5}}),
        },
    )


DOCUMENT = uuid.UUID("00000000-0000-0000-0000-000000000001")
HR = uuid.UUID("00000000-0000-0000-0000-00000000000a")

needs_server = pytest.mark.skipif(
    QDRANT_URL is None, reason="KB_TEST_QDRANT_URL is not set"
)


@pytest.fixture(
    params=[
        pytest.param("local", id="qdrant-local"),
        pytest.param("server", id="qdrant-server", marks=needs_server),
    ]
)
def client(request: pytest.FixtureRequest) -> Iterator[QdrantClient]:
    """Return a client of each Qdrant backend."""
    opened = (
        QdrantClient(":memory:")
        if request.param == "local"
        else QdrantClient(url=QDRANT_URL, timeout=QDRANT_TIMEOUT_SECONDS)
    )
    yield opened
    opened.close()


@pytest.fixture
def server_client() -> Iterator[QdrantClient]:
    """Return a client of the Qdrant server; the test is skipped without one."""
    if QDRANT_URL is None:
        pytest.skip("KB_TEST_QDRANT_URL is not set")
    opened = QdrantClient(url=QDRANT_URL, timeout=QDRANT_TIMEOUT_SECONDS)
    yield opened
    opened.close()


@pytest.fixture
def collection(client: QdrantClient) -> Iterator[str]:
    """Return a new collection name, dropped after the test."""
    yield from _dropped_afterwards(client)


@pytest.fixture
def server_collection(server_client: QdrantClient) -> Iterator[str]:
    """Return a new collection name on the server, dropped after the test."""
    yield from _dropped_afterwards(server_client)


def _dropped_afterwards(client: QdrantClient) -> Iterator[str]:
    name = f"test_{uuid.uuid4().hex}"
    yield name
    client.delete_collection(name)


def open_docs(client: QdrantClient, collection: str) -> QdrantIndex:
    return QdrantIndex.open(
        schema=Docs,
        client=client,
        collection=collection,
        embedders={Docs.dense: DenseRowsByText(default=(1.0, 0.0))},
    )


def chunk(*, groups: list[uuid.UUID]) -> Chunk:
    return Chunk(
        id=uuid.uuid4(),
        text=TEXT,
        field_values=[
            Docs.document_id.value(DOCUMENT),
            Docs.version.value(2),
            Docs.groups.value(groups),
        ],
    )


def dense_params(
    *, size: int = 2, distance: models.Distance = models.Distance.COSINE
) -> models.VectorParams:
    """Return Qdrant settings for a dense vector, by default those of Docs.dense."""
    return models.VectorParams(size=size, distance=distance)


def store_raw(client: QdrantClient, collection: str, payload: dict[str, Any]) -> None:
    """Write a point straight to Qdrant, bypassing the index's checks."""
    client.upsert(
        collection,
        points=[models.PointStruct(id=str(uuid.uuid4()), payload=payload, vector={})],
        wait=True,
    )


def payload_with_written_fields(entries: list[str]) -> dict[str, Any]:
    payload = encode_payload(chunk(groups=[HR]))
    payload["written_fields"] = entries
    return payload


EXPECTED_ENTRIES = ["document_id:uuid:one", "groups:uuid:many", "version:int:one"]


# Opening a healthy collection


def test_opening_a_missing_collection_creates_it(
    client: QdrantClient, collection: str
) -> None:
    open_docs(client, collection)

    assert client.collection_exists(collection)


def test_points_written_by_the_index_open_again(
    client: QdrantClient, collection: str
) -> None:
    open_docs(client, collection).put([chunk(groups=[HR]), chunk(groups=[])])

    open_docs(client, collection)


def test_a_many_with_no_values_does_not_count_as_missing(
    client: QdrantClient, collection: str
) -> None:
    # Qdrant can't tell [] from a missing list; written_fields can.
    open_docs(client, collection).put([chunk(groups=[])])

    open_docs(client, collection)


def test_opening_a_missing_collection_creates_the_schemas_vectors(
    client: QdrantClient, collection: str
) -> None:
    open_docs(client, collection)

    params = client.get_collection(collection).config.params
    assert params.vectors == DOCS_VECTORS
    assert not params.sparse_vectors


def test_opening_a_missing_collection_creates_each_sparse_vector_with_its_modifier(
    client: QdrantClient, collection: str
) -> None:
    open_hybrid(client, collection)

    params = client.get_collection(collection).config.params
    assert params.vectors == DOCS_VECTORS
    sparse = params.sparse_vectors or {}
    assert {name: settings.modifier for name, settings in sparse.items()} == {
        "counted": models.Modifier.IDF,
        "learned": models.Modifier.NONE,
    }


def test_sparse_values_written_by_the_index_open_again(
    client: QdrantClient, collection: str
) -> None:
    index = open_hybrid(client, collection)
    index.put(
        [Chunk(id=uuid.uuid4(), text=TEXT, field_values=[Hybrid.position.value(0)])]
    )

    open_hybrid(client, collection)


def test_an_embedder_that_does_not_fit_creates_no_collection(
    client: QdrantClient, collection: str
) -> None:
    # The embedders are checked first: a wrong one in the settings must not leave an
    # empty collection behind
    with pytest.raises(ValueError, match="size"):
        QdrantIndex.open(
            schema=Docs,
            client=client,
            collection=collection,
            embedders={Docs.dense: DenseRowsByText(default=(1.0, 0.0, 0.0))},
        )

    assert not client.collection_exists(collection)


def test_a_sparse_vector_made_without_a_modifier_opens_as_none(
    client: QdrantClient, collection: str
) -> None:
    client.create_collection(
        collection,
        vectors_config=DOCS_VECTORS,
        sparse_vectors_config={
            "counted": models.SparseVectorParams(modifier=models.Modifier.IDF),
            "learned": models.SparseVectorParams(),
        },
    )

    open_hybrid(client, collection)


# Refusing vectors that don't match the schema


def test_a_vector_of_another_size_refuses_to_open(
    client: QdrantClient, collection: str
) -> None:
    client.create_collection(collection, vectors_config={"dense": dense_params(size=3)})

    with pytest.raises(
        SchemaMismatchError,
        match=re.escape(
            "dense: schema has size 2, distance Cosine, one row; "
            "collection has size 3, distance Cosine, one row"
        ),
    ):
        open_docs(client, collection)


def test_a_vector_with_another_distance_refuses_to_open(
    client: QdrantClient, collection: str
) -> None:
    client.create_collection(
        collection, vectors_config={"dense": dense_params(distance=models.Distance.DOT)}
    )

    with pytest.raises(
        SchemaMismatchError, match="collection has size 2, distance Dot"
    ):
        open_docs(client, collection)


def test_a_multi_vector_refuses_to_open_where_the_schema_has_one_row(
    client: QdrantClient, collection: str
) -> None:
    multi = dense_params().model_copy(
        update={
            "multivector_config": models.MultiVectorConfig(
                comparator=models.MultiVectorComparator.MAX_SIM
            )
        }
    )
    client.create_collection(collection, vectors_config={"dense": multi})

    with pytest.raises(SchemaMismatchError, match=re.escape("many rows (max_sim)")):
        open_docs(client, collection)


def test_a_collection_made_before_vectors_refuses_to_open(
    client: QdrantClient, collection: str
) -> None:
    client.create_collection(collection, vectors_config={})

    with pytest.raises(
        SchemaMismatchError,
        match="dense: the schema declares it; the collection lacks it",
    ):
        open_docs(client, collection)


def test_a_vector_the_schema_does_not_declare_refuses_to_open(
    client: QdrantClient, collection: str
) -> None:
    client.create_collection(
        collection, vectors_config={**DOCS_VECTORS, "title": dense_params()}
    )

    with pytest.raises(
        SchemaMismatchError,
        match="title: the collection has it; the schema doesn't declare it",
    ):
        open_docs(client, collection)


def test_a_sparse_vector_the_schema_does_not_declare_refuses_to_open(
    client: QdrantClient, collection: str
) -> None:
    client.create_collection(
        collection,
        vectors_config=DOCS_VECTORS,
        sparse_vectors_config={"keywords": models.SparseVectorParams()},
    )

    with pytest.raises(
        SchemaMismatchError,
        match="keywords: the collection has it; the schema doesn't declare it",
    ):
        open_docs(client, collection)


def test_a_sparse_vector_with_another_modifier_refuses_to_open(
    client: QdrantClient, collection: str
) -> None:
    client.create_collection(
        collection,
        vectors_config=DOCS_VECTORS,
        sparse_vectors_config={
            "counted": models.SparseVectorParams(modifier=models.Modifier.NONE),
            "learned": models.SparseVectorParams(modifier=models.Modifier.NONE),
        },
    )

    with pytest.raises(
        SchemaMismatchError,
        match=re.escape(
            "counted: schema has modifier idf; collection has modifier none"
        ),
    ):
        open_hybrid(client, collection)


def test_a_sparse_vector_the_collection_lacks_refuses_to_open(
    client: QdrantClient, collection: str
) -> None:
    client.create_collection(
        collection,
        vectors_config=DOCS_VECTORS,
        sparse_vectors_config={
            "counted": models.SparseVectorParams(modifier=models.Modifier.IDF)
        },
    )

    with pytest.raises(
        SchemaMismatchError,
        match="learned: the schema declares it; the collection lacks it",
    ):
        open_hybrid(client, collection)


def test_a_collection_with_one_unnamed_vector_refuses_to_open(
    client: QdrantClient, collection: str
) -> None:
    client.create_collection(collection, vectors_config=dense_params())

    with pytest.raises(
        SchemaMismatchError,
        match=re.escape("holds one unnamed vector, but schema Docs declares named "),
    ):
        open_docs(client, collection)


def test_every_vector_problem_is_listed_in_one_error_naming_the_fix(
    client: QdrantClient, collection: str
) -> None:
    client.create_collection(
        collection,
        vectors_config={"dense": dense_params(size=3), "title": dense_params()},
    )

    with pytest.raises(SchemaMismatchError) as raised:
        open_docs(client, collection)

    header, *problems = str(raised.value).splitlines()
    assert collection in header
    assert "schema Docs" in header
    assert "re-index into a new collection" in header
    assert [problem.split(":")[0] for problem in problems] == ["dense", "title"]


# Refusing points that don't fit the schema


def test_points_lacking_a_field_refuse_to_open_counting_them(
    client: QdrantClient, collection: str
) -> None:
    open_docs(client, collection)
    for _ in range(2):
        store_raw(
            client,
            collection,
            payload_with_written_fields(["document_id:uuid:one", "groups:uuid:many"]),
        )

    with pytest.raises(SchemaMismatchError, match="version:int:one: 2 points lack it"):
        open_docs(client, collection)


def test_a_point_with_no_written_fields_lacks_every_field(
    client: QdrantClient, collection: str
) -> None:
    open_docs(client, collection)
    store_raw(client, collection, {"text": "Article 1. Scope"})

    with pytest.raises(SchemaMismatchError) as raised:
        open_docs(client, collection)

    for entry in EXPECTED_ENTRIES:
        assert f"{entry}: 1 points lack it" in str(raised.value)


def test_a_field_written_with_another_type_is_reported_as_missing_and_extra(
    client: QdrantClient, collection: str
) -> None:
    open_docs(client, collection)
    store_raw(
        client,
        collection,
        payload_with_written_fields(
            ["document_id:uuid:one", "groups:uuid:many", "version:str:one"]
        ),
    )

    with pytest.raises(SchemaMismatchError) as raised:
        open_docs(client, collection)

    assert "version:int:one: 1 points lack it" in str(raised.value)
    assert "version:str:one: 1 points have it" in str(raised.value)


def test_the_error_names_the_collection_and_the_schema(
    client: QdrantClient, collection: str
) -> None:
    open_docs(client, collection)
    store_raw(client, collection, {"text": "Article 1. Scope"})

    with pytest.raises(SchemaMismatchError, match=f"{collection}.*Docs"):
        open_docs(client, collection)


def test_too_many_unknown_entries_refuse_to_open_without_listing_them(
    client: QdrantClient, collection: str
) -> None:
    open_docs(client, collection)
    unknown = [f"field_{n}:str:one" for n in range(100)]
    store_raw(
        client, collection, payload_with_written_fields(EXPECTED_ENTRIES + unknown)
    )

    with pytest.raises(SchemaMismatchError, match="over 100 written_fields entries"):
        open_docs(client, collection)


# Payload indexes (server only)


def test_opening_creates_an_index_for_each_indexed_field_and_written_fields(
    server_client: QdrantClient, server_collection: str
) -> None:
    open_docs(server_client, server_collection)

    assert _index_types(server_client, server_collection) == {
        "field_values.document_id": models.PayloadSchemaType.UUID,
        "field_values.groups": models.PayloadSchemaType.UUID,
        "written_fields": models.PayloadSchemaType.KEYWORD,
    }


def test_a_collection_refused_for_its_vectors_gets_no_payload_index(
    server_client: QdrantClient, server_collection: str
) -> None:
    server_client.create_collection(server_collection, vectors_config={})

    with pytest.raises(SchemaMismatchError):
        open_docs(server_client, server_collection)

    assert _index_types(server_client, server_collection) == {}


def test_opening_again_keeps_the_indexes(
    server_client: QdrantClient, server_collection: str
) -> None:
    open_docs(server_client, server_collection)
    first = _index_types(server_client, server_collection)

    open_docs(server_client, server_collection)

    assert _index_types(server_client, server_collection) == first


def test_an_index_of_the_wrong_type_refuses_to_open_and_creates_nothing(
    server_client: QdrantClient, server_collection: str
) -> None:
    server_client.create_collection(server_collection, vectors_config=DOCS_VECTORS)
    server_client.create_payload_index(
        server_collection,
        field_name="field_values.document_id",
        field_schema=models.PayloadSchemaType.KEYWORD,
        wait=True,
    )

    with pytest.raises(
        SchemaMismatchError,
        match=re.escape("field_values.document_id: expected uuid, actual: keyword"),
    ):
        open_docs(server_client, server_collection)

    assert _index_types(server_client, server_collection) == {
        "field_values.document_id": models.PayloadSchemaType.KEYWORD
    }


def test_an_index_the_schema_does_not_ask_for_is_left_alone(
    server_client: QdrantClient, server_collection: str
) -> None:
    server_client.create_collection(server_collection, vectors_config=DOCS_VECTORS)
    server_client.create_payload_index(
        server_collection,
        field_name="field_values.version",
        field_schema=models.PayloadSchemaType.INTEGER,
        wait=True,
    )

    open_docs(server_client, server_collection)

    assert (
        _index_types(server_client, server_collection)["field_values.version"]
        == models.PayloadSchemaType.INTEGER
    )


def _index_types(
    client: QdrantClient, collection: str
) -> dict[str, models.PayloadSchemaType | None]:
    return {
        key: info.data_type
        for key, info in client.get_collection(collection).payload_schema.items()
    }
