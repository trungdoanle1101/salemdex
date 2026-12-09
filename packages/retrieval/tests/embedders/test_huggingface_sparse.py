"""`HuggingFaceSparseEmbedder`: tiny models, and a real model when one is set. Its
settings and the loading it shares with the other adapters are tested in
tests/test_huggingface.py.

The tiny models (tests/tiny_models.py) show what comes back, and the refusal of models
that aren't sparse encoders, with no download. The search test runs only when
KB_TEST_SPARSE_EMBEDDER_MODEL names a model, as a hub id or a local folder, e.g.
`naver/splade-v3`. It uses English text, so any English model can run it.
"""

import os
import re
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path

import pytest
import torch
from sentence_transformers import SparseEncoder

from salemdex_retrieval.chunks import Chunk
from salemdex_retrieval.embedders import SparseEmbedder
from salemdex_retrieval.embedders.huggingface import HuggingFaceSparseEmbedder
from salemdex_retrieval.errors import ModelLoadError
from salemdex_retrieval.filters import Everything
from salemdex_retrieval.index import InMemoryIndex
from salemdex_retrieval.schema import One, Schema
from salemdex_retrieval.vectors import Sparse
from tests.tiny_models import (
    WORDS,
    build_dense,
    build_masked_language_model,
    build_splade,
)

MODEL = os.environ.get("KB_TEST_SPARSE_EMBEDDER_MODEL")

TEXTS = ["annual leave", "days", "leave days annual"]


# A tiny model


@pytest.fixture(scope="module")
def splade_folder(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Return the folder of a tiny SPLADE model with a query prompt, built once."""
    folder = tmp_path_factory.mktemp("tiny-splade")
    build_splade(folder)
    return folder


@pytest.fixture(scope="module")
def tiny_embedder(splade_folder: Path) -> HuggingFaceSparseEmbedder:
    """Return a sparse embedder of the tiny SPLADE model, loaded once."""
    # A batch smaller than TEXTS, so a call spans batches.
    return HuggingFaceSparseEmbedder(splade_folder, device="cpu", batch_size=2)


@pytest.fixture(scope="module")
def encoder(splade_folder: Path) -> SparseEncoder:
    """Return the tiny SPLADE model loaded by sentence-transformers itself."""
    return SparseEncoder(str(splade_folder), device="cpu")


def test_it_is_a_sparse_embedder(tiny_embedder: HuggingFaceSparseEmbedder) -> None:
    usable: SparseEmbedder = tiny_embedder

    assert usable is tiny_embedder


def test_each_text_gets_one_mapping_of_plain_int_ids_to_plain_floats(
    tiny_embedder: HuggingFaceSparseEmbedder,
) -> None:
    for mappings in (
        tiny_embedder.embed_passages(TEXTS),
        tiny_embedder.embed_queries(TEXTS),
    ):
        assert len(mappings) == len(TEXTS)
        for weights in mappings:
            assert weights
            assert all(type(sparse_id) is int for sparse_id in weights)
            assert all(type(weight) is float for weight in weights.values())
            assert set(weights) <= set(range(len(WORDS)))


def test_a_passage_gets_the_weights_the_model_gives_its_document(
    tiny_embedder: HuggingFaceSparseEmbedder, encoder: SparseEncoder
) -> None:
    expected = _nonzero_by_row(encoder.encode_document(TEXTS))

    _assert_close(tiny_embedder.embed_passages(TEXTS), expected)


def test_a_query_gets_the_weights_the_model_gives_it(
    tiny_embedder: HuggingFaceSparseEmbedder, encoder: SparseEncoder
) -> None:
    expected = _nonzero_by_row(encoder.encode_query(TEXTS))

    _assert_close(tiny_embedder.embed_queries(TEXTS), expected)


def test_a_query_and_a_passage_are_encoded_each_their_own_way(
    tiny_embedder: HuggingFaceSparseEmbedder,
) -> None:
    [query] = tiny_embedder.embed_queries(["leave"])
    [passage] = tiny_embedder.embed_passages(["leave"])

    assert query != pytest.approx(passage)


def test_mappings_come_back_in_the_order_of_the_texts(
    tiny_embedder: HuggingFaceSparseEmbedder,
) -> None:
    together = tiny_embedder.embed_passages(TEXTS)
    one_by_one = [tiny_embedder.embed_passages([text])[0] for text in TEXTS]

    # Close, not equal: padding a batch moves float32 sums in their 7th digit
    _assert_close(together, one_by_one)


def test_no_texts_give_no_mappings(tiny_embedder: HuggingFaceSparseEmbedder) -> None:
    assert tiny_embedder.embed_passages([]) == []
    assert tiny_embedder.embed_queries([]) == []


def test_a_text_the_model_weighs_nothing_gets_an_empty_mapping(
    tmp_path: Path,
) -> None:
    folder = tmp_path / "silent"
    build_splade(folder, silent=True)
    embedder = HuggingFaceSparseEmbedder(folder, device="cpu", batch_size=2)

    assert embedder.embed_passages(TEXTS) == [{}, {}, {}]


def test_its_mappings_pass_the_checks_where_they_enter(
    tiny_embedder: HuggingFaceSparseEmbedder,
) -> None:
    class Docs(Schema):
        position = One(int)
        lexical = Sparse(modifier="none")

    chunks = [
        Chunk(id=uuid.uuid4(), text=text, field_values=[Docs.position.value(position)])
        for position, text in enumerate(TEXTS)
    ]

    index = InMemoryIndex(schema=Docs, embedders={Docs.lexical: tiny_embedder})

    index.put(chunks)

    assert len(index.find(where=Everything())) == len(TEXTS)


# Models that aren't sparse encoders, refused when they load


def test_a_dense_model_is_refused_rather_than_converted(tmp_path: Path) -> None:
    folder = tmp_path / "dense"
    build_dense(folder)

    message = f"{str(folder)!r} is a SentenceTransformer model, not a SparseEncoder"
    with pytest.raises(ModelLoadError, match=re.escape(message)):
        HuggingFaceSparseEmbedder(folder, device="cpu", batch_size=2)


def test_a_bare_transformers_checkpoint_is_refused_naming_it(tmp_path: Path) -> None:
    folder = tmp_path / "bare"
    build_masked_language_model(folder)

    # The path as a string, as every load error names it, never PosixPath('...')
    named = rf"(^|\s){re.escape(repr(str(folder)))}"
    with pytest.raises(ModelLoadError, match=named) as raised:
        HuggingFaceSparseEmbedder(folder, device="cpu", batch_size=2)

    assert str(raised.value).endswith("not a SparseEncoder")


# A real model


@pytest.fixture(scope="module")
def embedder() -> HuggingFaceSparseEmbedder:
    """Return the embedder of KB_TEST_SPARSE_EMBEDDER_MODEL, loaded once."""
    if MODEL is None:
        pytest.skip("KB_TEST_SPARSE_EMBEDDER_MODEL is not set")
    return HuggingFaceSparseEmbedder(MODEL, device="cpu", batch_size=2)


def test_a_search_finds_the_passage_that_matches_the_query(
    embedder: HuggingFaceSparseEmbedder,
) -> None:
    class Docs(Schema):
        position = One(int)
        lexical = Sparse(modifier="none")

    passages = [
        "Scope of application: this regulation applies to every employee.",
        "Late payment of an invoice is charged interest of two percent per month.",
        "Annual leave is twelve working days for each full year of work.",
    ]
    chunks = [
        Chunk(id=uuid.uuid4(), text=text, field_values=[Docs.position.value(position)])
        for position, text in enumerate(passages)
    ]
    index = InMemoryIndex(schema=Docs, embedders={Docs.lexical: embedder})
    index.put(chunks)

    [best] = index.search(
        "How many days off do I get each year?",
        vector=Docs.lexical,
        where=Everything(),
        limit=1,
    )

    assert best.chunk[Docs.position] == 2


# Builders


def _assert_close(
    actual: Sequence[Mapping[int, float]], expected: Sequence[Mapping[int, float]]
) -> None:
    """Assert both hold the same ids per row, with weights equal to float32 noise."""
    # pytest.approx compares a mapping, not a list of them; rel=1e-5: float32 sums
    # differ in the 7th digit
    assert [set(weights) for weights in actual] == [set(row) for row in expected]
    for weights, row in zip(actual, expected, strict=True):
        assert weights == pytest.approx(row, rel=1e-5)


def _nonzero_by_row(embeddings: torch.Tensor) -> list[dict[int, float]]:
    """Return each row's non-zero entries as id to weight, read from the dense form."""
    rows: list[list[float]] = embeddings.to_dense().tolist()
    return [
        {sparse_id: weight for sparse_id, weight in enumerate(row) if weight}
        for row in rows
    ]
