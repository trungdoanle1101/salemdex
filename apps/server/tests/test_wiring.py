"""The wiring: what's built for the worker, and what the other processes don't load."""

import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import pytest
from qdrant_client import QdrantClient

from kb_server.domain.chunks import KbChunks
from kb_server.settings import Settings
from kb_server.wiring import (
    ToolSetupError,
    _build_embedder,
    _build_reranker,
    _open_index,
)
from salemdex_retrieval.embedders.fake import FakeDenseEmbedder


def test_the_fields_every_search_and_delete_filter_by_are_indexed() -> None:
    # Qdrant builds a payload index only for these. Without one, a reader's narrow access
    # filter makes a large collection's search approximate, and deleting a document
    # scans every point.
    indexed = {name for name, field in KbChunks.fields().items() if field.indexed}

    assert indexed == {"access_group_ids", "collection_id", "document_id"}


WORKER_ONLY_MODULES = (
    "torch",
    "transformers",
    "sentence_transformers",
    "qdrant_client",
)


def test_the_api_and_the_commands_load_none_of_the_workers_dependencies(
    tmp_path: Path,
) -> None:
    # W5. A fresh interpreter, because this test process has loaded them already; run
    # from an empty folder so no .env is read.
    script = (
        "import sys\n"
        "import kb_server.app, kb_server.manage\n"
        "kb_server.app.create_app()\n"
        f"print(','.join(m for m in {WORKER_ONLY_MODULES!r} if m in sys.modules))\n"
    )

    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )

    assert result.stdout.strip() == ""


def model_settings(*, models_folder: Path | None, **values: object) -> Settings:
    return Settings(
        _env_file=None,  # ignore .env
        database_url="postgresql+psycopg://kb@localhost/kb",
        storage_path=Path("/srv/kb"),
        models_folder=models_folder,
        **values,  # type: ignore[arg-type]
    )


BUILDERS = pytest.mark.parametrize(
    ("build", "spec_setting"),
    [(_build_embedder, "embedder_spec"), (_build_reranker, "reranker_spec")],
    ids=["embedder", "reranker"],
)


@BUILDERS
def test_a_model_without_a_models_folder_is_refused(
    build: Callable[[Settings], object], spec_setting: str
) -> None:
    with pytest.raises(ToolSetupError, match="KB_MODELS_FOLDER is not set"):
        build(model_settings(models_folder=None))


@BUILDERS
def test_an_unknown_model_spec_is_refused_listing_the_known_ones(
    build: Callable[[Settings], object], spec_setting: str, tmp_path: Path
) -> None:
    settings = model_settings(models_folder=tmp_path, **{spec_setting: "no-such-model"})

    with pytest.raises(ToolSetupError, match="'no-such-model'; known: "):
        build(settings)


@BUILDERS
def test_a_model_missing_from_the_models_folder_is_refused_naming_its_folder(
    build: Callable[[Settings], object], spec_setting: str, tmp_path: Path
) -> None:
    settings = model_settings(models_folder=tmp_path)
    spec_name = getattr(settings, spec_setting)

    with pytest.raises(ToolSetupError) as refused:
        build(settings)

    message = str(refused.value)
    assert f"{spec_name!r} isn't in KB_MODELS_FOLDER" in message
    assert str(tmp_path) in message


def test_an_embedder_whose_rows_dont_fit_the_dense_vector_stops_startup_creating_nothing(
    tmp_path: Path,
) -> None:
    settings = model_settings(models_folder=tmp_path)
    too_small = FakeDenseEmbedder(size=KbChunks.dense.size - 1)
    client = QdrantClient(":memory:")

    with pytest.raises(ToolSetupError) as refused:
        _open_index(settings, client=client, embedder=too_small)

    message = str(refused.value)
    assert (
        f"can't open the index of KbChunks with the embedder {settings.embedder_spec}"
        in message
    )
    assert f"vector size {KbChunks.dense.size}" in message
    assert "while probing the embedder for vector 'dense'" in message
    assert not client.collection_exists(settings.qdrant_collection)


def test_an_embedder_that_fits_the_dense_vector_opens_the_index_of_kb_chunks(
    tmp_path: Path,
) -> None:
    settings = model_settings(models_folder=tmp_path)
    client = QdrantClient(":memory:")

    index = _open_index(
        settings,
        client=client,
        embedder=FakeDenseEmbedder(size=KbChunks.dense.size),
    )

    assert index.schema is KbChunks
    assert client.collection_exists(settings.qdrant_collection)
