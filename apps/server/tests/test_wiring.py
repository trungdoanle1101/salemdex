"""The wiring: what's built for the worker, and what the other processes don't load."""

import re
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import huggingface_hub.constants
import pytest
from pydantic import ValidationError
from qdrant_client import QdrantClient

from kb_server.domain.chunks import KbChunks
from kb_server.settings import Settings
from kb_server.wiring import (
    ToolSetupError,
    _build_embedder,
    _build_reranker,
    _open_index,
    open_chat_llm,
)
from salemdex_retrieval.embedders.fake import FakeDenseEmbedder


def test_the_fields_every_search_and_delete_filter_by_are_indexed() -> None:
    # Qdrant builds a payload index only for these. Without one, a reader's narrow access
    # filter makes a large collection's search approximate, deleting a document
    # scans every point, and the outline lookup reads every point to find an article.
    indexed = {name for name, field in KbChunks.fields().items() if field.indexed}

    assert indexed == {
        "access_group_ids",
        "collection_id",
        "document_id",
        "outline_numbers",
    }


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


def model_settings(**values: object) -> Settings:
    return Settings(
        _env_file=None,  # ignore .env
        database_url="postgresql+psycopg://kb@localhost/kb",
        storage_path=Path("/srv/kb"),
        **values,  # type: ignore[arg-type]
    )


# Each model the wiring loads, named by the start of its settings
MODELS = pytest.mark.parametrize("model", ["embedder", "reranker"])

BUILDERS = pytest.mark.parametrize(
    ("build", "model"),
    [(_build_embedder, "embedder"), (_build_reranker, "reranker")],
    ids=["embedder", "reranker"],
)

COMMIT = "5617a9f61b028005a4858fdac845db406aefb181"


@pytest.fixture
def offline_hub(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Make the hub an empty cache with no network, so no test downloads a model."""
    cache = tmp_path / "hub"
    cache.mkdir()
    # Read by huggingface_hub when a model loads, so patching them is enough
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_CACHE", str(cache))
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_OFFLINE", True)


@BUILDERS
@pytest.mark.usefixtures("offline_hub")
def test_a_model_that_cannot_be_loaded_stops_startup_naming_it_and_its_revision(
    build: Callable[[Settings], object], model: str
) -> None:
    settings = model_settings(
        **{f"{model}_model": "salemdex-test/missing", f"{model}_revision": COMMIT}
    )

    message = f"can't load salemdex-test/missing@{COMMIT}"
    with pytest.raises(ToolSetupError, match=re.escape(message)):
        build(settings)


@MODELS
@pytest.mark.parametrize(
    "revision",
    ["main", "v1.0", COMMIT[:7], COMMIT.upper(), f"{COMMIT}0"],
    ids=["branch", "tag", "short hash", "upper case", "too long"],
)
def test_a_revision_that_is_not_a_full_commit_hash_is_refused_naming_its_setting(
    model: str, revision: str
) -> None:
    # A branch or a tag moves, so the identity recorded in provenance would stop
    # naming the model that made the vectors
    with pytest.raises(ValidationError, match=f"{model}_revision"):
        model_settings(**{f"{model}_revision": revision})


@pytest.mark.parametrize("max_length", [0, -1])
def test_a_reranker_max_length_that_is_not_positive_is_refused_naming_its_setting(
    max_length: int,
) -> None:
    with pytest.raises(ValidationError, match="reranker_max_length"):
        model_settings(reranker_max_length=max_length)


@MODELS
def test_the_default_revisions_are_full_commit_hashes(model: str) -> None:
    revision = getattr(model_settings(), f"{model}_revision")

    assert re.fullmatch(r"[0-9a-f]{40}", revision)


def test_an_embedder_whose_rows_dont_fit_the_dense_vector_stops_startup_creating_nothing() -> (
    None
):
    settings = model_settings()
    too_small = FakeDenseEmbedder(size=KbChunks.dense.size - 1)
    client = QdrantClient(":memory:")

    with pytest.raises(ToolSetupError) as refused:
        _open_index(settings, client=client, embedder=too_small)

    message = str(refused.value)
    assert (
        f"can't open the index of KbChunks with the embedder {settings.embedder_model}"
        in message
    )
    assert f"vector size {KbChunks.dense.size}" in message
    assert "while probing the embedder for vector 'dense'" in message
    assert not client.collection_exists(settings.qdrant_collection)


def test_an_embedder_that_fits_the_dense_vector_opens_the_index_of_kb_chunks() -> None:
    settings = model_settings()
    client = QdrantClient(":memory:")

    index = _open_index(
        settings,
        client=client,
        embedder=FakeDenseEmbedder(size=KbChunks.dense.size),
    )

    assert index.schema is KbChunks
    assert client.collection_exists(settings.qdrant_collection)


def test_answering_is_off_while_neither_chat_setting_is_set() -> None:
    with open_chat_llm(model_settings()) as llm:
        assert llm is None


@pytest.mark.parametrize(
    "values",
    [{"chat_url": "http://localhost:11434/v1"}, {"chat_model": "qwen3:4b-instruct"}],
    ids=["url only", "model only"],
)
def test_one_chat_setting_without_the_other_stops_startup(
    values: dict[str, str],
) -> None:
    with (
        pytest.raises(ToolSetupError, match="KB_CHAT_URL and KB_CHAT_MODEL"),
        open_chat_llm(model_settings(**values)),
    ):
        pass


def test_a_chat_url_the_adapter_refuses_stops_startup_naming_the_step() -> None:
    settings = model_settings(chat_url="localhost:11434", chat_model="qwen3")

    with (
        pytest.raises(ToolSetupError, match="can't set up the answering model"),
        open_chat_llm(settings),
    ):
        pass


def test_both_chat_settings_give_a_model_without_calling_it() -> None:
    # Nothing listens on this port: opening the client sends no request
    settings = model_settings(chat_url="http://127.0.0.1:9/v1", chat_model="qwen3")

    with open_chat_llm(settings) as llm:
        assert llm is not None
