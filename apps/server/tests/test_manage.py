"""kb-server's commands refuse to start when the file store can't be written.

Each command is run through main, as the console script runs it, with settings from the
environment. No database is needed: serve's check runs before uvicorn starts, and the
worker's runs before any model loads or database query.
"""

import logging
import logging.config
import os
import uuid
from collections.abc import Iterator
from pathlib import Path

import pytest

from kb_server import manage
from kb_server.wiring import Services

# nothing listens on port 1; the checks under test never connect
UNUSED_DATABASE_URL = "postgresql+psycopg://kb:kb@127.0.0.1:1/kb"

needs_permissions = pytest.mark.skipif(
    hasattr(os, "geteuid") and os.geteuid() == 0,
    reason="root writes to read-only folders anyway",
)


@pytest.fixture
def storage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The storage folder the commands read from KB_STORAGE_PATH."""
    folder = tmp_path / "storage"
    folder.mkdir()
    monkeypatch.setenv("KB_DATABASE_URL", UNUSED_DATABASE_URL)
    monkeypatch.setenv("KB_STORAGE_PATH", str(folder))
    return folder


@pytest.fixture
def read_only_storage(storage: Path) -> Iterator[Path]:
    storage.chmod(0o555)
    yield storage
    storage.chmod(0o755)


@pytest.fixture
def served(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, int, bool]]:
    """Each time uvicorn would have started, instead of starting it."""
    calls: list[tuple[str, int, bool]] = []
    monkeypatch.setattr(
        manage,
        "serve",
        lambda host, port, reload=False, **_: calls.append((host, port, reload)),
    )
    return calls


@needs_permissions
def test_serve_refuses_to_start_when_the_store_cant_be_written(
    read_only_storage: Path, served: list[tuple[str, int, bool]]
) -> None:
    with pytest.raises(SystemExit) as raised:
        manage.main(["serve"])

    assert str(raised.value.code).startswith(
        "Can't start: can't write to the file store: "
    )
    assert "Permission denied" in str(raised.value.code)
    assert served == []


def test_serve_starts_when_the_store_can_be_written(
    storage: Path, served: list[tuple[str, int, bool]]
) -> None:
    manage.main(["serve", "--port", "8123"])

    assert served == [("127.0.0.1", 8123, False)]
    assert [path for path in storage.rglob("*") if path.is_file()] == []


@needs_permissions
def test_the_worker_refuses_to_start_before_loading_any_model(
    read_only_storage: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def load_models(*args: object) -> None:
        raise AssertionError("the worker loaded its models before checking the store")

    monkeypatch.setattr(manage, "open_job_tools", load_models)
    # run_worker configures logging for the whole process; keep it out of the test run
    monkeypatch.setattr(logging, "basicConfig", lambda **kwargs: None)

    with pytest.raises(SystemExit) as raised:
        manage.main(["worker"])

    assert str(raised.value.code).startswith(
        "Can't start: can't write to the file store: "
    )


def test_serve_writes_the_apps_lines_at_the_configured_level(
    capsys: pytest.CaptureFixture[str],
) -> None:
    root = logging.getLogger()
    kept = (root.handlers[:], root.level)
    try:
        logging.config.dictConfig(manage.uvicorn_log_config("INFO"))
        logging.getLogger("kb_server.services.search").info("answer read 2 parts")
    finally:
        root.handlers[:], root.level = kept[0], kept[1]

    assert (
        "INFO kb_server.services.search: answer read 2 parts" in capsys.readouterr().err
    )


def test_serve_keeps_uvicorns_own_loggers_from_writing_twice() -> None:
    loggers = manage.uvicorn_log_config("DEBUG")["loggers"]

    assert loggers["uvicorn"]["propagate"] is False
    assert loggers["uvicorn.access"]["propagate"] is False


@pytest.fixture
def on_test_database(services: Services, monkeypatch: pytest.MonkeyPatch) -> None:
    """Commands run on the test's database, which stays open after them."""
    monkeypatch.setattr(manage, "load_services", lambda: services)
    monkeypatch.setattr(manage, "close_services", lambda services: None)


@pytest.mark.usefixtures("on_test_database")
def test_reindex_prints_what_it_queued_and_skipped(
    capsys: pytest.CaptureFixture[str],
) -> None:
    manage.main(["reindex", "--all"])

    assert (
        capsys.readouterr().out
        == "Queued: 0. Skipped: 0 already waiting, 0 not prepared.\n"
    )


@pytest.mark.usefixtures("on_test_database")
def test_reindex_exits_with_a_message_for_an_unknown_document() -> None:
    document_id = uuid.uuid4()

    with pytest.raises(SystemExit) as raised:
        manage.main(["reindex", str(document_id)])

    assert raised.value.code == f"There's no active document {document_id}."


@pytest.mark.parametrize(
    "arguments",
    [[], ["--all", str(uuid.uuid4())], ["not-an-id"]],
    ids=["neither", "both", "not an id"],
)
def test_reindex_needs_one_document_id_or_all(arguments: list[str]) -> None:
    with pytest.raises(SystemExit) as raised:
        manage.main(["reindex", *arguments])

    assert raised.value.code == 2


def test_reindex_says_when_the_database_cant_be_reached(storage: Path) -> None:
    with pytest.raises(SystemExit) as raised:
        manage.main(["reindex", "--all"])

    assert str(raised.value.code).startswith("Can't reach the database at ")
