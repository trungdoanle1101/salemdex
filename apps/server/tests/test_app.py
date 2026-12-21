import logging
from collections.abc import Generator
from contextlib import contextmanager

import pytest

from kb_server import app as app_module
from kb_server.search.statements import SearchStatements
from kb_server.search.validity import ServedVersionsOnly
from kb_server.wiring import Services
from tests.support import prepare_search_statements, search_index


def test_starting_the_api_logs_the_statements_search_runs(
    services: Services,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    statements = prepare_search_statements(
        search_index(),
        max_limit=5,
        validity=ServedVersionsOnly(services.session_factory),
    )

    @contextmanager
    def fake_open_search_tools(
        _services: Services,
    ) -> Generator[SearchStatements, None, None]:
        yield statements

    monkeypatch.setattr(app_module, "open_search_tools", fake_open_search_tools)

    with (
        caplog.at_level(logging.INFO, logger="kb_server.app"),
        app_module._open_search_tools_or_log(services),
    ):
        pass

    ranked = (
        "search runs union("
        "search('chunks').retrieve(scan('dense', depth=10)).rerank('cross_encoder'), "
        "search('chunks').retrieve(scan('outline_reference', depth=10))"
        ".rerank('cross_encoder'))"
        ".merge(Rrf(k=60)).take(limit=5)"
    )
    answers = (
        "answers read coalesce("
        "search('chunks').retrieve(scan('outline_reference', depth=50))"
        ".take(window=Window(partition_by=(document_id, document_version, reading_unit), "
        "order_by=position, chunks_each_side=1)), "
        "union("
        "search('chunks').retrieve(scan('dense', depth=10)).rerank('cross_encoder'), "
        "search('chunks').retrieve(scan('outline_reference', depth=10))"
        ".rerank('cross_encoder'))"
        ".merge(Rrf(k=60)).take(limit=5))"
    )
    assert [record.getMessage() for record in caplog.records] == [ranked, answers]
