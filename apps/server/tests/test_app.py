import logging
from collections.abc import Generator
from contextlib import contextmanager

import pytest

from kb_server import app as app_module
from kb_server.search.statements import SearchStatements
from kb_server.search.validity import ServedVersionsOnly
from kb_server.wiring import Services
from salemdex_retrieval.llms import Llm
from salemdex_retrieval.llms.fake import FakeLlm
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
        _services: Services, *, llm: Llm | None
    ) -> Generator[SearchStatements, None, None]:
        yield statements

    monkeypatch.setattr(app_module, "open_search_tools", fake_open_search_tools)

    with (
        caplog.at_level(logging.INFO, logger="kb_server.app"),
        app_module._open_search_tools_or_log(services, llm=FakeLlm([])),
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
        "answers read fan_out(coalesce("
        "search('chunks').retrieve(scan('outline_reference', depth=50))"
        ".take(window=Window(partition_by=(document_id, document_version, reading_unit), "
        "order_by=position, chunks_each_side=1)), "
        "union("
        "search('chunks').retrieve(scan('dense', depth=10)).rerank('cross_encoder'), "
        "search('chunks').retrieve(scan('outline_reference', depth=10))"
        ".rerank('cross_encoder'))"
        ".merge(Rrf(k=60)).take(limit=5)), "
        "query_decomposed_by='split_question')"
    )
    assert [record.getMessage() for record in caplog.records] == [ranked, answers]


def test_without_a_model_to_answer_only_the_search_statement_is_logged(
    services: Services,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    prepared = prepare_search_statements(
        search_index(),
        max_limit=5,
        validity=ServedVersionsOnly(services.session_factory),
    )
    statements = SearchStatements(
        ranked=prepared.ranked, named_article_or_ranked_per_part=None
    )

    @contextmanager
    def fake_open_search_tools(
        _services: Services, *, llm: Llm | None
    ) -> Generator[SearchStatements, None, None]:
        yield statements

    monkeypatch.setattr(app_module, "open_search_tools", fake_open_search_tools)

    with (
        caplog.at_level(logging.INFO, logger="kb_server.app"),
        app_module._open_search_tools_or_log(services, llm=None),
    ):
        pass

    [only] = [record.getMessage() for record in caplog.records]
    assert only.startswith("search runs ")
