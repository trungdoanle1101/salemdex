"""The checks on a written answer: numbers its sources lack, and offensive wording."""

import logging
import unicodedata

import pytest

from kb_server.services.guardrails import (
    OFFENSIVE_PROMPT,
    is_offensive,
    unsupported_numbers,
)
from salemdex_retrieval.errors import LlmError
from salemdex_retrieval.llms.fake import FakeLlm, ScriptedReply


@pytest.mark.parametrize(
    ("text", "source", "expected"),
    [
        ("Được 15 ngày, 15 ngày.", "Được 12 ngày", ("15",)),
        ("Theo Điều 21", "Khoản 21", ("điều 21",)),
        ("Trong 10 ngày.\n12 người", "10 ngày", ("12",)),
        ("Được 12 ngày", "Được mười hai ngày", ("12",)),
    ],
    ids=["once", "an article, not just its number", "starting a line", "in words"],
)
def test_a_number_the_sources_lack_is_reported(
    text: str, source: str, expected: tuple[str, ...]
) -> None:
    assert unsupported_numbers(text, sources=[source]) == expected


@pytest.mark.parametrize(
    ("text", "source"),
    [
        ("Phạt 1.000.000 đồng", "Phạt 1000000 đồng"),
        ("Tăng 12,5%", "Tăng 12.5 %"),
        ("Ngày 01/07/2024", "Ngày 1/7/2024"),
        ("theo điều 9", unicodedata.normalize("NFD", "Điều 9. Sao lưu")),
        ("Hằng ngày [1][27].", "Hằng ngày"),
        ("1. Một\n2) Hai\n- 3. Ba\n**4. Bốn**", "Một hai ba bốn"),
    ],
    ids=["thousands", "decimals", "leading zeros", "decomposed", "citations", "lists"],
)
def test_a_number_written_another_way_or_the_answers_own_is_not_reported(
    text: str, source: str
) -> None:
    assert unsupported_numbers(text, sources=[source]) == ()


@pytest.mark.parametrize("verdict", [True, False])
def test_the_judges_verdict_is_returned_and_logged_without_the_answer(
    verdict: bool, caplog: pytest.LogCaptureFixture
) -> None:
    judge = FakeLlm([f'{{"offensive": {str(verdict).lower()}}}'])

    with caplog.at_level(logging.INFO, logger="kb_server.services.guardrails"):
        assert is_offensive("Nội dung.", judge=judge, max_output_tokens=50) is verdict

    [call] = judge.calls
    assert call.system_prompt == OFFENSIVE_PROMPT
    assert call.temperature == 0.0
    assert call.output_schema is not None
    assert f"the offensive check said {verdict} in 0.0 s" in caplog.text
    assert "Nội dung" not in caplog.text


@pytest.mark.parametrize(
    "reply",
    [LlmError("quotes the answer"), "", "true", '{"offensive": "yes"}', "{}"],
    ids=["failed", "empty", "no object", "not a boolean", "no verdict"],
)
def test_without_a_verdict_the_answer_is_let_through_with_a_warning(
    reply: ScriptedReply, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING, logger="kb_server.services.guardrails"):
        assert not is_offensive(
            "Nội dung.", judge=FakeLlm([reply]), max_output_tokens=50
        )

    assert "the answer is shown" in caplog.text
    assert "quotes the answer" not in caplog.text
