"""Rewording a follow-up so it can be searched without its conversation."""

import logging

import pytest

from kb_server.search.standalone import (
    MAX_EARLIER_QUESTION_CHARS,
    MAX_EARLIER_QUESTIONS,
    STANDALONE_QUESTION_PROMPT,
    standalone_question,
)
from salemdex_retrieval.errors import LlmError
from salemdex_retrieval.llms import LlmResponse
from salemdex_retrieval.llms.fake import FakeLlm, ScriptedReply

FOLLOW_UP = "Ai phê duyệt ngoại lệ của điều đó?"
REWORDED = "Ai phê duyệt ngoại lệ của Điều 9?"
EARLIER = ["Điều 9 quy định gì?"]


def test_a_first_question_is_kept_without_calling_the_model() -> None:
    llm = FakeLlm([])

    question = standalone_question(
        FOLLOW_UP, earlier_questions=[], llm=llm, max_output_tokens=500
    )

    assert question == FOLLOW_UP
    assert llm.calls == []


def test_a_follow_up_is_reworded_from_the_questions_before_it() -> None:
    llm = FakeLlm([f"  {REWORDED}\n"])

    question = standalone_question(
        FOLLOW_UP, earlier_questions=EARLIER, llm=llm, max_output_tokens=500
    )

    assert question == REWORDED
    [call] = llm.calls
    assert call.system_prompt == STANDALONE_QUESTION_PROMPT
    assert call.max_output_tokens == 500
    assert call.temperature == 0.0
    [message] = call.messages
    assert message.text == (
        "Các câu hỏi trước:\n"
        "- Điều 9 quy định gì?\n"
        f"Câu hỏi mới: {FOLLOW_UP}\n"
        "Câu hỏi viết lại:"
    )


def test_only_the_last_questions_are_read_and_long_ones_shortened() -> None:
    llm = FakeLlm([REWORDED])
    earlier = [f"câu {number}" for number in range(MAX_EARLIER_QUESTIONS + 1)]
    earlier[-1] = "x" * MAX_EARLIER_QUESTION_CHARS + "phần cuối"

    standalone_question(
        FOLLOW_UP, earlier_questions=earlier, llm=llm, max_output_tokens=500
    )

    prompt = llm.calls[0].messages[0].text
    assert "câu 0" not in prompt
    assert "câu 1" in prompt
    assert "x" * MAX_EARLIER_QUESTION_CHARS in prompt
    assert "phần cuối" not in prompt


@pytest.mark.parametrize(
    ("reply", "reason"),
    [
        (LlmError("quotes the conversation"), "LlmError"),
        ("  ", "empty"),
        (
            LlmResponse(text="Ai phê", reached_output_limit=True, seconds=0.0),
            "cut off",
        ),
    ],
    ids=["failed", "empty", "cut off"],
)
def test_without_a_usable_reply_the_question_is_kept_as_asked_and_logged(
    reply: ScriptedReply, reason: str, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING, logger="kb_server.search.standalone"):
        question = standalone_question(
            FOLLOW_UP,
            earlier_questions=EARLIER,
            llm=FakeLlm([reply]),
            max_output_tokens=500,
        )

    assert question == FOLLOW_UP
    assert "the follow-up is used as asked" in caplog.text
    assert reason in caplog.text
    assert "quotes the conversation" not in caplog.text


def test_the_log_shows_both_questions(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.INFO, logger="kb_server.search.standalone"):
        standalone_question(
            FOLLOW_UP,
            earlier_questions=EARLIER,
            llm=FakeLlm([REWORDED]),
            max_output_tokens=500,
        )

    assert f"the follow-up {FOLLOW_UP!r} became {REWORDED!r} in 0.0 s" in caplog.text
