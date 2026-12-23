"""The scripted LLM: its replies in order, the calls it records, and the checks a real
adapter makes."""

import threading
from dataclasses import dataclass

import pytest

from salemdex_retrieval.errors import LlmError
from salemdex_retrieval.llms.base import Llm, LlmMessage, LlmResponse
from salemdex_retrieval.llms.fake import FakeLlm, LlmCall

QUESTION = [LlmMessage(role="user", text="thời hạn nộp hồ sơ")]


@dataclass(frozen=True, kw_only=True)
class Verdict:
    offensive: bool


def ask(llm: Llm) -> LlmResponse:
    """Send `QUESTION` to `llm`: typed as `Llm`, so mypy checks the fake fits."""
    return llm.generate(QUESTION, system_prompt="Reword it.", max_output_tokens=100)


def test_each_call_gets_the_next_reply_in_order() -> None:
    llm = FakeLlm(["first", "second"])

    assert ask(llm).text == "first"
    assert ask(llm).text == "second"


def test_a_text_reply_is_a_finished_reply() -> None:
    reply = ask(FakeLlm(["hạn chót nộp hồ sơ"]))

    assert reply.text == "hạn chót nộp hồ sơ"
    assert not reply.reached_output_limit


def test_a_text_reply_takes_no_time() -> None:
    assert ask(FakeLlm(["hạn chót nộp hồ sơ"])).seconds == 0.0


def test_a_whole_response_is_given_as_it_is_so_a_cut_off_reply_can_be_scripted() -> (
    None
):
    cut_off = LlmResponse(
        text='{"queries": ["hạn ch', reached_output_limit=True, seconds=2.5
    )

    assert ask(FakeLlm([cut_off])) is cut_off


def test_an_exception_reply_is_raised() -> None:
    llm = FakeLlm([LlmError("the server can't be reached"), "after it"])

    with pytest.raises(LlmError, match="can't be reached"):
        ask(llm)
    assert ask(llm).text == "after it"


def test_every_call_is_recorded_with_its_arguments_as_given() -> None:
    llm = FakeLlm(["one", '{"offensive": true}'])
    few_shot = [
        LlmMessage(role="user", text="example"),
        LlmMessage(role="assistant", text="reworded example"),
        LlmMessage(role="user", text="question"),
    ]

    ask(llm)
    llm.generate_structured(
        few_shot,
        output_type=Verdict,
        system_prompt="Give rewordings.",
        max_output_tokens=200,
        temperature=0.0,
    )

    assert llm.calls == [
        LlmCall(
            messages=tuple(QUESTION),
            system_prompt="Reword it.",
            max_output_tokens=100,
            temperature=None,
            output_schema=None,
        ),
        LlmCall(
            messages=tuple(few_shot),
            system_prompt="Give rewordings.",
            max_output_tokens=200,
            temperature=0.0,
            output_schema={
                "type": "object",
                "properties": {"offensive": {"type": "boolean"}},
                "required": ["offensive"],
                "additionalProperties": False,
            },
        ),
    ]


def test_messages_out_of_order_are_refused_without_using_a_reply() -> None:
    llm = FakeLlm(["kept"])
    ending_with_the_model = [
        LlmMessage(role="user", text="question"),
        LlmMessage(role="assistant", text="answer"),
    ]

    with pytest.raises(ValueError, match="end with a 'user' message"):
        llm.generate(ending_with_the_model, system_prompt="", max_output_tokens=10)

    assert llm.calls == []
    assert ask(llm).text == "kept"


def test_a_call_with_no_reply_left_fails_loudly() -> None:
    llm = FakeLlm(["only"])
    ask(llm)

    with pytest.raises(AssertionError, match="no reply left for call 2"):
        ask(llm)


def test_calls_from_several_threads_each_get_one_reply() -> None:
    replies = [f"reply {number}" for number in range(20)]
    llm = FakeLlm(replies)
    received: list[str] = []
    lock = threading.Lock()

    def call() -> None:
        text = ask(llm).text
        with lock:
            received.append(text)

    threads = [threading.Thread(target=call) for _ in replies]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert sorted(received) == sorted(replies)
    assert len(llm.calls) == len(replies)
