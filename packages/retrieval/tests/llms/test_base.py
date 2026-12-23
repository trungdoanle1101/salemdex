"""The messages sent to an LLM: each message's checks, and the order every backend
accepts (`_check_messages`); the token limit; and what makes two of its replies equal."""

from dataclasses import dataclass

import pytest

from salemdex_retrieval.llms.base import (
    LlmMessage,
    LlmResponse,
    MessageRole,
    _check_messages,
)
from salemdex_retrieval.llms.fake import FakeLlm


def conversation(*roles: MessageRole) -> list[LlmMessage]:
    """Return one message per role, in order, each with some text."""
    return [
        LlmMessage(role=role, text=f"turn {position}")
        for position, role in enumerate(roles)
    ]


# A message


def test_a_messages_text_loses_the_whitespace_at_either_end() -> None:
    message = LlmMessage(role="user", text="  thời hạn nộp hồ sơ\n")

    assert message.text == "thời hạn nộp hồ sơ"


@pytest.mark.parametrize("text", ["", "   ", "\n\t"])
def test_a_message_without_text_is_refused(text: str) -> None:
    with pytest.raises(ValueError, match="a message's text"):
        LlmMessage(role="user", text=text)


def test_a_message_whose_text_isnt_a_str_is_refused() -> None:
    with pytest.raises(TypeError, match="a message's text"):
        LlmMessage(role="user", text=None)  # type: ignore[arg-type]


@pytest.mark.parametrize("role", ["system", "tool", "User", ""])
def test_a_message_with_a_role_other_than_user_or_assistant_is_refused(
    role: str,
) -> None:
    with pytest.raises(ValueError, match="'user' or 'assistant'"):
        LlmMessage(role=role, text="instructions")  # type: ignore[arg-type]


# The order of a conversation


@pytest.mark.parametrize(
    "roles",
    [
        pytest.param(("user",), id="one question"),
        pytest.param(("user", "assistant", "user"), id="one example"),
        pytest.param(
            ("user", "assistant", "user", "assistant", "user"), id="two examples"
        ),
    ],
)
def test_a_conversation_alternating_from_a_user_message_to_a_user_message_passes(
    roles: tuple[MessageRole, ...],
) -> None:
    _check_messages(conversation(*roles))


def test_a_conversation_can_be_any_sequence() -> None:
    _check_messages(tuple(conversation("user", "assistant", "user")))


def test_an_empty_conversation_is_refused() -> None:
    with pytest.raises(ValueError, match="at least one message"):
        _check_messages([])


def test_a_conversation_starting_with_the_model_is_refused() -> None:
    with pytest.raises(ValueError, match="start with a 'user' message"):
        _check_messages(conversation("assistant", "user"))


def test_a_conversation_ending_with_the_model_is_refused_since_it_would_be_prefill() -> (
    None
):
    with pytest.raises(ValueError, match="end with a 'user' message"):
        _check_messages(conversation("user", "assistant"))


@pytest.mark.parametrize(
    "roles",
    [
        pytest.param(("user", "user"), id="two questions"),
        pytest.param(("user", "assistant", "assistant", "user"), id="two answers"),
        pytest.param(
            ("user", "assistant", "user", "user", "assistant", "user"),
            id="late in the conversation",
        ),
    ],
)
def test_a_conversation_with_two_messages_of_one_role_in_a_row_is_refused(
    roles: tuple[MessageRole, ...],
) -> None:
    with pytest.raises(ValueError, match="alternate"):
        _check_messages(conversation(*roles))


# The token limit


@dataclass(frozen=True, kw_only=True)
class Verdict:
    offensive: bool


@pytest.mark.parametrize("tokens", [0, -1, True, 2.5, "20"])
def test_a_token_limit_that_isnt_a_positive_int_is_refused_before_the_call(
    tokens: int,
) -> None:
    # Ollama takes -1 for no limit at all, and a server's refusal would be an
    # `LlmError`, which callers fall back on: a mistake in their code would stay hidden
    llm = FakeLlm(["never given"])

    with pytest.raises(ValueError, match="max_output_tokens"):
        llm.generate(conversation("user"), system_prompt="", max_output_tokens=tokens)
    with pytest.raises(ValueError, match="max_output_tokens"):
        llm.generate_structured(
            conversation("user"),
            output_type=Verdict,
            system_prompt="",
            max_output_tokens=tokens,
        )

    assert llm.calls == []


# A reply


def test_two_replies_that_differ_only_in_their_time_are_equal() -> None:
    slow = LlmResponse(text="thời hạn", reached_output_limit=False, seconds=9.0)
    fast = LlmResponse(text="thời hạn", reached_output_limit=False, seconds=1.0)

    assert slow == fast
