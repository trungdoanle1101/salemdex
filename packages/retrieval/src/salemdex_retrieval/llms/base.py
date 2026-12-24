"""The base class of every LLM adapter, and the messages and replies it works with."""

import itertools
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal

from salemdex_retrieval.checks import check_positive_int, to_stripped_str
from salemdex_retrieval.errors import LlmOutputError
from salemdex_retrieval.llms._structured import json_schema_of, parse_text

# Who said a message: the side the model answers, or the model itself. The app's
# standing instructions aren't a message: `generate` takes them as `system_prompt`,
# since backends place them differently and they come once, before every turn.
type MessageRole = Literal["user", "assistant"]


@dataclass(frozen=True, kw_only=True)
class LlmMessage:
    """One message of the conversation sent to an LLM.

    Attributes:
        role: Who said it: `"user"` for what the model answers, `"assistant"` for the
            model's own earlier replies, or example replies written for it.
        text: What was said, stripped; never empty.
    """

    role: MessageRole
    text: str

    def __post_init__(self) -> None:
        """Check the role and strip the text.

        Raises:
            ValueError: `role` isn't `"user"` or `"assistant"`, or `text` is blank.
            TypeError: `text` isn't a `str`.
        """
        if self.role not in ("user", "assistant"):
            raise ValueError(
                "a message can only have a 'user' or 'assistant' role, "
                f"got {self.role!r}"
            )
        object.__setattr__(
            self, "text", to_stripped_str(self.text, name="a message's text")
        )


@dataclass(frozen=True, kw_only=True)
class LlmResponse:
    """A text reply from an LLM.

    Attributes:
        text: What the model wrote. It may be empty or cut off.
        reached_output_limit: Whether the text was cut off at `max_output_tokens`.
        seconds: How long the call took, including any time the server spent queueing it
            or loading the model. Ignored when responses are compared.
    """

    text: str
    reached_output_limit: bool
    seconds: float = field(compare=False)


@dataclass(frozen=True, kw_only=True)
class StructuredResponse[T]:
    """A reply from an LLM, read as the type asked for.

    Attributes:
        value: The reply, as an instance of that type.
        seconds: How long the call took, including any time the server spent queueing it
            or loading the model. Ignored when responses are compared.
    """

    value: T
    seconds: float = field(compare=False)


class Llm(ABC):
    """A model that replies to a conversation.

    Call `generate` for text and `generate_structured` for data. Both send one
    conversation and wait for the whole reply.

    To support a new backend, inherit from this class and write `_generate`. An adapter
    must limit how long a call can take, and raise `LlmError` whenever the backend
    fails.

    Example:
        @dataclass(frozen=True, kw_only=True)
        class Verdict:
            offensive: bool

        response = llm.generate_structured(
            [LlmMessage(role="user", text=answer)],
            output_type=Verdict,
            system_prompt=JUDGE_PROMPT,
            max_output_tokens=50,
        )
        if response.value.offensive: ...
    """

    def generate(
        self,
        messages: Sequence[LlmMessage],
        *,
        system_prompt: str,
        max_output_tokens: int,
        temperature: float | None = None,
    ) -> LlmResponse:
        """Return the model's reply to `messages` as text.

        Args:
            messages: The conversation. It starts and ends with a `"user"` message, and
                the roles alternate.
            system_prompt: The instructions for the whole conversation.
            max_output_tokens: The most tokens the model may write. A longer reply is
                cut off there.
            temperature: How varied the reply is, from 0 to 1; 0 is the most
                predictable. None uses the model's default, and is the only choice for a
                model that doesn't accept a temperature.

        Returns:
            The text, whether it was cut off, and how long the call took.

        Raises:
            ValueError: `messages` isn't in the order above, or `max_output_tokens`
                isn't a positive `int`.
            LlmError: The model gave no usable reply: the server failed or took too
                long, or the model refused.
        """
        _check_messages(messages)
        check_positive_int(max_output_tokens, name="max_output_tokens")
        return self._generate(
            messages,
            system_prompt=system_prompt,
            max_output_tokens=max_output_tokens,
            temperature=temperature,
            output_schema=None,
        )

    def generate_structured[T](
        self,
        messages: Sequence[LlmMessage],
        *,
        output_type: type[T],
        system_prompt: str,
        max_output_tokens: int,
        temperature: float | None = None,
    ) -> StructuredResponse[T]:
        """Return the model's reply to `messages` as an `output_type`.

        Show the JSON form in the prompt, e.g. `{"offensive": true}`. The model may not
        see it otherwise, and its replies are then worse.

        Args:
            messages: The conversation. It starts and ends with a `"user"` message, and
                the roles alternate.
            output_type: A dataclass. Its fields can be `str`, `int`, `bool`, a
                `Literal` of strings, another such dataclass, or a `list[X]` or
                `tuple[X, ...]` of these. The reply must give every field, even one with
                a default. A type can't contain itself.
            system_prompt: The instructions for the whole conversation.
            max_output_tokens: The most tokens the model may write. A reply that reaches
                it can't be used, so leave some room.
            temperature: How varied the reply is, from 0 to 1; 0 is the most
                predictable. None uses the model's default, and is the only choice for a
                model that doesn't accept a temperature.

        Returns:
            The value, and how long the call took.

        Raises:
            ValueError: `messages` isn't in the order above, or `max_output_tokens`
                isn't a positive `int`.
            TypeError: `output_type` isn't a dataclass, or has a field of another type.
            LlmOutputError: The reply was cut off, isn't JSON or doesn't fit the type.
                It's a kind of `LlmError`.
            LlmError: The model gave no usable reply: the server failed or took too
                long, or the model refused.
            Exception: Any error `output_type` raises itself when it's built.
        """
        _check_messages(messages)
        check_positive_int(max_output_tokens, name="max_output_tokens")
        llm_response = self._generate(
            messages,
            system_prompt=system_prompt,
            max_output_tokens=max_output_tokens,
            temperature=temperature,
            output_schema=json_schema_of(output_type),
        )
        if llm_response.reached_output_limit:
            raise LlmOutputError(f"the reply was cut off at {max_output_tokens} tokens")
        return StructuredResponse(
            value=parse_text(llm_response.text, output_type=output_type),
            seconds=llm_response.seconds,
        )

    @abstractmethod
    def _generate(
        self,
        messages: Sequence[LlmMessage],
        *,
        system_prompt: str,
        max_output_tokens: int,
        temperature: float | None,
        output_schema: Mapping[str, object] | None,
    ) -> LlmResponse:
        """Return the backend's reply. This is the one method an adapter writes.

        Args:
            messages: The conversation, already checked.
            system_prompt: The instructions, to put where the backend expects them.
            max_output_tokens: The most tokens the model may write, already checked.
            temperature: How varied the reply is; None for the model's default.
            output_schema: The JSON Schema the reply should follow, or None for free
                text. A backend that can't enforce one may ignore it.

        Returns:
            The text as it came, whether it was cut off, and how long the call took.

        Raises:
            LlmError: The backend gave no usable reply. Chain its own error as the
                cause.
        """


def _check_messages(messages: Sequence[LlmMessage]) -> None:
    """Check that `messages` starts and ends with a user message, the roles alternating.

    Raises:
        ValueError: It's empty, or in another order.
    """
    # Anthropic requires this order. Other servers take more, but models follow it
    # less reliably, and some read a final assistant message as the reply's start
    if not messages:
        raise ValueError("Llm calls require at least one message")
    if messages[0].role != "user":
        raise ValueError(
            f"messages must start with a 'user' message, got {messages[0].role!r}"
        )
    if messages[-1].role != "user":
        raise ValueError(
            f"messages must end with a 'user' message, got {messages[-1].role!r}"
        )
    for previous, message in itertools.pairwise(messages):
        if message.role == previous.role:
            raise ValueError(
                "roles between consecutive messages must alternate "
                "between 'user' and 'assistant'"
            )
