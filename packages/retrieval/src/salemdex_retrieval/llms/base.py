"""The base class of every LLM adapter: what callers use, and what an adapter writes.

An LLM writes text: a rewrite of the query, a list of rewordings, later a grade or an
answer. The app supplies it as an adapter, a client for a local server (Ollama, vLLM,
llama.cpp) or a hosted model, speaking plain data only. The engine never calls it:
role adapters do, each filling a role the engine knows (a `QueryRewriter`, say) with
an LLM and a prompt the app writes in its own language. So the prompts stay with the
roles, and an adapter is asked only for what every backend can do.
"""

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
    """One turn of the conversation sent to an LLM.

    Attributes:
        role: Who said it: `"user"` for input the model answers (the query, a passage
            to judge), `"assistant"` for what the model said before, its earlier
            replies or a few-shot answer written for it, which it continues in the
            same form.
        text: What was said, without whitespace at either end; not empty.
    """

    role: MessageRole
    text: str

    def __post_init__(self) -> None:
        """Check the role and strip the text.

        Raises:
            ValueError: `role` isn't `"user"` or `"assistant"`, or `text` is empty or
                only whitespace.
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
    """What an LLM wrote in one call.

    Attributes:
        text: The model's output, unchecked. It may be empty, or cut off when
            `reached_output_limit`.
        reached_output_limit: Whether the model stopped at `max_output_tokens`
            instead of finishing. A cut-off text may still serve, so the caller
            decides.
        seconds: How long the caller waited for the reply, measured by the adapter:
            the model's own work, and any time the server spent loading it or
            queueing the call. Left out when replies are compared: the same reply
            never takes exactly the same time twice.
    """

    text: str
    reached_output_limit: bool
    seconds: float = field(compare=False)


@dataclass(frozen=True, kw_only=True)
class StructuredResponse[T]:
    """What an LLM replied in one call, read as the type asked for.

    There's one only for a finished reply that fits the type; any other raises.

    Attributes:
        value: The reply, as an instance of the type.
        seconds: How long the caller waited, as `LlmResponse.seconds`. Left out when
            responses are compared.
    """

    value: T
    seconds: float = field(compare=False)


class Llm(ABC):
    """A model writing a reply to a conversation, following the app's instructions.

    Callers use `generate` for text and `generate_structured` for data. An adapter, for
    a local server or a hosted model, inherits from it and writes only `_generate`:
    checking the messages, and turning a type into a schema and a reply into a value,
    are the same for every backend, so they're done here once.

    Role adapters call it, never the engine. One call sends one conversation and blocks until the reply:
    running calls at once is the caller's pool's job. Each call must bound its own
    time with a timeout near the caller's deadline, since a call past that deadline
    keeps its thread until it ends.

    It asks only what every supported backend can do: no streaming, tools or images.
    An adapter maps the arguments to its backend's (the system prompt as Anthropic's
    `system` parameter or a first `system` message, the schema to its
    structured-output option), and raises `LlmError` for every way the backend fails,
    so a role adapter catches one error.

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

    Nothing here names the model, as with `DenseEmbedder`: the app chooses one for
    each role and records it.
    """

    def generate(
        self,
        messages: Sequence[LlmMessage],
        *,
        system_prompt: str,
        max_output_tokens: int,
        temperature: float | None = None,
    ) -> LlmResponse:
        """Return the model's reply to `messages` as text, following `system_prompt`.

        Args:
            messages: The conversation, starting and ending with a `"user"`
                message, the roles alternating.
            system_prompt: The app's instructions for the whole conversation, in its
                own language: what to write, and in what form.
            max_output_tokens: The most tokens the model may write, counted in its own
                tokens. The backend stops it there, and the reply says so.
            temperature: How varied the output is, from 0, the most predictable; None
                for the model's default. None is the portable choice: some backends
                refuse the setting entirely (current Claude models answer any
                temperature with a 400), and the others take different ranges
                (OpenAI-compatible servers up to 2). When given, keep to 0-1.

        Returns:
            The reply: its text, whether it was cut off, and how long it took.

        Raises:
            ValueError: `messages` isn't in the order above, or `max_output_tokens`
                isn't a positive `int`.
            LlmError: The backend gave no usable reply: it couldn't be reached,
                answered with an error, took longer than the adapter's timeout or
                refused, or the prompt is longer than the model's window. The
                backend's own error is chained as the cause.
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

        The backend is asked to keep its output to the type's JSON form, and the reply
        is checked anyway, since a server may ignore that. Show the form in the prompt
        too, e.g. `{"offensive": true}`: a server may hold the model to it without
        telling it (Ollama does), and a model that doesn't know it can choose worse, or
        write only spaces until it reaches the limit.

        Args:
            messages: The conversation, as for `generate`.
            output_type: A dataclass whose fields are `str`, `int`, `bool`, a `Literal`
                of strings, other such dataclasses, or a `list[X]` or `tuple[X, ...]`
                of any of these. Every field must be in the
                reply, one with a default too. It can't contain itself. Check what the
                type can't say (counts, lengths) on the value returned: an error its
                own `__post_init__` raises isn't turned into an `LlmError`.
            system_prompt: The app's instructions, as for `generate`.
            max_output_tokens: The most tokens the model may write. A reply reaching
                it is refused, so leave room for the longest one.
            temperature: How varied the output is, as for `generate`.

        Returns:
            The value and how long it took.

        Raises:
            ValueError: `messages` isn't in the order `generate` requires, or
                `max_output_tokens` isn't a positive `int`.
            TypeError: `output_type` isn't a dataclass, or has a field of another
                type; raised before the model is called.
            LlmOutputError: The reply was cut off, isn't JSON or doesn't fit the type.
                It's an `LlmError`, so catching that covers both.
            LlmError: The backend gave no usable reply, as for `generate`.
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
        """Return the backend's reply: the one method an adapter writes.

        Args:
            messages: The conversation, already checked: it starts and ends with a
                `"user"` message, the roles alternating.
            system_prompt: The instructions, placed where the backend expects them.
            max_output_tokens: The limit the backend must stop the model at, already
                checked: at least 1.
            temperature: Sent when given; None leaves the model's default.
            output_schema: A JSON Schema to constrain the output to, wrapped as the
                backend expects; None for free text. It uses `object`, `array`,
                `string`, `integer`, `boolean`, `enum`, `required` and
                `additionalProperties: false` only. A backend that can't constrain its
                output may ignore it: the reply is checked afterwards.

        Returns:
            The reply: its text as it came, whether it was cut off, and how long the
            call took, measured here.

        Raises:
            LlmError: The backend gave no usable reply, for any reason, with its own
                error chained as the cause.
        """


def _check_messages(messages: Sequence[LlmMessage]) -> None:
    """Check that `messages` is a conversation every backend accepts.

    The conversation starts with a `"user"` message,
    as Anthropic requires, and ends with one, so the model replies to it: a final
    `"assistant"` message would be taken for the start of the reply (prefill), which
    not every backend supports. The roles alternate, as Anthropic requires;
    OpenAI-compatible servers take other orders, but models follow them unreliably.

    Args:
        messages: The conversation about to be sent.

    Raises:
        ValueError: `messages` is empty, starts or ends with an `"assistant"`
            message, or holds two messages of one role in a row.
    """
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
