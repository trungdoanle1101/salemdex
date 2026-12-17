"""The interface every LLM adapter implements, and the check of what is sent to it.

An LLM writes text: a rewrite of the query, a list of rewordings, later a grade or an
answer. The app supplies it as an adapter, a client for a local server (Ollama, vLLM,
llama.cpp) or a hosted model, speaking plain data only. The engine never calls it:
role adapters do, each filling a role the engine knows (a `QueryRewriter`, say) with
an LLM and a prompt the app writes in its own language. So the prompts, and what
counts as a usable reply, stay with the roles, and the protocol asks only what every
backend can do.
"""

import itertools
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal, Protocol

from salemdex_retrieval.checks import to_stripped_str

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
        text: The model's output, unparsed and unchecked: with an `output_schema`,
            the JSON as text, for the caller to parse. It may be empty, or cut off
            when `reached_output_limit`.
        reached_output_limit: Whether the model stopped at `max_output_tokens`
            instead of finishing. A cut-off passage may still serve; cut-off JSON
            won't parse, and saying so points at the fix, a higher limit.
        seconds: How long the caller waited for the reply, measured by the adapter:
            the model's own work, and any time the server spent loading it or
            queueing the call. Left out when replies are compared: the same reply
            never takes exactly the same time twice.
    """

    text: str
    reached_output_limit: bool
    seconds: float = field(compare=False)


class Llm(Protocol):
    """A model writing a reply to a conversation, following the app's instructions.

    The app implements it, for a local server or a hosted model; role adapters call
    it, never the engine. One call sends one conversation and blocks until the reply:
    running calls at once is the caller's pool's job. Each call must bound its own
    time with a timeout near the caller's deadline, since a call past that deadline
    keeps its thread until it ends.

    It asks only what every supported backend can do: no streaming, tools or images.
    An adapter maps the arguments to its backend's (the system prompt as Anthropic's
    `system` parameter or a first `system` message, the schema to its
    structured-output option), and raises `LlmError` for every way the backend fails,
    so a role adapter catches one error.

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
        output_schema: Mapping[str, object] | None = None,
    ) -> LlmResponse:
        """Return the model's reply to `messages`, following `system_prompt`.

        Args:
            messages: The conversation, in the order `check_messages` requires:
                starting and ending with a `"user"` message, the roles alternating.
            system_prompt: The app's instructions for the whole conversation, in its
                own language: what to write, and in what form.
            max_output_tokens: The most tokens the model may write, counted in its own
                tokens. The backend stops it there, and the reply says so.
            temperature: How varied the output is, from 0, the most predictable; None
                for the model's default. None is the portable choice: some backends
                refuse the setting entirely (current Claude models answer any
                temperature with a 400), and the others take different ranges
                (OpenAI-compatible servers up to 2). When given, keep to 0-1.
            output_schema: A plain JSON Schema for the backend to constrain the
                output to, which each adapter wraps as its backend expects; None for
                free text. Keep to what every backend supports: `object`, `array`,
                `string`, `integer`, `enum`, `required` and
                `additionalProperties: false`. Counts, lengths and uniqueness may be
                ignored, so the caller checks them. Even then the output may not fit:
                a server can ignore the schema, and a cut-off reply doesn't parse.

        Returns:
            The reply: its text, unparsed, whether it was cut off, and how long it
            took.

        Raises:
            ValueError: `messages` isn't in the order above.
            LlmError: The backend gave no usable reply: it couldn't be reached,
                answered with an error, took longer than the adapter's timeout or
                refused, or the prompt is longer than the model's window. The
                backend's own error is chained as the cause.
        """
        ...


def check_messages(messages: Sequence[LlmMessage]) -> None:
    """Check that `messages` is a conversation every backend accepts.

    Adapters call it before sending. The conversation starts with a `"user"` message,
    as Anthropic requires, and ends with one, so the model replies to it: a final
    `"assistant"` message would be taken for the start of the reply (prefill), which
    not every backend supports. The roles alternate, as Anthropic requires;
    OpenAI-compatible servers take other orders, but models follow them unreliably.

    Args:
        messages: The conversation an adapter is about to send.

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
