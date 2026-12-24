"""A fake LLM for tests, which gives scripted replies and records each call.

Use it to test how code handles each kind of reply: a good one, one that can't be read,
one cut off, or a failure.
"""

import threading
from collections import deque
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import assert_never

from salemdex_retrieval.llms.base import Llm, LlmMessage, LlmResponse

# One scripted reply: a text the model finished, a whole response (to set
# `reached_output_limit` or `seconds`), or an exception to raise, such as `LlmError`
type ScriptedReply = str | LlmResponse | Exception


@dataclass(frozen=True, kw_only=True)
class LlmCall:
    """One call a `FakeLlm` received.

    Attributes:
        messages: The conversation.
        system_prompt: The instructions.
        max_output_tokens: The token limit.
        temperature: The temperature; None for the model's default.
        output_schema: The JSON Schema; None for free text.
    """

    messages: tuple[LlmMessage, ...]
    system_prompt: str
    max_output_tokens: int
    temperature: float | None
    output_schema: Mapping[str, object] | None


class FakeLlm(Llm):
    """An LLM that gives scripted replies, one per call, in order.

    A `str` is returned as a finished reply that took 0 seconds, an `LlmResponse` as it
    is, and an exception is raised. A call with no reply left raises `AssertionError`.

    `calls` holds every call received, in order. A call refused for its messages or
    token limit isn't recorded and uses no reply.

    Several threads can call it safely, but which call gets which reply then depends on
    timing. Give each thread its own fake if that matters.

    Example:
        llm = FakeLlm(['{"queries": ["thời hạn nộp hồ sơ"]}', LlmError("unreachable")])
    """

    def __init__(self, replies: Iterable[ScriptedReply]) -> None:
        """Build the fake.

        Args:
            replies: The replies to give, one for each call expected.
        """
        self._replies: deque[ScriptedReply] = deque(replies)
        self._lock = threading.Lock()
        self.calls: list[LlmCall] = []

    def _generate(
        self,
        messages: Sequence[LlmMessage],
        *,
        system_prompt: str,
        max_output_tokens: int,
        temperature: float | None,
        output_schema: Mapping[str, object] | None,
    ) -> LlmResponse:
        """Record the call and give the next reply.

        Raises:
            AssertionError: No reply is left.
            Exception: The next reply is an exception.
        """
        with self._lock:
            self.calls.append(
                LlmCall(
                    messages=tuple(messages),
                    system_prompt=system_prompt,
                    max_output_tokens=max_output_tokens,
                    temperature=temperature,
                    output_schema=output_schema,
                )
            )
            if not self._replies:
                raise AssertionError(
                    f"the fake LLM has no reply left for call {len(self.calls)}"
                )
            reply = self._replies.popleft()

        match reply:
            case str():
                return LlmResponse(text=reply, reached_output_limit=False, seconds=0.0)
            case LlmResponse():
                return reply
            case Exception():
                raise reply
            case _:
                assert_never(reply)
