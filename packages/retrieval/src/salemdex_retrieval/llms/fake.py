"""A scripted LLM for tests: it gives the replies it was handed, in order, and records
each call.

It needs no server, network or model, so a role adapter's tests can pin what it does
with every kind of reply: a good one, output that doesn't parse, output cut off at the
token limit, or the backend failing (`LlmError`). How good a model's texts are is
evaluation's concern, not these tests'.
"""

import threading
from collections import deque
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import assert_never

from salemdex_retrieval.llms.protocol import LlmMessage, LlmResponse, check_messages

# One scripted reply: a text the model finished, a whole response (to set
# `reached_output_limit` or `seconds`), or an exception to raise, such as `LlmError`
type ScriptedReply = str | LlmResponse | Exception


@dataclass(frozen=True, kw_only=True)
class LlmCall:
    """One call a `FakeLlm` received, with its arguments as given.

    Attributes:
        messages: The conversation sent.
        system_prompt: The instructions sent.
        max_output_tokens: The token limit asked for.
        temperature: The temperature asked for; None for the model's default.
        output_schema: The JSON Schema asked for; None for free text.
    """

    messages: tuple[LlmMessage, ...]
    system_prompt: str
    max_output_tokens: int
    temperature: float | None
    output_schema: Mapping[str, object] | None


class FakeLlm:
    """An LLM giving the replies it was handed, one per call, in order.

    Like a real adapter, it checks the messages with `check_messages` before anything
    else. Tests can rely on:

    - the n-th call gets the n-th reply: a `str` as a finished reply that took 0
      seconds, an `LlmResponse` as it is, an exception raised;
    - `calls` holds every call whose messages passed the check, in order; a call
      refused by the check uses no reply;
    - a call with no reply left raises `AssertionError`, so a test calling more often
      than it planned fails loudly instead of being handed something;
    - calls from several threads at once are safe, but which call gets which reply
      then depends on timing: give each role running at once its own fake.

    Example:
        llm = FakeLlm(['["thời hạn nộp hồ sơ"]', LlmError("unreachable")])
    """

    def __init__(self, replies: Iterable[ScriptedReply]) -> None:
        """Hold the replies to give, in order.

        Args:
            replies: One per call expected, in the order the calls come.
        """
        self._replies: deque[ScriptedReply] = deque(replies)
        self._lock = threading.Lock()
        self.calls: list[LlmCall] = []

    def generate(
        self,
        messages: Sequence[LlmMessage],
        *,
        system_prompt: str,
        max_output_tokens: int,
        temperature: float | None = None,
        output_schema: Mapping[str, object] | None = None,
    ) -> LlmResponse:
        """Record the call, then give the next reply.

        Args:
            messages: The conversation, as `Llm.generate` requires.
            system_prompt: The instructions, recorded only.
            max_output_tokens: The token limit, recorded only.
            temperature: The temperature, recorded only.
            output_schema: The JSON Schema, recorded only: the reply is the one
                handed, whether or not it fits.

        Returns:
            The next reply: a `str` as a finished reply, an `LlmResponse` as it is.

        Raises:
            ValueError: `messages` isn't in the order `check_messages` requires.
            AssertionError: No reply is left.
            Exception: The next reply is an exception, such as `LlmError`.
        """
        check_messages(messages)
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
