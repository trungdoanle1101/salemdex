"""An LLM adapter for servers offering OpenAI's chat completions endpoint.

Ollama, vLLM, llama.cpp and LM Studio all serve `POST /v1/chat/completions`, so one
adapter runs every local model. It speaks plain HTTP through `httpx` (the
`openai-compatible` extra), not OpenAI's SDK: the SDK follows OpenAI's own API as it
changes, and retries by default, which would push a call past the search's deadline.

Every way the server fails becomes an `LlmError`, so a rewriter falls back instead
of failing the search; the server's own error is chained as the cause. Messages name
status codes and reasons, never the response body, which may quote the prompt.
"""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from types import TracebackType

import httpx

from salemdex_retrieval.checks import (
    check_positive_float,
    to_finite_float,
    to_stripped_str,
)
from salemdex_retrieval.errors import LlmError
from salemdex_retrieval.llms import LlmMessage, LlmResponse
from salemdex_retrieval.llms.protocol import check_messages

_CHAT_COMPLETIONS = "/chat/completions"


class OpenAICompatibleLlm:
    """An LLM served over OpenAI's chat completions endpoint, by a local server or a
    hosted one.

    It holds one HTTP client for every call, so connections are reused; calls from
    several threads at once share it, as the rewrites do. Close it when done, after
    the engine using it: a call after `close` raises `RuntimeError`, which isn't an
    `LlmError`, so a search running then would fail instead of falling back. Nesting
    the engine's `with` inside this one's keeps that order.

    A call is never retried: a search waits for its rewrites only until one deadline,
    which a retry seldom fits, and a failed rewrite already falls back to the query as
    asked.

    Example:
        with OpenAICompatibleLlm(
            model="qwen3:4b-instruct",
            base_url="http://localhost:11434/v1",
            # A little under the engine's rewrite_timeout_seconds, 120 by default
            timeout_seconds=110.0,
        ) as llm:
            hyde = LlmQueryRewriter(
                llm=llm, system_prompt=HYDE_PROMPT, max_output_tokens=300
            )
            with Engine(..., query_rewriters={"hyde": hyde}) as engine:
                ...
    """

    def __init__(
        self,
        *,
        model: str,
        base_url: str,
        timeout_seconds: float,
        api_key: str | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        """Check the settings, so a wrong one stops the app at startup, then open the
        client.

        Unchecked, a setting the server refuses would fail every call, and each search
        would quietly go on without its rewrites.

        Args:
            model: The model's name on the server, e.g. "qwen3:4b-instruct" on Ollama.
            base_url: The server's API root, before `/chat/completions`, with its
                scheme, e.g. "http://localhost:11434/v1".
            timeout_seconds: How long a call may wait at each step (connecting,
                sending, reading), not in all. The server sends nothing until its
                reply is done, so the read covers the whole generation. Set it a
                little under the engine's `rewrite_timeout_seconds`, so a late call
                frees its thread soon after the search stops waiting.
            api_key: Sent as a bearer token, for servers that require one (vLLM,
                LM Studio can); None sends none. Never logged or put in a message.
            transport: How requests are sent; None for the network. Tests pass an
                `httpx.MockTransport` to script the server's responses.

        Raises:
            ValueError: `timeout_seconds` is NaN, infinite or not above 0; `base_url`
                isn't an http or https URL with a host; or `model` or `api_key` is
                empty or only whitespace.
            TypeError: `timeout_seconds` isn't a real number, or `model`, `base_url`
                or `api_key` isn't a `str`.
        """
        timeout_seconds = to_finite_float(timeout_seconds, name="timeout_seconds")
        check_positive_float(timeout_seconds, name="timeout_seconds")
        base_url = to_stripped_str(base_url, name="base_url")
        try:
            url = httpx.URL(base_url)
        except httpx.InvalidURL:
            raise ValueError(f"invalid base_url {base_url!r}")
        if url.scheme not in ("http", "https") or not url.host:
            raise ValueError(
                f"invalid base_url {base_url}; "
                "must start with http:// or https:// and contain a valid host"
            )

        if api_key is not None:
            api_key = to_stripped_str(api_key, name="api_key")

        self._model = to_stripped_str(model, name="model")
        self._client = httpx.Client(
            base_url=base_url,
            timeout=timeout_seconds,
            transport=transport,
            headers={"Authorization": f"Bearer {api_key}"}
            if api_key is not None
            else {},
        )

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
            messages: The conversation, in the order `check_messages` requires.
            system_prompt: The instructions, sent as a first `system` message.
            max_output_tokens: The longest reply, sent as `max_tokens`.
            temperature: Sent when given; left out for the model's default.
            output_schema: Sent as a strict `json_schema` response format when
                given; a server may ignore it, so the caller checks the reply.

        Returns:
            The reply's text, unparsed, whether it stopped at the token limit, and how
            long the request took.

        Raises:
            ValueError: `messages` isn't in the order `check_messages` requires.
            LlmError: The request failed or timed out, the server answered with an
                error status or a response that isn't a chat completion, or the
                model refused or was stopped by a content filter.
            RuntimeError: The LLM is closed.
        """
        check_messages(messages)
        body = _request_body(
            messages,
            model=self._model,
            system_prompt=system_prompt,
            max_output_tokens=max_output_tokens,
            temperature=temperature,
            output_schema=output_schema,
        )
        start = time.perf_counter()
        try:
            response = self._client.post(_CHAT_COMPLETIONS, json=body)
            seconds = time.perf_counter() - start
        except httpx.TimeoutException as error:
            raise LlmError(f"request timed out: {error}") from error
        except httpx.RequestError as error:
            raise LlmError(f"request failed: {error}") from error

        if response.is_error:
            raise LlmError(f"the server answered {response.status_code}")

        try:
            data = response.json()
        except ValueError as error:
            raise LlmError("the server's response isn't JSON") from error

        return _response_from(data, seconds=seconds)

    def close(self) -> None:
        """Close the client and its connections; later calls raise `RuntimeError`."""
        self._client.close()

    def __enter__(self) -> OpenAICompatibleLlm:  # noqa: PYI034
        """Return the LLM, to close when the `with` block ends."""
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Close the LLM, letting any error from the block pass through."""
        self.close()


def _request_body(
    messages: Sequence[LlmMessage],
    *,
    model: str,
    system_prompt: str,
    max_output_tokens: int,
    temperature: float | None,
    output_schema: Mapping[str, object] | None,
) -> dict[str, object]:
    """Return the JSON body of a chat completions request for these arguments."""
    # `max_tokens`, not OpenAI's newer `max_completion_tokens`: the local servers
    # this adapter targets know the first
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            *({"role": m.role, "content": m.text} for m in messages),
        ],
        "max_tokens": max_output_tokens,
        "stream": False,
    }

    if temperature is not None:
        body["temperature"] = temperature

    if output_schema is not None:
        body["response_format"] = {
            "type": "json_schema",
            "json_schema": {
                "name": "reply",
                "schema": output_schema,
                "strict": True,
            },
        }
    return body


def _response_from(data: object, *, seconds: float) -> LlmResponse:
    """Return the reply in a chat completions response, read from its first choice.

    Raises:
        LlmError: `data` isn't a chat completion, the model refused, or its reply
            stopped for a reason other than finishing or reaching the token limit.
    """
    match data:
        # Before the reply's own case: a refusal can come with content too
        case {"choices": [{"message": {"refusal": str()}}, *_]}:
            raise LlmError("the model refused")
        case {
            "choices": [
                {
                    "message": {"content": str() | None as content},
                    "finish_reason": str() as finish_reason,
                },
                *_,
            ]
        }:
            match finish_reason:
                case "stop":
                    reached_output_limit = False
                case "length":
                    reached_output_limit = True
                case "content_filter":
                    raise LlmError("the server's content filter stopped the reply")
                case _:
                    raise LlmError(
                        f"the reply stopped for an unexpected reason: {finish_reason!r}"
                    )
            return LlmResponse(
                text=content if content is not None else "",
                reached_output_limit=reached_output_limit,
                seconds=seconds,
            )
        case _:
            raise LlmError("the server's response isn't a chat completion")
