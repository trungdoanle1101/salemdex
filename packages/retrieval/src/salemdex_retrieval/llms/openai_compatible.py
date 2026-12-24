"""An LLM adapter for servers with OpenAI's chat completions endpoint.

Ollama, vLLM, llama.cpp and LM Studio all have one. The adapter calls it over plain HTTP
and needs the `openai-compatible` extra.

Error messages give status codes and reasons, never the server's response, which may
quote the prompt.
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
from salemdex_retrieval.llms.base import Llm

_CHAT_COMPLETIONS = "/chat/completions"


class OpenAICompatibleLlm(Llm):
    """An LLM behind OpenAI's chat completions endpoint, on a local or hosted server.

    Several threads can share one. Failed calls aren't retried. Close it once nothing
    uses it any more: a later call raises `RuntimeError`.

    Example:
        with OpenAICompatibleLlm(
            model="qwen3:4b-instruct",
            base_url="http://localhost:11434/v1",
            timeout_seconds=110.0,
        ) as llm:
            response = llm.generate(
                [LlmMessage(role="user", text="…")],
                system_prompt=SUMMARY_PROMPT,
                max_output_tokens=300,
            )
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
        """Check the settings and open the HTTP client. The server isn't contacted yet.

        Args:
            model: The model's name on the server, e.g. "qwen3:4b-instruct" on Ollama.
            base_url: The server's address, up to but not including `/chat/completions`,
                e.g. "http://localhost:11434/v1".
            timeout_seconds: How long to wait at each step: connecting, sending and
                reading. Reading covers the whole time the model writes.
            api_key: Sent as a bearer token; None for a server that needs none. It never
                appears in logs or error messages.
            transport: How requests are sent; None for the network. Tests can pass an
                `httpx.MockTransport`.

        Raises:
            ValueError: `timeout_seconds` isn't a finite number above 0, `base_url`
                isn't an http or https URL with a host, or `model` or `api_key` is
                blank.
            TypeError: `timeout_seconds` isn't a number, or another setting isn't a
                `str`.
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

    def _generate(
        self,
        messages: Sequence[LlmMessage],
        *,
        system_prompt: str,
        max_output_tokens: int,
        temperature: float | None,
        output_schema: Mapping[str, object] | None,
    ) -> LlmResponse:
        """Send the conversation to the server and return its reply.

        Args:
            messages: The conversation, already checked.
            system_prompt: The instructions, sent as a first `system` message.
            max_output_tokens: The token limit, sent as `max_tokens`.
            temperature: The temperature; not sent when None.
            output_schema: The JSON Schema, sent as a strict `json_schema` response
                format; not sent when None.

        Returns:
            The text, whether it was cut off, and how long the request took.

        Raises:
            LlmError: The request failed or timed out, the server answered with an error
                or something that isn't a chat completion, or the model refused or was
                stopped by a content filter.
            RuntimeError: The LLM is closed.
        """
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
        """Close the HTTP client. Later calls raise `RuntimeError`."""
        self._client.close()

    def __enter__(self) -> OpenAICompatibleLlm:  # noqa: PYI034
        """Return the LLM, which closes when the `with` block ends."""
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Close the LLM. An error from the block still passes through."""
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
    """Return the JSON body of a chat completions request."""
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
    """Return the reply held in a chat completions response.

    Raises:
        LlmError: `data` isn't a chat completion, the model refused, or the reply
            stopped for an unexpected reason.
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
