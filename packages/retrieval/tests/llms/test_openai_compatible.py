"""`OpenAICompatibleLlm`: the request it sends, how it reads every response a server can
give, and its settings, against a scripted server (`httpx.MockTransport`); and a real
server when one is set.

The live tests run only when KB_TEST_LLM_URL names a server's API root and
KB_TEST_LLM_MODEL a model on it, e.g. `http://localhost:11434/v1` and
`qwen3:4b-instruct` on Ollama. They use English text, so any model can run them.
"""

import json
import math
import os
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

import httpx
import pytest

from salemdex_retrieval.errors import LlmError
from salemdex_retrieval.llms.base import Llm, LlmMessage, LlmResponse
from salemdex_retrieval.llms.openai_compatible import OpenAICompatibleLlm
from salemdex_retrieval.rewriters.llm import LlmQueryRewriter

BASE_URL = "http://localhost:11434/v1"
MODEL = "qwen3:4b-instruct"
QUESTION = [LlmMessage(role="user", text="thời hạn nộp hồ sơ")]
SCHEMA = {
    "type": "object",
    "properties": {"queries": {"type": "array", "items": {"type": "string"}}},
    "required": ["queries"],
    "additionalProperties": False,
}


@dataclass(frozen=True, kw_only=True)
class Queries:
    """What `SCHEMA` describes."""

    queries: list[str]


type Handler = Callable[[httpx.Request], httpx.Response]


def completion(
    content: object = "hạn chót nộp hồ sơ", finish_reason: object = "stop"
) -> dict[str, object]:
    """Return a chat completions response with one choice, as servers send it."""
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "model": MODEL,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content, "refusal": None},
                "finish_reason": finish_reason,
            }
        ],
        "usage": {"prompt_tokens": 12, "completion_tokens": 6, "total_tokens": 18},
    }


def answering(body: object, *, status: int = 200) -> Handler:
    """Return a server handler answering every request with `body` as JSON."""
    return lambda request: httpx.Response(status, json=body)


class RecordingServer:
    """A scripted server answering with `handler`, keeping every request it reads."""

    def __init__(self, handler: Handler | None = None) -> None:
        self.handler = handler if handler is not None else answering(completion())
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return self.handler(request)

    @property
    def bodies(self) -> list[dict[str, object]]:
        return [json.loads(request.content) for request in self.requests]


def llm_on(
    handler: Handler,
    *,
    base_url: str = BASE_URL,
    api_key: str | None = None,
    timeout_seconds: float = 5.0,
) -> OpenAICompatibleLlm:
    return OpenAICompatibleLlm(
        model=MODEL,
        base_url=base_url,
        timeout_seconds=timeout_seconds,
        api_key=api_key,
        transport=httpx.MockTransport(handler),
    )


def ask(llm: Llm, **settings: object) -> LlmResponse:
    """Send `QUESTION` to `llm`: typed as `Llm`, so mypy checks the adapter fits."""
    return llm.generate(
        QUESTION,
        system_prompt="Reword it.",
        max_output_tokens=100,
        **settings,  # type: ignore[arg-type]
    )


# The request


def test_a_call_posts_the_conversation_after_the_system_prompt_to_chat_completions() -> (
    None
):
    server = RecordingServer()

    ask(llm_on(server))

    (request,) = server.requests
    assert request.method == "POST"
    assert str(request.url) == f"{BASE_URL}/chat/completions"
    assert server.bodies == [
        {
            "model": MODEL,
            "messages": [
                {"role": "system", "content": "Reword it."},
                {"role": "user", "content": "thời hạn nộp hồ sơ"},
            ],
            "max_tokens": 100,
            "stream": False,
        }
    ]


def test_a_base_url_ending_in_a_slash_reaches_the_same_endpoint() -> None:
    server = RecordingServer()

    ask(llm_on(server, base_url=f"{BASE_URL}/"))

    assert str(server.requests[0].url) == f"{BASE_URL}/chat/completions"


def test_a_few_shot_conversation_keeps_its_order_and_roles() -> None:
    server = RecordingServer()
    few_shot = [
        LlmMessage(role="user", text="example"),
        LlmMessage(role="assistant", text="reworded example"),
        LlmMessage(role="user", text="question"),
    ]

    llm_on(server).generate(few_shot, system_prompt="Reword it.", max_output_tokens=10)

    assert server.bodies[0]["messages"] == [
        {"role": "system", "content": "Reword it."},
        {"role": "user", "content": "example"},
        {"role": "assistant", "content": "reworded example"},
        {"role": "user", "content": "question"},
    ]


def test_a_temperature_is_sent_when_given() -> None:
    server = RecordingServer()

    ask(llm_on(server), temperature=0.0)

    assert server.bodies[0]["temperature"] == 0.0


def test_a_schema_is_sent_as_a_strict_json_schema_response_format() -> None:
    server = RecordingServer()

    server.handler = answering(completion('{"queries": ["hạn chót"]}'))
    llm_on(server).generate_structured(
        QUESTION, output_type=Queries, system_prompt="Reword it.", max_output_tokens=100
    )

    assert server.bodies[0]["response_format"] == {
        "type": "json_schema",
        "json_schema": {"name": "reply", "schema": SCHEMA, "strict": True},
    }


def test_an_api_key_is_sent_as_a_bearer_token() -> None:
    server = RecordingServer()

    ask(llm_on(server, api_key=" secret-key "))

    assert server.requests[0].headers["Authorization"] == "Bearer secret-key"


def test_without_an_api_key_no_authorization_is_sent() -> None:
    server = RecordingServer()

    ask(llm_on(server))

    assert "Authorization" not in server.requests[0].headers


def test_the_timeout_bounds_every_step_of_a_request() -> None:
    server = RecordingServer()

    ask(llm_on(server, timeout_seconds=7))

    assert server.requests[0].extensions["timeout"] == {
        "connect": 7.0,
        "read": 7.0,
        "write": 7.0,
        "pool": 7.0,
    }


def test_messages_out_of_order_are_refused_before_anything_is_sent() -> None:
    server = RecordingServer()
    ending_with_the_model = [
        LlmMessage(role="user", text="question"),
        LlmMessage(role="assistant", text="answer"),
    ]

    with pytest.raises(ValueError, match="end with a 'user' message"):
        llm_on(server).generate(
            ending_with_the_model, system_prompt="", max_output_tokens=10
        )

    assert server.requests == []


# The reply


def test_a_finished_reply_is_its_text() -> None:
    reply = ask(llm_on(answering(completion("hạn chót nộp hồ sơ"))))

    assert reply.text == "hạn chót nộp hồ sơ"
    assert not reply.reached_output_limit


def test_a_reply_stopped_at_the_token_limit_says_so() -> None:
    reply = ask(llm_on(answering(completion("hạn ch", finish_reason="length"))))

    assert reply.text == "hạn ch"
    assert reply.reached_output_limit


def test_a_reply_says_how_long_the_server_took(monkeypatch: pytest.MonkeyPatch) -> None:
    # A clock that moves only while the server works, so the time is exact
    now = 100.0
    monkeypatch.setattr(time, "perf_counter", lambda: now)

    def slow_server(request: httpx.Request) -> httpx.Response:
        nonlocal now
        now += 3.0
        return httpx.Response(200, json=completion())

    llm = llm_on(slow_server)

    # Each reply has its own time, not the time since the first call
    assert [ask(llm).seconds, ask(llm).seconds] == [3.0, 3.0]


def test_a_reply_without_content_is_empty_text() -> None:
    assert ask(llm_on(answering(completion(None)))).text == ""


def test_the_text_is_given_unparsed_and_unstripped_for_the_caller_to_check() -> None:
    text = '\n{"queries": ["a"]} '

    assert ask(llm_on(answering(completion(text)))).text == text


def test_only_the_first_choice_is_read() -> None:
    body = completion("first")
    choices = body["choices"]
    assert isinstance(choices, list)
    choices.append({"message": {"content": "second"}, "finish_reason": "stop"})

    assert ask(llm_on(answering(body))).text == "first"


# How the server fails


def refusal() -> dict[str, object]:
    body = completion(None)
    choices = body["choices"]
    assert isinstance(choices, list)
    choices[0]["message"]["refusal"] = "I can't help with that."
    return body


def body_where(choices: object) -> dict[str, object]:
    return {"id": "chatcmpl-1", "choices": choices}


def raising(error: type[httpx.RequestError], message: str) -> Handler:
    def handler(request: httpx.Request) -> httpx.Response:
        raise error(message, request=request)

    return handler


FAILED_RESPONSES = [
    pytest.param(answering(refusal()), "refused", id="a refusal"),
    pytest.param(
        answering(completion(finish_reason="content_filter")),
        "content filter",
        id="a content filter",
    ),
    pytest.param(
        answering(completion(finish_reason="tool_calls")),
        "unexpected reason: 'tool_calls'",
        id="another finish reason",
    ),
    pytest.param(
        answering(completion(finish_reason=None)), "chat completion", id="no reason"
    ),
    pytest.param(answering([completion()]), "chat completion", id="a list"),
    pytest.param(answering({"id": "x"}), "chat completion", id="no choices"),
    pytest.param(answering(body_where([])), "chat completion", id="empty choices"),
    pytest.param(answering(body_where("abc")), "chat completion", id="choices a str"),
    pytest.param(
        answering(body_where([{"finish_reason": "stop"}])),
        "chat completion",
        id="no message",
    ),
    pytest.param(answering(completion(42)), "chat completion", id="content a number"),
    pytest.param(
        lambda request: httpx.Response(200, text="<html>Bad gateway</html>"),
        "isn't JSON",
        id="an HTML page",
    ),
    pytest.param(
        lambda request: httpx.Response(200, content=b"\xff\xfe\xfa"),
        "isn't JSON",
        id="not UTF-8",
    ),
    pytest.param(answering({"error": "model not found"}, status=404), "404", id="404"),
    pytest.param(
        answering({"error": "prompt too long"}, status=400),
        "400",
        id="400, as for a prompt too long",
    ),
    pytest.param(answering({"error": "overloaded"}, status=503), "503", id="503"),
    pytest.param(
        raising(httpx.ConnectError, "Connection refused"),
        "Connection refused",
        id="no server",
    ),
    pytest.param(
        raising(httpx.ReadTimeout, "timed out"), "timed out", id="a read timeout"
    ),
    pytest.param(
        raising(httpx.RemoteProtocolError, "Server disconnected"),
        "Server disconnected",
        id="the server dropping the connection",
    ),
]


@pytest.mark.parametrize(("handler", "message"), FAILED_RESPONSES)
def test_every_way_the_server_fails_is_an_llm_error(
    handler: Handler, message: str
) -> None:
    with pytest.raises(LlmError, match=message):
        ask(llm_on(handler))


def test_a_failed_request_is_chained_as_the_cause() -> None:
    with pytest.raises(LlmError) as raised:
        ask(llm_on(raising(httpx.ConnectError, "Connection refused")))

    assert isinstance(raised.value.__cause__, httpx.ConnectError)


def test_an_error_response_body_stays_out_of_the_message_as_it_may_quote_the_prompt() -> (
    None
):
    body = {"error": "cannot read 'thời hạn nộp hồ sơ': context too long"}

    with pytest.raises(LlmError) as raised:
        ask(llm_on(answering(body, status=400)))

    assert "thời hạn" not in str(raised.value)


def test_an_error_that_isnt_the_servers_is_a_bug_and_passes_through() -> None:
    def buggy(request: httpx.Request) -> httpx.Response:
        raise KeyError("bug")

    with pytest.raises(KeyError, match="bug"):
        ask(llm_on(buggy))


# Sharing and closing


def test_calls_from_several_threads_at_once_share_one_client() -> None:
    callers = 8
    # Every request waits until all have arrived, so they are in flight together
    barrier = threading.Barrier(callers, timeout=5.0)

    def echo(request: httpx.Request) -> httpx.Response:
        barrier.wait()
        question = json.loads(request.content)["messages"][-1]["content"]
        return httpx.Response(200, json=completion(f"reply to {question}"))

    llm = llm_on(echo)
    replies: dict[int, str] = {}

    def call(number: int) -> None:
        reply = llm.generate(
            [LlmMessage(role="user", text=f"question {number}")],
            system_prompt="Answer.",
            max_output_tokens=10,
        )
        replies[number] = reply.text

    threads = [threading.Thread(target=call, args=(n,)) for n in range(callers)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert replies == {n: f"reply to question {n}" for n in range(callers)}


def test_a_closed_llm_refuses_calls() -> None:
    llm = llm_on(RecordingServer())

    llm.close()

    with pytest.raises(RuntimeError, match="closed"):
        ask(llm)


def test_an_llm_closes_when_its_with_block_ends() -> None:
    with llm_on(RecordingServer()) as llm:
        assert ask(llm).text == "hạn chót nộp hồ sơ"

    with pytest.raises(RuntimeError, match="closed"):
        ask(llm)


def test_an_error_inside_an_llms_with_block_passes_through() -> None:
    with pytest.raises(KeyError, match="bug"), llm_on(RecordingServer()):
        raise KeyError("bug")


# Its settings


def build(**settings: object) -> OpenAICompatibleLlm:
    """Return an LLM built with `settings` over working ones."""
    return OpenAICompatibleLlm(
        **{  # type: ignore[arg-type]
            "model": MODEL,
            "base_url": BASE_URL,
            "timeout_seconds": 5.0,
            "transport": httpx.MockTransport(RecordingServer()),
            **settings,
        }
    )


@pytest.mark.parametrize(
    ("timeout", "error"),
    [
        pytest.param(0.0, ValueError, id="zero"),
        pytest.param(-1.0, ValueError, id="negative"),
        pytest.param(math.nan, ValueError, id="NaN"),
        pytest.param(math.inf, ValueError, id="infinite"),
        pytest.param("5", TypeError, id="a str"),
        pytest.param(True, TypeError, id="a bool"),
    ],
)
def test_a_timeout_that_isnt_a_positive_finite_number_is_refused(
    timeout: object, error: type[Exception]
) -> None:
    with pytest.raises(error, match="timeout_seconds"):
        build(timeout_seconds=timeout)


@pytest.mark.parametrize(
    "base_url",
    [
        pytest.param("localhost:11434/v1", id="no scheme"),
        pytest.param("ftp://localhost/v1", id="another scheme"),
        pytest.param("http:///v1", id="no host"),
        pytest.param("http://[::1", id="malformed"),
        pytest.param("  ", id="empty"),
    ],
)
def test_a_base_url_that_isnt_http_or_https_with_a_host_is_refused(
    base_url: str,
) -> None:
    with pytest.raises(ValueError, match="base_url"):
        build(base_url=base_url)


@pytest.mark.parametrize(
    "base_url",
    [
        "https://llm.example.org/v1",
        "http://127.0.0.1:8000/v1",
        f"  {BASE_URL}\n",
    ],
)
def test_an_http_or_https_base_url_is_taken(base_url: str) -> None:
    server = RecordingServer()

    ask(build(base_url=base_url, transport=httpx.MockTransport(server)))

    assert str(server.requests[0].url).endswith("/v1/chat/completions")


@pytest.mark.parametrize(
    ("setting", "value", "error"),
    [
        pytest.param("model", "  ", ValueError, id="an empty model"),
        pytest.param("model", None, TypeError, id="no model"),
        pytest.param("base_url", None, TypeError, id="no base_url"),
        pytest.param("api_key", " ", ValueError, id="an empty api_key"),
    ],
)
def test_a_text_setting_without_text_is_refused(
    setting: str, value: object, error: type[Exception]
) -> None:
    with pytest.raises(error, match=setting):
        build(**{setting: value})


# A real server

LIVE_URL = os.environ.get("KB_TEST_LLM_URL")
LIVE_MODEL = os.environ.get("KB_TEST_LLM_MODEL")

needs_server = pytest.mark.skipif(
    LIVE_URL is None or LIVE_MODEL is None,
    reason="KB_TEST_LLM_URL and KB_TEST_LLM_MODEL are not both set",
)


@pytest.fixture
def live_llm() -> OpenAICompatibleLlm:
    assert LIVE_URL is not None
    assert LIVE_MODEL is not None
    return OpenAICompatibleLlm(
        model=LIVE_MODEL, base_url=LIVE_URL, timeout_seconds=120.0
    )


@needs_server
def test_a_real_server_replies_with_text(live_llm: OpenAICompatibleLlm) -> None:
    with live_llm:
        reply = live_llm.generate(
            [LlmMessage(role="user", text="What is the capital of France?")],
            system_prompt="Answer in one short sentence.",
            max_output_tokens=100,
            temperature=0.0,
        )

    assert reply.text.strip()
    assert not reply.reached_output_limit


@needs_server
def test_a_real_server_says_when_a_reply_reaches_the_token_limit(
    live_llm: OpenAICompatibleLlm,
) -> None:
    with live_llm:
        reply = live_llm.generate(
            [LlmMessage(role="user", text="Count from 1 to 100, one per line.")],
            system_prompt="Do as asked.",
            max_output_tokens=5,
            temperature=0.0,
        )

    assert reply.reached_output_limit


@needs_server
def test_a_real_server_keeps_to_the_schema(live_llm: OpenAICompatibleLlm) -> None:
    with live_llm:
        reply = live_llm.generate_structured(
            [LlmMessage(role="user", text="how to renew a driving licence")],
            output_type=Queries,
            system_prompt="Give three rewordings of the question.",
            max_output_tokens=300,
            temperature=0.0,
        )

    # A reply that didn't fit would have raised `LlmOutputError`
    assert reply.value.queries


@needs_server
def test_the_rewriters_run_on_a_real_server(live_llm: OpenAICompatibleLlm) -> None:
    question = "how to renew a driving licence"
    with live_llm:
        hyde = LlmQueryRewriter(
            llm=live_llm,
            system_prompt=(
                "Write a short passage that answers the question, "
                'as JSON: {"queries": ["..."]}.'
            ),
            max_output_tokens=300,
            max_queries=1,
        )
        rewordings = LlmQueryRewriter(
            llm=live_llm,
            system_prompt=(
                "Give three rewordings of the question, "
                'as JSON: {"queries": ["...", "...", "..."]}.'
            ),
            max_output_tokens=300,
            max_queries=3,
        )

        passages = hyde.rewrite(question)
        queries = rewordings.rewrite(question)

    assert passages
    assert queries
