"""POST /answer and the OpenAI-compatible chat, as a front end such as Open WebUI uses it."""

import json
from collections.abc import Callable, Iterator
from dataclasses import replace

import pytest
from fastapi.testclient import TestClient

from kb_server.api.openai import CUT_OFF_NOTE
from kb_server.app import create_app
from kb_server.domain.collections import Collection
from kb_server.domain.documents import Document
from kb_server.domain.groups import Group
from kb_server.domain.users import User
from kb_server.services.answers import NOTHING_FOUND
from kb_server.services.auth import AuthService
from kb_server.services.search import SearchService
from kb_server.storage.repositories.collections import CollectionRepository
from kb_server.storage.repositories.groups import GroupRepository
from kb_server.wiring import Services
from salemdex_retrieval.errors import LlmError
from salemdex_retrieval.llms import LlmResponse
from tests.support import QUESTION, answer_with_fake_model, bearer, sign_in

OPEN_WEBUI_HEADER = "x-openwebui-user-email"

REPLY = "Mỗi năm được 12 ngày phép [1]."


@pytest.fixture
def open_webui_services(services: Services) -> Services:
    """The services, with the act-for header Open WebUI sends configured."""
    return replace(
        services,
        settings=services.settings.model_copy(
            update={"act_for_headers": (OPEN_WEBUI_HEADER,)}
        ),
    )


@pytest.fixture
def answer_client(
    open_webui_services: Services, search_service: SearchService
) -> Iterator[TestClient]:
    """A client whose answers come from a fake model replying REPLY, once."""
    answer_service, _ = answer_with_fake_model(search_service, replies=[REPLY])
    app = create_app(
        open_webui_services,
        search_service=search_service,
        answer_service=answer_service,
    )
    with TestClient(app) as client:
        yield client


@pytest.fixture
def hr(groups: GroupRepository) -> Group:
    return groups.add("hr")


@pytest.fixture
def hr_docs(collections: CollectionRepository) -> Collection:
    return collections.add(slug="hr-docs", title="HR documents", description="")


@pytest.fixture
def reader_token(
    auth: AuthService,
    make_user: Callable[..., User],
    groups: GroupRepository,
    hr: Group,
) -> str:
    """A reader in the hr group, signed in."""
    reader = make_user("an@example.com")
    groups.add_member(user_id=reader.id, group_id=hr.id)
    return sign_in(auth, "an@example.com")[0]


@pytest.fixture
def open_webui_headers(
    auth: AuthService,
    make_user: Callable[..., User],
    groups: GroupRepository,
    hr: Group,
) -> dict[str, str]:
    """Open WebUI's front-end key, acting for a reader in the hr group."""
    make_user("admin@example.com", role="admin")
    service_user = make_user("openwebui@example.com")
    reader = make_user("binh@example.com")
    groups.add_member(user_id=reader.id, group_id=hr.id)
    _, admin = sign_in(auth, "admin@example.com")
    token = auth.create_front_end_key(
        admin, service_user_id=service_user.id, name="open webui"
    ).token
    return {**bearer(token), OPEN_WEBUI_HEADER: "binh@example.com"}


@pytest.fixture
def shared(
    publish: Callable[..., Document], hr: Group, hr_docs: Collection
) -> Document:
    return publish(hr_docs, group_ids=(hr.id,), headings=("Điều 12. Nghỉ phép năm",))


def chat(question: str, *, stream: bool = False) -> dict[str, object]:
    """Return a chat completion request, as Open WebUI sends one."""
    return {
        "model": "knowledge-base",
        "stream": stream,
        "messages": [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": question},
        ],
    }


# POST /answer


def test_answer_returns_the_answer_and_the_passages_it_cites(
    answer_client: TestClient, reader_token: str, shared: Document
) -> None:
    response = answer_client.post(
        "/api/v1/answer", json={"question": QUESTION}, headers=bearer(reader_token)
    )

    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == REPLY
    assert body["was_cut_off"] is False
    [passage] = body["passages"]
    assert passage["document"]["id"] == str(shared.id)
    assert passage["headings"] == ["Điều 12. Nghỉ phép năm"]


def test_answer_needs_a_signed_in_asker(answer_client: TestClient) -> None:
    response = answer_client.post("/api/v1/answer", json={"question": QUESTION})

    assert response.status_code == 401


def test_answer_is_unavailable_while_answering_is_off(
    services: Services, search_service: SearchService, reader_token: str
) -> None:
    with TestClient(create_app(services, search_service=search_service)) as client:
        response = client.post(
            "/api/v1/answer",
            json={"question": QUESTION},
            headers=bearer(reader_token),
        )

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "answer_unavailable"


def test_answer_is_unavailable_when_the_model_fails(
    services: Services,
    search_service: SearchService,
    reader_token: str,
    shared: Document,
) -> None:
    answer_service, _ = answer_with_fake_model(
        search_service, replies=[LlmError("down")]
    )
    app = create_app(
        services, search_service=search_service, answer_service=answer_service
    )
    with TestClient(app) as client:
        response = client.post(
            "/api/v1/answer",
            json={"question": QUESTION},
            headers=bearer(reader_token),
        )

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "answer_unavailable"


# /openai/v1


def test_the_model_list_offers_the_knowledge_base_to_anyone(
    answer_client: TestClient,
) -> None:
    response = answer_client.get("/openai/v1/models")

    assert response.status_code == 200
    assert [model["id"] for model in response.json()["data"]] == ["knowledge-base"]


def test_a_chat_answers_the_question_with_its_sources(
    answer_client: TestClient, open_webui_headers: dict[str, str], shared: Document
) -> None:
    response = answer_client.post(
        "/openai/v1/chat/completions",
        json=chat(QUESTION),
        headers=open_webui_headers,
    )

    assert response.status_code == 200
    body = response.json()
    assert body["object"] == "chat.completion"
    [choice] = body["choices"]
    assert choice["finish_reason"] == "stop"
    assert choice["message"]["role"] == "assistant"
    assert choice["message"]["content"] == (
        f"{REPLY}\n\n**Nguồn**\n\n1. Quy chế nhân sự › Điều 12. Nghỉ phép năm"
    )


def test_a_follow_up_is_reworded_from_the_earlier_questions_alone(
    open_webui_services: Services,
    search_service: SearchService,
    open_webui_headers: dict[str, str],
    shared: Document,
) -> None:
    answer_service, llm = answer_with_fake_model(
        search_service, replies=[QUESTION, REPLY]
    )
    app = create_app(
        open_webui_services,
        search_service=search_service,
        answer_service=answer_service,
    )
    request = chat("")
    request["messages"] = [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "Nghỉ phép thế nào?"},
        {"role": "assistant", "content": "Câu trả lời cũ."},
        {"role": "user", "content": "  "},
        {"role": "user", "content": "Còn thử việc thì sao?"},
    ]
    with TestClient(app) as client:
        response = client.post(
            "/openai/v1/chat/completions", json=request, headers=open_webui_headers
        )

    assert response.status_code == 200
    assert REPLY in response.json()["choices"][0]["message"]["content"]
    rewording, writing = llm.calls
    assert rewording.messages[0].text == (
        "Các câu hỏi trước:\n"
        "- Nghỉ phép thế nào?\n"
        "Câu hỏi mới: Còn thử việc thì sao?\n"
        "Câu hỏi viết lại:"
    )
    # An earlier answer may be wrong, or hold what the asker may no longer read
    assert "Câu trả lời cũ" not in writing.messages[0].text


def test_a_chat_cut_off_at_the_output_limit_says_so_before_its_sources(
    open_webui_services: Services,
    search_service: SearchService,
    open_webui_headers: dict[str, str],
    shared: Document,
) -> None:
    answer_service, _ = answer_with_fake_model(
        search_service,
        replies=[
            LlmResponse(
                text="Mỗi năm được 12 [1]", reached_output_limit=True, seconds=0.0
            )
        ],
    )
    app = create_app(
        open_webui_services,
        search_service=search_service,
        answer_service=answer_service,
    )
    with TestClient(app) as client:
        response = client.post(
            "/openai/v1/chat/completions",
            json=chat(QUESTION),
            headers=open_webui_headers,
        )

    assert response.status_code == 200
    [choice] = response.json()["choices"]
    assert choice["message"]["content"] == (
        f"Mỗi năm được 12 [1]\n\n{CUT_OFF_NOTE}\n\n"
        "**Nguồn**\n\n1. Quy chế nhân sự › Điều 12. Nghỉ phép năm"
    )


def test_a_chat_answer_citing_nothing_shows_no_sources(
    open_webui_services: Services,
    search_service: SearchService,
    open_webui_headers: dict[str, str],
    shared: Document,
) -> None:
    decline = "Tài liệu không có thông tin về nội dung này."
    answer_service, _ = answer_with_fake_model(search_service, replies=[decline])
    app = create_app(
        open_webui_services,
        search_service=search_service,
        answer_service=answer_service,
    )
    with TestClient(app) as client:
        response = client.post(
            "/openai/v1/chat/completions",
            json=chat(QUESTION),
            headers=open_webui_headers,
        )

    assert response.status_code == 200
    [choice] = response.json()["choices"]
    assert choice["message"]["content"] == decline


def test_a_chat_draws_only_on_what_the_named_user_may_read(
    answer_client: TestClient,
    open_webui_headers: dict[str, str],
    publish: Callable[..., Document],
    hr_docs: Collection,
) -> None:
    publish(hr_docs)  # private: hidden from the user Open WebUI acts for

    response = answer_client.post(
        "/openai/v1/chat/completions",
        json=chat(QUESTION),
        headers=open_webui_headers,
    )

    assert response.status_code == 200
    assert response.json()["choices"][0]["message"]["content"] == NOTHING_FOUND


def test_a_chat_takes_the_text_parts_of_a_message_given_as_a_list(
    answer_client: TestClient, open_webui_headers: dict[str, str], shared: Document
) -> None:
    request = chat("")
    request["messages"] = [
        {"role": "user", "content": [{"type": "text", "text": QUESTION}]}
    ]

    response = answer_client.post(
        "/openai/v1/chat/completions", json=request, headers=open_webui_headers
    )

    assert response.status_code == 200
    assert REPLY in response.json()["choices"][0]["message"]["content"]


def test_a_streamed_chat_sends_the_answer_then_stop_then_done(
    answer_client: TestClient, open_webui_headers: dict[str, str], shared: Document
) -> None:
    response = answer_client.post(
        "/openai/v1/chat/completions",
        json=chat(QUESTION, stream=True),
        headers=open_webui_headers,
    )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    events = [
        line.removeprefix("data: ")
        for line in response.text.split("\n\n")
        if line.startswith("data: ")
    ]
    assert events[-1] == "[DONE]"
    chunks = [json.loads(event) for event in events[:-1]]
    assert all(chunk["object"] == "chat.completion.chunk" for chunk in chunks)
    content = "".join(
        chunk["choices"][0]["delta"].get("content", "") for chunk in chunks
    )
    assert content.startswith(REPLY)
    assert chunks[-1]["choices"][0]["finish_reason"] == "stop"


def test_a_front_end_key_naming_no_user_is_refused(
    answer_client: TestClient, open_webui_headers: dict[str, str]
) -> None:
    headers = {
        name: value
        for name, value in open_webui_headers.items()
        if name != OPEN_WEBUI_HEADER
    }

    response = answer_client.post(
        "/openai/v1/chat/completions", json=chat(QUESTION), headers=headers
    )

    assert response.status_code == 401


def test_a_front_end_key_naming_an_unknown_user_is_refused(
    answer_client: TestClient, open_webui_headers: dict[str, str]
) -> None:
    headers = {**open_webui_headers, OPEN_WEBUI_HEADER: "nobody@example.com"}

    response = answer_client.post(
        "/openai/v1/chat/completions", json=chat(QUESTION), headers=headers
    )

    assert response.status_code == 401


@pytest.mark.parametrize(
    "messages",
    [
        [{"role": "system", "content": "You are helpful."}],
        [{"role": "user", "content": "   "}],
        [{"role": "user", "content": "x" * 501}],
    ],
    ids=["no user message", "blank question", "question too long"],
)
def test_a_chat_without_a_question_it_can_search_is_refused(
    answer_client: TestClient,
    open_webui_headers: dict[str, str],
    messages: list[dict[str, str]],
) -> None:
    request = {"model": "knowledge-base", "messages": messages}

    response = answer_client.post(
        "/openai/v1/chat/completions", json=request, headers=open_webui_headers
    )

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_request"
