"""Answering: which passages an answer is written from, and when no answer is written."""

from collections.abc import Callable

import pytest

from kb_server.domain.collections import Collection
from kb_server.domain.credentials import Principal
from kb_server.domain.documents import Document
from kb_server.domain.errors import AnswerUnavailable
from kb_server.domain.groups import Group
from kb_server.domain.users import User
from kb_server.services.answers import NOTHING_FOUND, SYSTEM_PROMPT
from kb_server.services.auth import AuthService
from kb_server.services.search import SearchService
from kb_server.storage.repositories.collections import CollectionRepository
from kb_server.storage.repositories.groups import GroupRepository
from salemdex_retrieval.errors import LlmError
from salemdex_retrieval.llms import LlmResponse
from tests.support import QUESTION, answer_with_fake_model, sign_in


@pytest.fixture
def hr(groups: GroupRepository) -> Group:
    return groups.add("hr")


@pytest.fixture
def hr_docs(collections: CollectionRepository) -> Collection:
    return collections.add(slug="hr-docs", title="HR documents", description="")


@pytest.fixture
def reader(
    auth: AuthService,
    make_user: Callable[..., User],
    groups: GroupRepository,
    hr: Group,
) -> Principal:
    """A reader in the hr group."""
    user = make_user("an@example.com")
    groups.add_member(user_id=user.id, group_id=hr.id)
    return sign_in(auth, "an@example.com")[1]


def test_an_answer_is_written_from_the_passages_the_asker_may_read(
    search_service: SearchService,
    publish: Callable[..., Document],
    reader: Principal,
    hr: Group,
    hr_docs: Collection,
) -> None:
    publish(
        hr_docs,
        group_ids=(hr.id,),
        title="Quy chế nhân sự",
        headings=("Điều 12. Nghỉ phép năm",),
    )
    publish(hr_docs, title="Quy chế lương")  # private: the reader may not see it
    service, llm = answer_with_fake_model(
        search_service, replies=["Mỗi năm được 12 ngày phép [1]."]
    )

    answer = service.answer(reader, QUESTION)

    assert answer.text == "Mỗi năm được 12 ngày phép [1]."
    assert not answer.was_cut_off
    assert [passage.document.title for passage in answer.passages] == [
        "Quy chế nhân sự"
    ]
    [call] = llm.calls
    assert call.system_prompt == SYSTEM_PROMPT
    [message] = call.messages
    assert "[1] Quy chế nhân sự › Điều 12. Nghỉ phép năm" in message.text
    assert message.text.endswith(f"Câu hỏi: {QUESTION}")
    assert "Quy chế lương" not in message.text


def test_when_nothing_readable_is_found_the_answer_says_so_without_the_model(
    search_service: SearchService,
    publish: Callable[..., Document],
    reader: Principal,
    hr_docs: Collection,
) -> None:
    publish(hr_docs)  # private: found, but not readable
    # No replies: a call would fail the test
    service, llm = answer_with_fake_model(search_service, replies=[])

    answer = service.answer(reader, QUESTION)

    assert answer.text == NOTHING_FOUND
    assert answer.passages == ()
    assert not answer.was_cut_off
    assert llm.calls == []


def test_an_answer_is_written_from_at_most_the_configured_number_of_passages(
    search_service: SearchService,
    publish: Callable[..., Document],
    reader: Principal,
    hr: Group,
    hr_docs: Collection,
) -> None:
    for number in range(3):
        publish(hr_docs, group_ids=(hr.id,), title=f"Quy chế {number}")
    service, llm = answer_with_fake_model(
        search_service, replies=["…"], passage_count=2
    )

    answer = service.answer(reader, QUESTION)

    assert len(answer.passages) == 2
    [call] = llm.calls
    assert "[2] " in call.messages[0].text
    assert "[3] " not in call.messages[0].text


def test_an_answer_the_model_stopped_at_its_output_limit_is_kept_and_marked_cut_off(
    search_service: SearchService,
    publish: Callable[..., Document],
    reader: Principal,
    hr: Group,
    hr_docs: Collection,
) -> None:
    publish(hr_docs, group_ids=(hr.id,))
    service, _ = answer_with_fake_model(
        search_service,
        replies=[LlmResponse(text="Mỗi năm được 12 ngày", reached_output_limit=True)],
    )

    answer = service.answer(reader, QUESTION)

    assert answer.text == "Mỗi năm được 12 ngày"
    assert answer.was_cut_off
    assert len(answer.passages) == 1


@pytest.mark.parametrize(
    "reply",
    [
        LlmError("the server is down"),
        "   ",
        LlmResponse(text="", reached_output_limit=True),
    ],
    ids=["model error", "blank reply", "empty reply"],
)
def test_a_model_that_gives_no_usable_reply_makes_the_answer_unavailable(
    search_service: SearchService,
    publish: Callable[..., Document],
    reader: Principal,
    hr: Group,
    hr_docs: Collection,
    reply: str | LlmResponse | Exception,
) -> None:
    publish(hr_docs, group_ids=(hr.id,))
    service, _ = answer_with_fake_model(search_service, replies=[reply])

    with pytest.raises(AnswerUnavailable):
        service.answer(reader, QUESTION)
