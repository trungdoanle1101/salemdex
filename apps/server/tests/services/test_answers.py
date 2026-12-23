"""Answering: which passages an answer is written from, and when no answer is written."""

import logging
import unicodedata
from collections.abc import Callable

import pytest

from kb_server.domain.collections import Collection
from kb_server.domain.credentials import Principal
from kb_server.domain.documents import Document
from kb_server.domain.errors import AnswerUnavailable
from kb_server.domain.groups import Group
from kb_server.domain.users import User
from kb_server.services.answers import (
    NOTHING_FOUND,
    OFFENSIVE_ANSWER,
    SYSTEM_PROMPT,
    choose_route,
)
from kb_server.services.auth import AuthService
from kb_server.services.search import SearchService
from kb_server.storage.repositories.collections import CollectionRepository
from kb_server.storage.repositories.groups import GroupRepository
from kb_server.wiring import Services
from salemdex_retrieval import Chunk
from salemdex_retrieval.errors import LlmError
from salemdex_retrieval.index import InMemoryIndex
from salemdex_retrieval.llms import LlmResponse
from salemdex_retrieval.llms.fake import FakeLlm
from tests.support import (
    QUESTION,
    SplitInto,
    answer_with_fake_model,
    answering_chunk,
    search_service_on,
    sign_in,
)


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
    services: Services,
    search_index: InMemoryIndex,
    publish: Callable[..., Document],
    reader: Principal,
    hr: Group,
    hr_docs: Collection,
) -> None:
    for number in range(3):
        publish(hr_docs, group_ids=(hr.id,), title=f"Quy chế {number}")
    search_service = search_service_on(
        search_index, services=services, answer_passages=2
    )
    service, llm = answer_with_fake_model(search_service, replies=["… [1][2]"])

    answer = service.answer(reader, QUESTION)

    assert len(answer.passages) == 2
    [call] = llm.calls
    assert "[2] " in call.messages[0].text
    assert "[3] " not in call.messages[0].text


def test_passages_are_given_in_reading_order_and_numbered_as_the_sources_list_them(
    services: Services,
    search_index: InMemoryIndex,
    publish: Callable[..., Document],
    reader: Principal,
    hr: Group,
    hr_docs: Collection,
) -> None:
    first = publish(hr_docs, group_ids=(hr.id,), title="Quy chế A")
    second = publish(hr_docs, group_ids=(hr.id,), title="Quy chế B")
    # The fake reranker scores the share of the question's six words a text holds,
    # so these rank b4, a3, b2, a1; the published chunks at position 0 hold none
    question = "hồ sơ lưu trữ dữ liệu"
    search_index.put(
        [
            _chunk(
                second, group=hr, position=4, text="Khoản b4: hồ sơ lưu trữ dữ liệu"
            ),
            _chunk(first, group=hr, position=3, text="Khoản a3: hồ sơ lưu trữ dữ"),
            _chunk(second, group=hr, position=2, text="Khoản b2: hồ sơ lưu trữ"),
            _chunk(first, group=hr, position=1, text="Khoản a1: hồ sơ lưu"),
        ]
    )
    search_service = search_service_on(
        search_index, services=services, answer_passages=4
    )
    service, llm = answer_with_fake_model(search_service, replies=["… [1][2][3][4]"])

    answer = service.answer(reader, question)

    # B holds the best passage, so it comes first; each document reads by position
    reading_order = ["Khoản b2", "Khoản b4", "Khoản a1", "Khoản a3"]
    assert [passage.text[:8] for passage in answer.passages] == reading_order
    [call] = llm.calls
    prompt = call.messages[0].text
    for number, passage in enumerate(answer.passages, start=1):
        assert f"[{number}] {passage.document.title}\n{passage.text}\n" in prompt


# A question naming Điều 2 whose other words match another article better: the
# fake reranker, scoring shared words, ranks that article first
NAMED_ARTICLE_QUESTION = "Điều 2 quy định quản lý kiến trúc có nội dung gì?"
# Names Điều 2 but asks one point in it, so the model writes the answer
NARROW_ARTICLE_QUESTION = "Điều 2 quy định quản lý kiến trúc định nghĩa thuật ngữ nào?"
OTHER_ARTICLE_TEXT = "Điều 22 quy định quản lý kiến trúc có nội dung"


def test_a_question_on_one_point_of_a_named_article_is_written_from_all_of_it(
    search_service: SearchService,
    search_index: InMemoryIndex,
    publish: Callable[..., Document],
    reader: Principal,
    hr: Group,
    hr_docs: Collection,
) -> None:
    _put_article_2_and_another(search_index, publish(hr_docs, group_ids=(hr.id,)), hr)
    service, llm = answer_with_fake_model(search_service, replies=["… [1][2]"])

    answer = service.answer(reader, NARROW_ARTICLE_QUESTION)

    # The article is one passage, its chunks in reading order
    assert [passage.text for passage in answer.passages] == [
        "Khoản a: định nghĩa\n\nKhoản b: thuật ngữ"
    ]
    [call] = llm.calls
    assert OTHER_ARTICLE_TEXT not in call.messages[0].text


@pytest.mark.parametrize(
    "question",
    [
        "Điều 2 có nội dung gì?",
        NAMED_ARTICLE_QUESTION,
        "Liệt kê điều 2",
        unicodedata.normalize("NFD", "Điều 2 có nội dung gì?"),
    ],
    ids=["short", "naming the document", "list", "decomposed diacritics"],
)
def test_a_question_asking_for_a_named_articles_content_is_quoted_without_the_model(
    search_service: SearchService,
    search_index: InMemoryIndex,
    publish: Callable[..., Document],
    reader: Principal,
    hr: Group,
    hr_docs: Collection,
    question: str,
) -> None:
    _put_article_2_and_another(search_index, publish(hr_docs, group_ids=(hr.id,)), hr)
    service, llm = answer_with_fake_model(search_service, replies=[])

    answer = service.answer(reader, question)

    # Quoted whole and cited once: one article, one source
    assert answer.text == "Khoản a: định nghĩa\n\nKhoản b: thuật ngữ [1]"
    assert [passage.text for passage in answer.passages] == [
        "Khoản a: định nghĩa\n\nKhoản b: thuật ngữ"
    ]
    assert not answer.was_cut_off
    assert llm.calls == []


@pytest.mark.parametrize(
    "question",
    [
        pytest.param("Điều 2 có nội dung gì?", id="content"),
        pytest.param("LIỆT KÊ  điều 2", id="capitals and spaces"),
        pytest.param(
            unicodedata.normalize("NFD", "Điều 2 gồm những gì?"),
            id="decomposed diacritics",
        ),
        pytest.param("Điều 2 quy định gì", id="no question mark"),
        pytest.param("Điều 9 quy định những gì?", id="what it sets out"),
        pytest.param("Điều 9 bao gồm những nội dung gì?", id="what it holds"),
        pytest.param("Nội dung Điều 2", id="content first"),
        pytest.param("Hãy liệt kê toàn bộ nội dung của Điều 2.", id="asked politely"),
        pytest.param("Điều 2 có nội dung gì vậy?", id="ending particle"),
        pytest.param("toàn văn điều 9", id="full text"),
        pytest.param("Trích toàn văn điều 9 cho tôi.", id="full text for me"),
        pytest.param("Trích nguyên văn Điều 9 giúp mình nhé", id="word for word"),
        pytest.param("Hãy trích dẫn Điều 9 Quy chế nhân sự cho tôi", id="cited for me"),
        pytest.param("Cho tôi biết nội dung đầy đủ của Điều 9", id="full content"),
        pytest.param("Điều 2 và Điều 3 có nội dung gì?", id="two articles"),
        pytest.param(
            "Cho biết nội dung của Điều 2 Quy chế nhân sự", id="document after"
        ),
        pytest.param(
            "Điều 2 của Quy chế nhân sự có nội dung gì?", id="document between"
        ),
        pytest.param(NAMED_ARTICLE_QUESTION, id="document by its title"),
    ],
)
def test_a_question_asking_only_for_articles_is_routed_to_quote_them(
    question: str,
) -> None:
    assert choose_route(question) == "whole_article"


@pytest.mark.parametrize(
    "question",
    [
        pytest.param(
            "Điều 9 có nói về kiến trúc streaming không? Nếu có, nội dung được nêu "
            "là gì?",
            id="whether it covers a topic",
        ),
        pytest.param("Liệt kê Điều 9 và cho biết ai phê duyệt ngoại lệ", id="more"),
        pytest.param("Liệt kê Điều 2, và cho biết nghỉ phép năm", id="more, a comma"),
        pytest.param("Điều 9 có gì khác Điều 10?", id="a comparison"),
        pytest.param("Điều 9 đối với nhà thầu có gì?", id="narrowed"),
        pytest.param(
            "Điều 9 trong trường hợp khẩn cấp quy định gì?", id="narrowed by trong"
        ),
        pytest.param("Tóm tắt nội dung Điều 2", id="a summary"),
        pytest.param("Nội dung chính của Điều 9 là gì?", id="its main points"),
        pytest.param("Điều 2 áp dụng cho ai?", id="one point"),
        pytest.param("Trích khoản 2 Điều 9 cho tôi", id="one khoản"),
        pytest.param("Trích ý chính Điều 9 cho tôi", id="its main points, extracted"),
        pytest.param("Liệt kê Điều 9 cho nhà thầu", id="narrowed by cho"),
        pytest.param("Trích Điều 9 cho tôi và tóm tắt", id="for me, and more"),
        pytest.param(NARROW_ARTICLE_QUESTION, id="one point, document by its title"),
        pytest.param("Liệt kê các điều về mật khẩu", id="no article number"),
        pytest.param("Điều 2", id="no request"),
        pytest.param("Nghỉ phép năm mấy ngày?", id="no article"),
    ],
)
def test_any_other_question_is_routed_to_be_written(question: str) -> None:
    assert choose_route(question) == "general"


def test_the_log_shows_a_whole_article_question_that_couldnt_be_quoted(
    search_service: SearchService,
    publish: Callable[..., Document],
    reader: Principal,
    hr: Group,
    hr_docs: Collection,
    caplog: pytest.LogCaptureFixture,
) -> None:
    publish(hr_docs, group_ids=(hr.id,))  # holds no Điều 2
    service, _ = answer_with_fake_model(search_service, replies=["… [1]"])

    with caplog.at_level(logging.INFO, logger="kb_server.services.answers"):
        service.answer(reader, "Điều 2 có nội dung gì?")

    assert "route whole_article from ranked search" in caplog.text


def test_a_summary_of_a_named_article_is_written_by_the_model(
    search_service: SearchService,
    search_index: InMemoryIndex,
    publish: Callable[..., Document],
    reader: Principal,
    hr: Group,
    hr_docs: Collection,
) -> None:
    _put_article_2_and_another(search_index, publish(hr_docs, group_ids=(hr.id,)), hr)
    service, llm = answer_with_fake_model(search_service, replies=["Tóm lại … [1]"])

    answer = service.answer(reader, "Tóm tắt nội dung Điều 2")

    assert answer.text == "Tóm lại … [1]"
    assert len(llm.calls) == 1


def test_an_article_several_documents_hold_is_written_from_each_not_quoted(
    search_service: SearchService,
    search_index: InMemoryIndex,
    publish: Callable[..., Document],
    reader: Principal,
    hr: Group,
    hr_docs: Collection,
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Nothing tells which document is meant, so the model reads each one's article,
    # its source line naming the document; quoting both would read as one article
    first = publish(hr_docs, group_ids=(hr.id,), title="Quy chế A")
    second = publish(hr_docs, group_ids=(hr.id,), title="Quy chế B")
    search_index.put(
        [
            _chunk(first, group=hr, position=1, text="Khoản a: định nghĩa", article=2),
            _chunk(second, group=hr, position=1, text="Khoản b: thuật ngữ", article=2),
            _chunk(first, group=hr, position=5, text=OTHER_ARTICLE_TEXT, article=22),
        ]
    )
    service, llm = answer_with_fake_model(search_service, replies=["… [1][2]"])

    with caplog.at_level(logging.INFO, logger="kb_server.services.answers"):
        service.answer(reader, NAMED_ARTICLE_QUESTION)

    [call] = llm.calls
    prompt = call.messages[0].text
    assert "Quy chế A\nKhoản a: định nghĩa" in prompt
    assert "Quy chế B\nKhoản b: thuật ngữ" in prompt
    assert OTHER_ARTICLE_TEXT not in prompt
    assert "route whole_article from named articles" in caplog.text


def test_a_question_naming_an_article_and_asking_more_is_written_from_both(
    services: Services,
    search_index: InMemoryIndex,
    publish: Callable[..., Document],
    reader: Principal,
    hr: Group,
    hr_docs: Collection,
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Quoted, the article would leave the second part unanswered
    _put_article_2_and_another(search_index, publish(hr_docs, group_ids=(hr.id,)), hr)
    search_service = search_service_on(
        search_index, services=services, split=SplitInto("Liệt kê Điều 2", QUESTION)
    )
    service, llm = answer_with_fake_model(search_service, replies=["… [1][2]"])

    with caplog.at_level(logging.INFO, logger="kb_server.services.answers"):
        answer = service.answer(reader, f"Liệt kê Điều 2, và cho biết {QUESTION}")

    [call] = llm.calls
    prompt = call.messages[0].text
    assert "Khoản a: định nghĩa\n\nKhoản b: thuật ngữ" in prompt
    assert QUESTION in prompt
    assert answer.text == "… [1][2]"
    # Asking more than the article, it's written whatever the split gives
    assert "route general from ranked search, or both" in caplog.text


def test_a_written_answer_found_offensive_is_replaced_and_lists_no_sources(
    search_service: SearchService,
    publish: Callable[..., Document],
    reader: Principal,
    hr: Group,
    hr_docs: Collection,
) -> None:
    publish(hr_docs, group_ids=(hr.id,))
    judge = FakeLlm(['{"offensive": true}'])
    service, _ = answer_with_fake_model(
        search_service, replies=["Đồ ngốc [1]."], judge=judge
    )

    answer = service.answer(reader, QUESTION)

    assert answer.text == OFFENSIVE_ANSWER
    assert answer.passages == ()
    assert "Đồ ngốc [1]." in judge.calls[0].messages[0].text


def test_a_quoted_article_is_not_judged(
    search_index: InMemoryIndex,
    search_service: SearchService,
    publish: Callable[..., Document],
    reader: Principal,
    hr: Group,
    hr_docs: Collection,
) -> None:
    _put_article_2_and_another(search_index, publish(hr_docs, group_ids=(hr.id,)), hr)
    judge = FakeLlm([])
    service, _ = answer_with_fake_model(search_service, replies=[], judge=judge)

    service.answer(reader, "Điều 2 có nội dung gì?")

    assert judge.calls == []


def test_a_number_no_source_holds_is_logged_and_the_answer_kept(
    search_service: SearchService,
    publish: Callable[..., Document],
    reader: Principal,
    hr: Group,
    hr_docs: Collection,
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Điều 12 is on the source line and 5 in the question: only 99 comes from nowhere
    publish(hr_docs, group_ids=(hr.id,), headings=("Điều 12. Nghỉ phép năm",))
    reply = "Theo Điều 12, sau 5 năm được 99 ngày [1]."
    service, _ = answer_with_fake_model(search_service, replies=[reply])

    with caplog.at_level(logging.WARNING, logger="kb_server.services.answers"):
        answer = service.answer(reader, f"{QUESTION} Sau 5 năm thì sao?")

    assert answer.text == reply
    assert "numbers in the answer but not its sources: ('99',)" in caplog.text


def test_a_follow_up_is_routed_searched_and_answered_as_the_reworded_question(
    services: Services,
    search_index: InMemoryIndex,
    search_service: SearchService,
    publish: Callable[..., Document],
    reader: Principal,
    hr: Group,
    hr_docs: Collection,
) -> None:
    _put_article_2_and_another(search_index, publish(hr_docs, group_ids=(hr.id,)), hr)
    service, llm = answer_with_fake_model(
        search_service, replies=["Điều 2 có nội dung gì?"]
    )

    answer = service.answer(
        reader,
        "Còn điều trước đó?",
        earlier_questions=["Điều 3 có nội dung gì?"],
    )

    # Quoted: the route and the article lookup both read the reworded question
    assert "Khoản a: định nghĩa" in answer.text
    assert len(llm.calls) == 1


def test_a_written_answer_reads_the_reworded_question(
    search_service: SearchService,
    publish: Callable[..., Document],
    reader: Principal,
    hr: Group,
    hr_docs: Collection,
) -> None:
    publish(hr_docs, group_ids=(hr.id,))
    service, llm = answer_with_fake_model(search_service, replies=[QUESTION, "… [1]"])

    service.answer(
        reader,
        "Thế còn nghỉ phép?",
        earlier_questions=["Giờ làm việc thế nào?"],
    )

    _, writing = llm.calls
    [message] = writing.messages
    assert message.text.endswith(f"Câu hỏi: {QUESTION}")


def test_an_answer_lists_only_the_passages_it_cites_renumbered_as_it_first_cites_them(
    services: Services,
    search_index: InMemoryIndex,
    publish: Callable[..., Document],
    reader: Principal,
    hr: Group,
    hr_docs: Collection,
) -> None:
    for number in range(3):
        publish(hr_docs, group_ids=(hr.id,), title=f"Quy chế {number}")
    search_service = search_service_on(
        search_index, services=services, answer_passages=3
    )
    service, llm = answer_with_fake_model(search_service, replies=["B [3], A [1][3]."])

    answer = service.answer(reader, QUESTION)

    assert answer.text == "B [1], A [2][1]."
    prompt = llm.calls[0].messages[0].text
    third, first = answer.passages
    assert f"[3] {third.document.title}\n" in prompt
    assert f"[1] {first.document.title}\n" in prompt


def test_an_answer_citing_nothing_lists_no_sources(
    search_service: SearchService,
    publish: Callable[..., Document],
    reader: Principal,
    hr: Group,
    hr_docs: Collection,
) -> None:
    publish(hr_docs, group_ids=(hr.id,))
    decline = "Tài liệu không có thông tin về nội dung này."
    service, _ = answer_with_fake_model(search_service, replies=[decline])

    answer = service.answer(reader, QUESTION)

    assert answer.text == decline
    assert answer.passages == ()


def test_a_citation_naming_no_passage_is_removed_with_the_space_before_it(
    search_service: SearchService,
    publish: Callable[..., Document],
    reader: Principal,
    hr: Group,
    hr_docs: Collection,
) -> None:
    publish(hr_docs, group_ids=(hr.id,))
    service, _ = answer_with_fake_model(
        search_service, replies=["Mười hai ngày [1] [2], [0] không hơn [7]."]
    )

    answer = service.answer(reader, QUESTION)

    assert answer.text == "Mười hai ngày [1], không hơn."
    assert len(answer.passages) == 1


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
        replies=[
            LlmResponse(
                text="Mỗi năm được 12 ngày [1], trừ",
                reached_output_limit=True,
                seconds=0.0,
            )
        ],
    )

    answer = service.answer(reader, QUESTION)

    assert answer.text == "Mỗi năm được 12 ngày [1], trừ"
    assert answer.was_cut_off
    assert len(answer.passages) == 1


def test_how_long_the_model_took_is_logged_once_without_the_answers_text(
    search_service: SearchService,
    publish: Callable[..., Document],
    reader: Principal,
    hr: Group,
    hr_docs: Collection,
    caplog: pytest.LogCaptureFixture,
) -> None:
    publish(hr_docs, group_ids=(hr.id,))
    reply = LlmResponse(
        text="Mỗi năm được 12 ngày [1].", reached_output_limit=False, seconds=37.5
    )
    service, _ = answer_with_fake_model(search_service, replies=[reply])

    with caplog.at_level(logging.INFO, logger="kb_server"):
        service.answer(reader, QUESTION)

    times = [record for record in caplog.records if "37.5" in record.getMessage()]
    assert len(times) == 1
    assert "Mỗi năm" not in caplog.text


@pytest.mark.parametrize(
    "reply",
    [
        LlmError("the server is down"),
        "   ",
        LlmResponse(text="", reached_output_limit=True, seconds=0.0),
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


def _put_article_2_and_another(
    search_index: InMemoryIndex, document: Document, group: Group
) -> None:
    """Index `document`'s Điều 2 in two chunks, stored out of order, and its Điều 22."""
    search_index.put(
        [
            _chunk(
                document, group=group, position=2, text="Khoản b: thuật ngữ", article=2
            ),
            _chunk(
                document, group=group, position=1, text="Khoản a: định nghĩa", article=2
            ),
            _chunk(
                document, group=group, position=5, text=OTHER_ARTICLE_TEXT, article=22
            ),
        ]
    )


def _chunk(
    document: Document,
    *,
    group: Group,
    position: int,
    text: str,
    article: int | None = None,
) -> Chunk:
    """A chunk of `document`'s served version, readable by `group`, in `article` if given."""
    return answering_chunk(
        document,
        version=1,
        group_ids=(group.id,),
        headings=(),
        outline_numbers=() if article is None else (f"dieu:{article}",),
        position=position,
        text=text,
    )
