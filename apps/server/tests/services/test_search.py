"""Searching: which passages each asker is shown."""

import logging
import uuid
from collections.abc import Callable

import pytest
from sqlalchemy import update
from sqlalchemy.orm import Session

from kb_server.domain.collections import Collection
from kb_server.domain.credentials import Principal
from kb_server.domain.documents import Document
from kb_server.domain.errors import InvalidRequest
from kb_server.domain.groups import Group
from kb_server.domain.users import User, UserRole
from kb_server.search.statements import NAMED_ARTICLE_DEPTH
from kb_server.services.auth import AuthService
from kb_server.services.search import SearchService
from kb_server.storage.models import DocumentRow
from kb_server.storage.repositories.collections import CollectionRepository
from kb_server.storage.repositories.documents import DocumentRepository
from kb_server.storage.repositories.groups import GroupRepository
from kb_server.wiring import Services
from salemdex_retrieval import Chunk
from salemdex_retrieval.engine import AlwaysValid
from salemdex_retrieval.errors import RewriteError
from salemdex_retrieval.index.in_memory import InMemoryIndex
from tests.support import (
    QUESTION,
    SplitInto,
    answering_chunk,
    prepare_search_statements,
    search_service_on,
    sign_in,
)

# people and places


@pytest.fixture
def login(
    auth: AuthService, make_user: Callable[..., User]
) -> Callable[[str, UserRole], Principal]:
    def make(email: str, role: UserRole) -> Principal:
        make_user(email, role=role)
        return sign_in(auth, email)[1]

    return make


@pytest.fixture
def hr(groups: GroupRepository) -> Group:
    return groups.add("hr")


@pytest.fixture
def it(groups: GroupRepository) -> Group:
    return groups.add("it")


@pytest.fixture
def hr_docs(collections: CollectionRepository) -> Collection:
    return collections.add(slug="hr-docs", title="HR documents", description="")


@pytest.fixture
def it_docs(collections: CollectionRepository) -> Collection:
    return collections.add(slug="it-docs", title="IT documents", description="")


@pytest.fixture
def admin(login: Callable[[str, UserRole], Principal]) -> Principal:
    return login("admin@example.com", "admin")


@pytest.fixture
def hr_manager(
    login: Callable[[str, UserRole], Principal],
    collections: CollectionRepository,
    hr_docs: Collection,
) -> Principal:
    """A manager of hr-docs, in no group."""
    principal = login("manager@example.com", "manager")
    collections.add_manager(collection_id=hr_docs.id, user_id=principal.user.id)
    return principal


@pytest.fixture
def hr_reader(
    login: Callable[[str, UserRole], Principal], groups: GroupRepository, hr: Group
) -> Principal:
    principal = login("an@example.com", "reader")
    groups.add_member(user_id=principal.user.id, group_id=hr.id)
    return principal


def front_end_acting_for(
    auth: AuthService, make_user: Callable[..., User], admin: Principal, email: str
) -> Principal:
    service_user = make_user("openwebui@example.com")
    key = auth.create_front_end_key(admin, service_user_id=service_user.id, name="owui")
    principal = auth.resolve(key.token, acting_for=email)
    assert principal is not None
    return principal


def found(search_service: SearchService, asker: Principal) -> set[uuid.UUID]:
    """The ids of the documents `asker` finds for QUESTION."""
    passages = search_service.search(asker, QUESTION)
    return {passage.document.id for passage in passages}


# who finds what


def test_a_reader_finds_only_documents_sharing_one_of_their_groups(
    search_service: SearchService,
    publish: Callable[..., Document],
    hr_reader: Principal,
    hr: Group,
    it: Group,
    hr_docs: Collection,
) -> None:
    shared = publish(hr_docs, group_ids=(hr.id, it.id))
    publish(hr_docs, group_ids=(it.id,))
    publish(hr_docs)  # private

    assert found(search_service, hr_reader) == {shared.id}


def test_a_manager_also_finds_every_document_of_the_collections_they_manage(
    search_service: SearchService,
    publish: Callable[..., Document],
    hr_manager: Principal,
    it: Group,
    hr_docs: Collection,
    it_docs: Collection,
) -> None:
    private = publish(hr_docs)
    for_it = publish(hr_docs, group_ids=(it.id,))
    publish(it_docs, group_ids=(it.id,))
    publish(it_docs)

    assert found(search_service, hr_manager) == {private.id, for_it.id}


def test_a_manager_of_no_collection_finds_what_their_groups_allow(
    search_service: SearchService,
    publish: Callable[..., Document],
    login: Callable[[str, UserRole], Principal],
    groups: GroupRepository,
    hr: Group,
    hr_docs: Collection,
) -> None:
    # an empty in_ matches nothing, so the manager part adds no document
    manager = login("manager@example.com", "manager")
    groups.add_member(user_id=manager.user.id, group_id=hr.id)
    shared = publish(hr_docs, group_ids=(hr.id,))
    publish(hr_docs)

    assert found(search_service, manager) == {shared.id}


def test_an_admin_finds_every_document(
    search_service: SearchService,
    publish: Callable[..., Document],
    admin: Principal,
    it: Group,
    hr_docs: Collection,
    it_docs: Collection,
) -> None:
    published = {
        publish(hr_docs).id,
        publish(it_docs).id,
        publish(it_docs, group_ids=(it.id,)).id,
    }

    assert found(search_service, admin) == published


def test_a_front_end_acting_for_an_admin_finds_only_what_the_admins_groups_allow(
    search_service: SearchService,
    publish: Callable[..., Document],
    auth: AuthService,
    make_user: Callable[..., User],
    groups: GroupRepository,
    admin: Principal,
    hr: Group,
    hr_docs: Collection,
) -> None:
    groups.add_member(user_id=admin.user.id, group_id=hr.id)
    shared = publish(hr_docs, group_ids=(hr.id,))
    publish(hr_docs)
    acting = front_end_acting_for(auth, make_user, admin, "admin@example.com")

    assert found(search_service, acting) == {shared.id}


def test_a_front_end_acting_for_a_manager_finds_what_the_manager_finds(
    search_service: SearchService,
    publish: Callable[..., Document],
    auth: AuthService,
    make_user: Callable[..., User],
    admin: Principal,
    hr_manager: Principal,
    hr_docs: Collection,
    it_docs: Collection,
) -> None:
    private = publish(hr_docs)
    publish(it_docs)
    acting = front_end_acting_for(auth, make_user, admin, "manager@example.com")

    assert found(search_service, acting) == {private.id}


# which versions are shown


def test_only_the_indexed_version_of_a_document_is_shown(
    search_service: SearchService,
    publish: Callable[..., Document],
    admin: Principal,
    hr_docs: Collection,
) -> None:
    # version 2 is in the index, but its index job hasn't moved indexed_version yet
    document = publish(hr_docs, versions=(1, 2))

    passages = search_service.search(admin, QUESTION)

    assert [
        (passage.document.id, passage.document.version) for passage in passages
    ] == [(document.id, 1)]


def test_a_document_being_deleted_is_never_shown(
    search_service: SearchService,
    publish: Callable[..., Document],
    documents: DocumentRepository,
    session: Session,
    admin: Principal,
    hr_docs: Collection,
) -> None:
    kept = publish(hr_docs)
    deleted = publish(hr_docs)
    documents.mark_deleting(deleted.id)
    session.flush()

    assert found(search_service, admin) == {kept.id}


def test_search_returns_at_most_the_limit(
    search_service: SearchService,
    publish: Callable[..., Document],
    admin: Principal,
    hr_docs: Collection,
) -> None:
    for _ in range(3):
        publish(hr_docs)

    assert len(search_service.search(admin, QUESTION, limit=2)) == 2


def test_without_a_limit_search_returns_up_to_the_maximum(
    search_service: SearchService,
    services: Services,
    publish: Callable[..., Document],
    admin: Principal,
    hr_docs: Collection,
) -> None:
    maximum = services.settings.search_max_limit
    for _ in range(maximum + 1):
        publish(hr_docs)

    assert len(search_service.search(admin, QUESTION)) == maximum


def test_a_limit_above_the_maximum_is_refused_naming_the_maximum(
    search_service: SearchService, services: Services, admin: Principal
) -> None:
    maximum = services.settings.search_max_limit

    with pytest.raises(InvalidRequest, match=f"at most {maximum}"):
        search_service.search(admin, QUESTION, limit=maximum + 1)


# what a passage shows


def test_a_passage_shows_its_text_headings_and_document(
    search_service: SearchService,
    publish: Callable[..., Document],
    admin: Principal,
    hr_docs: Collection,
) -> None:
    headings = ("Chương III. Thời giờ nghỉ ngơi", "Điều 12. Nghỉ phép năm")
    document = publish(hr_docs, title="Quy chế nhân sự 2026", headings=headings)

    [passage] = search_service.search(admin, QUESTION)

    assert QUESTION in passage.text
    assert passage.headings == headings
    assert passage.document.id == document.id
    assert passage.document.title == "Quy chế nhân sự 2026"
    assert passage.document.version == 1


def test_a_renamed_document_shows_its_new_title_without_reindexing(
    search_service: SearchService,
    publish: Callable[..., Document],
    session: Session,
    admin: Principal,
    hr_docs: Collection,
) -> None:
    document = publish(hr_docs, title="Quy chế cũ")
    session.execute(
        update(DocumentRow)
        .where(DocumentRow.id == document.id)
        .values(title="Quy chế mới")
    )
    session.flush()

    [passage] = search_service.search(admin, QUESTION)

    assert passage.document.title == "Quy chế mới"


def test_a_passage_whose_document_stops_being_served_after_the_last_gate_is_dropped(
    services: Services,
    search_index: InMemoryIndex,
    publish: Callable[..., Document],
    documents: DocumentRepository,
    session: Session,
    admin: Principal,
    hr_docs: Collection,
) -> None:
    # Validity that keeps everything stands in for a delete landing between the last
    # gate and the title read: the passage arrives, but its document has no title
    kept = publish(hr_docs)
    deleted = publish(hr_docs)
    documents.mark_deleting(deleted.id)
    session.flush()
    search_service = SearchService(
        max_limit=services.settings.search_max_limit,
        session_factory=services.session_factory,
        search_statements=prepare_search_statements(
            search_index,
            max_limit=services.settings.search_max_limit,
            validity=AlwaysValid(),
        ),
    )

    passages = search_service.search(admin, QUESTION)

    assert [passage.document.id for passage in passages] == [kept.id]


# reading the articles a question names


def test_an_article_a_question_names_is_found_however_low_the_reranker_ranks_it(
    search_service: SearchService,
    search_index: InMemoryIndex,
    publish: Callable[..., Document],
    hr_reader: Principal,
    hr: Group,
    hr_docs: Collection,
) -> None:
    # The reranker reads the question's other words, which Điều 22 holds and Điều 2
    # doesn't, as it barely reads the number asked for
    document = publish(hr_docs, group_ids=(hr.id,))
    search_index.put(
        [
            _article_chunk(document, group=hr, article=2, position=1),
            *(
                answering_chunk(
                    document,
                    version=1,
                    group_ids=(hr.id,),
                    headings=("Điều 22.",),
                    outline_numbers=("dieu:22",),
                    position=position,
                    text="Điều 22 quy định quản lý kiến trúc có nội dung",
                )
                for position in (5, 6, 7)
            ),
        ]
    )

    passages = search_service.search(
        hr_reader, "Điều 2 quy định quản lý kiến trúc có nội dung gì?", limit=1
    )

    assert [passage.position for passage in passages] == [1]


def test_the_articles_a_question_names_are_read_whole_from_every_readable_document(
    search_service: SearchService,
    search_index: InMemoryIndex,
    publish: Callable[..., Document],
    hr_reader: Principal,
    hr: Group,
    hr_docs: Collection,
) -> None:
    first = publish(hr_docs, group_ids=(hr.id,))
    second = publish(hr_docs, group_ids=(hr.id,))
    search_index.put(
        [
            _article_chunk(first, group=hr, article=2, position=1),
            _article_chunk(first, group=hr, article=2, position=2),
            _article_chunk(first, group=hr, article=3, position=3),
            _article_chunk(second, group=hr, article=2, position=1),
        ]
    )

    found = search_service.find_answer_passages(hr_reader, "Điều 2 có nội dung gì")

    # One passage per article per document, its chunks joined in reading order
    assert found.are_named_articles
    assert {
        (passage.document.id, passage.position, passage.text)
        for passage in found.passages
    } == {
        (first.id, 1, "Khoản 1 của Điều 2.\n\nKhoản 2 của Điều 2."),
        (second.id, 1, "Khoản 1 của Điều 2."),
    }


def test_a_question_naming_no_article_gets_the_ranked_passages(
    search_service: SearchService,
    search_index: InMemoryIndex,
    publish: Callable[..., Document],
    hr_reader: Principal,
    hr: Group,
    hr_docs: Collection,
) -> None:
    document = publish(hr_docs, group_ids=(hr.id,))
    search_index.put([_article_chunk(document, group=hr, article=2, position=1)])

    found = search_service.find_answer_passages(hr_reader, QUESTION)

    assert not found.are_named_articles
    # Ranked, best first: the chunk answering the question, then the article's
    assert [passage.position for passage in found.passages] == [0, 1]


def test_an_article_in_a_document_the_asker_may_not_read_gives_the_ranked_passages(
    search_service: SearchService,
    search_index: InMemoryIndex,
    publish: Callable[..., Document],
    hr_reader: Principal,
    hr: Group,
    hr_docs: Collection,
    it: Group,
    it_docs: Collection,
) -> None:
    readable = publish(hr_docs, group_ids=(hr.id,))
    hidden = publish(it_docs, group_ids=(it.id,))
    search_index.put([_article_chunk(hidden, group=it, article=2, position=1)])

    found = search_service.find_answer_passages(hr_reader, f"Điều 2 {QUESTION}")

    assert not found.are_named_articles
    assert {passage.document.id for passage in found.passages} == {readable.id}


def test_ranked_passages_for_an_answer_are_at_most_the_configured_count(
    services: Services,
    search_index: InMemoryIndex,
    publish: Callable[..., Document],
    hr_reader: Principal,
    hr: Group,
    hr_docs: Collection,
) -> None:
    for _ in range(3):
        publish(hr_docs, group_ids=(hr.id,))
    search_service = search_service_on(
        search_index, services=services, answer_passages=2
    )

    found = search_service.find_answer_passages(hr_reader, QUESTION)

    assert len(found.passages) == 2


def test_articles_reaching_the_read_depth_are_kept_and_logged(
    search_service: SearchService,
    search_index: InMemoryIndex,
    publish: Callable[..., Document],
    hr_reader: Principal,
    hr: Group,
    hr_docs: Collection,
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Over 20,000 words of articles, never seen: logged so it's known if it happens
    document = publish(hr_docs, group_ids=(hr.id,))
    search_index.put(
        [
            _article_chunk(document, group=hr, article=2, position=position)
            for position in range(1, NAMED_ARTICLE_DEPTH + 1)
        ]
    )

    with caplog.at_level(logging.WARNING, logger="kb_server.services.search"):
        found = search_service.find_answer_passages(hr_reader, "Điều 2")

    assert found.are_named_articles
    [article] = found.passages
    assert article.text.count("Khoản") == NAMED_ARTICLE_DEPTH
    assert f"reached its depth of {NAMED_ARTICLE_DEPTH} chunks" in caplog.text
    assert "Khoản" not in caplog.text


def test_articles_below_the_read_depth_log_nothing(
    search_service: SearchService,
    search_index: InMemoryIndex,
    publish: Callable[..., Document],
    hr_reader: Principal,
    hr: Group,
    hr_docs: Collection,
    caplog: pytest.LogCaptureFixture,
) -> None:
    document = publish(hr_docs, group_ids=(hr.id,))
    search_index.put(
        [
            _article_chunk(document, group=hr, article=2, position=position)
            for position in range(1, NAMED_ARTICLE_DEPTH)
        ]
    )

    with caplog.at_level(logging.WARNING, logger="kb_server.services.search"):
        search_service.find_answer_passages(hr_reader, "Điều 2")

    assert caplog.records == []


def test_an_articles_passage_has_the_headings_all_its_chunks_share(
    search_service: SearchService,
    search_index: InMemoryIndex,
    publish: Callable[..., Document],
    hr_reader: Principal,
    hr: Group,
    hr_docs: Collection,
) -> None:
    # Each chunk starts inside a khoản, as when the read missed the article's first
    # chunk: the passage's headings are the article's, not the first khoản's
    document = publish(hr_docs, group_ids=(hr.id,), title="Quy chế")
    search_index.put(
        [
            _article_chunk(
                document,
                group=hr,
                article=9,
                position=1,
                headings=("Chương II", "Điều 9.", "1."),
            ),
            _article_chunk(
                document,
                group=hr,
                article=9,
                position=2,
                headings=("Chương II", "Điều 9.", "2."),
            ),
        ]
    )

    [article] = search_service.find_answer_passages(hr_reader, "Điều 9").passages

    assert article.headings == ("Chương II", "Điều 9.")


def test_the_next_article_is_never_read_into_a_named_ones_passage(
    search_service: SearchService,
    search_index: InMemoryIndex,
    publish: Callable[..., Document],
    hr_reader: Principal,
    hr: Group,
    hr_docs: Collection,
) -> None:
    # Position 3 is next to Điều 2's last chunk, but in Điều 3
    document = publish(hr_docs, group_ids=(hr.id,))
    search_index.put(
        [
            _article_chunk(document, group=hr, article=2, position=1),
            _article_chunk(document, group=hr, article=2, position=2),
            _article_chunk(document, group=hr, article=3, position=3),
        ]
    )

    [article] = search_service.find_answer_passages(hr_reader, "Điều 2").passages

    assert "Điều 3" not in article.text


def test_an_article_missing_a_chunk_in_the_middle_comes_as_two_passages(
    search_service: SearchService,
    search_index: InMemoryIndex,
    publish: Callable[..., Document],
    hr_reader: Principal,
    hr: Group,
    hr_docs: Collection,
    it: Group,
) -> None:
    # Position 2 is hidden from the asker: the break shows, never joined over
    document = publish(hr_docs, group_ids=(hr.id,))
    search_index.put(
        [
            _article_chunk(document, group=hr, article=2, position=1),
            _article_chunk(document, group=it, article=2, position=2),
            _article_chunk(document, group=hr, article=2, position=3),
        ]
    )

    found = search_service.find_answer_passages(hr_reader, "Điều 2")

    assert sorted(passage.position for passage in found.passages) == [1, 3]
    assert all("Khoản 2 " not in passage.text for passage in found.passages)


def test_a_named_article_of_a_document_deleted_since_the_last_gate_is_dropped(
    services: Services,
    session: Session,
    documents: DocumentRepository,
    search_index: InMemoryIndex,
    publish: Callable[..., Document],
    admin: Principal,
    hr_docs: Collection,
    hr: Group,
) -> None:
    # Validity that keeps everything stands in for a delete landing between the last
    # gate and the title read: the article arrives, but its document has no title
    kept = publish(hr_docs, group_ids=(hr.id,))
    deleted = publish(hr_docs, group_ids=(hr.id,))
    search_index.put(
        [
            _article_chunk(kept, group=hr, article=2, position=1),
            _article_chunk(deleted, group=hr, article=2, position=1),
        ]
    )
    documents.mark_deleting(deleted.id)
    session.flush()
    search_service = SearchService(
        max_limit=services.settings.search_max_limit,
        session_factory=services.session_factory,
        search_statements=prepare_search_statements(
            search_index,
            max_limit=services.settings.search_max_limit,
            validity=AlwaysValid(),
        ),
    )

    found = search_service.find_answer_passages(admin, "Điều 2")

    assert [passage.document.id for passage in found.passages] == [kept.id]


# reading each part of a split question

ASKED = "Liệt kê Điều 2, và cho biết nghỉ phép năm"


def test_each_part_of_a_split_question_is_read_on_its_own(
    services: Services,
    search_index: InMemoryIndex,
    publish: Callable[..., Document],
    hr_reader: Principal,
    hr: Group,
    hr_docs: Collection,
) -> None:
    # One read of the whole question would stop at Điều 2: split, the part naming no
    # article is searched by meaning too
    document = publish(hr_docs, group_ids=(hr.id,))
    search_index.put(
        [
            _article_chunk(document, group=hr, article=2, position=1),
            _article_chunk(document, group=hr, article=2, position=2),
        ]
    )
    split = SplitInto("Liệt kê Điều 2", QUESTION)
    search_service = search_service_on(search_index, services=services, split=split)

    found = search_service.find_answer_passages(hr_reader, ASKED)

    assert split.questions == [ASKED]
    assert not found.are_named_articles
    # The article once, then the ranked passage it doesn't already hold
    article, ranked = found.passages
    assert (article.position, article.text) == (
        1,
        "Khoản 1 của Điều 2.\n\nKhoản 2 của Điều 2.",
    )
    assert ranked.position == 0


def test_an_article_two_parts_name_is_given_once(
    services: Services,
    search_index: InMemoryIndex,
    publish: Callable[..., Document],
    hr_reader: Principal,
    hr: Group,
    hr_docs: Collection,
) -> None:
    document = publish(hr_docs, group_ids=(hr.id,))
    search_index.put([_article_chunk(document, group=hr, article=2, position=1)])
    search_service = search_service_on(
        search_index,
        services=services,
        split=SplitInto("Điều 2 quy định gì?", "Điều 2 áp dụng cho ai?"),
    )

    found = search_service.find_answer_passages(hr_reader, ASKED)

    assert found.are_named_articles
    assert [passage.position for passage in found.passages] == [1]


def test_parts_naming_different_articles_are_answered_by_named_articles_only(
    services: Services,
    search_index: InMemoryIndex,
    publish: Callable[..., Document],
    hr_reader: Principal,
    hr: Group,
    hr_docs: Collection,
) -> None:
    document = publish(hr_docs, group_ids=(hr.id,))
    search_index.put(
        [
            _article_chunk(document, group=hr, article=2, position=1),
            _article_chunk(document, group=hr, article=3, position=2),
        ]
    )
    search_service = search_service_on(
        search_index, services=services, split=SplitInto("Điều 2", "Điều 3")
    )

    found = search_service.find_answer_passages(hr_reader, "Điều 2 và Điều 3")

    assert found.are_named_articles
    assert sorted(passage.position for passage in found.passages) == [1, 2]


def test_a_split_that_fails_reads_the_question_whole_and_logs_why(
    services: Services,
    search_index: InMemoryIndex,
    publish: Callable[..., Document],
    hr_reader: Principal,
    hr: Group,
    hr_docs: Collection,
    caplog: pytest.LogCaptureFixture,
) -> None:
    document = publish(hr_docs, group_ids=(hr.id,))
    search_index.put([_article_chunk(document, group=hr, article=2, position=1)])
    search_service = search_service_on(
        search_index, services=services, split=FailingSplit()
    )

    with caplog.at_level(logging.WARNING, logger="kb_server.services.search"):
        found = search_service.find_answer_passages(hr_reader, ASKED)

    # Read whole, the question names Điều 2, so the named read answers it
    assert found.are_named_articles
    assert "splitting the question failed (error); it was read whole" in caplog.text


def test_each_answer_read_logs_its_count_of_parts_and_reads(
    services: Services,
    search_index: InMemoryIndex,
    publish: Callable[..., Document],
    hr_reader: Principal,
    hr: Group,
    hr_docs: Collection,
    caplog: pytest.LogCaptureFixture,
) -> None:
    document = publish(hr_docs, group_ids=(hr.id,))
    search_index.put([_article_chunk(document, group=hr, article=2, position=1)])
    search_service = search_service_on(
        search_index, services=services, split=SplitInto("Liệt kê Điều 2", QUESTION)
    )

    with caplog.at_level(logging.INFO, logger="kb_server.services.search"):
        search_service.find_answer_passages(hr_reader, ASKED)

    # Two parts; the second's named read found nothing, so only its ranked read counts
    assert "answer read 2 parts in " in caplog.text
    assert ": 1 named, 1 ranked" in caplog.text


def test_each_part_logs_its_reads_and_their_stage_times(
    services: Services,
    search_index: InMemoryIndex,
    publish: Callable[..., Document],
    hr_reader: Principal,
    hr: Group,
    hr_docs: Collection,
    caplog: pytest.LogCaptureFixture,
) -> None:
    document = publish(hr_docs, group_ids=(hr.id,))
    search_index.put([_article_chunk(document, group=hr, article=2, position=1)])
    search_service = search_service_on(
        search_index, services=services, split=SplitInto("Liệt kê Điều 2", QUESTION)
    )

    with caplog.at_level(logging.INFO, logger="kb_server.services.search"):
        search_service.find_answer_passages(hr_reader, ASKED)

    parts = [
        record.getMessage()
        for record in caplog.records
        if record.getMessage().startswith("part ")
    ]
    # The second part's named read found nothing, so its ranked search ran too
    assert [line.split(";")[0] for line in parts] == [
        "part 1/2 'Liệt kê Điều 2', named articles: 1 passages",
        f"part 2/2 {QUESTION!r}, named articles: 0 passages",
        f"part 2/2 {QUESTION!r}, ranked search: 2 passages",
    ]
    assert "retrieve " in parts[0]
    assert "rerank[0] " in parts[2]
    assert "rerank[1] " in parts[2]
    # The parts are logged, never the passages they found
    assert "Khoản" not in caplog.text


def test_the_question_answered_is_logged(
    services: Services,
    search_index: InMemoryIndex,
    publish: Callable[..., Document],
    hr_reader: Principal,
    hr: Group,
    hr_docs: Collection,
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Questions are safe to log; the passages' text never is
    publish(hr_docs, group_ids=(hr.id,))
    search_service = search_service_on(
        search_index, services=services, split=SplitInto("Liệt kê Điều 2", QUESTION)
    )

    with caplog.at_level(logging.INFO, logger="kb_server.services.search"):
        search_service.find_answer_passages(hr_reader, ASKED)

    assert f"answering the question {ASKED!r}" in caplog.text


class FailingSplit:
    """A question splitter whose model gives no usable reply."""

    max_queries = 3

    def rewrite(self, query: str) -> list[str]:
        raise RewriteError("no reply")


def _article_chunk(
    document: Document,
    *,
    group: Group,
    article: int,
    position: int,
    headings: tuple[str, ...] | None = None,
) -> Chunk:
    """A chunk of `article` in `document`'s served version, readable by `group`."""
    return answering_chunk(
        document,
        version=1,
        group_ids=(group.id,),
        headings=headings or (f"Điều {article}.",),
        outline_numbers=(f"dieu:{article}",),
        position=position,
        text=f"Khoản {position} của Điều {article}.",
    )
