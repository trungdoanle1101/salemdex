"""Queueing documents to be indexed again: which get a job, and which are skipped."""

import uuid
from collections.abc import Callable
from datetime import UTC, datetime

import pytest
from sqlalchemy import select, update
from sqlalchemy.orm import Session

from kb_server.domain.collections import Collection
from kb_server.domain.documents import Document
from kb_server.domain.errors import DocumentNotFound
from kb_server.services.reindexing import ReindexCounts, ReindexService
from kb_server.storage.models import DocumentRow, IndexingJobRow
from kb_server.storage.repositories.collections import CollectionRepository
from kb_server.storage.repositories.documents import DocumentRepository
from kb_server.storage.repositories.jobs import JobRepository

NOW = datetime(2026, 12, 22, 9, 0, tzinfo=UTC)

QUEUED = ReindexCounts(queued=1, already_waiting=0, not_prepared=0)
ALREADY_WAITING = ReindexCounts(queued=0, already_waiting=1, not_prepared=0)
NOT_PREPARED = ReindexCounts(queued=0, already_waiting=0, not_prepared=1)


@pytest.fixture
def service(documents: DocumentRepository, jobs: JobRepository) -> ReindexService:
    return ReindexService(documents=documents, jobs=jobs)


@pytest.fixture
def docs(collections: CollectionRepository) -> Collection:
    return collections.add(slug="docs", title="Docs", description="")


@pytest.fixture
def prepared(
    publish: Callable[..., Document], docs: Collection, documents: DocumentRepository
) -> Callable[[], Document]:
    """prepared() -> an active document whose version 1 was prepared and indexed."""

    def make() -> Document:
        document = publish(docs)
        documents.set_provenance(document.id, 1, {"preparation": {}, "index": {}})
        return document

    return make


def index_jobs(session: Session) -> list[tuple[uuid.UUID, int | None, str]]:
    rows = session.scalars(select(IndexingJobRow).where(IndexingJobRow.kind == "index"))
    return [(row.document_id, row.version, row.status) for row in rows]


def set_status(session: Session, document: Document, status: str) -> None:
    session.execute(
        update(DocumentRow).where(DocumentRow.id == document.id).values(status=status)
    )
    session.expire_all()


def test_a_prepared_document_gets_an_index_job_for_its_current_version(
    service: ReindexService, prepared: Callable[[], Document], session: Session
) -> None:
    document, _other = prepared(), prepared()

    assert service.reindex(document.id) == QUEUED

    assert index_jobs(session) == [(document.id, 1, "queued")]


def test_every_active_document_is_queued(
    service: ReindexService, prepared: Callable[[], Document], session: Session
) -> None:
    first, second = prepared(), prepared()

    counts = service.reindex_all()

    assert counts == ReindexCounts(queued=2, already_waiting=0, not_prepared=0)
    assert {job[0] for job in index_jobs(session)} == {first.id, second.id}


def test_asking_twice_queues_one_job(
    service: ReindexService, prepared: Callable[[], Document], session: Session
) -> None:
    document = prepared()

    service.reindex(document.id)

    assert service.reindex(document.id) == ALREADY_WAITING
    assert len(index_jobs(session)) == 1


def test_a_document_waiting_to_be_prepared_is_skipped(
    service: ReindexService,
    prepared: Callable[[], Document],
    jobs: JobRepository,
    session: Session,
) -> None:
    # Its prepare job queues the index job itself
    document = prepared()
    jobs.add(kind="prepare", document_id=document.id, version=1, created_by=None)

    assert service.reindex(document.id) == ALREADY_WAITING
    assert index_jobs(session) == []


def test_a_running_index_job_doesnt_stop_a_new_one(
    service: ReindexService, prepared: Callable[[], Document], jobs: JobRepository
) -> None:
    # It may have started before the change to pick up
    document = prepared()
    running = jobs.add(
        kind="index", document_id=document.id, version=1, created_by=None
    )
    jobs.claim(running.id, now=NOW)

    assert service.reindex(document.id) == QUEUED


def test_a_document_never_prepared_is_skipped(
    service: ReindexService,
    publish: Callable[..., Document],
    docs: Collection,
    session: Session,
) -> None:
    document = publish(docs)

    assert service.reindex(document.id) == NOT_PREPARED
    assert index_jobs(session) == []


@pytest.mark.parametrize("status", ["draft", "deleting"])
def test_a_document_that_isnt_active_is_never_queued(
    service: ReindexService,
    prepared: Callable[[], Document],
    session: Session,
    status: str,
) -> None:
    document = prepared()
    set_status(session, document, status)

    assert service.reindex_all().queued == 0
    with pytest.raises(DocumentNotFound):
        service.reindex(document.id)
    assert index_jobs(session) == []


def test_an_unknown_document_is_refused(service: ReindexService) -> None:
    with pytest.raises(DocumentNotFound):
        service.reindex(uuid.uuid4())
