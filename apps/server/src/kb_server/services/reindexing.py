"""Queueing documents to be indexed again, without uploading them again."""

import uuid
from collections.abc import Iterable
from dataclasses import dataclass

from kb_server.domain.documents import Document
from kb_server.domain.errors import DocumentNotFound
from kb_server.storage.repositories.documents import DocumentRepository
from kb_server.storage.repositories.jobs import JobRepository


@dataclass(frozen=True, kw_only=True)
class ReindexCounts:
    """What happened to each document asked to be indexed again.

    Attributes:
        queued: Documents given a new index job.
        already_waiting: Documents skipped because a job that will index them is
            queued already.
        not_prepared: Documents skipped because their current version has no prepared
            output to index: it isn't prepared yet, or preparing it failed.
    """

    queued: int
    already_waiting: int
    not_prepared: int


class ReindexService:
    """Queues index jobs for documents already prepared, for the worker to run.

    An index job embeds the saved chunks again, so it picks up a new embedded text,
    embedder or collection, but not a new way of chunking. It has no permission
    checks: only the operator's command calls it.
    """

    def __init__(self, *, documents: DocumentRepository, jobs: JobRepository) -> None:
        self._documents = documents
        self._jobs = jobs

    def reindex_all(self) -> ReindexCounts:
        """Queue an index job for every active document that can be indexed."""
        return self._queue(self._documents.list_active())

    def reindex(self, document_id: uuid.UUID) -> ReindexCounts:
        """Queue an index job for one document, if it can be indexed.

        Args:
            document_id: The document to index again, at its current version.

        Returns:
            The counts, adding up to one.

        Raises:
            DocumentNotFound: There's no active document with this id.
        """
        document = self._documents.get(document_id)
        if document is None or document.status != "active":
            raise DocumentNotFound()
        return self._queue([document])

    def _queue(self, documents: Iterable[Document]) -> ReindexCounts:
        """Queue an index job for each of `documents`, skipping those it can't help."""
        queued = already_waiting = not_prepared = 0
        for document in documents:
            if self._jobs.has_queued(
                document.id,
                document.current_version,
                # A prepare job queues the index job itself when it's done
                kinds=("prepare", "index"),
            ):
                already_waiting += 1
            elif not self._is_prepared(document):
                not_prepared += 1
            else:
                self._jobs.add(
                    kind="index",
                    document_id=document.id,
                    version=document.current_version,
                    created_by=None,
                )
                queued += 1
        return ReindexCounts(
            queued=queued, already_waiting=already_waiting, not_prepared=not_prepared
        )

    def _is_prepared(self, document: Document) -> bool:
        """Return whether the document's current version has been prepared."""
        version = self._documents.get_version(document.id, document.current_version)
        return version is not None and "preparation" in (version.provenance or {})
