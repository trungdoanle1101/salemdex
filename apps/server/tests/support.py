"""Helpers for the tests. Fixtures live in conftest.py."""

import hashlib
import uuid
from collections.abc import Sequence
from datetime import datetime, timedelta
from typing import BinaryIO

from sqlalchemy import update
from sqlalchemy.orm import Session

from kb_server.domain.chunks import KbChunks
from kb_server.domain.credentials import Principal
from kb_server.domain.documents import Document
from kb_server.search.references import find_outline_reference
from kb_server.search.statements import (
    CHUNKS,
    CROSS_ENCODER,
    OUTLINE_REFERENCE,
    SPLIT_QUESTION,
    SearchStatements,
    meaning_and_reference,
    named_article_or_ranked_per_part,
)
from kb_server.search.validity import ServedVersionsOnly
from kb_server.services.answers import AnswerService
from kb_server.services.auth import AuthService
from kb_server.services.search import SearchService
from kb_server.storage.files import FileStore
from kb_server.storage.models import StoredFileRow, UserRow
from kb_server.wiring import Services, build_search_service
from salemdex_retrieval import Chunk, Engine
from salemdex_retrieval.embedders.fake import FakeDenseEmbedder
from salemdex_retrieval.engine import Validity
from salemdex_retrieval.index import Index, InMemoryIndex
from salemdex_retrieval.llms.fake import FakeLlm, ScriptedReply
from salemdex_retrieval.rerankers.fake import FakeReranker
from salemdex_retrieval.rewriters import QueryRewriter

PASSWORD = "correct horse battery"
MAX_UPLOAD_MB = 1  # small, so the size limit is cheap to test

# What search tests ask; every chunk `publish` indexes holds its words
QUESTION = "nghỉ phép năm"
SEARCH_EMBEDDER = FakeDenseEmbedder(size=KbChunks.dense.size)


def search_index() -> InMemoryIndex:
    """Return an empty in-memory index of `KbChunks`, embedding with the fake model.

    It gives the lookup scan the API's index gives, with the same parser.
    """
    return InMemoryIndex(
        schema=KbChunks,
        embedders={KbChunks.dense: SEARCH_EMBEDDER},
        lookups={OUTLINE_REFERENCE: find_outline_reference},
    )


class SplitInto:
    """A question splitter giving fixed parts, or the question whole when given none,
    and recording each question it reads."""

    max_queries = 3

    def __init__(self, *parts: str) -> None:
        self.parts = parts
        self.questions: list[str] = []

    def rewrite(self, query: str) -> Sequence[str]:
        self.questions.append(query)
        return self.parts or (query,)


def prepare_search_statements(
    index: Index,
    *,
    max_limit: int,
    validity: Validity,
    answer_passages: int = 5,
    split: QueryRewriter | None = None,
) -> SearchStatements:
    """Return the API's statements prepared on `index`, with the fake models.

    The ranked one returns `max_limit` passages, as `KB_SEARCH_MAX_LIMIT` sets it, and
    the one for answers ranks `answer_passages` per part, as `KB_ANSWER_PASSAGES`
    does. `split` splits questions for answers; left out, each is read whole.
    """
    engine = Engine(
        validity=validity,
        indexes={CHUNKS: index},
        rerankers={CROSS_ENCODER: FakeReranker()},
        query_rewriters={SPLIT_QUESTION: split if split is not None else SplitInto()},
    )
    return SearchStatements(
        ranked=engine.prepare(meaning_and_reference(depth=10, limit=max_limit)),
        named_article_or_ranked_per_part=engine.prepare(
            named_article_or_ranked_per_part(depth=10, limit=answer_passages)
        ),
    )


def search_service_on(
    index: Index,
    *,
    services: Services,
    answer_passages: int = 5,
    split: QueryRewriter | None = None,
) -> SearchService:
    """Return the API's search service on `index`, with the fake models.

    Answers not from a named article are written from `answer_passages` passages per
    part; `split` splits questions, each read whole when it's left out.
    """
    return build_search_service(
        services,
        search_statements=prepare_search_statements(
            index,
            max_limit=services.settings.search_max_limit,
            validity=ServedVersionsOnly(services.session_factory),
            answer_passages=answer_passages,
            split=split,
        ),
    )


def answer_with_fake_model(
    search_service: SearchService,
    *,
    replies: list[ScriptedReply],
    judge: FakeLlm | None = None,
) -> tuple[AnswerService, FakeLlm]:
    """Return an answer service whose model gives `replies`, and that model.

    `judge` checks the answers; without one, it finds none offensive.
    """
    llm = FakeLlm(replies)
    service = AnswerService(
        search=search_service,
        llm=llm,
        judge=judge or FakeLlm(['{"offensive": false}'] * len(replies)),
        max_output_tokens=256,
    )
    return service, llm


class FakeClock:
    """A clock that only moves when told to."""

    def __init__(self, now: datetime) -> None:
        self.now = now

    def __call__(self) -> datetime:
        return self.now

    def advance(self, by: timedelta) -> None:
        self.now += by


def sign_in(auth: AuthService, email: str) -> tuple[str, Principal]:
    """Log in as email (whose password is PASSWORD): the session token and its principal."""
    issued = auth.login(email, PASSWORD)
    assert issued is not None, f"could not log in as {email}"
    principal = auth.resolve(issued.token)
    assert principal is not None
    return issued.token, principal


def deactivate(session: Session, user_id: uuid.UUID) -> None:
    session.execute(
        update(UserRow).where(UserRow.id == user_id).values(is_active=False)
    )


def bearer(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


class RefusingStore:
    """A FileStore that fails like a full or read-only disk: on put, or on delete.

    Wraps a real store for everything else, and records the keys it was asked to put.
    """

    def __init__(
        self,
        store: FileStore,
        *,
        on_put: OSError | None = None,
        on_delete: OSError | None = None,
    ) -> None:
        self._store = store
        self._on_put = on_put
        self._on_delete = on_delete
        self.put_keys: list[str] = []

    def put(self, key: str, data: BinaryIO, *, size: int, media_type: str) -> None:
        self.put_keys.append(key)
        if self._on_put is not None:
            raise self._on_put
        self._store.put(key, data, size=size, media_type=media_type)

    def open(self, key: str) -> BinaryIO:
        return self._store.open(key)

    def exists(self, key: str) -> bool:
        return self._store.exists(key)

    def delete(self, key: str) -> None:
        if self._on_delete is not None:
            raise self._on_delete
        self._store.delete(key)

    def delete_folder(self, folder: str) -> int:
        if self._on_delete is not None:
            raise self._on_delete
        return self._store.delete_folder(folder)


def add_stored_file(session: Session) -> uuid.UUID:
    """A stored_files row of its own (the file store isn't part of these tests)."""
    sha256 = hashlib.sha256(uuid.uuid4().bytes).hexdigest()
    row = StoredFileRow(
        sha256=sha256, size=1, media_type="text/plain", storage_key=f"k/{sha256}"
    )
    session.add(row)
    session.flush()
    return row.id


def answering_chunk(
    document: Document,
    *,
    version: int,
    group_ids: tuple[uuid.UUID, ...],
    headings: tuple[str, ...],
    outline_numbers: tuple[str, ...] = (),
    position: int = 0,
    text: str = f"Người lao động có 12 ngày {QUESTION}.",
) -> Chunk:
    """A chunk of `document` at `version`, by default the first, holding QUESTION's words.

    Its reading unit is its article, as the index job gives it, or else its own.
    """
    return Chunk(
        id=uuid.uuid5(document.id, f"{version}:{position}"),
        text=text,
        embedded_text=text,
        field_values=[
            KbChunks.access_group_ids.value(sorted(group_ids)),
            KbChunks.collection_id.value(document.collection_id),
            KbChunks.document_id.value(document.id),
            KbChunks.document_version.value(version),
            KbChunks.position.value(position),
            KbChunks.headings.value(headings),
            KbChunks.outline_numbers.value(outline_numbers),
            KbChunks.reading_unit.value(
                reading_unit_of(outline_numbers, position=position)
            ),
        ],
    )


def reading_unit_of(outline_numbers: tuple[str, ...], *, position: int) -> str:
    """Return the reading unit the index job gives a chunk with these outline numbers."""
    articles = [number for number in outline_numbers if number.startswith("dieu:")]
    return articles[0] if articles else f"chunk:{position}"
