import uuid
from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet

from sqlalchemy.orm import Session, sessionmaker

from kb_server.domain.chunks import Guarded, KbChunks
from kb_server.domain.credentials import Principal
from kb_server.domain.errors import InvalidRequest
from kb_server.domain.search import DocumentSearched, Passage
from kb_server.search.statements import NAMED_ARTICLE_DEPTH, SearchStatements
from kb_server.services.access import read_access
from kb_server.storage.repositories.documents import DocumentRepository
from kb_server.storage.repositories.users import UserRepository
from salemdex_retrieval import Everything, or_
from salemdex_retrieval.engine import Passage as FoundPassage
from salemdex_retrieval.filters import Filter


class SearchService:
    """Searches the index for passages, showing each asker only what they may read.

    Unlike the other services, it lives for the whole app and holds a session factory,
    not a request's session: each database read is a short transaction of its own, so
    no connection is held while the models embed and rerank.
    """

    def __init__(
        self,
        *,
        max_limit: int,
        session_factory: sessionmaker[Session],
        search_statements: SearchStatements,
    ) -> None:
        """Build the service.

        Args:
            max_limit: The most passages one search may ask for (`KB_SEARCH_MAX_LIMIT`).
            session_factory: Opens the short transactions for the asker's groups and
                the titles.
            search_statements: The statements searches run, given the question and
                the asker's access filter; they check validity at every gate. The
                ranked one returns `max_limit` passages.
        """
        self._max_limit = max_limit
        self._session_factory = session_factory
        self._search_statements = search_statements

    def search(
        self, principal: Principal, question: str, *, limit: int | None = None
    ) -> list[Passage]:
        """Return the passages that best answer `question`, best first.

        Args:
            principal: Who asks; they see only documents they may read.
            question: What to search for.
            limit: The most passages to return; left out, the maximum allowed.

        Returns:
            At most `limit` passages. Fewer when fewer are found or visible: a hidden
            document is never hinted at.

        Raises:
            InvalidRequest: `limit` is above the maximum allowed.
        """
        if limit is None:
            limit = self._max_limit
        if limit > self._max_limit:
            raise InvalidRequest(f"limit can be at most {self._max_limit}")

        access_filter = self._read_access_filter(principal)
        search_result = self._search_statements.ranked.execute(
            question, where=access_filter
        )
        # The statement takes the most any search may ask for. Its rerank reads every
        # candidate whatever the limit, so cutting here keeps the same best passages
        return self._to_passages(search_result.passages[:limit])

    def read_named_articles(self, principal: Principal, question: str) -> list[Passage]:
        """Return every chunk of the articles `question` names, as passages, unranked.

        The articles come from every document `principal` may read: "Điều 2" names
        the Điều 2 of each. Nothing is ranked, so the reranker, which barely reads a
        number, can't drop the article the question asks for.

        Args:
            principal: Who asks; they see only documents they may read.
            question: The question as asked, read for article numbers ("Điều 15").

        Returns:
            The articles' chunks, in no useful order. Empty when the question names no
            article, none is visible, or the chunks reach `NAMED_ARTICLE_DEPTH`: the
            read may then have cut an article short, and part of an article must not
            pass for the whole.
        """
        access_filter = self._read_access_filter(principal)
        search_result = self._search_statements.named_articles.execute(
            question, where=access_filter
        )
        if len(search_result.passages) >= NAMED_ARTICLE_DEPTH:
            return []
        return self._to_passages(search_result.passages)

    def _read_access_filter(self, principal: Principal) -> Filter:
        """Return the filter of what `principal` may see, read in a short transaction."""
        with self._session_factory.begin() as session:
            access = read_access(principal, users=UserRepository(session))
        if access is None:
            return Everything()
        # An empty `in_` matches nothing, so a reader needs no case of their own
        return or_(
            Guarded.access_group_ids.any_of(access.group_ids),
            Guarded.collection_id.in_(access.managed_collection_ids),
        )

    def _to_passages(self, found: Sequence[FoundPassage]) -> list[Passage]:
        """Return `found` as search shows them, with their documents' titles, in order."""
        if not found:
            return []
        titles = self._read_titles({_document_id(passage) for passage in found})
        # A document deleted or deactivated since the last gate has no title: dropped
        return [
            _to_passage(passage, titles=titles)
            for passage in found
            if _document_id(passage) in titles
        ]

    def _read_titles(
        self, document_ids: AbstractSet[uuid.UUID]
    ) -> dict[uuid.UUID, str]:
        """Return the titles of the served documents among these, in a short transaction."""
        with self._session_factory.begin() as session:
            return DocumentRepository(session).served_titles(document_ids)


def _document_id(passage: FoundPassage) -> uuid.UUID:
    """Return the id of the document `passage` comes from."""
    return passage.chunk[KbChunks.document_id]


def _to_passage(passage: FoundPassage, *, titles: Mapping[uuid.UUID, str]) -> Passage:
    """Return a found passage as search shows it, with its document's title."""
    chunk = passage.chunk
    return Passage(
        text=chunk.text,
        headings=tuple(chunk[KbChunks.headings]),
        document=DocumentSearched(
            id=chunk[KbChunks.document_id],
            title=titles[chunk[KbChunks.document_id]],
            version=chunk[KbChunks.document_version],
        ),
        position=chunk[KbChunks.position],
    )
