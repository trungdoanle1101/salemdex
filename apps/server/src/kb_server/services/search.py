import uuid
from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from logging import getLogger

from sqlalchemy.orm import Session, sessionmaker

from kb_server.domain.chunks import Guarded, KbChunks
from kb_server.domain.credentials import Principal
from kb_server.domain.errors import InvalidRequest
from kb_server.domain.search import AnswerPassages, DocumentSearched, Passage
from kb_server.search.statements import NAMED_ARTICLE_DEPTH, SearchStatements
from kb_server.services.access import read_access
from kb_server.storage.repositories.documents import DocumentRepository
from kb_server.storage.repositories.users import UserRepository
from salemdex_retrieval import Chunk, Everything, or_
from salemdex_retrieval.engine import Passage as FoundPassage
from salemdex_retrieval.engine import Stretch
from salemdex_retrieval.filters import Filter

logger = getLogger(__name__)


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
                ranked one returns `max_limit` passages; the one for answers, the
                ranked passages an answer is written from.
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

    def find_answer_passages(
        self, principal: Principal, question: str
    ) -> AnswerPassages:
        """Return what an answer to `question` is written from.

        The articles `question` names, when it names any `principal` may read: every
        chunk of each, from every document they may read ("Điều 2" names the Điều 2
        of each), unranked, so the reranker, which barely reads a number, can't drop
        the article asked for. Otherwise, the passages that best answer it. A read of
        `NAMED_ARTICLE_DEPTH` chunks may hold part of an article; it's kept, and
        logged. Each article of each document comes as one passage, its chunks
        joined in reading order, so an answer cites the article once.

        Args:
            principal: Who asks; they see only documents they may read.
            question: The question as asked, read for article numbers ("Điều 15").

        Returns:
            The passages, and whether they're the named articles: one per article
            per document, in no useful order (one per run of chunks, should a chunk
            in the middle be missing); ranked ones best first, at most
            `KB_ANSWER_PASSAGES` of them.
        """
        access_filter = self._read_access_filter(principal)
        look_up = self._search_statements.named_article_or_ranked
        result = look_up.execute(question, where=access_filter)
        answered = result.searches[-1]
        # The named read comes first; the ranked search runs only when it finds nothing
        are_named_articles = answered.statement == look_up.statement.statements[0]
        if are_named_articles and len(answered.passages) >= NAMED_ARTICLE_DEPTH:
            # Counts only: never seen, so this says whether it ever happens
            logger.warning(
                "a named-article read reached its depth of %d chunks; an article "
                "may be cut short",
                NAMED_ARTICLE_DEPTH,
            )
        passages = (
            self._to_article_passages(answered.stretches)
            if are_named_articles
            else self._to_passages(answered.passages)
        )
        return AnswerPassages(
            passages=tuple(passages), are_named_articles=are_named_articles
        )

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

    def _to_article_passages(self, stretches: Sequence[Stretch]) -> list[Passage]:
        """Return each stretch as one passage, with its document's title, in order."""
        if not stretches:
            return []
        titles = self._read_titles(
            {_document_id_of(stretch.chunks[0]) for stretch in stretches}
        )
        # A document deleted or deactivated since the last gate has no title: dropped
        return [
            _stretch_to_passage(stretch, titles=titles)
            for stretch in stretches
            if _document_id_of(stretch.chunks[0]) in titles
        ]

    def _read_titles(
        self, document_ids: AbstractSet[uuid.UUID]
    ) -> dict[uuid.UUID, str]:
        """Return the titles of the served documents among these, in a short transaction."""
        with self._session_factory.begin() as session:
            return DocumentRepository(session).served_titles(document_ids)


def _document_id(passage: FoundPassage) -> uuid.UUID:
    """Return the id of the document `passage` comes from."""
    return _document_id_of(passage.chunk)


def _document_id_of(chunk: Chunk) -> uuid.UUID:
    """Return the id of the document `chunk` comes from."""
    return chunk[KbChunks.document_id]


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


def _stretch_to_passage(
    stretch: Stretch, *, titles: Mapping[uuid.UUID, str]
) -> Passage:
    """Return a run of an article's chunks as one passage, with its document's title.

    Its text is the chunks' joined by a blank line, as Markdown keeps paragraphs
    apart; its headings, those every chunk shares, so the article's and not a khoản
    one chunk starts; its position, the first chunk's, so passages still sort into
    reading order.
    """
    first = stretch.chunks[0]
    document_id = _document_id_of(first)
    return Passage(
        text="\n\n".join(chunk.text for chunk in stretch.chunks),
        headings=_shared_headings(stretch.chunks),
        document=DocumentSearched(
            id=document_id,
            title=titles[document_id],
            version=first[KbChunks.document_version],
        ),
        position=first[KbChunks.position],
    )


def _shared_headings(chunks: Sequence[Chunk]) -> tuple[str, ...]:
    """Return the headings every one of `chunks` starts with, outermost first."""
    shared: list[str] = []
    for level in zip(*(chunk[KbChunks.headings] for chunk in chunks), strict=False):
        if len(set(level)) > 1:
            break
        shared.append(level[0])
    return tuple(shared)
