import time
import uuid
from collections.abc import Iterable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from logging import getLogger

from sqlalchemy.orm import Session, sessionmaker

from kb_server.domain.chunks import Guarded, KbChunks
from kb_server.domain.credentials import Principal
from kb_server.domain.errors import InvalidRequest
from kb_server.domain.search import AnswerPassages, DocumentSearched, Passage
from kb_server.search.statements import (
    NAMED_ARTICLE_DEPTH,
    SearchStatements,
    named_articles,
)
from kb_server.services.access import read_access
from kb_server.storage.repositories.documents import DocumentRepository
from kb_server.storage.repositories.users import UserRepository
from salemdex_retrieval import Chunk, Everything, or_
from salemdex_retrieval.engine import Passage as FoundPassage
from salemdex_retrieval.engine import SearchResult, StageTiming, Stretch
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
                ranked passages an answer is written from, for each part.
        """
        self._max_limit = max_limit
        self._session_factory = session_factory
        self._search_statements = search_statements
        # Statements compare by value: a search equal to it is a named-article read
        self._named_read = named_articles(depth=NAMED_ARTICLE_DEPTH)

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

        The question is split into the parts it asks, and each part is read on its
        own: the articles it names, when it names any `principal` may read, every
        chunk of each, from every document they may read ("Điều 2" names the Điều 2
        of each), unranked, so the reranker, which barely reads a number, can't drop
        the article asked for; otherwise, the passages that best answer it. Each
        article of each document comes once, as one passage, its chunks joined in
        reading order, however many parts name it, so an answer cites it once; a
        ranked passage it holds isn't repeated. A read of `NAMED_ARTICLE_DEPTH`
        chunks may hold part of an article; it's kept, and logged. A split that fails
        reads the question whole, and is logged.

        Args:
            principal: Who asks; they see only documents they may read.
            question: The question as asked, split by the answering model, and read
                for article numbers ("Điều 15").

        Returns:
            The passages: one per article per document (one per run of chunks,
            should a chunk in the middle be missing), then each part's ranked ones
            best first, at most `KB_ANSWER_PASSAGES` per part. Whether they're
            named articles only, so the answer may quote them.

        Raises:
            RuntimeError: Answering is off, so no statement for answers was prepared.
        """
        read = self._search_statements.named_article_or_ranked_per_part
        if read is None:
            raise RuntimeError("answers are off: no model splits the question")
        access_filter = self._read_access_filter(principal)
        # Questions are safe to log (decided 2026-12-21); document text never is
        logger.info("answering the question %r", question)
        started = time.monotonic()
        result = read.execute(question, where=access_filter)
        seconds = time.monotonic() - started
        if result.failed_decompositions:
            # Codes only, never the question
            logger.warning(
                "splitting the question failed (%s); it was read whole",
                ", ".join(sorted(result.failed_decompositions.values())),
            )

        named = [
            found
            for found in result.searches
            if found.passages and found.statement == self._named_read
        ]
        ranked = [
            found
            for found in result.searches
            if found.passages and found.statement != self._named_read
        ]
        for found in named:
            if len(found.passages) >= NAMED_ARTICLE_DEPTH:
                # Counts only: never seen, so this says whether it ever happens
                logger.warning(
                    "a named-article read reached its depth of %d chunks; an article "
                    "may be cut short",
                    NAMED_ARTICLE_DEPTH,
                )
        self._log_parts(result.searches)
        stretches = _distinct_stretches(found.stretches for found in named)
        chunk_ids_read = {chunk.id for stretch in stretches for chunk in stretch.chunks}
        ranked_passages = _distinct_passages(
            (found.passages for found in ranked), leaving_out=chunk_ids_read
        )
        logger.info(
            "answer read %d parts in %.1f s: %d named, %d ranked",
            len({found.query for found in result.searches}),
            seconds,
            len(named),
            len(ranked),
        )
        return AnswerPassages(
            passages=(
                *self._to_article_passages(stretches),
                *self._to_passages(ranked_passages),
            ),
            are_named_articles=bool(named) and not ranked,
        )

    def _log_parts(self, searches: Sequence[SearchResult]) -> None:
        """Log, for each part in order, each read it ran: which, what it found, its stages' times."""
        queries = list(dict.fromkeys(found.query for found in searches))
        for found in searches:
            number = queries.index(found.query) + 1
            # Stages hold settings and names only, never a passage's text
            logger.info(
                "part %d/%d %r, %s: %d passages; %s",
                number,
                len(queries),
                found.query,
                "named articles"
                if found.statement == self._named_read
                else "ranked search",
                len(found.passages),
                ", ".join(_stage_time(timing) for timing in found.stage_timings),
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


def _stage_time(timing: StageTiming) -> str:
    """Return a stage's name, and its branch inside a union, with its time."""
    branch = "".join(f"[{position}]" for position in timing.branch)
    return f"{type(timing.stage).__name__.lower()}{branch} {timing.seconds:.2f} s"


def _distinct_stretches(each_read: Iterable[Sequence[Stretch]]) -> list[Stretch]:
    """Return the stretches of every read in order, each run of chunks once."""
    seen: set[tuple[uuid.UUID, ...]] = set()
    distinct: list[Stretch] = []
    for stretches in each_read:
        for stretch in stretches:
            chunk_ids = tuple(chunk.id for chunk in stretch.chunks)
            if chunk_ids not in seen:
                seen.add(chunk_ids)
                distinct.append(stretch)
    return distinct


def _distinct_passages(
    each_read: Iterable[Sequence[FoundPassage]], *, leaving_out: AbstractSet[uuid.UUID]
) -> list[FoundPassage]:
    """Return the passages of every read in order, each chunk once, none left out."""
    seen = set(leaving_out)
    distinct: list[FoundPassage] = []
    for passages in each_read:
        for passage in passages:
            if passage.chunk.id not in seen:
                seen.add(passage.chunk.id)
                distinct.append(passage)
    return distinct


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
