from collections.abc import Callable, Generator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING

from argon2 import PasswordHasher
from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import Session, sessionmaker

from document_processor.chunking.outline_chunker import OutlineChunker
from document_processor.chunking.tokenizer import WordTokenizer
from kb_server.domain.chunks import KbChunks
from kb_server.indexing.handlers import (
    IndexTools,
    JobTools,
    ProfileChooser,
)
from kb_server.indexing.worker import Worker
from kb_server.search.references import find_outline_reference
from kb_server.search.splitting import question_splitter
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
from kb_server.services.collections import CollectionService
from kb_server.services.documents import DocumentService
from kb_server.services.groups import GroupService
from kb_server.services.passwords import Passwords
from kb_server.services.reindexing import ReindexService
from kb_server.services.search import SearchService
from kb_server.services.users import UserService
from kb_server.settings import Settings
from kb_server.storage.files import FileStore, LocalFileStore
from kb_server.storage.repositories.collections import CollectionRepository
from kb_server.storage.repositories.credentials import CredentialRepository
from kb_server.storage.repositories.documents import DocumentRepository
from kb_server.storage.repositories.files import StoredFileRepository
from kb_server.storage.repositories.groups import GroupRepository
from kb_server.storage.repositories.jobs import JobRepository
from kb_server.storage.repositories.users import UserRepository
from salemdex_retrieval import Engine as SalemdexEngine
from salemdex_retrieval.embedders import DenseEmbedder
from salemdex_retrieval.errors import ModelLoadError, SchemaMismatchError
from salemdex_retrieval.filters import FilterParser
from salemdex_retrieval.index import Index
from salemdex_retrieval.llms import Llm
from salemdex_retrieval.rerankers import Reranker

if TYPE_CHECKING:
    # for annotations only: importing these for real is left to the worker
    from qdrant_client import QdrantClient


def utc_now() -> datetime:
    return datetime.now(UTC)


@dataclass(frozen=True, kw_only=True)
class Services:
    settings: Settings
    sql_engine: Engine
    files: FileStore
    session_factory: sessionmaker[Session]
    passwords: Passwords
    clock: Callable[[], datetime] = utc_now


def build_services(settings: Settings) -> Services:
    engine = create_engine(url=settings.database_url, pool_pre_ping=True)
    session_factory = sessionmaker(engine)
    return Services(
        settings=settings,
        sql_engine=engine,
        files=build_file_store(settings),
        session_factory=session_factory,
        passwords=Passwords(hasher=PasswordHasher()),
    )


def build_worker(services: Services, *, job_tools: JobTools) -> Worker:
    settings = services.settings
    return Worker(
        session_factory=services.session_factory,
        tools=job_tools,
        max_attempts=settings.job_max_attempts,
        poll_interval=timedelta(seconds=settings.worker_poll_seconds),
        job_timeout=timedelta(minutes=settings.job_timeout_minutes),
        now=services.clock,
    )


def close_services(services: Services) -> None:
    services.sql_engine.dispose()


def build_user_service(session: Session, services: Services) -> UserService:
    return UserService(
        users=UserRepository(session),
        groups=GroupRepository(session),
        credentials=CredentialRepository(session),
        passwords=services.passwords,
        now=services.clock,
    )


def build_auth_service(session: Session, services: Services) -> AuthService:
    return AuthService(
        users=UserRepository(session),
        credentials=CredentialRepository(session),
        passwords=services.passwords,
        session_ttl=timedelta(hours=services.settings.session_ttl_hours),
        now=services.clock,
    )


def build_group_service(session: Session) -> GroupService:
    return GroupService(groups=GroupRepository(session), users=UserRepository(session))


def build_collection_service(session: Session) -> CollectionService:
    return CollectionService(
        collections=CollectionRepository(session),
        groups=GroupRepository(session),
        users=UserRepository(session),
    )


def build_document_service(session: Session, services: Services) -> DocumentService:
    return DocumentService(
        documents=DocumentRepository(session),
        collections=CollectionRepository(session),
        users=UserRepository(session),
        groups=GroupRepository(session),
        stored_files=StoredFileRepository(session),
        jobs=JobRepository(session),
        max_upload_bytes=services.settings.max_upload_mb * 1024 * 1024,
        files=services.files,
    )


def build_reindex_service(session: Session) -> ReindexService:
    return ReindexService(
        documents=DocumentRepository(session), jobs=JobRepository(session)
    )


def build_file_store(settings: Settings) -> FileStore:
    match settings.storage_kind:
        case "local":
            assert settings.storage_path is not None
            return LocalFileStore(settings.storage_path)
        case "s3":
            raise NotImplementedError("s3 storage not yet implemented")


def build_search_service(
    services: Services, *, search_statements: SearchStatements
) -> SearchService:
    """Return the search service the API holds for its whole life.

    Args:
        services: What every process builds; its settings and session factory are
            used.
        search_statements: The statements searches run, prepared by
            `open_search_tools` with the models.

    Returns:
        The service, built once, not per request.
    """
    return SearchService(
        max_limit=services.settings.search_max_limit,
        session_factory=services.session_factory,
        search_statements=search_statements,
    )


@contextmanager
def open_chat_llm(settings: Settings) -> Generator[Llm | None, None, None]:
    """Yield the model that writes answers, or None when answering is off.

    Answering is off while `KB_CHAT_URL` and `KB_CHAT_MODEL` are both unset; then
    `POST /answer` and `/openai/v1/chat/completions` answer 503.

    Raises:
        ToolSetupError: Only one of the two is set, or the adapter refuses them.
    """
    if settings.chat_url is None and settings.chat_model is None:
        yield None
        return
    if settings.chat_url is None or settings.chat_model is None:
        raise ToolSetupError(
            "KB_CHAT_URL and KB_CHAT_MODEL must be set together: one is missing"
        )
    # Imported here, like the models: only the API's answers need httpx's client
    from salemdex_retrieval.llms.openai_compatible import OpenAICompatibleLlm

    try:
        llm = OpenAICompatibleLlm(
            model=settings.chat_model,
            base_url=settings.chat_url,
            timeout_seconds=settings.chat_timeout_seconds,
        )
    except (ValueError, TypeError) as error:
        raise ToolSetupError(f"can't set up the answering model: {error}") from error
    with llm:
        yield llm


def build_answer_service(
    services: Services, *, search_service: SearchService, llm: Llm
) -> AnswerService:
    """Return the answer service the API holds for its whole life.

    Args:
        services: What every process builds; its settings are used.
        search_service: Finds the passages each answer is written from.
        llm: Writes the answers and checks them, from `open_chat_llm`.

    Returns:
        The service, built once, not per request.
    """
    settings = services.settings
    return AnswerService(
        search=search_service,
        llm=llm,
        judge=llm,
        max_output_tokens=settings.chat_max_output_tokens,
    )


class ToolSetupError(Exception):
    """The worker's or the API's tools can't be built.

    A setting is missing or wrong, a model can't be loaded or gives rows that don't
    fit its vector, or Qdrant can't be reached or holds a collection that doesn't fit
    the schema. The message says which step failed, followed by the underlying reason.
    It names a KB_* variable only where this module checks that variable itself, so
    the name can't go stale when a library starts failing for another reason.
    """


@contextmanager
def open_job_tools(services: Services) -> Generator[JobTools, None, None]:
    """Yield the worker's tools, closing the Qdrant client however the worker stops.

    Built in this order: the profile chooser (chunks sized in words), the embedder and
    its identity, then the index of `KbChunks` holding the embedder, which probes it
    once and whose payload indexes `QdrantIndex.open` creates from the schema.

    Args:
        services: What every process builds; only its settings and file store are used.

    Yields:
        The profile chooser, the index tools and the file store.

    Raises:
        ToolSetupError: A setting is missing or wrong, the model can't be loaded or
            gives rows that don't fit `KbChunks.dense`, or Qdrant can't be reached or
            holds a collection that doesn't fit the schema.
    """
    settings = services.settings
    profile_chooser = _build_profile_chooser(settings)
    embedder, embedder_identity = _build_embedder(settings)
    qdrant_client = _open_qdrant_client(settings)
    try:
        chunk_index = _open_index(settings, client=qdrant_client, embedder=embedder)
        yield JobTools(
            profile_chooser=profile_chooser,
            index_tools=IndexTools(
                chunk_index=chunk_index,
                embedder_identity=embedder_identity,
                index_label=f"qdrant:{settings.qdrant_collection}",
                issuer=settings.issuer,
            ),
            file_store=services.files,
        )
    finally:
        qdrant_client.close()


@contextmanager
def open_search_tools(
    services: Services, *, llm: Llm | None
) -> Generator[SearchStatements, None, None]:
    """Yield the API's prepared statements, closing the Qdrant client however it stops.

    Built in this order: the embedder, the index of `KbChunks`, the reranker, then the
    engine registering them with the validity check, which prepares the statements.
    The dense scan returns `KB_RERANK_DEPTH` candidates, all of which the reranker reads.
    With `llm`, the engine also registers the rewriter splitting a question for
    answers, and waits for it up to `KB_CHAT_TIMEOUT_SECONDS`.

    A statement the engine refuses raises `StatementError`, not `ToolSetupError`: the
    statement is code, not configuration, so that's a bug, shown with its traceback.

    Args:
        services: What every process builds; its settings and session factory (for
            the validity check) are used.
        llm: The model writing answers, from `open_chat_llm`, which also splits
            questions; None while answering is off.

    Yields:
        The prepared statements: the ranked search (dense retrieval and the lookup,
        then reranking), and, with `llm`, the one answers read with: for each part of
        the question, the named articles (the lookup alone), or else the ranked
        search, limited to `KB_ANSWER_PASSAGES`.

    Raises:
        ToolSetupError: A setting is missing or wrong, a model can't be loaded, or
            Qdrant can't be reached or holds a collection that doesn't fit the schema.
    """
    settings = services.settings
    embedder, _ = _build_embedder(settings)
    qdrant_client = _open_qdrant_client(settings)
    chunk_index = _open_index(
        settings,
        client=qdrant_client,
        embedder=embedder,
        lookups={OUTLINE_REFERENCE: find_outline_reference},
    )
    try:
        engine = SalemdexEngine(
            validity=ServedVersionsOnly(services.session_factory),
            indexes={
                CHUNKS: chunk_index,
            },
            rerankers={CROSS_ENCODER: _build_reranker(settings)},
            query_rewriters=(
                {}
                if llm is None
                else {
                    SPLIT_QUESTION: question_splitter(
                        llm, max_output_tokens=settings.chat_max_output_tokens
                    )
                }
            ),
            rewrite_timeout_seconds=settings.chat_timeout_seconds,
        )
        with engine:
            yield SearchStatements(
                ranked=engine.prepare(
                    meaning_and_reference(
                        depth=settings.rerank_depth, limit=settings.search_max_limit
                    )
                ),
                named_article_or_ranked_per_part=(
                    None
                    if llm is None
                    else engine.prepare(
                        named_article_or_ranked_per_part(
                            depth=settings.rerank_depth,
                            limit=settings.answer_passages,
                        )
                    )
                ),
            )
    finally:
        qdrant_client.close()


def _open_qdrant_client(settings: Settings) -> "QdrantClient":
    """Return a client for `KB_QDRANT_URL`; it connects only when first used."""
    # Imported here, like the models: the commands that never search or index don't
    # install it, and importing it at the top would load it in every process
    from qdrant_client import QdrantClient

    api_key = settings.qdrant_api_key
    return QdrantClient(
        url=settings.qdrant_url,
        api_key=api_key.get_secret_value() if api_key is not None else None,
    )


def _build_embedder(settings: Settings) -> tuple[DenseEmbedder, str]:
    """Return the embedder the `KB_EMBEDDER_*` settings name, and its identity.

    The identity names the model by its hub id and commit, since the embedder doesn't
    name itself; the index job records it in each version's provenance.

    Raises:
        ToolSetupError: The model can't be loaded at that revision, or a setting the
            adapter checks is refused.
    """
    from salemdex_retrieval.embedders.huggingface import HuggingFaceDenseEmbedder

    identity = f"huggingface:{settings.embedder_model}@{settings.embedder_revision}"
    try:
        embedder = HuggingFaceDenseEmbedder(
            model=settings.embedder_model,
            revision=settings.embedder_revision,
            device=settings.embedder_device,
            batch_size=settings.embedder_batch_size,
        )
    except (ModelLoadError, ValueError) as error:
        raise ToolSetupError(
            f"can't load {settings.embedder_model}@{settings.embedder_revision}: {error}"
        ) from error
    return embedder, identity


def _build_reranker(settings: Settings) -> Reranker:
    """Return the reranker the `KB_RERANKER_*` settings name.

    Raises:
        ToolSetupError: The model can't be loaded at that revision, or a setting the
            adapter checks is refused, such as a max length above the model's own.
    """
    from salemdex_retrieval.rerankers.huggingface import HuggingFaceReranker

    try:
        return HuggingFaceReranker(
            model=settings.reranker_model,
            revision=settings.reranker_revision,
            device=settings.reranker_device,
            batch_size=settings.reranker_batch_size,
            max_length=settings.reranker_max_length,
        )
    except (ModelLoadError, ValueError) as error:
        raise ToolSetupError(
            f"can't load {settings.reranker_model}@{settings.reranker_revision}: {error}"
        ) from error


def _build_profile_chooser(settings: Settings) -> ProfileChooser:
    """Return the chooser, its chunks sized in words (`KB_CHUNK_WORDS`).

    Raises:
        ToolSetupError: The chunk size is refused, or a profile is unknown.
    """
    try:
        chunker = OutlineChunker(
            tokenizer=WordTokenizer(), max_tokens=settings.chunk_words
        )
    except ValueError as error:
        raise ToolSetupError(f"can't build the chunker: {error}") from error
    try:
        return ProfileChooser.from_profiles(
            profiles=settings.profiles,
            fallback_profile=settings.fallback_profile,
            chunker=chunker,
        )
    except KeyError as error:
        raise ToolSetupError(f"can't set up the profiles: {error.args[0]}") from error


def _open_index(
    settings: Settings,
    *,
    client: "QdrantClient",
    embedder: DenseEmbedder,
    lookups: Mapping[str, FilterParser] = {},
) -> Index:
    """Return the index of `KbChunks` in the Qdrant collection, embedding with `embedder`.

    The embedder is probed first, once as a query and once as a passage, so one whose
    rows don't fit `KbChunks.dense` stops startup before Qdrant is touched. Then the
    collection is created on first use, or an existing one is checked against the
    schema: its vectors, payload indexes and the fields its points were written with.

    Raises:
        ToolSetupError: The probe failed (most often the embedder's rows don't fit
            `KbChunks.dense`; the message keeps the probe's note naming the vector);
            or Qdrant can't be reached or refuses the request, or the collection
            doesn't fit the schema (e.g. written by the old index code).
    """
    from qdrant_client.http.exceptions import (
        ResponseHandlingException,
        UnexpectedResponse,
    )

    from salemdex_retrieval.index.qdrant import QdrantIndex

    try:
        return QdrantIndex.open(
            schema=KbChunks,
            client=client,
            collection=settings.qdrant_collection,
            embedders={KbChunks.dense: embedder},
            lookups=lookups,
        )
    # a connection failure: the URL is the only input to connecting
    except ResponseHandlingException as error:
        raise ToolSetupError(
            f"can't reach Qdrant at {settings.qdrant_url} (KB_QDRANT_URL). Is it running?"
        ) from error
    except UnexpectedResponse as error:
        raise ToolSetupError(
            f"Qdrant at {settings.qdrant_url} refused the request: {error}"
        ) from error
    # Also catches a code bug as configuration: the `embedders` mapping above not
    # matching KbChunks. Accepted: the types can't tell them apart, today's KbChunks
    # can't cause it, and test_wiring fails the day a vector is added without its
    # embedder
    except SchemaMismatchError as error:
        raise ToolSetupError(
            f"can't open the Qdrant collection {settings.qdrant_collection}: {error}"
        ) from error
    # The probe's errors keep the embedder's own type, so they can't be told from
    # another ValueError or TypeError here; its note says when the probe failed
    except (ValueError, TypeError) as error:
        raise ToolSetupError(
            f"can't open the index of KbChunks with the embedder "
            f"{settings.embedder_model}@{settings.embedder_revision}: {_with_notes(error)}"
        ) from error


def _with_notes(error: BaseException) -> str:
    """Return `error`'s message followed by its notes, which `str` leaves out."""
    return "; ".join([str(error), *getattr(error, "__notes__", ())])
