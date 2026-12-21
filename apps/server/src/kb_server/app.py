import logging
from collections.abc import AsyncGenerator, Generator
from contextlib import asynccontextmanager, contextmanager

from fastapi import FastAPI

from kb_server.api import (
    answers,
    auth,
    collections,
    documents,
    groups,
    health,
    keys,
    openai,
    search,
    users,
)
from kb_server.api.errors import register_error_handlers
from kb_server.search.statements import SearchStatements
from kb_server.services.answers import AnswerService
from kb_server.services.search import SearchService
from kb_server.settings import Settings
from kb_server.wiring import (
    Services,
    ToolSetupError,
    build_answer_service,
    build_search_service,
    build_services,
    close_services,
    open_chat_llm,
    open_search_tools,
)
from salemdex_retrieval.llms import Llm

API_V1 = "/api/v1"

logger = logging.getLogger(__name__)


def create_app(
    services: Services | None = None,
    *,
    search_service: SearchService | None = None,
    answer_service: AnswerService | None = None,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
        # Given services (tests): no models are loaded; search and answers work only
        # when their services are given too
        if services is not None:
            app.state.services = services
            app.state.search_service = search_service
            app.state.answer_service = answer_service
            yield
            return
        built = build_services(Settings())
        try:
            # The model first: it also splits questions, so the engine registers it
            with (
                _open_chat_llm_or_log(built) as llm,
                _open_search_tools_or_log(built, llm=llm) as search_statements,
            ):
                built_search = build_search_service(
                    built, search_statements=search_statements
                )
                app.state.services = built
                app.state.search_service = built_search
                app.state.answer_service = (
                    None
                    if llm is None
                    else build_answer_service(
                        built, search_service=built_search, llm=llm
                    )
                )
                yield
        finally:
            close_services(built)

    app = FastAPI(title="knowledge base", lifespan=lifespan)
    register_error_handlers(app)
    app.include_router(health.router)
    app.include_router(auth.router, prefix=API_V1)
    app.include_router(users.router, prefix=API_V1)
    app.include_router(users.me_router, prefix=API_V1)
    app.include_router(keys.router, prefix=API_V1)
    app.include_router(keys.admin_router, prefix=API_V1)
    app.include_router(groups.router, prefix=API_V1)
    app.include_router(collections.router, prefix=API_V1)
    app.include_router(documents.router, prefix=API_V1)
    app.include_router(search.router, prefix=API_V1)
    app.include_router(answers.router, prefix=API_V1)
    app.include_router(openai.router)
    return app


@contextmanager
def _open_search_tools_or_log(
    services: Services, *, llm: Llm | None
) -> Generator[SearchStatements, None, None]:
    """Yield `open_search_tools`, logging the statements it prepared, or in one line why
    they can't be built.

    Raises:
        ToolSetupError: The search tools can't be built; uvicorn then stops.
    """
    try:
        with open_search_tools(services, llm=llm) as statements:
            # Each written as its steps: names, depths and field names only, never
            # document text, so the log says exactly how this server searches
            logger.info("search runs %s", statements.ranked.statement)
            answer_read = statements.named_article_or_ranked_per_part
            if answer_read is not None:
                logger.info("answers read %s", answer_read.statement)
            yield statements
    except ToolSetupError as error:
        # Uvicorn prints the traceback after this; the line says what to fix
        logger.error("The API can't start: %s", error)
        raise


@contextmanager
def _open_chat_llm_or_log(services: Services) -> Generator[Llm | None, None, None]:
    """Yield `open_chat_llm`, logging whether answering is on, or in one line why the
    model can't be set up.

    Raises:
        ToolSetupError: The answering model can't be set up; uvicorn then stops.
    """
    settings = services.settings
    try:
        with open_chat_llm(settings) as llm:
            if llm is None:
                logger.info("answers are off: KB_CHAT_URL and KB_CHAT_MODEL are unset")
            else:
                logger.info("answers are written by %s", settings.chat_model)
            yield llm
    except ToolSetupError as error:
        logger.error("The API can't start: %s", error)
        raise


app = create_app()
