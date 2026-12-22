import argparse
import copy
import getpass
import logging
import signal
import sys
import threading
import uuid
from collections.abc import Callable, Sequence
from types import FrameType
from typing import Any

import uvicorn
import uvicorn.config
from pydantic import ValidationError
from pydantic_settings import SettingsError
from sqlalchemy.exc import OperationalError

from kb_server.domain.errors import (
    AdminExists,
    DocumentNotFound,
    EmailTaken,
    StoreNotWritable,
)
from kb_server.domain.users import MIN_PASSWORD_LEN
from kb_server.settings import Settings
from kb_server.storage.files import check_store_writable
from kb_server.wiring import (
    Services,
    ToolSetupError,
    build_reindex_service,
    build_services,
    build_user_service,
    build_worker,
    close_services,
    open_job_tools,
)

logger = logging.getLogger(__name__)

# Every process writes its lines the same way: when, how bad, which module, what
LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="kb-server admin panel")
    commands = parser.add_subparsers(dest="command", required=True)

    # create-admin
    create_admin_parser = commands.add_parser(
        "create-admin", help="create a new admin if there's none yet"
    )
    create_admin_parser.add_argument("--email", required=True)
    create_admin_parser.add_argument("--name", required=True, help="display name")

    # serve
    serve_parser = commands.add_parser("serve", help="run the server")
    serve_parser.add_argument("--host", default="127.0.0.1")
    serve_parser.add_argument("--port", type=int, default=8000)
    serve_parser.add_argument(
        "--reload", action="store_true", help="restart server when files change"
    )

    # worker
    commands.add_parser("worker", help="run the indexing jobs until stopped")

    # reindex
    reindex_parser = commands.add_parser(
        "reindex",
        help="queue documents to be embedded and indexed again, for the worker",
        description=(
            "Queue index jobs that embed the saved chunks again. Restart the worker "
            "first if the code or the settings changed: a running one keeps the old."
        ),
    )
    which_documents = reindex_parser.add_mutually_exclusive_group(required=True)
    which_documents.add_argument(
        "document_id", nargs="?", type=uuid.UUID, help="one active document's id"
    )
    which_documents.add_argument(
        "--all", action="store_true", help="every active document"
    )

    args = parser.parse_args(argv)

    try:
        match args.command:
            case "create-admin":
                services = load_services()
                try:
                    create_admin(services, args.email, args.name)
                finally:
                    close_services(services)
            case "serve":
                services = load_services()
                try:
                    exit_unless_store_writable(services)
                finally:
                    close_services(services)
                serve(
                    args.host,
                    args.port,
                    args.reload,
                    log_level=services.settings.log_level,
                )
            case "worker":
                services = load_services()
                run_worker(services)
            case "reindex":
                services = load_services()
                try:
                    reindex(services, document_id=args.document_id)
                finally:
                    close_services(services)

    except KeyboardInterrupt:
        sys.exit(130)


def create_admin(
    services: Services,
    email: str,
    display_name: str,
    *,
    read_password: Callable[[str], str] = getpass.getpass,
) -> None:
    """Ask for a password, then create the first admin."""
    password = read_password("Password: ")
    if len(password) < MIN_PASSWORD_LEN:
        sys.exit(f"Password must be at least {MIN_PASSWORD_LEN} characters.")
    password_verify = read_password("Repeat password: ")
    if password != password_verify:
        sys.exit("The passwords don't match.")

    try:
        with services.session_factory.begin() as session:
            user_service_ = build_user_service(session, services)
            user = user_service_.create_first_admin(
                email=email, display_name=display_name, password=password
            )

    except AdminExists:
        sys.exit("An admin already exists. Ask them to create your account.")
    except EmailTaken:
        sys.exit(f"A user with email {email} already exists.")
    except OperationalError:
        url = services.sql_engine.url.render_as_string(hide_password=True)
        sys.exit(f"Can't reach the database at {url}. Is it running?")
    print(f"Created admin {user.email}.")


def serve(host: str, port: int, reload: bool = False, *, log_level: str) -> None:
    """Run the api with uvicorn, logging the app's lines at `log_level` too."""
    uvicorn.run(
        "kb_server.app:app",
        host=host,
        port=port,
        reload=reload,
        log_config=uvicorn_log_config(log_level),
    )


def uvicorn_log_config(log_level: str) -> dict[str, Any]:
    """Return uvicorn's logging config, with the root logger writing at `log_level`.

    Uvicorn configures only its own loggers, so without a root handler the app's lines
    below WARNING went nowhere. Given to uvicorn rather than set up here, so the
    process `--reload` starts is configured too. Written as the worker writes them.
    """
    config: dict[str, Any] = copy.deepcopy(uvicorn.config.LOGGING_CONFIG)
    config["formatters"]["app"] = {"format": LOG_FORMAT}
    config["handlers"]["app"] = {
        "class": "logging.StreamHandler",
        "formatter": "app",
        "stream": "ext://sys.stderr",
    }
    # Uvicorn's own loggers don't propagate, so nothing is written twice
    config["root"] = {"handlers": ["app"], "level": log_level}
    return config


def run_worker(services: Services) -> None:
    """Run jobs until SIGTERM or SIGINT. Requeues stuck jobs first."""
    logging.basicConfig(level=services.settings.log_level, format=LOG_FORMAT)
    try:
        exit_unless_store_writable(services)
        with open_job_tools(services) as job_tools:
            worker = build_worker(services, job_tools=job_tools)
            worker.recover_stuck_jobs()
            worker.run_forever(stop=stop_on_signals())
    except ToolSetupError as error:
        sys.exit(f"The worker can't start: {error}")
    except OperationalError:
        url = services.sql_engine.url.render_as_string(hide_password=True)
        sys.exit(f"Can't reach the database at {url}. Is it running?")
    finally:
        close_services(services)


def reindex(services: Services, *, document_id: uuid.UUID | None) -> None:
    """Queue one document, or every active one when None, to be indexed again."""
    try:
        with services.session_factory.begin() as session:
            service = build_reindex_service(session)
            counts = (
                service.reindex_all()
                if document_id is None
                else service.reindex(document_id)
            )
    except DocumentNotFound:
        sys.exit(f"There's no active document {document_id}.")
    except OperationalError:
        url = services.sql_engine.url.render_as_string(hide_password=True)
        sys.exit(f"Can't reach the database at {url}. Is it running?")
    print(
        f"Queued: {counts.queued}. Skipped: {counts.already_waiting} already waiting, "
        f"{counts.not_prepared} not prepared."
    )


def load_services() -> Services:
    """Services from the environment and .env; exits with a message if a setting is wrong."""
    try:
        settings = Settings()
    # SettingsError: a value that can't be parsed, e.g. KB_PROFILES that isn't JSON
    except (ValidationError, SettingsError) as error:
        sys.exit(f"Invalid settings (environment or apps/server/.env):\n{error}")
    try:
        return build_services(settings)
    # e.g. the file store's folder doesn't exist
    except ValueError as error:
        sys.exit(f"Can't start: {error}")


def stop_on_signals() -> threading.Event:
    """Stop the worker upon a SIGTERM or a SIGINT."""
    stop = threading.Event()

    def request_stop(signum: int, _frame: FrameType | None) -> None:
        logger.info(
            "got %s: stopping after the current job", signal.Signals(signum).name
        )
        stop.set()

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    return stop


def exit_unless_store_writable(services: Services) -> None:
    """Exit with one line if the file store can't be written: uploads and prepare jobs would fail."""
    try:
        check_store_writable(services.files)
    except StoreNotWritable as error:
        sys.exit(f"Can't start: {error}")


if __name__ == "__main__":
    main()
