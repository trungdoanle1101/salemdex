from http import HTTPStatus
from typing import cast

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from kb_server.domain.errors import (
    AdminExists,
    AnswerUnavailable,
    CollectionNotFound,
    CollectionSlugTaken,
    CredentialNotFound,
    DocumentNotFound,
    DuplicateFile,
    EmailTaken,
    FileTooLarge,
    GroupInUse,
    GroupNameTaken,
    GroupNotFound,
    InvalidRequest,
    LoginFailed,
    NotAllowed,
    NotAuthenticated,
    UnsupportedFileType,
    UserNotFound,
)

_CODES = {
    401: "not_authenticated",
    403: "not_allowed",
    404: "not_found",
    405: "method_not_allowed",
}


def register_error_handlers(app: FastAPI) -> None:
    app.add_exception_handler(AdminExists, _admin_exists)
    app.add_exception_handler(AnswerUnavailable, _answer_unavailable)
    app.add_exception_handler(EmailTaken, _email_taken)
    app.add_exception_handler(GroupNameTaken, _group_name_taken)
    app.add_exception_handler(CollectionSlugTaken, _collection_slug_taken)
    app.add_exception_handler(GroupInUse, _group_in_use)
    app.add_exception_handler(CredentialNotFound, _credential_not_found)
    app.add_exception_handler(CollectionNotFound, _collection_not_found)
    app.add_exception_handler(GroupNotFound, _group_not_found)
    app.add_exception_handler(InvalidRequest, _invalid_request)
    app.add_exception_handler(NotAllowed, _not_allowed)
    app.add_exception_handler(NotAuthenticated, _not_authenticated)
    app.add_exception_handler(RequestValidationError, _request_validation_error)
    app.add_exception_handler(StarletteHTTPException, _starlette_http_exception)
    app.add_exception_handler(UserNotFound, _user_not_found)
    app.add_exception_handler(LoginFailed, _login_failed)
    app.add_exception_handler(FileTooLarge, _file_too_large)
    app.add_exception_handler(UnsupportedFileType, _unsupported_file_type)
    app.add_exception_handler(DuplicateFile, _duplicate_file)
    app.add_exception_handler(DocumentNotFound, _document_not_found)
    app.add_exception_handler(Exception, _unexpected_error)


def _admin_exists(request: Request, error: Exception) -> JSONResponse:
    return _error(
        HTTPStatus.CONFLICT,
        "admin_exists",
        str(error) or "admin already exists: can't create a new one",
    )


def _email_taken(request: Request, error: Exception) -> JSONResponse:
    return _error(
        HTTPStatus.CONFLICT, "email_taken", "a user with this email already exists"
    )


def _group_name_taken(request: Request, error: Exception) -> JSONResponse:
    return _error(
        HTTPStatus.CONFLICT,
        "group_name_taken",
        str(error) or "a group with this name already exists",
    )


def _collection_slug_taken(request: Request, error: Exception) -> JSONResponse:
    return _error(
        HTTPStatus.CONFLICT,
        "collection_slug_taken",
        str(error) or "a collection with this slug already exists",
    )


def _credential_not_found(request: Request, error: Exception) -> JSONResponse:
    return _error(
        HTTPStatus.NOT_FOUND,
        "credential_not_found",
        str(error) or "credential not found",
    )


def _group_not_found(request: Request, error: Exception) -> JSONResponse:
    return _error(
        HTTPStatus.NOT_FOUND, "group_not_found", str(error) or "group not found"
    )


def _collection_not_found(request: Request, error: Exception) -> JSONResponse:
    return _error(
        HTTPStatus.NOT_FOUND,
        "collection_not_found",
        str(error) or "collection not found",
    )


def _group_in_use(request: Request, error: Exception) -> JSONResponse:
    return _error(
        HTTPStatus.CONFLICT,
        "group_in_use",
        str(error) or "group in use by a collection",
    )


def _invalid_request(request: Request, error: Exception) -> JSONResponse:
    return _error(
        HTTPStatus.UNPROCESSABLE_ENTITY,
        "invalid_request",
        str(error) or "invalid request",
    )


def _not_allowed(request: Request, error: Exception) -> JSONResponse:
    return _error(
        HTTPStatus.FORBIDDEN,
        "not_allowed",
        str(error) or "not allowed",
    )


def _not_authenticated(request: Request, error: Exception) -> JSONResponse:
    return _error(
        HTTPStatus.UNAUTHORIZED,
        "not_authenticated",
        "not signed in, or the token is invalid",
        headers={"WWW-Authenticate": "Bearer"},
    )


def _request_validation_error(request: Request, error: Exception) -> JSONResponse:
    assert isinstance(error, RequestValidationError)
    fields = [
        {
            "field": ".".join(str(part) for part in item["loc"][1:]),
            "problem": item["msg"],
        }
        for item in error.errors()
    ]
    return _error(
        HTTPStatus.UNPROCESSABLE_ENTITY,
        "invalid_request",
        "the request is invalid",
        details=fields,
    )


def _starlette_http_exception(request: Request, error: Exception) -> JSONResponse:
    assert isinstance(error, StarletteHTTPException)
    status = HTTPStatus(error.status_code)
    code = _CODES.get(status, status.name.lower())
    message = (
        error.detail
        if isinstance(error.detail, str) and error.detail
        else status.phrase
    )
    return _error(
        status,
        code,
        message,
        headers=dict(error.headers) if error.headers is not None else None,
    )


def _user_not_found(request: Request, error: Exception) -> JSONResponse:
    return _error(
        HTTPStatus.NOT_FOUND, "user_not_found", str(error) or "user not found"
    )


def _login_failed(request: Request, error: Exception) -> JSONResponse:
    return _error(
        HTTPStatus.UNAUTHORIZED,
        "login_failed",
        "wrong email or password",
        headers={"WWW-Authenticate": "Bearer"},
    )


def _file_too_large(request: Request, error: Exception) -> JSONResponse:
    return _error(
        HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
        "file_too_large",
        str(error) or "the file is too large",
    )


def _unsupported_file_type(request: Request, error: Exception) -> JSONResponse:
    return _error(
        HTTPStatus.UNSUPPORTED_MEDIA_TYPE,
        "unsupported_file_type",
        str(error) or "file type is not supported",
    )


def _duplicate_file(request: Request, error: Exception) -> JSONResponse:
    return _error(
        HTTPStatus.CONFLICT,
        "duplicate_file",
        "the uploaded file is already registered in the collection",
        details={"document_id": str(cast(DuplicateFile, error).document_id)},
    )


def _document_not_found(request: Request, error: Exception) -> JSONResponse:
    return _error(
        HTTPStatus.NOT_FOUND, "document_not_found", str(error) or "document not found"
    )


def _answer_unavailable(request: Request, error: Exception) -> JSONResponse:
    return _error(
        HTTPStatus.SERVICE_UNAVAILABLE,
        "answer_unavailable",
        str(error) or "no answer can be written now; try again later",
    )


def _unexpected_error(request: Request, error: Exception) -> JSONResponse:
    return _error(
        HTTPStatus.INTERNAL_SERVER_ERROR,
        "unexpected_error",
        "something went wrong on the server; try again, and tell an admin if it keeps happening",
    )


def _error(
    status: int,
    code: str,
    message: str,
    *,
    headers: dict[str, str] | None = None,
    details: list[dict[str, str]] | dict[str, str] | None = None,
) -> JSONResponse:
    return JSONResponse(
        status_code=status,
        content={"error": {"code": code, "message": message, "details": details}},
        headers=headers,
    )
