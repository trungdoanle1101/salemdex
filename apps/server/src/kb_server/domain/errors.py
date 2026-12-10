import uuid


class AdminExists(Exception):
    """The system already has an admin, so the first one can't be created."""


class EmailTaken(Exception):
    """A user with this email already exists."""


class GroupNameTaken(Exception):
    """A group with this name already exists."""


class CollectionSlugTaken(Exception):
    """A collection of this slug already exists."""


class GroupNotFound(Exception):
    """No such group."""


class CollectionNotFound(Exception):
    """No such collection."""


class GroupInUse(Exception):
    """Group in use by at least one collection."""


class InvalidRequest(ValueError):
    """The request breaks a rule the service checks."""


class NotAllowed(Exception):
    """The principal may not do this."""


class CredentialNotFound(Exception):
    """No such credential, or not the caller's."""


class NotAuthenticated(Exception):
    """No credential, or one that isn't usable."""


class UserNotFound(Exception):
    """No user found for the given information."""


class LoginFailed(Exception):
    """The email and password don't match an active user."""


class FileTooLarge(Exception):
    """The uploaded file's size is larger than the allowed limit."""


class UnsupportedFileType(Exception):
    """The uploaded file's type is not supported."""


class DuplicateFile(Exception):
    """The uploaded file is already registered in the collection."""

    def __init__(self, document_id: uuid.UUID) -> None:
        super().__init__("this file is already a document in the collection")
        self.document_id = document_id


class DocumentNotFound(Exception):
    """No such document, or not readable by the caller."""


class StoreNotWritable(Exception):
    """The file store refused a test write; the cause is chained."""


class AnswerUnavailable(Exception):
    """No answer can be written now: answering is off, or the model gave no reply."""
