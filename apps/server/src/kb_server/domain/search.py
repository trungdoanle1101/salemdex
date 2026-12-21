import uuid
from dataclasses import dataclass


@dataclass(frozen=True, kw_only=True)
class DocumentSearched:
    """The document a passage comes from, as search shows it for citing.

    Attributes:
        id: The document's id.
        title: Its title now, read from the database, not from the index.
        version: The version the passage's text comes from: the one search serves.
    """

    id: uuid.UUID
    title: str
    version: int


@dataclass(frozen=True, kw_only=True)
class Passage:
    """A piece of a document that search found for a question.

    Attributes:
        text: The document's own words.
        headings: Where the text sits, outermost first, for citing it; empty for a
            document without structure.
        document: The document it comes from.
    """

    text: str
    headings: tuple[str, ...]
    document: DocumentSearched
    position: int


@dataclass(frozen=True, kw_only=True)
class AnswerPassages:
    """The passages an answer is written from, and which reads found them.

    Attributes:
        passages: The articles the question's parts name, one passage each, then the
            ranked passages of the parts naming none, each part's best first. Empty
            when nothing the asker may read was found.
        are_named_articles: Whether they're only articles the question names, read
            whole and unranked; false when any part was answered by ranked passages.
    """

    passages: tuple[Passage, ...]
    are_named_articles: bool
