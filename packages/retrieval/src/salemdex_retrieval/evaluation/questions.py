"""Questions with known answers.

A question has key points, the things a full answer must say. Each key point has quotes,
the places in the documents that say it. Any one of its quotes is enough.
"""

from __future__ import annotations

from dataclasses import dataclass

from salemdex_retrieval.checks import to_stripped_str
from salemdex_retrieval.filters import Filter, check_is_filter


@dataclass(frozen=True, kw_only=True)
class Question:
    """A question, and what a full answer to it must say.

    Attributes:
        id: The question's id, e.g. "kt-07". It must be unique in a question set.
        text: The question, as a person would ask it.
        tags: The kinds of question it belongs to, e.g. "paraphrase". Sorted.
        key_points: Everything a full answer must say. Empty if the documents can't
            answer the question.

    Example:
        Question(
            id="kt-07",
            text="…",
            tags=("several_places",),
            key_points=(
                KeyPoint(quotes=(Quote(text="…", where=Chunks.document_id.eq(doc)),)),
                KeyPoint(quotes=(Quote(text="…", where=Chunks.document_id.eq(doc)),)),
            ),
        )
    """

    id: str
    text: str
    tags: tuple[str, ...]
    key_points: tuple[KeyPoint, ...]

    def __post_init__(self) -> None:
        """Check the id, the text and the tags, and strip the spaces at their ends.

        Raises:
            TypeError: One of them isn't a `str`.
            ValueError: One of them is empty, or two tags are the same.
        """
        # The dataclass is frozen; this is the one place its fields are set
        object.__setattr__(self, "id", to_stripped_str(self.id, name="id"))
        object.__setattr__(self, "text", to_stripped_str(self.text, name="text"))

        tags = sorted(
            to_stripped_str(tag, name=f"tags[{position}]")
            for position, tag in enumerate(self.tags)
        )

        seen_tags: set[str] = set()
        for tag in tags:
            if tag in seen_tags:
                raise ValueError(f"duplicate tag {tag!r}")
            seen_tags.add(tag)

        object.__setattr__(self, "tags", tuple(tags))

    @property
    def is_answerable(self) -> bool:
        """Whether the documents can answer the question."""
        return bool(self.key_points)


@dataclass(frozen=True, kw_only=True)
class KeyPoint:
    """One thing a full answer must say, and the quotes that say it.

    Attributes:
        quotes: The quotes, at least one. Any one of them is enough.
    """

    quotes: tuple[Quote, ...]

    def __post_init__(self) -> None:
        """Check that there is a quote.

        Raises:
            ValueError: There are no quotes.
        """
        if not self.quotes:
            raise ValueError("KeyPoint must have at least one Quote")


@dataclass(frozen=True, kw_only=True)
class Quote:
    """A few words copied from a document, and which chunks may hold them.

    Case and spacing don't matter when looking for the words. Accents and punctuation
    do.

    Attributes:
        text: The words, exactly as the document has them.
        where: The chunks that may hold them, e.g. those of one document. With
            `Everything()`, a short quote may be found in unrelated places.
    """

    text: str
    where: Filter

    def __post_init__(self) -> None:
        """Check the filter and the text, and strip the spaces at the text's ends.

        Raises:
            TypeError: `where` isn't a filter, or `text` isn't a `str`.
            ValueError: `text` is empty.
        """
        check_is_filter(self.where, owner="Quote")
        # The dataclass is frozen; this is the one place its text is set
        object.__setattr__(self, "text", to_stripped_str(self.text, name="text"))
