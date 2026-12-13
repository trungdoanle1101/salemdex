from dataclasses import dataclass

from kb_server.domain.search import Passage


@dataclass(frozen=True, kw_only=True)
class Answer:
    """An answer to a question, written from the passages search found for it.

    Attributes:
        text: The answer, citing passages by their number in `passages`, from 1.
        passages: The passages the answer was written from, in the order they were
            numbered; empty when search found none, and `text` then says so.
    """

    text: str
    passages: tuple[Passage, ...]
    was_cut_off: bool
