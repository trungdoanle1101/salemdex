from dataclasses import dataclass

from kb_server.domain.search import Passage


@dataclass(frozen=True, kw_only=True)
class Answer:
    """An answer to a question, written from the passages search found for it.

    Attributes:
        text: The answer, citing passages by their number in `passages`, from 1.
        passages: The passages `text` cites, in the order they were numbered: only
            those, not every passage the model was given. Empty when the answer
            cites none (a decline, as a rule), or when search found none and `text`
            says so.
        was_cut_off: Whether the model stopped at its output limit, so `text` may
            end early.
    """

    text: str
    passages: tuple[Passage, ...]
    was_cut_off: bool
