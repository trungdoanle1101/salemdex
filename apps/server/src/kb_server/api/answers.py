from fastapi import APIRouter
from pydantic import BaseModel, ConfigDict

from kb_server.api.deps import AnswerServiceDep, CurrentPrincipal
from kb_server.api.search import PassageOut, Question, SearchOut
from kb_server.domain.answers import Answer

router = APIRouter(prefix="/answer", tags=["answers"])


class AnswerIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: Question


class AnswerOut(BaseModel):
    # cites passages as [1], [2]…: their positions in `passages`, from 1; `passages`
    # holds only the ones it cites
    answer: str
    passages: list[PassageOut]
    was_cut_off: bool

    @classmethod
    def from_answer(cls, answer: Answer) -> "AnswerOut":
        return AnswerOut(
            answer=answer.text,
            passages=SearchOut.from_passages(list(answer.passages)).passages,
            was_cut_off=answer.was_cut_off,
        )


@router.post("")
def answer(
    body: AnswerIn, principal: CurrentPrincipal, answer_service: AnswerServiceDep
) -> AnswerOut:
    return AnswerOut.from_answer(answer_service.answer(principal, body.question))
