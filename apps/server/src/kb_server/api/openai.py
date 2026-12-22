"""The OpenAI-compatible surface, for chat front ends such as Open WebUI.

A front end holds one key made with `act_for_users` and names the user it acts for in
a `KB_ACT_FOR_HEADERS` header on every request, so each answer draws only on what that
user may read. Open WebUI sends `X-OpenWebUI-User-Email` once
`ENABLE_FORWARD_USER_INFO_HEADERS=true`.
"""

import json
import time
import uuid
from collections.abc import Iterator
from typing import Literal

from fastapi import APIRouter
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict

from kb_server.api.deps import AnswerServiceDep, CurrentPrincipal
from kb_server.api.search import MAX_QUESTION_CHARS
from kb_server.domain.answers import Answer
from kb_server.domain.errors import InvalidRequest
from kb_server.services.answers import source_line

router = APIRouter(prefix="/openai/v1", tags=["openai"])

# The one model offered: every collection the asker may read
MODEL_ID = "knowledge-base"

# Shown under an answer the model stopped at its output limit. A regulation's
# exception often comes last, so a cut-off answer can read as a complete rule
CUT_OFF_NOTE = (
    "_Câu trả lời bị cắt vì quá dài nên có thể thiếu nội dung; hãy xem các nguồn "
    "bên dưới hoặc hỏi cụ thể hơn._"
)


class ChatMessageIn(BaseModel):
    # Front ends send more than these (names, tool calls, files): ignored
    model_config = ConfigDict(extra="ignore")

    role: str
    # A string, or a list of parts such as {"type": "text", "text": "…"}
    content: str | list[dict[str, object]] | None = None


class ChatCompletionIn(BaseModel):
    model_config = ConfigDict(extra="ignore")

    model: str
    messages: list[ChatMessageIn]
    stream: bool = False


class ModelOut(BaseModel):
    id: str
    object: Literal["model"] = "model"
    created: int = 0
    owned_by: str = "knowledge-base"


class ModelListOut(BaseModel):
    object: Literal["list"] = "list"
    data: list[ModelOut]


# Open to anyone: the list is fixed and reveals nothing, and front ends fetch it
# without naming a user (Open WebUI's connection check, for one)
@router.get("/models")
def list_models() -> ModelListOut:
    return ModelListOut(data=[ModelOut(id=MODEL_ID)])


@router.post("/chat/completions", response_model=None)
def create_chat_completion(
    body: ChatCompletionIn,
    principal: CurrentPrincipal,
    answer_service: AnswerServiceDep,
) -> dict[str, object] | StreamingResponse:
    question, earlier_questions = _questions(body.messages)
    # Answered before any response starts, so a failure is an ordinary error
    # response rather than a broken stream
    answer = answer_service.answer(
        principal, question, earlier_questions=earlier_questions
    )
    content = _as_markdown(answer)
    completion_id = f"chatcmpl-{uuid.uuid4().hex}"
    created = int(time.time())
    if body.stream:
        return StreamingResponse(
            _stream(content, completion_id=completion_id, created=created),
            media_type="text/event-stream",
        )
    return {
        "id": completion_id,
        "object": "chat.completion",
        "created": created,
        "model": MODEL_ID,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
    }


def _questions(messages: list[ChatMessageIn]) -> tuple[str, list[str]]:
    """Return the question to answer, the last user message, and those asked before it.

    The earlier ones are oldest first. Answers are left out: see `standalone_question`.

    Raises:
        InvalidRequest: The last user message has no text, or there is none, or the
            question is too long.
    """
    asked = [
        _text_of(message.content).strip()
        for message in messages
        if message.role == "user"
    ]
    if not asked or not asked[-1]:
        raise InvalidRequest("the last user message has no text to answer")
    *earlier, question = asked
    if len(question) > MAX_QUESTION_CHARS:
        raise InvalidRequest(
            f"the question can be at most {MAX_QUESTION_CHARS} characters"
        )
    return question, [text for text in earlier if text]


def _text_of(content: str | list[dict[str, object]] | None) -> str:
    """Return a message's text: the string itself, or its text parts joined."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    texts = [
        part["text"]
        for part in content
        if part.get("type") == "text" and isinstance(part.get("text"), str)
    ]
    return "\n".join(str(text) for text in texts)


def _as_markdown(answer: Answer) -> str:
    """Return the answer as a chat front end shows it, in Markdown.

    Its text, then `CUT_OFF_NOTE` when the model stopped at its output limit, then
    its numbered sources.
    """
    parts = [answer.text]
    if answer.was_cut_off:
        parts.append(CUT_OFF_NOTE)
    if answer.passages:
        sources = "\n".join(
            f"{number}. {source_line(passage)}"
            for number, passage in enumerate(answer.passages, start=1)
        )
        parts.append(f"**Nguồn**\n\n{sources}")
    return "\n\n".join(parts)


def _stream(content: str, *, completion_id: str, created: int) -> Iterator[str]:
    """Yield the answer as server-sent chat completion chunks, ending with [DONE].

    The answer is written before the stream starts, so it comes as one chunk; front
    ends show it the same way.
    """
    for delta, finish_reason in (
        ({"role": "assistant", "content": content}, None),
        ({}, "stop"),
    ):
        chunk = {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": MODEL_ID,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
        }
        yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
    yield "data: [DONE]\n\n"
