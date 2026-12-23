"""Replies as data: the schema a dataclass becomes, the value a reply is read into, and
every reply that can't be read refused with an `LlmError`, never quoting it."""

from dataclasses import dataclass
from typing import Literal

import pytest

from salemdex_retrieval.errors import LlmError, LlmOutputError
from salemdex_retrieval.llms import LlmMessage, LlmResponse, StructuredResponse
from salemdex_retrieval.llms.fake import FakeLlm, ScriptedReply

QUESTION = [LlmMessage(role="user", text="Câu trả lời: …")]


@dataclass(frozen=True, kw_only=True)
class Verdict:
    offensive: bool


type Route = Literal["quote", "write"]


@dataclass(frozen=True, kw_only=True)
class Review:
    """A field of every supported type, so the schema and the parser are both tested on
    each: a type added to one and not the other fails here."""

    summary: str
    score: int
    verdict: Verdict
    keywords: list[str]
    earlier: list[Verdict]
    rows: list[list[int]]
    tone: Literal["polite", "rude"]
    route: Route
    headings: tuple[str, ...]
    routes: tuple[Route, ...]


REVIEW_REPLY = (
    '{"summary": "ổn", "score": 3, "verdict": {"offensive": false}, '
    '"keywords": ["a", "b"], "earlier": [{"offensive": true}], "rows": [[1], []], '
    '"tone": "polite", "route": "write", "headings": ["Chương I", "Điều 9"], '
    '"routes": ["quote"]}'
)
VERDICT_SCHEMA = {
    "type": "object",
    "properties": {"offensive": {"type": "boolean"}},
    "required": ["offensive"],
    "additionalProperties": False,
}


def ask[T](llm: FakeLlm, output_type: type[T]) -> StructuredResponse[T]:
    return llm.generate_structured(
        QUESTION, output_type=output_type, system_prompt="Judge.", max_output_tokens=50
    )


# The schema sent


def test_a_dataclass_is_sent_as_its_schema_nested_ones_written_in_place() -> None:
    llm = FakeLlm([REVIEW_REPLY])

    ask(llm, Review)

    assert llm.calls[0].output_schema == {
        "type": "object",
        "properties": {
            "summary": {"type": "string"},
            "score": {"type": "integer"},
            "verdict": VERDICT_SCHEMA,
            "keywords": {"type": "array", "items": {"type": "string"}},
            "earlier": {"type": "array", "items": VERDICT_SCHEMA},
            "rows": {
                "type": "array",
                "items": {"type": "array", "items": {"type": "integer"}},
            },
            "tone": {"type": "string", "enum": ["polite", "rude"]},
            "route": {"type": "string", "enum": ["quote", "write"]},
            "headings": {"type": "array", "items": {"type": "string"}},
            "routes": {
                "type": "array",
                "items": {"type": "string", "enum": ["quote", "write"]},
            },
        },
        "required": [
            "summary",
            "score",
            "verdict",
            "keywords",
            "earlier",
            "rows",
            "tone",
            "route",
            "headings",
            "routes",
        ],
        "additionalProperties": False,
    }


def test_free_text_is_asked_for_without_a_schema() -> None:
    llm = FakeLlm(["ổn"])

    llm.generate(QUESTION, system_prompt="Judge.", max_output_tokens=50)

    assert llm.calls[0].output_schema is None


@dataclass(frozen=True, kw_only=True)
class WithFloat:
    ratio: float


@dataclass(frozen=True, kw_only=True)
class WithBareList:
    items: list  # type: ignore[type-arg]


@dataclass(frozen=True, kw_only=True)
class WithPair:
    pair: tuple[str, int]


@dataclass(frozen=True, kw_only=True)
class WithNumberOptions:
    # Refused since `true` would pass for 1: `True in (1,)`
    level: Literal[1, 2]


@pytest.mark.parametrize(
    ("output_type", "message"),
    [
        pytest.param(str, "expected a dataclass", id="not a dataclass"),
        pytest.param(list[str], "expected a dataclass", id="a list"),
        pytest.param(WithFloat, "ratio: unsupported type", id="unsupported field"),
        pytest.param(WithBareList, "items: unsupported type", id="list of anything"),
        pytest.param(WithPair, "pair: unsupported type", id="a tuple of fixed length"),
        pytest.param(WithNumberOptions, "level: unsupported type", id="number options"),
    ],
)
def test_a_type_no_schema_can_be_made_from_is_refused_before_the_call(
    output_type: type, message: str
) -> None:
    llm = FakeLlm(["{}"])

    with pytest.raises(TypeError, match=message):
        ask(llm, output_type)

    assert llm.calls == []


# The value read


def test_a_reply_is_read_into_the_type_with_the_time_it_took() -> None:
    reply = LlmResponse(text=REVIEW_REPLY, reached_output_limit=False, seconds=2.5)

    response = ask(FakeLlm([reply]), Review)

    assert response.value == Review(
        summary="ổn",
        score=3,
        verdict=Verdict(offensive=False),
        keywords=["a", "b"],
        earlier=[Verdict(offensive=True)],
        rows=[[1], []],
        tone="polite",
        route="write",
        headings=("Chương I", "Điều 9"),
        routes=("quote",),
    )
    assert response.seconds == 2.5


def test_two_responses_that_differ_only_in_their_time_are_equal() -> None:
    value = Verdict(offensive=True)

    assert StructuredResponse(value=value, seconds=9.0) == StructuredResponse(
        value=value, seconds=1.0
    )


def _review_with(old: str, new: str) -> str:
    """Return `REVIEW_REPLY` with one part changed."""
    assert REVIEW_REPLY.count(old) == 1
    return REVIEW_REPLY.replace(old, new)


@pytest.mark.parametrize(
    ("reply", "message"),
    [
        pytest.param(" \n", "the reply is empty", id="empty"),
        pytest.param("ổn", "isn't JSON", id="prose"),
        pytest.param("[]", "the reply isn't an object, got list", id="a list"),
        pytest.param("{}", "the reply is missing", id="no fields"),
        pytest.param(
            _review_with('"score": 3', '"score": 3, "x": 1'),
            "has fields the type doesn't",
            id="an extra field",
        ),
        pytest.param(
            _review_with('"score": 3', '"score": true'),
            "score has the wrong type: bool",
            id="true for a number",
        ),
        pytest.param(
            _review_with('{"offensive": false}', '{"offensive": "false"}'),
            "offensive has the wrong type: str",
            id="a word for a boolean",
        ),
        pytest.param(
            _review_with('["a", "b"]', '"a"'),
            "keywords isn't a list, got str",
            id="text for a list",
        ),
        pytest.param(
            _review_with('["a", "b"]', '["a", null]'),
            r"keywords\[1\] has the wrong type: NoneType",
            id="an item of the wrong type",
        ),
        pytest.param(
            _review_with('[{"offensive": true}]', "[{}]"),
            r"earlier\[0\] is missing \['offensive'\]",
            id="an item missing a field",
        ),
        pytest.param(
            _review_with('"route": "write"', '"route": "other"'),
            r"route isn't one of \('quote', 'write'\)",
            id="not one of the options",
        ),
        pytest.param(
            _review_with('["Chương I", "Điều 9"]', '"Điều 9"'),
            "headings isn't a list, got str",
            id="text for a tuple",
        ),
        pytest.param(
            _review_with('["quote"]', '["quote", "other"]'),
            r"routes\[1\] isn't one of",
            id="an item of a tuple not one of the options",
        ),
    ],
)
def test_a_reply_that_doesnt_fit_the_type_is_refused_saying_where(
    reply: str, message: str
) -> None:
    with pytest.raises(LlmOutputError, match=message):
        ask(FakeLlm([reply]), Review)


@pytest.mark.parametrize("text", ['{"offensive": fal', '{"offensive": false}'])
def test_a_reply_cut_off_is_refused_naming_the_limit_even_when_it_parses(
    text: str,
) -> None:
    cut_off = LlmResponse(text=text, reached_output_limit=True, seconds=0.0)

    with pytest.raises(LlmOutputError, match="cut off at 50 tokens"):
        ask(FakeLlm([cut_off]), Verdict)


@pytest.mark.parametrize(
    "reply",
    ["mật khẩu", '{"offensive": "mật khẩu"}', '{"offensive": true, "mật khẩu": 1}'],
)
def test_a_refused_reply_is_an_llm_error_that_doesnt_quote_it(
    reply: ScriptedReply,
) -> None:
    with pytest.raises(LlmError) as raised:
        ask(FakeLlm([reply]), Verdict)

    assert "mật khẩu" not in str(raised.value)
