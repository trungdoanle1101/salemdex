"""Query rewriters over an LLM: what they send, how a reply becomes texts, and how
every reply the model can give ends as texts, a failed rewrite or, for a bug, an
error."""

import json
import math

import pytest

from salemdex_retrieval.engine.stages import Rrf
from salemdex_retrieval.engine.statements import union
from salemdex_retrieval.errors import LlmError, RewriteError
from salemdex_retrieval.llms.fake import FakeLlm, LlmCall, ScriptedReply
from salemdex_retrieval.llms.protocol import LlmMessage, LlmResponse
from salemdex_retrieval.rewriters.llm import LlmQueryRewriter
from tests.engine.test_engine import PUBLIC
from tests.engine.test_rewrites import (
    ASKED_BRANCH,
    HYDE_BRANCH,
    QUERY,
    REWORDED_BRANCH,
    REWORDINGS,
    rewriting_engine,
)

HYDE_PROMPT = 'Viết một đoạn văn bản trả lời câu hỏi. Trả lời {"queries": [...]}.'
REWORDINGS_PROMPT = 'Viết lại câu hỏi theo nhiều cách. Trả lời {"queries": [...]}.'
PASSAGE = "Hồ sơ đề nghị cấp lại giấy phép gồm đơn đề nghị và bản sao giấy phép."

QUERIES_SCHEMA = {
    "type": "object",
    "properties": {"queries": {"type": "array", "items": {"type": "string"}}},
    "required": ["queries"],
    "additionalProperties": False,
}


def reply(*queries: object) -> str:
    """Return a reply of the schema's shape holding `queries`."""
    return json.dumps({"queries": list(queries)}, ensure_ascii=False)


def hyde(llm: FakeLlm, *, temperature: float | None = 0.0) -> LlmQueryRewriter:
    """Return a rewriter in a role read as one text."""
    return LlmQueryRewriter(
        llm=llm,
        system_prompt=HYDE_PROMPT,
        max_output_tokens=300,
        max_queries=1,
        temperature=temperature,
    )


def rewordings(llm: FakeLlm, *, max_queries: int = 4) -> LlmQueryRewriter:
    """Return a rewriter in a role read as several texts."""
    return LlmQueryRewriter(
        llm=llm,
        system_prompt=REWORDINGS_PROMPT,
        max_output_tokens=300,
        max_queries=max_queries,
    )


# What it sends


@pytest.mark.parametrize("max_queries", [1, 4])
def test_the_query_is_sent_alone_asking_for_the_queries_schema_whatever_the_role(
    max_queries: int,
) -> None:
    llm = FakeLlm([reply(PASSAGE)])

    rewordings(llm, max_queries=max_queries).rewrite(QUERY)

    assert llm.calls == [
        LlmCall(
            messages=(LlmMessage(role="user", text=QUERY),),
            system_prompt=REWORDINGS_PROMPT,
            max_output_tokens=300,
            temperature=0.0,
            output_schema=QUERIES_SCHEMA,
        )
    ]


def test_without_a_temperature_the_models_default_is_asked_for() -> None:
    llm = FakeLlm([reply(PASSAGE)])

    hyde(llm, temperature=None).rewrite(QUERY)

    assert llm.calls[0].temperature is None


def test_the_system_prompt_loses_the_whitespace_at_either_end() -> None:
    llm = FakeLlm([reply(PASSAGE)])
    rewriter = LlmQueryRewriter(
        llm=llm,
        system_prompt=f"\n{HYDE_PROMPT}\n",
        max_output_tokens=300,
        max_queries=1,
    )

    rewriter.rewrite(QUERY)

    assert llm.calls[0].system_prompt == HYDE_PROMPT


# What it returns


def test_the_replys_queries_are_the_rewrite_in_the_models_order() -> None:
    texts = rewordings(FakeLlm([reply(*REWORDINGS)])).rewrite(QUERY)

    assert list(texts) == list(REWORDINGS)


def test_the_replys_queries_are_returned_uncleaned_for_the_engine_to_normalize() -> (
    None
):
    texts = rewordings(FakeLlm([reply(" a\n", "", "a")])).rewrite(QUERY)

    assert list(texts) == [" a\n", "", "a"]


def test_the_rewriter_declares_the_max_queries_it_was_built_with() -> None:
    assert rewordings(FakeLlm([]), max_queries=3).max_queries == 3


# How the model fails

FAILED_REPLIES = [
    pytest.param(LlmError("timed out"), "no reply", id="no reply"),
    pytest.param("  ", "empty", id="an empty reply"),
    pytest.param(
        LlmResponse(
            text='{"queries": ["cấp lại', reached_output_limit=True, seconds=0.0
        ),
        "cut off at 300 tokens",
        id="cut off",
    ),
    pytest.param("cấp lại giấy phép", "isn't JSON", id="not JSON"),
    pytest.param('```json\n{"queries": ["a"]}\n```', "isn't JSON", id="fenced"),
    pytest.param('["a", "b"]', "got list", id="a list, not an object"),
    pytest.param('"a"', "got str", id="a str, not an object"),
    pytest.param('{"rewordings": ["a"]}', 'no "queries"', id="another key"),
    pytest.param('{"queries": "a"}', "a list of texts, got str", id="a str"),
    pytest.param('{"queries": 3}', "a list of texts, got int", id="a number"),
    pytest.param(
        '{"queries": ["a", 3]}', r"queries\[1\] isn't text", id="a number among"
    ),
]


@pytest.mark.parametrize(("failed_reply", "message"), FAILED_REPLIES)
def test_a_reply_without_the_schemas_shape_fails_the_rewrite(
    failed_reply: ScriptedReply, message: str
) -> None:
    with pytest.raises(RewriteError, match=message):
        rewordings(FakeLlm([failed_reply])).rewrite(QUERY)


def test_no_reply_from_the_model_fails_the_rewrite_with_the_cause_chained() -> None:
    unreachable = LlmError("the server can't be reached")

    with pytest.raises(RewriteError, match="no reply") as raised:
        hyde(FakeLlm([unreachable])).rewrite(QUERY)

    assert raised.value.__cause__ is unreachable


def test_a_reply_that_isnt_json_is_chained_as_the_cause() -> None:
    with pytest.raises(RewriteError) as raised:
        rewordings(FakeLlm(["not json"])).rewrite(QUERY)

    assert isinstance(raised.value.__cause__, json.JSONDecodeError)


def test_an_empty_reply_cut_off_at_the_token_limit_is_reported_as_cut_off() -> None:
    # A reasoning model can spend the whole limit thinking and write nothing: the
    # fix is a higher limit or an instruct model, so the message must say cut off
    thought_too_long = LlmResponse(text="", reached_output_limit=True, seconds=0.0)

    with pytest.raises(RewriteError, match="cut off at 300 tokens"):
        hyde(FakeLlm([thought_too_long])).rewrite(QUERY)


def test_an_error_other_than_the_models_is_a_bug_and_passes_through() -> None:
    with pytest.raises(KeyError, match="bug"):
        hyde(FakeLlm([KeyError("bug")])).rewrite(QUERY)


# In a search


def test_a_search_reads_the_one_text_of_a_reply_as_the_rewrite() -> None:
    engine = rewriting_engine(query_rewriters={"hyde": hyde(FakeLlm([reply(PASSAGE)]))})

    [result] = (
        engine.prepare(HYDE_BRANCH.take())
        .execute(QUERY, limit=5, where=PUBLIC)
        .searches
    )

    assert result.rewrites == {"hyde": (PASSAGE,)}
    assert result.failed_rewrites == {}


def test_a_search_searches_with_the_replys_queries() -> None:
    llm = FakeLlm([reply(*REWORDINGS)])
    engine = rewriting_engine(query_rewriters={"rewordings": rewordings(llm)})

    [result] = (
        engine.prepare(REWORDED_BRANCH.take())
        .execute(QUERY, limit=5, where=PUBLIC)
        .searches
    )

    assert result.rewrites == {"rewordings": REWORDINGS}
    assert result.failed_rewrites == {}


def test_a_search_keeps_max_queries_texts_after_dropping_blanks_and_repeats() -> None:
    # Cutting before the engine normalizes would let the blank and the repeat take
    # two of the three places, and keep only "a"
    llm = FakeLlm([reply(" a", "", "a ", "b", "c", "d")])
    engine = rewriting_engine(
        query_rewriters={"rewordings": rewordings(llm, max_queries=3)}
    )

    [result] = (
        engine.prepare(REWORDED_BRANCH.take())
        .execute(QUERY, limit=5, where=PUBLIC)
        .searches
    )

    assert result.rewrites == {"rewordings": ("a", "b", "c")}


@pytest.mark.parametrize(
    "failed_reply",
    [
        *(param.values[0] for param in FAILED_REPLIES),
        reply(),
        reply("", "  "),
    ],
)
def test_a_search_goes_on_without_a_rewrite_the_model_failed(
    failed_reply: ScriptedReply,
) -> None:
    engine = rewriting_engine(
        query_rewriters={"rewordings": rewordings(FakeLlm([failed_reply]))}
    )
    statement = union(ASKED_BRANCH, REWORDED_BRANCH).merge(Rrf()).take()

    [result] = engine.prepare(statement).execute(QUERY, limit=5, where=PUBLIC).searches

    assert result.failed_rewrites == {"rewordings": "error"}
    assert result.rewrites == {}
    assert result.passages


# Its settings


@pytest.mark.parametrize("max_queries", [0, -1, True, 4.0])
def test_a_max_queries_that_isnt_a_positive_int_is_refused(max_queries: object) -> None:
    with pytest.raises(ValueError, match="max_queries"):
        rewordings(FakeLlm([]), max_queries=max_queries)  # type: ignore[arg-type]


@pytest.mark.parametrize("tokens", [0, -1, True, 300.0])
def test_a_token_limit_that_isnt_a_positive_int_is_refused(tokens: object) -> None:
    with pytest.raises(ValueError, match="max_output_tokens"):
        LlmQueryRewriter(
            llm=FakeLlm([]),
            system_prompt=HYDE_PROMPT,
            max_output_tokens=tokens,  # type: ignore[arg-type]
            max_queries=1,
        )


@pytest.mark.parametrize(
    ("prompt", "error"),
    [
        pytest.param("", ValueError, id="empty"),
        pytest.param("  \n", ValueError, id="only whitespace"),
        pytest.param(None, TypeError, id="None"),
    ],
)
def test_a_system_prompt_without_text_is_refused(
    prompt: object, error: type[Exception]
) -> None:
    with pytest.raises(error, match="system_prompt"):
        LlmQueryRewriter(
            llm=FakeLlm([]),
            system_prompt=prompt,  # type: ignore[arg-type]
            max_output_tokens=300,
            max_queries=1,
        )


@pytest.mark.parametrize(
    ("temperature", "error"),
    [
        pytest.param(math.nan, ValueError, id="NaN"),
        pytest.param(math.inf, ValueError, id="infinite"),
        pytest.param("0.2", TypeError, id="a str"),
        pytest.param(True, TypeError, id="a bool"),
    ],
)
def test_a_temperature_that_isnt_a_finite_number_is_refused(
    temperature: object, error: type[Exception]
) -> None:
    with pytest.raises(error, match="temperature"):
        hyde(FakeLlm([]), temperature=temperature)  # type: ignore[arg-type]


@pytest.mark.parametrize("temperature", [-0.5, -0.0001, 1.0001, 2.0])
def test_a_temperature_outside_the_range_every_backend_accepts_is_refused(
    temperature: float,
) -> None:
    with pytest.raises(ValueError, match="temperature"):
        hyde(FakeLlm([]), temperature=temperature)


@pytest.mark.parametrize("temperature", [0, 0.0, 0.7, 1, 1.0])
def test_a_temperature_from_0_to_1_is_sent_as_a_float(temperature: float) -> None:
    llm = FakeLlm([reply(PASSAGE)])

    hyde(llm, temperature=temperature).rewrite(QUERY)

    assert llm.calls[0].temperature == temperature
    assert type(llm.calls[0].temperature) is float
