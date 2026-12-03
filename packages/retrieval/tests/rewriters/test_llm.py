"""Query rewriters over an LLM: what they send, and how every reply the model can give
ends as a rewrite, a failed rewrite or, for a bug, an error."""

import math

import pytest

from salemdex_retrieval.engine.stages import Rrf
from salemdex_retrieval.engine.statements import union
from salemdex_retrieval.errors import LlmError, RewriteError
from salemdex_retrieval.llms.fake import FakeLlm, LlmCall
from salemdex_retrieval.llms.protocol import LlmMessage, LlmResponse
from salemdex_retrieval.rewriters.llm import LlmQueryRewriter
from tests.engine.test_engine import PUBLIC
from tests.engine.test_rewrites import (
    ASKED_BRANCH,
    HYDE_BRANCH,
    QUERY,
    rewriting_engine,
)

HYDE_PROMPT = "Viết một đoạn văn bản trả lời câu hỏi."
PASSAGE = "Hồ sơ đề nghị cấp lại giấy phép gồm đơn đề nghị và bản sao giấy phép."


def hyde(llm: FakeLlm, *, temperature: float | None = 0.0) -> LlmQueryRewriter:
    return LlmQueryRewriter(
        llm=llm,
        system_prompt=HYDE_PROMPT,
        max_output_tokens=300,
        temperature=temperature,
    )


# What it sends


def test_the_query_is_sent_alone_under_the_system_prompt_with_the_settings() -> None:
    llm = FakeLlm([PASSAGE])

    hyde(llm).rewrite(QUERY)

    assert llm.calls == [
        LlmCall(
            messages=(LlmMessage(role="user", text=QUERY),),
            system_prompt=HYDE_PROMPT,
            max_output_tokens=300,
            temperature=0.0,
            output_schema=None,
        )
    ]


def test_without_a_temperature_the_models_default_is_asked_for() -> None:
    llm = FakeLlm([PASSAGE])

    hyde(llm, temperature=None).rewrite(QUERY)

    assert llm.calls[0].temperature is None


def test_the_system_prompt_loses_the_whitespace_at_either_end() -> None:
    llm = FakeLlm([PASSAGE])
    rewriter = LlmQueryRewriter(
        llm=llm, system_prompt=f"\n{HYDE_PROMPT}\n", max_output_tokens=300
    )

    rewriter.rewrite(QUERY)

    assert llm.calls[0].system_prompt == HYDE_PROMPT


# What it returns


def test_the_reply_is_the_rewrite() -> None:
    assert hyde(FakeLlm([PASSAGE])).rewrite(QUERY) == PASSAGE


def test_the_reply_loses_the_whitespace_at_either_end() -> None:
    assert hyde(FakeLlm([f"\n  {PASSAGE}\n"])).rewrite(QUERY) == PASSAGE


# How the model fails


def test_no_reply_from_the_model_fails_the_rewrite_with_the_cause_chained() -> None:
    unreachable = LlmError("the server can't be reached")

    with pytest.raises(RewriteError, match="no reply") as raised:
        hyde(FakeLlm([unreachable])).rewrite(QUERY)

    assert raised.value.__cause__ is unreachable


@pytest.mark.parametrize("reply", ["", "   ", "\n\t"])
def test_an_empty_reply_fails_the_rewrite(reply: str) -> None:
    with pytest.raises(RewriteError, match="empty"):
        hyde(FakeLlm([reply])).rewrite(QUERY)


def test_a_reply_cut_off_at_the_token_limit_fails_the_rewrite() -> None:
    cut_off = LlmResponse(text=PASSAGE[:30], reached_output_limit=True)

    with pytest.raises(RewriteError, match="cut off at 300 tokens"):
        hyde(FakeLlm([cut_off])).rewrite(QUERY)


def test_an_empty_reply_cut_off_at_the_token_limit_is_reported_as_cut_off() -> None:
    # A reasoning model can spend the whole limit thinking and write nothing: the
    # fix is a higher limit or an instruct model, so the message must say cut off
    thought_too_long = LlmResponse(text="", reached_output_limit=True)

    with pytest.raises(RewriteError, match="cut off at 300 tokens"):
        hyde(FakeLlm([thought_too_long])).rewrite(QUERY)


def test_an_error_other_than_the_models_is_a_bug_and_passes_through() -> None:
    with pytest.raises(KeyError, match="bug"):
        hyde(FakeLlm([KeyError("bug")])).rewrite(QUERY)


# In a search


def test_a_search_reads_the_models_reply_as_the_rewrite() -> None:
    engine = rewriting_engine(query_rewriters={"hyde": hyde(FakeLlm([PASSAGE]))})

    result = engine.prepare(HYDE_BRANCH.take()).execute(QUERY, limit=5, where=PUBLIC)

    assert result.rewrites == {"hyde": PASSAGE}
    assert result.failed_rewrites == {}


@pytest.mark.parametrize(
    "reply",
    [
        pytest.param(LlmError("timed out"), id="no reply"),
        pytest.param("  ", id="an empty reply"),
        pytest.param(
            LlmResponse(text=PASSAGE[:30], reached_output_limit=True), id="cut off"
        ),
    ],
)
def test_a_search_goes_on_without_a_rewrite_the_model_failed(
    reply: str | LlmResponse | LlmError,
) -> None:
    engine = rewriting_engine(query_rewriters={"hyde": hyde(FakeLlm([reply]))})
    statement = union(ASKED_BRANCH, HYDE_BRANCH).merge(Rrf()).take()

    result = engine.prepare(statement).execute(QUERY, limit=5, where=PUBLIC)

    assert result.failed_rewrites == {"hyde": "error"}
    assert result.rewrites == {}
    assert result.passages


# Its settings


@pytest.mark.parametrize("tokens", [0, -1, True, 300.0])
def test_a_token_limit_that_isnt_a_positive_int_is_refused(tokens: object) -> None:
    with pytest.raises(ValueError, match="max_output_tokens"):
        LlmQueryRewriter(
            llm=FakeLlm([]),
            system_prompt=HYDE_PROMPT,
            max_output_tokens=tokens,  # type: ignore[arg-type]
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
    llm = FakeLlm([PASSAGE])

    hyde(llm, temperature=temperature).rewrite(QUERY)

    assert llm.calls[0].temperature == temperature
    assert type(llm.calls[0].temperature) is float
