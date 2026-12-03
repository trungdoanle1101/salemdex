"""Multi-query rewriters over an LLM: the schema they ask for, how a reply becomes
queries, and how every reply the model can give ends as queries, a failed rewrite or,
for a bug, an error."""

import json

import pytest

from salemdex_retrieval.engine.stages import Rrf
from salemdex_retrieval.engine.statements import union
from salemdex_retrieval.errors import LlmError, RewriteError
from salemdex_retrieval.llms.fake import FakeLlm, LlmCall, ScriptedReply
from salemdex_retrieval.llms.protocol import LlmMessage, LlmResponse
from salemdex_retrieval.rewriters.llm import LlmMultiQueryRewriter
from tests.engine.test_engine import PUBLIC
from tests.engine.test_rewrites import (
    ASKED_BRANCH,
    QUERY,
    REWORDED_BRANCH,
    REWORDINGS,
    rewriting_engine,
)

PROMPT = 'Viết lại câu hỏi theo nhiều cách. Trả lời {"queries": [...]}.'


def reply(*queries: object) -> str:
    """Return a reply of the schema's shape holding `queries`."""
    return json.dumps({"queries": list(queries)}, ensure_ascii=False)


def rewordings(llm: FakeLlm, *, max_multi_queries: int = 4) -> LlmMultiQueryRewriter:
    return LlmMultiQueryRewriter(
        llm=llm,
        system_prompt=PROMPT,
        max_output_tokens=300,
        max_multi_queries=max_multi_queries,
    )


# What it sends


def test_the_query_is_sent_alone_asking_for_the_queries_schema() -> None:
    llm = FakeLlm([reply(*REWORDINGS)])

    rewordings(llm).rewrite_into_queries(QUERY)

    assert llm.calls == [
        LlmCall(
            messages=(LlmMessage(role="user", text=QUERY),),
            system_prompt=PROMPT,
            max_output_tokens=300,
            temperature=0.0,
            output_schema={
                "type": "object",
                "properties": {
                    "queries": {"type": "array", "items": {"type": "string"}}
                },
                "required": ["queries"],
                "additionalProperties": False,
            },
        )
    ]


# What it returns


def test_the_replys_queries_are_the_rewrite_in_the_models_order() -> None:
    queries = rewordings(FakeLlm([reply(*REWORDINGS)])).rewrite_into_queries(QUERY)

    assert queries == list(REWORDINGS)


def test_each_query_loses_the_whitespace_at_either_end() -> None:
    llm = FakeLlm([reply("  cấp lại giấy phép\n", "\tthủ tục xin lại giấy phép")])

    assert rewordings(llm).rewrite_into_queries(QUERY) == list(REWORDINGS)


def test_empty_queries_are_dropped() -> None:
    llm = FakeLlm([reply("", "cấp lại giấy phép", "   ")])

    assert rewordings(llm).rewrite_into_queries(QUERY) == ["cấp lại giấy phép"]


def test_a_query_given_twice_is_kept_once_where_it_first_came() -> None:
    llm = FakeLlm([reply("b", " a", "b ", "a")])

    assert rewordings(llm).rewrite_into_queries(QUERY) == ["b", "a"]


def test_only_the_first_queries_up_to_the_cap_are_kept() -> None:
    llm = FakeLlm([reply("a", "b", "c", "d")])

    assert rewordings(llm, max_multi_queries=2).rewrite_into_queries(QUERY) == [
        "a",
        "b",
    ]


def test_duplicates_are_dropped_before_the_cap_so_they_take_no_place() -> None:
    llm = FakeLlm([reply("a", "a", "", "b", "c")])

    assert rewordings(llm, max_multi_queries=2).rewrite_into_queries(QUERY) == [
        "a",
        "b",
    ]


# How the model fails

FAILED_REPLIES = [
    pytest.param(LlmError("timed out"), "no reply", id="no reply"),
    pytest.param("  ", "empty", id="an empty reply"),
    pytest.param(
        LlmResponse(text='{"queries": ["cấp lại', reached_output_limit=True),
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
    pytest.param(reply(), "no query", id="no queries"),
    pytest.param(reply("", "  "), "no query", id="only empty queries"),
]


@pytest.mark.parametrize(("failed_reply", "message"), FAILED_REPLIES)
def test_a_reply_without_usable_queries_fails_the_rewrite(
    failed_reply: ScriptedReply, message: str
) -> None:
    with pytest.raises(RewriteError, match=message):
        rewordings(FakeLlm([failed_reply])).rewrite_into_queries(QUERY)


def test_a_reply_that_isnt_json_is_chained_as_the_cause() -> None:
    with pytest.raises(RewriteError) as raised:
        rewordings(FakeLlm(["not json"])).rewrite_into_queries(QUERY)

    assert isinstance(raised.value.__cause__, json.JSONDecodeError)


def test_an_error_other_than_the_models_is_a_bug_and_passes_through() -> None:
    with pytest.raises(KeyError, match="bug"):
        rewordings(FakeLlm([KeyError("bug")])).rewrite_into_queries(QUERY)


# In a search


def test_a_search_searches_with_the_replys_queries() -> None:
    engine = rewriting_engine(
        query_rewriters={},
        multi_query_rewriters={"rewordings": rewordings(FakeLlm([reply(*REWORDINGS)]))},
    )

    result = engine.prepare(REWORDED_BRANCH.take()).execute(
        QUERY, limit=5, where=PUBLIC
    )

    assert result.multi_rewrites == {"rewordings": REWORDINGS}
    assert result.failed_rewrites == {}


def test_a_search_takes_a_cut_list_within_the_engines_cap() -> None:
    llm = FakeLlm([reply("a", "b", "c", "d", "e", "f", "g")])
    engine = rewriting_engine(
        query_rewriters={},
        multi_query_rewriters={"rewordings": rewordings(llm, max_multi_queries=3)},
        max_multi_queries=3,
    )

    result = engine.prepare(REWORDED_BRANCH.take()).execute(
        QUERY, limit=5, where=PUBLIC
    )

    assert result.multi_rewrites == {"rewordings": ("a", "b", "c")}


@pytest.mark.parametrize(("failed_reply", "message"), FAILED_REPLIES)
def test_a_search_goes_on_without_a_rewrite_the_model_failed(
    failed_reply: ScriptedReply, message: str
) -> None:
    engine = rewriting_engine(
        query_rewriters={},
        multi_query_rewriters={"rewordings": rewordings(FakeLlm([failed_reply]))},
    )
    statement = union(ASKED_BRANCH, REWORDED_BRANCH).merge(Rrf()).take()

    result = engine.prepare(statement).execute(QUERY, limit=5, where=PUBLIC)

    assert result.failed_rewrites == {"rewordings": "error"}
    assert result.multi_rewrites == {}
    assert result.passages


# Its settings


@pytest.mark.parametrize("cap", [0, -1, True, 4.0])
def test_a_cap_that_isnt_a_positive_int_is_refused(cap: object) -> None:
    with pytest.raises(ValueError, match="max_multi_queries"):
        rewordings(FakeLlm([]), max_multi_queries=cap)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("setting", "value"),
    [
        pytest.param("system_prompt", "  ", id="an empty prompt"),
        pytest.param("max_output_tokens", 0, id="no tokens"),
        pytest.param("temperature", 1.5, id="a temperature above 1"),
    ],
)
def test_the_call_settings_are_checked_as_for_a_query_rewriter(
    setting: str, value: object
) -> None:
    settings: dict[str, object] = {
        "system_prompt": PROMPT,
        "max_output_tokens": 300,
        "temperature": 0.0,
        setting: value,
    }

    with pytest.raises(ValueError, match=setting):
        LlmMultiQueryRewriter(
            llm=FakeLlm([]),
            max_multi_queries=4,
            **settings,  # type: ignore[arg-type]
        )
