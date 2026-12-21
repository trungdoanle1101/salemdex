"""Splitting a question for answers: the rewriter the answering model splits with."""

import json
import logging

import pytest

from kb_server.search.splitting import (
    MAX_QUESTION_PARTS,
    SPLIT_QUESTION_PROMPT,
    question_splitter,
)
from salemdex_retrieval.errors import LlmError, RewriteError
from salemdex_retrieval.llms.fake import FakeLlm

PARTS_REPLY = '{"queries": ["Điều 9 quy định gì?", "Ai phê duyệt ngoại lệ?"]}'


def test_the_splitter_gives_the_parts_the_model_replies_with() -> None:
    llm = FakeLlm(['{"queries": ["Điều 9 quy định gì?", "Ai phê duyệt ngoại lệ?"]}'])
    splitter = question_splitter(llm, max_output_tokens=500)

    parts = splitter.rewrite("Điều 9 quy định gì, và ai phê duyệt ngoại lệ?")

    assert list(parts) == ["Điều 9 quy định gì?", "Ai phê duyệt ngoại lệ?"]
    [call] = llm.calls
    # The rewriter strips it
    assert call.system_prompt == SPLIT_QUESTION_PROMPT.strip()
    assert call.max_output_tokens == 500
    assert call.temperature == 0.0


def test_the_splitter_keeps_at_most_the_most_parts_allowed() -> None:
    splitter = question_splitter(FakeLlm([]), max_output_tokens=500)

    assert splitter.max_queries == MAX_QUESTION_PARTS == 3


def test_the_prompt_asks_for_the_json_the_rewriter_reads() -> None:
    assert '{"queries": [' in SPLIT_QUESTION_PROMPT
    # The limit is written into the prompt from the constant, not copied by hand
    assert f"Nhiều nhất {MAX_QUESTION_PARTS} câu hỏi con" in SPLIT_QUESTION_PROMPT


def test_each_example_in_the_prompt_is_a_reply_the_rewriter_accepts() -> None:
    # A reply the model copies from an example must parse, within the limit
    examples = [
        json.loads(line)
        for line in SPLIT_QUESTION_PROMPT.splitlines()
        if line.startswith("{")
    ]

    assert len(examples) == 5
    for example in examples:
        assert 1 <= len(example["queries"]) <= MAX_QUESTION_PARTS


def test_each_split_logs_the_parts_the_model_gave_and_its_time(
    caplog: pytest.LogCaptureFixture,
) -> None:
    splitter = question_splitter(FakeLlm([PARTS_REPLY]), max_output_tokens=500)

    with caplog.at_level(logging.INFO, logger="kb_server.search.splitting"):
        splitter.rewrite("Điều 9 quy định gì, và ai phê duyệt ngoại lệ?")

    assert (
        "the question split into 2 parts in 0.0 s: "
        "['Điều 9 quy định gì?', 'Ai phê duyệt ngoại lệ?']"
    ) in caplog.text


def test_a_split_that_fails_is_logged_with_its_time_and_raised_again(
    caplog: pytest.LogCaptureFixture,
) -> None:
    splitter = question_splitter(
        FakeLlm([LlmError("unreachable")]), max_output_tokens=500
    )

    with (
        caplog.at_level(logging.WARNING, logger="kb_server.search.splitting"),
        pytest.raises(RewriteError),
    ):
        splitter.rewrite("Điều 9 quy định gì?")

    assert "the question split failed after 0.0 s" in caplog.text
