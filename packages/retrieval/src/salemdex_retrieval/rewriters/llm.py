"""Rewriters over an LLM: the app's prompt and the query in, the model's reply out.

They fill the rewriter roles with any `Llm`, local or hosted, and keep the rewriter
contract whatever the model does: each way the model fails, from no reply to a reply
cut off, becomes a `RewriteError`, so the search goes on with the query as asked. Any
other error is a bug and passes through. The prompts are the app's, in its own
language; nothing here knows the domain.
"""

import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final

from salemdex_retrieval.checks import (
    check_positive_int,
    to_finite_float,
    to_stripped_str,
)
from salemdex_retrieval.errors import LlmError, RewriteError
from salemdex_retrieval.llms import Llm, LlmMessage

_MULTI_QUERIES_SCHEMA: Final = {
    "type": "object",
    "properties": {"queries": {"type": "array", "items": {"type": "string"}}},
    "required": ["queries"],
    "additionalProperties": False,
}


class LlmQueryRewriter:
    """A query rewriter asking an LLM for its texts as JSON, such as a clearer query,
    a passage in the corpus's style (HyDE) or several rewordings.

    The system prompt says which: the same class fills each role, built once per role
    with its own prompt and `max_queries`. It always asks for `{"queries": [text, …]}`
    by schema, which a backend constraining its output keeps to, and checks the reply
    anyway, since a server may ignore the schema. The query is sent as the only
    message, so the prompt must say everything else: what to write, how many texts,
    and the JSON shape, since the schema forces the shape, not good texts within it.

    Example:
        hyde = LlmQueryRewriter(
            llm=ollama, system_prompt=HYDE_PROMPT, max_output_tokens=300, max_queries=1
        )
        rewordings = LlmQueryRewriter(
            llm=ollama,
            system_prompt=REWORDINGS_PROMPT,
            max_output_tokens=300,
            max_queries=4,
        )
        engine = Engine(..., query_rewriters={"hyde": hyde, "rewordings": rewordings})
    """

    def __init__(
        self,
        *,
        llm: Llm,
        system_prompt: str,
        max_output_tokens: int,
        max_queries: int,
        temperature: float | None = 0.0,
    ) -> None:
        """Check the settings, so a wrong one stops the app at startup.

        Unchecked, a setting the backend refuses would fail every rewrite, and each
        search would quietly go on without it.

        Args:
            llm: The model writing the rewrites.
            system_prompt: What to write, and in what form, in the app's language.
            max_output_tokens: The longest reply, in the model's tokens. Set it
                above the longest reply the prompt asks for: a reply reaching it is
                cut off mid-JSON, and refused.
            max_queries: The most texts the engine keeps from a reply, the first the
                model gave. Every text kept costs a search of each scan after
                `with_multi_query`; 1 for a role read as one text, such as HyDE.
            temperature: How varied the rewrites are, from 0 to 1. 0 by default, so a
                query is rewritten the same way each time and a search can be
                repeated; None for the model's default, which a model refusing the
                setting needs: current Claude models refuse any temperature, so a
                rewriter over one would fail every call.

        Raises:
            ValueError: `max_output_tokens` or `max_queries` isn't a positive `int`,
                `system_prompt` is empty or only whitespace, or `temperature` is
                outside 0–1.
            TypeError: `system_prompt` isn't a `str`, or `temperature` isn't a real
                number.
        """
        check_positive_int(max_queries, name="max_queries")
        self._llm: Final = llm
        self._call_settings: Final = _CallSettings(
            system_prompt=system_prompt,
            max_output_tokens=max_output_tokens,
            temperature=temperature,
        )
        self._max_queries: Final = max_queries

    @property
    def max_queries(self) -> int:
        """The most texts the engine keeps from a reply, as given when built."""
        return self._max_queries

    def rewrite(self, query: str) -> list[str]:
        """Return the model's rewrites of `query`.

        Args:
            query: The query, as asked.

        Returns:
            The texts in the reply, in the model's order, as many as it gave. Not
            cleaned or cut: the engine strips them, drops empty ones and repeats,
            then keeps the first `max_queries`.

        Raises:
            RewriteError: The model gave no reply (`LlmError`, chained as the cause),
                an empty one or one cut off at `max_output_tokens`, or one that isn't
                JSON of the schema's shape.
        """
        text = _response_text(
            query,
            llm=self._llm,
            call_settings=self._call_settings,
            output_schema=_MULTI_QUERIES_SCHEMA,
        )
        return _parsed_queries(text)


@dataclass(frozen=True, kw_only=True)
class _CallSettings:
    """The settings of every call a rewriter makes, checked once when it's built."""

    system_prompt: str
    max_output_tokens: int
    temperature: float | None

    def __post_init__(self) -> None:
        """Strip the system prompt and check the settings.

        Raises:
            ValueError: `system_prompt` is empty or only whitespace,
                `max_output_tokens` isn't a positive `int`, or `temperature` is
                outside 0–1.
            TypeError: `system_prompt` isn't a `str`, or `temperature` isn't a real
                number.
        """
        object.__setattr__(
            self,
            "system_prompt",
            to_stripped_str(self.system_prompt, name="system_prompt"),
        )
        check_positive_int(self.max_output_tokens, name="max_output_tokens")
        if self.temperature is not None:
            temperature = to_finite_float(self.temperature, name="temperature")
            if not (0 <= temperature <= 1):
                raise ValueError(f"temperature is {temperature!r}; expected 0.0 to 1.0")
            object.__setattr__(self, "temperature", temperature)


def _response_text(
    query: str,
    *,
    llm: Llm,
    call_settings: _CallSettings,
    output_schema: Mapping[str, object] | None,
) -> str:
    """Return the text of the model's reply to `query`, without whitespace at either
    end.

    Raises:
        RewriteError: The model gave no reply (`LlmError`, chained as the cause), one
            cut off at the token limit, or an empty one.
    """
    try:
        response = llm.generate(
            [LlmMessage(role="user", text=query)],
            system_prompt=call_settings.system_prompt,
            max_output_tokens=call_settings.max_output_tokens,
            temperature=call_settings.temperature,
            output_schema=output_schema,
        )
    except LlmError as error:
        raise RewriteError("the LLM gave no reply") from error

    if response.reached_output_limit:
        raise RewriteError(
            f"the reply was cut off at {call_settings.max_output_tokens} tokens"
        )

    text = response.text.strip()
    if not text:
        raise RewriteError("the reply is empty")

    return text


def _parsed_queries(text: str) -> list[str]:
    """Return the queries in a reply of the schema's shape, `{"queries": [text, …]}`,
    unstripped.

    Raises:
        RewriteError: `text` isn't JSON, or isn't of that shape.
    """
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as error:
        raise RewriteError("the reply isn't JSON") from error

    if not isinstance(parsed, dict):
        raise RewriteError(
            f'expected {{"queries": [text, …]}}, got {type(parsed).__name__}'
        )
    if "queries" not in parsed:
        raise RewriteError('the reply has no "queries"')
    queries = parsed["queries"]
    if not isinstance(queries, list):
        raise RewriteError(
            f'expected "queries" to be a list of texts, got {type(queries).__name__}'
        )
    for position, item in enumerate(queries):
        if not isinstance(item, str):
            raise RewriteError(
                f"queries[{position}] isn't text, got {type(item).__name__}"
            )
    return queries
