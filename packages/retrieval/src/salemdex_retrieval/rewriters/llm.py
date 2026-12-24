"""A query rewriter that asks an LLM.

The app supplies the model and the prompt.
"""

from dataclasses import dataclass
from typing import Final

from salemdex_retrieval.checks import (
    check_positive_int,
    to_finite_float,
    to_stripped_str,
)
from salemdex_retrieval.errors import LlmError, RewriteError
from salemdex_retrieval.llms import Llm, LlmMessage


@dataclass(frozen=True, kw_only=True)
class _Rewrites:
    """The reply asked for: `{"queries": [text, …]}`."""

    queries: list[str]


class LlmQueryRewriter:
    """A query rewriter that asks an LLM for its texts.

    The system prompt decides what the texts are: a clearer query, a passage that could
    answer it (HyDE), or several rewordings. Build one rewriter for each use.

    The query is sent as the only message, so the prompt must say what to write, how
    many texts, and the JSON form of the reply: `{"queries": [text, …]}`.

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
        """Build the rewriter.

        Args:
            llm: The model that writes the texts.
            system_prompt: What to write, and in what form.
            max_output_tokens: The longest reply, in the model's tokens. A reply that
                reaches it is cut off and can't be used, so leave some room.
            max_queries: The most texts to use from one reply. The model isn't told, so
                say it in the prompt too.
            temperature: How varied the texts are, from 0 to 1. At 0, the default, a
                query is rewritten much the same way each time. Use None for a model
                that doesn't accept a temperature.

        Raises:
            ValueError: `max_output_tokens` or `max_queries` isn't a positive `int`,
                `system_prompt` is blank, or `temperature` is outside 0–1.
            TypeError: `system_prompt` isn't a `str`, or `temperature` isn't a number.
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
        """The most texts to use from one reply."""
        return self._max_queries

    def rewrite(self, query: str) -> list[str]:
        """Return the texts the model writes for `query`.

        Args:
            query: The query, as asked.

        Returns:
            Every text in the reply, in the model's order. It may hold empty texts,
            repeats, or more texts than `max_queries`.

        Raises:
            RewriteError: The model gave no reply, or one that can't be used.
        """
        try:
            response = self._llm.generate_structured(
                [LlmMessage(role="user", text=query)],
                output_type=_Rewrites,
                system_prompt=self._call_settings.system_prompt,
                max_output_tokens=self._call_settings.max_output_tokens,
                temperature=self._call_settings.temperature,
            )
        except LlmError as error:
            raise RewriteError(f"the LLM gave no usable reply: {error}") from error
        return response.value.queries


@dataclass(frozen=True, kw_only=True)
class _CallSettings:
    """The settings sent with every call."""

    system_prompt: str
    max_output_tokens: int
    temperature: float | None

    def __post_init__(self) -> None:
        """Strip the system prompt and check the settings.

        Raises:
            ValueError: `system_prompt` is blank, `max_output_tokens` isn't a positive
                `int`, or `temperature` is outside 0–1.
            TypeError: `system_prompt` isn't a `str`, or `temperature` isn't a number.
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
