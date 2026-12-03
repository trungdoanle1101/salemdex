"""Rewriters over an LLM: the app's prompt and the query in, the model's reply out.

They fill the rewriter roles with any `Llm`, local or hosted, and keep the rewriter
contract whatever the model does: each way the model fails, from no reply to a reply
cut off, becomes a `RewriteError`, so the search goes on with the query as asked. Any
other error is a bug and passes through. The prompts are the app's, in its own
language; nothing here knows the domain.
"""

from typing import Final

from salemdex_retrieval.checks import (
    check_positive_int,
    to_finite_float,
    to_stripped_str,
)
from salemdex_retrieval.errors import LlmError, RewriteError
from salemdex_retrieval.llms import Llm, LlmMessage


class LlmQueryRewriter:
    """A query rewriter asking an LLM for one text, such as a clearer query or a
    passage in the corpus's style (HyDE).

    The system prompt says which: the same class fills each role, built once per role
    with its own prompt. The query is sent as the only message, so the prompt must say
    everything, including the form of the reply.

    Example:
        hyde = LlmQueryRewriter(
            llm=ollama, system_prompt=HYDE_PROMPT, max_output_tokens=300
        )
        engine = Engine(..., query_rewriters={"hyde": hyde})
    """

    def __init__(
        self,
        *,
        llm: Llm,
        system_prompt: str,
        max_output_tokens: int,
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
                refused, not used cut off.
            temperature: How varied the rewrites are, from 0 to 1, the range every
                backend accepts. 0 by default, so a query is rewritten the same way
                each time and a search can be repeated; None for the model's
                default, for a model that refuses the setting.

        Raises:
            ValueError: `max_output_tokens` isn't a positive `int`, `system_prompt`
                is empty or only whitespace, or `temperature` is outside 0–1.
            TypeError: `system_prompt` isn't a `str`, or `temperature` isn't a real
                number.
        """
        check_positive_int(max_output_tokens, name="max_output_tokens")
        self._llm: Final = llm
        self._system_prompt: Final = to_stripped_str(
            system_prompt, name="system_prompt"
        )
        self._max_output_tokens: Final = max_output_tokens
        if temperature is not None:
            temperature = to_finite_float(temperature, name="temperature")
            if not (0 <= temperature <= 1):
                raise ValueError("temperature must be between 0.0 and 1.0")
        self._temperature: Final = temperature

    def rewrite(self, query: str) -> str:
        """Return the model's rewrite of `query`.

        Args:
            query: The query, as asked.

        Returns:
            The model's reply, without whitespace at either end; not empty.

        Raises:
            RewriteError: The model gave no reply (`LlmError`, chained as the cause),
                an empty one, or one cut off at `max_output_tokens`.
        """
        try:
            response = self._llm.generate(
                [LlmMessage(role="user", text=query)],
                system_prompt=self._system_prompt,
                max_output_tokens=self._max_output_tokens,
                temperature=self._temperature,
            )
        except LlmError as error:
            raise RewriteError("the LLM gave no reply") from error

        if response.reached_output_limit:
            raise RewriteError(
                f"the reply was cut off at {self._max_output_tokens} tokens"
            )

        text = response.text.strip()
        if not text:
            raise RewriteError("the reply is empty")

        return text
