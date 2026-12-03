"""LLMs: the models writing text for the roles built on them, such as the rewriters.

Adapters needing an optional extra aren't imported here; import them from their own
module. The fake for tests is in `llms.fake`.
"""

from salemdex_retrieval.llms.protocol import Llm, LlmMessage, LlmResponse

__all__ = ["Llm", "LlmMessage", "LlmResponse"]
