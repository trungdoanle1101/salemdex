import logging
from collections.abc import Sequence

from kb_server.domain.answers import Answer
from kb_server.domain.credentials import Principal
from kb_server.domain.errors import AnswerUnavailable
from kb_server.domain.search import Passage
from kb_server.services.search import SearchService
from salemdex_retrieval.errors import LlmError
from salemdex_retrieval.llms import Llm, LlmMessage

logger = logging.getLogger(__name__)

# Said without calling the model when search finds nothing the asker may read. It
# speaks of what they may read, so it never hints that a hidden document exists
NOTHING_FOUND = (
    "Không tìm thấy nội dung nào trong các tài liệu bạn được xem có thể trả lời "
    "câu hỏi này."
)

SYSTEM_PROMPT = """\
Bạn là trợ lý trả lời câu hỏi về các văn bản quy định nội bộ.
- Chỉ trả lời dựa trên các đoạn trích được cung cấp, không dùng kiến thức bên ngoài.
- Ghi nguồn sau mỗi ý bằng số của đoạn trích trong ngoặc vuông, ví dụ [1] hoặc [2][3].
- Nếu các đoạn trích không trả lời được câu hỏi, hãy nói rõ là tài liệu không có \
thông tin này, đừng suy đoán.
- Trả lời ngắn gọn, bằng ngôn ngữ của câu hỏi."""

# Predictable wording for facts from regulations, with a little room so a small model
# doesn't loop
TEMPERATURE = 0.2


class AnswerService:
    """Answers questions from the passages each asker may read, with a local model.

    Like search, it lives for the whole app: it holds the search service, whose
    database reads are short transactions, and the model, which is called with no
    connection held.
    """

    def __init__(
        self,
        *,
        search: SearchService,
        llm: Llm,
        passage_count: int,
        max_output_tokens: int,
    ) -> None:
        """Build the service.

        Args:
            search: Finds the passages, showing each asker only what they may read.
            llm: Writes the answer from them.
            passage_count: How many passages each answer is written from
                (`KB_ANSWER_PASSAGES`).
            max_output_tokens: The longest answer, in the model's tokens
                (`KB_CHAT_MAX_OUTPUT_TOKENS`).
        """
        self._search = search
        self._llm = llm
        self._passage_count = passage_count
        self._max_output_tokens = max_output_tokens

    def answer(self, principal: Principal, question: str) -> Answer:
        """Return an answer to `question` from the passages `principal` may read.

        Args:
            principal: Who asks; the answer draws only on documents they may read.
            question: What they ask.

        Returns:
            The answer and the passages it cites by number; when search finds
            nothing, a fixed answer saying so, with no passages, and no model call.

        Raises:
            InvalidRequest: The search refuses the request.
            AnswerUnavailable: The model gave no usable reply.
        """
        passages = self._search.search(principal, question, limit=self._passage_count)
        if not passages:
            return Answer(text=NOTHING_FOUND, passages=())

        text = self._write_answer(question, passages)
        logger.info("answered from %d passages", len(passages))
        return Answer(text=text, passages=tuple(passages))

    def _write_answer(self, question: str, passages: Sequence[Passage]) -> str:
        """Return the model's answer to `question` from `passages`.

        Raises:
            AnswerUnavailable: The model failed, or replied with nothing.
        """
        message = LlmMessage(role="user", text=_prompt(question, passages))
        try:
            response = self._llm.generate(
                [message],
                system_prompt=SYSTEM_PROMPT,
                max_output_tokens=self._max_output_tokens,
                temperature=TEMPERATURE,
            )
        except LlmError as error:
            # The type only: the cause's message could quote the passages
            logger.warning("the answering model failed: %s", type(error).__name__)
            raise AnswerUnavailable(
                "the answering model gave no reply; try again later"
            ) from error
        text = response.text.strip()
        if not text:
            raise AnswerUnavailable("the answering model replied with nothing")
        return text


def source_line(passage: Passage) -> str:
    """Return where `passage` comes from: its document's title, then its headings.

    Example:
        "Quy chế nhân sự › Chương II › Điều 12. Nghỉ phép năm"
    """
    return " › ".join((passage.document.title, *passage.headings))


def _prompt(question: str, passages: Sequence[Passage]) -> str:
    """Return the message asking `question` over `passages`, numbered from 1."""
    excerpts = "\n\n".join(
        f"[{number}] {source_line(passage)}\n{passage.text}"
        for number, passage in enumerate(passages, start=1)
    )
    return f"Các đoạn trích:\n\n{excerpts}\n\nCâu hỏi: {question}"
