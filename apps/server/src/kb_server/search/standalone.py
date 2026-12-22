"""Rewriting a follow-up into a question that stands alone, for answers.

Search reads one question, with nothing of the conversation before it, so "Còn với nhà
thầu thì sao?" would find passages sharing those words and no more. Rewritten first,
everything after it works as it does for a question asked on its own.
"""

import logging
import time
from collections.abc import Sequence

from salemdex_retrieval.errors import LlmError
from salemdex_retrieval.llms import Llm, LlmMessage

logger = logging.getLogger(__name__)

# How much of the conversation the model reads: a follow-up rarely points further back
MAX_EARLIER_QUESTIONS = 3
MAX_EARLIER_QUESTION_CHARS = 500

# Invented examples only: the documents are restricted. Two ways to go wrong matter
# most, and each has an example: a changed topic, since an article number carried into a
# question that doesn't ask about it makes search read that article alone; and "bên nào
# …?" losing the words that ask.
STANDALONE_QUESTION_PROMPT = """\
Bạn viết lại câu hỏi mới nhất của người dùng trong một cuộc hội thoại về các văn bản \
nội bộ, để người chưa đọc hội thoại cũng hiểu câu hỏi. Bạn không trả lời câu hỏi.

Câu hỏi viết lại được dùng để tra cứu, không kèm hội thoại.

Quy tắc:
- Câu hỏi mới đã đủ nghĩa khi đứng một mình: trả về nguyên văn, không thêm gì từ hội \
thoại, kể cả số điều.
- Câu hỏi mới chỉ lại điều đã nói ("nó", "này", "đó"): thay bằng tên của \
điều được chỉ tới, như người dùng đã gọi, không thay bằng định nghĩa của nó.
- Câu hỏi mới bỏ lửng ("còn … thì sao?", "với … thì sao?"): lấy lại câu hỏi trước của \
người dùng, chỉ đổi phần câu hỏi mới nêu ra.
- Yêu cầu không nói về việc gì ("tóm tắt lại", "nói rõ hơn"): thêm tên việc đang được \
hỏi.
- Giữ nguyên ý và từ ngữ của người hỏi.
- Chỉ viết câu hỏi, không giải thích.

Ví dụ:
Các câu hỏi trước:
- Điều 9 quy định gì?
Câu hỏi mới: Ai phê duyệt ngoại lệ của điều đó?
Câu hỏi viết lại: Ai phê duyệt ngoại lệ của Điều 9?

Các câu hỏi trước:
- Nhân viên chính thức được nghỉ phép bao nhiêu ngày?
Câu hỏi mới: Còn nhân viên thử việc thì sao?
Câu hỏi viết lại: Nhân viên thử việc được nghỉ phép bao nhiêu ngày?

Các câu hỏi trước:
- Ai được mượn máy chiếu?
Câu hỏi mới: Với khách bên ngoài thì sao?
Câu hỏi viết lại: Khách bên ngoài có được mượn máy chiếu không?

Các câu hỏi trước:
- Chữ ký số là gì?
Câu hỏi mới: Khi nào phải dùng loại này?
Câu hỏi viết lại: Khi nào phải dùng chữ ký số?

Các câu hỏi trước:
- Tổ bảo vệ làm gì?
Câu hỏi mới: Vậy đơn vị nào sửa chữa thang máy?
Câu hỏi viết lại: Đơn vị nào sửa chữa thang máy?

Các câu hỏi trước:
- Xe công được dùng thế nào?
Câu hỏi mới: Nói rõ hơn đi
Câu hỏi viết lại: Nói rõ hơn về việc dùng xe công

Các câu hỏi trước:
- Điều 9 quy định gì?
Câu hỏi mới: Phòng họp được đặt trước bao lâu?
Câu hỏi viết lại: Phòng họp được đặt trước bao lâu?
"""


def standalone_question(
    question: str,
    *,
    earlier_questions: Sequence[str],
    llm: Llm,
    max_output_tokens: int,
) -> str:
    """Return `question` reworded to be understood without the conversation before it.

    The model sees what the asker asked before, not what was answered. Given the answers,
    it answered from them: "bên nào thực thi …?" became "<a unit an answer named> thực
    thi …?" (2026-12-22). The price is a follow-up pointing into an answer ("ý thứ hai"),
    which stays unclear.

    Args:
        question: What the asker just wrote.
        earlier_questions: What they asked before it, oldest first; empty for a first
            question.
        llm: The model rewording it; the one writing answers.
        max_output_tokens: The longest reply, in the model's tokens: the answers'
            limit, since a reasoning model's thinking counts against it.

    Returns:
        The reworded question. `question` itself when nothing was asked before, with no
        model call, and when the model gives no usable reply: a follow-up searched on its own
        words may still be answered.
    """
    if not earlier_questions:
        return question
    started = time.monotonic()
    try:
        response = llm.generate(
            [LlmMessage(role="user", text=_prompt(question, earlier_questions))],
            system_prompt=STANDALONE_QUESTION_PROMPT,
            max_output_tokens=max_output_tokens,
            temperature=0.0,
        )
    except LlmError as error:
        # The type only: the cause's message could quote the conversation
        logger.warning(
            "the follow-up is used as asked: %s after %.1f s",
            type(error).__name__,
            time.monotonic() - started,
        )
        return question
    rewritten = response.text.strip()
    if not rewritten or response.reached_output_limit:
        logger.warning(
            "the follow-up is used as asked: the reply was %s after %.1f s",
            "cut off" if response.reached_output_limit else "empty",
            response.seconds,
        )
        return question
    # Questions are safe to log (decided 2026-12-21)
    logger.info(
        "the follow-up %r became %r in %.1f s", question, rewritten, response.seconds
    )
    return rewritten


def _prompt(question: str, earlier_questions: Sequence[str]) -> str:
    """Return the earlier questions and the new one as the prompt's examples show them."""
    earlier = "\n".join(
        f"- {earlier_question[:MAX_EARLIER_QUESTION_CHARS]}"
        for earlier_question in earlier_questions[-MAX_EARLIER_QUESTIONS:]
    )
    return f"Các câu hỏi trước:\n{earlier}\nCâu hỏi mới: {question}\nCâu hỏi viết lại:"
