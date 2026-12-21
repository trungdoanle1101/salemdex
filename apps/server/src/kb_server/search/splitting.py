"""Splitting a question into the parts searched apart, for answers.

One read of the whole question stops at the first article it names, so "Điều 9 quy định
gì, và ai phê duyệt ngoại lệ?" would read Điều 9 and leave the rest unanswered. Split,
each part reads the article it names, or else is searched by meaning.
"""

import logging
import time
from collections.abc import Sequence

from salemdex_retrieval.errors import RewriteError
from salemdex_retrieval.llms import Llm
from salemdex_retrieval.rewriters import LlmQueryRewriter, QueryRewriter

logger = logging.getLogger(__name__)

# The most parts a question is split into: each costs a whole read, and its passages
# go into the answer's prompt
MAX_QUESTION_PARTS = 3

# Invented examples only: the documents are restricted. The prompt says what happens to
# the parts, so each rule follows from it: a model told only to "split" split by aspect
# (what each is, how they differ, where they overlap), each part naming every thing
# compared, which searches poorly. Told the use, it split one part per thing compared.
# A reference ("kiểu thiết kế này") is replaced even though the asker's words are kept
# otherwise: a part is searched without the others, so it would point at nothing.
SPLIT_QUESTION_PROMPT = f"""\
Bạn tách câu hỏi của người dùng về các văn bản nội bộ thành các câu hỏi con. Bạn không \
trả lời câu hỏi.

Các câu hỏi con được dùng như sau:
- Mỗi câu hỏi con được tra cứu riêng, không kèm câu hỏi gốc hay các câu hỏi con khác.
- Câu hỏi con có số điều (như "Điều 9") chỉ đọc đúng điều đó, không tìm ở chỗ khác.
- Câu trả lời được viết một lần, từ câu hỏi gốc và mọi đoạn văn tìm được cho các câu \
hỏi con. Việc so sánh, tổng hợp được làm khi trả lời. Mỗi câu hỏi con thêm vào tốn \
thêm một lần tra cứu.
- Việc tra cứu đã tìm theo nghĩa: không cần thêm từ đồng nghĩa hay từ khóa.

Quy tắc:
- Câu hỏi chỉ hỏi một việc: trả về đúng câu hỏi đó, nguyên văn, là câu hỏi con duy nhất.
- Chỉ tách khi câu hỏi hỏi những việc khác nhau. Không tách một cụm nối bằng "và" khi \
nó là một khái niệm, như "quyền và nghĩa vụ" hay "điều kiện và thủ tục".
- Câu hỏi so sánh các đối tượng: một câu hỏi con cho mỗi đối tượng được so sánh, hỏi \
về chính đối tượng đó. Không thêm câu hỏi con về sự khác nhau.
- Dùng lại từ ngữ của người hỏi, không thêm thông tin hay khía cạnh mới. Riêng các từ \
chỉ lại điều đã nói ("nó", "này", "đó", "trên", "điều này") phải được thay bằng chính \
điều chúng chỉ tới, vì câu hỏi con được tra cứu riêng.
- Giữ số điều, khoản (như "Điều 9") chỉ trong câu hỏi con hỏi về chính điều đó. Không \
chép số điều sang câu hỏi con không hỏi về điều đó.
- Nhiều nhất {MAX_QUESTION_PARTS} câu hỏi con.

Chỉ trả lời bằng JSON: {{"queries": ["câu hỏi con 1", "câu hỏi con 2"]}}

Ví dụ:
Câu hỏi: Điều 9 quy định gì, và ai phê duyệt ngoại lệ?
{{"queries": ["Điều 9 quy định gì?", "Ai phê duyệt ngoại lệ?"]}}

Câu hỏi: Quyền và nghĩa vụ của người dùng là gì?
{{"queries": ["Quyền và nghĩa vụ của người dùng là gì?"]}}

Câu hỏi: Mật khẩu phải dài bao nhiêu ký tự và bao lâu thì phải đổi?
{{"queries": ["Mật khẩu phải dài bao nhiêu ký tự?", "Bao lâu thì phải đổi mật khẩu?"]}}

Câu hỏi: Mã hóa đầu cuối là gì? Vì sao nên dùng nó?
{{"queries": ["Mã hóa đầu cuối là gì?", "Vì sao nên dùng mã hóa đầu cuối?"]}}

Câu hỏi: So sánh sao lưu toàn phần, sao lưu gia tăng và sao lưu khác biệt.
{{"queries": ["Sao lưu toàn phần là gì?", "Sao lưu gia tăng là gì?", \
"Sao lưu khác biệt là gì?"]}}
"""


def question_splitter(llm: Llm, *, max_output_tokens: int) -> QueryRewriter:
    """Return the rewriter splitting a question into the parts searched apart.

    Args:
        llm: The model splitting it; the one writing answers.
        max_output_tokens: The longest reply, in the model's tokens: the answers'
            limit, since a reasoning model's thinking counts against it.

    Returns:
        The rewriter, to be registered with the engine as `SPLIT_QUESTION`. It keeps
        at most `MAX_QUESTION_PARTS` parts, splits the same question the same way each
        time, and logs each split: the parts and how long it took.
    """
    return _TimedSplitter(
        LlmQueryRewriter(
            llm=llm,
            system_prompt=SPLIT_QUESTION_PROMPT,
            max_output_tokens=max_output_tokens,
            max_queries=MAX_QUESTION_PARTS,
            temperature=0.0,
        )
    )


class _TimedSplitter:
    """A question splitter logging each split: the parts the model gave, and its time.

    Logged when the model's call ends, so a split the search stopped waiting for
    (`"late"`) still shows how long it really took.
    """

    def __init__(self, splitter: LlmQueryRewriter) -> None:
        self._splitter = splitter

    @property
    def max_queries(self) -> int:
        """The most parts kept from one split."""
        return self._splitter.max_queries

    def rewrite(self, query: str) -> Sequence[str]:
        """Return the parts `query` splits into, logging them and the time.

        Raises:
            RewriteError: The model gave no usable reply; logged with the time.
        """
        started = time.monotonic()
        try:
            parts = self._splitter.rewrite(query)
        except RewriteError:
            logger.warning(
                "the question split failed after %.1f s", time.monotonic() - started
            )
            raise
        # As the model gave them: the engine then strips them, drops repeats and keeps
        # the first MAX_QUESTION_PARTS; questions are safe to log (decided 2026-12-21)
        logger.info(
            "the question split into %d parts in %.1f s: %r",
            len(parts),
            time.monotonic() - started,
            list(parts),
        )
        return parts
