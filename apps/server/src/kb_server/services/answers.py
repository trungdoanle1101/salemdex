import logging
import re
import time
import unicodedata
import uuid
from collections.abc import Sequence
from typing import Literal, assert_never

from kb_server.domain.answers import Answer
from kb_server.domain.credentials import Principal
from kb_server.domain.errors import AnswerUnavailable
from kb_server.domain.search import Passage
from kb_server.search.standalone import standalone_question
from kb_server.services.guardrails import is_offensive, unsupported_numbers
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

# Shown in place of an answer the judge finds offensive
OFFENSIVE_ANSWER = (
    "Không thể hiển thị câu trả lời vì có lời lẽ không phù hợp. Hãy thử hỏi lại theo "
    "cách khác."
)

# Search ranks by shared words, so the passages can include sections whose names
# overlap the one asked about but which cover something else; the headings line tells
# them apart, and the model is told to read it before using a passage
SYSTEM_PROMPT = """\
Bạn là trợ lý trả lời câu hỏi về các văn bản quy định nội bộ.
- Chỉ trả lời dựa trên các đoạn trích được cung cấp, không dùng kiến thức bên ngoài.
- Dòng đầu của mỗi đoạn trích là nguồn của nó: tên văn bản, rồi chương, mục, điều \
chứa đoạn đó. Hãy đọc nguồn trước khi dùng một đoạn trích.
- Các mục có tên gần giống nhau có thể nói về những việc khác nhau, ví dụ "Quản lý \
tài khoản" và "Quản lý tài khoản đặc quyền". Chỉ trả lời theo mục có tên khớp nhất \
với điều câu hỏi hỏi tới; không dùng các đoạn thuộc mục khác, dù có chung nhiều từ \
với câu hỏi.
- Nếu có đoạn trích thuộc một mục có tên gần giống nhưng khác, chỉ thêm một câu ở \
cuối nêu tên mục đó và gợi ý người hỏi hỏi riêng nếu họ muốn hỏi về mục đó.
- Nêu rõ câu trả lời lấy từ điều, mục nào.
- Ghi nguồn sau mỗi ý bằng số của đoạn trích trong ngoặc vuông, ví dụ [1] hoặc [2][3]. \
Chỉ ghi số của những đoạn trích bạn thực sự dùng.
- Không tự liệt kê danh sách nguồn ở cuối câu trả lời: hệ thống tự thêm danh sách \
các đoạn trích bạn đã ghi số.
- Nếu các đoạn trích không trả lời được câu hỏi, hãy nói rõ là tài liệu không có \
thông tin này, đừng suy đoán.
- Trả lời ngắn gọn, bằng ngôn ngữ của câu hỏi."""

# Predictable wording for facts from regulations, with a little room so a small model
# doesn't loop
TEMPERATURE = 0.2

# A citation as the prompt asks for it: one passage's number in square brackets ("[2]"),
# with the spaces before it, so a citation removed takes them along
_CITATION = re.compile(r"(?P<space>[ \t]*)\[(?P<number>\d+)\]")

# A question is quoted only when the whole of it asks for articles and nothing more.
# A phrase matched anywhere ("nội dung") also quoted questions asking one point in the
# article, or something besides ("Điều 9 có nói về X không? Nếu có, nội dung là gì?"),
# which then went unanswered. A wording these miss is written by the model, as any
# other question, so a miss costs far less than a wrong quote: add wordings the logs
# show, and leave anything in doubt to the model. A summary is no pattern, so it's
# written too. Matched against the question normalized by `_normalized`.

# One article or several: "điều 9", "điều 9 và điều 10", "điều 9, điều 10"
_ARTICLES = r"điều ?\d+(?:(?:, | và )điều ?\d+)*"

# The document they're in, named after them: by a word a document's name starts with,
# so a narrowing ("điều 9 đối với nhà thầu", "điều 9 trong trường hợp …") isn't one
_DOCUMENT_KINDS = (
    "quy định",
    "quy chế",
    "quy trình",
    "quyết định",
    "nội quy",
    "điều lệ",
    "luật",
    "nghị định",
    "thông tư",
    "văn bản",
    "chính sách",
    "hướng dẫn",
    "tiêu chuẩn",
    "sổ tay",
)
_DOCUMENT = (
    r"(?:(?: của| trong| tại| thuộc)? (?:"
    + "|".join(_DOCUMENT_KINDS)
    + r")[^?.!,;:]*?)?"
)

# Words a question may end with that ask nothing more
_ENDING_PARTICLE = r"(?: (?:vậy|ạ|thế|nhỉ|nhé))?"

# Words for all of an article's text: "toàn văn", "nội dung đầy đủ"
_WHOLE_TEXT = r"(?:toàn văn|nguyên văn|toàn bộ|đầy đủ|nội dung)"

# Who a request is for, at its end: "cho tôi", "giúp mình"
_FOR_THE_ASKER = r"(?: (?:cho|giúp) (?:chúng )?(?:tôi|mình|em))?"

# The request first: "liệt kê điều 9", "trích toàn văn điều 9 cho tôi", "cho biết nội
# dung của điều 9 quy chế x"
_ASKING_FIRST = re.compile(
    r"(?:(?:cho (?:tôi |mình )?biết|hãy|xem) )?"
    rf"(?:liệt kê|trích|trích dẫn|{_WHOLE_TEXT})(?: {_WHOLE_TEXT})*(?: của)? "
    + _ARTICLES
    + _DOCUMENT
    + _FOR_THE_ASKER
    + _ENDING_PARTICLE
)

# The articles first: "điều 9 có nội dung gì", "điều 9 của quy chế x quy định gì"
_ASKING_LAST = re.compile(
    _ARTICLES + _DOCUMENT + r" (?:có (?:những )?nội dung (?:là )?gì|nội dung là gì"
    r"|quy định (?:về )?(?:những )?gì|(?:bao )?gồm những (?:nội dung )?gì|nói gì|có gì)"
    + _ENDING_PARTICLE
)

# The kinds of question answered in different ways. One answered as another is needs no
# name of its own: a summary is written as any other answer, so it's "general"
type Route = Literal["whole_article", "general"]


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
        judge: Llm,
        max_output_tokens: int,
    ) -> None:
        """Build the service.

        Args:
            search: Finds the passages, showing each asker only what they may read;
                its statement for answers sets how many ranked passages an answer is
                written from (`KB_ANSWER_PASSAGES`).
            llm: Writes the answer from them.
            judge: Checks a written answer for offensive wording; it may be the same
                model.
            max_output_tokens: The longest answer, in the model's tokens
                (`KB_CHAT_MAX_OUTPUT_TOKENS`).
        """
        self._search = search
        self._llm = llm
        self._judge = judge
        self._max_output_tokens = max_output_tokens

    def answer(
        self,
        principal: Principal,
        question: str,
        *,
        earlier_questions: Sequence[str] = (),
    ) -> Answer:
        """Return an answer to `question` from the passages `principal` may read.

        A follow-up is first reworded to stand alone, and everything below works on
        that question: every answer is written from passages found again now, never
        from an earlier answer, which may be wrong or hold what the asker may no longer
        read.

        The question is split into the parts it asks, each read on its own. A part
        naming an article the asker may read is answered from the whole article, and
        nothing is ranked: the reranker barely reads a number, so it could drop the
        very article asked for. When the question asks for an article's whole
        content, not a summary or one point in it, every part was answered by named
        articles, and one document holds them, they're quoted, with no model call:
        the article then reads the same however the question is worded, can't be
        misquoted, and is never cut off at the output limit. A question naming an
        article and asking something more is written from both. An article several documents hold is written by the model
        from each, every passage's source line naming its document, since nothing
        yet tells which document is meant. Any other question is answered from the
        best `KB_ANSWER_PASSAGES` passages search finds.

        Args:
            principal: Who asks; the answer draws only on documents they may read.
            question: What they ask.
            earlier_questions: What they asked before it in the same conversation,
                oldest first; empty for a first question.

        Returns:
            The answer and only the passages it cites, so a source is listed only
            when the answer uses it, and an answer citing nothing (a decline, as a
            rule) lists none. Its citations are renumbered in the order they first
            appear, so `[n]` is the n-th of the passages. When nothing is found, a
            fixed answer saying so, with no passages, and no model call. A written
            answer found offensive is replaced by a fixed one.

        Raises:
            InvalidRequest: The search refuses the request.
            AnswerUnavailable: The model gave no usable reply.
        """
        started = time.monotonic()
        question = standalone_question(
            question,
            earlier_questions=earlier_questions,
            llm=self._llm,
            max_output_tokens=self._max_output_tokens,
        )
        route = choose_route(question)
        found = self._search.find_answer_passages(principal, question)
        passages = _in_reading_order(found.passages)
        if not passages:
            return Answer(text=NOTHING_FOUND, passages=(), was_cut_off=False)

        match route:
            case "whole_article" if found.are_named_articles and _from_one_document(
                passages
            ):
                answer = _quote(passages)
            # Without one article to quote, it's answered as any other question
            case "whole_article" | "general":
                answer = self._checked(
                    self._write_answer(question, passages), question=question
                )
            case _:
                assert_never(route)

        logger.info(
            "answered on route %s from %s: %d passages, %d cited, in %.1f s",
            route,
            "named articles" if found.are_named_articles else "ranked search, or both",
            len(passages),
            len(answer.passages),
            time.monotonic() - started,
        )
        return answer

    def _write_answer(self, question: str, passages: Sequence[Passage]) -> Answer:
        """Return the answer the model writes to `question` from `passages`.

        Only the passages the reply cites are kept, with its citations renumbered to
        match (see `_keep_cited`). A reply the model stopped at its output limit is
        kept, marked `was_cut_off`.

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
        # Before the reply is checked: an empty one can take just as long
        logger.info("the answering model replied in %.1f s", response.seconds)
        text = response.text.strip()
        if not text:
            raise AnswerUnavailable("the answering model replied with nothing")
        if response.reached_output_limit:
            logger.warning(
                "answer cut off at the output limit (%d tokens, %d passages)",
                self._max_output_tokens,
                len(passages),
            )
        text, cited = _keep_cited(text, passages)
        return Answer(
            text=text,
            passages=tuple(cited),
            was_cut_off=response.reached_output_limit,
        )

    def _checked(self, answer: Answer, *, question: str) -> Answer:
        """Return a written answer once checked, or `OFFENSIVE_ANSWER` in its place.

        Numbers its sources don't hold are only logged, to learn how often they're
        real mistakes before acting on them.
        """
        sources = [question]
        for passage in answer.passages:
            sources += [source_line(passage), passage.text]
        # Safe to log: these are the numbers no document text given here holds
        if numbers := unsupported_numbers(answer.text, sources=sources):
            logger.warning("numbers in the answer but not its sources: %s", numbers)

        if is_offensive(
            answer.text, judge=self._judge, max_output_tokens=self._max_output_tokens
        ):
            return Answer(text=OFFENSIVE_ANSWER, passages=(), was_cut_off=False)
        return answer


def choose_route(question: str) -> Route:
    """Return the kind of question `question` is, read from its words alone.

    It only names the kind: `AnswerService.answer` decides how each is answered, and
    what to do when the article isn't found. A wrong route gives a worse answer, never
    one from documents the asker may not read.

    Args:
        question: What was asked.

    Returns:
        `"whole_article"` when the whole question asks for articles' content and
        nothing more ("Điều 9 có nội dung gì?", "Liệt kê Điều 9"); `"general"` for
        anything else, a summary or one point in an article included.
    """
    return "whole_article" if _asks_for_whole_article(question) else "general"


def source_line(passage: Passage) -> str:
    """Return where `passage` comes from: its document's title, then its headings.

    Example:
        "Quy chế nhân sự › Chương II › Điều 12. Nghỉ phép năm"
    """
    return " › ".join((passage.document.title, *passage.headings))


def _from_one_document(passages: Sequence[Passage]) -> bool:
    """Return whether all `passages`, of which there is at least one, come from one
    document."""
    document_id = passages[0].document.id
    return all(passage.document.id == document_id for passage in passages)


def _in_reading_order(passages: Sequence[Passage]) -> list[Passage]:
    """Return `passages` as a document reads: each document's passages by position.

    Documents come in the order of their best passage, since `passages` come best
    first and a model reads the start of its context best.
    """
    # Validity serves one version of each document, so its id names one sequence
    document_ranks: dict[uuid.UUID, int] = {}
    for passage in passages:
        document_ranks.setdefault(passage.document.id, len(document_ranks))
    return sorted(
        passages,
        key=lambda passage: (document_ranks[passage.document.id], passage.position),
    )


def _asks_for_whole_article(question: str) -> bool:
    """Return whether the whole of `question` asks for articles' content, nothing more."""
    text = _normalized(question)
    return bool(_ASKING_FIRST.fullmatch(text) or _ASKING_LAST.fullmatch(text))


def _normalized(question: str) -> str:
    """Return `question` composed, lower-cased, its spaces collapsed, without the mark
    it ends with."""
    # NFC first: a front end may send Vietnamese decomposed (NFD), which looks the
    # same as the patterns but doesn't match them
    text = " ".join(unicodedata.normalize("NFC", question).casefold().split())
    return text.rstrip(" ?.!")


def _quote(passages: Sequence[Passage]) -> Answer:
    """Return `passages` as the answer, word for word, each cited by its number."""
    # A blank line between passages: Markdown joins lines split by a single newline
    text = "\n\n".join(
        f"{passage.text} [{number}]" for number, passage in enumerate(passages, start=1)
    )
    return Answer(text=text, passages=tuple(passages), was_cut_off=False)


def _prompt(question: str, passages: Sequence[Passage]) -> str:
    """Return the message asking `question` over `passages`, numbered from 1."""
    excerpts = "\n\n".join(
        f"[{number}] {source_line(passage)}\n{passage.text}"
        for number, passage in enumerate(passages, start=1)
    )
    return f"Các đoạn trích:\n\n{excerpts}\n\nCâu hỏi: {question}"


def _keep_cited(text: str, passages: Sequence[Passage]) -> tuple[str, list[Passage]]:
    """Return `text` citing only the passages it cites, renumbered, and those passages.

    `text` cites `passages` as `[n]`, numbered from 1 as the prompt gave them. The
    passages come back in the order the text first cites them, and each citation is
    renumbered to its passage's place among them, so a reader sees no gaps. A number
    naming no passage points at nothing, so it's removed, with the spaces before it.

    Example:
        >>> _keep_cited("A [3], B [5][3] [9].", [p1, p2, p3, p4, p5])
        ("A [1], B [2][1].", [p3, p5])
    """
    cited: list[Passage] = []
    new_numbers: dict[int, int] = {}

    def renumber(citation: re.Match[str]) -> str:
        number = int(citation["number"])
        if not 1 <= number <= len(passages):
            return ""
        if number not in new_numbers:
            cited.append(passages[number - 1])
            new_numbers[number] = len(cited)
        return f"{citation['space']}[{new_numbers[number]}]"

    return _CITATION.sub(renumber, text), cited
