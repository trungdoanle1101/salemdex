"""The interface of a judge, and the judgments it gives."""

import uuid
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, Protocol

from salemdex_retrieval.checks import check_positive_int, to_stripped_str
from salemdex_retrieval.chunks import Chunk
from salemdex_retrieval.evaluation.questions import Question

# How relevant a chunk is to a question. "evidence" supplies at least one key point, not
# necessarily all: whether a question is complete is read across passages. "related" is
# on topic without being evidence: only a judge that reads for meaning (an LLM) gives
# it; the quote judge never does.
type Grade = Literal["unrelated", "related", "evidence"]


@dataclass(frozen=True, kw_only=True)
class Judgment:
    """What a judge says of one chunk for one question.

    It holds ids and a grade, never text, so it's safe to log.

    Attributes:
        question_id: The question's id.
        chunk_id: The chunk's id.
        grade: How relevant the chunk is to the question.
        key_points: The positions of the question's key points that the chunk supplies.
            Only an "evidence" judgment can have any. It may have none if the judge
            can't tell which.
        judge: The name of the judge. Grades from different judges can't be compared.

    Example:
        Judgment(
            question_id="q-01",
            chunk_id=chunk.id,
            grade="evidence",
            key_points=(0, 1),
            judge="quote",
        )
    """

    question_id: str
    chunk_id: uuid.UUID
    grade: Grade
    key_points: tuple[int, ...]
    judge: str

    def __post_init__(self) -> None:
        """Check the judgment, and strip the spaces at the ends of the names.

        Raises:
            TypeError: A key point isn't an `int`, or the question id or the judge isn't
                a `str`.
            ValueError: A key point is negative or repeated, a grade other than
                "evidence" has key points, or the question id or the judge is empty.
        """
        seen: set[int] = set()
        for key_point in self.key_points:
            if type(key_point) is not int:
                raise TypeError(f"key points must be integers, got {self.key_points!r}")
            if key_point < 0:
                raise ValueError(
                    f"key points must be non-negative integers, got {self.key_points!r}"
                )
            if key_point in seen:
                raise ValueError(f"duplicate key point: {key_point}")
            seen.add(key_point)

        if self.grade != "evidence" and self.key_points:
            raise ValueError(
                "only a judgment of grade 'evidence' may contain key points"
            )

        # The dataclass is frozen; this is the one place its fields are set
        object.__setattr__(
            self, "question_id", to_stripped_str(self.question_id, name="question_id")
        )
        object.__setattr__(self, "judge", to_stripped_str(self.judge, name="judge"))


@dataclass(frozen=True, kw_only=True)
class Assessment:
    """All the judgments one judge gave for a set of runs.

    Attributes:
        judge: The judge's name.
        judgments: The judgments, by question id and chunk id.
        judged_depth: How many of the top passages were judged for each question.

    Example:
        assessment = evaluator.judge_top_chunks(runs, depth=10, judge=QuoteJudge())
        judgment = assessment.judgment_of("kt-07", chunk_id)
    """

    judge: str
    judgments: Mapping[tuple[str, uuid.UUID], Judgment]
    judged_depth: int

    def __post_init__(self) -> None:
        """Check the assessment, and strip the spaces at the ends of the judge's name.

        Raises:
            TypeError: The judge's name isn't a `str`.
            ValueError: The judge's name is empty, the depth isn't a positive `int`, or
                a judgment is from another judge or stored under the wrong ids.
        """
        # The dataclass is frozen; this is the one place its judge is set
        object.__setattr__(self, "judge", to_stripped_str(self.judge, name="judge"))
        check_positive_int(self.judged_depth, name="judged_depth")

        for key, judgment in self.judgments.items():
            if judgment.judge != self.judge:
                raise ValueError(
                    f"question {judgment.question_id!r}, chunk {judgment.chunk_id}: "
                    f"judged by {judgment.judge!r}, in an assessment by {self.judge!r}"
                )
            if key != (judgment.question_id, judgment.chunk_id):
                raise ValueError(
                    f"the judgment of question {judgment.question_id!r}, chunk "
                    f"{judgment.chunk_id} is filed under {key!r}"
                )

    def judgment_of(self, question_id: str, chunk_id: uuid.UUID) -> Judgment | None:
        """Return the judgment of a chunk for a question.

        None doesn't mean "unrelated". It means the chunk wasn't judged.

        Args:
            question_id: The question's id.
            chunk_id: The chunk's id.

        Returns:
            The judgment, or None if there is none.
        """
        return self.judgments.get((question_id, chunk_id))


class Judge(Protocol):
    """Grades chunks by how well they help to answer a question."""

    @property
    def name(self) -> str:
        """The judge's name, e.g. "quote". It's on every judgment it gives."""
        ...

    def judge(self, question: Question, chunks: Iterable[Chunk]) -> Sequence[Judgment]:
        """Judge every chunk for a question.

        A chunk that doesn't help must still get a judgment, "unrelated".

        Args:
            question: The question.
            chunks: The chunks to judge.

        Returns:
            One judgment per chunk, in the same order.
        """
        ...
