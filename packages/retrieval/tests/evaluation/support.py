"""Builders for scorecards written by hand, shared by the scorecard and comparison tests.

Rows are built directly, without an evaluator, so each test says exactly where its
answers rank. Invented text only: the real question sets are restricted and never
appear in tests.
"""

import uuid
from collections.abc import Sequence

from salemdex_retrieval.engine.results import AsAsked, Found
from salemdex_retrieval.engine.stages import scan
from salemdex_retrieval.engine.statements import search
from salemdex_retrieval.evaluation.judges.protocol import Grade, Judgment
from salemdex_retrieval.evaluation.questions import KeyPoint, Question, Quote
from salemdex_retrieval.evaluation.runs import ReturnedPassage
from salemdex_retrieval.evaluation.scorecard import (
    RankedPassage,
    Scorecard,
    ScoredQuestion,
)
from salemdex_retrieval.filters import Everything

STATEMENT = search("chunks").retrieve(scan("body", depth=10)).take()
JUDGED_DEPTH = 10

# One letter per returned chunk, best first: A answered, R related, U unrelated
type Grades = str

# One letter per chunk of a window, in window order: the ranked chunk upper case and
# its neighbours lower case, so "uAr" is an answered chunk between two neighbours
type WindowGrades = str

GRADE_OF_LETTER: dict[str, Grade] = {"A": "answered", "R": "related", "U": "unrelated"}


def question_of(
    question_id: str, *, key_point_count: int = 1, tags: tuple[str, ...] = ()
) -> Question:
    """Return a question with `key_point_count` key points; none is unanswerable."""
    return Question(
        id=question_id,
        text="Can staff work from home?",
        tags=tags,
        key_points=tuple(
            KeyPoint(quotes=(Quote(text=f"key point {n}", where=Everything()),))
            for n in range(key_point_count)
        ),
    )


def scored(
    question_id: str,
    grades: Grades,
    *,
    answerable: bool = True,
    tags: tuple[str, ...] = (),
) -> ScoredQuestion:
    """Return a row for a one-key-point question whose chunks carry `grades`."""
    return ScoredQuestion(
        question=question_of(
            question_id, key_point_count=1 if answerable else 0, tags=tags
        ),
        passages=tuple(
            ranked(
                question_id,
                grade=GRADE_OF_LETTER[letter],
                key_points=(0,) if letter == "A" else (),
                rank=rank,
            )
            for rank, letter in enumerate(grades, start=1)
        ),
    )


def ranked(
    question_id: str, *, grade: Grade, key_points: tuple[int, ...], rank: int
) -> RankedPassage:
    """Return a passage at `rank` with no neighbours, judged with `grade`."""
    judgment = judged(question_id, grade=grade, key_points=key_points)
    return passage_of((judgment,), ranked_chunk_id=judgment.chunk_id, rank=rank)


def windowed(
    question_id: str, *windows: WindowGrades, key_point_count: int = 1
) -> ScoredQuestion:
    """Return a row whose passages, best first, have windows graded `windows`.

    Answered chunks, neighbours included, supply key point 0.
    """
    return ScoredQuestion(
        question=question_of(question_id, key_point_count=key_point_count),
        passages=tuple(
            window_of(question_id, window, rank=rank)
            for rank, window in enumerate(windows, start=1)
        ),
    )


def window_of(question_id: str, window: WindowGrades, *, rank: int) -> RankedPassage:
    """Return a passage at `rank` whose window chunks are graded `window`."""
    [ranked_at] = [i for i, letter in enumerate(window) if letter.isupper()]
    judgments = tuple(
        judged(
            question_id,
            grade=GRADE_OF_LETTER[letter.upper()],
            key_points=(0,) if letter.upper() == "A" else (),
        )
        for letter in window
    )
    return passage_of(
        judgments, ranked_chunk_id=judgments[ranked_at].chunk_id, rank=rank
    )


def judged(
    question_id: str,
    *,
    grade: Grade,
    key_points: tuple[int, ...] = (),
    chunk_id: uuid.UUID | None = None,
) -> Judgment:
    """Return the quote judge's `grade` of a chunk, a new one unless `chunk_id`."""
    return Judgment(
        question_id=question_id,
        chunk_id=chunk_id or uuid.uuid4(),
        grade=grade,
        key_points=key_points,
        judge="quote",
    )


def passage_of(
    window_judgments: Sequence[Judgment], *, ranked_chunk_id: uuid.UUID, rank: int
) -> RankedPassage:
    """Return a passage at `rank` whose window is the chunks judged, in that order."""
    return RankedPassage(
        returned=ReturnedPassage(
            chunk_id=ranked_chunk_id,
            window_chunk_ids=tuple(judgment.chunk_id for judgment in window_judgments),
            trail=(Found(scan="body", query=AsAsked(), rank=rank, score=0.5),),
        ),
        window_judgments=tuple(window_judgments),
    )


def scorecard_of(
    *questions: ScoredQuestion, left_out: tuple[Question, ...] = ()
) -> Scorecard:
    """Return a card of these rows, judged to `JUDGED_DEPTH`."""
    return Scorecard(
        statement=STATEMENT,
        questions=questions,
        questions_left_out=left_out,
        judged_depth=JUDGED_DEPTH,
    )
