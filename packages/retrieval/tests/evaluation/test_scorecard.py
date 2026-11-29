from collections.abc import Callable
from typing import get_args

import pytest

from salemdex_retrieval.evaluation.runs import ReturnedPassage
from salemdex_retrieval.evaluation.scorecard import (
    GradedUnit,
    RankedPassage,
    Scorecard,
    ScoredQuestion,
)
from tests.evaluation.support import (
    JUDGED_DEPTH,
    judged,
    passage_of,
    question_of,
    ranked,
    scorecard_of,
    scored,
    windowed,
)

# Invented text only: the real question sets are restricted and never appear in tests


def covering(
    question_id: str, *supplied: tuple[int, ...] | None, key_point_count: int
) -> ScoredQuestion:
    """Return a row whose chunks, best first, supply these key points.

    Each entry is one chunk: the key points it answers, or None for an unrelated
    chunk. An empty tuple is an answered chunk that names no key point.
    """
    return ScoredQuestion(
        question=question_of(question_id, key_point_count=key_point_count),
        passages=tuple(
            ranked(
                question_id,
                grade="unrelated" if key_points is None else "answered",
                key_points=key_points or (),
                rank=rank,
            )
            for rank, key_points in enumerate(supplied, start=1)
        ),
    )


# q1 answered at rank 2, q2 at rank 8, q3 not in the judged depth
EXAMPLE = scorecard_of(
    scored("q1", "UAUUAUUUUU"),
    scored("q2", "UUUUUUUAUU"),
    scored("q3", "UUUUUUUUUU"),
)

GRADED_UNITS: list[GradedUnit] = list(get_args(GradedUnit.__value__))

# Every metric that takes a cut-off checks it, and its subset, the same way, whatever
# it grades
type CutOffMetric = Callable[..., object]
CUT_OFF_METRICS: list[CutOffMetric] = [
    Scorecard.hit_rate_at,
    Scorecard.mean_reciprocal_rank_at,
    Scorecard.all_key_points_rate_at,
    Scorecard.questions_missed_at,
    Scorecard.first_answered_ranks_within,
]


def test_a_questions_rank_is_that_of_its_first_answered_chunk_counted_from_one() -> (
    None
):
    assert scored("q1", "UAUA").first_answered_rank(graded_unit="chunk") == 2


def test_a_question_with_no_answered_chunk_has_no_rank() -> None:
    assert scored("q1", "UUU").first_answered_rank(graded_unit="chunk") is None


def test_a_related_chunk_doesnt_answer() -> None:
    assert scored("q1", "RRA").first_answered_rank(graded_unit="chunk") == 3


def test_a_rank_within_k_is_the_first_answered_rank_when_its_in_the_top_k() -> None:
    row = scored("q1", "UUA")

    assert row.first_answered_rank_within(3, graded_unit="chunk") == 3
    assert row.first_answered_rank_within(5, graded_unit="chunk") == 3


def test_a_rank_below_k_counts_as_no_rank_within_k() -> None:
    assert (
        scored("q1", "UUA").first_answered_rank_within(2, graded_unit="chunk") is None
    )


def test_a_question_with_no_answered_chunk_has_no_rank_within_any_k() -> None:
    assert (
        scored("q1", "UUU").first_answered_rank_within(3, graded_unit="chunk") is None
    )


def test_the_hit_rate_is_the_share_of_questions_answered_within_k() -> None:
    assert EXAMPLE.hit_rate_at(5, graded_unit="chunk") == pytest.approx(1 / 3)
    assert EXAMPLE.hit_rate_at(10, graded_unit="chunk") == pytest.approx(2 / 3)


def test_the_hit_rate_leaves_unanswerable_questions_out() -> None:
    card = scorecard_of(scored("q1", "AU"), scored("q4", "UU", answerable=False))

    assert card.hit_rate_at(1, graded_unit="chunk") == 1.0


def test_the_mean_reciprocal_rank_averages_one_over_each_questions_rank() -> None:
    assert EXAMPLE.mean_reciprocal_rank_at(10, graded_unit="chunk") == pytest.approx(
        (1 / 2 + 1 / 8) / 3
    )


def test_the_mean_reciprocal_rank_counts_a_rank_below_k_as_zero() -> None:
    assert EXAMPLE.mean_reciprocal_rank_at(5, graded_unit="chunk") == pytest.approx(
        (1 / 2) / 3
    )


def test_the_mean_reciprocal_rank_leaves_unanswerable_questions_out() -> None:
    card = scorecard_of(scored("q1", "UA"), scored("q4", "UU", answerable=False))

    assert card.mean_reciprocal_rank_at(2, graded_unit="chunk") == pytest.approx(1 / 2)


@pytest.mark.parametrize("graded_unit", GRADED_UNITS)
@pytest.mark.parametrize("metric", CUT_OFF_METRICS)
def test_a_metric_refuses_a_cut_off_past_the_judged_depth(
    metric: CutOffMetric,
    graded_unit: GradedUnit,
) -> None:
    with pytest.raises(ValueError, match=str(JUDGED_DEPTH)):
        metric(EXAMPLE, JUDGED_DEPTH + 1, graded_unit=graded_unit)


@pytest.mark.parametrize("graded_unit", GRADED_UNITS)
@pytest.mark.parametrize("metric", CUT_OFF_METRICS)
def test_a_metric_accepts_a_cut_off_at_the_judged_depth(
    metric: CutOffMetric,
    graded_unit: GradedUnit,
) -> None:
    metric(EXAMPLE, JUDGED_DEPTH, graded_unit=graded_unit)


@pytest.mark.parametrize("graded_unit", GRADED_UNITS)
@pytest.mark.parametrize("metric", CUT_OFF_METRICS)
@pytest.mark.parametrize("k", [0, -1, True])
def test_a_metric_refuses_a_cut_off_that_isnt_a_positive_int(
    metric: CutOffMetric, graded_unit: GradedUnit, k: int
) -> None:
    with pytest.raises(ValueError, match="k must be a positive integer"):
        metric(EXAMPLE, k, graded_unit=graded_unit)


@pytest.mark.parametrize("graded_unit", GRADED_UNITS)
@pytest.mark.parametrize("metric", CUT_OFF_METRICS)
def test_a_metric_refuses_a_card_with_only_unanswerable_questions(
    metric: CutOffMetric,
    graded_unit: GradedUnit,
) -> None:
    card = scorecard_of(scored("q4", "UU", answerable=False))

    with pytest.raises(ValueError, match="no answerable questions"):
        metric(card, 1, graded_unit=graded_unit)


@pytest.mark.parametrize("graded_unit", GRADED_UNITS)
@pytest.mark.parametrize("metric", CUT_OFF_METRICS)
def test_a_metric_refuses_a_card_with_no_questions(
    metric: CutOffMetric,
    graded_unit: GradedUnit,
) -> None:
    with pytest.raises(ValueError, match="no answerable questions"):
        metric(scorecard_of(), 1, graded_unit=graded_unit)


# All key points: every key point supplied within k, by one chunk or several


def test_the_all_key_points_rank_is_where_the_chunks_first_cover_every_key_point() -> (
    None
):
    row = covering("q1", (0,), None, (0,), (1,), key_point_count=2)

    assert row.all_key_points_rank(graded_unit="chunk") == 4


def test_one_chunk_supplying_every_key_point_covers_them_at_its_rank() -> None:
    assert (
        covering("q1", None, (0, 1), key_point_count=2).all_key_points_rank(
            graded_unit="chunk"
        )
        == 2
    )


def test_a_question_whose_key_points_are_never_all_supplied_has_no_rank() -> None:
    row = covering("q1", (0,), (0,), None, key_point_count=2)

    assert row.all_key_points_rank(graded_unit="chunk") is None


def test_with_one_key_point_the_all_key_points_rank_is_the_first_answered_rank() -> (
    None
):
    row = scored("q1", "URA")

    assert (
        row.all_key_points_rank(graded_unit="chunk")
        == row.first_answered_rank(graded_unit="chunk")
        == 3
    )


def test_the_all_key_points_rate_counts_a_question_once_its_last_key_point_is_in() -> (
    None
):
    # key point 0 at rank 2, key point 1 at rank 7
    card = scorecard_of(
        covering("q1", None, (0,), None, None, None, None, (1,), key_point_count=2)
    )

    assert card.all_key_points_rate_at(5, graded_unit="chunk") == 0.0
    assert card.all_key_points_rate_at(7, graded_unit="chunk") == 1.0


@pytest.mark.parametrize("k", range(1, JUDGED_DEPTH + 1))
def test_with_one_key_point_per_question_the_all_key_points_rate_is_the_hit_rate(
    k: int,
) -> None:
    assert EXAMPLE.all_key_points_rate_at(
        k, graded_unit="chunk"
    ) == EXAMPLE.hit_rate_at(k, graded_unit="chunk")


@pytest.mark.parametrize("k", range(1, JUDGED_DEPTH + 1))
def test_the_all_key_points_rate_is_never_above_the_hit_rate(k: int) -> None:
    card = scorecard_of(
        covering("q1", None, (0,), None, None, None, None, (1,), key_point_count=2),
        covering("q2", None, None, (1, 0), key_point_count=2),
        scored("q3", "UUUUA"),
    )

    assert card.all_key_points_rate_at(k, graded_unit="chunk") <= card.hit_rate_at(
        k, graded_unit="chunk"
    )


def test_the_all_key_points_rate_leaves_unanswerable_questions_out() -> None:
    card = scorecard_of(
        covering("q1", (0, 1), key_point_count=2), scored("q4", "UU", answerable=False)
    )

    assert card.all_key_points_rate_at(1, graded_unit="chunk") == 1.0


def test_the_all_key_points_rate_refuses_an_answered_chunk_naming_no_key_point() -> (
    None
):
    # A judge that can't say which key point a chunk supplies (an LLM's): counting it
    # as supplying none would score the question too low
    card = scorecard_of(covering("q1", (), (0,), key_point_count=1))

    with pytest.raises(ValueError, match="key point"):
        card.all_key_points_rate_at(2, graded_unit="chunk")


def test_the_all_key_points_rate_refuses_an_unnamed_key_point_below_k_too() -> None:
    # Naming key points is the judge's way, so the rate is readable at every k or none
    card = scorecard_of(covering("q1", (0,), (), key_point_count=1))

    with pytest.raises(ValueError, match="key point"):
        card.all_key_points_rate_at(1, graded_unit="chunk")


def test_an_unanswerable_question_doesnt_need_its_answered_chunks_to_name_key_points() -> (
    None
):
    # An LLM judge may grade a chunk answered for a question with no key points
    card = scorecard_of(
        covering("q1", (0,), key_point_count=1), covering("q4", (), key_point_count=0)
    )

    assert card.all_key_points_rate_at(1, graded_unit="chunk") == 1.0


# Questions missed: the rows to look into


def test_the_questions_missed_are_the_answerable_ones_not_answered_within_k() -> None:
    assert [
        row.question.id for row in EXAMPLE.questions_missed_at(5, graded_unit="chunk")
    ] == ["q2", "q3"]
    assert [
        row.question.id for row in EXAMPLE.questions_missed_at(10, graded_unit="chunk")
    ] == ["q3"]


def test_the_questions_missed_are_the_cards_rows_with_their_chunks() -> None:
    (missed,) = EXAMPLE.questions_missed_at(10, graded_unit="chunk")

    assert missed is EXAMPLE.questions[2]


def test_the_questions_missed_leave_unanswerable_questions_out() -> None:
    card = scorecard_of(scored("q1", "UU"), scored("q4", "UU", answerable=False))

    assert [
        row.question.id for row in card.questions_missed_at(2, graded_unit="chunk")
    ] == ["q1"]


@pytest.mark.parametrize("k", range(1, JUDGED_DEPTH + 1))
def test_the_questions_missed_are_the_ones_the_hit_rate_doesnt_count(k: int) -> None:
    answerable = len(EXAMPLE.questions)

    assert len(EXAMPLE.questions_missed_at(k, graded_unit="chunk")) == pytest.approx(
        answerable * (1 - EXAMPLE.hit_rate_at(k, graded_unit="chunk"))
    )


# Ranks within k: each question's rank, by id, for comparing two cards


def test_the_ranks_within_k_give_each_questions_rank_by_its_id() -> None:
    assert EXAMPLE.first_answered_ranks_within(10, graded_unit="chunk") == {
        "q1": 2,
        "q2": 8,
        "q3": None,
    }


def test_the_ranks_within_k_count_a_rank_below_k_as_none() -> None:
    assert EXAMPLE.first_answered_ranks_within(5, graded_unit="chunk") == {
        "q1": 2,
        "q2": None,
        "q3": None,
    }


def test_the_ranks_within_k_leave_unanswerable_questions_out() -> None:
    card = scorecard_of(scored("q1", "A"), scored("q4", "A", answerable=False))

    assert card.first_answered_ranks_within(1, graded_unit="chunk") == {"q1": 1}


# Tags: a card over one kind of question


TAGGED = scorecard_of(
    scored("q1", "A", tags=("paraphrase",)),
    scored("q2", "U", tags=("exact",)),
    scored("q3", "A", tags=("exact", "paraphrase")),
    left_out=(
        question_of("q4", tags=("paraphrase",)),
        question_of("q5", tags=("table",)),
    ),
)


def test_a_card_for_a_tag_keeps_only_the_rows_and_left_out_questions_with_it() -> None:
    paraphrase = TAGGED.for_tag("paraphrase")

    assert [row.question.id for row in paraphrase.questions] == ["q1", "q3"]
    assert [question.id for question in paraphrase.questions_left_out] == ["q4"]


def test_a_card_for_a_tag_keeps_the_statement_and_the_judged_depth() -> None:
    exact = TAGGED.for_tag("exact")

    assert exact.statement == TAGGED.statement
    assert exact.judged_depth == TAGGED.judged_depth


def test_a_card_for_a_tag_scores_only_its_questions() -> None:
    assert TAGGED.for_tag("paraphrase").hit_rate_at(1, graded_unit="chunk") == 1.0
    assert TAGGED.for_tag("exact").hit_rate_at(1, graded_unit="chunk") == pytest.approx(
        1 / 2
    )


def test_a_tag_whose_questions_were_all_left_out_still_gives_a_card() -> None:
    table = TAGGED.for_tag("table")

    assert table.questions == ()
    assert [question.id for question in table.questions_left_out] == ["q5"]


def test_a_card_for_a_tag_refuses_a_tag_no_question_has() -> None:
    with pytest.raises(ValueError, match="'typo'"):
        TAGGED.for_tag("typo")


def test_a_cards_tags_are_sorted_once_each_left_out_questions_included() -> None:
    assert TAGGED.tags == ("exact", "paraphrase", "table")


# Graded units: a passage's whole window, or only its ranked chunk


@pytest.mark.parametrize("k", range(1, JUDGED_DEPTH + 1))
def test_without_windows_both_units_grade_alike(k: int) -> None:
    # A passage with no neighbours is its own window
    card = scorecard_of(
        scored("q1", "UAUUAUUUUU"),
        covering("q2", None, (0,), (1,), key_point_count=2),
    )

    for metric in CUT_OFF_METRICS:
        assert metric(card, k, graded_unit="window") == metric(
            card, k, graded_unit="chunk"
        )


def test_a_neighbour_that_answers_counts_at_its_passages_rank_when_grading_windows() -> (
    None
):
    row = windowed("q1", "uU", "uUa")

    assert row.first_answered_rank(graded_unit="window") == 2
    assert row.first_answered_rank(graded_unit="chunk") is None


def test_a_ranked_chunk_that_answers_counts_for_both_units() -> None:
    row = windowed("q1", "uAu")

    assert row.first_answered_rank(graded_unit="window") == 1
    assert row.first_answered_rank(graded_unit="chunk") == 1


def test_a_related_neighbour_doesnt_answer() -> None:
    assert windowed("q1", "rUr").first_answered_rank(graded_unit="window") is None


def test_key_points_spread_across_a_window_complete_the_question_at_its_rank() -> None:
    # The ranked chunk states the rule, its neighbour the exception
    rule = judged("q1", grade="answered", key_points=(0,))
    exception = judged("q1", grade="answered", key_points=(1,))
    row = ScoredQuestion(
        question=question_of("q1", key_point_count=2),
        passages=(
            passage_of((rule, exception), ranked_chunk_id=rule.chunk_id, rank=1),
        ),
    )

    assert row.all_key_points_rank(graded_unit="window") == 1
    assert row.all_key_points_rank(graded_unit="chunk") is None


def test_an_answer_two_windows_share_is_credited_at_the_first_rank_only() -> None:
    # Passage 1 is an unrelated chunk beside the answer; passage 2 is the answer
    unrelated = judged("q1", grade="unrelated")
    answer = judged("q1", grade="answered", key_points=(0,))
    row = ScoredQuestion(
        question=question_of("q1"),
        passages=(
            passage_of((unrelated, answer), ranked_chunk_id=unrelated.chunk_id, rank=1),
            passage_of((unrelated, answer), ranked_chunk_id=answer.chunk_id, rank=2),
        ),
    )
    card = scorecard_of(row)

    assert card.mean_reciprocal_rank_at(2, graded_unit="window") == 1.0
    assert card.mean_reciprocal_rank_at(2, graded_unit="chunk") == 0.5


def test_the_hit_rate_grades_the_unit_it_is_given() -> None:
    card = scorecard_of(windowed("q1", "Ua"), windowed("q2", "A"))

    assert card.hit_rate_at(1, graded_unit="window") == 1.0
    assert card.hit_rate_at(1, graded_unit="chunk") == pytest.approx(1 / 2)


@pytest.mark.parametrize("graded_unit", GRADED_UNITS)
def test_the_all_key_points_rate_refuses_an_answered_neighbour_naming_no_key_point(
    graded_unit: GradedUnit,
) -> None:
    # Naming key points is the judge's way, whichever unit is graded: a neighbour
    # naming one can't hide the ranked chunk naming none, nor the other way round
    named = judged("q1", grade="answered", key_points=(0,))
    unnamed = judged("q1", grade="answered")
    row = ScoredQuestion(
        question=question_of("q1"),
        passages=(
            passage_of((named, unnamed), ranked_chunk_id=named.chunk_id, rank=1),
        ),
    )

    with pytest.raises(ValueError, match="key point"):
        scorecard_of(row).all_key_points_rate_at(1, graded_unit=graded_unit)


# A ranked passage: its window's judgments, the ranked chunk's among them


def test_a_ranked_passages_judgment_is_its_ranked_chunks() -> None:
    before = judged("q1", grade="unrelated")
    ranked_judgment = judged("q1", grade="answered", key_points=(0,))
    passage = passage_of(
        (before, ranked_judgment), ranked_chunk_id=ranked_judgment.chunk_id, rank=1
    )

    assert passage.judgment is ranked_judgment


def test_a_ranked_passage_refuses_judgments_of_chunks_outside_its_window() -> None:
    judgment = judged("q1", grade="answered", key_points=(0,))
    returned = ReturnedPassage(
        chunk_id=judgment.chunk_id, window_chunk_ids=(judgment.chunk_id,), trail=()
    )
    stray = judged("q1", grade="answered", key_points=(0,))

    with pytest.raises(ValueError, match="window chunks"):
        RankedPassage(returned=returned, window_judgments=(judgment, stray))


def test_a_ranked_passage_refuses_judgments_out_of_window_order() -> None:
    first, second = judged("q1", grade="unrelated"), judged("q1", grade="unrelated")
    returned = ReturnedPassage(
        chunk_id=first.chunk_id,
        window_chunk_ids=(first.chunk_id, second.chunk_id),
        trail=(),
    )

    with pytest.raises(ValueError, match="window order"):
        RankedPassage(returned=returned, window_judgments=(second, first))


def test_a_ranked_passage_refuses_a_window_chunk_left_unjudged() -> None:
    first, second = judged("q1", grade="unrelated"), judged("q1", grade="unrelated")
    returned = ReturnedPassage(
        chunk_id=first.chunk_id,
        window_chunk_ids=(first.chunk_id, second.chunk_id),
        trail=(),
    )

    with pytest.raises(ValueError, match="one each"):
        RankedPassage(returned=returned, window_judgments=(first,))


# Chunks delivered: how much text the top k passages give a reader


def test_the_chunks_delivered_count_every_chunk_of_the_top_k_windows() -> None:
    card = scorecard_of(windowed("q1", "uUa", "aUu", "U"))

    assert card.mean_chunks_delivered_at(1) == 3.0
    assert card.mean_chunks_delivered_at(2) == 6.0


def test_a_chunk_two_windows_share_is_delivered_once() -> None:
    # Positions 3 and 4 with one neighbour each side: [2, 3, 4] and [3, 4, 5]
    two, three, four, five = (judged("q1", grade="unrelated") for _ in range(4))
    row = ScoredQuestion(
        question=question_of("q1"),
        passages=(
            passage_of((two, three, four), ranked_chunk_id=three.chunk_id, rank=1),
            passage_of((three, four, five), ranked_chunk_id=four.chunk_id, rank=2),
        ),
    )

    assert scorecard_of(row).mean_chunks_delivered_at(2) == 4.0


def test_the_chunks_delivered_average_over_the_questions() -> None:
    card = scorecard_of(windowed("q1", "uUu"), windowed("q2", "U"))

    assert card.mean_chunks_delivered_at(1) == 2.0


def test_without_windows_the_chunks_delivered_are_the_passages_in_the_top_k() -> None:
    card = scorecard_of(scored("q1", "UAUUA"))

    assert card.mean_chunks_delivered_at(3) == 3.0


def test_a_question_with_fewer_passages_than_k_counts_the_chunks_it_has() -> None:
    card = scorecard_of(windowed("q1", "uU"))

    assert card.mean_chunks_delivered_at(5) == 2.0


def test_the_chunks_delivered_count_unanswerable_questions_too() -> None:
    # They are given text as well: what it costs doesn't depend on an answer existing
    card = scorecard_of(scored("q1", "UU"), scored("q4", "U", answerable=False))

    assert card.mean_chunks_delivered_at(2) == pytest.approx(3 / 2)


def test_the_chunks_delivered_accept_a_card_of_only_unanswerable_questions() -> None:
    card = scorecard_of(scored("q4", "UU", answerable=False))

    assert card.mean_chunks_delivered_at(2) == 2.0


def test_the_chunks_delivered_refuse_a_card_with_no_questions() -> None:
    with pytest.raises(ValueError, match="no question"):
        scorecard_of().mean_chunks_delivered_at(1)


@pytest.mark.parametrize("k", [0, -1, True])
def test_the_chunks_delivered_refuse_a_cut_off_that_isnt_a_positive_int(k: int) -> None:
    with pytest.raises(ValueError, match="k must be a positive integer"):
        EXAMPLE.mean_chunks_delivered_at(k)


def test_the_chunks_delivered_refuse_a_cut_off_past_the_judged_depth() -> None:
    with pytest.raises(ValueError, match=str(JUDGED_DEPTH)):
        EXAMPLE.mean_chunks_delivered_at(JUDGED_DEPTH + 1)
