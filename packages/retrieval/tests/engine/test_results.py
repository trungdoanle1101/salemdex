import uuid
from typing import Any

import pytest

from salemdex_retrieval.chunks import Chunk
from salemdex_retrieval.engine.results import (
    AsAsked,
    Candidate,
    ExecutionResult,
    Found,
    Fused,
    Passage,
    Reranked,
    Rewritten,
    SearchResult,
)
from salemdex_retrieval.engine.stages import scan
from salemdex_retrieval.engine.statements import search

TEXT = "Hồ sơ nộp trong thời hạn 15 ngày."
CHUNK = Chunk(id=uuid.uuid4(), text=TEXT, field_values=[])
BEFORE = Chunk(id=uuid.uuid4(), text="Trước.", field_values=[])
AFTER = Chunk(id=uuid.uuid4(), text="Sau.", field_values=[])
FOUND = Found(scan="dense", query=AsAsked(), rank=3, score=0.81)


# Trail entries


def test_a_found_entry_keeps_its_scan_rank_and_score() -> None:
    assert (FOUND.scan, FOUND.rank, FOUND.score) == ("dense", 3, 0.81)


@pytest.mark.parametrize(
    "rank",
    [
        pytest.param(0, id="zero"),
        pytest.param(-1, id="negative"),
        pytest.param(True, id="a bool"),
        pytest.param(1.0, id="a float"),
    ],
)
@pytest.mark.parametrize(
    "build",
    [
        pytest.param(
            lambda rank: Found(scan="dense", query=AsAsked(), rank=rank, score=0.5),
            id="found",
        ),
        pytest.param(lambda rank: Fused(rank=rank, score=0.5), id="fused"),
        pytest.param(
            lambda rank: Reranked(rank=rank, score=0.5, query=AsAsked()), id="reranked"
        ),
    ],
)
def test_every_entry_refuses_a_rank_that_isnt_a_positive_int(
    build: Any, rank: Any
) -> None:
    with pytest.raises(ValueError, match="rank must be a positive integer"):
        build(rank)


# Candidate


def test_a_candidate_refuses_an_empty_trail() -> None:
    with pytest.raises(ValueError, match="trail"):
        Candidate(chunk=CHUNK, trail=())


def test_a_candidate_just_found_scores_as_its_scan_scored_it() -> None:
    assert Candidate(chunk=CHUNK, trail=(FOUND,)).score == 0.81


def test_following_adds_the_entry_to_a_new_candidate() -> None:
    found = Candidate(chunk=CHUNK, trail=(FOUND,))
    reranked = Reranked(rank=1, score=0.97, query=AsAsked())

    followed = found.followed_by(reranked)

    assert followed.trail == (FOUND, reranked)
    assert followed.chunk is CHUNK
    assert found.trail == (FOUND,)


def test_a_candidate_scores_as_the_last_stage_scored_it() -> None:
    candidate = (
        Candidate(chunk=CHUNK, trail=(FOUND,))
        .followed_by(Found(scan="sparse", query=AsAsked(), rank=1, score=12.4))
        .followed_by(Fused(rank=2, score=0.032))
    )

    assert candidate.score == 0.032


# Passage


def test_a_passage_refuses_an_empty_trail() -> None:
    with pytest.raises(ValueError, match="trail"):
        Passage(chunk=CHUNK, window_chunks=(CHUNK,), trail=())


def test_a_passage_from_a_candidate_keeps_its_chunk_trail_and_score() -> None:
    candidate = Candidate(chunk=CHUNK, trail=(FOUND,)).followed_by(
        Reranked(rank=1, score=0.97, query=AsAsked())
    )

    passage = Passage.from_candidate(candidate, window_chunks=(CHUNK,))

    assert type(passage) is Passage
    assert passage.chunk is CHUNK
    assert passage.window_chunks == (CHUNK,)
    assert passage.trail == candidate.trail
    assert passage.score == 0.97


def test_a_passage_keeps_its_window_in_the_order_given() -> None:
    # Any iterable: the engine passes its sorted list, the passage keeps a tuple
    candidate = Candidate(chunk=CHUNK, trail=(FOUND,))

    passage = Passage.from_candidate(
        candidate, window_chunks=iter([BEFORE, CHUNK, AFTER])
    )

    assert passage.window_chunks == (BEFORE, CHUNK, AFTER)


def test_a_passage_refuses_a_window_without_its_own_chunk() -> None:
    with pytest.raises(ValueError, match="must hold its own chunk"):
        Passage(chunk=CHUNK, window_chunks=(BEFORE, AFTER), trail=(FOUND,))


def test_a_passage_refuses_a_window_holding_a_chunk_twice() -> None:
    # Checked by id, as the engine knows chunks: the passage's chunk, or a neighbour,
    # twice
    with pytest.raises(ValueError, match="each chunk only once"):
        Passage(chunk=CHUNK, window_chunks=(BEFORE, CHUNK, BEFORE), trail=(FOUND,))


# The result of an execution


def a_passage(chunk: Chunk, *, score: float = 0.5) -> Passage:
    """Return a passage of `chunk` alone, scored `score` by its scan."""
    found = Found(scan="dense", query=AsAsked(), rank=1, score=score)
    return Passage(chunk=chunk, window_chunks=(chunk,), trail=(found,))


def a_search(*passages: Passage) -> SearchResult:
    """Return the result of a search that found `passages`, best first."""
    return SearchResult(
        query="thời hạn nộp hồ sơ",
        statement=search("chunks").retrieve(scan("dense", depth=10)).take(),
        passages=passages,
        stretches=(),
        rewrites={},
        failed_rewrites={},
        stage_timings=(),
    )


def an_execution(*searches: SearchResult) -> ExecutionResult:
    """Return the result of an execution that ran `searches`, in that order."""
    return ExecutionResult(searches=searches, failed_decompositions={})


def test_an_execution_holds_at_least_one_search() -> None:
    with pytest.raises(ValueError, match="searches"):
        an_execution()


def test_an_executions_passages_are_its_searches_in_order_never_sorted_by_score() -> (
    None
):
    # Each search scored against its own query, so their scores don't compare
    low, high = a_passage(CHUNK, score=0.1), a_passage(AFTER, score=0.9)

    result = an_execution(a_search(low), a_search(high))

    assert result.passages == (low, high)


def test_a_chunk_several_searches_found_is_one_passage_where_it_first_appears() -> None:
    before, after = a_passage(BEFORE), a_passage(AFTER)
    # The same chunk, scored differently by each search: two different passages
    first, again = a_passage(CHUNK, score=0.2), a_passage(CHUNK, score=0.9)

    result = an_execution(a_search(before, first), a_search(again, after))

    assert result.passages == (before, first, after)
    assert result.searches[1].passages == (again, after)


def test_searches_that_found_nothing_stay_and_add_no_passages() -> None:
    found = a_passage(CHUNK)

    result = an_execution(a_search(), a_search(found))

    assert len(result.searches) == 2
    assert result.passages == (found,)


# Logging


def test_a_passage_and_a_candidate_never_show_the_text_in_repr() -> None:
    candidate = Candidate(chunk=CHUNK, trail=(FOUND, Fused(rank=1, score=0.03)))

    passage = Passage.from_candidate(candidate, window_chunks=(BEFORE, CHUNK, AFTER))

    for result in [candidate, passage]:
        assert TEXT not in repr(result)
        assert "Trước." not in repr(result)
        assert "'dense'" in repr(result)


# Labels of the text a stage read


def test_a_rewrite_label_counts_its_rewriters_texts_from_zero() -> None:
    label = Rewritten(rewriter="rewordings", position=0)

    assert label.position == 0


@pytest.mark.parametrize("position", [-1, True, 1.0])
def test_a_rewrite_label_refuses_a_position_that_isnt_a_non_negative_int(
    position: object,
) -> None:
    with pytest.raises(ValueError, match="position"):
        Rewritten(rewriter="rewordings", position=position)  # type: ignore[arg-type]
