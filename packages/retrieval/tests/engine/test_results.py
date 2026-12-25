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
    RetrievedChunk,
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


# Retrieved chunk


def retrieved(chunk: Chunk, *, rank: int = 1, score: float = 0.5) -> RetrievedChunk:
    """Return `chunk` as a scan ranked and scored it."""
    found = Found(scan="dense", query=AsAsked(), rank=rank, score=score)
    return RetrievedChunk(chunk=chunk, trail=(found,))


def test_a_retrieved_chunk_refuses_an_empty_trail() -> None:
    with pytest.raises(ValueError, match="trail"):
        RetrievedChunk(chunk=CHUNK, trail=())


def test_a_retrieved_chunk_ranks_and_scores_as_its_last_stage_did() -> None:
    candidate = Candidate(chunk=CHUNK, trail=(FOUND,)).followed_by(
        Reranked(rank=1, score=0.97, query=AsAsked())
    )

    chunk = RetrievedChunk.from_candidate(candidate)

    assert chunk.chunk is CHUNK
    assert chunk.trail == candidate.trail
    assert (chunk.rank, chunk.score) == (1, 0.97)


# Passage


def test_a_passages_text_is_every_chunks_in_order_a_blank_line_between() -> None:
    passage = Passage(
        chunks=(BEFORE, CHUNK, AFTER), retrieved_chunks=(retrieved(CHUNK),)
    )

    assert passage.text == f"Trước.\n\n{TEXT}\n\nSau."


def test_a_passage_of_one_chunk_reads_as_that_chunk() -> None:
    assert a_passage(CHUNK).text == TEXT


def test_a_passage_scores_as_its_best_retrieved_chunk() -> None:
    passage = Passage(
        chunks=(BEFORE, CHUNK),
        retrieved_chunks=(
            retrieved(CHUNK, rank=1, score=0.9),
            retrieved(BEFORE, rank=2, score=0.4),
        ),
    )

    assert passage.score == 0.9


@pytest.mark.parametrize(
    ("chunks", "retrieved_chunks", "message"),
    [
        pytest.param((), (CHUNK,), "at least one chunk", id="no chunk"),
        pytest.param((CHUNK,), (), "at least one retrieved", id="none retrieved"),
        pytest.param(
            (BEFORE, CHUNK, BEFORE), (CHUNK,), "each chunk only once", id="repeated"
        ),
        pytest.param(
            (CHUNK,), (CHUNK, CHUNK), "retrieved chunk only once", id="retrieved twice"
        ),
        pytest.param((BEFORE,), (CHUNK,), "among its chunks", id="another passage's"),
    ],
)
def test_a_passage_refuses_chunks_that_dont_fit_together(
    chunks: tuple[Chunk, ...], retrieved_chunks: tuple[Chunk, ...], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        Passage(
            chunks=chunks,
            retrieved_chunks=tuple(retrieved(chunk) for chunk in retrieved_chunks),
        )


# The result of an execution


def a_passage(*chunks: Chunk, score: float = 0.5) -> Passage:
    """Return a passage of `chunks`, whose first was retrieved with `score`."""
    return Passage(chunks=chunks, retrieved_chunks=(retrieved(chunks[0], score=score),))


def a_search(*passages: Passage) -> SearchResult:
    """Return the result of a search that found `passages`, best first."""
    return SearchResult(
        query="thời hạn nộp hồ sơ",
        statement=search("chunks").retrieve(scan("dense", depth=10)).take(),
        passages=passages,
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


def test_a_passage_held_whole_by_another_is_left_out_whichever_came_first() -> None:
    part, whole = a_passage(CHUNK), a_passage(BEFORE, CHUNK, AFTER)

    assert an_execution(a_search(part), a_search(whole)).passages == (whole,)
    assert an_execution(a_search(whole), a_search(part)).passages == (whole,)


def test_passages_that_partly_overlap_are_both_kept() -> None:
    first, second = a_passage(BEFORE, CHUNK), a_passage(CHUNK, AFTER)

    result = an_execution(a_search(first), a_search(second))

    assert result.passages == (first, second)


def test_searches_that_found_nothing_stay_and_add_no_passages() -> None:
    found = a_passage(CHUNK)

    result = an_execution(a_search(), a_search(found))

    assert len(result.searches) == 2
    assert result.passages == (found,)


# Logging


def test_a_passage_and_a_candidate_never_show_the_text_in_repr() -> None:
    candidate = Candidate(chunk=CHUNK, trail=(FOUND, Fused(rank=1, score=0.03)))
    passage = Passage(
        chunks=(BEFORE, CHUNK, AFTER),
        retrieved_chunks=(RetrievedChunk.from_candidate(candidate),),
    )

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
