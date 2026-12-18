from typing import Any

import pytest

from salemdex_retrieval.engine.stages import (
    Merge,
    Rerank,
    Retrieve,
    Rrf,
    Take,
    Union,
    Window,
    scan,
)
from salemdex_retrieval.engine.statements import (
    CandidateLists,
    Candidates,
    Query,
    Statement,
    replay,
    search,
    union,
)
from salemdex_retrieval.errors import StatementError
from salemdex_retrieval.schema import One, Schema

DENSE = scan("dense", depth=50)
TITLE = scan("title", depth=50)
RERANKER = "cross_encoder"
SPARSE = scan("sparse", depth=50)


class Chunks(Schema):
    document = One(str)
    position = One(int)


WINDOW = Window(
    partition_by=(Chunks.document,), order_by=Chunks.position, chunks_each_side=1
)


# Starting a statement


def test_a_search_starts_with_no_stages() -> None:
    query = search("chunks")

    assert isinstance(query, Query)
    assert query.index == "chunks"
    assert query.stages == ()


def test_a_search_strips_whitespace_from_either_end_of_its_index_name() -> None:
    assert search(" chunks\n").index == "chunks"


@pytest.mark.parametrize("name", ["", "   ", "\n\t"])
def test_a_search_refuses_an_index_name_without_text(name: str) -> None:
    with pytest.raises(ValueError, match="index"):
        search(name)


def test_a_search_refuses_an_index_name_that_isnt_a_str() -> None:
    with pytest.raises(TypeError, match="index"):
        search(None)  # type: ignore[arg-type]


def test_every_step_keeps_the_index_the_search_started_from() -> None:
    lists = search("chunks").retrieve(DENSE, TITLE)
    candidates = lists.merge(Rrf()).rerank(RERANKER)

    assert lists.index == candidates.index == candidates.take().index == "chunks"


# Each step adds one stage


def test_retrieving_with_one_scan_gives_candidates() -> None:
    candidates = search("chunks").retrieve(DENSE)

    assert isinstance(candidates, Candidates)
    assert candidates.stages == (Retrieve(scans=(DENSE,)),)


def test_retrieving_with_several_scans_gives_lists_to_merge() -> None:
    lists = search("chunks").retrieve(DENSE, TITLE)

    assert isinstance(lists, CandidateLists)
    assert lists.stages == (Retrieve(scans=(DENSE, TITLE)),)


def test_merging_lists_gives_candidates() -> None:
    candidates = search("chunks").retrieve(DENSE, TITLE).merge(Rrf())

    assert isinstance(candidates, Candidates)
    assert candidates.stages[-1] == Merge(fusion=Rrf())


def test_a_full_statement_holds_every_stage_in_order() -> None:
    statement = (
        search("chunks").retrieve(DENSE, TITLE).merge(Rrf(k=30)).rerank(RERANKER).take()
    )

    assert isinstance(statement, Statement)
    assert statement.stages == (
        Retrieve(scans=(DENSE, TITLE)),
        Merge(fusion=Rrf(k=30)),
        Rerank(reranker=RERANKER),
        Take(),
    )


def test_taking_with_a_window_holds_it_in_the_take() -> None:
    statement = search("chunks").retrieve(DENSE).take(window=WINDOW)

    assert statement.stages[-1] == Take(window=WINDOW)


def test_taking_without_a_window_holds_none() -> None:
    assert search("chunks").retrieve(DENSE).take().stages[-1] == Take(window=None)


def test_reranking_can_be_repeated() -> None:
    candidates = search("chunks").retrieve(DENSE).rerank(RERANKER).rerank(RERANKER)

    assert [type(stage) for stage in candidates.stages] == [Retrieve, Rerank, Rerank]


def test_a_stage_checks_its_settings_when_the_step_is_taken() -> None:
    with pytest.raises(ValueError, match="reranker"):
        search("chunks").retrieve(DENSE).rerank("  ")


def test_a_retrieve_step_refuses_two_scans_with_the_same_name() -> None:
    with pytest.raises(ValueError, match="share a name: 'dense'"):
        search("chunks").retrieve(DENSE, scan("dense", depth=20))


# Statements are immutable data


def test_branching_leaves_the_statement_and_the_other_branch_unchanged() -> None:
    base = search("chunks").retrieve(DENSE)

    short = base.take()
    reranked = base.rerank(RERANKER).take()

    assert base.stages == (Retrieve(scans=(DENSE,)),)
    assert len(short.stages) == 2
    assert len(reranked.stages) == 3


def test_two_statements_built_alike_are_equal() -> None:
    # Names and settings only, so two built apart compare equal: the same
    # configuration, whoever built it
    def build() -> Statement:
        return search("chunks").retrieve(scan("dense", depth=50)).rerank("bge").take()

    assert build() == build()


def test_statements_differing_only_in_a_depth_are_not_equal() -> None:
    shallow = search("chunks").retrieve(scan("dense", depth=20)).take()
    deep = search("chunks").retrieve(scan("dense", depth=50)).take()

    assert shallow != deep


def test_statements_differing_only_in_their_index_are_not_equal() -> None:
    # Two indexes may share a schema and scan names, yet hold different chunks
    chunks = search("chunks").retrieve(DENSE).take()
    entries = search("entries").retrieve(DENSE).take()

    assert chunks != entries


def test_statements_differing_only_in_their_window_are_not_equal() -> None:
    plain = search("chunks").retrieve(DENSE).take()
    windowed = search("chunks").retrieve(DENSE).take(window=WINDOW)

    assert plain != windowed


# The order of steps: refused by mypy (each `type: ignore` must stay needed, or mypy
# reports it unused) and at run time


def test_nothing_but_a_merge_follows_several_lists() -> None:
    lists = search("chunks").retrieve(DENSE, TITLE)

    with pytest.raises(AttributeError):
        lists.rerank(RERANKER)  # type: ignore[attr-defined]
    with pytest.raises(AttributeError):
        lists.take()  # type: ignore[attr-defined]


def test_a_query_must_be_retrieved_before_anything_else() -> None:
    with pytest.raises(AttributeError):
        search("chunks").take()  # type: ignore[attr-defined]
    with pytest.raises(AttributeError):
        search("chunks").merge(Rrf())  # type: ignore[attr-defined]


def test_one_list_needs_no_merge() -> None:
    with pytest.raises(AttributeError):
        search("chunks").retrieve(DENSE).merge(Rrf())  # type: ignore[attr-defined]


def test_a_complete_statement_takes_no_further_step() -> None:
    complete = search("chunks").retrieve(DENSE).take()

    with pytest.raises(AttributeError):
        complete.take()  # type: ignore[attr-defined]
    with pytest.raises(AttributeError):
        complete.rerank(RERANKER)  # type: ignore[attr-defined]


# A union: branches side by side


def test_a_union_gives_lists_to_merge_holding_each_branchs_stages() -> None:
    dense = search("chunks").retrieve(DENSE).rerank(RERANKER)
    sparse = search("chunks").retrieve(SPARSE)

    lists = union(dense, sparse)

    assert isinstance(lists, CandidateLists)
    assert lists.index == "chunks"
    assert lists.stages == (Union(branches=(dense.stages, sparse.stages)),)


def test_a_union_takes_more_than_two_branches_in_order() -> None:
    branches = [search("chunks").retrieve(scan(name, depth=5)) for name in "abc"]

    [stage] = union(*branches).stages

    assert stage == Union(branches=tuple(branch.stages for branch in branches))


def test_a_union_takes_a_branch_of_unmerged_lists() -> None:
    lists = search("chunks").retrieve(DENSE, TITLE)

    [stage] = union(lists, search("chunks").retrieve(SPARSE)).stages

    assert isinstance(stage, Union)
    assert stage.branches[0] == lists.stages


def test_a_union_can_be_a_branch_of_another() -> None:
    inner = union(search("chunks").retrieve(DENSE), search("chunks").retrieve(SPARSE))

    outer = union(inner, search("chunks").retrieve(TITLE))

    [stage] = outer.stages
    assert isinstance(stage, Union)
    assert stage.branches[0] == inner.stages


def test_a_union_is_merged_like_any_lists() -> None:
    lists = union(search("chunks").retrieve(DENSE), search("chunks").retrieve(SPARSE))

    statement = lists.merge(Rrf()).rerank(RERANKER).take()

    assert statement.stages[1:] == (
        Merge(fusion=Rrf()),
        Rerank(reranker=RERANKER),
        Take(),
    )


def test_a_union_refuses_branches_searching_different_indexes() -> None:
    with pytest.raises(
        ValueError, match=r"branches\[0\] uses 'chunks', while branches\[1\] uses 'faq'"
    ):
        union(search("chunks").retrieve(DENSE), search("faq").retrieve(DENSE))


@pytest.mark.parametrize(
    "not_a_branch",
    [
        pytest.param(search("chunks").retrieve(DENSE).take(), id="a statement"),
        pytest.param(search("chunks"), id="a query"),
        pytest.param("chunks", id="a str"),
    ],
)
@pytest.mark.parametrize("position", [0, 1])
def test_a_union_refuses_a_branch_that_isnt_candidates_or_lists(
    not_a_branch: Any, position: int
) -> None:
    # Checked before anything is read from it: a str has an `index` method
    branches: list[Any] = [search("chunks").retrieve(DENSE)]
    branches.insert(position, not_a_branch)

    with pytest.raises(TypeError, match="Candidates or CandidateLists"):
        union(*branches)


def test_a_union_refuses_two_identical_branches() -> None:
    dense = search("chunks").retrieve(DENSE)

    with pytest.raises(StatementError, match="identical"):
        union(dense, search("chunks").retrieve(SPARSE), dense)


# Statements built at run time are replayed through the steps


@pytest.mark.parametrize(
    "statement",
    [
        pytest.param(search("chunks").retrieve(DENSE).take(), id="retrieve, take"),
        pytest.param(
            search("entries").retrieve(DENSE).take(window=WINDOW),
            id="another index, take with a window",
        ),
        pytest.param(
            search("chunks")
            .retrieve(DENSE, TITLE)
            .merge(Rrf())
            .rerank(RERANKER)
            .rerank(RERANKER)
            .take(),
            id="retrieve, merge, rerank twice, take",
        ),
        pytest.param(
            union(
                search("chunks").retrieve(DENSE).rerank(RERANKER),
                search("chunks").retrieve(DENSE, TITLE),
            )
            .merge(Rrf())
            .take(),
            id="a union, then merge and take",
        ),
        pytest.param(
            union(
                union(
                    search("chunks").retrieve(DENSE),
                    search("chunks").retrieve(TITLE),
                ),
                search("chunks").retrieve(SPARSE),
            )
            .merge(Rrf())
            .take(),
            id="a union nested in a union",
        ),
    ],
)
def test_replaying_a_statement_built_by_the_steps_gives_an_equal_one(
    statement: Statement,
) -> None:
    assert replay(statement) == statement


def test_replaying_a_statement_keeps_its_limit_and_window() -> None:
    # `prepare` runs the replayed statement, so a lost limit would return every
    # candidate without a word
    statement = search("chunks").retrieve(DENSE).take(limit=5, window=WINDOW)

    [*_, take] = replay(statement).stages

    assert take == Take(limit=5, window=WINDOW)


def test_replaying_refuses_a_take_whose_limit_was_changed_after_it_was_built() -> None:
    # Replaying builds each stage again, so its checks run again
    take = Take()
    object.__setattr__(take, "limit", 0)

    with pytest.raises(ValueError, match="limit"):
        replay(Statement(index="chunks", stages=(Retrieve(scans=(DENSE,)), take)))


def test_replaying_a_statement_built_by_hand_gives_it_as_the_steps_would() -> None:
    # As config might give it: a list, not a tuple
    by_hand = Statement(
        index=" chunks",
        stages=[Retrieve(scans=(DENSE,)), Take()],  # type: ignore[arg-type]
    )

    assert replay(by_hand) == search("chunks").retrieve(DENSE).take()


@pytest.mark.parametrize(
    ("stages", "message"),
    [
        pytest.param(
            (Take(),),
            r"stages\[0\] is a Take, which can't follow Query",
            id="no retrieve first",
        ),
        pytest.param(
            (Retrieve(scans=(DENSE,)), Retrieve(scans=(TITLE,)), Take()),
            r"stages\[1\] is a Retrieve, which can't follow Candidates",
            id="a second retrieve",
        ),
        pytest.param(
            (Retrieve(scans=(DENSE, TITLE)), Take()),
            r"stages\[1\] is a Take, which can't follow CandidateLists",
            id="several lists not merged",
        ),
        pytest.param(
            (Retrieve(scans=(DENSE,)), Merge(fusion=Rrf()), Take()),
            r"stages\[1\] is a Merge, which can't follow Candidates",
            id="one list merged",
        ),
        pytest.param(
            (Retrieve(scans=(DENSE,)), Take(), Take()),
            r"stages\[2\] is a Take, which can't follow Statement",
            id="a stage after the take",
        ),
        pytest.param(
            (Retrieve(scans=(DENSE,)), "rerank", Take()),
            r"stages\[1\] is a str, which can't follow Candidates",
            id="something that isn't a stage",
        ),
    ],
)
def test_replaying_refuses_a_stage_the_state_before_it_doesnt_offer(
    stages: tuple[Any, ...], message: str
) -> None:
    with pytest.raises(StatementError, match=message):
        replay(Statement(index="chunks", stages=stages))


@pytest.mark.parametrize(
    ("stages", "state"),
    [
        pytest.param((), "Query", id="no stages"),
        pytest.param((Retrieve(scans=(DENSE, TITLE)),), "CandidateLists", id="lists"),
        pytest.param(
            (Retrieve(scans=(DENSE,)), Rerank(reranker=RERANKER)),
            "Candidates",
            id="one list",
        ),
    ],
)
def test_replaying_refuses_stages_that_stop_before_a_take(
    stages: tuple[Any, ...], state: str
) -> None:
    with pytest.raises(StatementError, match=f"ends at {state}; end with a Take"):
        replay(Statement(index="chunks", stages=stages))


def test_replaying_a_union_built_by_hand_gives_it_as_the_steps_would() -> None:
    # Branches as config might give them: a list of stages, inside the tuple a Union needs
    by_hand = Statement(
        index="chunks",
        stages=[  # type: ignore[arg-type]
            Union(branches=((Retrieve(scans=(DENSE,)),), (Retrieve(scans=(SPARSE,)),))),
            Merge(fusion=Rrf()),
            Take(),
        ],
    )

    assert replay(by_hand) == (
        union(search("chunks").retrieve(DENSE), search("chunks").retrieve(SPARSE))
        .merge(Rrf())
        .take()
    )


def by_hand(*branches: tuple[Any, ...]) -> Statement:
    """Return a statement built by hand: a union of `branches`, merged and taken."""
    return Statement(
        index="chunks",
        stages=(Union(branches=branches), Merge(fusion=Rrf()), Take()),
    )


GOOD_BRANCH = (Retrieve(scans=(DENSE,)),)


@pytest.mark.parametrize(
    ("statement", "message"),
    [
        pytest.param(
            by_hand(GOOD_BRANCH, (Rerank(reranker=RERANKER),)),
            r"stages\[0\]\.branches\[1\]\[0\] is a Rerank, which can't follow Query",
            id="a branch out of order",
        ),
        pytest.param(
            by_hand(GOOD_BRANCH, (Retrieve(scans=(SPARSE,)), Take())),
            r"stages\[0\]\.branches\[1\] ends at Statement; a branch ends before a Take",
            id="a branch ending at a take",
        ),
        pytest.param(
            by_hand(GOOD_BRANCH, ()),
            r"stages\[0\]\.branches\[1\] ends at Query; a branch ends before",
            id="a branch finding nothing",
        ),
        pytest.param(
            by_hand(
                GOOD_BRANCH,
                (
                    Union(
                        branches=(GOOD_BRANCH, (Take(),)),
                    ),
                ),
            ),
            r"stages\[0\]\.branches\[1\]\[0\]\.branches\[1\]\[0\] is a Take",
            id="a mistake in a nested union, by its full path",
        ),
        pytest.param(
            Statement(
                index="chunks",
                stages=(
                    Retrieve(scans=(DENSE,)),
                    Union(branches=(GOOD_BRANCH, (Retrieve(scans=(SPARSE,)),))),
                    Take(),
                ),
            ),
            r"stages\[1\] is a Union, which can't follow Candidates",
            id="a union after the first stage",
        ),
    ],
)
def test_replaying_refuses_a_union_whose_branches_are_wrong(
    statement: Statement, message: str
) -> None:
    with pytest.raises(StatementError, match=message):
        replay(statement)


def test_replaying_refuses_an_index_name_without_text() -> None:
    # A statement built by hand skipped `search`, so its index is checked here
    with pytest.raises(ValueError, match="index"):
        replay(Statement(index=" ", stages=(Retrieve(scans=(DENSE,)), Take())))


def test_replaying_refuses_a_take_whose_window_was_changed_after_it_was_built() -> None:
    # Replaying builds each stage again, so its checks run again
    take = Take()
    object.__setattr__(take, "window", "not a window")

    with pytest.raises(TypeError, match="window"):
        replay(Statement(index="chunks", stages=(Retrieve(scans=(DENSE,)), take)))


# Written out, for a log line


def test_a_statement_is_written_as_the_steps_that_build_it() -> None:
    statement = (
        search("chunks")
        .retrieve(DENSE, scan("sparse", depth=20))
        .merge(Rrf(k=30))
        .rerank(RERANKER)
        .take()
    )

    assert str(statement) == (
        "search('chunks')"
        ".retrieve(scan('dense', depth=50), scan('sparse', depth=20))"
        ".merge(Rrf(k=30))"
        ".rerank('cross_encoder')"
        ".take()"
    )


def test_a_limit_is_written_only_when_the_take_has_one() -> None:
    chunks = search("chunks").retrieve(DENSE)

    assert str(chunks.take(limit=5)).endswith(".take(limit=5)")
    assert str(chunks.take()).endswith(".take()")


def test_a_take_with_a_limit_and_a_window_is_written_with_both_in_order() -> None:
    statement = search("chunks").retrieve(DENSE).take(limit=5, window=WINDOW)

    assert str(statement).endswith(
        ".take(limit=5, window=Window(partition_by=(document,), order_by=position, "
        "chunks_each_side=1))"
    )


def test_a_window_is_written_with_its_fields_by_name() -> None:
    statement = search("chunks").retrieve(DENSE).take(window=WINDOW)

    assert str(statement).endswith(
        ".take(window=Window(partition_by=(document,), order_by=position, "
        "chunks_each_side=1))"
    )


def test_a_window_of_several_fields_or_none_is_written_as_python_writes_a_tuple() -> (
    None
):
    def written(*partition_by: One[Any]) -> str:
        window = Window(
            partition_by=partition_by, order_by=Chunks.position, chunks_each_side=1
        )
        return str(search("chunks").retrieve(DENSE).take(window=window))

    assert "partition_by=(document, position)," in written(
        Chunks.document, Chunks.position
    )
    assert "partition_by=()," in written()


def test_a_statement_part_way_through_is_written_up_to_its_last_step() -> None:
    assert str(search("chunks").retrieve(DENSE)) == (
        "search('chunks').retrieve(scan('dense', depth=50))"
    )


def test_a_union_is_written_from_union_each_branch_from_its_own_search() -> None:
    statement = (
        union(
            search("chunks").retrieve(DENSE).rerank(RERANKER),
            search("chunks").retrieve(SPARSE),
        )
        .merge(Rrf(k=30))
        .take()
    )

    assert str(statement) == (
        "union("
        "search('chunks').retrieve(scan('dense', depth=50)).rerank('cross_encoder'), "
        "search('chunks').retrieve(scan('sparse', depth=50))"
        ").merge(Rrf(k=30)).take()"
    )


def test_a_nested_union_is_written_inside_the_outer_one() -> None:
    inner = union(search("chunks").retrieve(DENSE), search("chunks").retrieve(TITLE))

    assert str(union(inner, search("chunks").retrieve(SPARSE))) == (
        "union(union(search('chunks').retrieve(scan('dense', depth=50)), "
        "search('chunks').retrieve(scan('title', depth=50))), "
        "search('chunks').retrieve(scan('sparse', depth=50)))"
    )


def test_a_union_after_the_first_stage_is_written_as_it_is() -> None:
    # Replay refuses it; the log line still prints
    misplaced = Union(branches=(GOOD_BRANCH, (Retrieve(scans=(SPARSE,)),)))
    statement = Statement(
        index="chunks", stages=(Retrieve(scans=(DENSE,)), misplaced, Take())
    )

    assert str(statement) == (
        f"search('chunks').retrieve(scan('dense', depth=50)).<{misplaced!r}>.take()"
    )


def test_writing_a_statement_built_by_hand_never_fails() -> None:
    # It may hold anything until it's replayed, and a log line must still print
    by_hand = Statement(index="chunks", stages=(Take(), "rerank"))  # type: ignore[arg-type]

    assert str(by_hand) == "search('chunks').take().<'rerank'>"


def test_the_repr_stays_the_exact_dataclass_form() -> None:
    assert repr(search("chunks")) == "Query(index='chunks', stages=())"
