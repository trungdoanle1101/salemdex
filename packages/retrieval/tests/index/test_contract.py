"""The behaviour every index backend must have, run against each backend in turn.

Backends come from the `new_index` fixture in conftest.py. Each embeds with
`DenseRowsByText`, so a test sets each chunk's row through its embedded text.
"""

import uuid
from collections.abc import Callable, Iterable, Sequence
from datetime import UTC, datetime, timedelta, timezone
from types import MappingProxyType
from typing import Protocol

import pytest

from salemdex_retrieval.chunks import Chunk, Hit
from salemdex_retrieval.errors import SchemaMismatchError
from salemdex_retrieval.filters import Everything, Filter, and_, not_, or_
from salemdex_retrieval.index import Index
from salemdex_retrieval.schema import Many, One, Schema
from salemdex_retrieval.vectors import Dense
from tests.index.conftest import OpenIndex
from tests.support import DenseRowsByText


class Chunks(Schema):
    document_id = One(uuid.UUID, indexed=True)
    version = One(int)
    position = One(int)
    groups = Many(uuid.UUID, indexed=True)
    dense = Dense(size=2, distance="cosine")


class Entries(Schema):
    version = One(int)
    dense = Dense(size=2, distance="cosine")


class Other(Schema):
    owner_id = One(uuid.UUID)
    summary = Dense(size=2, distance="cosine")


DOCUMENT = uuid.UUID("00000000-0000-0000-0000-000000000001")
OTHER_DOCUMENT = uuid.UUID("00000000-0000-0000-0000-000000000002")
HR = uuid.UUID("00000000-0000-0000-0000-00000000000a")
LEGAL = uuid.UUID("00000000-0000-0000-0000-00000000000b")
FINANCE = uuid.UUID("00000000-0000-0000-0000-00000000000c")


def chunk(
    *,
    document: uuid.UUID = DOCUMENT,
    version: int = 1,
    position: int = 0,
    groups: Iterable[uuid.UUID] = (HR,),
    text: str = "Scope of application",
    embedded_text: str | None = None,
) -> Chunk:
    """Return a chunk of Chunks whose id is derived from document, version, position.

    `embedded_text` picks the chunk's row (`ROWS`); left out, the chunk is embedded
    from its text and gets the default row.
    """
    return Chunk(
        id=uuid.uuid5(document, f"{version}:{position}"),
        text=text,
        embedded_text=embedded_text,
        field_values=[
            Chunks.document_id.value(document),
            Chunks.version.value(version),
            Chunks.position.value(position),
            Chunks.groups.value(groups),
        ],
    )


def unfit_chunk() -> Chunk:
    """Return a chunk lacking every field but the document id."""
    return Chunk(
        id=uuid.uuid4(),
        text="Scope of application",
        field_values=[Chunks.document_id.value(DOCUMENT)],
    )


def foreign_chunk() -> Chunk:
    """Return a chunk of Chunks holding another schema's field in place of `version`."""
    return Chunk(
        id=uuid.uuid4(),
        text="Scope of application",
        field_values=[
            Chunks.document_id.value(DOCUMENT),
            Entries.version.value(1),
            Chunks.position.value(9),
            Chunks.groups.value([HR]),
        ],
    )


# Chunks that don't fit Chunks.
UNFIT = [
    pytest.param(unfit_chunk, id="a field missing"),
    pytest.param(foreign_chunk, id="another schema's field"),
]

# Rows for Chunks.dense, by embedded text. Any other text, the probe's included, gets
# DEFAULT_ROW: tests that only store and select leave every chunk at the same row.
QUESTION = "the question"
BEST, GOOD, FAIR, UNRELATED = "best", "good", "fair", "unrelated"
LONG_BUT_OFF, SHORT_AND_ALIGNED = "long but off", "short and aligned"
TOWARD_Y = "toward y"
DEFAULT_ROW = (1.0, 0.0)
ROWS = {
    QUESTION: (1.0, 0.0),
    BEST: (1.0, 0.0),
    GOOD: (0.8, 0.6),
    FAIR: (0.6, 0.8),
    UNRELATED: (0.0, 1.0),
    LONG_BUT_OFF: (8.0, 6.0),
    SHORT_AND_ALIGNED: (0.1, 0.0),
    TOWARD_Y: (0.0, 1.0),
}


def rows_by_text() -> DenseRowsByText:
    """Return the embedder giving each text of `ROWS` its row."""
    return DenseRowsByText(ROWS, default=DEFAULT_ROW)


class IndexWith(Protocol):
    def __call__(self, *chunks: Chunk) -> Index: ...


@pytest.fixture
def index_with(new_index: OpenIndex) -> IndexWith:
    """Return a function opening an index of Chunks holding the given chunks."""

    def open_with(*chunks: Chunk) -> Index:
        index = new_index(Chunks, embedders={Chunks.dense: rows_by_text()})
        index.put(chunks)
        return index

    return open_with


def ids(chunks: Iterable[Chunk]) -> set[uuid.UUID]:
    return {c.id for c in chunks}


# The schema


def test_an_index_exposes_its_schema(index_with: IndexWith) -> None:
    assert index_with().schema is Chunks


# Storing and finding


def test_find_returns_the_chunks_a_filter_matches(index_with: IndexWith) -> None:
    first, second = chunk(position=0), chunk(document=OTHER_DOCUMENT)
    index = index_with(first, second)

    assert ids(index.find(where=Chunks.document_id.eq(DOCUMENT))) == {first.id}


def test_find_returns_the_chunk_as_it_was_stored(index_with: IndexWith) -> None:
    stored = chunk(text="Article 1. Scope")
    index = index_with(stored)

    [found] = index.find(where=Chunks.document_id.eq(DOCUMENT))

    assert found == stored
    assert found.text == "Article 1. Scope"


def test_find_returns_nothing_when_no_chunk_matches(index_with: IndexWith) -> None:
    index = index_with(chunk())

    assert index.find(where=Chunks.document_id.eq(OTHER_DOCUMENT)) == []


def test_put_accepts_any_iterable_such_as_a_generator(index_with: IndexWith) -> None:
    index = index_with()

    index.put(chunk(position=p) for p in range(3))

    assert len(index.find(where=Everything())) == 3


def test_putting_the_same_chunks_again_changes_nothing(index_with: IndexWith) -> None:
    chunks = [chunk(position=0), chunk(position=1)]
    index = index_with(*chunks)

    index.put(chunks)

    assert ids(index.find(where=Everything())) == ids(chunks)


def test_put_overwrites_a_stored_chunk_with_the_same_id(index_with: IndexWith) -> None:
    index = index_with(chunk(text="old"))

    index.put([chunk(text="new")])

    [found] = index.find(where=Everything())
    assert found.text == "new"


@pytest.mark.parametrize("unfit", UNFIT)
def test_put_stores_nothing_when_one_chunk_does_not_fit_the_schema(
    unfit: Callable[[], Chunk], index_with: IndexWith
) -> None:
    index = index_with()

    with pytest.raises(SchemaMismatchError):
        index.put([chunk(position=0), chunk(position=1), unfit()])

    assert index.find(where=Everything()) == []


def test_put_stores_nothing_when_two_chunks_share_an_id(index_with: IndexWith) -> None:
    index = index_with()
    repeated = chunk()

    with pytest.raises(ValueError, match=str(repeated.id)):
        index.put([chunk(position=1), repeated, chunk(text="other text")])

    assert index.find(where=Everything()) == []


def test_put_with_no_chunks_keeps_the_stored_ones(index_with: IndexWith) -> None:
    stored = chunk()
    index = index_with(stored)

    index.put([])

    assert ids(index.find(where=Everything())) == {stored.id}


def test_find_returns_every_match_however_many_there_are(
    index_with: IndexWith,
) -> None:
    # More than one page of a backend that reads in pages (Qdrant: 1,000 at a time).
    many = [chunk(position=p) for p in range(2_500)]
    index = index_with(*many)

    assert ids(index.find(where=Chunks.document_id.eq(DOCUMENT))) == ids(many)


# What each filter matches


def test_eq_matches_chunks_whose_value_is_equal(index_with: IndexWith) -> None:
    v1, v2 = chunk(version=1), chunk(version=2)
    index = index_with(v1, v2)

    assert ids(index.find(where=Chunks.version.eq(2))) == {v2.id}


def test_in_matches_chunks_whose_value_is_one_of_the_values(
    index_with: IndexWith,
) -> None:
    v1, v2, v3 = chunk(version=1), chunk(version=2), chunk(version=3)
    index = index_with(v1, v2, v3)

    assert ids(index.find(where=Chunks.version.in_([1, 3]))) == ids([v1, v3])


def test_in_with_no_values_matches_no_chunk(index_with: IndexWith) -> None:
    index = index_with(chunk(version=1), chunk(version=2))

    assert index.find(where=Chunks.version.in_([])) == []


def test_not_in_with_no_values_matches_every_chunk(index_with: IndexWith) -> None:
    chunks = [chunk(version=1), chunk(version=2)]
    index = index_with(*chunks)

    assert ids(index.find(where=not_(Chunks.version.in_([])))) == ids(chunks)


def test_in_with_no_values_in_an_or_leaves_the_other_filters_to_decide(
    index_with: IndexWith,
) -> None:
    # A manager who manages no collections still sees what their groups allow.
    hr, legal = chunk(position=0, groups=[HR]), chunk(position=1, groups=[LEGAL])
    index = index_with(hr, legal)

    where = or_(Chunks.groups.any_of([HR]), Chunks.document_id.in_([]))

    assert ids(index.find(where=where)) == {hr.id}


def test_any_of_matches_chunks_sharing_at_least_one_value(
    index_with: IndexWith,
) -> None:
    hr_and_legal = chunk(position=0, groups=[HR, LEGAL])
    finance = chunk(position=1, groups=[FINANCE])
    index = index_with(hr_and_legal, finance)

    assert ids(index.find(where=Chunks.groups.any_of([LEGAL]))) == {hr_and_legal.id}
    assert ids(index.find(where=Chunks.groups.any_of([LEGAL, FINANCE]))) == ids(
        [hr_and_legal, finance]
    )


def test_any_of_with_no_values_matches_no_chunk(index_with: IndexWith) -> None:
    index = index_with(chunk(position=0, groups=[HR]), chunk(position=1, groups=[]))

    assert index.find(where=Chunks.groups.any_of([])) == []


def test_any_of_does_not_match_a_chunk_with_no_values(index_with: IndexWith) -> None:
    index = index_with(chunk(groups=[]))

    assert index.find(where=Chunks.groups.any_of([HR])) == []


def test_and_matches_chunks_every_filter_matches(index_with: IndexWith) -> None:
    wanted = chunk(version=2)
    index = index_with(
        wanted, chunk(version=1), chunk(document=OTHER_DOCUMENT, version=2)
    )

    where = and_(Chunks.document_id.eq(DOCUMENT), Chunks.version.eq(2))

    assert ids(index.find(where=where)) == {wanted.id}


def test_or_matches_chunks_any_filter_matches(index_with: IndexWith) -> None:
    hr, legal = chunk(position=0, groups=[HR]), chunk(position=1, groups=[LEGAL])
    index = index_with(hr, legal, chunk(position=2, groups=[FINANCE]))

    where = or_(Chunks.groups.any_of([HR]), Chunks.position.eq(1))

    assert ids(index.find(where=where)) == ids([hr, legal])


def test_not_matches_the_chunks_its_filter_does_not(index_with: IndexWith) -> None:
    v1, v2 = chunk(version=1), chunk(version=2)
    index = index_with(v1, v2)

    assert ids(index.find(where=not_(Chunks.version.eq(2)))) == {v1.id}


def test_not_any_of_matches_chunks_with_no_values(index_with: IndexWith) -> None:
    no_groups = chunk(position=0, groups=[])
    index = index_with(no_groups, chunk(position=1, groups=[HR]))

    assert ids(index.find(where=not_(Chunks.groups.any_of([HR])))) == {no_groups.id}


def test_everything_matches_every_chunk(index_with: IndexWith) -> None:
    chunks = [
        chunk(position=0, groups=[]),
        chunk(position=1, version=2),
        chunk(document=OTHER_DOCUMENT),
    ]
    index = index_with(*chunks)

    assert ids(index.find(where=Everything())) == ids(chunks)


def test_everything_under_not_matches_no_chunk(index_with: IndexWith) -> None:
    index = index_with(chunk(position=0), chunk(position=1))

    assert index.find(where=not_(Everything())) == []


def test_everything_in_an_or_matches_every_chunk(index_with: IndexWith) -> None:
    chunks = [chunk(version=1), chunk(version=2)]
    index = index_with(*chunks)

    where = or_(Chunks.version.eq(2), Everything())

    assert ids(index.find(where=where)) == ids(chunks)


def test_everything_in_an_and_leaves_the_other_filters_to_decide(
    index_with: IndexWith,
) -> None:
    v1, v2 = chunk(version=1), chunk(version=2)
    index = index_with(v1, v2)

    where = and_(Everything(), Chunks.version.eq(2))

    assert ids(index.find(where=where)) == {v2.id}


# Values of every type: a backend may store some in another form (Qdrant: a UUID or
# a datetime as a string), and must still match and return them exactly.


class Typed(Schema):
    flag = One(bool)
    score = One(float)
    at = One(datetime)
    labels = Many(str)


NOON = datetime(2026, 1, 1, 12, tzinfo=UTC)


def typed_chunk(
    position: int,
    *,
    flag: bool = False,
    score: float = 0.0,
    at: datetime = NOON,
    labels: Iterable[str] = (),
) -> Chunk:
    """Return a chunk of Typed, its id derived from `position`."""
    return Chunk(
        id=uuid.UUID(int=position + 1),
        text="Scope of application",
        field_values=[
            Typed.flag.value(flag),
            Typed.score.value(score),
            Typed.at.value(at),
            Typed.labels.value(labels),
        ],
    )


@pytest.fixture
def typed_index_with(new_index: OpenIndex) -> IndexWith:
    """Return a function opening an index of Typed holding the given chunks."""

    def open_with(*chunks: Chunk) -> Index:
        # Typed declares no vectors: an index of such a schema takes no embedders and
        # stores fields only.
        index = new_index(Typed, embedders={})
        index.put(chunks)
        return index

    return open_with


def test_find_returns_values_of_every_type_as_they_were_stored(
    typed_index_with: IndexWith,
) -> None:
    stored = typed_chunk(
        0, flag=True, score=0.1, at=NOON + timedelta(microseconds=1), labels=["a"]
    )
    index = typed_index_with(stored)

    assert index.find(where=Typed.flag.eq(True)) == [stored]


def test_eq_tells_true_from_false(typed_index_with: IndexWith) -> None:
    yes, no = typed_chunk(0, flag=True), typed_chunk(1, flag=False)
    index = typed_index_with(yes, no)

    assert ids(index.find(where=Typed.flag.eq(True))) == {yes.id}
    assert ids(index.find(where=Typed.flag.eq(False))) == {no.id}


def test_eq_matches_a_float_exactly(typed_index_with: IndexWith) -> None:
    # 0.1 + 0.2 is 0.30000000000000004: close to 0.3, but not equal.
    exact, close = typed_chunk(0, score=0.3), typed_chunk(1, score=0.1 + 0.2)
    index = typed_index_with(exact, close)

    assert ids(index.find(where=Typed.score.eq(0.3))) == {exact.id}


def test_eq_matches_the_same_instant_written_with_another_offset(
    typed_index_with: IndexWith,
) -> None:
    noon = typed_chunk(0, at=NOON)
    index = typed_index_with(noon, typed_chunk(1, at=NOON + timedelta(hours=1)))

    seven_pm_in_hanoi = NOON.astimezone(timezone(timedelta(hours=7)))

    assert ids(index.find(where=Typed.at.eq(seven_pm_in_hanoi))) == {noon.id}


def test_eq_tells_instants_a_microsecond_apart(typed_index_with: IndexWith) -> None:
    noon = typed_chunk(0, at=NOON)
    index = typed_index_with(noon, typed_chunk(1, at=NOON + timedelta(microseconds=1)))

    assert ids(index.find(where=Typed.at.eq(NOON))) == {noon.id}


def test_in_matches_floats_exactly(typed_index_with: IndexWith) -> None:
    exact, close = typed_chunk(0, score=0.3), typed_chunk(1, score=0.1 + 0.2)
    index = typed_index_with(exact, close, typed_chunk(2, score=0.5))

    assert ids(index.find(where=Typed.score.in_([0.3, 0.7]))) == {exact.id}


def test_in_matches_the_same_instant_written_with_another_offset(
    typed_index_with: IndexWith,
) -> None:
    noon = typed_chunk(0, at=NOON)
    index = typed_index_with(noon, typed_chunk(1, at=NOON + timedelta(hours=1)))

    seven_pm_in_hanoi = NOON.astimezone(timezone(timedelta(hours=7)))
    where = Typed.at.in_([seven_pm_in_hanoi, NOON - timedelta(days=1)])

    assert ids(index.find(where=where)) == {noon.id}


def test_in_tells_true_from_false(typed_index_with: IndexWith) -> None:
    yes, no = typed_chunk(0, flag=True), typed_chunk(1, flag=False)
    index = typed_index_with(yes, no)

    assert ids(index.find(where=Typed.flag.in_([True]))) == {yes.id}
    assert ids(index.find(where=Typed.flag.in_([True, False]))) == ids([yes, no])


def test_any_of_matches_strings(typed_index_with: IndexWith) -> None:
    tagged = typed_chunk(0, labels=["scope", "hr"])
    index = typed_index_with(tagged, typed_chunk(1, labels=["finance"]))

    assert ids(index.find(where=Typed.labels.any_of(["hr", "legal"]))) == {tagged.id}


def test_everything_fits_an_index_of_any_schema(typed_index_with: IndexWith) -> None:
    stored = typed_chunk(0)
    index = typed_index_with(stored)

    assert index.find(where=Everything()) == [stored]


# Filters on fields the index doesn't hold


FOREIGN_FILTERS = [
    pytest.param(Entries.version.eq(2), id="same name, another schema"),
    pytest.param(Other.owner_id.eq(DOCUMENT), id="name not in the schema"),
    pytest.param(Entries.version.in_([2]), id="in_, another schema"),
    pytest.param(not_(Entries.version.eq(2)), id="under not_"),
    pytest.param(
        or_(Chunks.version.eq(1), Entries.version.eq(2)),
        id="after a part that already matches",
    ),
]


@pytest.mark.parametrize("where", FOREIGN_FILTERS)
def test_delete_with_a_field_from_another_schema_raises_and_removes_nothing(
    where: Filter,
    index_with: IndexWith,
) -> None:
    index = index_with(chunk(position=0), chunk(position=1))

    with pytest.raises(SchemaMismatchError, match="not in schema Chunks"):
        index.delete(where=where)

    assert len(index.find(where=Everything())) == 2


@pytest.mark.parametrize("where", FOREIGN_FILTERS)
def test_a_field_from_another_schema_is_rejected_even_in_an_empty_index(
    where: Filter,
    index_with: IndexWith,
) -> None:
    with pytest.raises(SchemaMismatchError):
        index_with().find(where=where)


def test_the_error_says_when_a_foreign_field_shares_a_name_with_the_schema(
    index_with: IndexWith,
) -> None:
    with pytest.raises(SchemaMismatchError, match="'version' \\(another schema's"):
        index_with(chunk()).find(where=Entries.version.eq(2))


# Deleting


def test_delete_removes_only_the_chunks_the_filter_matches(
    index_with: IndexWith,
) -> None:
    kept = chunk(document=OTHER_DOCUMENT)
    index = index_with(chunk(position=0), chunk(position=1), kept)

    index.delete(where=Chunks.document_id.eq(DOCUMENT))

    assert ids(index.find(where=Everything())) == {kept.id}


def test_delete_after_a_new_version_keeps_only_that_version(
    index_with: IndexWith,
) -> None:
    v1 = [chunk(version=1, position=p) for p in range(2)]
    v2 = [chunk(version=2, position=p) for p in range(3)]
    other = chunk(document=OTHER_DOCUMENT, version=1)
    index = index_with(*v1, *v2, other)

    index.delete(
        where=and_(Chunks.document_id.eq(DOCUMENT), not_(Chunks.version.eq(2)))
    )

    assert ids(index.find(where=Everything())) == ids([*v2, other])


def test_delete_matching_nothing_keeps_every_chunk(index_with: IndexWith) -> None:
    index = index_with(chunk(position=0), chunk(position=1))

    index.delete(where=Chunks.document_id.eq(OTHER_DOCUMENT))

    assert len(index.find(where=Everything())) == 2


def test_delete_everything_empties_the_index(index_with: IndexWith) -> None:
    index = index_with(chunk(position=0), chunk(document=OTHER_DOCUMENT))

    index.delete(where=Everything())

    assert index.find(where=Everything()) == []


# Replacing


def test_replace_swaps_the_matched_chunks_for_the_new_ones(
    index_with: IndexWith,
) -> None:
    old = [chunk(position=p) for p in range(3)]
    other = chunk(document=OTHER_DOCUMENT)
    new = [chunk(version=2, position=p) for p in range(2)]
    index = index_with(*old, other)

    index.replace(where=Chunks.document_id.eq(DOCUMENT), with_=new)

    assert ids(index.find(where=Everything())) == ids([*new, other])


def test_replace_accepts_new_chunks_that_do_not_match_its_filter(
    index_with: IndexWith,
) -> None:
    v1 = chunk(version=1)
    v2 = chunk(version=2)
    index = index_with(v1)

    index.replace(
        where=and_(Chunks.document_id.eq(DOCUMENT), Chunks.version.eq(1)),
        with_=[v2],
    )

    assert ids(index.find(where=Everything())) == {v2.id}


def test_repeating_a_replace_gives_the_same_chunks(index_with: IndexWith) -> None:
    new = [chunk(version=2, position=p) for p in range(2)]
    index = index_with(chunk(version=1))
    where = Chunks.document_id.eq(DOCUMENT)

    index.replace(where=where, with_=new)
    index.replace(where=where, with_=new)

    assert ids(index.find(where=Everything())) == ids(new)


def test_replace_keeps_a_new_chunk_that_overwrites_a_matched_one(
    index_with: IndexWith,
) -> None:
    index = index_with(chunk(text="old"))

    index.replace(where=Chunks.document_id.eq(DOCUMENT), with_=[chunk(text="new")])

    [found] = index.find(where=Everything())
    assert found.text == "new"


def test_replace_with_no_chunks_removes_the_matched_ones(index_with: IndexWith) -> None:
    other = chunk(document=OTHER_DOCUMENT)
    index = index_with(chunk(position=0), chunk(position=1), other)

    index.replace(where=Chunks.document_id.eq(DOCUMENT), with_=[])

    assert ids(index.find(where=Everything())) == {other.id}


def test_replace_everything_leaves_only_the_new_chunks(index_with: IndexWith) -> None:
    new = [chunk(version=2, position=p) for p in range(2)]
    index = index_with(chunk(position=0), chunk(document=OTHER_DOCUMENT))

    index.replace(where=Everything(), with_=new)

    assert ids(index.find(where=Everything())) == ids(new)


@pytest.mark.parametrize("unfit", UNFIT)
def test_replace_changes_nothing_when_a_new_chunk_does_not_fit_the_schema(
    unfit: Callable[[], Chunk], index_with: IndexWith
) -> None:
    old = [chunk(position=p) for p in range(2)]
    index = index_with(*old)

    with pytest.raises(SchemaMismatchError):
        index.replace(
            where=Chunks.document_id.eq(DOCUMENT),
            with_=[chunk(version=2), unfit()],
        )

    assert ids(index.find(where=Everything())) == ids(old)


def test_replace_changes_nothing_when_two_new_chunks_share_an_id(
    index_with: IndexWith,
) -> None:
    old = chunk(version=1)
    index = index_with(old)

    with pytest.raises(ValueError, match="duplicate"):
        index.replace(
            where=Chunks.document_id.eq(DOCUMENT),
            with_=[chunk(version=2), chunk(version=2, text="other text")],
        )

    assert ids(index.find(where=Everything())) == {old.id}


def test_replace_changes_nothing_when_its_filter_uses_a_foreign_field(
    index_with: IndexWith,
) -> None:
    old = chunk(version=1)
    index = index_with(old)

    with pytest.raises(SchemaMismatchError):
        index.replace(where=not_(Entries.version.eq(2)), with_=[chunk(version=2)])

    assert ids(index.find(where=Everything())) == {old.id}


# Searching
#
# Chunks.dense compares by cosine. Every question below is QUESTION, embedded as (1, 0),
# so a chunk's score is the cosine of its row's angle to the x-axis. No two chunks of a
# test score alike: backends promise no order for ties. Scores are compared within a
# tolerance, because Qdrant stores float32 and normalises cosine vectors.


def hit_ids(hits: Iterable[Hit]) -> list[uuid.UUID]:
    """Return each hit's chunk id, in the order given."""
    return [hit.chunk.id for hit in hits]


def scores(hits: Iterable[Hit]) -> list[float]:
    """Return each hit's score, in the order given."""
    return [hit.score for hit in hits]


EVERYTHING = Everything()


def search(index: Index, where: Filter = EVERYTHING, *, limit: int = 10) -> list[Hit]:
    """Return the hits for QUESTION on Chunks.dense."""
    return index.search(QUESTION, vector=Chunks.dense, where=where, limit=limit)


def test_search_returns_hits_best_first_with_their_scores(
    index_with: IndexWith,
) -> None:
    good = chunk(position=0, embedded_text=GOOD)
    best = chunk(position=1, embedded_text=BEST)
    fair = chunk(position=2, embedded_text=FAIR)
    index = index_with(good, best, fair)

    hits = search(index)

    assert hit_ids(hits) == [best.id, good.id, fair.id]
    assert pytest.approx([1.0, 0.8, 0.6], abs=1e-6) == scores(hits)


def test_search_embeds_the_question_with_its_vectors_embedder(
    index_with: IndexWith,
) -> None:
    along_x = chunk(position=0, embedded_text=BEST)
    along_y = chunk(position=1, embedded_text=UNRELATED)
    index = index_with(along_x, along_y)

    hits = index.search(TOWARD_Y, vector=Chunks.dense, where=Everything(), limit=10)

    assert hit_ids(hits) == [along_y.id, along_x.id]


def test_a_hit_holds_the_chunk_as_it_was_stored(index_with: IndexWith) -> None:
    stored = chunk(text="Article 1. Scope", groups=[HR, LEGAL])
    index = index_with(stored)

    [hit] = search(index, limit=1)

    assert hit.chunk == stored
    assert hit.chunk.text == "Article 1. Scope"


def test_search_returns_at_most_limit_hits_keeping_the_best(
    index_with: IndexWith,
) -> None:
    best = chunk(position=0, embedded_text=BEST)
    good = chunk(position=1, embedded_text=GOOD)
    index = index_with(
        chunk(position=2, embedded_text=FAIR),
        good,
        chunk(position=3, embedded_text=UNRELATED),
        best,
    )

    hits = search(index, limit=2)

    assert hit_ids(hits) == [best.id, good.id]


def test_search_returns_every_match_when_fewer_than_limit(
    index_with: IndexWith,
) -> None:
    index = index_with(chunk(position=0, embedded_text=GOOD), chunk(position=1))

    assert len(search(index, limit=10)) == 2


def test_search_applies_where_before_ranking(index_with: IndexWith) -> None:
    # The hidden chunk is nearest; it must neither appear nor take a place, so the
    # limit is still filled by visible chunks.
    hidden = chunk(position=0, groups=[FINANCE], embedded_text=BEST)
    good = chunk(position=1, embedded_text=GOOD)
    fair = chunk(position=2, embedded_text=FAIR)
    index = index_with(hidden, good, fair, chunk(position=3, embedded_text=UNRELATED))

    hits = search(index, Chunks.groups.any_of([HR]), limit=2)

    assert hit_ids(hits) == [good.id, fair.id]


def test_search_returns_no_hits_when_where_matches_nothing(
    index_with: IndexWith,
) -> None:
    index = index_with(chunk())

    assert search(index, Chunks.version.eq(99)) == []


def test_search_in_an_empty_index_returns_no_hits(index_with: IndexWith) -> None:
    assert search(index_with()) == []


def test_cosine_ignores_how_long_a_vector_is(index_with: IndexWith) -> None:
    long_but_off = chunk(position=0, embedded_text=LONG_BUT_OFF)
    short_and_aligned = chunk(position=1, embedded_text=SHORT_AND_ALIGNED)
    index = index_with(long_but_off, short_and_aligned)

    hits = search(index)

    assert hit_ids(hits) == [short_and_aligned.id, long_but_off.id]
    assert pytest.approx([1.0, 0.8], abs=1e-6) == scores(hits)


class Dotted(Schema):
    position = One(int)
    dense = Dense(size=2, distance="dot")


def test_dot_counts_how_long_a_vector_is(new_index: OpenIndex) -> None:
    def dotted(position: int, embedded_text: str) -> Chunk:
        return Chunk(
            id=uuid.UUID(int=position + 1),
            text="Scope of application",
            embedded_text=embedded_text,
            field_values=[Dotted.position.value(position)],
        )

    rows = DenseRowsByText(
        {QUESTION: (1.0, 0.0), LONG_BUT_OFF: (8.0, 6.0), SHORT_AND_ALIGNED: (0.5, 0.0)},
        default=DEFAULT_ROW,
    )
    index = new_index(Dotted, embedders={Dotted.dense: rows})
    long_but_off = dotted(0, LONG_BUT_OFF)
    short_and_aligned = dotted(1, SHORT_AND_ALIGNED)
    index.put([long_but_off, short_and_aligned])

    hits = index.search(
        QUESTION,
        vector=Dotted.dense,
        where=or_(Dotted.position.eq(0), Dotted.position.eq(1)),
        limit=10,
    )

    assert hit_ids(hits) == [long_but_off.id, short_and_aligned.id]
    assert pytest.approx([8.0, 0.5], abs=1e-5) == scores(hits)


def test_search_with_another_schemas_vector_raises(index_with: IndexWith) -> None:
    index = index_with(chunk())

    with pytest.raises(
        SchemaMismatchError,
        match="vector 'dense' \\(another schema's vector\\) not in schema Chunks",
    ):
        index.search(QUESTION, vector=Entries.dense, where=Everything(), limit=10)


def test_search_with_a_vector_not_in_the_schema_raises(index_with: IndexWith) -> None:
    index = index_with(chunk())

    with pytest.raises(
        SchemaMismatchError, match="vector 'summary' not in schema Chunks"
    ):
        index.search(QUESTION, vector=Other.summary, where=Everything(), limit=10)


@pytest.mark.parametrize("where", FOREIGN_FILTERS)
def test_search_with_a_field_from_another_schema_raises(
    where: Filter, index_with: IndexWith
) -> None:
    with pytest.raises(SchemaMismatchError):
        search(index_with(chunk()), where)


@pytest.mark.parametrize("limit", [0, -1, True])
def test_search_with_a_limit_that_is_not_a_positive_int_raises(
    limit: int, index_with: IndexWith
) -> None:
    with pytest.raises(ValueError, match="limit must be a positive integer"):
        search(index_with(chunk()), limit=limit)


# Built with embedders and lookups


class SpyRows(DenseRowsByText):
    """Rows by text that count the passages embedded, and can be made to fail."""

    def __init__(self) -> None:
        super().__init__(ROWS, default=DEFAULT_ROW)
        self.passages_embedded = 0
        self.failing = False

    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
        if self.failing:
            raise RuntimeError("the model failed")
        self.passages_embedded += len(texts)
        return super().embed_passages(texts)


def test_a_backend_refuses_embedders_lacking_one_of_the_schemas_vectors(
    new_index: OpenIndex,
) -> None:
    with pytest.raises(SchemaMismatchError, match="vectors missing: dense"):
        new_index(Chunks, embedders={})


def test_a_backend_refuses_an_embedder_whose_rows_do_not_fit_its_vector(
    new_index: OpenIndex,
) -> None:
    three_numbers = DenseRowsByText(default=(1.0, 0.0, 0.0))

    with pytest.raises(ValueError, match="size") as caught:
        new_index(Chunks, embedders={Chunks.dense: three_numbers})

    assert "while probing the embedder for vector 'dense'" in caught.value.__notes__


@pytest.mark.parametrize("unfit", UNFIT)
@pytest.mark.parametrize("write", ["put", "replace"])
def test_a_write_embeds_nothing_when_one_chunk_does_not_fit_the_schema(
    unfit: Callable[[], Chunk], write: str, new_index: OpenIndex
) -> None:
    spy = SpyRows()
    index = new_index(Chunks, embedders={Chunks.dense: spy})
    embedded_by_the_probe = spy.passages_embedded

    with pytest.raises(SchemaMismatchError):
        if write == "put":
            index.put([chunk(position=0), unfit()])
        else:
            index.replace(where=Everything(), with_=[chunk(position=0), unfit()])

    assert spy.passages_embedded == embedded_by_the_probe


def test_replace_keeps_the_stored_chunks_when_the_embedder_fails(
    new_index: OpenIndex,
) -> None:
    spy = SpyRows()
    index = new_index(Chunks, embedders={Chunks.dense: spy})
    stored = chunk(version=1)
    index.put([stored])
    spy.failing = True

    with pytest.raises(RuntimeError, match="the model failed"):
        index.replace(where=Everything(), with_=[chunk(version=2)])

    assert ids(index.find(where=Everything())) == {stored.id}


def references(query: str) -> Filter | None:
    """Return a filter on the version a query names as `vN`, or None."""
    return Chunks.version.eq(int(query[1:])) if query.startswith("v") else None


def test_an_index_holds_the_lookups_it_was_built_with(new_index: OpenIndex) -> None:
    index = new_index(
        Chunks,
        embedders={Chunks.dense: rows_by_text()},
        lookups={"reference": references},
    )

    assert dict(index.lookups) == {"reference": references}


def test_an_index_without_lookups_holds_none(new_index: OpenIndex) -> None:
    index = new_index(Chunks, embedders={Chunks.dense: rows_by_text()})

    assert dict(index.lookups) == {}


def test_changing_the_given_lookups_afterwards_leaves_the_index_alone(
    new_index: OpenIndex,
) -> None:
    lookups = {"reference": references}
    index = new_index(Chunks, embedders={Chunks.dense: rows_by_text()}, lookups=lookups)

    lookups["other"] = references

    assert set(index.lookups) == {"reference"}


def test_an_index_refuses_a_lookup_named_like_one_of_its_vectors(
    new_index: OpenIndex,
) -> None:
    with pytest.raises(ValueError, match="'dense' is already a vector name"):
        new_index(
            Chunks,
            embedders={Chunks.dense: rows_by_text()},
            lookups=MappingProxyType({"dense": references}),
        )
