import dataclasses
import uuid
from collections.abc import Sequence

import pytest

from salemdex_retrieval.chunks import Chunk
from salemdex_retrieval.embedders.fake import FakeDenseEmbedder
from salemdex_retrieval.embedders.protocol import DenseBinding
from salemdex_retrieval.engine.engine import Engine, PreparedStatement
from salemdex_retrieval.engine.results import Found, Fused, Reranked
from salemdex_retrieval.engine.sources import SearchableIndex, VectorScan
from salemdex_retrieval.engine.stages import Rrf, Window, scan
from salemdex_retrieval.engine.statements import Statement, search, union
from salemdex_retrieval.engine.validity import AlwaysValid
from salemdex_retrieval.evaluation.questions import KeyPoint, Question, Quote
from salemdex_retrieval.evaluation.runs import ReturnedPassage, Run, run_statement
from salemdex_retrieval.filters import Everything
from salemdex_retrieval.index.in_memory import InMemoryIndex
from salemdex_retrieval.rerankers.fake import FakeReranker
from salemdex_retrieval.schema import One, Schema
from salemdex_retrieval.vectors import Dense

# Invented text only: the real question sets are restricted and never appear in tests

SIZE = 64


class Notes(Schema):
    document = One(str, indexed=True)
    position = One(int)
    body = Dense(size=SIZE, distance="cosine")
    title = Dense(size=SIZE, distance="cosine")


EMBEDDER = FakeDenseEmbedder(size=SIZE)
FINGERPRINT = uuid.uuid4()

# The body and the title of each note hold different words, so a search of the
# bodies and a search of the titles find different notes, and a merge's union is
# larger than either source's depth
NOTES = [
    ("handbook", "rain falls in spring", "calendar"),
    ("handbook", "rain falls in autumn", "calendar"),
    ("handbook", "rain falls in winter", "calendar"),
    ("guide", "a short list of tools", "sun and heat"),
    ("guide", "a long list of tools", "sun and wind"),
    ("guide", "an empty list of tools", "sun and snow"),
]


class TitleOfEachBody:
    """The title vector's embedder: embeds a note's title where it's given its body.

    A chunk has one embedded text, its body, which every vector's embedder reads. This
    looks each body's title up, so the two vectors still hold different words. Any
    other text, a query or the probe, is embedded as it is.
    """

    def __init__(self) -> None:
        self._titles = {body: title for _, body, title in NOTES}

    def embed_queries(self, texts: Sequence[str]) -> list[list[float]]:
        return EMBEDDER.embed_queries(texts)

    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
        return EMBEDDER.embed_passages([self._titles.get(t, t) for t in texts])


def build_index() -> InMemoryIndex:
    index = InMemoryIndex(
        schema=Notes,
        embedders={Notes.body: EMBEDDER, Notes.title: TitleOfEachBody()},
    )
    # Each note's position counts from 0 within its document
    index.put(
        note(document, body, position=i % 3)
        for i, (document, body, _) in enumerate(NOTES)
    )
    return index


def note(document: str, body: str, *, position: int) -> Chunk:
    """Return a note of `document` holding `body`."""
    return Chunk(
        id=uuid.uuid4(),
        text=body,
        field_values=[
            Notes.document.value(document),
            Notes.position.value(position),
        ],
    )


class FixedRewordings:
    """A rewriter giving fixed texts, whatever the question."""

    max_queries = 3

    def rewrite(self, query: str) -> Sequence[str]:
        return ["rain in spring", "sun and wind", "a list of tools"]


def prepare(statement: Statement, *, index: InMemoryIndex) -> PreparedStatement:
    engine = Engine(
        validity=AlwaysValid(),
        indexes={
            "chunks": SearchableIndex(
                index=index,
                scans={
                    "body": VectorScan(
                        binding=DenseBinding(vector=Notes.body, embedder=EMBEDDER)
                    ),
                    "title": VectorScan(
                        binding=DenseBinding(vector=Notes.title, embedder=EMBEDDER)
                    ),
                },
            )
        },
        rerankers={"cross_encoder": FakeReranker()},
        query_rewriters={"rewordings": FixedRewordings()},
    )
    return engine.prepare(statement)


def question(id: str, text: str = "rain sun", *, answerable: bool = True) -> Question:
    key_points = (
        (KeyPoint(quotes=(Quote(text="rain", where=Everything()),)),)
        if answerable
        else ()
    )
    return Question(id=id, text=text, tags=(), key_points=key_points)


def run(statement: Statement, *questions: Question) -> tuple[Run, PreparedStatement]:
    prepared = prepare(statement, index=build_index())
    returned = run_statement(
        prepared, questions=questions, fingerprint=FINGERPRINT, where=Everything()
    )
    return returned, prepared


BODY_ONLY = search("chunks").retrieve(scan("body", depth=2)).take()
BODY_AND_TITLE = (
    search("chunks")
    .retrieve(scan("body", depth=2), scan("title", depth=2))
    .merge(Rrf())
    .take()
)
BODY_THEN_RERANK = (
    search("chunks").retrieve(scan("body", depth=4)).rerank("cross_encoder").take()
)
# Each branch reranks to its own depth, so the union can hold every one of them
BODY_OR_TITLE = (
    union(
        search("chunks").retrieve(scan("body", depth=2)).rerank("cross_encoder"),
        search("chunks").retrieve(scan("title", depth=3)),
    )
    .merge(Rrf())
    .take()
)
# Three texts reaching two notes each: more than the scan's depth alone allows
BODY_REWORDED = (
    search("chunks")
    .with_multi_query(rewritten_by="rewordings")
    .retrieve(scan("body", depth=2))
    .merge(Rrf())
    .take()
)
BODY_WITH_WINDOW = (
    search("chunks")
    .retrieve(scan("body", depth=2))
    .take(
        window=Window(
            partition_by=(Notes.document,),
            order_by=Notes.position,
            chunks_each_side=1,
        )
    )
)


def test_a_run_holds_one_list_for_each_question_by_its_id() -> None:
    result, _ = run(BODY_ONLY, question("q-01"), question("q-02", "list of tools"))

    assert list(result.passages_by_question) == ["q-01", "q-02"]


def test_an_unanswerable_question_is_run_like_any_other() -> None:
    result, _ = run(BODY_ONLY, question("q-01", answerable=False))

    assert len(result.passages_by_question["q-01"]) == 2


def test_no_questions_give_an_empty_run() -> None:
    result, _ = run(BODY_ONLY)

    assert dict(result.passages_by_question) == {}


@pytest.mark.parametrize(
    ("statement", "candidates"),
    [
        (BODY_ONLY, 2),
        (BODY_AND_TITLE, 4),
        (BODY_THEN_RERANK, 4),
        (BODY_OR_TITLE, 5),
    ],
    ids=["one source", "a merge", "a rerank", "a union"],
)
def test_a_run_keeps_every_candidate_the_statement_finds(
    statement: Statement, candidates: int
) -> None:
    result, _ = run(statement, question("q-01"))

    assert len(result.passages_by_question["q-01"]) == candidates


def test_a_run_keeps_every_candidate_each_text_of_a_multi_query_finds() -> None:
    result, prepared = run(BODY_REWORDED, question("q-01"))
    passages = prepared.execute("rain sun", limit=None, where=Everything()).passages

    # More than the scan's depth of 2: every text's list counts
    assert len(passages) > 2
    assert len(result.passages_by_question["q-01"]) == len(passages)


@pytest.mark.parametrize(
    "statement",
    [
        BODY_ONLY,
        BODY_AND_TITLE,
        BODY_THEN_RERANK,
        BODY_WITH_WINDOW,
        BODY_OR_TITLE,
        BODY_REWORDED,
    ],
    ids=["one source", "a merge", "a rerank", "a window", "a union", "several texts"],
)
def test_a_run_keeps_the_order_windows_and_trails_the_statement_returned(
    statement: Statement,
) -> None:
    result, prepared = run(statement, question("q-01"))
    passages = prepared.execute("rain sun", limit=None, where=Everything()).passages

    assert result.passages_by_question["q-01"] == tuple(
        ReturnedPassage(
            chunk_id=passage.chunk.id,
            window_chunk_ids=tuple(chunk.id for chunk in passage.window_chunks),
            trail=passage.trail,
        )
        for passage in passages
    )


def test_each_returned_chunk_carries_every_stage_that_ranked_it() -> None:
    merged, _ = run(BODY_AND_TITLE, question("q-01"))
    reranked, _ = run(BODY_THEN_RERANK, question("q-01"))

    assert all(
        isinstance(returned.trail[0], Found) and isinstance(returned.trail[-1], Fused)
        for returned in merged.passages_by_question["q-01"]
    )
    assert all(
        [type(entry) for entry in returned.trail] == [Found, Reranked]
        for returned in reranked.passages_by_question["q-01"]
    )


def test_a_run_holds_chunk_ids_and_trails_but_no_text() -> None:
    result, _ = run(BODY_ONLY, question("q-01"))

    [returned, *_] = result.passages_by_question["q-01"]
    assert isinstance(returned, ReturnedPassage)
    assert isinstance(returned.chunk_id, uuid.UUID)
    assert [field.name for field in dataclasses.fields(returned)] == [
        "chunk_id",
        "window_chunk_ids",
        "trail",
    ]


def test_a_run_finds_only_the_chunks_where_allows() -> None:
    index = build_index()
    in_guide = {chunk.id for chunk in index.find(where=Notes.document.eq("guide"))}
    prepared = prepare(BODY_AND_TITLE, index=index)

    result = run_statement(
        prepared,
        questions=[question("q-01")],
        fingerprint=FINGERPRINT,
        where=Notes.document.eq("guide"),
    )

    returned_ids = {
        returned.chunk_id for returned in result.passages_by_question["q-01"]
    }
    assert returned_ids
    assert returned_ids <= in_guide


def test_a_run_records_its_statement_and_the_evaluators_fingerprint() -> None:
    result, _ = run(BODY_AND_TITLE, question("q-01"))

    assert result.statement == BODY_AND_TITLE
    assert result.evaluator_fingerprint == FINGERPRINT


def test_a_run_cannot_be_changed() -> None:
    result, _ = run(BODY_ONLY, question("q-01"))

    with pytest.raises(dataclasses.FrozenInstanceError):
        result.statement = BODY_AND_TITLE  # type: ignore[misc]
    with pytest.raises(TypeError):
        result.passages_by_question["q-02"] = ()  # type: ignore[index]


# Windows: each passage's window chunks, by id


def test_a_run_records_each_passages_window_around_its_chunk() -> None:
    result, _ = run(BODY_WITH_WINDOW, question("q-01"))

    assert any(
        len(returned.window_chunk_ids) > 1
        for returned in result.passages_by_question["q-01"]
    )
    assert all(
        returned.chunk_id in returned.window_chunk_ids
        for returned in result.passages_by_question["q-01"]
    )


def test_without_a_window_a_passages_window_is_its_chunk_alone() -> None:
    result, _ = run(BODY_ONLY, question("q-01"))

    assert all(
        returned.window_chunk_ids == (returned.chunk_id,)
        for returned in result.passages_by_question["q-01"]
    )


def test_a_returned_passage_refuses_a_window_without_its_own_chunk() -> None:
    with pytest.raises(ValueError, match="its own chunk"):
        ReturnedPassage(
            chunk_id=uuid.uuid4(), window_chunk_ids=(uuid.uuid4(),), trail=()
        )


def test_a_returned_passage_refuses_a_window_holding_a_chunk_twice() -> None:
    chunk_id = uuid.uuid4()

    with pytest.raises(ValueError, match="each chunk only once"):
        ReturnedPassage(
            chunk_id=chunk_id, window_chunk_ids=(chunk_id, chunk_id), trail=()
        )
