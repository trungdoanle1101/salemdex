import uuid

from kb_server.domain.chunks import KbChunks
from kb_server.search.statements import CHUNKS, CROSS_ENCODER, meaning_and_reference
from salemdex_retrieval import Chunk, Engine, Everything
from salemdex_retrieval.engine import AlwaysValid
from salemdex_retrieval.rerankers.fake import FakeReranker
from tests.support import reading_unit_of, search_index


def chunk(text: str, *, position: int, outline_numbers: tuple[str, ...]) -> Chunk:
    return Chunk(
        id=uuid.uuid5(uuid.NAMESPACE_OID, str(position)),
        text=text,
        field_values=[
            KbChunks.access_group_ids.value([]),
            KbChunks.collection_id.value(uuid.UUID(int=1)),
            KbChunks.document_id.value(uuid.UUID(int=2)),
            KbChunks.document_version.value(1),
            KbChunks.position.value(position),
            KbChunks.headings.value([]),
            KbChunks.outline_numbers.value(outline_numbers),
            KbChunks.reading_unit.value(
                reading_unit_of(outline_numbers, position=position)
            ),
        ],
    )


def test_a_question_naming_an_article_finds_its_chunks_the_dense_scan_misses() -> None:
    index = search_index()
    index.put(
        [
            chunk(
                "Nghỉ phép năm được 12 ngày.", position=0, outline_numbers=("dieu:3",)
            ),
            chunk("Lương trả vào ngày 5.", position=1, outline_numbers=("dieu:15",)),
        ]
    )
    engine = Engine(
        validity=AlwaysValid(),
        indexes={CHUNKS: index},
        rerankers={CROSS_ENCODER: FakeReranker()},
    )
    # Depth 1: the dense scan keeps only the chunk sharing the question's words. Two
    # branches of depth 1 find at most 2, so a limit of 2 cuts nothing
    prepared = engine.prepare(meaning_and_reference(depth=1, limit=2))

    result = prepared.execute("Điều 15 về nghỉ phép năm", where=Everything())

    found = {
        p.chunks[0].field_values[KbChunks.outline_numbers] for p in result.passages
    }
    assert ("dieu:15",) in found


def test_a_question_naming_no_article_finds_only_what_the_dense_scan_finds() -> None:
    index = search_index()
    index.put(
        [
            chunk(
                "Nghỉ phép năm được 12 ngày.", position=0, outline_numbers=("dieu:3",)
            ),
            chunk("Lương trả vào ngày 5.", position=1, outline_numbers=("dieu:15",)),
        ]
    )
    engine = Engine(
        validity=AlwaysValid(),
        indexes={CHUNKS: index},
        rerankers={CROSS_ENCODER: FakeReranker()},
    )
    prepared = engine.prepare(meaning_and_reference(depth=1, limit=2))

    result = prepared.execute("nghỉ phép năm", where=Everything())

    assert [
        p.chunks[0].field_values[KbChunks.outline_numbers] for p in result.passages
    ] == [("dieu:3",)]
