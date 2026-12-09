"""`derive_source`: the scans the engine derives from an index it's given."""

import re
from collections.abc import Mapping
from types import MappingProxyType

import pytest

from salemdex_retrieval.embedders.fake import FakeDenseEmbedder
from salemdex_retrieval.engine.sources import LookupScan, VectorScan, derive_source
from salemdex_retrieval.filters import Filter, FilterParser
from salemdex_retrieval.index.in_memory import InMemoryIndex
from salemdex_retrieval.schema import One, Schema
from salemdex_retrieval.vectors import Dense


class Chunks(Schema):
    position = One(int)
    dense = Dense(size=8, distance="cosine")
    title = Dense(size=8, distance="dot")


class Plain(Schema):
    position = One(int)


def parse_nothing(query: str) -> Filter | None:
    return None


def chunk_index(lookups: Mapping[str, FilterParser] | None = None) -> InMemoryIndex:
    embedder = FakeDenseEmbedder(size=8)
    return InMemoryIndex(
        schema=Chunks,
        embedders={Chunks.dense: embedder, Chunks.title: embedder},
        lookups=lookups or {},
    )


def test_each_vector_gives_a_vector_scan_named_after_it() -> None:
    source = derive_source(chunk_index(), index_name="chunks")

    assert dict(source.scans) == {
        "dense": VectorScan(vector=Chunks.dense),
        "title": VectorScan(vector=Chunks.title),
    }


def test_each_lookup_gives_a_lookup_scan_under_its_name() -> None:
    source = derive_source(
        chunk_index({"reference": parse_nothing}), index_name="chunks"
    )

    assert source.scans["reference"] == LookupScan(parse_filter=parse_nothing)


def test_an_index_without_vectors_or_lookups_gives_no_scans() -> None:
    index = InMemoryIndex(schema=Plain, embedders={})

    assert dict(derive_source(index, index_name="plain").scans) == {}


def test_the_source_keeps_the_index_it_was_derived_from() -> None:
    index = chunk_index()

    assert derive_source(index, index_name="chunks").index is index


def test_a_lookup_named_like_a_vector_is_refused_naming_the_index() -> None:
    # Else `scan("title")` could mean the vector or the lookup
    index = chunk_index({"title": parse_nothing})

    with pytest.raises(
        ValueError,
        match="^index 'chunks': lookup 'title' has the name of one of its vectors$",
    ):
        derive_source(index, index_name="chunks")


@pytest.mark.parametrize("name", ["", "   "])
def test_a_lookup_name_without_text_is_refused(name: str) -> None:
    with pytest.raises(ValueError, match="lookup's name"):
        derive_source(chunk_index({name: parse_nothing}), index_name="chunks")


@pytest.mark.parametrize("name", [" reference", "reference\n"])
def test_a_lookup_name_with_whitespace_at_either_end_is_refused(name: str) -> None:
    # Statements strip their names, so this one could never be matched
    with pytest.raises(
        ValueError,
        match=re.escape(f"index 'chunks': lookup's name {name!r} must be stripped"),
    ):
        derive_source(chunk_index({name: parse_nothing}), index_name="chunks")


def test_a_lookup_name_that_isnt_a_str_is_refused() -> None:
    lookups: Mapping[str, FilterParser] = {1: parse_nothing}  # type: ignore[dict-item]

    with pytest.raises(TypeError, match="lookup's name"):
        derive_source(chunk_index(lookups), index_name="chunks")


def test_the_scans_are_read_only() -> None:
    source = derive_source(chunk_index(), index_name="chunks")

    assert isinstance(source.scans, MappingProxyType)
