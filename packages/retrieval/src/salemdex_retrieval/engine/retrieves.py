"""Running a retrieve: each text searched by each scan, the hits gated as candidates.

A vector scan embeds the text and searches its vector; a lookup scan parses the text
into a filter and fetches what it matches. Every read of the index applies the run's
filter, and the chunks found pass one gate together.
"""

from __future__ import annotations

from collections.abc import Sequence, Sized
from dataclasses import dataclass
from typing import assert_never

from salemdex_retrieval.chunks import Hit
from salemdex_retrieval.embedders import DenseBinding, SparseBinding, VectorBinding
from salemdex_retrieval.engine.gates import valid_ids
from salemdex_retrieval.engine.results import Candidate, Found, QueryLabel
from salemdex_retrieval.engine.sources import (
    LookupScan,
    RegisteredScan,
    SearchableIndex,
    VectorScan,
)
from salemdex_retrieval.engine.stages import Scan
from salemdex_retrieval.engine.validity import Validity
from salemdex_retrieval.filters import Filter, and_, check_is_filter
from salemdex_retrieval.index import Index
from salemdex_retrieval.index.protocol import check_filter_matches_schema
from salemdex_retrieval.vectors import Vector, VectorQuery

# Every lookup hit's score: a chunk matches the parsed filter or it doesn't
_LOOKUP_SCORE = 1.0


@dataclass(frozen=True, kw_only=True)
class QueryText:
    """A text a stage reads in place of the query, and its label for the trail.

    A retrieve searches with it and labels `Found` with it; a rerank judges against it
    and labels `Reranked` with it.

    Attributes:
        text: The text itself, never logged.
        label: Which text it is, for the trail.
    """

    text: str
    label: QueryLabel


def retrieve(
    searched: Sequence[QueryText],
    scans: Sequence[Scan],
    *,
    where: Filter,
    searchable_index: SearchableIndex,
    validity: Validity,
) -> list[list[Candidate]]:
    """Return one ranked list of valid candidates per text and scan, text by text.

    Every scan searches with each text, labelling its `Found` entries with the text's
    label, and reads the index with the `where` filter; the chunks of all lists, every
    text's, are checked in one call, then each list keeps its valid ones. A candidate's
    `Found` rank is its place in what the scan returned, so a dropped chunk doesn't
    move the others up.

    Args:
        searched: The texts to search with, in order.
        scans: The retrieve's scans, in order.
        where: The run's filter, applied inside every read of the index.
        searchable_index: The statement's index, with its registered scans.
        validity: The app's validity check, for the gate after the searches.

    Returns:
        The lists, for the first text's scans in order, then the next text's.

    Raises:
        ValueError: An embedder returned other than one row for the query, or a row
            that doesn't fit its vector.
        TypeError: A vector number isn't a real number, or a lookup's parser
            returned something other than a filter or `None`.
        SchemaMismatchError: A lookup's parser filtered by a field the index's schema
            doesn't declare.
    """
    hits_by_search = [
        (
            query,
            scan.name,
            _search(
                query.text,
                scan,
                where=where,
                index=searchable_index.index,
                registered=searchable_index.scans[scan.name],
            ),
        )
        for query in searched
        for scan in scans
    ]

    kept_ids = valid_ids(
        [hit.chunk for _, _, hits in hits_by_search for hit in hits], validity=validity
    )
    return [
        [
            Candidate(
                chunk=hit.chunk,
                trail=(
                    Found(
                        scan=scan_name, rank=rank, score=hit.score, query=query.label
                    ),
                ),
            )
            for rank, hit in enumerate(hits, start=1)
            if hit.chunk.id in kept_ids
        ]
        for query, scan_name, hits in hits_by_search
    ]


def _search(
    query: str,
    scan: Scan,
    *,
    where: Filter,
    index: Index,
    registered: RegisteredScan,
) -> list[Hit]:
    """Return what `scan` reads from `index` for `query`, at most its depth.

    A vector scan embeds the query and searches; a lookup scan parses it into a
    filter and fetches what that and `where` both match (`LookupScan`).

    Raises:
        ValueError: The embedder returned other than one row for the query.
        TypeError: A lookup's parser returned something other than a filter or `None`.
        SchemaMismatchError: A lookup's parser filtered by a field the index's schema
            doesn't declare.
    """
    match registered:
        case VectorScan(binding=binding):
            vector_query = _embed_query(query, binding=binding)
            return index.search(vector_query, where=where, limit=scan.depth)
        case LookupScan(parse_filter=parse_filter):
            lookup_filter = parse_filter(query)
            if lookup_filter is None:
                return []
            # Checked on every run: the filter is built from each query
            check_is_filter(
                lookup_filter, owner=f"the parse_filter of scan {scan.name!r}"
            )
            check_filter_matches_schema(lookup_filter, schema=index.schema)
            found = index.find(where=and_(lookup_filter, where))
            # find promises no order; ids give one that's the same on every run
            kept = sorted(found, key=lambda chunk: chunk.id)[: scan.depth]
            return [Hit(chunk=chunk, score=_LOOKUP_SCORE) for chunk in kept]
        case _:
            assert_never(registered)


def _embed_query(query: str, *, binding: VectorBinding) -> VectorQuery:
    """Return the vector query searching `binding`'s vector for `query`.

    Raises:
        ValueError: The embedder returned other than one row, or the row doesn't fit
            the vector.
        TypeError: A number or weight isn't a real number, or a sparse id isn't an
            integer.
    """
    match binding:
        # One name per kind: mypy gives a variable one type in the whole function
        case DenseBinding(vector=vector, embedder=embedder):
            numbers = embedder.embed_queries([query])
            _check_one_row(numbers, vector=vector)
            return vector.query(numbers[0])
        case SparseBinding(vector=vector, embedder=embedder):
            weights = embedder.embed_queries([query])
            _check_one_row(weights, vector=vector)
            return vector.query(weights[0])
        case _:
            assert_never(binding)


def _check_one_row(rows: Sized, *, vector: Vector) -> None:
    """Check the embedder for `vector` returned exactly one row for the query.

    Raises:
        ValueError: It returned none or several; the message names the vector, to find
            the embedder among several.
    """
    if len(rows) != 1:
        raise ValueError(
            f"the embedder for vector {vector.name!r} "
            f"returned {len(rows)} rows for one query"
        )
