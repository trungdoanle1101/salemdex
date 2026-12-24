"""Finding candidates by running each scan with each text."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import assert_never

from salemdex_retrieval.chunks import Hit
from salemdex_retrieval.engine.gates import valid_ids
from salemdex_retrieval.engine.results import Candidate, Found, QueryLabel
from salemdex_retrieval.engine.sources import (
    DerivedScan,
    LookupScan,
    Source,
    VectorScan,
)
from salemdex_retrieval.engine.stages import Scan
from salemdex_retrieval.engine.validity import Validity
from salemdex_retrieval.filters import Filter, and_, check_is_filter
from salemdex_retrieval.index import Index
from salemdex_retrieval.index.protocol import check_filter_matches_schema

# Every lookup hit's score: a chunk matches the parsed filter or it doesn't
_LOOKUP_SCORE = 1.0


@dataclass(frozen=True, kw_only=True)
class QueryText:
    """A text to search with or to compare candidates with.

    Attributes:
        text: The text. Don't log it.
        label: Which text it is, to put in trails.
    """

    text: str
    label: QueryLabel


def retrieve(
    searched: Sequence[QueryText],
    scans: Sequence[Scan],
    *,
    where: Filter,
    source: Source,
    validity: Validity,
) -> list[list[Candidate]]:
    """Run every scan with every text.

    Args:
        searched: The texts to search with.
        scans: The scans to run.
        where: Which chunks may be found, applied inside the index.
        source: The index and its scans.
        validity: The app's check of which chunks may be shown, asked once for all the
            chunks found.

    Returns:
        One ranked list per text and scan: every scan's for the first text, then every
        scan's for the next. A candidate keeps the rank its scan gave it, even if a
        chunk above it was removed.

    Raises:
        ValueError: The embedder returned the wrong number of rows, or one that doesn't
            fit its vector.
        TypeError: The embedder returned something other than numbers, or a lookup's
            parser something other than a filter or None.
        SchemaMismatchError: A parsed filter uses a field the index doesn't have.
    """
    hits_by_search = [
        (
            query,
            scan.name,
            _search(
                query.text,
                scan,
                where=where,
                index=source.index,
                derived_scan=source.scans[scan.name],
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
    derived_scan: DerivedScan,
) -> list[Hit]:
    """Return what one scan finds for `query`, at most its depth.

    A lookup's chunks must match both the filter parsed from the query and `where`. They
    all get the same score, and come in the order of their ids.

    Raises:
        ValueError: The embedder returned the wrong number of rows, or one that doesn't
            fit its vector.
        TypeError: The embedder returned something other than numbers, or a lookup's
            parser something other than a filter or None.
        SchemaMismatchError: A parsed filter uses a field the index doesn't have.
    """
    match derived_scan:
        case VectorScan(vector=vector):
            return index.search(query, vector=vector, where=where, limit=scan.depth)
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
            assert_never(derived_scan)
