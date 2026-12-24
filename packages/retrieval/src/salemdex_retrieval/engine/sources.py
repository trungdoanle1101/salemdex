"""An index together with the scans that can be run on it.

The scans come from the index: one for each vector of its schema, and one for each of
its lookups.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

from salemdex_retrieval.checks import to_stripped_str
from salemdex_retrieval.filters import FilterParser
from salemdex_retrieval.index import Index
from salemdex_retrieval.vectors import Vector

# Every kind of scan. A closed union: each `match` over it ends in `assert_never`,
# so mypy points at every place that hasn't learned a new kind.
type DerivedScan = VectorScan | LookupScan


@dataclass(frozen=True, kw_only=True)
class VectorScan:
    """A scan that finds the chunks nearest to the query by one vector.

    Attributes:
        vector: The vector to search.
    """

    vector: Vector


@dataclass(frozen=True, kw_only=True)
class LookupScan:
    """A scan that finds the chunks a query names, e.g. by article or error code.

    The app's parser turns the query into a filter. The scan finds what matches both
    that filter and the search's own, so it can never show more than the asker may see.
    Every chunk found gets the same score.

    All matches are read before they're cut to the scan's depth, and which ones are kept
    is arbitrary. So the parser should build narrow filters.

    Attributes:
        parse_filter: The app's parser. It returns None for a query that names nothing,
            and the scan then finds nothing.
    """

    parse_filter: FilterParser


@dataclass(frozen=True, kw_only=True)
class Source:
    """An index and its scans.

    Attributes:
        index: The index.
        scans: The scans, by the name statements use.
    """

    index: Index
    scans: Mapping[str, DerivedScan]


def derive_source(index: Index, *, index_name: str) -> Source:
    """Return an index with its scans, each named after its vector or its lookup.

    Args:
        index: The index.
        index_name: The index's name, for error messages.

    Returns:
        The index and its scans.

    Raises:
        TypeError: A lookup's name isn't a `str`.
        ValueError: A lookup's name is empty, has spaces around it, or is also the name
            of a vector.
    """
    scans: dict[str, DerivedScan] = {
        vector_name: VectorScan(vector=vector)
        for vector_name, vector in index.schema.vectors().items()
    }
    for lookup_name, lookup in index.lookups.items():
        # Statements strip their names, so an unstripped one could never be matched
        if lookup_name != to_stripped_str(lookup_name, name="lookup's name"):
            raise ValueError(
                f"index {index_name!r}: lookup's name {lookup_name!r} must be stripped"
            )
        if lookup_name in scans:
            raise ValueError(
                f"index {index_name!r}: lookup {lookup_name!r} "
                "has the name of one of its vectors"
            )
        scans[lookup_name] = LookupScan(parse_filter=lookup)

    return Source(index=index, scans=MappingProxyType(scans))
