"""The scans an engine derives from each index it's given.

A statement names its index (`search("chunks")`) and the scans it runs on it
(`scan("dense", depth=50)`). The engine derives an index's scans from the index
itself when it's built: a `VectorScan` for each of the schema's vectors, named after
it, and a `LookupScan` for each of the index's `lookups`, under its name. It holds
them with the index, as a `Source`, under the index's name. A scan is one way of
reading candidates from an index, as in a SQL query plan; an index with its scans is
a source of candidates. Apps never build these: they give the engine indexes.
Keeping them here, out of statements, is what lets a statement stay plain data.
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
    """A scan searching one of its index's vectors with the query.

    The index embeds the query with the embedder that fills the vector, and returns
    the nearest chunks the run's filter (`where`) lets through.

    Attributes:
        vector: The vector to search: one of the schema of the index the scan was
            derived from, and the scan's name.
    """

    vector: Vector


@dataclass(frozen=True, kw_only=True)
class LookupScan:
    """A scan reading the chunks that a filter, parsed from the query, matches.

    For queries naming what they ask about by an identifier ("article 12 of the staff
    rules", an error code, a product number), which a vector ranks only roughly. The
    app's parser, one of its index's `lookups`, reads the query into a filter on the
    index's fields; the framework knows nothing of what the fields mean. An index
    built with `lookups={"reference": parse_reference}` gives the scan a statement
    runs as `scan("reference", depth=5)`. Each run:

    - `None` from the parser finds nothing, and reads no index: most queries name
      nothing, and the other scans then carry the search alone;
    - the filter is checked against the index's schema, then ANDed with the run's
      filter (`where`), so a lookup can only narrow what the asker may see, never widen
      it, however the parser built it;
    - every chunk matched scores 1.0: a lookup matches or it doesn't, so no hit is
      better than another;
    - hits come in the order of chunk ids, which means nothing but is the same on every
      run, and are cut at the scan's depth. When more match than that, the ones kept
      are arbitrary: the filter is too broad to be exact, and a narrower parser, or a
      deeper scan, is the fix.

    Every match is read before the cut, so a parser should build narrow filters.

    Attributes:
        parse_filter: The app's parser: a query in, a filter on the index's fields
            out, or `None` when the query names nothing. Its errors pass through.
    """

    parse_filter: FilterParser


@dataclass(frozen=True, kw_only=True)
class Source:
    """An index with the scans derived from it: what a statement's retrieves read.

    Attributes:
        index: The index the scans read.
        scans: The scan each name a statement may use on the index stands for;
            read-only.
    """

    index: Index
    scans: Mapping[str, DerivedScan]


def derive_source(index: Index, *, index_name: str) -> Source:
    """Return `index` with its scans: one per vector of its schema, one per lookup.

    A vector scan is named after its vector and a lookup scan after its entry in
    `index.lookups`, so a statement names either kind the same way. A lookup's name
    is checked here, the one place every backend's lookups pass: it must be a name a
    statement can hold, and not a vector's, or `scan("dense")` could mean either.

    Args:
        index: The index to derive the scans of.
        index_name: The name the engine was given `index` under, for the errors.

    Raises:
        TypeError: A lookup's name isn't a `str`.
        ValueError: A lookup's name is empty, has whitespace at either end, or is
            the name of one of the index's vectors.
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
