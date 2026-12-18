"""The statements search runs, and the names they give what the engine registers.

The wiring registers the index, its scans and the reranker under these names and
prepares the statements at startup; the tests do the same with the fake models, so they
run the statements the API runs, not copies of them.
"""

from dataclasses import dataclass

from kb_server.domain.chunks import KbChunks
from salemdex_retrieval import Rrf, scan, search, union
from salemdex_retrieval.engine import PreparedStatement, Statement

# Named after what they do, not which model or collection does it, so changing the
# model (`KB_EMBEDDER_MODEL`, `KB_RERANKER_MODEL`) or the collection
# (`KB_QDRANT_COLLECTION`) leaves the statement as it is
CHUNKS = "chunks"
DENSE = KbChunks.dense.name
CROSS_ENCODER = "cross_encoder"
OUTLINE_REFERENCE = "outline_reference"

# The most chunks the articles a question names are read with, from every document
# together. The lookup cuts its matches at its depth by chunk id, not position, so a
# read that reaches it may hold part of an article, and is refused
NAMED_ARTICLE_DEPTH = 50


@dataclass(frozen=True, kw_only=True)
class SearchStatements:
    """The statements the API searches with, prepared at startup.

    Two of the same type, held by name so they can't be swapped unnoticed.

    Attributes:
        ranked: Finds the passages that best answer a question
            (`meaning_and_reference`).
        named_articles: Reads every chunk of the articles a question names
            (`named_articles`).
    """

    ranked: PreparedStatement
    named_articles: PreparedStatement


def meaning_and_reference(*, depth: int, limit: int) -> Statement:
    """Return the statement finding passages by meaning and by the articles a query names.

    Two branches, each reranked on its own, then merged by rank: the dense search, and
    the lookup of the articles the query names ("Điều 2"), which finds nothing when it
    names none. The reranker barely reads a number, so reranking the two together let
    it push an article asked for below others sharing more of the query's words. Here
    it only orders each branch, and an article's chunks keep the top places of theirs.

    Args:
        depth: How many candidates each branch finds, all of which the reranker
            reads (`KB_RERANK_DEPTH`).
        limit: The most passages it returns (`KB_SEARCH_MAX_LIMIT`); a search asking
            for fewer cuts them from these, since the rerank reads every candidate
            whatever the limit.

    Returns:
        The statement, to be prepared on an engine registering `CHUNKS`, with
        `DENSE` and the lookup `OUTLINE_REFERENCE` on it, and `CROSS_ENCODER`.
    """
    chunks = search(CHUNKS)
    by_meaning = chunks.retrieve(scan(DENSE, depth=depth)).rerank(CROSS_ENCODER)
    by_reference = chunks.retrieve(scan(OUTLINE_REFERENCE, depth=depth)).rerank(
        CROSS_ENCODER
    )
    return union(by_meaning, by_reference).merge(Rrf()).take(limit=limit)


def named_articles(*, depth: int) -> Statement:
    """Return the statement reading every chunk of the articles a query names.

    The lookup alone: no model runs, and nothing is ranked, since a named article is
    wanted whole. A query naming no article finds nothing. Chunks come in no useful
    order.

    Args:
        depth: The most chunks read (`NAMED_ARTICLE_DEPTH`); past it, matches are
            dropped by chunk id, not position.

    Returns:
        The statement, to be prepared on an engine registering `CHUNKS`, with the
        lookup `OUTLINE_REFERENCE` on it.
    """
    return search(CHUNKS).retrieve(scan(OUTLINE_REFERENCE, depth=depth)).take()
