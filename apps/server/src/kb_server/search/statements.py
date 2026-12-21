"""The statements search runs, and the names they give what the engine registers.

The wiring registers the index, its scans and the reranker under these names and
prepares the statements at startup; the tests do the same with the fake models, so they
run the statements the API runs, not copies of them.
"""

from dataclasses import dataclass

from kb_server.domain.chunks import KbChunks
from salemdex_retrieval import Rrf, Window, coalesce, fan_out, scan, search, union
from salemdex_retrieval.engine import (
    CoalescedStatement,
    DecomposedStatement,
    PreparedDecomposedStatement,
    PreparedStatement,
    Statement,
)

# Named after what they do, not which model or collection does it, so changing the
# model (`KB_EMBEDDER_MODEL`, `KB_RERANKER_MODEL`) or the collection
# (`KB_QDRANT_COLLECTION`) leaves the statement as it is
CHUNKS = "chunks"
DENSE = KbChunks.dense.name
CROSS_ENCODER = "cross_encoder"
OUTLINE_REFERENCE = "outline_reference"
SPLIT_QUESTION = "split_question"

# The most chunks the articles a question names are read with, from every document
# together: far above any one article (50 chunks are over 20,000 words). The lookup
# cuts its matches at its depth by chunk id, not position, so a read that reaches it
# may hold part of an article; that's logged, not refused, since it's never been seen
NAMED_ARTICLE_DEPTH = 50


@dataclass(frozen=True, kw_only=True)
class SearchStatements:
    """The statements the API searches with, prepared at startup.

    Held by name, so the one for search and the one for answers can't be swapped
    unnoticed.

    Attributes:
        ranked: Finds the passages that best answer a question, for search
            (`meaning_and_reference`, limited to `KB_SEARCH_MAX_LIMIT`).
        named_article_or_ranked_per_part: Splits a question into parts, and for each
            reads the articles it names, or else finds the passages that best answer
            it, for answers (`named_article_or_ranked_per_part`). None while answering
            is off: the model that splits is the one that writes answers.
    """

    ranked: PreparedStatement
    named_article_or_ranked_per_part: PreparedDecomposedStatement | None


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
        limit: The most passages it returns: `KB_SEARCH_MAX_LIMIT` for search, which
            cuts fewer from these when asked for fewer, since the rerank reads every
            candidate whatever the limit; `KB_ANSWER_PASSAGES` for answers.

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
    wanted whole. A query naming no article finds nothing. The passages come in no
    useful order; the stretches give each article of each document as one run, in
    reading order, since the window partitions by `KbChunks.reading_unit`. One chunk
    each side is enough: the lookup already read every chunk of the article, so the
    window only joins them, and fetches a lone chunk the read missed.

    Args:
        depth: The most chunks read (`NAMED_ARTICLE_DEPTH`); past it, matches are
            dropped by chunk id, not position, so a read that reaches it may hold
            part of an article.

    Returns:
        The statement, to be prepared on an engine registering `CHUNKS`, with the
        lookup `OUTLINE_REFERENCE` on it.
    """
    return (
        search(CHUNKS)
        .retrieve(scan(OUTLINE_REFERENCE, depth=depth))
        .take(
            window=Window(
                partition_by=(
                    KbChunks.document_id,
                    KbChunks.document_version,
                    KbChunks.reading_unit,
                ),
                order_by=KbChunks.position,
                chunks_each_side=1,
            )
        )
    )


def named_article_or_ranked(*, depth: int, limit: int) -> CoalescedStatement:
    """Return the statement reading the articles a query names, or else ranking passages.

    `named_articles` first, reading every chunk up to `NAMED_ARTICLE_DEPTH`; only when
    it finds nothing (the query names no article, or none the asker may read) does
    `meaning_and_reference` run. A named article is read whole and unranked, since the
    reranker barely reads a number and would drop the very article asked for. The
    search that ran last says which of the two answered:
    `answered.statement == coalesced.statements[0]` for the named read.

    Args:
        depth: How many candidates each branch of the ranked search finds
            (`KB_RERANK_DEPTH`).
        limit: The most passages the ranked search returns (`KB_ANSWER_PASSAGES`);
            the named read keeps every chunk it reads.

    Returns:
        The statement, to be prepared on an engine registering what
        `meaning_and_reference` needs.
    """
    return coalesce(
        named_articles(depth=NAMED_ARTICLE_DEPTH),
        meaning_and_reference(depth=depth, limit=limit),
    )


def named_article_or_ranked_per_part(*, depth: int, limit: int) -> DecomposedStatement:
    """Return `named_article_or_ranked` run for each part a question is split into.

    So each part falls back on its own: "Điều 9 quy định gì, và ai phê duyệt ngoại
    lệ?" reads Điều 9 for the first part and searches by meaning for the second, where
    one read of the whole question stops at Điều 9. A question asking one thing is one
    part, and a split that fails reads the question whole.

    Args:
        depth: How many candidates each branch of the ranked search finds
            (`KB_RERANK_DEPTH`).
        limit: The most passages each part's ranked search returns
            (`KB_ANSWER_PASSAGES`).

    Returns:
        The statement, to be prepared on an engine registering what
        `named_article_or_ranked` needs, and the rewriter `SPLIT_QUESTION`.
    """
    return fan_out(
        named_article_or_ranked(depth=depth, limit=limit),
        query_decomposed_by=SPLIT_QUESTION,
    )
