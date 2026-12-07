"""Ranking candidates again: a merge fusing lists into one, and a rerank rescoring one.

Both keep every candidate and add one trail entry to each (`Fused`, `Reranked`), so
a passage's trail still says how it got its place.
"""

from __future__ import annotations

import uuid
from collections import defaultdict
from functools import partial
from typing import assert_never

from salemdex_retrieval.engine.results import Candidate, Fused, Reranked
from salemdex_retrieval.engine.retrieves import QueryText
from salemdex_retrieval.engine.stages import Fusion, Rrf
from salemdex_retrieval.rerankers import Reranker
from salemdex_retrieval.rerankers.protocol import score_texts


def fuse(lists: list[list[Candidate]], *, fusion: Fusion) -> list[Candidate]:
    """Return the lists fused into one, best first, each candidate's trail joined.

    Candidates are the same chunk when their ids are (a statement searches one index).
    A fused candidate's trail holds the entries of every list that has it, in list
    order, then its `Fused` entry. Ties keep the order of first appearance.

    Args:
        lists: The candidate lists to fuse, each ranked.
        fusion: How to score each chunk from its places in the lists, e.g. `Rrf`.

    Returns:
        One candidate per chunk, best first.
    """
    groups: dict[uuid.UUID, list[Candidate]] = defaultdict(list)
    for candidates in lists:
        for candidate in candidates:
            groups[candidate.chunk.id].append(candidate)

    match fusion:
        case Rrf(k=k):
            scorer = partial(_rrf, k=k)
        case _:
            assert_never(fusion)

    scores = {chunk_id: scorer(group) for chunk_id, group in groups.items()}

    sorted_groups = sorted(
        groups.values(), key=lambda group: scores[group[0].chunk.id], reverse=True
    )

    return [
        Candidate(
            chunk=group[0].chunk,
            trail=tuple(entry for candidate in group for entry in candidate.trail),
        ).followed_by(Fused(rank=rank, score=scores[group[0].chunk.id]))
        for rank, group in enumerate(sorted_groups, start=1)
    ]


def rerank(
    candidates: list[Candidate],
    *,
    query: QueryText,
    reranker: Reranker,
) -> list[Candidate]:
    """Return `candidates` scored by `reranker` and sorted by its scores, best first.

    The reranker judges `query.text` against each chunk's `embedded_text`, the text
    the index embedded, context included, and each `Reranked` entry is labelled with
    `query.label`. Ties keep their earlier order.

    Args:
        candidates: The candidates to rescore.
        query: The text the reranker judges against, with its label.
        reranker: The reranker the stage names.

    Returns:
        The same candidates, best first.

    Raises:
        ValueError: The reranker returned a score count other than the texts', or a
            score that isn't finite.
        TypeError: A score isn't a real number.
    """
    texts = [candidate.chunk.embedded_text for candidate in candidates]
    scores = score_texts(query.text, texts, reranker=reranker)

    reranked = sorted(
        zip(scores, candidates, strict=True), key=lambda pair: pair[0], reverse=True
    )

    return [
        candidate.followed_by(Reranked(rank=rank, score=score, query=query.label))
        for rank, (score, candidate) in enumerate(reranked, start=1)
    ]


def _rrf(group: list[Candidate], *, k: int) -> float:
    """Return the RRF score of one chunk's candidates, one from each list that has it.

    Each counts its current rank in its own list; a list without the chunk counts 0.
    """
    return sum(1 / (k + candidate.trail[-1].rank) for candidate in group)
