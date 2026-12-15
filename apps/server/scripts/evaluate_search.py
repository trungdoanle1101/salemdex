"""Score the API's search statement on a question set: the baseline later changes must beat.

Run from apps/server, with Postgres and Qdrant running and the documents indexed:

    HF_HUB_OFFLINE=1 uv run python scripts/evaluate_search.py \\
        ../../data/architecture/questions.jsonl

The statement, its depth, the models and the validity check are built as `kb-server
serve` builds them, from the same settings (apps/server/.env), so the score is what
`POST /search` does today.
The question file names each document by the file name it was uploaded with, without
the extension ("2025_Quy dinh quan ly kien truc CNTT"); the script maps each name to the
version search shows, so the file survives a document being uploaded again.

Search hides what the API hides (versions not served, documents not active), so the
score counts what a reader could be shown. There is no access filter: every served
chunk can be found. Chunks are graded by the quotes in the file.

Prints ids and numbers only, never document or question text, so the output is safe to
share.
"""

import argparse
import time
import uuid
from collections import defaultdict
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from pathlib import Path

from sqlalchemy import and_, select
from sqlalchemy.orm import Session, sessionmaker

from kb_server.domain.chunks import KbChunks
from kb_server.search.references import find_outline_reference
from kb_server.search.statements import (
    CHUNKS,
    CROSS_ENCODER,
    OUTLINE_REFERENCE,
    meaning_and_reference,
)
from kb_server.search.validity import ServedVersionsOnly
from kb_server.settings import Settings
from kb_server.storage.models import DocumentRow, DocumentVersionRow

# The wiring's private builders, so the models and the index are built exactly as
# `serve` builds them; `open_search_tools` yields only the prepared statement
from kb_server.wiring import (
    Services,
    _build_embedder,
    _build_reranker,
    _open_index,
    _open_qdrant_client,
    build_services,
    close_services,
)
from salemdex_retrieval import Engine as SalemdexEngine
from salemdex_retrieval import and_ as both
from salemdex_retrieval.evaluation.evaluator import Evaluator
from salemdex_retrieval.evaluation.files import load_questions
from salemdex_retrieval.evaluation.judges.quote import QuoteJudge
from salemdex_retrieval.evaluation.scorecard import GradedUnit, Scorecard
from salemdex_retrieval.filters import Filter
from salemdex_retrieval.index import Index

CUT_OFFS = (1, 3, 5, 10)
# Deep enough for every cut-off; quotes are cheap to judge, so no reason to stop sooner
JUDGED_DEPTH = max(CUT_OFFS)
# The windowless statement makes "chunk" and "window" grade the same
GRADED_UNIT: GradedUnit = "chunk"
# The cut-off the per-question lists are read at: the API's default passage count
LIST_CUT_OFF = 5


def main() -> None:
    args = _parse_args()
    settings = Settings()
    services = build_services(settings)
    try:
        questions = load_questions(
            args.questions,
            documents=find_served_documents(services.session_factory),
        )
        with open_search_engine(services) as (engine, index):
            evaluator = Evaluator.from_index(questions, index=index)
            prepared = engine.prepare(
                meaning_and_reference(depth=settings.rerank_depth)
            )

            started = time.perf_counter()
            run = evaluator.run_statement(prepared)
            run_seconds = time.perf_counter() - started

        assessment = evaluator.judge_top_chunks(
            [run], depth=JUDGED_DEPTH, judge=QuoteJudge()
        )
        card = evaluator.score(run, assessment=assessment)
    finally:
        close_services(services)

    _print_report(card, evaluator=evaluator, run_seconds=run_seconds)


@contextmanager
def open_search_engine(
    services: Services,
) -> Generator[tuple[SalemdexEngine, Index], None, None]:
    """Yield the API's search engine and the index it searches, as `serve` builds them.

    `open_search_tools` step by step, built from the same helpers, with the index
    yielded too: the evaluator reads its corpus from the index the statement searches,
    and the models load once.

    Args:
        services: What every process builds; its settings and session factory (for
            the validity check) are used.

    Yields:
        The engine, registering the index, its lookup and the reranker under the
        statement's names, and the index.

    Raises:
        ToolSetupError: A setting is missing or wrong, a model can't be loaded, or
            Qdrant can't be reached or holds a collection that doesn't fit the schema.
    """
    settings = services.settings
    embedder, _ = _build_embedder(settings)
    qdrant_client = _open_qdrant_client(settings)
    try:
        index = _open_index(
            settings,
            client=qdrant_client,
            embedder=embedder,
            lookups={OUTLINE_REFERENCE: find_outline_reference},
        )
        engine = SalemdexEngine(
            validity=ServedVersionsOnly(services.session_factory),
            indexes={CHUNKS: index},
            rerankers={CROSS_ENCODER: _build_reranker(settings)},
        )
        with engine:
            yield engine, index
    finally:
        qdrant_client.close()


def find_served_documents(
    session_factory: sessionmaker[Session],
) -> dict[str, Filter]:
    """Return a filter for each served document's chunks, by its uploaded file's stem.

    A served document is active and has an indexed version; the filter matches that
    version's chunks only, so chunks an old version left in the index never count as
    gold.

    Args:
        session_factory: Opens the session the documents are read in.

    Returns:
        Each file name without its extension, mapped to its document's chunks.

    Raises:
        SystemExit: Two served documents were uploaded with the same file name, so a
            question file can't tell them apart.
    """
    with session_factory() as session:
        rows = session.execute(
            select(
                DocumentRow.id,
                DocumentRow.indexed_version,
                DocumentVersionRow.original_filename,
            )
            .join(
                DocumentVersionRow,
                and_(
                    DocumentVersionRow.document_id == DocumentRow.id,
                    DocumentVersionRow.version == DocumentRow.indexed_version,
                ),
            )
            .where(DocumentRow.status == "active")
        ).all()

    versions_by_name: dict[str, list[tuple[uuid.UUID, int]]] = defaultdict(list)
    for row in rows:
        name = Path(row.original_filename).stem
        versions_by_name[name].append((row.id, row.indexed_version))

    _check_names_unique(versions_by_name)
    return {
        name: both(
            KbChunks.document_id.eq(document_id),
            KbChunks.document_version.eq(version),
        )
        for name, [(document_id, version)] in versions_by_name.items()
    }


def _parse_args() -> argparse.Namespace:
    """Return the command line's arguments."""
    parser = argparse.ArgumentParser(
        description="Score the API's search statement on a question set."
    )
    parser.add_argument("questions", type=Path, help="the question file, in JSON Lines")
    return parser.parse_args()


def _check_names_unique(
    versions_by_name: Mapping[str, list[tuple[uuid.UUID, int]]],
) -> None:
    """Check no two served documents share a file name.

    Raises:
        SystemExit: Two do; the message names the file name and both documents.
    """
    for name, versions in versions_by_name.items():
        if len(versions) > 1:
            document_ids = ", ".join(str(document_id) for document_id, _ in versions)
            raise SystemExit(
                f"the file name {name!r} is used by several served documents "
                f"({document_ids}): rename one and upload it again"
            )


def _print_report(card: Scorecard, *, evaluator: Evaluator, run_seconds: float) -> None:
    """Print the card's metrics and the questions to look into, by id."""
    _print_question_set(card, evaluator=evaluator)
    print(f"\nstatement: {card.statement}")
    print(
        f"ran {len(evaluator.questions)} questions in {run_seconds:.1f} s "
        f"({run_seconds / len(evaluator.questions):.2f} s each)"
    )

    print()
    _print_metrics(card)
    print()
    _print_tags(card)
    print()
    _print_questions_to_look_into(card)


def _print_question_set(card: Scorecard, *, evaluator: Evaluator) -> None:
    """Print how many questions count, and which quotes need fixing first."""
    answerable = len(card.answerable_questions)
    print(
        f"questions: {len(evaluator.questions)}, scored {len(card.questions)} "
        f"({answerable} answerable, {len(card.questions) - answerable} unanswerable), "
        f"left out {len(card.questions_left_out)}"
    )

    for found in evaluator.quotes_not_found:
        print(
            f"  quote not found: {found.question_id}, key point {found.key_point}, "
            f"quote {found.quote}"
        )

    elsewhere = sorted(
        {
            found.question_id
            for found in evaluator.quote_occurrences
            if found.chunk_ids_elsewhere
        }
    )
    if elsewhere:
        print(f"  quotes also found outside their document: {', '.join(elsewhere)}")


def _print_metrics(card: Scorecard) -> None:
    """Print each metric at every cut-off, one row per metric."""
    print(f"{'':<18}" + "".join(f"{f'@{k}':>8}" for k in CUT_OFFS))
    rows = {
        "hit rate": lambda k: card.hit_rate_at(k, graded_unit=GRADED_UNIT),
        "complete rate": lambda k: card.complete_rate_at(k, graded_unit=GRADED_UNIT),
        "MRR": lambda k: card.mean_reciprocal_rank_at(k, graded_unit=GRADED_UNIT),
        "chunks delivered": card.mean_chunks_delivered_at,
    }
    for label, metric in rows.items():
        print(f"{label:<18}" + "".join(f"{metric(k):>8.3f}" for k in CUT_OFFS))


def _print_tags(card: Scorecard) -> None:
    """Print each tag's hit and complete rates at the list cut-off."""
    print(f"by tag, @{LIST_CUT_OFF}:")
    print(f"  {'tag':<24}{'questions':>10}{'hit':>8}{'complete':>10}")
    for tag in card.tags:
        tagged = card.for_tag(tag)
        answerable = len(tagged.answerable_questions)
        if answerable == 0:
            print(f"  {tag:<24}{answerable:>10}{'-':>8}{'-':>10}")
            continue
        hit = tagged.hit_rate_at(LIST_CUT_OFF, graded_unit=GRADED_UNIT)
        complete = tagged.complete_rate_at(LIST_CUT_OFF, graded_unit=GRADED_UNIT)
        print(f"  {tag:<24}{answerable:>10}{hit:>8.3f}{complete:>10.3f}")


def _print_questions_to_look_into(card: Scorecard) -> None:
    """Print the questions missed, then those found only in part, at the list cut-off."""
    missed = card.questions_missed_at(LIST_CUT_OFF, graded_unit=GRADED_UNIT)
    print(f"missed @{LIST_CUT_OFF} (first evidence within @{card.judged_depth}):")
    for row in missed:
        print(
            f"  {row.question.id}: {_rank(row.first_evidence_rank(graded_unit=GRADED_UNIT))}"
        )

    partial = [
        row
        for row in card.answerable_questions
        if row.is_hit_within(LIST_CUT_OFF, graded_unit=GRADED_UNIT)
        and not row.is_complete_within(LIST_CUT_OFF, graded_unit=GRADED_UNIT)
    ]
    print(
        f"\nhit but not complete @{LIST_CUT_OFF} (complete within @{card.judged_depth}):"
    )
    for row in partial:
        print(
            f"  {row.question.id}: {_rank(row.complete_rank(graded_unit=GRADED_UNIT))}"
        )


def _rank(rank: int | None) -> str:
    """Return a rank as text, or "not found" for None."""
    return "not found" if rank is None else f"rank {rank}"


if __name__ == "__main__":
    main()
