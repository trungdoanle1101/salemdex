# Working with Claude on this repository

## The project

A knowledge-base backend for restricted Vietnamese regulations: upload documents, find their
structure (Chương, Điều, khoản…), chunk them, index them in a vector store, and search them
with access control by group.

- `src/document_processor/`: the framework (file adapters, cleaning, profiles, outlines,
  chunking, review pages, preparation). Tests in `tests/`.
- `apps/server/` (`kb_server`): FastAPI + SQLAlchemy 2.0 + Postgres + Alembic.
  `api → services → domain → storage`, plus `indexing/` for the worker. Services check
  permissions and raise; repositories only report. Job handlers never touch the database.
- `apps/cli/`: an HTTP-only client, later.
- `packages/retrieval/` (`salemdex_retrieval`): the retrieval engine, which the server's
  indexing and search run on (how to use it: `docs/wiki/salemdex-retrieval.md`, what's
  next: `docs/salemdex-retrieval-plan.md`, why it's built this way:
  `docs/salemdex-retrieval-decisions.md`).

The design, with the reason for each decision and the build order:
@docs/backend-design.md

## Commands

```bash
uv sync --all-packages                        # install everything, the worker's models included
docker compose -f docker/docker-compose.yml up -d postgres qdrant
docker compose -f docker/docker-compose.yml exec postgres createdb -U kb kb_test   # once

# server tests: run from apps/server (its tests/ package clashes with the framework's)
cd apps/server && KB_TEST_DATABASE_URL=postgresql+psycopg://kb:kb@localhost/kb_test uv run pytest
#   without KB_TEST_DATABASE_URL a throwaway Postgres container is started (slower)

uv run pytest tests                           # framework tests, from the root
cd packages/retrieval && uv run pytest        # retrieval tests: its tests/ package clashes too
#   optional, each runs tests skipped without it:
#   KB_TEST_QDRANT_URL=http://localhost:6333                    a Qdrant server (compose up qdrant)
#   KB_TEST_EMBEDDER_MODEL=sentence-transformers/all-MiniLM-L6-v2   a real embedder, hub id or folder
#   KB_TEST_RERANKER_MODEL=BAAI/bge-reranker-v2-m3              a real reranker, hub id or folder
#   KB_TEST_SPARSE_EMBEDDER_MODEL=naver/splade-v3
#   HF_HUB_OFFLINE=1 uses only models already in the Hugging Face cache
uv run ruff check . && uv run ruff format --check .
uv run mypy src apps/server/src apps/server/tests     # two runs: both tests/ folders are
uv run mypy packages/retrieval/src packages/retrieval/tests   #   packages named `tests`

cd apps/server && uv run alembic upgrade head # migrations (settings from apps/server/.env)
uv run kb-server create-admin --email … --name …
HF_HUB_OFFLINE=1 uv run kb-server serve --reload
HF_HUB_OFFLINE=1 uv run kb-server worker      # needs the models in the HF cache, and Qdrant
```

A deployment installs `kb-server[models]` for the API (search embeds questions and reranks)
and `kb-server[worker]` for the worker. Only `serve` and `worker` load torch, the models and
the Qdrant client; the other commands never do.

## Roles

- I write the code. Claude designs, explains and reviews.
- Tests are Claude's: writing new ones, fixing broken ones, and keeping fixtures and
  test helpers (`conftest.py`, `support.py`) in step with my changes, without waiting
  to be asked.
- Claude may apply review fixes, docstrings and comments to my code when I ask;
  new code stays mine to sketch.
- Show only the files that change. Answer briefly when I ask for brevity.
- Never commit or push to this repository. Review from a separate checkout.

## How to present a design

1. **Problem first:** describe the situation and what goes wrong without a design,
   before showing any structure.
2. **Caller first:** show how a piece will be used before describing the piece.
3. **Let me sketch:** give me the problem, let me write a rough version, then refactor
   it together.
4. **Explain why** each part exists: the problem it solves, not only what it is.
5. **Label parameters by role** when introducing a function:
   - the thing being worked on (*what?*), positional, first;
   - the settings (*how?*), keyword-only;
   - the tools (*with what?*), keyword-only.

   Keep to about three or four parameters.
6. **Name patterns** (repository, idempotent consumer, outbox, …) when they come up,
   problem first.

## Naming

- **The call-site test:** reading the line where a name is used, without opening the
  definition, should say what happens. Name things by what a reader sees them do, not
  by where they sit in the design.
- One word per idea everywhere (e.g. `folder`, never also `prefix` or `dir`).
- Functions are verbs, values are nouns, booleans read as questions, units go in names.
- Give a one-line reason whenever a proposed name isn't self-explanatory.

## API design

- Fewest names for a user to learn: derive what can be derived (vector scans from an
  index's embedders) instead of asking the caller to register it twice.
- Check early instead of adding a type: a check at construction or startup beats a
  public class or function that exists only so mypy can catch a mistake.
- When proposing an API, show the caller's code and count what they must remember.

## Reviews

- Order: **must fix**, **should fix**, **nits**.
- Run ruff, mypy and pytest, and try the behaviour on real input before reporting.

## Code style

- ruff format, ruff check and strict mypy settle the mechanical details.
- Each function stays at one level of detail: the top function reads as steps, details
  live in helpers below it.
- Return early instead of nesting.
- Use types to rule out wrong states: frozen dataclasses, `Literal`, `uuid.UUID` for ids.
  Check input where it enters, then trust it.
- Docstrings give the contract, in Google style:
  - a one-line summary: functions in the imperative ("Return …"), classes and properties
    as a noun phrase ("A field holding …");
  - a blank line, then details where needed, then the sections that apply: `Args:`,
    `Returns:`, `Raises:` for public functions; `Attributes:` for classes; `Example:`
    when a usage sketch helps;
  - types stay in the signature, never repeated in the docstring;
  - private helpers need only the summary, plus `Raises:` when they raise.

  Older code (framework, server) still uses one-line prose docstrings; convert a module
  when you work in it. Comments explain why, on their own line above the code. Rewrite a
  docstring when copying a function.
- Catch narrowly; raise where you know what's wrong, with a message a person can act on.
- Order files like a newspaper: public names first, helpers below in calling order.
- Test names are sentences describing behaviour.

## Security (the repository is public)

- Never read anything under `data/`.
- The regulation documents are restricted. Never commit documents or question sets;
  keep them under the git-ignored `data/`. Never send them to cloud services without
  explicit approval.
- Never commit `.env`. Never log tokens; store only their hashes.
- Log ids, versions and codes only, never document text.
- Keep code database-agnostic: no driver-specific internals.
