# Retrieval as a graph of stages

Status: build steps 1 to 3 done: the core, both index backends with `Index.search`
(section 10), embedders and rerankers (section 6, "Embedders") with Hugging Face adapters,
and the engine with its prepared statements (sections 5 and 6). Build step 4 is under way
in the server: its index and search run on the engine, and the old retrieval
(`document_processor.retrieval`) was deleted on 2026-12-09 ("Pick up here" below).
Branch: `features/retrieval-redesign`.

- Built, in `packages/retrieval` (`salemdex_retrieval`), with tests:
  - `schema.py`: `One` / `Many` fields, `Schema` with presets, `OneValue` / `ManyValues`,
    the value checks;
  - `filters.py`: `Equals` (`eq`), `In` (`in_`, on a `One`), `AnyOf` (`any_of`, on a
    `Many`), `and_` / `or_` / `not_`, and `Everything`, matching every chunk;
    `check_is_filter`, for filters arriving untyped;
  - `vectors.py`: `Dense` and `Sparse` vectors, declared on the schema beside its fields,
    with checked values (`Dense.value`, `Sparse.value`) and queries (`Dense.query`,
    `Sparse.query`); the closed unions `VectorValue` and `VectorQuery` (section 6,
    "Sparse vectors");
  - `chunks.py`: `Chunk`, with typed reads (`chunk[field]`), and
    `Chunk.check_fits(schema)` raising `SchemaMismatchError`; `Hit`, a chunk with its
    score, which search returns;
  - `index/in_memory.py`: `InMemoryIndex(schema=…, embedders=…, lookups=…)` with `put`,
    `find`, `delete`, `replace` and `search` (exact cosine and dot, in plain Python: the core has no dependencies; sparse
    by the dot product over shared ids, with IDF as a Qdrant server computes it), the
    sparse rules tested on every backend in `tests/index/test_sparse_search.py`;
  - `index/protocol.py`: the `Index` protocol, `check_batch`, `check_filter`, `check_query`
    and `check_limit`, shared by every backend; `tests/index/test_contract.py` runs the
    behaviour tests, search included, against each backend: in memory, Qdrant's local mode,
    and a Qdrant server when `KB_TEST_QDRANT_URL` is set;
  - `index/qdrant/payload.py`: encoding a chunk as a Qdrant payload and decoding it strictly;
  - `index/qdrant/filters.py`: compiling filters to Qdrant's must / should / must_not;
  - `index/qdrant/index.py`: `QdrantIndex` with `put`, `find`, `delete`, `replace` and
    `search` (`query_points`, filtered inside Qdrant), behind the `qdrant` extra, and
    `QdrantIndex.open(schema=…, client=…, collection=…, embedders=…, lookups=…)`, the
    startup check: it creates the collection
    with the schema's named vectors and the payload indexes it lacks (one per `indexed=True`
    field, plus `written_fields`), and refuses to open on vectors that differ from the
    schema's, on an index of the wrong type, or on points that don't fit the schema
    (section 6, "The schema"); `tests/index/test_qdrant_open.py` tests it, the payload
    indexes against a server only;
  - `embedders/protocol.py`: the `DenseEmbedder` and `SparseEmbedder` protocols (section
    6, "Embedders");
  - `index/_embedders.py` (private): `Embedders`, the pairing every backend holds (section
    6, "One set of embedders for writing and searching"): the check that the embedders'
    keys are the schema's vectors, the probe, and embedding chunks and questions, with
    the bindings (`DenseBinding`, `SparseBinding`, the closed union `VectorBinding`) and
    `EmbeddedChunk` it writes. Tested in `tests/index/test_embedders.py`;
    `tests/engine/test_engine.py` runs a hybrid statement (dense and sparse, fused by
    RRF) on an in-memory index;
  - `embedders/fake.py`: `FakeDenseEmbedder(size=…)`, a deterministic embedder by feature
    hashing (signed words from `split_words`), so texts sharing words score higher;
    tested in `tests/embedders/test_fake.py`;
  - `embedders/bm25.py`: `BM25Embedder`, a frozen dataclass of `average_length` (256 by
    default), `k1` (1.2), `b` (0.75) and `tokenize`, and `measure_average_length` (section
    6, "Sparse embedders"); `embedders/words.py`: `split_words`, the default tokenizer (NFC,
    case-folded `\w+`). Tested in `tests/embedders/test_bm25.py`, against the textbook
    formula end to end with the in-memory index's IDF, with three term ids pinned.
  - `checks.py`: `check_positive_int`, `to_finite_float`, `to_stripped_str`, shared by
    every layer;
  - `rerankers/`: the `Reranker` protocol, `score_texts`, and `FakeReranker`;
  - `llms/`: the `Llm` protocol (`generate(messages, *, system_prompt,
    max_output_tokens, temperature, output_schema)` returning an `LlmResponse` of text and
    `reached_output_limit`), `LlmMessage`, `check_messages`, `errors.LlmError`, and
    `FakeLlm` (scripted replies, recorded calls); `rewriters/`: the `QueryRewriter`
    protocol, declaring `max_queries`, and `LlmQueryRewriter` over any `Llm` (one
    protocol and one adapter since 2026-12-06: section 5, "One rewriter protocol");
  - `engine/stages.py`: `Retrieve` (scans by name, `scan(name, depth=…)`), `Merge`
    with `Rrf`, `Rerank` (a reranker by name), `Take` (no limit, an optional `Window`),
    as plain data naming what the engine holds;
  - `engine/statements.py`: `search(index)`, the type-state steps ending in
    `Statement`, and `replay`;
  - `engine/sources.py` (internal to the engine): `derive_source(index, *, index_name)`,
    the index with the scans derived from it (`Source`): a `VectorScan(vector=…)` per
    vector of its schema, named after it, and a `LookupScan(parse_filter=…)` per entry
    of its `lookups`, fetching the chunks a filter read from the question matches
    (section 6, "Lookup sources"); the closed union `DerivedScan`. It checks lookup
    names: stripped, and none a vector's. Tested in `tests/engine/test_sources.py` and,
    on an in-memory index, `tests/engine/test_lookup.py`;
  - `engine/results.py`: the trail entries (`Found`, `Fused`, `Reranked`), `Candidate`
    and `Passage`;
  - `engine/validity.py`: the `Validity` port (`valid_ids(chunks) -> ids to keep`) and
    `AlwaysValid`;
  - `engine/engine.py`: `Engine(validity=…, indexes=…, rerankers=…)`, frozen, keeping
    read-only copies of what it registers and deriving each index's scans once, and
    `Engine.prepare(statement)`. Preparing replays the statement and checks that its
    index is registered, every scan is one of that index's, every reranker is
    registered, and a window's fields are in the index's schema. No vector can be
    searched twice in a retrieve: each gives one scan, and scan names are unique. It returns a `PreparedStatement`, which
    only `prepare` builds and which can't be changed. `PreparedStatement.execute(query,
    *, limit, where)` checks its inputs (the filter against the index's schema) before
    any model is called; then it runs every scan with `where`, gates where
    candidates enter (one validity call per retrieve) and again inside `Take`, fuses by
    RRF, and reranks every candidate it receives. Tested in `tests/engine/test_engine.py`
    with a scripted index and spies that count embedder, validity and reranker calls.
  - The re-exports, in three tiers (section 10, "Import paths"); `tests/test_public_api.py`
    pins the top level's `__all__`.
  - `chunks.py`: typed reads, `chunk[field]`; `filters.py`: `In`, from `One.in_`.
  - Behind the `huggingface` extra: `embedders/huggingface.py`
    (`HuggingFaceDenseEmbedder`, `encode_query` / `encode_document`, so the model's own
    prompts; `HuggingFaceSparseEmbedder`, a `SparseEncoder` the same way, refusing a model
    that isn't one at load) and `rerankers/huggingface.py` (`HuggingFaceReranker`, a one-label
    `CrossEncoder`, refusing a classifier at load). Both take the model as Hugging Face
    names it, a hub id or a folder, and keep nothing about it; `_huggingface.py` holds the
    device choice and `load_model`, which raises `errors.ModelLoadError`. Tested in
    `tests/test_huggingface.py` (no model), `tests/rerankers/test_huggingface.py` and
    `tests/embedders/test_huggingface_sparse.py` (tiny models built in the test) and,
    with a real model set, every adapter's tests (`KB_TEST_EMBEDDER_MODEL`,
    `KB_TEST_SPARSE_EMBEDDER_MODEL`, `KB_TEST_RERANKER_MODEL`); not yet run on a trained
    SPLADE model; `tests/test_extras.py` checks no core import loads an extra's library.
  - Behind the `openai-compatible` extra (`httpx`): `llms/openai_compatible.py`
    (`OpenAICompatibleLlm`), for any server offering `POST /v1/chat/completions`
    (Ollama, vLLM, llama.cpp, LM Studio). Tested with `httpx.MockTransport` in
    `tests/llms/test_openai_compatible.py` and, against a real server, when
    `KB_TEST_LLM_URL` and `KB_TEST_LLM_MODEL` are set.
- **In progress** (as of 2026-11-26): **hybrid search** (section 6, "Sparse vectors"),
  with evaluation waiting for the real question set (step 5 below). Built: the `Sparse` vector,
  both indexes, `SparseEmbedder` and its binding, the engine's sparse sources, and two
  adapters, `BM25Embedder` (core) and `HuggingFaceSparseEmbedder` (the `huggingface`
  extra), all general, with no model's details. No fake sparse embedder is needed:
  `BM25Embedder` loads no model and gives the same weights in every process, so the
  server's tests can use it as it is. A bge-m3 adapter only if the question set shows it
  beats them. Next:
  1. run `HuggingFaceSparseEmbedder`'s real-model test on `naver/splade-v3` (deferred: a
     slow download);
  2. in the server: a sparse vector on `KbChunks` (a new collection), a hybrid statement,
     then `evaluator.compare(hybrid, baseline=dense, …)` on the real question set.
     Deferred until a machine where re-indexing is practical; done with the lookup's
     field (below), so the collection changes once.
- **Built** (2026-11-26): **lookup sources** (section 6, "Lookup sources"), in the
  framework only. Next, in the server: a field of reference keys on `KbChunks`, filled at
  preparation, and the app's parser building the same keys (which settles "Reference
  keys" below), then a lookup source in the hybrid statement, measured on the questions
  that name a provision (`scorecard.for_tag`).
- **Built** (2026-11-27): **a statement names its index** (section 5,
  "A statement names its index"): `Engine(indexes={"chunks": SearchableIndex(index=…,
  scans={…})})` and `search("chunks")`, with sources renamed scans (`VectorScan`,
  `LookupScan`, `scan(…)`, `Found.scan`). The server registers its index as `CHUNKS`.
  Since 2026-12-09 the engine takes the index itself (`indexes={"chunks": index}`) and
  derives its scans (below).
- **Built** (2026-12-09): **one set of embedders for writing and searching** (section 6):
  each backend takes `embedders={vector: embedder}` and `lookups={name: parser}` when
  built, probes each embedder once, embeds chunks on `put` and `replace` and questions
  in `search(query, *, vector, where, limit)`; the engine takes `indexes={name: index}`
  and derives one scan per vector and per lookup. `SearchableIndex`, `bind`,
  `EmbeddingIndex`, the public `VectorScan`, `LookupScan`, `embed_chunks`,
  `EmbeddedChunk` and the bindings are gone from the API. The server builds the index
  in `_open_index` for both processes.
- **Built** (2026-11-27): **windows**, small-to-big (section 6, "Windows"):
  `.take(window=Window(partition_by=…, order_by=…, chunks_each_side=…))`, each passage
  carrying the chunks around its own chunk as `passage.window_chunks`. **Built** (2026-11-29): `execute` returns a `SearchResult`, holding the passages and
  `stretches`, the windows arranged for reading. Tested in `tests/engine/test_window.py`.
  **Built** (2026-11-30): the scorecard grades windows (section 13, "Graded units"):
  runs record each passage's window, pooling judges it, every grading metric takes a
  `graded_unit`, and `mean_chunks_delivered_at` says how much text was read. Next: the
  server doesn't use windows yet, and `limit=3, window=1` against `limit=9` waits for
  the real question set.
- **Designed** (2026-11-30): **branches and rewrites** (section 5, "Branches and
  rewrites"), the first LLM techniques (HyDE, multi-query, a clarifying rewrite):
  branches are ordinary chains, joined by a top-level `union(…)`;
  `.with_query(rewritten_by=…)`, `.with_multi_query(…)` and
  `rerank(…, query_rewritten_by=…)`. Build order: `union` over chains on the question
  as asked, then rewriters (tested with a fake), then the LLM protocol under them
  (section 11), then evaluation. **Built** (2026-12-01): `union`; the two rewriter
  protocols (`QueryRewriter`, `MultiQueryRewriter`); `with_query` (renamed
  `with_single_query` on 2026-12-06), from statement to result: the `WithQuery`
  stage, `Engine(query_rewriters=…, multi_query_rewriters=…)`,
  each named rewriter run once per search, `Found.query`, and `SearchResult.rewrites`
  and `failed_rewrites`. Tested in `tests/engine/test_rewrites.py`. Then
  `rerank(…, query_rewritten_by=…)` (`Reranked.query`). **Built** (2026-12-02):
  `with_multi_query`: the `MultiQuery` state, the `WithMultiQuery` stage,
  `MultiRewritten(rewriter, position)` in `Found.query`, `SearchResult.multi_rewrites`,
  the engine's cap `max_multi_queries`, and `PreparedStatement.max_candidates`, which
  evaluation's runs asked for (replaced by `limit=None`, 2026-12-07). **Built** (2026-12-03): the rewriters run at once with
  one deadline, in the engine's `CallPool` (`engine/call_pools.py`), whose `run_all`
  reports outcomes and leaves the policy to the rewrites;
  `Engine(rewrite_timeout_seconds=…, max_concurrent_rewrites=…)`, `Engine.close()` and
  `with Engine(…)`, and `SearchResult.failed_rewrites` saying why each failed
  (`RewriteFailure`: `"late"`, `"refused"`, `"error"`); section 11, gap 5. Tested in
  `tests/engine/test_rewrites_at_once.py`. **Built** (2026-12-03): the LLM protocol
  under the rewriters (`llms/`; section 11, "The rewriter protocol and the LLM protocol
  under it"), the scripted `FakeLlm`, and `LlmQueryRewriter` and `LlmMultiQueryRewriter`
  (`rewriters/llm.py`). **Built** (2026-12-04): `OpenAICompatibleLlm`
  (`llms/openai_compatible.py`, the `openai-compatible` extra), run against Ollama with
  `qwen3:4b-instruct`, which keeps to a JSON schema. Tested in `tests/llms/` and
  `tests/rewriters/`. **Built** (2026-12-06): the rewriters unified (section 5, "One
  rewriter protocol"): one `QueryRewriter` protocol declaring `max_queries`, one
  `query_rewriters` mapping, no engine cap, the engine normalizing every reply, one
  `LlmQueryRewriter` always asking for JSON, `Rewritten(rewriter, position)`,
  `SearchResult.rewrites` as name → texts, and `with_query` renamed
  `with_single_query`. Tested in `tests/engine/test_rewrites.py`,
  `tests/engine/test_rewrites_at_once.py` and `tests/rewriters/test_llm.py`. Next:
  parallel decomposition as `fan_out(statement, query_decomposed_by=…)`, a function
  wrapping a finished statement, run once per decomposed query, the result grouped by
  query, starting with `fan_out` and `DecomposedStatement` (section 5, "Branches and
  rewrites"). Then evaluation of
  HyDE and multi-query against the dense baseline, which needs the prompts in
  Vietnamese (the app's; where they live is to decide) and the run on the question
  set.
- **Pick up here** (as of 2026-11-18): replace the old retrieval in the server, then delete
  it (expand, migrate, contract; section 10, "Migration"). **Done 2026-12-09**, but for the
  open items in steps 3 to 5; the steps stay as the record.
  1. **Index on salemdex** (build step 4):
     - `Guarded` and `KbChunks` (`backend-design.md` section 5), and a pure function
       turning one version's prepared chunks into salemdex `Chunk`s: ids
       `uuid5(document_id, f"{version}:{position}")`, `embedded_text` with the headings
       path. It replaces `to_indexed_chunks` and `index_document`;
     - `run_index_job` on `index.replace` within its version (plain chunks, embedded by
       the index since 2026-12-09), with the version switch (built):
       `documents.indexed_version` (one migration), set in the transaction that marks the
       index job done, then `delete` of the document's other versions after the commit
       (section 6, "Currency");
     - `run_delete_job` on `index.delete(where=KbChunks.document_id.eq(…))`;
     - wiring: `QdrantIndex.open(schema=KbChunks, …)`, whose payload indexes replace
       `QDRANT_INDEXED_ATTRIBUTES` and its test, and `HuggingFaceDenseEmbedder`; settings
       name the model as Hugging Face does, replacing `KB_EMBEDDER_SPEC` and
       `KB_MODELS_FOLDER` (built 2026-12-09: `KB_EMBEDDER_MODEL` and
       `KB_EMBEDDER_REVISION`, the same for the reranker, below);
     - port `test_handlers.py`, `test_worker.py` and the smoke script
       (`scripts/smoke_test.py`, `test_smoke_script.py`) to `InMemoryIndex` and
       `FakeDenseEmbedder`.
  2. **The old preparation sizes in words** with `WordTokenizer` (section 6, "Chunk length
     and the models"), so it needs no model's tokenizer:
     - `KB_CHUNK_TOKENS` becomes `KB_CHUNK_WORDS` (a new name, since the unit changes);
       about 450 words keeps today's size (512 bge-m3 tokens at 1.10 tokens per word);
     - `PreparationSettings` drops the embedder identity, and the index job drops its
       "chunks sized for this embedder" check;
     - the recorded chunker settings name the tokenizer (`"tokenizer": "words"`), so a
       version sized in tokens and one sized in words differ for `reprepare --stale`;
     - `WordTokenizer`'s docstring no longer says "not for production".
  3. **Move the index to a new collection:** `QdrantIndex.open` refuses the old payload
     layout, so the new code writes to a new `KB_QDRANT_COLLECTION` and every active
     document needs an index job. Prepared output is unchanged: only re-embedding.
  4. **Search** (build step 4, server build step 5; built): the validity adapter (a hit is
     kept when its document is active and its version is `indexed_version`, one query per
     gate), `SearchService` holding the statement prepared at startup and passing each
     asker's access filter as `where`, a test of that filter for each kind of asker,
     `POST /search`, and `HuggingFaceReranker` from a reranker setting. Still to do: the
     import-boundary check (only the wiring builds an `Engine`).
  5. **Evaluation** (designed, section 13; next): hit rate and MRR on a labelled question
     set. The old/new gate was dropped (2026-12-09): the old pipeline won't be used
     again, so it was deleted without one, and the numbers start from the new engine.
     The question types
     (`evaluation/questions.py`), the filter matcher (`filters.build_chunk_matcher`), the
     quote judge (`evaluation/judges/`), the quote occurrences
     (`evaluation/occurrences.py`), the runs (`evaluation/runs.py`), `Assessment` and the
     evaluator's pooling (`judge_top_chunks`), the scorecard (`evaluator.score`, its
     metrics with a cut-off and a graded unit, `for_tag` and `tags`) and the comparison
     (`evaluator.compare`) are built; next, the baseline on the real question set,
     abstention, then the stage metrics.
  6. **Delete** (built 2026-12-09): `document_processor.retrieval`, `integrations/`
     (`huggingface`, `qdrant`), their tests (`tests/retrieval`, `tests/integrations`),
     the framework's `huggingface`, `embedding` and `qdrant` extras,
     `scripts/try_search.py`, `scripts/pin_model.py` and
     `scripts/check_huggingface_tokenizer.py`. The server's `worker` extra is
     `kb-server[models]`, whose `salemdex-retrieval[huggingface,qdrant]` brings the
     models and Qdrant; preparation needs no extra. `backend-design.md` sections 1, 3, 8
     and 15 updated.

  Decisions needed on the way:
  - **What identifies a model in provenance. Decided and built (2026-12-09):** the
    app declares it, as a hub id and a full commit hash, and the loader enforces it. The
    Hugging Face adapters take `revision` (a commit, branch or tag; `None` for the
    default branch), pass it to sentence-transformers, and refuse it with a local folder,
    whose revision sentence-transformers would silently ignore. The server requires a
    full commit hash (`KB_EMBEDDER_REVISION`, `KB_RERANKER_REVISION`, checked when
    `Settings` load) and records `huggingface:<hub id>@<commit>`. Why not an identity
    on the protocol: section 6, "Embedders". Deployments run with `HF_HUB_OFFLINE=1`
    (backend design, section 3).
  - **How to re-index into the new collection** (step 3): a one-off command now, or
    server build step 8's re-index early.
  - **Reference keys:** the old index stored `reference_keys` (`address_keys` in
    `retrieval/reference.py`), and `ChunkFilter` could filter by them; evaluation grades
    by quote, so it doesn't need them (section 13). Leaning: keep them, since the lookup
    source (section 6, "Lookup sources") needs normalized keys to match exactly; add a
    `Many(str, indexed=True)` field to `KbChunks` and move `address_keys` into the app
    (its key format is the domain's), not the framework.
- Decided: evaluation lives in salemdex, and the app supplies the questions and the
  corpus (section 13).
- Decided, built when needed: a limit on `merge` (when fusing deep lists leaves too many to
  rerank), resolving sources for generated entries, a statement-level filter
  (`.where(…)`, ANDed with each run's), `expand`, query transforms, the trace (sections 5
  and 6).
- Later, when a caller needs it: filtering by chunk ids.

The project is named **Salemdex**. This engine is its first package under that name,
`salemdex-retrieval` (section 10).

## 1. The problem

The project is a knowledge base: a product whose answers must be **accurate** and **safe**.
Every answer is built from what search returns, so search is where both are won or lost:

- An answer can't be better than its evidence, so search caps accuracy.
- An answer can only reveal what search gave it. If search returns only what the asker may see,
  everything built on top is safe without checking again.
- Evidence must be checkable: each passage is the source's own words, traced to its source.

Retrieval patterns range from one vector search to agentic loops. Hard-wiring one of them means
rewriting search for the next. The current framework API also has these problems:

- A filter can't OR across fields ("my groups OR my managed collections").
- There are two filter mechanisms: fixed fields (`document_ids`, `chunk_keys`, `reference_keys`)
  and `attributes`.
- `search_chunks` takes 11 parameters, mixing tools and settings. `limit` and `rerank_depth` are
  coupled through `max()`.
- `ChunkFilter()` means everything. Removing a document is `replace_document(id, [], [])`.
- Ids are `str`, which already caused a UUID bug.
- Reading the index needs the private `_payload` module and an embedder identity.
- Indexed attributes are declared in two places (`QDRANT_INDEXED_ATTRIBUTES` and the chunks).

## 2. Search in its most basic form

```text
search(question, asker) → passages, best first
passage = the source's own words + where they come from (document, version, location) + rank
```

| # | Property | Kind |
|---|---|---|
| 1 | **Allowed:** only what the asker may see; hidden things leave no trace, not even in counts | guarantee |
| 2 | **Current:** nothing deleted; one whole version per document, never a mix | guarantee |
| 3 | **Faithful:** the text is exactly the source's, traceable to document, version, location | guarantee |
| 4 | **Ranked:** what most likely answers the question comes first | quality |

**Guarantees** always hold, are tested as yes/no, and are never traded for quality. **Quality**
is measured (hit rate, MRR) and tuned. This split drives the whole design.

Conceptually there are two steps: **narrow** (what this asker may see, now) and **order**
(relevance, keep top k). Everything else refines one of the two, or sits above search.

## 3. The basic pipeline

```text
request: question, asker, scope?, k
│
├─ 1. Encode         question                      → query vectors (dense, sparse…)
├─ 2. Allow          asker, scope?                 → filter
├─ 3. Retrieve       query vectors, filter, depth  → candidates: chunk + index score
├─ 4. Confirm        candidates                    → candidates still current
├─ 5. Rerank         question, candidate texts     → candidates reordered + rerank score
└─ 6. Cut & shape    candidates, k                 → passages: text, source, score
```

- 1 and 2 are independent.
- 4 runs before 5: no reranking of candidates about to be dropped.
- The filter runs inside the index. Why: filtering afterwards loses results and reveals hidden
  hits. The index applies access; the database confirms currency.
- Step 2 is the app's: it builds the filter from the asker. The framework requires a filter
  on every run and applies it inside every source, without knowing it holds access
  (section 6, "The guarantee slots").
- **One score per passage:** from the last stage that ordered the candidates (rerank if present,
  else the index or fusion score). Comparable only within one response. Why: scores from
  different stages, or different questions, aren't on the same scale.

## 4. Fixed frame, pluggable stages

Only the quality stages are pluggable. Why: if every stage can be swapped, a plugin can break a
guarantee (e.g. an "expand to related chunks" stage that pulls in chunks the asker can't see).

```text
fixed frame (always runs, can't be removed)     pluggable inside it
─────────────────────────────────────────────    ──────────────────────────
allow    → every candidate source gets the filter  query transforms
confirm  → current check on whatever comes out     sources, merging
faithful → passages carry source text + origin     reranking, expansion, pruning
```

### Stage kinds

| Kind | In → out | Examples |
|---|---|---|
| query transform | question → queries | rewrite, multi-query, HyDE, decomposition |
| source | query, filter → candidates | dense, sparse, keyword, generated entries |
| merge | candidate lists → candidates | RRF, union |
| expand | candidates, filter → candidates | linked chunks; neighbours are a `Take`'s window instead (section 6, "Windows") |
| rerank | question, candidates → candidates | cross-encoder, LLM judge |
| prune | candidates → candidates | dedupe, threshold, diversity |

Every stage that adds candidates or text (source, expand, a `Take`'s window) receives
the filter. The framework fixes
*where* the guarantees apply. The app decides *what* they mean (section 6): to the framework,
"allow" is a filter each run must be given; that it holds access is the app's meaning.

## 5. Statements and prepared statements

**A statement describes a search; the engine prepares it once; the prepared statement runs
it for each question.** Like a prepared statement in SQL, with three fixed slots: the
question, the limit and the filter.

```text
engine   = Engine(validity=validity,
                  indexes={"chunks": index},   # its scans: "dense", "sparse" (its vectors)
                  rerankers={"cross_encoder": cross_encoder})
stmt     = (search("chunks")
            .retrieve(scan("dense", depth=50), scan("sparse", depth=50))
            .merge(Rrf()).rerank("cross_encoder").take())
prepared = engine.prepare(stmt)                                     # once, at startup
passages = prepared.execute(q, limit=10, where=access)    # each search
```

- **A statement holds no question and no limit.** They change with every search, while how
  to search doesn't. Why: one statement then serves every question, can be named, logged and
  compared, and isn't rebuilt per request. Anything else that must vary per search is
  another statement, not another slot.
- **A statement names what it uses; the engine holds it.** The app registers its indexes
  and its rerankers on the engine under names; each index gives its scans, one per
  vector and per lookup, named after them (section 6, "One set of embedders for writing
  and searching"). The statement names them: `search("chunks")`,
  `scan("dense", depth=50)`, `.rerank("cross_encoder")`.
  Names are stripped, and a scan's name is also what each candidate's trail calls it.
  Why:
  - a statement holds no objects, so it can be logged, compared and replayed;
  - one built at run time (from config, by an agent) can name only what the app registered;
  - code holding a statement can't reach an index through it (section 11).
  - Name by role, not model (`"cross_encoder"`, not `"bge"`): changing the model then
    leaves every statement, and every log of one, true.
  - Rejected: a resolved twin of each stage holding the objects. It doubles the stage
    classes only to hide what a frozen, private registry already hides.
- **A statement names its index, as SQL's `FROM` (SQLAlchemy's `select(table)`)**
  (built 2026-11-27). Scans belong to the index whose chunks they return, and hold no
  index themselves. Since 2026-12-09 the index gives them (its vectors and its
  `lookups`), where at first they were registered with it in a `SearchableIndex`:

  ```python
  index = QdrantIndex.open(
      schema=KbChunks,
      client=client,
      collection="kb_chunks",
      embedders={KbChunks.dense: bge},
      lookups={"lookup": parse_reference},
  )
  engine = Engine(
      validity=validity,
      indexes={"chunks": index},
      rerankers={"cross_encoder": cross_encoder},
  )
  search("chunks").retrieve(scan("dense", depth=50), scan("lookup", depth=20))
  ```

  - **The rule "a statement's candidates are chunks of one index" (section 6, "Several
    indexes") is the registry's shape, not a check:** sources on two indexes can't be
    written in one `Retrieve`. The failure becomes "index 'chunks' has no scan
    'dense'; its scans: …".
  - **The candidates' index is the statement's `FROM`:** `prepare` reads it, a window's
    fields are checked against its schema, and nothing derives it from the sources.
  - **Each index is stated once,** where it's registered, not in every scan.
  - **What's planned has a place:** a resolving source is registered under its target,
    holding the entries index inside it; a scope step names its own index
    (`.scope("summaries", …)`); a union combines statements with their own `FROM`.
  - **Scan names are scoped by their index,** so two indexes may each have a "dense".
  - **A scan, not a source:** a scan is one way of reading candidates from an index
    (a vector, or a filter parsed from the question), as in a SQL query plan ("Index
    Scan"); it holds no index. An index read by one of its scans is a source of
    candidates. Rejected: keeping `VectorScan` for a part that no longer finds
    anything alone, and "declaration", which the schema already means (`Dense`,
    `check_declares`).
  - Rejected: `search(KbChunks)`, naming the schema. It would let stages check fields as
    the statement is built, but two indexes can share a schema (the old and new
    collections in a migration), so a schema doesn't say which to search.
  - Rejected: keeping the flat `sources={…}`, each source holding its index. The rule
    is then a check that copies agree, and the statement never says what it searches.
- **Preparing checks once, against the engine.** `prepare` replays the statement (below),
  then checks that the index, every source on it and every reranker it names are
  registered, and that no vector is searched twice, even under two names (with
  rewrites: the same inside every branch of a union, and no two identical branches;
  "Branches and rewrites"). Every
  failure is a `StatementError`. Why once: a wrong statement fails at startup, before any
  model is called, and each run then checks only its own inputs.
- **Only `prepare` builds a `PreparedStatement`** (parse, don't validate: holding one proves
  the checks ran). Calling the class raises `TypeError`; `prepare` uses a private
  `_create`. It's a plain class with slots, not a dataclass, refusing changes, and its
  `statement` is a read-only property. Why: an assignment or `dataclasses.replace` would
  give a "prepared" statement that `prepare` never saw. `object.__new__` can still get
  around it; that is deliberate abuse, plain in review.
- **The engine is frozen and keeps read-only copies of what it's given**
  (`MappingProxyType(dict(…))`), so nothing registered changes under a prepared statement.
  The registry is private, and nothing exposes it.
- **Every run is given a filter** (`where=`; `Everything()` searches every chunk), checked
  against the schema of every index the statement searches before any model is called.
  The framework calls it a filter, not access: what it holds is the app's (section 6).
- **Rejected: a `Session`** binding an access filter for one asker, opened from the engine
  (`engine.session(access=…).execute(statement)`, the first design). The session's "access"
  was only a filter that conventionally held access; nothing in the framework depended on
  that, so the idea leaked from the app into the framework. A required `where` on each run
  gives the same guarantee, a filter in every source, with one concept fewer.
- **Type-state builder:** each method returns a type that offers only the steps allowed
  next, so mypy checks the order:

  ```text
  search(index)                                      → Query
  Query          → .retrieve(source)                 → Candidates
  Query          → .retrieve(a, b, …)                → CandidateLists
  CandidateLists → .merge(fusion)                    → Candidates
  Candidates     → .rerank(name) (later .expand() .prune()) → Candidates
  Candidates     → .take(window=None)                → Statement   (complete)

  built, with rewrites ("Branches and rewrites" below):
  Query          → .with_single_query(rewritten_by=…) → Query (its scans read the first text)
  Query          → .with_multi_query(rewritten_by=…)  → MultiQuery (several texts)
  MultiQuery     → .retrieve(a, …)                   → CandidateLists (always, even one scan)
  union(a, b, …), each Candidates | CandidateLists  → CandidateLists (one index)
  ```

  - **A state is named after what it guarantees,** so later steps only add. `Query` means
    exactly one query flows, which is why one source gives one list; several texts
    arrive with `with_multi_query`, and its `retrieve` always gives lists to merge.
  - **"Query", not "question", for what is searched** (renamed 2026-11-30): a person
    may ask a question, make a request or type a few keywords, and retrieval's word for
    all of them is a query. It is also the word the search side already used
    (`embed_queries`, `DenseQuery`). Evaluation keeps `Question`: an item of a labelled
    question set, holding a query's text with its key points.
  - **Several lists must be merged before anything else.** `CandidateLists` offers only
    `merge`, so mypy refuses `retrieve(a, b).rerank(…)`.
  - **The complete state is `Statement`, the only state `prepare` accepts.** SQL's word for
    a complete command one prepares. Why not `Search` (the first name): beside the
    `search()` builder and `Index.search`, a third "search" would read poorly.
  - **States are siblings over a private base** holding `stages`. Why: a state subclassing
    another would be accepted where the earlier one is expected.

- **A statement built at run time is replayed through the steps.** `replay(statement)`
  starts again from `search()` (with the statement's index, once a statement names one:
  every state then holds it beside its stages) and takes one step per stage. Each (state,
  stage) pair must be a step that state offers, and the last state must be a `Statement`; anything else
  raises `StatementError` naming the stage's position. `prepare` keeps the replayed
  statement, and that is what runs.
  - Why: the order rules then live once, in the steps. A separate check over the whole
    tuple ("first a retrieve, a merge exactly when…, one take at the end") would encode the
    same state machine twice, and the copies would drift. A new step is one method and one
    `case`.
  - Why not in `Statement.__post_init__`: replaying ends with `take()`, which builds a
    `Statement`, which would replay again.
  - **Every bound limits what a stage keeps, never what it reads:** a source's `depth`, a
    run's `limit` (later a merge's). Each is "at most" (a source can return fewer hits, the
    filter and validity remove more), and none is compared with another: a loose statement
    isn't a wrong one.
  - **A rerank scores every candidate it receives,** so its cost is set by the stages before
    it: the source's `depth`, or after a merge the union of the sources' lists. Why: the
    usual convention for rerankers (Cohere's and LlamaIndex's score everything they're given),
    and a number on the rerank would be the one bound on input, reading as "depth" beside
    the sources' output bound. Search engines' alternative, a window of the top N to rescore
    (Elasticsearch's `window_size`, Vespa's `rerank-count`), returns as an output bound on
    `merge` when fusing deep lists leaves too many to rerank.
- **Each run checks its inputs where they enter:** the question is stripped and refused when
  empty, the limit must be a positive `int` or `None`, and the filter must be a `Filter`
  fitting every searched schema; all before any model is called or any index is read.
- **`limit=None` keeps every candidate past the final gate, uncut** (decided
  2026-12-07): `execute(query, *, limit: int | None, where)`, the parameter still
  required, so a server chooses its number and mypy holds it to that. As in
  SQLAlchemy, where `Select.limit(None)` removes the limit. Evaluation's runs ask for
  it. Replacing `PreparedStatement.max_candidates` (built 2026-12-02), a number worked
  out from the statement only to be at least the candidates a run could find: its one
  reader wanted no cut, every technique widening the search (multi-query,
  decomposition, later following links and generated entries) needed its own counting
  rule, and a count too low silently cut evaluation runs, hiding chunks the rerank left
  low. The candidates are already in memory when `Take` cuts them, so no limit costs
  nothing the run didn't hold. The rule taken from it: **count ahead only what must be
  decided ahead.** Depths and `max_queries` bound a search's cost, so they're
  settings; how many candidates came back is a fact the run already knows.
- **Rewrites keep the same split (designed, "Branches and rewrites" below):** the
  statement names the rewrites, the run holds the texts they produce, and the result
  returns those texts, each `Found` naming which text found the candidate. Why: a
  rewritten question is per-run data, like the question itself.
- **Immutable and generative:** each method returns a new statement. Statements are data: they
  can be inspected, logged as provenance and replayed.
- **The question never enters a statement,** so a logged statement can't reveal what an
  asker is after. Auditing questions is the app's choice: it stores them under its own rules
  (access, retention). The trace (planned: plain data per stage, ranked ids and scores, drop
  counts, durations), like the trail, holds no text.
- **Composite stages:** a stage can contain stages (a merge over several sources, a union
  holding its branches' chains). That gives a
  tree, which covers fan-out and fan-in. There is no free-form graph of untyped nodes. Why: it
  would lose strict typing and make the guarantees hard to prove.

### Branches and rewrites (designed 2026-11-30)

People ask in everyday words, and regulations answer in legal ones: "can the company fire
me while I'm pregnant?" against "người sử dụng lao động không được đơn phương chấm dứt
hợp đồng lao động với lao động nữ mang thai". BM25 misses, and the dense model only partly
bridges the gap. An LLM can write the search another text: a passage in the corpus's style
(HyDE), several rewordings (multi-query), or a clearer question. The question as asked
should still be searched beside it, so a bad rewrite only adds candidates.

A rewrite added to the chain (`.retrieve(…).rewrite("hyde").retrieve(…)`) reads as a
sequence but means parallel branches, and suggests the rewrite reads the first retrieve's
results. So branches are visible at the call site, and each branch is an ordinary chain:

```python
chunks = search("chunks")  # states are immutable: name the start once, reuse it
asked = chunks.retrieve(scan("dense", depth=50), scan("sparse", depth=50))
clarified = chunks.with_single_query(rewritten_by="clarify").retrieve(scan("dense", depth=50))
hyde = chunks.with_single_query(rewritten_by="hyde").retrieve(scan("dense", depth=50))

statement = (
    union(asked, clarified, hyde)  # every branch's lists, side by side
    .merge(Rrf())
    .rerank("cross_encoder", query_rewritten_by="clarify")
    .take()
)

# a branch is a statement on its own: the linear form needs no union
chunks.with_single_query(rewritten_by="hyde").retrieve(scan("dense", depth=50)).rerank("cross_encoder").take()

# merging inside a branch weighs it: the question as asked counts once here, not twice
union(asked.merge(Rrf()), hyde).merge(Rrf())

# multi-query: several texts, one list per text per scan
chunks.with_multi_query(rewritten_by="rewordings").retrieve(scan("dense", depth=30))

# retrieve with the words as asked, judge against a clearer question
(chunks.retrieve(scan("dense", depth=50), scan("sparse", depth=50)).merge(Rrf())
    .rerank("cross_encoder", query_rewritten_by="clarify").take())
```

```text
union(
 ├─ search("chunks")                               ┬─ dense  (50) ─┐
 │                                                 └─ sparse (50) ─┤
 ├─ search("chunks").with_single_query(clarify) ── dense  (50) ─┤
 └─ search("chunks").with_single_query(hyde) ───── dense  (50) ─┤
)                                                                  └─ merge(Rrf()) → rerank (against clarify) → take
```

- **A rewrite is registered by role, and named by statements,** as a reranker is:
  `Engine(…, query_rewriters={"hyde": …, "rewordings": …, "subquestions": …})`, with an
  empty default so every `Engine(…)` call written before keeps working. The prompts are
  the app's, in its language; the framework knows a question in, texts out.
- **One rewriter protocol** (decided 2026-12-04, replacing two protocols in two
  mappings, built 2026-12-01 and 2026-12-02; built 2026-12-06):

  ```python
  class QueryRewriter(Protocol):
      @property
      def max_queries(self) -> int: ...          # the most texts kept; 1 for one text
      def rewrite(self, query: str) -> Sequence[str]: ...   # the main text first

  query_rewriters = {
      "hyde": LlmQueryRewriter(llm=llm, system_prompt=HYDE, max_output_tokens=400, max_queries=1),
      "rewordings": LlmQueryRewriter(..., system_prompt=REWORDINGS, max_queries=4),
      "subquestions": LlmQueryRewriter(..., system_prompt=SUBQUESTIONS, max_queries=4),
  }
  search("chunks").with_single_query(rewritten_by="hyde")                # its first text
  search("chunks").with_multi_query(rewritten_by="rewordings")    # merges the texts
  fan_out(statement, query_decomposed_by="subquestions")          # searches each apart
  ```

  - **A rewriter turns the query into texts; the step decides how they're used:**
    searched with (`with_single_query`, the first text), merged (`with_multi_query`),
    searched apart and grouped (`fan_out`). A single rewrite is a multi-query rewrite of one
    text, and a decomposer is a rewriter whose texts a step keeps apart. Why: the split
    made the app learn and register a mapping and a cap for every way texts are used
    (`multi_query_rewriters`, `max_multi_queries`, and for decomposition
    `query_decomposers` and `max_decomposed_queries`), and each kind needed its own
    adapter and a name check across kinds. Now the app registers one mapping, and a
    new way to use texts is a new step, not a new protocol.
  - **The texts come in order of preference, the main one first** (decided
    2026-12-04): the protocol's contract, which the app's prompts ask for ("the most
    likely reading first"). Decomposed queries are shown in that order, and a step
    reading one text reads the first.
  - **Any step takes any rewriter** (decided 2026-12-04): `with_single_query` and a rerank's
    `query_rewritten_by` read the first text, whatever `max_queries` is; `prepare`
    checks only that the name is registered. Why: refusing `max_queries > 1` there
    guarded one misuse (one sub-question searched as the whole question) of the kind
    already accepted below, at the cost of a rule, and it kept one rewriter from
    serving two steps: a `"rewordings"` call can feed a `with_multi_query` branch and
    give a rerank its first rewording to judge against, one LLM call per search. The
    cost: a `with_single_query` on a rewriter of `max_queries` 4 makes the model write three
    texts nothing searches; they're still on the result. Rejected: the startup check
    (first decided the same day).
  - **The engine normalizes every reply** (decided 2026-12-04): it strips each text,
    drops empty ones and duplicates, and keeps the first `max_queries`. Nothing left
    is a failed rewrite (`"error"` in `failed_rewrites`), falling back like a
    `RewriteError`. Only a code bug raises: a value that isn't a sequence of `str`, or
    a bare `str`. Why: a reply's count and contents vary from call to call, so
    refusing them made every search depend on the model's behaviour (a fourth text
    under a cap of 3 failed the search, with no fallback); a code bug is
    deterministic, and the first test finds it. Checks that run once, at startup,
    stay strict; checks on each reply forgive what has one safe meaning. Adapters get
    simpler: they parse and raise `RewriteError` when they can't, and an app's own
    rewriter (a pasted list split into lines) returns its texts uncleaned.
  - **No cap on the engine:** the rewriter's `max_queries` bounds a search's work. Why:
    it is the one number the framework reads;
    the engine's cap had to be kept in step with the adapter's ("set both from one
    setting"), and a second cap for decomposition would have doubled that. The prompt
    still states a count, the app's text: build both from one constant
    (`REWORDINGS.format(count=4)` and `max_queries=4`). A model writing more is cut,
    fewer is fine.
  - **One mapping, one namespace:** no name check across kinds.
  - **The cost accepted: a role's intended use lives only in its name.** Nothing stops
    `with_multi_query(rewritten_by="subquestions")`, which merges questions asking
    different things with RRF, `fan_out(…, query_decomposed_by="rewordings")`,
    which runs the whole statement once per near-duplicate, or
    `with_single_query(rewritten_by="subquestions")`, which searches one sub-question as the
    whole question. The split refused these when the
    engine was built; now the steps' docstrings say which kind of rewriter each
    expects, and evaluation catches the effect.
  - Rejected: keeping two protocols (`rewrite() -> str` and `rewrite_into_queries()`),
    which checked the count by type and the intended use by mapping, at the cost of a
    mapping, a cap and an adapter per kind, and a name check across them; telling the
    kinds apart by `isinstance` on one mapping (a runtime-checkable protocol checks
    only that a method's name exists).
- **Each rewriter runs at most once per query it reads,** however many branches and
  reranks name it: the run computes the texts of every rewriter the statement names,
  and every stage reads them from there, beside the question as asked. Why: several
  branches naming `"clarify"` share one LLM call and its texts, and the result has one
  entry per name to report. With `fan_out`, the decomposition runs once on the
  query as asked, and a rewriter inside the wrapped statement once per decomposed
  query, each a different input. A text first needed at a rerank can be computed while the scans run.
  `prepare` collects the names, walking union branches, and the prepared statement
  keeps them: they depend on the statement only, never on the query, and a rewriter
  registered but not named never runs.
- **A branch is an ordinary chain:** any chain ending in `Candidates` or `CandidateLists`,
  started by `search(…)`, with any stage a chain may have (merge, rerank). A branch alone
  is a statement; a union can be a branch of another union, its lists joining the outer
  one. A `Statement` is not a branch: `take` ends a statement, and `union` doesn't accept
  one. Why: composition with nothing doubled; every step exists once, and `union` arrives
  at the existing `CandidateLists`, so its `merge` is the one already there.
  - Rejected (earlier the same day): a branch limited to one text and one retrieve, with
    its own states (`with_query()` as a top-level function → `BranchQuestion`,
    `.retrieve` → `Branch`, which only `union` took). Every step allowed in a branch
    needed a twin signature returning the branch's state, so the design only looked
    composable, and allowing a rerank in a branch would have doubled every method.
  - The cost: a stage inside a branch runs per branch. Three branches reranking 50
    candidates each score 150 pairs before the union merges. The caller chooses it, and
    the call site shows it.
- **`with_single_query(*, rewritten_by)`, a method on `Query`, returning `Query`:** the
  chain's scans read the rewrite's text (its first, since 2026-12-04) instead of the
  question as asked. A chain without
  the step reads the question as asked.
  - It can return `Query`, the same state, because `union` is not a method: nothing
    meaningless (`.with_single_query(…).union(…)`) can follow it.
  - One text per chain: a second `with_single_query` (or a `with_multi_query` after it) is
    refused when the chain is built (`StatementError`: a wrong order, not a wrong
    value), since `self.stages` shows a text was chosen. Why: two meanings, and both
    break something. "The last one wins" leaves a step that still calls its LLM and
    is logged but does nothing; "HyDE on the clarified text" gives one name two texts
    in a run, so the result, the trail and `query_rewritten_by=` would be ambiguous.
    Refusing can be lifted later without changing a working statement; allowing can't
    be narrowed.
  - It adds a stage, `WithSingleQuery(rewritten_by)`, which finds nothing itself: everything a
    step says must be in `stages`, or `replay`, `str()` and `prepare` can't see it.
  - Inside, the text is a closed union, `AsAsked | Rewritten(rewriter)`, which `Found`
    records for every candidate as `Found.query` (settled 2026-12-01; with `fan_out`,
    `AsAsked | Decomposed | Rewritten`, "Trail labels under `fan_out`" below).
  - **Named `with_single_query`** (renamed from `with_query`, decided 2026-12-04,
    built 2026-12-06): any rewriter may be named, and the step searches with its first text, so
    `with_query(rewritten_by="rewordings")` didn't say whether one rewording or all
    were searched. "Single" says one, and pairs with `with_multi_query`: the count is
    in the name of both steps. Which one, the first (the main text, by the protocol),
    the docstring says. Rejected: `with_first_query` (exact, but odd for a rewriter of
    one text, and no partner for `with_multi_query`); `with_query(first_of=…)`
    (drops the `rewritten_by=` the steps share); `with_main_query` (read as the
    question as asked). The rerank's `query_rewritten_by=` keeps its name: a rerank
    judges against one query by nature; its docstring says it reads the first text.
  - `rewritten_by` names what was done to the question; `rewrite=` would read as an
    action ("rewrite into hyde").
  - `with_` also reads as SQL's `WITH`: a branch is close to a common table expression.
    In Python `with_` can mean "a copy with one thing changed" (`Path.with_name`); the
    docstring settles it.
  - Rejected: `rewrite="as_asked"`, a magic name in the rewriters' namespace that reads as
    a rewrite which doesn't happen; `query()`, which clashes with the `Query` state;
    two functions (`as_asked()`, `rewrite(name)`), passed over for one entry point.
- **`with_multi_query(*, rewritten_by)` for a rewrite giving several texts** (multi-query;
  built 2026-12-02), returning `MultiQuery`, whose only step, `retrieve`, always gives
  `CandidateLists`. Why: one text and one scan give one list (`Candidates`, so `rerank`
  may follow) and several texts give several (`CandidateLists`, so `merge` must). The
  statement holds only a name, so the type-state can't tell which unless the statement
  says it: `with_single_query` reads one text, the first, and `with_multi_query` all of them,
  whatever rewriter each names (until 2026-12-04, `prepare` checked the mapping the
  rewriter was registered in).
  - **The state is `MultiQuery`** (settled 2026-12-02): "multi", like the rest of the
    step's names, and not `Queries`, one letter from `Query` (the reason `with_queries`
    was dropped).
  - **A retrieve gives one list per text and scan, text by text,** flat. Why flat:
    `merge` weighs every list as one vote and `union` already sets lists side by side,
    and `Found` records both the scan and the text, so nesting would only make every
    reader flatten. All the texts' chunks are gated in one validity call per retrieve.
  - **Each text is labelled `Rewritten(rewriter, position)` in `Found.query`,**
    `position` counted from 0, so `rewrites[rewriter][position]` is the text; a
    single text has position 0. Built as `MultiRewritten(rewriter, position)` beside a
    positionless `Rewritten`, which kept a meaningless 0 off single rewrites; merged
    with the one protocol (2026-12-04), since a rewrite is no longer of one kind or the
    other. `with_single_query` and a rerank read position 0, the first text, of any
    rewriter.
  - **A cap on texts, declared by the rewriter** (`max_queries`; until 2026-12-04 the
    engine's `max_multi_queries`, 5 by default). Every text costs a search of each
    scan after it, so a search's cost needs a bound known before it runs. Why not the statement (`with_multi_query(…, at_most=3)`):
    how many texts come back is the prompt's choice, so a statement's cap could only
    cut texts the model already wrote, and two branches naming one rewriter with
    different caps would contradict the one run per search. For another count,
    register another adapter under another name. A reply with more texts is cut by
    the engine, keeping the first (decided 2026-12-04, replacing a `ValueError`: a
    model's count varies by call, and failing the search for it made apps brittle).
  - **A lookup scan after `with_multi_query` is allowed** (decided 2026-12-02). It
    parses each text, so texts naming the same reference give the same list, counted
    once per text in a merge; texts naming different references give different lists,
    real evidence. A weak statement, not a wrong one, like a rewrite searched without
    the query as asked: the engine runs what the statement says, and evaluation judges
    it. The docstring advises putting a lookup in a branch on the query as asked.
    Rejected: refusing it in `prepare`, which assumed every rewording keeps the
    reference, and would have been inconsistent with `with_single_query`, which already lets a
    lookup read a rewrite; collapsing equal parsed filters inside a retrieve, a rule the
    call site wouldn't show. A test pins the duplicate lists, so changing it is
    deliberate.
  - Named `with_multi_query` (renamed from `with_queries`, 2026-12-01): every rewrite
    is a variation of the query, so what tells the two steps apart is how many texts
    come back, which the rest of the code said with "multi" (`MultiQueryRewriter`,
    `multi_query_rewriters`, `multi_rewrites`, until the rewriters were unified). It is
    also the technique's usual name. Rejected: `with_queries`, one letter from
    `with_query` (now `with_single_query`) and as true of decomposition (`fan_out`);
    `with_query_variations`, since a single rewrite is a variation too.
- **`union(first, second, /, *more) → CandidateLists`, a top-level function** taking
  `Candidates | CandidateLists`, as SQLAlchemy's `union_all(s1, s2)`; each branch names
  its own `FROM`, as in SQL.
  - **Each branch adds the lists it ends with:** a `Candidates` branch one, a
    `CandidateLists` branch all of its lists, unmerged. So merging inside a branch is how
    it's weighed: `asked` with two scans adds two lists (two votes in RRF), and
    `asked.merge(Rrf())` adds one. No `weights=` parameter; the docstring must say it,
    since it's easy to miss.
  - **At least two branches:** a union of one reads wrong, and one branch is a statement
    on its own.
  - **One index:** `union` refuses branches searching different indexes when it's built
    (`StatementError`, like identical branches: the statement is wrong as a whole), and its result carries that index. Why: four things assume one.
    `merge` keys candidates by chunk id, unique only within an index (two indexes chunked
    differently give the same `uuid5(document_id, "version:position")` to different
    texts, and RRF would fuse them, keeping one text and both scores); `take`'s window
    reads one index; `where` is checked against one schema; the state holds one index.
    The uses of several indexes have other homes (section 6, "Several indexes"); lifting
    the rule is federated search.
  - **`union`, not `union_all`:** a deduplicating union would have no use. A chunk in
    several lists is evidence, which RRF rewards; combining duplicates is `merge`'s job
    (`GROUP BY` chunk id, RRF the aggregate). In SQL terms each branch is a subquery and
    `union` a `UNION ALL`; the docstring says the lists are kept as they are.
  - **No two identical branches** (the same text and the same stages): the same list
    twice would count double in RRF. Today's check inside a retrieve (no vector searched
    twice) stays, applied in every branch. Leaning: nothing narrower, since with stages
    in branches `dense → rerank A` beside `dense → rerank B` can be meant.
- **`rerank(name, *, query_rewritten_by=None)`: which question the reranker judges
  against,** named; as asked by default, so `rerank("cross_encoder")` keeps its meaning.
  Why: a search text (HyDE's passage, rewordings) isn't a question to judge relevance
  against, but a question rewrite (clarifying, correcting) is a better one when the
  question as asked is badly phrased. Scope comes from the name, not the step's position.
  - **The default is the question as asked everywhere,** inside a rewritten branch too:
    `chunks.with_single_query(rewritten_by="hyde").retrieve(…).rerank("cross_encoder")` judges
    against the question as asked, not HyDE's passage. Why: a default meaning "the chain's
    current text" would change with what's upstream, failing the call-site test, and would
    have no single meaning after a union or a `with_multi_query`. The docstring names this
    case, since it's where a reader would guess wrong.
  - **A rerank may read a rewrite no branch retrieves with.** The rewriter runs because
    the statement names it, and the reranker scores (rewritten question, chunk) pairs.
    Why: retrieval needs recall, and the words as asked (an article number, a term the
    sparse scan matches) are often safer to search with; reranking needs a clear question
    to judge against. Requiring a branch to read the rewrite would force a scan nobody
    asked for, adding latency and a list to the RRF.
  - `prepare` checks every rerank, inside branches too: it refuses a rewrite that isn't
    registered or that gives several texts (a cross-encoder scores one question against
    each passage). It allows reranking against HyDE's passage: defined, though a
    cross-encoder trained on (question, passage) pairs probably does worse on (passage,
    passage); evaluation judges.
  - Rejected: a boolean, original or rewritten, which is ambiguous once a union holds
    several rewrites; a separate statement-level step for question rewrites, which would
    be the same idea under two names.
  - The cost of a question rewrite: what reads it has no fallback, so a misread question
    misleads the rerank (and later the answer). Keep a branch on the question as asked,
    and compare on questions tagged as badly phrased (`for_tag`).
- **Texts on the result, names in the trail.** The rewrites' texts, by name, are on
  `SearchResult` beside the question as asked, including a text only a rerank read. The
  trail holds names, ranks and scores so it can always be logged: `Found` records which
  text found a candidate, and the rerank's entry which question it read.
  - Built as `rewrites` (name → text), `failed_rewrites` (name → why it failed, of
    either kind: `"late"`, `"refused"` or `"error"`; a set of names until 2026-12-03)
    and `multi_rewrites` (name → texts, in the order `MultiRewritten.position` counts).
    With one protocol (2026-12-04): `rewrites` (name → texts, a tuple, in the order
    `Rewritten.position` counts; one text for a rewriter of `max_queries` 1) and
    `failed_rewrites`; `multi_rewrites` goes. A failed name isn't in `rewrites`. Why
    the failures apart: a reader of them (logging, counting) gets one mapping. Why the reason: each points at a different
    fix (a slow model, too few rewrite threads, unusable output), and codes are safe
    to log. The engine reports them and the app logs them: the package logs nothing.
    The cost: "each name in exactly one of them" holds by construction (both are built
    from one value per run) and by a test, not by type.
  - The texts come from the asker's query and may quote it: log the names, not the
    texts.
- **Each retrieve gates its own chunks, inside a branch as anywhere** ("The guarantee
  slots"), so no chunk reaches a rerank ungated. A union of three branches makes three
  validity calls, small indexed reads beside seconds of models. Why not one call per
  union: it forces a two-phase union (search every branch, gate, then finish each
  branch), and execution would be shaped by the gate instead of the statement; as it is,
  a union executes as each branch's lists side by side, one `case` in the loop
  (decided 2026-11-30). One call per union stays a possible optimisation inside the
  engine, if profiling shows the calls matter: the API doesn't show it.
- **Every branch searches the statement's index:** `union` refuses others, so execution
  reads the index from the statement, and a `Union` stage carries none. Lifting the rule
  (federated search) changes that lookup, and the stage would carry each branch's index.
- **Branches can run in parallel:** none waits on another, so the slowest (a rewrite
  waiting on an LLM) sets the time. The engine's concern; the syntax allows it. The
  rewriters run at once (built 2026-12-03; section 11, gap 5: sync, with threads inside
  the engine); the branches themselves still run one after another, until profiling
  shows the scans matter.
- **`prepare` and `replay` walk the tree:** a `Union` stage holds its branches' chains,
  each replayed and checked as a statement would be, without the `take`. A statement
  starting with a union replays from `union(…)`; `str()` writes it the same way, each
  branch with its own `search(…)`.
- **Parallel decomposition: `fan_out(statement, *, query_decomposed_by)`** (designed
  2026-12-04 as a step, redesigned 2026-12-07 as a function wrapping a finished
  statement; not built). The query is decomposed into queries known up front, and the
  statement runs once per decomposed query, each result kept apart:

  ```python
  chunks = search("chunks")
  asked = chunks.retrieve(scan("dense", depth=30))
  hyde = chunks.with_single_query(rewritten_by="hyde").retrieve(scan("dense", depth=30))
  per_query = union(asked, hyde).merge(Rrf()).rerank("cross_encoder").take()

  statement = fan_out(per_query, query_decomposed_by="subquestions")  # DecomposedStatement
  result = engine.prepare(statement).execute(question, limit=3, where=access)
  for decomposed in result.decomposed_queries:        # DecomposedSearchResult
      decomposed.query, decomposed.result.passages    # an ordinary SearchResult each
  ```

  - **One rule: inside `fan_out`, each decomposed query is the query.** The rest follows
    from what the steps already do: `rerank` and `with_single_query` read the query as
    asked, now the decomposed query; `limit`, `None` included, applies to each one's
    own `SearchResult`. The trail names the decomposed query absolutely
    (`Decomposed`, below), never as `AsAsked`.
  - **Why not `with_multi_query`:** decomposed queries ask different things. RRF rewards
    chunks several lists found, which for them is overlap, not agreement, and one fused
    ranking can fill the limit from one query and miss another. The answer needs
    passages per query, so the result is grouped and nothing is fused.
  - **What it serves:** any query that splits into questions searched apart, each kept
    as its own evidence: sub-questions ("conditions and fees for renewing a licence"),
    a comparison per entity, a pasted list per item (a decomposer needs no LLM), an
    ambiguous question per reading. A lookup inside the statement parses its filter
    from the decomposed query, so "Điều 12 and Điều 15" decomposed per article looks up
    each. Not served: rewordings meant to agree (`with_multi_query`), sub-questions
    formed from earlier answers (the controller, below), queries differing by filter or
    needing different statements (several statements).
  - **A function wrapping a finished statement, not a step** (decided 2026-12-07,
    replacing the step `Query.for_each_query` of 2026-12-04). `fan_out` takes a
    `Statement` and returns a `DecomposedStatement`; `Engine.prepare` is overloaded on
    its argument's type (`Statement` → `PreparedStatement`, `DecomposedStatement` →
    `PreparedDecomposedStatement`), and the second's `execute` returns a
    `DecomposedSearchResult`. Why:
    - **Any statement can be fanned out,** a union with a branch on the query as asked
      included. As a step, a decomposed chain was a straight line (`union` took
      undecomposed branches only), so it couldn't keep that branch: a failed HyDE
      inside left every decomposed query with nothing, worse than not decomposing, and
      the shared deadline made that likely. A union of decomposed branches is no longer
      a feature to build.
    - **No type parameter on the states.** The step needed `Single` / `Decomposed` on
      `Query`, `MultiQuery`, `CandidateLists`, `Candidates`, `Statement` and
      `PreparedStatement`, a TypeVar default (`typing_extensions`, the core's first
      dependency, until Python 3.13), `execute` overloaded on `self`, and every state
      added later carrying the parameter. Plain overloads on `prepare`'s argument need
      none of that, and mypy still refuses `.passages` on a grouped result and a
      decomposed statement where a single one is expected.
    - **Two runtime rules become structure.** "Only first, straight after `search()`"
      held because the decomposer reads the query as asked: now the wrapped statement
      starts from `search()` or `union()` by construction. A second decomposition: the
      function takes a `Statement`, never a `DecomposedStatement` (mypy, and a
      `TypeError` where the input enters, for a statement built at run time).
    - **The wrapped statement is an ordinary statement,** prepared and checked as one,
      and run once per decomposed query by the code that runs any statement.
    - The cost: it reads from the outside in, the decomposition written around the
      statement it runs before.
  - **Named `fan_out(statement, *, query_decomposed_by)`** (decided 2026-12-07). The
    function's object is the statement, but the decomposition acts on the query, so a
    name taking the statement as the object of "decompose" misreads
    (`decompose(statement)`, `for_each_query(statement)`: "each query of the
    statement"). The name says what's done to the statement, run along several paths
    from one query: fan-out, the standard term for one input sent down several paths.
    `query_decomposed_by=` says what was done to the query, as the rerank's
    `query_rewritten_by=` does, and keeps "decomposed", the technique's standard name
    and the word in the result types; "decomposed" rather than "rewritten" says the
    texts are searched apart. A function, as `search()` and `union()` build statements.
    `str()` writes it as called: `fan_out(search('chunks')…take(),
    query_decomposed_by='subquestions')`. The risk accepted: a fan-out is often
    followed by a fan-in (a merge); the return type, and `merge` being its own step, say
    there is none.
    Rejected: `Query.for_each_query(decomposed_by=…)`, the step (above);
    `Statement.for_each_query(…)`, a method on the finished statement, written last
    though it runs first; `DecomposedStatement(…)` as the constructor, not built the way
    statements are; SQL's `lateral`, exact but little known; `per_query(…)`, a phrase
    and a likely variable name; `decompose` and `decomposition`, which say the statement
    is decomposed; `group_by_query`, since SQL's `GROUP BY` collapses rows; `split`,
    `scatter`, `map_queries` and `search_each`, too vague or misread;
    `for_each_part(split_by=…)` and a `QuerySplitter` ("part" and "split" too vague);
    `for_each_subquery`, which clashes with SQL's subquery. For the parameter:
    `decomposed_by=`, which after a statement reads as the statement decomposed;
    `queries_rewritten_by=`, which loses "decomposed" and doesn't say the texts are
    kept apart; `across=`, which on its own doesn't say it names a rewriter;
    `decomposer=`, outside the `…_by` family.
  - **The names:**

    | Piece | Name |
    |---|---|
    | function | `fan_out(statement, /, *, query_decomposed_by: str) -> DecomposedStatement`, naming a rewriter in `query_rewriters` |
    | statement | `DecomposedStatement`: `statement` (the wrapped `Statement`) and `query_decomposed_by`; frozen, compared by value, not a state (no step follows it) |
    | prepared | `PreparedDecomposedStatement`, built only by `Engine.prepare`, as `PreparedStatement` is; `execute(query, *, limit, where) -> DecomposedSearchResult` |
    | result | `DecomposedSearchResult`: `decomposed_queries`, a tuple of `DecomposedQuery(query, result)`, each `result` a `SearchResult`, `Decomposed(rewriter, position)` naming its place; `decomposition_failure`, the decomposer's `RewriteFailure` code, or None when it gave texts |
    | trail label | `Decomposed(rewriter, position)`, a query label beside `AsAsked` and `Rewritten`; `Rewritten.original: AsAsked \| Decomposed` |

    No protocol, mapping, cap or adapter of its own (decided 2026-12-04, first designed
    as `QueryDecomposer`, `query_decomposers`, `max_decomposed_queries` and
    `LlmQueryDecomposer`): the decomposer is a rewriter like any other, with a prompt
    asking for sub-questions (section 5, "One rewriter protocol").

  - **Trail labels under `fan_out`: absolute, never relative to the group** (decided
    2026-12-07). A third query label, `Decomposed(rewriter, position)`, names a
    decomposed query, and `Rewritten` gains `original: AsAsked | Decomposed`, the query
    the rewriter read, `AsAsked()` by default. A passage the HyDE branch found for
    decomposed query 2:

    ```text
    Found(scan="dense", rank=4, …, query=Rewritten("hyde", 0, original=Decomposed("subquestions", 2)))
    Fused(…)
    Reranked(…, query=Decomposed("subquestions", 2))
    ```

    - **Every label means one thing everywhere.** `AsAsked` stays the person's
      question, as its docstring says, and never appears inside a fan-out: there each
      run's query is a `Decomposed`. Why: with `AsAsked` meaning "the query this group
      was run for", a trail read alone (a log line, evaluation's `ReturnedPassage`,
      passages flattened from several groups for an answer) would read as if the
      person's question found the chunk, and every reader would have to carry the
      group beside the trail: knowledge living outside it.
    - **A trail read alone is complete,** in names and positions only, so still safe to
      log. Texts stay on the result, as for rewrites: `Rewritten(r, p, original=AsAsked())`
      → `result.rewrites[r][p]`; `Decomposed(r, p)` →
      `result.decomposed_queries[p].query`; a rewrite of a decomposed query →
      `result.decomposed_queries[p].result.rewrites[r][…]`.
    - **One level of nesting, by construction:** `fan_out` can't wrap a decomposed
      statement, so `original` is `AsAsked | Decomposed`, never a chain.
    - **Inside the engine:** each run gets its query's label beside its text, where it
      writes `AsAsked()` today: a plain search passes `AsAsked()`, the fan-out's
      internal entry `Decomposed(name, position)` per decomposed query. The label is
      used for `Found` and `Reranked` entries reading the query, and as `original` of
      the rewrites made from it.
    - The cost: `QueryLabel` grows to `AsAsked | Decomposed | Rewritten` (mypy's
      `assert_never` points at every reader to extend), and `Rewritten` a field with a
      default, so nothing built today changes.
    - Rejected: `AsAsked` relative to the group (above); one leading `Decomposed` entry
      per trail, which breaks the entries' shared shape (each a place and score in one
      ranking, `_TrailEntry`) and leaves `AsAsked` relative to it, a rule every reader
      still needs. Named `original`, the query the rewriter read: `source` already
      names scans and lookups, and `query` would read `Found.query.query`.
  - **Checking it: `__post_init__` and `prepare`, not `replay`** (2026-12-07).
    `DecomposedStatement.__post_init__` checks its two fields (`statement` is a
    `Statement`, `query_decomposed_by` a stripped, non-empty `str`), so one built by
    hand at run time is checked as one built by `fan_out`, which only builds it; it
    replays nothing. `prepare`, overloaded on its argument (one entry point, as
    SQLAlchemy's `session.execute` takes any statement), matches the two kinds once:
    the decomposed case prepares the wrapped statement through the single case
    (`self.prepare(wrapped)`, which replays it as for any statement), checks that the
    decomposer is registered, and wraps the `PreparedStatement` it got, which then runs
    once per decomposed query. `replay` stays as it is: it checks the order of a
    statement's stages, and a `DecomposedStatement` has none of its own. Rejected: a
    second method (`prepare_fan_out`), which moves the type check to every caller
    holding either kind; wrapping a `PreparedStatement` outside the engine, which would
    skip the check of the decomposer's name against the engine's rewriters. Why
    `__post_init__` here and not for `Statement`: a `Statement`'s check replays it, and
    replaying ends with `take()`, which builds a `Statement`; a `DecomposedStatement`'s
    check builds nothing.
  - **A decomposition that fails gives one decomposed query, the query as asked**, with
    its code in the grouped result's `decomposition_failure` (a single optional code, not
    a mapping: there is one decomposer, and the statement names it). Why this doesn't
    contradict the rule for rewrites: a question that doesn't decompose is one query, so
    this is a valid decomposition, not another search. Each decomposed query's own
    rewrite failures stay on its own `SearchResult`.
  - **The decomposition is a rewrite:** the rewriter's texts, in its order, are the
    decomposed queries, at most its `max_queries`, each costing a whole statement,
    rerank included. Its order may be shown: the protocol puts the main text first. A
    rewriter of `max_queries` 1 is allowed: one decomposed query, a grouped result of
    one.
  - **Each rewriter runs once per query it reads:** the decomposer once, on the query as
    asked; each rewriter the wrapped statement names once per decomposed query. Their
    calls go in one `run_all`, not one per decomposed query, so a search waits for the
    decomposed queries' rewrites once: the prepared decomposed statement runs the
    wrapped one's rewrites for every decomposed query together, then its stages per
    decomposed query (an internal entry of `PreparedStatement`, taking the rewrites
    already run).
  - **Two waits on LLMs, one deadline** (decided 2026-12-07, built 2026-12-08): the
    decomposition must finish before the rewrites reading the decomposed queries can
    start. Both waits share `rewrite_timeout_seconds`, the second getting what the
    first left, so a search waits no longer with decomposition than without. Each
    `execute` makes one `Deadline` (`engine/call_pools.py`: a moment on
    `time.monotonic()`, not a duration, so waits can share it, and a wall-clock change
    can't move it) and passes it to every `run_all`; a `run_all` given a deadline
    already passed starts nothing. The deadline cuts waits, never stages (section 6,
    "Failing closed, degrading gracefully"):

    | When the deadline passes | What happens |
    |---|---|
    | during the decomposition | the decomposer fails as `"late"`: one decomposed query, the query as asked; the rewrites after it get no time and fail as `"late"` too |
    | during the decomposed queries' rewrites | each decomposed query keeps the rewrites that came back, the rest in its own `failed_rewrites`; every decomposed query's statement runs |
    | before the second wait starts | its calls aren't started, each failing as `"late"`: a late call keeps a pool slot until it ends, refusing other searches' rewrites for nothing |

    Not started and started too late share `"late"`: both point at the same fix, a
    faster model or a longer deadline. With a branch on the query as asked inside, a
    late rewrite costs that branch only.
  - Left out of a first version: removing passages found by several decomposed queries
    (a passage answering two belongs to both); running the decomposed queries'
    statements in parallel, or batching their reranks into one call (the engine's
    concern, invisible in the API; one phase per kind of call, as rewrites already are,
    when a trace shows it's needed).
  - **Open:**
    - Evaluating a decomposed statement: `run_statement` takes a `PreparedStatement`,
      so mypy refuses a `PreparedDecomposedStatement`; it is out of the first version
      unless a way to grade one is decided.
    - The rewrite threads: the second wait sends up to the decomposer's `max_queries`
      times the wrapped statement's rewriters to one `run_all` (4 × 2 = 8, the default
      `max_concurrent_rewrites`), so one search can fill the pool and refuse the
      rewrites of every search beside it. The `max_concurrent_rewrites` docstring
      counts the fan-out (2026-12-08), and the `"refused"` codes on each result show a
      pool too small. Rejected: a `PreparedStatement.max_rewrite_calls` for the wiring to
      check at startup, a count growing with each technique as `max_candidates` did
      (section 5, "`limit=None`").
  - **Build order:** first the rewriters unified ("One rewriter protocol": the
    protocol, the registration, the engine's normalizing of replies,
    `rewrites` and `Rewritten(rewriter, position)`, one `LlmQueryRewriter`; built
    2026-12-06); then `fan_out` and `DecomposedStatement`, with `str()` and the checks
    in `__post_init__`; `prepare` overloaded and `PreparedDecomposedStatement`; the
    `Decomposed` label and `Rewritten.original`, with each run given its query's
    label; the result types (built 2026-12-07); a deadline per call on
    `CallPool.run_all` (`Deadline`); `execute` (decompose, the decomposed queries'
    rewrites in one wait, the wrapped statement's stages per decomposed query; built
    2026-12-08). Tested in `tests/engine/test_fan_out.py`.
- **Not in a statement:** condensing a conversation (its input is the history: the app
  passes the condensed question to `execute`, where it is the question as asked) and
  sequential decomposition (self-ask, IRCoT, least-to-most: each sub-question is formed
  from the last one's answer, so an LLM runs between searches; the controller runs a
  statement for each, section 8). The line: a transformation that changes how one query
  is searched, or splits it into questions known up front, is a step; one that needs
  results first, chooses the statement or reads more than the query is the
  controller's or the app's.
- **A rewrite that fails raises `RewriteError`** (decided 2026-11-30; `errors.py`; one
  case of the rule in section 6, "Failing closed, degrading gracefully"):
  adapters raise it for the failures a search should survive (a timeout, output that
  doesn't parse, too few texts, a prompt longer than the model's window), with the
  model's error chained; any other error is a bug and passes
  through. The engine then goes on without the rewrite: the retrieves reading it give
  one empty list per scan (a whole branch can come back empty, and the union simply
  has nothing from it), the branches on the query as asked still run, a rerank reading
  it falls back to the query as asked, and the result records that it failed, so a
  statement with a chain on the query as asked never does worse than without the
  rewrite. Why empty lists, not none: every state keeps what it promises
  (`Candidates` is one list), so a single chain whose rewrite failed returns no
  passages instead of breaking `merge`, `rerank` or `take`.
  - **A statement whose every chain reads a failed rewrite returns no passages**
    (checked 2026-12-01), calling no embedder, reranker or validity check and reading
    no index. Accepted: such a statement says to search with the rewrite only (an
    experiment, e.g. HyDE alone), and silently searching with the query as asked
    instead would make the result disagree with the statement and its trail.
    `failed_rewrites` tells the app, which can retry or answer that search is
    unavailable. A serving statement keeps a branch on the query as asked.
  - **Only a code bug in a rewriter raises** (decided 2026-12-04, narrowing the rule of
    2026-12-01): a text that isn't a `str`, or a bare `str` instead of a sequence
    (`TypeError`: a `str` is a `Sequence[str]`, so mypy accepts it, and `"abc"` would
    be searched as three letters). Built (2026-12-01, 2026-12-02) to raise also for an
    empty text, no texts, two alike after stripping and more than `max_multi_queries`
    (`ValueError`), so a broken adapter wouldn't hide in fallbacks. Now the engine
    normalizes those ("One rewriter protocol"): they come from the model, vary by
    call, and a reply left with nothing still shows in `failed_rewrites` as
    `"error"`.

### Candidates: what flows between stages

A **passage** is what comes out at the end. A **candidate** is what flows between stages. Later
stages can only use what earlier stages kept, so a candidate keeps its history:

```text
Candidate
  chunk   the chunk (id, text, field values)
  score   the current score: the last trail entry's
  trail   one entry per stage that touched it:
          stage, score or rank, found through (which source, or which generated entry)
```

- Why a trail: it explains a hit ("why is this here?"), lets each stage be evaluated on its
  own, gives answers their provenance, and lets a prune use a specific stage's score ("rerank
  score ≥ x").
- "Found through" generalises today's `found_through` to every stage.
- The trail holds ids, scores and stage names, never text. Why: it can then be logged as
  provenance.
- The passage's single score is the last trail entry's (section 3).
- Rejected: only chunk + score (each stage overwrites the score, so history is lost); ids only
  with text loaded when needed (more complex loading, not needed at depth 50).

## 6. Data: generic chunks, a schema, fixed slots

**Flexible data, restricted structure.** The framework knows structure: what can follow what.
The app decides meaning: what a document, an access group or a reference is. A chunk has no
built-in concept of document, access or reference.

### The chunk

```text
Chunk
  id             UUID, unique across the whole index
  text           what is shown and returned; never changed
  embedded_text  what the model embeds; the text itself unless one is given
  field_values   {field: value}, keyed by the field object; read-only
```

- **Built with keywords only.** Why: `text` and `embedded_text` are both strings, and swapped
  by position, search would return the context as the source's words.
- **`embedded_text` is optional to give, always a string to read.** Left out, the constructor
  fills in the text. Why: no reader handles `None`, and nobody has to know what it means.
- **Text stays out of `repr`** (`field(repr=False)`). Why: a chunk in a log line or an error
  would otherwise print restricted text.
- **Values are keyed by the `Field` object, not its name.** Why: `KbChunks.document_id` and
  `Entries.document_id` share a name but are different fields; only identity tells them
  apart. It commits `Field` to never defining `__eq__` (so no `==` filter sugar): a dict
  would compare keys with it.
- **Two values with one name are refused when the chunk is built** (`ValueError`): the same
  field twice, or fields from two schemas. No schema has two fields with one name, so such a
  chunk can't fit anywhere.
- **`chunk.check_fits(schema)`** checks a value for every field of the schema and no other,
  comparing fields as objects; an empty `Many` counts as a value. It raises one
  `SchemaMismatchError` (a `ValueError`) naming the chunk id and every extra and missing
  field. Why a separate error from `SchemaError`: the schema is fine, the data doesn't fit it,
  so a caller (the worker) can treat it as permanent.
- **Values are read with `chunk[field]`, typed by the field:** a `One[T]` gives `T`, a
  `Many[T]` gives `tuple[T, ...]`. A field the chunk doesn't hold raises
  `SchemaMismatchError` naming the field and the chunk id, and says when it's another
  schema's field with the same name. Why `[]` and not `get`: `dict.get` returns `None` on a
  miss, so `chunk.get(f)` would suggest a miss is normal. Every chunk read from an index fits
  its schema, so a miss is a bug. Why not `value`: `One.value` already builds a value for a
  write.

- **The id is unique across the index**, not only within a document. The app derives it
  deterministically, e.g. `uuid5(document_id, version, position)`. Why: Qdrant takes UUIDs
  natively, mypy can check the type, and re-indexing the same version gives the same ids, so a
  retried write is idempotent. The version is part of the id so that a new version's chunks
  never overwrite the old version's while both are in the index (see "Currency" below).
- **`embedded_text` is where context goes**, e.g. the headings path prefixed to the text. That
  is the reason it can differ from `text`.
- **Vectors aren't part of the chunk.** The schema declares them, and the index fills them
  from `embedded_text` when it writes the chunk ("Vectors" below).
- **Everything else is a field:** document id, version, position, headings, reference keys,
  access groups.
- **"Faithful" narrows.** The framework guarantees only that `text` comes back exactly as it
  was indexed. Where it came from is the app's fields.

### The schema

Declared like SQLAlchemy's `Table` / `Column`, but called fields: a chunk isn't a table row.
Fields are declared once, with their types and whether they are indexed. Each field is a
typed handle on one chunk value. Its type `T` is checked wherever the field is used.

```python
class KbChunks(Schema):
    document_id = One(UUID, indexed=True)  # One[UUID]
    version = One(int, indexed=True)  # One[int]
    position = One(int)
    headings = Many(str)  # Many[str]: several values, maybe none
    groups = Many(UUID, indexed=True)
```

**Two field kinds: `One[T]` (a single value) and `Many[T]` (several values).** Why not a
single `Field[T]`: mypy can't infer `T` from `tuple[str, ...]`, only from a real class. Also,
the operations differ: `eq` and ranges fit one value, `any_of` / `all_of` fit several.

- `T` is one of `str`, `int`, `float`, `bool`, `UUID`, `datetime`: what every backend can store.
  `Field.__init__` checks this and names the allowed types. It compares classes exactly, not
  with `issubclass`, because `bool` is a subclass of `int`.
- **Values are checked wherever they enter:** in `value()` (writes) and in `eq` / `any_of`
  (filters), with one shared check. Why filters too: statements built at run time (config, an
  agent) arrive as `Any`, and a `str` where a `UUID` belongs would match nothing instead of
  failing.
  - The type must match exactly; an `int` is widened to `float` for a `float` field.
  - A `datetime` must have a timezone.
  - A `float` must be finite, and an `int` must fit in 64 bits (`ValueError`). Why: JSON has
    no NaN or infinity, Qdrant stores int64, and `nan` never equals itself, so `eq(nan)` would
    match nothing without saying so.
  - `Many.value` and `any_of` refuse a `str`, `bytes` or `Mapping`: each is iterable, and
    would be taken apart into characters, ints or keys.
- `One(UUID)` is the call; `One[UUID]` is the type mypy infers from it. The type is passed as an
  argument because the run time needs it too (checking and encoding values, choosing backend
  index types), and generic parameters are erased at run time.

**Every field is required; there are no optional fields (for now).**

- Every chunk has a value for every field. A `Many` field may hold no values (`[]`), and that
  is how "none" is said for multi-valued data: no tags, no groups.
- Why: "missing" would need rules in every filter, like SQL's `NULL`, and both backends would
  have to apply them the same way. A `not_(…)` filter lets chunks without the field through (in
  Qdrant, `must_not` matches them), so a missing value could fail open. It also keeps `T` free
  of `None`, and `One` needs no overloads.
- **A missing or `null` value is a data error, caught at three points:**

  | Where | What happens |
  |---|---|
  | writes | every chunk is checked against the schema before it's sent; a missing value raises, naming the chunk id and field. An empty `Many` is written as `[]`, never left out |
  | the index opening | count, for each field, the chunks not written with it, and find entries the schema doesn't define (in Qdrant, one facet over `written_fields`, below); if any exist, refuse to start: "412 points lack `version:int:one`; re-index into a new collection" |
  | reads | a hit that still lacks a value raises a typed error naming the chunk id and field. No half-filled chunk, no guessed default |

  Why refuse to start: filters then only ever run over chunks that keep the promise. Why raise
  on reads rather than skip: skipping also fails safe, but data would vanish from results without
  anyone noticing.
- **No sentinel values** (`0`, `""`, an epoch date) to stand in for "missing". They quietly take
  part in filters: `page.lt(5)` would match every chunk whose page is the `0` sentinel. A field
  that would need one is the signal that optional fields are due.
- **When optional fields come:** with the first genuinely sparse, kind-specific field (a page,
  a sender, a sheet name). Adding them later breaks no existing declaration. Two rules come with
  them, so "missing" never matches by accident:
  - fields the guarantee slots read (the app's filter, validity) must be required; checked
    before any work, with the filter;
  - `not_` over an optional field is rejected unless the filter says what happens to missing
    values (`is_missing()` / `is_present()`).

**What `T` buys at each use:**

| Use | Example | What mypy catches |
|---|---|---|
| filter | `KbChunks.document_id.eq(doc_id)` | `eq("abc")`: a `str` where a `UUID` is expected |
| ordered filters | `KbChunks.version.ge(2)` | `ge` on a `UUID` field. It exists only for int, float, datetime (a self-type on the method) |
| one of several | `KbChunks.collection_id.in_(ids)` | `in_` on a `Many` |
| multi-valued | `KbChunks.groups.any_of(ids)` | `eq` on a `Many`, `any_of` on a `One` |
| read | `chunk[KbChunks.document_id]` → `UUID`, `chunk[KbChunks.headings]` → `tuple[str, ...]` | no `str` or `Any` coming back. Two overloads: `One[T]` gives `T`, `Many[T]` gives `tuple[T, ...]` |
| stage settings | `Window(order_by=KbChunks.position, …)` | `order_by` takes only a `One[int]` |

**Writing chunks: typed fields plus a value builder.**

```python
Chunk(
    id=…,
    text=…,
    field_values=[KbChunks.document_id.value(doc_id), KbChunks.version.value(3), …],
)
```

- Every field-value pair is type-checked. A missing field is caught at run time, when the
  index calls `chunk.check_fits(schema)` on the write.
- **Two value classes, like the two field kinds:** `One.value` returns `OneValue[T]` (`value:
  T`) and `Many.value` returns `ManyValues[T]` (`values: tuple[T, ...]`).
  `type FieldValue = OneValue[Any] | ManyValues[Any]` names either, and a backend matches on
  the class to tell one value from several. Filters follow the same pattern: `Equals[T]`,
  `AnyOf[T]`, and `type Filter = Equals[Any] | AnyOf[Any]`.
  - Why not one generic `FieldValue[T]`: with `value: T`, a `Many` field's tuple isn't a `T`,
    and `value: T | tuple[T, ...]` wouldn't tie the shape to the kind of field.
  - Why the unions aren't generic: a chunk's values, and a filter combining fields, span
    several types, so every user would write `[Any]`. `T` is kept where it is known: `value()`,
    `eq` and `any_of` return the specific class.
- **Fields come only from the class body and from `Schema` bases.** A `Field` in a plain mixin
  isn't part of the schema; shared fields belong in a `Schema` preset.
- Why this level: chunks are built in one place (the index handler), while filters and reads are
  spread everywhere, and those are fully typed.
- Possible later: the SQLAlchemy 2.0 style. The schema class is also a typed record
  (`dataclass_transform` plus descriptors), so mypy catches missing fields too. It needs a small
  experiment to see how well mypy handles it. Filters and reads wouldn't change.
- Rejected: a plain dataclass with `Annotated` metadata. Writes would be typed, but filters
  would name fields by string and lose their typing.

**Each index owns its schema; the engine reads it from the index (`index.schema`).**

- Why: one source of truth. Two copies, one on the index and one on the engine, could drift.
  The checks before a run would then approve a filter on a field the index doesn't have.
- There is more than one schema (chunks, generated entries), each with its own index.
- **One index, one schema.** Why: `check_fits`, the filter check and the startup check all
  compare against a single schema; with two, a filter on one schema would run over the other's
  chunks, and `not_` would turn "matches nothing" into "matches everything". Several kinds of
  records are several indexes, combined by a merge stage. Two logical indexes sharing one Qdrant
  collection is a backend detail; each still has one schema. A schema that changes over time is
  a migration (backfill or re-index), not a second schema.
- Before any work, every field a run uses (its filter, later a stage's settings) is checked
  against the schema of the index it runs against. A chunk field can't filter the entries
  index.
- **The index checks its stored data when it opens:** it compares the schema with the backend
  (e.g. Qdrant payload indexes), then creates what's missing or fails with a clear message.
  Why: otherwise filters run slowly or wrongly without saying so.
- Not now: statements generic over their schema (`Candidates[KbChunks]`), which would let mypy
  catch cross-schema fields. The check before each run is enough to start with.

**Other uses of the schema:**

- Backend indexes follow from the declaration. That replaces the duplicated
  `QDRANT_INDEXED_ATTRIBUTES`.
- Values are encoded to the backend's format and decoded back (`UUID`, `datetime`). Why: that
  removes the need for the private `_payload` module.
- **The Qdrant payload layout:**

  ```python
  {
      "text": "…",
      "embedded_text": "…",
      "field_values": {"document_id": "3f2a…", "version": 2, "groups": ["…"], "headings": []},
      "written_fields": ["document_id:uuid:one", "groups:uuid:many", "headings:str:many", "version:int:one"],
  }
  ```

  - **Only the Qdrant backend knows it.** Encoding and decoding are functions in
    `index/qdrant/payload.py`, not methods on `Chunk`. Why: the layout and encodings are
    Qdrant's choices (another backend would encode differently), and decoding needs the schema
    to know each field's type, which a chunk doesn't carry.
  - **The chunk id is the point id**, not a payload key; Qdrant takes UUIDs natively.
  - **Field values sit under their own key, `field_values`**, apart from the chunk's own parts.
    The backend turns `KbChunks.document_id` into the key `field_values.document_id` for
    filters and payload indexes (Qdrant handles dotted keys). Why a separate key: in a flat
    payload, a field named `text` would overwrite the chunk's text and break "faithful"
    without an error. Reserving names instead would make every payload key the framework adds
    later a breaking change for existing schemas, and would put one backend's layout into the
    schema's rules. Why this name: it's the same idea as `Chunk.field_values` (values keyed by
    field), and "fields" already means the declarations (`Schema.fields()`).
  - **No layout number yet.** Strict decoding already turns a changed layout into a loud error
    (a renamed key is missing, a changed encoding fails the value checks), so old points can't
    be misread silently. What keeps the layout from changing by accident is a golden test
    (`tests/index/test_qdrant_payload.py`): it compares one chunk's payload with the stored
    layout written out in full, so any change fails CI, where a version number would rely on
    someone remembering to bump it. When the layout first really changes, add a `layout` key:
    a point without one is layout 1, so old points need no migration to be recognised.
    Changing the layout means re-indexing.
  - **`embedded_text` is always stored**, even when it equals the text. Why: re-embedding with
    a new model needs it without re-chunking, and a missing key always means a corrupt point,
    so decoding stays strict. The duplicated text is small next to the vectors.
  - **Encodings:** `str`, `int`, `float`, `bool` as they are; `UUID` as its string (Qdrant's
    `uuid` payload index); `datetime` as ISO 8601 with its offset (what Qdrant's `datetime`
    index parses); a `Many` as a list, `[]` when empty, never left out.
  - **`written_fields` records the fields a point was written with**, sorted, each as
    `name:type:one|many`, with the type from a fixed table of stored names (`uuid`, `str`,
    `bool`, `int`, `float`, `datetime`), not Qdrant's index types or Python's class names.
    Why: Qdrant can't tell a missing list from `[]` (`is_empty` and `values_count` match
    both), so the opening check couldn't find a `Many` that's missing without reading every
    point with an empty list. With the entries, `open` counts in one facet request over a
    keyword payload index on `written_fields`: an expected entry on fewer points than the
    collection holds is missing somewhere, and an entry the schema doesn't define comes from
    another schema or an older one. A changed type or `One`/`Many` changes the entry, so it's
    caught too. Why our types: the entry describes how the value was encoded, and Qdrant's
    index types would merge types the decoder keeps apart. `indexed=True` isn't part of the
    entry: turning an index on doesn't change what's stored. What it can't catch: a value
    removed by hand while its entry stays; strict decoding still raises on read.
  - **Decoding is strict** (the "reads" checkpoint): a malformed point id, a missing key, an
    unknown key under `field_values`, `written_fields` not recording exactly the schema's
    fields, a wrong type or a malformed value raises one error,
    `SchemaMismatchError`, naming the point id and the key, so callers (a search, the startup
    check) catch a single type. Every value goes back through `field.value()`, so the
    write-time checks run again, and `check_fits` confirms the chunk has exactly the schema's
    fields.
- **Writes are filter-based**, like SQL's `DELETE … WHERE`: `index.put(chunks)`,
  `index.delete(where=…)`, `index.replace(where=KbChunks.document_id.eq(x), with_=new_chunks)`.
  The framework needs no document concept even for index upkeep, and
  `replace_document(id, [], [])` disappears.
  - **`put` is an upsert:** a stored chunk with the same id is overwritten. Why: a retried job
    writes the same deterministic ids again and must succeed (idempotent consumer); Qdrant's
    upsert works the same way. Named `put`, not `add`, because "add" reads as an insert and
    hides the overwrite.
  - **Every write is checked in full before anything is stored:** each chunk fits the schema,
    and no two share an id. Why: a batch failing halfway would leave part of a version beside
    the old one, the mix "Current" rules out.
  - **`replace` is SQL's `DELETE … WHERE` then `INSERT`:** the new chunks needn't match `where`
    ("replace v1 with v2" doesn't). Retrying it is safe because the ids are deterministic.
  - **Every field in a filter must belong to the index's schema, checked before any chunk is
    read or changed.** Why: `delete(where=not_(Entries.version.eq(2)))` on the chunks index
    would otherwise match nothing inside the `not_`, so everything, and empty the index.
  - **Writes are methods, not statements.** They come from the indexing worker, which has no
    asker, so nothing needs to sit between the caller and the index. Searches are statements
    (section 5) because each must carry the filter into every source and pass the validity
    gates. Revisit if writes
    need a unit of work, a trace or a dry run.
  - **`index.find(where=…)` reads with only the filter its caller gives**, like a raw database
    connection: only indexing code, tests and the engine may call it, never anything serving a
    user.
- **The in-memory index** (`InMemoryIndex`) is the reference behaviour every backend must match,
  for tests and single-process local runs. It is single-threaded and promises no more than
  Qdrant: no locks, so `replace` isn't made atomic there either (in Qdrant it is two requests).
  Why: the API and the worker are separate processes, so production needs Qdrant anyway, and a
  stronger in-memory index would let tests pass on guarantees Qdrant doesn't give. It stores
  vector values already; ranking by them comes with `Index.search` (build step 3).
- **The Qdrant index** (`QdrantIndex`) passes the same contract tests. Each vector value is one
  of the point's named vectors.
  - **`put` sends one `upsert` request**, not `upload_points`. Why: `upload_points` splits a
    write into batches of 64, so a failure partway leaves part of a version stored. A
    document's chunks fit in one request (Qdrant's default limit is 32 MB). An empty write
    sends nothing, because Qdrant refuses an update with no points.
  - **`replace` writes first, then deletes what's left over:** the points `where` matches,
    minus the ids just written. Why: in the other order, a reader between the two requests
    finds none of the chunks; this way they may briefly see old and new together, never
    neither. A failure between the two leaves both stored, and repeating the call finishes it.
    The server's version switch doesn't rely on this: it splits `put` and `delete` around a
    commit ("Currency" below).
  - **`find` reads every page** of `scroll`, 1,000 points at a time. Why: one page would
    silently drop the chunks of a large document.
  - **A point with an integer id is refused when read** (`SchemaMismatchError`). Qdrant allows
    integer ids, but this index only writes UUIDs, so such a point was written by something
    else.
- **Stages that need meaning take fields as settings:**
  `Window(partition_by=(KbChunks.document_id, KbChunks.document_version),
  order_by=KbChunks.position, chunks_each_side=1)`,
  `prune(dedupe, by=KbChunks.document_id)`. Preparing checks that those fields exist
  and have the right types.
- **The package ships no schema preset.** Why: nothing in it reads a field by its role
  (stages take fields as settings), so a preset would be a guess at an app's schema, and a
  public name to keep. Apps declare their own; the server's is in `backend-design.md`,
  section 5. Extract a shared one only when a second app repeats the same fields.

### Vectors

```python
class KbChunks(Schema):
    document_id = One(UUID, indexed=True)
    ...
    dense = Dense(size=1024, distance="cosine")


# the index embeds with the embedder the app gave it for each vector
index = InMemoryIndex(schema=KbChunks, embedders={KbChunks.dense: bge})

# writing: plain chunks, embedded from their `embedded_text`
index.put(chunks)

# searching: the question's text, embedded by the same embedder
hits = index.search(question, vector=KbChunks.dense, where=access, limit=20)
```

- **Vectors are declared on the schema, beside its fields.** `Field` and `Vector` share a
  `Declaration` base, which takes its name from the class body (`__set_name__`). So one schema
  can't have a field and a vector with the same name. The declaration also carries what the
  backend needs to create the collection, such as `Dense`'s size and distance.
- **Vectors are named from the start (`dense`), even while there is only one.** Why: Qdrant
  keeps named and unnamed vectors in different layouts. Adding a second vector to an unnamed
  collection would mean re-indexing.
- **The app supplies the embedders; the index holds them, embeds, stores and compares**
  (since 2026-12-09; at first the caller embedded and the index only stored). Each
  backend takes one embedder per vector when it's built and embeds through one private
  helper (`index/_embedders.py`), so its own code is only storage. Why:
  - the embedder serves both writes and searches, so pairing it with its vector once,
    on the index, means a passage and a question are never embedded by different models;
  - the index stays testable without a model: tests give it the fake embedders;
  - a backend never has to choose a model.
- **Values and queries are checked where they enter:** the index wraps every row in
  `Dense.value(numbers)` for writes and `Dense.query(numbers)` for searches. Each checks:
  - exactly `size` numbers;
  - real numbers only, with `bool` refused;
  - every number finite.

  For `"cosine"`, the caller needn't normalise: the backend does it.
- **A write is checked whole before anything is embedded or stored.** `put` and `replace`
  take plain `Chunk`s, refuse one that doesn't fit the schema (`check_fits`, naming the
  chunk) or two sharing an id, then embed each vector's texts in one batch, then store.
  The chunk paired with its values (`EmbeddedChunk`) is internal to the backends.
- **Reads return the `Chunk` alone** (`find`, and `Hit` in search). Why:
  - vectors are large;
  - backends don't give them back as written: Qdrant stores float32 and normalises cosine
    vectors, so `[3, 4]` reads back as `[0.6, 0.8]`;
  - no caller needs them.

  Planned changes that need neither re-embedding nor reading vectors back:
  - `update_fields(*, where, values)` (Qdrant's `set_payload`) for `sync_attributes` (server
    build step 7), so a changed group isn't re-embedded;
  - later perhaps `export(where)`, for copying a collection.
- **Kinds:** `Dense` and `Sparse` (built; "Sparse vectors" below). More kinds become further
  `Vector` subclasses when a source needs them:
  - `MultiDense`: many rows per chunk, one per token, compared by max-sim.

  Each is a sibling of `Dense`, not a subclass. Why: `isinstance(vector, Dense)` would
  otherwise match a `MultiDense` as well, and the order of the `case`s would decide
  correctness. Each kind adds a `…Value` and a `…Query` to the closed unions `VectorValue` and
  `VectorQuery`, so mypy points at every backend that hasn't learned it.
- **Max-sim scores grow with the question's length,** so they aren't on any dense score's
  scale. The engine merges sources by rank, and a score threshold can't be applied to a
  multi-vector source as it is.
- **Adding, dropping or changing a vector means a new collection:** Qdrant can't change a
  collection's vectors in place.

**In Qdrant:** each vector value is one of the point's named vectors. Qdrant has two slots:

| Kind | Slot | Settings compared at `open` |
|---|---|---|
| `Dense` | `vectors_config` | size, distance, one row |
| `MultiDense` (later) | `vectors_config`, with `multivector_config` | size, distance, many rows (max-sim) |
| `Sparse` (built) | `sparse_vectors_config` | modifier (none read back as `none`) |

- **`open` refuses a collection whose vectors differ from the schema's.** It lists every
  difference in one `SchemaMismatchError`, whose header gives the fix: re-index into a new
  collection. It also creates nothing, so a refused collection gets no payload indexes. It
  catches:
  - a vector missing, as in a collection created before vectors existed;
  - a vector the schema doesn't declare;
  - a vector with other settings;
  - a collection holding one unnamed vector.
- **An extra vector is refused, not ignored.** It's treated like an unknown `written_fields`
  entry, not like an extra payload index. Why: Qdrant accepts a point that lacks one of the
  collection's named vectors, and a search by that vector silently skips the point. Older code
  writing into a newer collection would quietly lose recall. An extra payload index, by
  contrast, only changes speed.
- **Settings are compared by describing each side, then comparing the descriptions.** Why:
  - the message can't disagree with the check;
  - adding a setting is one line;
  - defaults the server fills in (`on_disk`, `hnsw_config`, …) never enter the description,
    so they can't cause a false mismatch.

  The rule that comes with it: a setting the description leaves out isn't compared.
- **What `open` doesn't check:** points that lack a vector. The index's own writes can't
  produce them, since `check_fits` demands every vector, and a missing vector costs recall,
  not access. If that's ever needed, Qdrant's `HasVectorCondition` can count them.

**Known about IDF (`modifier="idf"`), not worth handling.** Both were found while matching
the in-memory index to a Qdrant server. Neither changes rankings in a way that matters, so
neither needs work. They're written down only so they aren't rediscovered as bugs.

- **IDF counts chunks the asker can't see.** It's computed over the whole collection
  (Qdrant's default, `IdfScope.GLOBAL`), so a rare term in hidden documents slightly
  lowers its weight for everyone. In principle that's a side channel, but no sparse score
  leaves the engine: RRF keeps only ranks, and the reranker sets the final scores. Only
  an API returning raw sparse scores would make it worth a look; Qdrant's
  `IdfCorpusParams` can then count only the chunks the asker's filter matches.
- **The server counts deleted points until it cleans its segments up,** so right after a
  delete or an overwrite (every index job) IDF is slightly off. It's transient, and one
  document's chunks barely move a logarithm over the collection. The only consequence is
  for tests: none reads IDF after a delete (`tests/index/test_sparse_search.py`).

### Sparse vectors (built)

```python
class KbChunks(Guarded):
    dense = Dense(size=1024, distance="cosine")
    sparse = Sparse(modifier="none")  # learned weights; "idf" for BM25-style counts

KbChunks.sparse.value({4865: 0.21, 12: 0.08})  # an id → its weight
```

Sparse search scores chunks by the terms they share with the question, so it catches what
dense search blurs: exact numbers ("Điều 12"), abbreviations, rare terms. **Nothing in it
belongs to one model:** BM25, SPLADE, inference-free models and bge-m3's lexical weights
all fit.

- **A value is `Mapping[int, float]`: an id to its weight.** An id is a dimension of the
  embedder's own space (a vocabulary token, a word's hash); turning terms into ids is the
  embedder's job, so the framework never owns a vocabulary. Ints, not strings: Qdrant
  stores ids, not terms.
- **`Sparse.value` and `Sparse.query` check what every model must meet:** each id an
  integer (numpy's too; a `bool` or a `str` refused, as some libraries give ids as
  strings), from 0 to 2**32 - 1 (Qdrant stores u32); each weight finite. They store a
  read-only copy with plain `int` ids and `float` weights. Negative and zero weights and
  an empty mapping are kept: they're a model's business, and harmless.
- **No `size`:** a hashed vocabulary has no fixed width.
- **`modifier` is declared on the vector,** like `Dense.distance`: it's how a backend
  compares, and `open` compares it. `"none"` takes the weights as they are; `"idf"`
  multiplies each query weight by its id's IDF over the index, so an embedder giving BM25's
  term-frequency part gets BM25. Why the index and not the embedder: corpus statistics
  change with every write.
- **The score is the dot product over the ids the query and the chunk share.** A chunk
  sharing none isn't a hit, so `limit` may go unfilled: Qdrant finds sparse hits through an
  inverted index. One sharing an id with weight 0 is a hit scoring 0.
- **IDF is Qdrant's:** `ln((N - n + 0.5) / (n + 0.5) + 1)`, with N the chunks with at least
  one weight and n those holding the id (IR's document frequency: a document there is a
  chunk here), counted over the whole collection, whatever `where` matches. A Qdrant server
  is the reference: the client's local mode also counts chunks with no weights, and one
  test marks it.
- **Scores have no fixed range** (no cosine; they grow with shared terms and with the
  model's scale), so a sparse and a dense score can't be compared: the engine fuses by rank.

### Embedders

```python
# the app's adapter: plain data in and out, no salemdex_retrieval types
class TeiDenseEmbedder:
    def embed_queries(self, texts: Sequence[str]) -> list[list[float]]: ...
    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]: ...


# the index takes the embedder filling each vector, for writing and searching alike
index = QdrantIndex.open(…, embedders={KbChunks.dense: TeiDenseEmbedder(…)})
index.put(chunks)                       # embed_passages, then Dense.value
index.search(question, vector=KbChunks.dense, where=access, limit=20)
                                        # embed_queries, then Dense.query
```

- **An embedder is a port; the app plugs in an adapter** (ports and adapters). Models are often
  hosted elsewhere (TEI, a vendor API) or loaded locally, and the framework never creates or
  configures them. Why: otherwise the framework would have to know how every model is built.
- **The protocol speaks plain data:** strings in, rows of numbers out. No `Dense`, `DenseValue`
  or schema. Why: an adapter is then a thin client over a service, written without knowing the
  framework.
- **The protocol asks for as little as the framework needs:** `Sequence[str]` in,
  `Sequence[Sequence[float]]` out. Why: a protocol's return type is a demand on adapters, not a
  promise to callers, so "return concrete types" applies from the other side. The framework
  only needs `len` (the row check) and iteration (each row is copied by `Dense.value`). Each
  adapter still declares its own concrete type (`list[list[float]]`), which fits, since return
  types are covariant. `Sequence`, not `Iterable`, for the input: the row check needs
  `len(texts)`, and an adapter splitting a batch may go over it twice. A numpy array isn't a
  `Sequence` for mypy, so a local adapter returns `.tolist()`.
- **The index pairs each embedder with its vector** (built 2026-12-09; "One set of
  embedders for writing and searching", below): `embedders={KbChunks.dense: …}` when
  the backend is built, keyed by the vector itself. The keys must be exactly the
  schema's vectors, and each embedder is probed once, as a query and as a passage, so
  an embedder of the wrong kind or size, or one that's down, stops startup. Inside,
  each pair becomes a binding (`DenseBinding`, `SparseBinding`), and the numbers are
  wrapped with `Dense.value` / `Dense.query`. Why:
  - the checks on the numbers (size, finite) run where they enter, whoever wrote the adapter;
  - which model fills which vector is stated in one place, for writing and searching;
  - a mapping can't tie each key's type to its value's, so mypy no longer refuses a
    sparse embedder on a dense vector, as the earlier `bind` overloads did; the probe
    refuses it at startup instead, and checks the size too.
- **`type VectorBinding = DenseBinding | SparseBinding` is a closed union** (private,
  in `index/_embedders.py`), matched
  with `assert_never` like `VectorValue`. Each kind has its own `case`, never an
  or-pattern: one `case` for both would type `vector` and the rows as unions, losing which
  rows belong to which vector (and a variable assigned in both cases needs a name per
  kind, as mypy gives it one type in the whole function). Why not a union of embedder protocols: protocols are
  matched by structure, so `isinstance` (even with `@runtime_checkable`) checks method names
  only. A dense and a sparse embedder share their method names, so a `match` couldn't tell
  them apart, and each branch would need a `cast`. The vector classes are nominal, so the
  binding is where the kinds are told apart.
- **The embedder sees every chunk of a call in one batch,** once per vector. No chunks call no
  embedder (some services refuse an empty batch). An embedder returning a different number of
  rows than texts raises a `ValueError` naming the vector: rows would otherwise pair with the
  wrong chunks.
- **A schema without vectors takes `embedders={}`,** giving chunks without vectors.
  `embedders` is required, so leaving it out can't look like a forgotten embedder; a
  vector without one is refused when the index is built, naming it.
- **The index embeds `embedded_text`, never `text`.** Why: writes take chunks, not
  strings, so no caller can pick the wrong one, and the headings context lives only in
  `embedded_text`.
- **Two operations, by role: queries and passages.** Why: many models encode them differently
  (e5's `query: ` and `passage: ` prefixes), and a question sent through the passage path ranks
  worse without any error.
- **Both take batches:** `embed_queries(texts)` and `embed_passages(texts)`, one row per text,
  in order. Why: with a remote model a round trip costs more than the work. The worker sends a
  document's chunks in one call, and query transforms (multi-query, decomposition) produce
  several questions at once.
- **One protocol per vector kind, named after it:** `DenseEmbedder` and `SparseEmbedder`
  (`Mapping[int, float]` per text, built). Why:
  - each kind's output has its own shape, so a sparse embedder could never implement the dense
    protocol, and a plain `Embedder` would claim a generality it lacks;
  - services serve the kinds from separate endpoints (TEI's `/embed` and `/embed_sparse`);
  - adapters live in apps, so renaming `Embedder` once sparse arrives would break them all.
- **A sparse embedder's two sides matter more than a dense one's:** BM25 weighs a passage by
  its term counts and length but a question only by its terms, and inference-free models
  run only on passages.
- **Nothing checks that the vector's `modifier` suits the embedder.** BM25 needs `"idf"`
  (without it, no IDF); a learned model needs `"none"` (with it, its weights are scaled
  twice). As with the model itself, the app chooses the pairing; `SparseEmbedder`'s
  docstring says which suits which, and a wrong one shows in `evaluator.compare`. Why not a
  `modifier` on the protocol: a general adapter (`HuggingFaceSparseEmbedder`) can't know
  which its model needs, and dense has no such check either.
- **One model call filling two vectors stays out of the protocols.** bge-m3 gives dense and
  sparse weights from one forward pass; an adapter can share the work (one object exposing
  a dense and a sparse view over a shared result). A protocol question only if measuring
  shows the double call costs too much.
- **No identity in the protocol.** Why:
  - the framework can't verify it: for a hosted model, it's a string the adapter reports about
    itself, so a check on it would look like a guarantee without being one;
  - a model mismatch breaks ranking, not one of the three guarantees (section 2). The framework
    enforces the guarantees; quality is measured;
  - the app chooses the model in its config and already records it per version (the server's
    `provenance["index"]["embedder"]`).

  The framework checks what it can verify: the size and finite numbers (`Dense.value`,
  `Dense.query`). What that misses: another model with the same size (bge-m3 and
  multilingual-e5-large both give 1024 numbers), which silently ruins ranking until a re-index.
  **The app owns that check:** the server compares the configured embedder with the one recorded
  for the indexed versions (build step 4).

  Rejected: an `identity` on the protocol, stored in the collection and compared at `open`. It
  rests on the adapter's word, and it ties model configuration to the framework.
- **Synchronous.** Why:
  - the server is synchronous (`def` routes, synchronous SQLAlchemy), and the worker's embedding
    is CPU work, which async doesn't speed up;
  - synchronous code can be called from anywhere (async code uses `asyncio.to_thread`), async
    code only from inside an event loop (in Jupyter, the running loop makes `asyncio.run` fail);
  - an async protocol would make every adapter async, wrappers of synchronous-only libraries
    included;
  - on an event loop, one hidden blocking call stalls every request; in a thread pool it stalls
    only its own.

  The cost for agents is small (estimated, not yet measured): LLM calls dominate each round, and
  independent statements run in a thread pool as concurrently as with `asyncio.gather`. Two gaps
  remain:
  - inside one statement, sources run one after another (roughly 50–100 ms per extra source). A
    thread pool inside `execute` can remove that without changing any API, as the rewrites'
    already does (section 11, gap 5);
  - a thread can't be cancelled: a controller's timeout stops waiting, but the statement runs to
    its end. `execute` will check a deadline between stages, and adapters set timeouts on their
    HTTP clients. An abandoned statement only reads, so only work is lost.

  **When to add async:** agents run many statements in parallel, or the trace shows fan-out
  taking a large share of a search. Then add async protocols (`AsyncDenseEmbedder`,
  `AsyncIndex`) and an async `execute` beside the synchronous one. Statements and stages are
  data, so they stay unchanged.

### One set of embedders for writing and searching (designed 2026-12-08, revised the same day; built 2026-12-09)

**The problem.** Indexing asks the app to keep track of five steps and the links between
them: declare the schema; build `Chunk`s; open the index, and `bind` each vector to its
embedder; `embed_chunks` with those bindings; `put` or `replace` the `EmbeddedChunk`s.
Then the search process binds the embedders again for its `VectorScan`s. What goes wrong:

- **The two sides are configured apart.** The worker's bindings and the API's scans are
  built separately, in separate processes, and nothing compares them: another model, or
  another revision, on one side silently ruins ranking (section 11, gap 4).
- **Mistakes surface late.** A chunk missing a field, or a vector without a binding, is
  found by `check_fits` inside `put`, after the model has embedded the whole batch, and
  the error points at the write, not at what was wrong. A model of the wrong size is found
  at the first write or the first search.
- **Too much to remember.** `bind`, `embed_chunks`, `EmbeddedChunk`, `VectorScan` and
  `LookupScan` are each one more name for the app to know, and `VectorScan` restates a
  pairing the binding already made.

**The caller.**

```python
# once per process, in the one function the worker and the API both import
chunks = QdrantIndex.open(
    schema=KbChunks,
    client=client,
    collection="kb_chunks",
    embedders={KbChunks.dense: bge, KbChunks.sparse: bm25},
    lookups={"reference": parse_reference},
)

# worker, for each document: plain chunks in, checked, embedded, written
chunks.replace(where=..., with_=prepared)

# API: each vector is a scan already, named after the vector, and so is each lookup
engine = Engine(validity=validity, indexes={"chunks": chunks})
search("chunks").retrieve(
    scan("dense", depth=50), scan("sparse", depth=50), scan("reference", depth=5)
)
```

What the app builds: the schema, a backend, the engine. A vector is named in three places
only: the schema, the `embedders` mapping (for writing and searching alike) and the
statement. Tests build `InMemoryIndex(schema=…, embedders=…, lookups=…)` the same way,
with the fake embedders.

**The parts.**

- **A backend takes its embedders and lookups when it's built:** `QdrantIndex.open(…,
  embedders=…, lookups=…)` and `InMemoryIndex(…, embedders=…, lookups=…)`. `embedders`
  is required, `{}` for a schema without vectors, so leaving it out can't look like a
  forgotten embedder; `lookups` defaults to none. Checked there:
  - the mapping's keys are exactly the schema's vectors, compared as objects: a vector
    missing or extra raises `SchemaMismatchError`, so a forgotten embedder stops startup;
  - each embedder embeds one fixed probe text, once as a query and once as a passage, and
    each row must fit its vector (`Dense.value`, `Sparse.value`). That catches a sparse
    embedder on a dense vector, a model of the wrong size, and an embedder that's down or
    misconfigured, all at startup. The probe is a constant, never a document's text;
  - lookups aren't checked there: the backend keeps a read-only copy, and the engine
    checks each name when it derives the scans (below).
- **Writes take plain `Chunk`s:** `put(chunks)` and `replace(*, where, with_=chunks)`
  check every chunk against the schema (`Chunk.check_fits`) before anything is embedded,
  then embed each vector's texts in one batch, then write. `replace` embeds before it
  removes anything, so a failing embedder leaves the stored chunks as they were.
- **The `Index` protocol is what the engine reads, and what a backend implements.** Apps
  name a backend, never the protocol.

  | Member | Change |
  |---|---|
  | `schema` | unchanged |
  | `lookups: Mapping[str, FilterParser]` | new, read-only: the parsers given when built |
  | `put(chunks: Iterable[Chunk])` | plain chunks, not `EmbeddedChunk`s |
  | `replace(*, where, with_: Iterable[Chunk])` | plain chunks |
  | `find`, `delete` | unchanged |
  | `search(query: str, *, vector: Vector, where, limit)` | the question's text and the vector to search, not a `VectorQuery` |

  `put` and `replace` check schema fit and duplicate ids, then embed, then write, so a
  write still happens whole or not at all. `put`, `replace` and `search` also raise what
  an embedder raises (most often `ValueError` for a row that doesn't fit; `TypeError`).
  `FilterParser` moves from `engine/sources.py` to `filters.py`: the protocol needs it,
  and `index/` never imports the engine. Constructors aren't part of a protocol, so the
  backends' contract tests build each backend with `embedders` and `lookups` and hold it
  to the checks above.
- **One private helper holds the pairing,** in `index/_embedders.py`: the checks, the
  probe, embedding chunks and embedding a query, built from the `embedders` mapping. Each
  backend holds one (composition, not a base class), so the embedding code is written
  once; a backend's own code is only storage. It stays private while both backends are
  ours; a third-party backend would make it public.
- **The engine's scans are derived from the index:** one vector scan per schema vector,
  named after it, and one lookup scan per entry of `lookups` (`derive_source`, once,
  when the engine is built). A lookup's name must be a non-empty `str` without
  whitespace at either end, and not a vector's name; else building the engine fails,
  naming the index. An unknown scan at `prepare` lists the index's scans ("index
  'chunks' has no scan 'sparse'; its scans: 'dense', 'reference'"). The closed union of the scan kinds,
  `DerivedScan`, stays inside the engine. A retrieve can no longer search one vector
  twice (each vector gives one scan, and a retrieve's scan names are unique), so
  `prepare`'s check for it went.
- **Leaving the public API:** `EmbeddingIndex` (built first, then folded into the
  backends), `SearchableIndex`, `bind`, `VectorScan`, `LookupScan`, `embed_chunks` and
  `EmbeddedChunk`: the helper builds embedded chunks and the backend writes them, so the
  app never sees one. `DenseBinding` and `SparseBinding` stay as internal types, built by
  the helper after the probe, so its query embedding still matches on them with
  `assert_never`. The engine's own `_embed_query` goes: the engine no longer embeds.
  The lookup rules (`None` reads nothing, the filter ANDed with `where`, every hit 1.0,
  ordered by id) move to the `lookups` docstring.

**Why each choice.**

- **The embedders belong to the index:** they say how its vectors are filled, which both
  writing and searching need. Held there, there's one pairing per vector, and the search
  process can't make another.
- **On the backend, not a wrapper around it:** the first build wrapped the backend in an
  `EmbeddingIndex`, and the engine's `SearchableIndex` wrapped that: three kinds of index
  nested in each other, where an app needs one, and `EmbeddingIndex(index=QdrantIndex…)`
  reads as an index inside an index. With every vector paired, nothing needs a bare
  backend any more. And the backend owns the collection, so it's where gap 4's check
  belongs: comparing the embedders' identities with the ones recorded on the collection
  needs both.
- **Writes take chunks and `search` takes text:** the same rule on both sides, so neither
  a passage nor a question can be embedded by another model than the index's. `search`
  on text also replaces an `embed_query` member, one fewer, and leaves the engine with no
  embedding code. The cost: two scans of one vector would embed the question twice; no
  statement needs that.
- **Lookups on the index too:** a lookup reads a question into a filter on the index's
  fields, so it describes the index as much as its vectors do. The worker holds lookups
  it never runs; that's harmless (a parser is a pure function, no model), and it lets one
  function build the whole index for both processes. The index holds only the parsers:
  what a lookup does (the filter checked and ANDed with `where`, `find`, every hit 1.0,
  ordered by id) stays the engine's policy.
- **Lookup names checked by the engine, not by each backend:** the rules are about how a
  statement names a scan, which is the engine's business, and the engine sees every
  backend's lookups, ours or another's. The worker accepts a badly named lookup it never
  runs; the API refuses it when the engine is built, before it answers anyone.
- **Vector scans derived, not registered:** with one embedder per vector, there's exactly
  one way to search each vector, and a `VectorScan` would only restate it. A vector's name
  is already a role (`dense`), as registered names should be (backend design, "registered by
  role"). Nothing widens: every read is still filtered, statements are still checked at
  `prepare`, and services still get only the prepared statement, never the index. Settings
  for one search (a depth, later others) stay on `scan(…)` in the statement.
- **A mapping, not `bind`, reversing "a binding ties the kinds together" (section 6,
  "Embedders"):** a mapping can't tie each key's type to its value's, so mypy no longer
  refuses a sparse embedder on a dense vector. The probe gives the check back at startup,
  and adds the size check, which `bind` never had. One function fewer to learn.
- **Checks before the model:** a chunk that doesn't fit is refused before any embedding is
  paid for, with the chunk's id, as `check_fits` already words it.
- **Vectors computed elsewhere go through an adapter,** not a way around the embedders: an
  embedder that looks each text up in the vectors it was given. Identical texts share one
  vector, which a model would give them anyway. It must answer the probe text too, e.g.
  with a zero row of the right size, or opening the index fails.

**The cost.** Opening an index calls each model twice: milliseconds locally, a round trip
for a remote embedder, so startup needs the embedders up, which is what both processes
already need. Every test that puts `EmbeddedChunk`s into an index moves to the fake
embedders, the backends' contract tests included; a test that needs exact vectors uses an
adapter. The backends, the engine and the server's wiring change together.

**Not in this step:** recording each embedder's identity on the collection and refusing a
mismatch when it's opened (section 11, gap 4), which `QdrantIndex.open` now gives a home:
an `identity` on the embedder protocols, BM25's settings, `average_length` included, among
it; and embedding and writing a large `put` a batch at a time.

**Build order:**

All four steps built 2026-12-09.

1. `EmbeddingIndex` (built 2026-12-08): the checks, the probe, `put` and `replace` on
   plain chunks; the server's worker holds one. Its logic moves to `index/_embedders.py`.
2. The backends take `embedders` and `lookups`; the `Index` protocol's writes take plain
   chunks, `search` takes text and a vector, and it gains `lookups`; `FilterParser` moves
   to `filters.py`; `EmbeddedChunk` and `embed_chunks` leave the public API. The worker moves back onto `QdrantIndex`, and `EmbeddingIndex`
   is deleted. Ported tests: the backends' contract tests, `test_embedding_index.py` (as
   the helper's tests), the server's `test_handlers.py`, `test_worker.py` and
   `test_wiring.py`.
3. The engine takes `indexes={name: Index}` and derives the scans; `SearchableIndex`,
   `VectorScan`, `LookupScan`, `bind` and the engine's `_embed_query` are removed, in one
   change, since the engine needs them together. The server's wiring builds the index in one function both
   processes call, so the API's embedder is probed too.
4. The docs: the package docstring (its example also reads `execute`'s result as
   passages, which it isn't), the examples in `engine.py` and `sources.py`, the other
   mentions of `SearchableIndex` in this plan (the status list, section 5's examples,
   "Lookup sources", the layout and the import-paths table in section 10), section 6's
   "Embedders", and the backend design's wiring.

### Sparse embedders (built)

```python
bm25 = BM25Embedder(average_length=measure_average_length(chunk_texts))
splade = HuggingFaceSparseEmbedder("naver/splade-v3", device="auto", batch_size=16)
QdrantIndex.open(
    …,
    embedders={
        KbChunks.terms: bm25,      # terms = Sparse(modifier="idf")
        KbChunks.lexical: splade,  # lexical = Sparse(modifier="none")
    },
)
```

**`BM25Embedder`** (`embedders/bm25.py`, core, no extra):

- **The split with the index:** a passage weighs each distinct term by BM25's
  term-frequency part, `tf × (k1 + 1) / (tf + k1 × (1 − b + b × length / average_length))`;
  a question weighs each distinct term 1 (a repeated question term counts once, as in
  fastembed). The index multiplies in IDF (`modifier="idf"`), so together they score as
  BM25. A test checks that against the textbook formula, and the weights matched
  qdrant-client's reference BM25 to the last digit.
- **The tokenizer is a setting with a default,** `split_words` (NFC, case-folded `\w+`,
  diacritics kept). Why: someone new to the framework shouldn't have to write one before
  anything works; an app can do better (stop words, syllable pairs for Vietnamese) by
  building on `split_words`, which is why it's exported. It doesn't suit languages written
  without spaces.
- **A term's id is a 32-bit blake2b hash,** read as an unsigned int: the same in every
  process (never `hash()`, salted per process), no vocabulary to keep, and collisions
  only merge two terms (about one pair in 100,000 terms). Not an option: no hash ranks
  better, and a different one silently leaves every index unsearchable. A `term_id`
  keyword can be added later without breaking anyone, if ids must match another system.
  Three ids are pinned in a test.
- **`average_length` has a default (256, fastembed's)** and a helper,
  `measure_average_length(texts, *, tokenize)`, to measure it once over the corpus. A
  float: an average isn't whole. A wrong one shifts every passage's length normalization
  alike, so it matters little. Not fitted from the passages it embeds: that would make
  the embedder stateful, shared between the worker and the API.
- **`k1` and `b` are keyword settings** with the textbook defaults (1.2, 0.75), checked
  where they enter (`to_finite_float`, then their ranges). They're BM25's only knobs, so
  tuning them is an `evaluator.compare` experiment.
- **A frozen dataclass:** it is its settings plus pure functions, so the settings are
  public, read-only and in its repr, which the app can record (changing one means
  re-indexing, like a new model). `tokenize` is left out of the repr, since a function's
  repr changes from run to run.

**`HuggingFaceSparseEmbedder`** (`embedders/huggingface.py`, the `huggingface` extra):

- **Any `SparseEncoder`:** SPLADE and inference-free models (which run the network on
  passages only), through `encode_query` and `encode_document`. Ids are the model's
  vocabulary token ids; the weights are learned, so the vector takes `modifier="none"`.
  bge-m3's lexical weights aren't a `SparseEncoder`: a second adapter behind the same
  protocol, if ever.
- **A model that isn't a `SparseEncoder` is refused at load.** Why: sentence-transformers
  doesn't refuse it. It converts a dense model by adding an untrained sparse head, and
  builds a default SPLADE stack on a bare checkpoint, logging only a warning; the worker
  would then index noise and search would quietly get worse. The check reads
  `config_sentence_transformers.json`'s `model_type` with sentence-transformers' own lookup
  (`util.load_file_path`) and default (`"SentenceTransformer"`), so the rule is the one it
  uses to decide whether to convert. It runs after loading, so a name that isn't a model
  gets `load_model`'s error instead.
- **The output is one sparse COO tensor for the batch,** uncoalesced; `_weights_by_row`
  coalesces it and builds one dict per text from its `indices()` and `values()`, starting
  from one empty dict per text, since a text weighing nothing has no entries. An empty
  batch returns `[]` before calling the model: its tensor would come back with shape `(0,)`.

### Chunk length and the models

The old preparation sized chunks in its one embedder's tokens. That assumed one dense
vector, so one tokenizer and one way to count. A schema may now declare no dense vector or
several, and the reranker reads every chunk too.

- **Chunks are sized in words** (whitespace-separated; in Vietnamese, syllables), at sentence
  boundaries, as Elasticsearch's `semantic_text` and Haystack's `DocumentSplitter` do. Why:
  the size is chosen for retrieval quality (how much a hit holds), which no tokenizer
  decides; a model change doesn't mean re-preparing; and words vary less than characters
  between languages and tokenizers (measured once on Vietnamese and English text: XLM-R
  1.10 and 1.31 tokens per word, MiniLM 1.72 and 1.16). The old preparation keeps counting
  in `KB_CHUNK_TOKENS` until it is reworked.
- **Two questions, kept apart:**

  | Question | Can it be checked? | How |
  |---|---|---|
  | Does a model's pipeline cut a chunk off? | yes, exactly | run the model's own tokenization, with its truncation, on what that model reads, and compare the tokens kept with the tokens there were |
  | Does a model read long input well? | no | evaluation (build step 9); a window can be longer than the text a model was trained on |

  So if fit is checked, it is checked by the model's own tokenization, never by a declared
  limit (MiniLM's tokenizer says 512, sentence-transformers cuts at 256) and never by our
  word count. What each model reads counts: an embedder reads `embedded_text`, headings
  included; a reranker reads the question with the text.
- **Not built:** a fit check. With bge-m3 and bge-reranker-v2-m3 (8192 tokens each), a
  250-word chunk is about 275 tokens, so it would always report nothing. Build it when a
  model with a small window is configured. Counting stays outside the protocols: a local
  adapter can offer it, a hosted model returns an error or truncates on its own (TEI refuses
  long input unless `truncate=true`). It would be a measurement, not a refusal: a cut-off
  chunk still returns its exact text, so ranking suffers, not a guarantee (section 2).
- **The chat LLM is a different constraint:** it reads many passages at once, so its limit
  decides how many passages fit its context when an answer is assembled, not how long a
  chunk is.

### Filter expressions

- **AND / OR / NOT over schema fields and chunk ids.** One mechanism for every filter. Why:
  today's fixed fields plus `attributes` can't OR across fields.
- **Methods are the API:** `KbChunks.document_id.eq(x)`, `in_(…)`, `any_of(…)`. Why: they read plainly and
  type-check under strict mypy. Operator overloading (`==`, `|`) may come later as sugar over
  the methods, only if they prove ugly.
- **Combinators are functions, the nodes frozen dataclasses:** `and_(…)`, `or_(…)`, `not_(…)`
  build `And`, `Or`, `Not` (trailing underscores because `and`, `or`, `not` are keywords, as in
  SQLAlchemy). `type Filter = Equals[Any] | In[Any] | AnyOf[Any] | And | Or | Not | Everything`
  refers to itself.
  - **The checks live in the nodes' `__post_init__`**, so a node built directly is checked too.
    The functions only turn their arguments into a tuple.
  - **`and_` and `or_` need at least one filter.** Why: an empty AND matches everything, so
    `delete(where=and_(*conditions))` with an empty list would empty the index (the old
    `ChunkFilter()` problem). One filter is allowed: it's harmless, and lists of conditions
    vary in length.
  - **`Everything()` matches every chunk, and is accepted wherever a filter is,** writes and
    combinators included, like SQL with no `WHERE`: `delete(where=Everything())` empties the
    index as `DELETE FROM chunks` empties a table. Why that's safe when an empty `and_()`
    isn't: the danger is emptying the index by accident. An empty `and_()` comes from a list
    of conditions that turned out empty; `Everything()` has to be written out, so the intent
    is clear at the call site. It names no field, so it fits every schema. It's a frozen
    dataclass with no fields, like the other nodes, so two compare equal.
    - Its uses: an app without access control passes it as every run's `where` ("The
      guarantee slots"); tests and indexing code read or clear a whole index with it.
    - In Qdrant it becomes a filter with no conditions, which matches every point, also
      nested (`not_(Everything())` matches none).
    - Rejected: allowing it in reads only, with writes keeping `Filter` (a second filter type
      on every write signature, for a case the call site already makes plain); `where:
      Filter | None` on `search` (`None` meaning "everything" fails open when a variable is
      `None` by accident).
  - **Each argument must be a filter**, checked at run time. Why: fields don't define `__eq__`,
    so `KbChunks.version == 2` is `False`, not an error; filters built at run time arrive as
    `Any`. The check reads its classes from the `Filter` alias, so a new node can't be missed.
- **Each backend compiles the expression tree:** Qdrant into must / should / must_not, the
  in-memory index into a predicate. A construct the backend can't run, or a field outside the
  index's schema, fails at compile time, before any work. The children are compiled first, so
  the whole tree is checked even where `or_` would stop early.
  - **The schema check is shared:** `check_filter` walks the tree once, before either backend
    compiles it, and compares each field with the schema's as an object, not by name.
  - **Two Qdrant conditions don't map one to one.** Floats and datetimes match by a range
    from the value to itself. Why: Qdrant can't match a float exactly, and a datetime stored
    as a string would miss the same instant written with another offset. An `in_` or
    `any_of` with no values becomes a filter matching nothing. Why: Qdrant reads an empty `should` as no
    constraint and matches every point.
- **`in_` on `One` is its own node, `In`, not an `AnyOf`.** Why: `AnyOf` treats the chunk's
  value as a collection, so on a `str` field it would match by characters. Its first caller
  is the access filter for a manager (`collection_id.in_(…)`); an empty `in_` matches
  nothing, so a manager of no collection sees only what their groups allow.
- Not yet: filtering by chunk ids (first caller: re-checking earlier candidates).

### Lookup sources (built)

A lookup is one of the index's `lookups`, given when the backend is built, and the
engine derives a scan from it as it does from each vector ("One set of embedders for
writing and searching", above; until 2026-12-09 a `LookupScan` was registered with the
index in a `SearchableIndex`). The rules below are unchanged.

```python
index = QdrantIndex.open(
    …,
    embedders={KbChunks.dense: bge_m3},
    lookups={"lookup": parse_reference},  # the app's parser
)
engine = Engine(validity=validity, indexes={"chunks": index}, rerankers={"bge": bge})
statement = (
    search("chunks")
    .retrieve(scan("dense", depth=50), scan("lookup", depth=20))
    .merge(Rrf())
    .rerank("bge")
    .take()
)

parse_reference("Điều 12 Nghị định 145/2020 quy định gì?")   # the app's parser
# → KbChunks.references.any_of(["nd-145/2020:dieu-12"])
parse_reference("Thời giờ làm việc tối đa là bao nhiêu?")     # → None
```

A question naming what it asks about by an identifier (an article number, an error code, a
product number) wants the chunks that identifier names, exactly. Dense search blurs numbers
("Điều 12" and "Điều 21" embed alike), and BM25 only partly helps ("12" is in dates and
amounts too). A lookup fetches those chunks by a filter instead, and joins the fusion as one
source among the others.

- **The framework knows only a function from question to filter:**
  `parse_filter: Callable[[str], Filter | None]` (`FilterParser`). Which fields it filters and
  what their values mean are the app's: no idea of a "reference" is in the framework. The
  same source serves a recipe corpus ("step 3 of the lasagna recipe"). A parser may be a
  grammar (regex) for identifiers with a rigid form, a list of known values (a gazetteer)
  for names such as titles, a model, or a mix; any of them fits the type, stateful ones
  included. Its input is the question alone: a follow-up's "nghị định đó" is resolved before
  search, by condensing the conversation.
- **`None` finds nothing and reads no index.** Why: most questions name nothing, so the
  lookup must fall away cleanly. An empty list leaves RRF's result exactly what the other
  sources give, keeps one list per source, and costs no round trip. Never `Everything()`:
  "nothing to look up" must not become "match all".
- **The parsed filter is ANDed with the run's `where`,** and checked against the index's
  schema on every run (it's built from each question): not a filter → `TypeError` naming the
  source, another schema's field → `SchemaMismatchError`. Why: a lookup is the easiest place
  to bypass access control by accident; this way any parser, a model's included, can only
  narrow what the asker sees. Validity gates its hits as it does every source's. The
  parser's own errors pass through.
- **Every hit scores 1.0:** a chunk matches or it doesn't. Why not `float | None`: every
  `score` read (`Candidate.score`, `Passage.score`) would become optional for one kind of
  source. A score here reads, vaguely, as how certain the retrieval is; only RRF and the
  reranker compare across sources, and both ignore it.
- **Hits come in chunk-id order, cut at the source's depth.** The order means nothing, and
  doesn't need to: exact matches have no natural order ("Điều 1" across 300 documents has no
  first), and with RRF's `k = 60` rank 1 adds 1/61 and rank 20 1/80, so the reranker decides.
  It's stable, which evaluation needs, exists for every schema, and is the order Qdrant's
  `scroll` gives for free. Rejected: an `order_by` field, which not every schema has, and
  which asks the app a question with no good answer. When more chunks match than the depth,
  the ones kept are arbitrary: a filter that broad isn't exact, so the fix is a narrower
  parser or a deeper source.
- **Every match is read before the cut,** since `Index.find` has no limit. Fine at this
  scale with precise parsers. When a trace shows a lookup reading too much, add `limit` to
  `find`: Qdrant's `scroll` already returns id order, so callers see no change.
- **Its domain parts live in the app:** the parser, and a field of normalized keys filled at
  preparation (e.g. `nd-145/2020:dieu-12`), since display text such as headings would match
  fragilely ("Pick up here", "Reference keys").

### Windows (built)

```python
statement = (
    search("chunks")
    .retrieve(scan("dense", depth=50))
    .rerank("cross_encoder")
    .take(
        window=Window(
            partition_by=(KbChunks.document_id, KbChunks.document_version),
            order_by=KbChunks.position,
            chunks_each_side=1,
        )
    )
)
passages = prepared.execute(query, limit=5, where=access)

passages[0].chunk    # the passage's chunk: what was ranked, what is cited
passages[0].window   # tuple[Chunk, ...]: the chunks around it in position order, passages[0].chunk once
"\n".join(chunk.text for chunk in passages[0].window)   # reads in the document's order
```

Chunks are cut small so each fits the embedder and the reranker, and a short text ranks
precisely. Read alone it's often too little: an article over 450 words is split, so the
clause that matched misses the exception in the next one; a chunk starting "In the cases
above, …" has its subject in the one before; a lookup finds "article 12" clause by clause.
Bigger chunks only trade one failure for another, since a long chunk mixes topics and ranks
worse. A window **ranks by the small piece and reads the big one** (sentence-window
retrieval in LlamaIndex, the parent document retriever in LangChain). Status: windows
built 2026-11-27; arranging them (`result.stretches`) built 2026-11-29.

Words: a *hit* is what an index's search returns (`Hit`, a chunk and its score). A
passage's chunk is the one it was ranked for, what `passage.chunk` holds; the other chunks
of its window are its *neighbours*.

- **Context on each passage, not more candidates.** The ranked list stays the passages', and each
  passage carries its neighbours. Why: as candidates, neighbours would compete for `limit`
  (`limit=5` filled with the top two passages' surroundings), could outrank the chunk that brought
  them, and a rerank after them would pay for chunks nobody asked for. More candidates is
  the right shape for following links, where a cited article is itself an answer: that is a
  later `expand` on `Candidates`, not this.
- **A setting of `Take`: `.take(window=Window(…))`,** default `None`. Why: the window runs
  inside `Take` (below), and `Take` is the one place passages are built, so the statement's
  order stays the running order. Rejected: `.expand(…).take()`, which reads as if it ran
  before the cut; `.take().expand(…)`, which makes `Statement` offer a step, so two in a row
  would need refusing.
- **It runs on the passages returned, and nothing else:** final gate → cut at `limit` → read
  the kept chunks' neighbours → validity on the neighbours → build passages. So 5 chunks are
  widened, never the 50 a reranker scored.
- **One `find`, with the run's filter.** Filters have no range, and none is needed:
  positions are integers, so each passage's window is a short list of them.

  ```python
  and_(
      where,
      or_(*(
          and_(KbChunks.document_id.eq(chunk[KbChunks.document_id]),
               KbChunks.document_version.eq(chunk[KbChunks.document_version]),
               KbChunks.position.in_(range(p - n, p + n + 1)))   # p = chunk[KbChunks.position]
          for chunk in kept
      )),
  )
  ```

  The filter goes in, so a neighbour can't show a chunk the asker can't see; validity
  checks the neighbours in one call, since they enter after the final gate. A neighbour
  hidden by either is missing, so a window can have a gap.
- **The settings, named as SQL's window functions name them** (`OVER (PARTITION BY …
  ORDER BY … ROWS BETWEEN n PRECEDING AND n FOLLOWING)`), as the API follows SQLAlchemy:
  - `partition_by`: the fields that together identify one sequence, the run of chunks
    `order_by` counts through; a window never crosses its edge. Each a `One` equal to
    the passage's chunk's value. It may be empty, when the whole index is one sequence (one book, a
    log with one global number; SQL's `OVER (ORDER BY …)` with no `PARTITION BY`):
    the `order_by` contract then holds across the index. It has no default, so an
    empty one is always written out (`partition_by=()`), seen like `where=Everything()`;
    a forgotten field is the duplicate case below. Several, since a sequence is often a composite key: the server
    numbers chunks per version, so `(document_id, document_version)`, or with only
    `document_id` a window would also read the other version's chunks while both are
    indexed, left for validity to drop. Existing fields, not one key field the app
    would add and fill for each way of grouping. Not `Many`: "the same group" would be
    ambiguous, and sharing any value would cross sections. Rejected names: `within`
    (weak), `group_by` (SQL's collapses rows, and it names the arranging step's
    grouping), `sequence_by`, `same`, `bounded_by`;
  - `order_by`, a `One[int]` whose values are **unique and consecutive within each
    partition**: a stored numbering, filled at preparation (`position`). SQL can frame
    rows over any order because it numbers them while reading the partition; reading the
    partition is what the window avoids, so the numbering must already be there. mypy
    checks the `int`; the docstring states the rest. A gap is normal (a neighbour hidden
    by the filter or validity looks the same) and leaves the window shorter. A duplicate
    usually means `partition_by` lacks a field (a version): the window stays
    deterministic (by `order_by`, then chunk id) and doesn't raise mid-search, and the
    `2n + 1` bound holds only for unique values. Wider types (a timestamp) would need
    nearest-before/after queries per passage or reading the partition; numbering them at
    preparation serves instead, and a frame in the field's own units (SQL's `RANGE`) can
    join later as another kind of frame. Kept as `order_by`, not renamed `position`: the
    SQL pair reads as one idiom, and the contract lives in the docstring;
  - `chunks_each_side`, a positive `int`, with its unit in its name (a bare `size`
    wouldn't say 1 in all, 1 each side or 1 word).

  Preparing checks that the fields belong to the schema of the statement's index, like
  a source's vector.
- **The window reads from the statement's index** (`search("chunks")`, section 5), which
  `_take` passes to the window's helper; the helper takes the index as an argument and
  never looks one up. Not on each `Candidate`: one fact per run, known before any
  candidate exists.
- **The window is the only per-passage bound.** At most `2 × chunks_each_side + 1` chunks per
  passage, read and returned, both known from the statement: the window is in the filter, so
  the index reads only what is kept (the lookup's "every match is read before the cut",
  avoided). A parent field narrows it rather than widening it: `partition_by=(document_id,
  document_version, section)` keeps the window inside the passage's article. No "whole section" mode: it is the
  unbounded case; a wider window covers it at a known cost.
- **`limit` counts passages.** `limit=5` returns at most 5 passages, each one ranked chunk with its own
  trail, and up to `5 × (2n + 1)` chunks of text. Why: `limit` keeps one meaning in every
  statement, so statements with and without a window return the same passages and are scored
  alike, and a citation points at the clause that matched.
- **`passage.window_chunks` is `tuple[Chunk, ...]`:** position order, `passage.chunk` exactly once among
  them, found by `chunk.id == passage.chunk.id`. Plain chunks: neighbours were never
  ranked, so they have no trail or score. A tuple, since `Passage` is frozen. Without a
  `Window` it is `(passage.chunk,)`: the passage's chunk alone is its own window, so readers never
  branch, and the arranging step (below) takes any result. Rejected: `before` / `after`
  (reading would always take three pieces), `None` (every reader branches, and means "show
  the passage's chunk" like a one-chunk window), `()` (reads as "no text").
- **Named `window`** (`Window`, `passage.window_chunks`), the technique's usual name. The
  rule is a `Window`, the chunks it gives one passage are its `window_chunks` (renamed
  2026-11-29 from `passage.window`, which gave one word two meanings beside `Take.window`).
  Rejected: `WindowSpec` for the rule (`Take.window` would still hold a spec named "window"),
  `frame` for the chunks (SQL's term, unknown to most readers), `context` (reads as an LLM's
  context, Python's context managers, a request context), `neighbours` and `surroundings`
  (both read as excluding the passage's chunk).
- **Windows may overlap; the result arranges them for reading (built).** Passages at positions 4
  and 5 with `chunks_each_side=1` give [3, 4, 5] and [4, 5, 6]. `execute` returns a result
  with two views of the same passages (decided 2026-11-29; names may still change):

  ```python
  result = prepared.execute(query, limit=5, where=access)
  result.passages    # one per ranked chunk, best first: citing, scoring, explaining
  result.stretches   # the same chunks arranged for reading
  for stretch in result.stretches:
      stretch.chunks   # in order_by order, each once
      stretch.passages # the passages whose chunks sit in it, best first, with their trails
  ```

  - **Stretches are a flat list:** a group's (the `partition_by` values) stretches sit
    together in `order_by` order, and groups come in the order of their best passage, since
    models use the start of their context best ("lost in the middle", Liu et al., 2023).
    Inside a group `order_by` wins over rank, so "in the cases above" follows the cases.
  - **Windows that overlap or touch merge** (consecutive `order_by` values); a missing
    value, never read, hidden by the filter or validity, or held by no chunk, splits a
    stretch, so the reader can show the break. Chunks sharing a value keep the window's order, by chunk id.
  - **Without a window,** each passage is its own stretch, in rank order: no partition or order
    is known, so nothing merges.
  - **Why on the result:** a separate `arrange(passages, window=…)` had to be found, and
    took the `Window` again, so a different one could arrange wrongly. The prepared
    statement knows its window, so `execute` arranges the stretches with it
    (`engine/stretches.py`, a pure function) and the result holds both views as plain
    data. `Take` still builds one passage per ranked chunk, so `limit` counts passages and
    the evaluation reads `result.passages`.
  - **Arranged by the engine, not by the result** (changed 2026-11-29). At first the result
    held the `Window` and arranged on first read (`cached_property`). That put a second
    "window" on the result beside `passage.window_chunks`, and a `Window` import in
    `results.py`, to save arranging at most `limit` passages, which costs nothing.
  - Rejected: merging passages in `Take` (`limit=5` could return 3 passages, and trails
    would fold together); a stage `.take(…).arrange()` (a statement's return type would
    depend on its last stage, and the evaluation needs passages anyway); dropping shown
    chunks from later windows (a later passage's chunk can sit in an earlier window, leaving
    that passage a hole where its chunk was).
  - Tests: the "Reading the windows" section of `tests/engine/test_window.py`, written
    ahead of the code.
- **Fitting a small model's context is the answer step's job,** since only it knows the
  tokenizer and the context size (`KB_CHAT_CONTEXT_SIZE`); the framework counts no tokens.
  The text grows as `limit × (2n + 1) × chunk size`, so:
  - shrink chunks when adding a window: 150-word chunks with `chunks_each_side=1` read about
    as much as 450-word chunks alone, and rank sharper. Chunk size, `limit` and the window
    are chosen together;
  - arranging removes the overlap, often the biggest saving, since passages cluster;
  - fill a budget in rank order: every passage's chunk first, best first, then neighbours nearest first
    while they fit, so the window is the most context a passage gets, not what it always gets;
  - compare `limit=3, window=1` with `limit=9, none` (the same text) on the question set,
    graded on windows (`graded_unit="window"`), with `mean_chunks_delivered_at` showing
    both deliver about as much text. Graded on the ranked chunk alone, a window holding
    the answer beside its chunk would count as a miss (built; section 13, "Graded
    units");
  - later, with agents: small passages and an "expand passage p2" tool (section 12).
  - Rejected for now: compressing neighbours (picking sentences, an LLM's summary), which
    costs a model call per passage and weakens "passages carry the source's own words".
- **In the server:** `KbChunks` already has `document_id`, `document_version` and
  `position`, so a window within the document needs no re-indexing; one within an
  article needs a section field, added with the reference keys' collection change ("Pick up here"). `position` isn't
  indexed: Qdrant filters it after narrowing by the indexed `document_id`; measure before
  indexing it. Smaller chunks are a preparation change, chosen by evaluation.
- **Built:** `Window` in `engine/stages.py`, `Take(window=…)` and `take(window=None)`,
  `Passage.window_chunks`; the check against the index's schema in `prepare`; and in
  `engine.py`, `_window_chunks` (one `find` with `and_(where, or_(_near(…) …))`, validity on
  the neighbours only, then each kept chunk's partition cut to its range by `_window_chunks_of`).
  Tested in `tests/engine/test_window.py`.

### Generated entries

An entry's text isn't the source's words, so it can't be a chunk's `text`. Entries get their
own schema with a field that points to chunk ids. A source stage searches the entries and
returns the chunks they lead to, recording "found through" in each candidate's history. They
become a separate source, not a special case inside the index.

This is a **resolving source**: it searches one index (the entries) and returns chunks of
another (its *target*, the chunks). It is registered under its target, holding the
entries index inside it, so a statement's `FROM` stays the chunks (section 5).

- **It resolves through the target index's `find`, with the run's filter.** What it returns is
  then checked on the chunks' own schema, whatever the entries hold. Validity runs on the
  resolved chunks as usual.
- **It keeps one entry per chunk, the best ranked.** Several entries can lead to one chunk, and
  RRF would otherwise count it several times in one list.
- **Its ranks are given after resolution,** counting only the chunks it returns. Why: a gap in
  the ranks would reveal that something hidden ranked above.

### Several indexes

**A statement's candidates are chunks of one index.** Other indexes may lead to them (a
join) or narrow them (a semi-join); only a union across indexes (federated search, below,
later if ever) would return rows of several. `union(…)` of chains on one index is designed
(section 5, "Branches and rewrites"), and refuses branches on different indexes. This is a design rule, not a limit for now (decided 2026-11-27). Why:
everything that assumes one index holds whenever no other index's rows enter the
candidates: the chunk id as the key of fusion, validity and the trail; one `where` per
run; one validity port; one kind of passage; one index for the window (and later
`expand`) to read.

SQL draws the same line. Our `Index` is a SQL **table**, and its vectors and indexed fields
are the table's **indexes**, its access paths:

| SQL | Rows that come out | Here |
|---|---|---|
| `SELECT … FROM table`, the planner combining several of its indexes (a bitmap OR, an index merge) | the table's | a `Retrieve`: several sources (dense, sparse, lookup) reaching one index's chunks, fused by RRF |
| a join through a side table (`entries JOIN chunks ON entry.chunk_id = chunk.id`) | the chunks, ranked by the side table | a resolving source ("Generated entries"): searches the entries, returns chunks of its target |
| a semi-join, a subquery in `WHERE` (`document_id IN (SELECT …)`) | the chunks, ranked by their own sources | a scope step before `retrieve` (below) |
| `UNION ALL` of two `SELECT`s from one table | the table's | `union(…)` of chains on one index (section 5, "Branches and rewrites"; designed) |
| `UNION` of two complete `SELECT`s from different tables | rows of several tables | a union across indexes (below, later if ever) |

- **The statement names the index (`search("chunks")`, its `FROM`; section 5),** and
  sources are registered under the index whose chunks they return, a resolving source
  under its target. So the rule is the registry's shape, the chunk id stays a sound key,
  and the window (later `expand`) reads the statement's index. A `Candidate` never
  carries one.

**A scope step (a semi-join): the preliminary search narrowing the main one.** Coarse to
fine: search summaries or titles first to shortlist documents, then search chunks only in
them.

```python
statement = (
    search("chunks")
    .scope("summaries", scan("dense", depth=10), by=(Summaries.document_id, KbChunks.document_id))  # names to settle
    .retrieve(scan("dense", depth=50))
    .rerank("cross_encoder")
    .take()
)
# the scope names its own index, with its own sources registered under it
# runs as: shortlist = the summaries' top 10 → retrieve with
#          and_(where, KbChunks.document_id.in_(shortlist))
```

Not designed yet; what it must get right:

- **The scoping search gets `where` too.** The main search has it, so nothing hidden comes
  out either way; but without it, hidden documents would take shortlist places, so visible
  ones lose out and fewer results hint that hidden ones matched. The reason the filter
  goes inside the index, again.
- **An empty shortlist narrows to nothing:** an empty `in_` matches nothing; never
  `Everything()`, as with the lookup's `None`.
- **The two fields share a type,** checked by a generic: `One[T]` on the entries, `One[T]`
  on the chunks.
- **The trail records it** ("scoped by summaries, rank 3"), so a passage still answers
  "why is this here?".
- **The type-state stays simple:** `Query.scope(…) → Query`, still one query,
  followed by one `retrieve`.
- Open: whether validity checks the shortlist. A stale summary could take a place in it;
  the main search's gates still catch stale chunks.

**A union across indexes: how federated search would come, if ever.** It would lift the
one-index rule of `union(…)` (section 5), keeping the word: rows of several statements side
by side, one idea. Fusing indexes that hold different things (regulations and an FAQ)
inside one `Retrieve` stays rejected: chunk ids would need `(index, id)` in fusion, validity and the trail; one `where` would have to fit
every schema; validity would mean something different per schema; passages would come with
different fields, and the window would read several indexes. As a union, each side is a
prepared statement, run with its own `where`, validity and window, untouched; only the union
is new: fusing the sides' ranked passages by `(side, chunk id)`, and passages naming their
side. One combinator, nothing built changes. Until a caller needs it, corpora go in one index
with a `collection` field, or run as separate statements the app shows separately.

Patterns that use several indexes, and where each belongs:

| Pattern | What it does | Where it goes |
|---|---|---|
| Multi-representation indexing (generated entries: questions, summaries, keywords) | Searches another representation of the same chunks, fused with the chunk sources | A resolving source in the same `Retrieve` (a join) |
| HyPE (questions generated per chunk, matched question to question) | The same, with questions | Several vectors on the chunk (`MultiDense`, max-sim; a plain source), or a resolving source over an entries index when the questions need fields of their own; never federated |
| Two embedding models side by side (a model migration) | Compares or fuses old and new vectors | Two vectors of one index, as now |
| Hierarchical, coarse-to-fine retrieval | Finds the top documents (summaries, titles), then searches chunks only within them | A scope step on `Query` before retrieve (a semi-join), producing a filter, not candidates |
| Small-to-big, parent document, neighbours | Fetches the chunks around each hit returned | A `Take`'s `Window` (section 6, "Windows"), with validity on what it adds |
| Citation following | Follows a references field to the cited articles ("theo quy định tại Điều 5 …") | An `expand` variant over a field |
| Pseudo-relevance feedback, iterative retrieval | Reads the top hits and forms a better query | The controller, running two statements (section 8) |
| Federated search (corpora with different schemas) | Fuses rows of several indexes | A union across indexes (above), later if ever |

### The guarantee slots

The engine can't enforce access or currency on data it doesn't understand. So the frame has
fixed **slots**, and the app fills them:

```text
framework (generic)                          app (server) fills
──────────────────────────────────────────   ─────────────────────────────────────
schema: declared fields, types, indexes   ← document_id, version, groups, collection…
chunk = id + text + field values
filter expressions over fields
filter slot:   a filter, required each run ← access: "shares a group OR manages the collection"
validity slot: chunks → ids to keep         ← "document active, last indexed version"
stages, the engine, prepared statements, gates
```

- **Every slot must be filled.** No run starts without a filter, and no engine is built
  without a validity check. An app with no access control says so with an explicit
  `where=Everything()`, and one with nothing to check passes `AlwaysValid()`, so each absence
  is visible. Why no separate `AllowEverything`: `Everything` is already a `Filter`, so the
  engine passes it to every source unchanged, and one idea keeps one word.
- The engine decides *where* the slots apply: the filter goes into every source and a `Take`'s
  window (later every expand), and the validity gate runs where candidates enter, again
  before `Take`, and on a window's neighbours.
- **What the filter means is the app's design, not the framework's.** The framework calls the
  slot a filter, not access: the server's holds access, but nothing in the framework depends
  on that, and another app may filter by anything. How the app builds it (which fields,
  combinators or a denormalised field) is decided in the app.

### Filters, gates, validity and cuts

One word per idea, since all four narrow the results:

| Word | Means | Applied |
|---|---|---|
| **filter** | a `Filter` expression over chunk fields, evaluated by the index; each run's `where` is one, and the server's holds access | inside the index, before ranking |
| **gate** | a point in the engine where every candidate must pass a check, whatever the statement says | in code, after search |
| **validity** | the check a gate runs: should anyone be served this chunk now? Its truth lives outside the index | at each gate |
| **cut** | keeping the top N by rank, judging no content (`depth`, `limit`) | in each stage |

- **Access is a filter, validity isn't.** Access's truth is on the chunks (their groups) and
  must apply before ranking, so `limit` fills with visible chunks and hidden ones never leave
  the index. Validity's truth is in the app's database (document active, `indexed_version`)
  and changes without the chunks being rewritten: the version switch is one row. As a filter
  it would list every document's served version, or need a flag on every chunk, rewritten at
  each switch, which would lose the one-row switch. Stale chunks are few and short-lived, so
  checking after search costs little recall.
- **A condition whose truth is kept on the chunks belongs in a filter,** not in validity: a
  filter applies before ranking. A regulation's legal effect (in force, replaced) is such a
  field: a filter ("in force only") or a marker on the passage, the app's choice, never hidden
  silently by validity.
- **Later:** a statement-level filter (`.where(…)`: a collection, "in force only") is a
  `Filter` the engine ANDs with each run's; prunes (thresholds, dedupe) are stages that cut
  by score. Neither is a
  gate: a gate always runs, and a statement can leave a stage out.

### Failing closed, degrading gracefully (decided 2026-12-07)

A search calls several things that can fail for reasons outside the code: models over a
network, an index, the app's validity check. Without a rule, each failure is handled as
it comes up, and two bad outcomes become easy: a search failing because an optional
model was slow, or a search going on without a check it promised.

- **A step that only improves the ranking degrades; a step holding a guarantee or
  supplying the evidence fails.** Rewrites, reranks and, later, generated entries only
  add candidates found in the same filtered index, or reorder them: without them the
  result is worse, and every guarantee still holds. The filter and validity fail
  closed: if validity can't be asked, nothing is served. An index that can't be read
  fails too: an empty result would say "nothing found" when the truth is "search
  unavailable", and the app answers the two differently (a 503, not "no documents say
  this"). This is graceful degradation for the first kind and failing closed for the
  second.
- **A fallback only ever shows less, never more.** Rewrites and reranks keep it by
  construction: everything they touch has passed the filter, and the gates still run.
  A fallback that could widen what's shown is not a fallback but a hole.
- **Each role protocol names its own error for "the model failed"; only that error
  degrades.** `RewriteError` today, `RerankError` with the rerank fallback. Anything
  else is a bug and passes through. Why: the adapter is the only part that knows which
  failures are the model's (a timeout, a server down, a reply cut off) and which are
  code's; a blanket `except Exception` would let a broken adapter hide in fallbacks.
  Errors from the engine's own pool keep the codes they have (`"late"`, `"refused"`).
- **A degraded step does what it does without the part that failed; it never searches
  with something the statement didn't name.** A retrieve reading a failed rewrite gives
  empty lists; a rerank whose rewritten question failed judges against its default, the
  query as asked; a rerank whose reranker failed keeps the order it was given. Why not
  the query as asked in place of a failed rewrite: in a union that only repeats the
  branch on the query as asked, and the result would disagree with its statement and
  its trail (section 5, "Branches and rewrites").
- **Every fallback is on the result, by name and code** (`failed_rewrites`; later a
  sibling for reranks, the code type renamed from `RewriteFailure` to one shared by
  every step). The engine reports and the app decides: log, count, retry, or answer
  that search is unavailable. Why the app: only it knows whether a worse answer beats
  none.
- **A deadline cuts waits, never stages.** `rewrite_timeout_seconds` bounds the wait for
  rewriters; scans, merges and reranks always run in full on the texts there are. Why:
  a stage runs in the calling thread and can't be stopped; a result cut by load
  couldn't be repeated, so evaluation couldn't trust a run; and a decomposed result
  missing some groups could pass for complete. A stage's cost is known from the
  statement (the scans' depths, the rewriters' and the decomposer's `max_queries`), so
  a statement too slow is changed, and a bound on the whole request is the app's (the
  server's request timeout).
- **The risk: degradation hides outages.** A reranker that always fails makes every
  search quietly worse. Bounded by the report on every result, by evaluation treating a
  fallback as a spoiled measurement (a run with fallbacks doesn't measure the statement
  it names, so runs record them per question and a comparison flags them), and later by
  a circuit breaker.
- **Later:**
  - **The rerank fallback:** a `RerankError` in the `Reranker` protocol, raised by
    remote rerankers (an HTTP timeout, a server down); the stage keeps the order it was
    given, with no rerank entry in the trail. Scores then change meaning: thresholds
    (`KB_MIN_SCORE`, `KB_MIN_PASSAGE_SCORE`) read rerank scores, and an RRF score
    against them is nonsense, so the result must say the rerank was skipped and the app
    chooses (skip the threshold, or decline to answer). A local CrossEncoder fails
    mostly from bugs or memory, which raise. A deadline on reranks (a pool, as for
    rewrites) is a separate decision.
  - **A circuit breaker:** while a model is down, every search still waits for it or
    takes a pool slot before falling back. After repeated failures the engine would
    skip its calls for a while, reporting them as failed. Not needed while the pool's
    refusals bound the damage.

### How the slots plug in

**Validity: a port the engine holds.**

```text
engine = Engine(validity=ServedVersionsOnly(session_factory), indexes=…, rerankers=…)
# validity's Protocol: chunks → ids to keep
```

- It is part of the frame, not a stage the app writes into statements. Why: a statement author
  or an agent could leave a stage out, and stale results would pass.
- It doesn't depend on the asker ("is the document active, is this its indexed version?"), so
  it belongs to the long-lived engine.
- **The port: `valid_ids(chunks: Sequence[Chunk]) -> Set[UUID]`, the ids to keep.** A port
  (ports and adapters): the package defines the shape, the server's adapter queries Postgres,
  and the package never imports a database. Why this shape:
  - **It can only narrow.** The engine keeps a candidate only if its id is returned, so an
    adapter can't add, swap or reorder chunks, and extra ids are ignored.
  - **It fails closed.** A buggy adapter returning nothing serves nothing, which is noticed at
    once. Returning the ids to drop would fail open: stale and deleted chunks served.
  - **It's batched:** one call, so one query, per gate. Never one per chunk (the N+1 problem).
  - **It takes chunks,** so the adapter reads its own schema's fields (`document_id`,
    `version`); the package needn't know which fields identify a version. Not candidates:
    the app never imports engine internals.
  - Rejected: returning chunks (could widen), one flag per chunk (positional, so a misaligned
    list keeps the wrong chunk), one chunk per call (N+1), verdicts with reasons (no need yet).
  - Synchronous for now; an async port comes with an async `execute`.
- **Where a run calls it:**
  - **where candidates enter:** after `Retrieve`, inside a union's branches too (each
    retrieve gates its own; one call per union is a possible later optimisation,
    section 5), and later after `expand` too, so no stale chunk
    costs a reranker call and every later stage works on valid candidates. After a retrieve with
    several sources, the chunks of every list go in one call, then each list is filtered: the
    ranks fusion reads stay the sources' own.
  - **again inside `Take`, before the cut:** a safety net, since a document can be deleted or
    its version switched while a reranker runs (a second or more on CPU), and a future stage
    could add candidates without its gate. It costs one query, on the candidates left.
    `Take` cuts from what passes, so `limit` still fills when it can, and it is the one place
    passages are built: "only after the final gate" is then true in the code.
  - **on a window's neighbours** (section 6, "Windows"), designed: they enter after the
    final gate, so they're checked in one more call, on the neighbours only.
  - An app with nothing to check passes an explicit `AlwaysValid()`.

**The filter: given to each run.**

```text
access = self._read_access_filter(principal)   # server service, with its own DB session
passages = prepared.execute(query, limit=limit, where=access)
```

- Why each run, over a policy the engine holds (asker → filter): it is simpler. The framework
  has no asker type and no per-request plumbing. In the server, building the filter needs a
  DB lookup (the principal doesn't carry its groups or managed collections), and services
  already check permissions with a DB session.
- The cost: that the filter holds the right access rests on the app, not on structure. A call
  site that passes a filter that's too broad breaks it. The server keeps it robust by:
  - **one service runs searches** (`SearchService`); `/search`, `/answer` and agents all go
    through it. It holds the statement prepared at startup, never the engine, so it can run
    that checked statement and nothing else (least authority);
  - a test of the filter that service builds for each kind of asker;
  - planned: an import-boundary check in CI: only the wiring builds an `Engine`.
- **When to switch to an engine-held policy:** when agents or other entry points need to run
  statements themselves. The engine sees a filter either way, so the switch stays cheap.
- Rejected: a `Session` holding the filter (section 5).

**One filter for every schema: an access preset.** A run gives one filter, but a statement
may search indexes with different schemas (chunks and generated entries), and a filter's
fields are checked against each schema by identity. So the access fields live in a schema
preset that every searchable schema inherits, and the app builds the filter over the
preset's fields:

```text
class Restricted(Schema):  access_group_ids = Many(UUID, indexed=True)
class KbChunks(Restricted): …
class KbEntries(Restricted): …
access = Restricted.access_group_ids.any_of(groups)   # valid on both schemas
```

- An inherited declaration is the same object in every subclass, so the existing identity
  check accepts it on both, and refuses it on a schema without the preset: it fails closed.
- The preset holds every field the access filter names, not only groups: an `or_` across
  fields (my groups, or the collections I manage) must be valid on every schema too. Fields
  the validity adapter reads belong there for the same reason: it is called on candidates
  from every source. Which fields those are is the app's decision.
- `execute` checks the filter against every source's schema before any model is called.
- The cost: entries copy their chunk's access fields when indexed, so a change to a document's
  groups updates its chunks and its entries. A missed update can't leak a passage: the
  resolving source fetches chunks through the chunks index with the filter. On the chunks the
  filter is the guarantee; on the entries it keeps recall (hidden entries don't fill the
  depth) and closes the rank side channel.
- Rejected: a filter per schema in each run (one rule built twice, which can drift; kept as
  the fallback for a schema whose access really uses other fields), a schema → filter function
  (the same, harder to inspect), entries stored in the chunks index with a `kind` field (an
  entry's text isn't the source's words, and every chunk search would need `kind = chunk`).

### Currency: show the last indexed version

How the server fills the validity slot. While a new version waits to be indexed, search keeps
showing the last indexed version. Why: hiding the document would make it disappear during every
re-index (minutes on CPU), and for good if the new version fails to index.

1. **The database records which version is in the index:** `documents.indexed_version` (one
   migration). The worker sets it in the transaction that marks the index job done. The validity
   check keeps a hit when the document is active and the hit's version is `indexed_version`, not
   `current_version`.
2. **Chunk ids include the version** (section 6, "The chunk"), so v2's chunks never overwrite
   v1's.
3. **The write is split around the commit.** This is the pointer-flip pattern: write the new
   copy, switch one pointer, remove the old copy.

   ```text
   handler   index.replace(where=document is x AND version is 2, with_=v2 chunks)
                                                      v1 still served: indexed_version = 1
   worker    commit indexed_version = 2                the switch: one row, atomic
   after     index.delete(where=document is x AND version isn't 2)
   ```

   - `replace` within the version, not `put`: a version prepared again with fewer chunks
     leaves none of its old ones, which validity would otherwise show.

   - From a reader's view the switch is atomic: all of v1, then all of v2, never a mix and never
     nothing.
   - A crash after the commit leaves v1's chunks behind. The validity check already hides them,
     and the document's next index job or `gc` removes them. It's the same idea as "originals are deleted after the commit".

Consequences:

- **Access follows the document, not the version.** Old chunks stay in the index longer. A change
  to the document's groups must update every chunk of the document, whichever version
  (`where=KbChunks.document_id.eq(x)`). Otherwise the old version would be served with stale
  groups: a leak.
- **A failed new version keeps the old one served indefinitely.** That's acceptable, but it must
  not be silent:
  - every passage carries its version, so the API can mark a hit "a newer version is being
    processed" (`current_version > indexed_version`);
  - the failure is visible on the document (operations, build step 8).

## 7. Validation

| When | What | Why |
|---|---|---|
| Preparing (once, at startup) | stage order, by replaying the stages through the steps; every source and reranker registered; one index per retrieve; no vector searched twice | a wrong statement stops the app before it serves anyone |
| Each run, before any work | the question has text; the limit is a positive `int`; the filter is a `Filter` fitting every searched schema | nothing is spent on a run that would fail |
| During the run | empty results, wrong score counts, a tool failing | only known as it runs |

mypy covers statements written in code. Statements built at run time (from config, or by an
agent) still need the checks, so `prepare` always replays the statement (section 5) and keeps
the replayed one. Limits aren't compared with depths: each is "at most" for its own stage.

## 8. Loops

Loops are common in advanced retrieval (retrieve → grade → rewrite → retrieve again: CRAG,
Self-RAG, iterative retrieval). **Statements stay acyclic. A controller above the engine owns
the loop.**

```text
controller (the loop)       run → look at the candidates → next statement, or stop
  └─ statement (acyclic)    validated as a whole, finite, the same gates every round
```

- Every round stays checkable. A cyclic graph can't be fully validated up front.
- Termination is explicit: the controller owns the limits (most rounds, time or cost budget).
- The gates hold every round. The controller re-checks the final output, because a document can
  be deleted mid-loop.
- Possible later: a declarative `repeat(body, until=…, max_rounds=…)` that compiles to the
  controller. Its body is still an acyclic statement.

An agent step continues from earlier results, e.g. `from_candidates(previous).expand(...)`.
These still run as prepared statements, through the same gates.

## 9. Agents that recommend decisions

Retrieval is the agent's evidence layer. The guarantees carry up to the recommendation unchanged.

```text
decision agent (controller)
  1. frame     the decision → what must be known (options, constraints, criteria)
  2. gather    one statement per need  ──→ prepared, run with the user's filter
  3. weigh     options against evidence (the LLM's work)
  4. check     is every claim backed by a passage? does any evidence conflict?
  5. answer    recommendation + cited evidence, or "not enough evidence"
```

| Concern | Provided by |
|---|---|
| No recommendation rests on, or hints at, hidden knowledge | every run is given the user's access filter; the agent holds prepared statements, never the engine or an index |
| No deciding on outdated knowledge | the validity gate on every statement |
| "Why did it recommend this?" | passages with origin; statements logged and replayable |
| Coverage: every constraint that applies, counter-evidence | different statements per need ("supports A", "argues against A", "everything in scope") |
| Knowing when not to recommend | scores and gates, so the agent can abstain |
| Is it improving? | fixed statements per step, evaluated one step at a time |

The framework doesn't make step 3 correct. It guarantees the reasoning starts from permitted,
current, traceable evidence. Step 4 checks the output against that evidence, and that check is
where most of the remaining safety comes from.

## 10. Scope of the first version

Build only the stage kinds that basic search needs: **retrieve, merge, rerank, take**, with the
filter expression and the engine's frame. Add rewrite, expand, prune and the controller when
something uses them. Why: the type-state structure is the costly part to get right; adding
stage kinds afterwards is cheap.

**Package:** the engine is a new uv workspace member in this repo: the distribution
`salemdex-retrieval`, imported as `salemdex_retrieval`. Why not a namespace package
(`salemdex.retrieval`): it needs special care in hatch and mypy, and no member could have a
`salemdex/__init__.py`. Pydantic does the same with `pydantic_core`.

- **Folder:** `packages/retrieval/` at the repo root. Libraries go in `packages/`, deployables
  (server, CLI) in `apps/`.
- **Scope: storing and finding chunks.**

  | In `salemdex_retrieval` | Why here |
  |---|---|
  | schema, chunks, filter expressions | the data being retrieved and the language for selecting it |
  | index backends, reads and writes (`put`, `replace`, `delete`) | the index is what retrieval reads; writing it is the other half (as SQLAlchemy has `insert` beside `select`) |
  | embedders, rerankers | used by both writes and searches |
  | statements, stages, the engine and prepared statements, validity | retrieval itself |

  | In a later package (e.g. `salemdex_agents`) | Why separate |
  |---|---|
  | the controller, agent loops, LLM tools | the controller sits above the engine (section 8); a package boundary makes that layering real |
  | answer generation | separate dependencies; retrieval stays usable without an LLM |

  Why the split also helps safety: an agents package uses retrieval's public API, where
  the only way to run a statement is a prepared statement given a filter. Statements hold
  names, never indexes, so an agent given prepared statements can't reach an index through
  them. The rest is a convention: agents are never handed the `Engine` or an `Index`
  (section 11).

- **Nothing domain-specific.** Every technique in the packages works for any knowledge
  base; regulations, Vietnamese and other domains are the app's (section 12).
- It never imports `document_processor`. An import-boundary check in CI enforces it. Why: the
  engine is generic; turning `chunking.Chunk` into an index chunk (today's `ingest` and
  `address_keys`) is app code, in the server, which declares the schema anyway.
- Its extras hold the backends and models: `qdrant`, `huggingface` (embedder, reranker).
- A separate repo waits until the engine needs its own releases.
- The family follows later, one rename per commit: `salemdex-ingest` (today's
  `document_processor`, moving to `packages/ingest/`) and `salemdex-server` (today's
  `kb_server`). The GitHub repo is already `salemdex`.
- **The `vn_regulation` profile moves to the app** with the `salemdex-ingest` rename, for
  the rule in section 12. It began as an example profile that's easy to use. The framework
  keeps `plain`, the profile machinery and its counter styles (`lower_vn` beside
  `lower_latin`: a numbering style, like CSS's, not a domain rule), and lets the app register
  its own profiles beside the built-in ones. The framework's tests that use `vn_regulation`
  today switch to a neutral example profile of their own.

**Folder layout.** The core modules stay at the top level. Each new kind of part gets a
subfolder when it first arrives.

```text
src/salemdex_retrieval/
  __init__.py              the top level's names ("Import paths" below)
  declarations.py  errors.py  schema.py  filters.py                       core
  checks.py                checks on plain values: check_positive_int, to_finite_float
  vectors.py               Dense, Sparse, VectorValue, VectorQuery (closed unions)
  chunks.py                Chunk, Hit (chunk, score)

  index/                   storing and finding chunks
    __init__.py            Index, InMemoryIndex
    protocol.py            Index, check_batch, check_filter, check_query, check_limit
    _embedders.py          Embedders: the pairing every backend holds (checks, probe,
                           embedding chunks and questions); the bindings, EmbeddedChunk
    in_memory.py           search: filter first, then score every stored value; sparse
                           IDF counted over every stored chunk
    qdrant/
      index.py             search: query_points(using=…, query_filter=…, limit=…)
      filters.py  payload.py
      (index.py also holds _VectorConfigs and the describers; vector_config.py if it grows)

  embedders/               used by both writes and searches
    __init__.py
    protocol.py            DenseEmbedder, SparseEmbedder
    fake.py                a deterministic embedder for tests, the server's too
    words.py               split_words: the default tokenizer
    bm25.py                BM25Embedder, measure_average_length: no model, no extra
    huggingface.py         HuggingFaceDenseEmbedder, HuggingFaceSparseEmbedder: any
                           sentence-transformers model, as Hugging Face names it, behind
                           the `huggingface` extra

  engine/                  retrieval itself (build step 3)
    stages.py              retrieve (sources by name), merge (rrf), rerank (a reranker by
                           name), take, as plain data
    statements.py          search() and the type-state steps:
                           Question → CandidateLists → Candidates → Statement; replay
    sources.py             derive_source: an index with the scans derived from it
                           (Source); VectorScan, LookupScan (DerivedScan, a closed union)
    results.py             Candidate, the trail entries (Found, Fused, Reranked),
                           Passage
    validity.py            the Validity port, AlwaysValid
    engine.py              Engine (the registry, prepare), PreparedStatement and
                           PreparedDecomposedStatement (execute): checking a statement,
                           then running its stages; what each stage does lives below
    rewrites.py            running a run's rewriters at once, normalizing their replies
    retrieves.py           a retrieve: each text by each scan, vector or lookup, gated
    ranking.py             a merge (fuse, RRF) and a rerank
    takes.py               a take: the final gate, the cut, the windows; builds passages
    gates.py               valid_ids: asking the validity port once per gate
    stretches.py           arranging passages' windows into stretches
    call_pools.py          CallPool: model calls at once until a Deadline, refused when full

  rerankers/               with the rerank stage
    protocol.py  fake.py
    huggingface.py         HuggingFaceReranker: a one-label CrossEncoder, same extra

  rewriters/               with the with_single_query and with_multi_query stages
    protocol.py            QueryRewriter (one protocol, from 2026-12-04)
    llm.py                 LlmQueryRewriter: over any Llm, always a JSON list

  llms/                    the models writing text, for the roles built on them
    protocol.py            Llm, LlmMessage, LlmResponse, check_messages
    fake.py                FakeLlm: scripted replies, recorded calls
    openai_compatible.py   OpenAICompatibleLlm, behind the `openai-compatible` extra

  _huggingface.py          what both adapters share: the device, load_model

tests/                     mirrors the source folders, each with its own __init__.py
  index/                   test_contract.py holds the search cases too;
                           test_embedders.py the pairing
  embedders/               one file per adapter
  engine/                  test_stages.py  test_statements.py  test_sources.py
                           test_results.py  test_engine.py  test_rewrites.py
                           test_fan_out.py  …: through Engine and the prepared
                           statements, never a stage module's functions directly
  test_public_api.py       the top level's __all__, written out in full
```

- **`engine/`, not `search/`.** "Search" would otherwise name three things:
  `index.search(query, where=…)` (one source, raw hits), the package, and the `search()`
  builder, so a reader couldn't tell from the call site which one runs.
  - `Index.search` keeps the word every vector store uses for a single-source read.
  - The package is named after the `Engine` it exports.
  - `search()` reads as "a search", which is what a statement is: a way of searching, run
    for any question.
- **`Hit` lives in `chunks.py`,** wrapping a chunk on its way out of the index. The
  engine then imports it from the core, not from `index/`, to start each candidate's
  trail.
- **The embedding helper sits with the backends, in `index/_embedders.py`,** not beside
  the embedder protocols: only backends call it, and it stays private while both
  backends are ours. A third-party backend would make it public.
- **The fake embedder lives in `src`,** as `InMemoryIndex` does. Why: the server's tests need
  one without loading torch.
- **Backends and models sit behind extras** (`qdrant`, `huggingface`). No package
  `__init__.py` imports them.
- **`engine/` modules depend only on those before them here:** stages, statements, sources,
  results, validity, engine.
- **`engine.py` holds both `Engine` and `PreparedStatement`:** each reaches the other's
  private parts (`prepare` calls `_create`, `execute` reads the registry), so one module keeps
  that access inside it. Its run helpers move to a private `_run.py` if it grows too long.
- **`validity.py`, not `gates.py`:** the module holds the check, not the place it runs. A
  *gate* is where a run calls it; "the validity gate" stays a word in the engine's
  docstrings, with no module of its own.

**Import paths (built).** Each public name has exactly one path to import it from. The
question isn't what's public, but which path is the one to use:

| Tier | Holds | Names |
|---|---|---|
| top level | what callers build or call: the vocabulary at many call sites | `Schema`, `One`, `Many`, `Dense`, `Sparse`, `Chunk`, `and_`, `or_`, `not_`, `Everything`, `search`, `scan`, `union`, `fan_out`, `Window`, `Rrf`, `Engine` |
| a core module, or a subpackage's `__init__` | what callers receive, annotate, catch or implement | `errors.SchemaMismatchError`, `errors.StatementError`, `filters.Filter`, `chunks.Hit`, `index.Index`, `index.InMemoryIndex`, `embedders.DenseEmbedder`, `embedders.SparseEmbedder`, `embedders.BM25Embedder`, `embedders.measure_average_length`, `embedders.split_words`, `rerankers.Reranker`, `engine.Statement`, `engine.PreparedStatement`, `engine.Passage`, `engine.TrailEntry`, `engine.Validity`, `engine.AlwaysValid` |
| a module of its own | what needs an extra, or is only for tests | `index.qdrant.QdrantIndex`, `embedders.huggingface.HuggingFaceDenseEmbedder`, `embedders.huggingface.HuggingFaceSparseEmbedder`, `embedders.fake.FakeDenseEmbedder`, `rerankers.fake.FakeReranker` |
| not exported | what only the package uses | `replay`, `Candidate`, the stage classes, the intermediate states, `score_texts`, the `check_*` helpers, the derived scans (`VectorScan`, `LookupScan`, `Source`), and the embedding helper's `Embedders`, bindings and `EmbeddedChunk` |

- **Why not everything at the top:** where a name lives tells the reader what it is.
  `errors.SchemaMismatchError` says more than a bare name, and the protocols adapter
  authors implement shouldn't crowd the namespace every app reads.
- **Why not only the deep modules:** paths like `engine.statements` would become public by
  use, and moving a module would break callers. Deep modules (`engine/statements.py`,
  `index/in_memory.py`) are never an import path; they can move freely.
- **Fakes stay in their own module,** not in their subpackage's `__init__`: the import line
  then says it's test code, and `.fake import` outside `tests/` is easy to find.
  `InMemoryIndex` isn't a fake: it's a real backend for single-process runs and the
  reference behaviour, so `index` exports it.
- **There is no `execute` function:** `PreparedStatement.execute` is the one way to run a
  statement, so none runs unchecked, and none without a filter.
- **`AlwaysValid` isn't at the top,** though it's built: only apps with nothing to check
  and tests use it, and the top level shouldn't suggest it's the usual choice.
- **`tests/test_public_api.py` pins the top level's `__all__`,** written out in full, as
  the golden payload test does: a name joins or leaves the top level only by a change a
  reviewer sees.

**`Index.search` (built):**
`index.search(query, *, vector, where, limit) -> list[Hit]`.

- **`query` is the question's text, and `vector` the schema vector to search** (since
  2026-12-09; before, the caller passed a `VectorQuery` it had embedded). The index
  embeds the text with the embedder that fills `vector` ("One set of embedders for
  writing and searching", section 6), into a `VectorQuery`: `DenseQuery | SparseQuery`,
  later `| MultiDenseQuery`.
  - The query carries its vector, so the backend knows which named vector to search.
  - Its numbers are checked where they enter (`Dense.query`, `Sparse.query`).
  - The union is closed, so each backend `match`es on it and ends with `assert_never`. mypy
    then points at every backend that hasn't learned a new kind.
- **One query per call.** Several sources are the engine's job: it calls `search` once per
  source and merges by rank.
- **`check_query(query, *, schema)`** in `index/protocol.py`: the query's vector must be the
  schema's own, compared as an object, as `check_filter` compares fields. Another schema's
  vector with the same name raises `SchemaMismatchError`. Both call
  `schema.check_declares(field_or_vector)`, which a statement's sources use too.
- **`where` is required, with no default.** Every search carries a filter, and a required
  argument can't be forgotten. Searching everything says so: `where=Everything()`.
- **`limit` must be a positive `int`,** checked where it enters (`check_limit`, a
  `ValueError`; a `bool` doesn't count), so no backend has to decide what 0 means.
- **Every backend checks before reading:** `check_limit`, `check_query`, then `check_filter`.
- **Ties come in no promised order.** The in-memory index keeps storage order; Qdrant
  promises nothing, so the contract tests never build a tie.
- **`Hit.score` is comparable only within one search's results:** higher is better for cosine
  and dot, but never compared across vectors or questions. That's why the engine merges by
  rank. A `Hit` holds the chunk without its vectors, as `find` does.
- **The in-memory index scores in plain Python** (`math.sumprod`, `math.hypot`), not numpy.
  Why: the core package has no dependencies, and numpy only arrived through
  `qdrant-client`, so the package failed to import without the `qdrant` extra. A zero vector
  scores 0.0 under cosine, as it does in Qdrant.
- **Qdrant converts by kind in two helpers,** `_to_qdrant_value` (writes) and
  `_to_qdrant_query` (searches), each a `match` ending in `assert_never`, returning
  `_QdrantVectorData`. That alias is `list[float] | models.SparseVector` and widens with
  each kind (`list[list[float]]` for multi-dense), so mypy catches a case returning the
  wrong shape. A plain `dict` isn't a sparse vector to Qdrant: pydantic refuses it.
- **Qdrant's search is exact only while the collection is small.** Below its indexing
  threshold, Qdrant compares every vector, as the in-memory index does, which is why the
  small contract tests can demand exact ranking. Once it builds the HNSW graph, ranking is
  approximate: a restrictive `where` (a reader's few groups) can return fewer than `limit`
  hits or miss the nearest. A payload index on each field the filter uses keeps it accurate,
  since Qdrant can then count the matching points and compare them all when they're few. So
  every field the engine filters every search by, `access_group_ids` above all, must be
  declared `indexed=True` (build step 4).
- **Contract tests:**
  - hits come ranked by score, with scores compared within a tolerance: Qdrant stores float32
    and normalises cosine vectors;
  - `where` applies before ranking: a hidden chunk that scores best never appears, and `limit`
    is still filled by visible chunks;
  - `limit` is respected, and an empty index gives no hits;
  - another schema's vector is refused, and so is a `limit` below 1.

**Build order.** Each layer is tested before the next one depends on it.

1. **Schema, chunk, filter expressions**, plus the in-memory index that translates them. All of
   it is testable without Qdrant. **(done)**
2. **The Qdrant backend:** translating filters, creating payload indexes from the schema, the
   startup check, `put` / `find` / `replace` / `delete`, with the in-memory index's tests run
   against it too. Extract the `Index` protocol the two share. **(done)**
3. **Statements, the engine and prepared statements** with retrieve, merge, rerank and take,
   the filter each run requires and the validity check. **(done)**
4. **Port the server's indexing handlers** to the new API, then build search on it. The
   server's schema declares `access_group_ids` and every other field each search filters by
   with `indexed=True` ("`Index.search`" above).

**Migration:** build the new API alongside the old one, port the callers (server indexing
handlers, search, evaluation, tests), then delete the old API.

**What the reranker reads is set by the stages before it,** never hard-coded: each source's
`depth`, and later a merge's limit (section 5). Their defaults are chosen later, by measurement:
latency per candidate count on the target hardware, and hit rate / MRR per depth on the
evaluation set (build step 9). Pick the smallest depths where quality stops improving, within
the waiting-time budget. Why it matters: a cross-encoder scores each question–passage pair
through a large model, so what reaches it trades recall (it can only lift what it sees) against
waiting time and throughput. For the measurement, each run will record each stage's duration
in its trace (planned, section 5).

## 11. Open questions

- **Chunk length against several models** (section 6, "Chunk length and the models"):
  whether any case should fail rather than be reported, such as a model whose window is
  shorter than the configured chunk size. Embedders, the reranker and later the chat LLM
  all read chunks, in different roles; settle it when the preparation is reworked.
- **The agent step API** (later, with the controller):
  - How a statement starts from earlier candidates. A likely shape: the LLM sees short handles
    (`p2`), and the controller maps them back; an invented handle doesn't resolve. Earlier
    candidates pass the filter and the validity check again, since documents change between
    rounds.
  - What the controller, and so the LLM, sees after a tool call: passage text and handles, how
    much of the trail, how many passages per round (the context window limits this).
  - Everything the LLM writes is untrusted input. What keeps that safe: every run is given
    the user's filter, and a statement can name only what the app registered.
- **Keeping agents away from indexes (mostly settled).** A source used to hold its
  `Index`, so code holding a statement could call `source.index.find(where=Everything())`
  with no access filter. Statements now name their sources, and the engine resolves the
  names from its private, read-only registry (section 5), so a statement or a prepared
  statement leads to no index. What remains is a convention: agents get prepared
  statements (or tools over them), never the `Engine` or an `Index`, whose `find` reads with
  only the filter its caller gives. Python can't hide the engine's `_sources`; ruff's
  `SLF001` (private member access) would flag reaching for it outside the engine.
- **Still to design:** multi-vector bindings for bge-m3's dense, sparse and multi-vector
  outputs from one model call (for now an adapter's concern: "Embedders"). Score scales,
  adapter error types and deadlines are among the production gaps below.
- **Production gaps** (reviewed 2026-12-01, against what production RAG systems need;
  the framework only). The techniques are well covered; what's missing is how a search
  behaves when it finds nothing, when a model is slow or fails, and under load. By
  impact:
  1. **No signal that nothing relevant was found.** A search always returns its top
     `limit`, even when nothing answers the question, and an answer built on irrelevant
     passages is the worst failure for restricted documents. Needs a score whose scale
     is known (a cross-encoder's logit through a sigmoid is roughly comparable across
     queries) and a cut on it, so the result can say "nothing above the threshold".
     Setting the threshold needs unanswerable questions in the question set (close to
     the "false premises" item, section 13, "Later"). Before answers are built.
  2. **No time: stage timings and deadlines.** Nothing bounds a stage, so a local LLM
     that hangs stalls every search; a deadline ("rewrite within 2 s, else it failed")
     belongs in the engine, not each adapter. Per-stage durations on the result (numbers
     only, so they can be logged) serve latency work and evaluation's timing per
     question. With the LLM adapter: it shapes the protocol. The rewriters' deadline
     came with gap 5's thread pool (built 2026-12-03): a rewrite past it fails as
     `"late"`; the adapter's own timeout bounds the work left behind. Per-stage
     durations are still to come. The mechanism is
     the same for every model call; when embedders or rerankers are called remotely,
     their stages get deadlines from it too, each with its own policy (gap 3).
  3. **Failure semantics only for rewriters.** The embedder, the index and the reranker
     raise. Decide per stage which degrade and which raise, e.g. a failed rerank keeps
     the fused order and is flagged as `failed_rewrites` is, and one failed scan of a
     hybrid search leaves the other; with it, the adapter error types. With the LLM
     adapter. Once these calls can be late too (a remote embedder or reranker hangs as
     an LLM does), the same decision covers the deadline: each stage maps the call
     pool's outcomes (late, refused, raised) to degrade or fail, as rewrites already
     do (gap 5, "One mechanism, a policy per stage"). A remote embedder also makes
     embedding every text of a multi-query in one call worth doing, since each call
     costs money and a round trip.
  4. **Nothing ties an index to the model that filled it** (section 6, "Embedders"; the
     backend design's known gap). A model of the same size, or another real commit of
     the same model, silently ruins ranking until a re-index. **Settled (2026-12-09):
     the app's check, not the framework's,** as section 6 decided: the framework can't
     verify an identity, only repeat the adapter's word. The server pins each model to
     a commit, which the loader enforces, and records `huggingface:<hub id>@<commit>`
     in each version's provenance. Next: at startup, compare the configured identity
     with the one recorded for the indexed versions; `serve` refuses a mismatch, and
     what the worker does is to decide (re-embedding goes to a new collection, where
     nothing is recorded yet). Rejected: recording the identity in `QdrantIndex.open`.
  5. **The engine is synchronous.** With rewriters and union branches a search takes the
     sum of its slow calls, not the slowest, and LLM calls over HTTP are I/O-bound.
     Running branches in parallel is invisible in the API, but a sync or `async`
     `execute` is not, to an async server. **Settled (2026-12-02): sync, with threads
     inside the engine.** The rewriters a statement names run at once, in one bounded
     thread pool per engine, created once and shut down in the server's lifespan (never
     one pool per search: leaving a `with ThreadPoolExecutor()` block waits for every
     thread, a hung call included, which would defeat the deadline). A rewrite past the
     deadline, or one that can't get a thread at once, counts as failed, and the search
     falls back to its as-asked branch (load shedding: a slower LLM makes answers a
     little worse, never the server unavailable). Adapters set their own HTTP timeout
     near the deadline, so work left behind ends soon after: a thread can't be
     cancelled, and abandoned calls holding the LLM server's slots would slow it into
     more timeouts. Search gets its own concurrency limit on the server and answers
     `503` when full, so searches never take every thread the other routes need. Why
     not async: the limits are the LLM server and the GPU, not threads, and async would
     turn every protocol async, the local torch embedder and reranker included, for no
     gain. Revisit for cancelling on disconnect or much higher concurrency: an async
     `execute` can be added beside this one without changing any statement. Streaming
     answers don't need it: an async route can run `execute` in a thread and stream
     the LLM's answer itself.
     - **Built for rewrites** (2026-12-03). The engine builds its own `CallPool` from
       `max_concurrent_rewrites` (8 by default), never taking one from the app, and
       keeps `rewrite_timeout_seconds` (120 by default) to start one `Deadline` per
       search, which every `run_all` of that search is given (2026-12-08: the pool
       holds no duration, so a fan-out's two waits share one deadline). Why: the pool must never be shared with calls a
       search can't do without (the bulkhead below), and only the engine can keep that
       promise if it owns the pool. Every rewriter a statement names, of either kind,
       runs in one `run_all`, so one deadline covers them all (their names share one
       namespace, so one mapping holds the calls). The outcomes map to the rewrite
       policy in the search's own thread: late, refused and `RewriteError` become
       `failed_rewrites`, any other error is raised again, and the contract checks run
       on a finished value, so a broken contract still raises from `execute`. The
       engine has `close()` and `with`; the server closes it with its Qdrant client in
       `open_search_tools`. After `close`, a statement naming a rewriter raises
       `RuntimeError`. The default deadline is 120 s (2026-12-08, was 30 s): generous,
       so a fan-out on a local model answering one call at a time finishes rather than
       falling back, and the results are what the statement says; a slow search is
       easier to notice than a degraded one. A deployment sets it from the rewrites'
       measured latency, with the adapter's timeout a little under it. Open: the
       server's own search concurrency limit (`503` when full) isn't built.
     - **One mechanism, a policy per stage** (decided 2026-12-02). Embedding, reranking
       and rewriting are all model calls, and whether each runs locally or in the cloud
       is the app's choice, so nothing here is tied to a role or to where a model runs.
       The pool is a mechanism, named by what it does (`CallPool`: run calls at
       once, with one deadline, refusing calls when full), and `run_all` reports each
       call's outcome (done with a value, late, refused, raised) without deciding what
       it means. Each stage decides: a rewrite turns late, refused and `RewriteError`
       into "failed, fall back to the query as asked"; the only scan of a search would
       fail the search with a clear error; a rerank is gap 3's question. Why: mapping
       outcomes inside the pool would build the rewriters' policy into the mechanism,
       and the next stage to use it would have to rewrite it.
     - **Built first for rewrites only:** the rewriters, and decomposers when
       `fan_out` arrives (they share the rewriters' namespace, failure type and
       `failed_rewrites`), are the optional calls a search runs before its stages.
       Embedders and rerankers join when a deployment calls them remotely or branches
       run in parallel, with their own pool and their own policy (gap 3). Why not now:
       they're local today, and their failure semantics aren't decided.
     - **A bound per backend, not per role (bulkhead):** the bound exists so a slow
       dependency can't starve the others, and the dependency is the backend (an
       Ollama server, a provider's API and its rate limit). A pool per role stands in
       for it while each role has its own backend: a slow LLM holding every rewrite
       slot must never stop a search from embedding its query, so the calls a search
       can't do without never share the rewrites' pool. When two roles share one
       provider, and so one rate limit, that limit belongs in the adapter, which knows
       the backend; the engine doesn't.
  6. **The cut counts passages, not text.** The reader is an LLM's context, and windows
     make passages vary in size: a `take` cutting at a word or token budget matches what
     the answer step must fit.
  7. **No caching** of query embeddings and rewrites, keyed by model identity and text;
     a knowledge base gets the same questions again and again. A wrapper over the
     existing protocols, with no engine change. Lowest.
- **The rewriter protocol and the LLM protocol under it** (built 2026-12-03 and
  2026-12-04, for "Branches and rewrites", section 5):
  - **Two layers.** The engine calls only role protocols, named by what they do
    (`QueryRewriter`, which decomposes too, and `Reranker`); the LLM
    protocol is one way to fill a role, which the engine never sees. Role adapters
    (`LlmQueryRewriter`) pair an `Llm` with the app's prompt, so prompts in the domain's
    language never enter the engine. It covers every call where a model writes text:
    rewrites, decomposition, a generative rerank, judges, answers. Not embeddings (text
    to vector, the embedder protocols) nor a rerank scored from a model's own yes/no
    probabilities (a local cross-encoder; chat APIs don't give them).
  - **Where it lives: `salemdex_retrieval/llms/`**, as the embedders' protocols do, with
    adapters behind extras. The rewriters and the LLM judges both need it, and an agents
    package will import retrieval anyway. It's a `Protocol`, so adapters fit it by shape
    without importing it: moving it to a shared package when agents arrive breaks none.
    `llms/` imports no role; the roles' adapters live with their roles
    (`rewriters/llm.py`), as `rerankers/huggingface.py` does.
  - **The call:** `generate(messages, *, system_prompt, max_output_tokens, temperature,
    output_schema) -> LlmResponse(text, reached_output_limit)`.
    - Messages are `user` and `assistant` turns, so few-shot answers and, later,
      conversations are real turns; `check_messages` holds the order every backend
      takes (from a user turn to a user turn, alternating). The system prompt is its own
      argument: backends place it differently, and it comes once.
    - `max_output_tokens` is required, so every call bounds its own work and a
      generation can't run until the deadline and hold its pool thread.
    - `output_schema` is a plain JSON Schema, in the subset every backend takes; each
      adapter wraps it as its backend expects. The reply comes back as text: the role
      parses and checks it, since only the role knows what a usable reply is, and a
      server may ignore the schema.
    - `reached_output_limit` tells a cut-off reply from a finished one. Refusals and
      content filters raise instead.
    - Left out until a caller needs them: streaming, tools, images, token counts (the
      server's, when they come: words can't count another model's tokens) and the
      model's identity on the reply.
  - **Correct with a bad model:** every failure has a defined path. The adapter turns
    each way the backend fails into `LlmError`; the rewriters turn that, an empty reply,
    a cut-off one, output that doesn't parse or holds no usable text into
    `RewriteError`, so the search falls back to the query as asked; any other error is a
    bug and fails the search. Pinned with `FakeLlm`, as `FakeDenseEmbedder` pins the
    embedders. Model quality is evaluation's concern, not the framework's tests'.
  - **Rewriter settings are checked at construction** (the prompt, the token limit, a
    temperature from 0 to 1): unchecked, a setting the backend refuses would fail every
    rewrite, and every search would quietly go on without it. Built with
    `max_multi_queries` kept at most the engine's; with one protocol (2026-12-04) the
    adapter's `max_queries` is the only count.
  - **One LLM adapter, always JSON** (decided 2026-12-04, built 2026-12-06): `LlmQueryRewriter(
    *, llm, system_prompt, max_output_tokens, max_queries, temperature=0.0)` asks for
    `{"queries": [text, …]}` by schema whatever the count, and returns the list
    uncleaned; the engine strips, drops empty ones and duplicates, and cuts to
    `max_queries`. It raises `RewriteError` for a reply it can't parse. HyDE's passage
    comes as `{"queries": ["…"]}`. Why: one parse path and one set of failures for every
    count. Rejected: free text when `max_queries` is 1 and JSON otherwise, a reply form
    changing silently with a number. The cost: a passage inside a JSON string takes a
    few more tokens (the wrapper, escaped newlines), so `max_output_tokens` needs room,
    and the HyDE prompt describes the JSON. If evaluation shows a small model writes
    worse passages in JSON, an `output="text"` setting comes back, not a second class.
  - **`OpenAICompatibleLlm`** covers Ollama, vLLM, llama.cpp and LM Studio over plain
    `httpx`, not OpenAI's SDK, which follows OpenAI's API and retries by default. One
    client for every call, so connections are reused; closed after the engine. No
    retries: a retry seldom fits the deadline, and a failed rewrite already falls back.
    Its timeout applies per step, and the read covers the generation, so it sits a
    little under `rewrite_timeout_seconds`. Error messages name status codes, never the
    body, which may quote the prompt. Ollama keeps to a schema through `response_format`
    (checked 2026-12-04 with `qwen3:4b-instruct`).
  - **Later: an Anthropic adapter** (`llms/anthropic.py`, an `anthropic` extra), over
    the official SDK, not raw HTTP: the SDK resolves credentials, sends the API
    version and raises typed errors. It waits on the remote-model decision below,
    since evaluating with it sends the question set to Anthropic. What differs from
    the OpenAI-compatible adapter (as of 2026-12-04):
    - The system prompt is the top-level `system` parameter; the reply is a list of
      blocks (`thinking`, then `text`), of which the text blocks are joined. The schema
      goes in `output_config.format` (`output_format` is deprecated). `stop_reason`:
      `end_turn` is a finished reply, `max_tokens` a cut-off one, `refusal` (an HTTP
      200, with `stop_details.category`) and anything else `LlmError`. The SDK's
      typed errors become `LlmError`, most specific first. The SDK retries twice by
      default, timeouts included, so `max_retries=0`, as for the other adapter.
    - **Temperature is refused**: current Claude models answer `temperature`,
      `top_p` or `top_k` with a 400, as every model will from API version
      `2026-10-21`. The rewriters default to 0.0, which over Claude would fail every
      call, each search quietly going on without its rewrites. So a Claude-backed
      rewriter is built with `temperature=None`, and the adapter raises `ValueError`
      when given one, failing loudly on the first search instead.
    - Refusal fallbacks (`fallbacks: "default"`, beta `server-side-fallback-2026-07-01`)
      re-run a declined request on another model in the same call; on by default when
      the adapter is written, unless declined. Without them a refusal still falls back
      to the query as asked.
    - The model is the app's setting per role: Claude Opus 5.5 by default, Claude
      Sonnet 5.5 or Claude Haiku 5.5 if evaluation shows they're good enough.
  - **Open: the thinking budget, for models that think.** On Claude Opus 5.5 thinking
    is always on, its depth set by `output_config.effort` (default `medium`), and its
    tokens count against `max_tokens`, so a rewriter's 300 tokens may go to thinking
    and the reply stop empty. How much a model thinks varies by query, so no number
    means "a reply of up to 300 tokens" any more. A guess too small fails safe (the
    reply is refused as cut off and the search falls back), and evaluation shows how
    often in `failed_rewrites`. Options, simplest first:
    1. A model that doesn't think for this role: Claude Haiku 5.5 takes thinking
       `disabled` at effort `high` or below, Claude Sonnet 5.5 `between_tools`; Claude
       Opus 5.5 can't turn it off.
    2. The protocol keeps `max_output_tokens` as the reply's limit, and the adapter,
       the only part that knows its model thinks, adds a setting of its own:
       `max_tokens = max_output_tokens + thinking_allowance_tokens`. The reply is then
       bounded roughly, which serves the limit's purpose: stopping a runaway call.
    3. `effort: "low"`, an adapter setting (no other backend has it): short thinking
       for a simple task, shrinking the allowance without bounding it.
    4. Measure, don't guess: thinking counts in `usage.output_tokens`; record it over
       the evaluation's questions and set the allowance from its distribution (the 99th
       percentile and a margin). Token counts on `LlmResponse` would then have a reader.

    The same holds for local reasoning models (`qwen3:4b`), which is why the rewrites
    use the instruct model (`qwen3:4b-instruct`), which doesn't think.
  - **Open: what identifies a model** in runs and provenance: an Ollama tag can move
    after a `pull`, so its digest; a cloud model's dated id. Generated texts vary across
    model versions even at temperature 0, so runs record the texts and the model.
  - **Open: few-shot examples.** Both rewriters send the query as the only message.
    Whether a 4B model needs examples to write the JSON well, evaluation will show.
- **Remote models and restricted text (the app's policy):** one model setting per role
  (query rewrites, answers, the judge, indexing), local by default. A model says whether
  it's remote, and a role that reads document text refuses a remote model unless a
  separate setting allows it, so a configuration typo can't send documents to a cloud
  service. Questions alone carry no document text but may hold personal details, and
  evaluating with a remote model sends the whole question set: whether that counts as
  approved is to decide. For testing, `qwen3:4b-instruct` on Ollama fits the question
  rewrites; a larger model (local, or remote with approval) reads documents: answers,
  the judge, contextual retrieval.

## 12. Techniques to come, and where they belong

**The rule: the salemdex packages hold only techniques that work for any knowledge base.
Anything about regulations, Vietnamese or another domain belongs to the app.** Why: the
packages are meant to be reused, and a domain rule built into one would be wrong for the
next corpus and couldn't be taken out without breaking the first.

**The framework gives the mechanism, the app the knowledge**, as with the guarantee slots
(section 6). The framework fixes the stage, its contract and where it runs; the app supplies
what it means: a parser, a glossary, which field holds the parent section. When a technique
can't be stated without the domain, its general shape may still be a framework piece.

A test for each new piece: could its docstring and tests use a corpus of recipes or product
manuals instead? If not, it's the app's.

### Retrieval (`salemdex_retrieval`)

| Technique | Framework piece | The app supplies |
|---|---|---|
| Hybrid dense + sparse | a `Sparse` vector on the schema, a `SparseEmbedder` in the index's `embedders`, Qdrant sparse vectors, RRF merge, the BM25 and `SparseEncoder` adapters (all built) | the model, e.g. a SPLADE model or bge-m3's lexical weights; BM25's tokenizer |
| Lookup by field | a lookup in the index's `lookups`: a filter read from the question, ANDed with the run's, fetched with `find` (built) | the parser, e.g. "Điều 12 Nghị định 145" → a filter on reference keys; the keys, filled at preparation |
| Normalizing and expanding the question | a rewriter without an LLM, taking a function or a glossary | abbreviations (NLĐ → người lao động), the domain's terms. Not planned: diacritics restoration, since people rarely type without accents (2026-11-30) |
| Rewrite, multi-query, HyDE | rewriters registered by role, read by chains (`with_single_query`, `with_multi_query`, joined by `union`) and by the rerank (`query_rewritten_by`), over the LLM protocol (section 5, "Branches and rewrites"; built, with an OpenAI-compatible adapter; evaluation next) | the prompts in the domain's language, the model |
| Parallel decomposition | a rewriter registered by role, read by `fan_out(statement, query_decomposed_by=…)`: the statement runs once per decomposed query, the result grouped by query (section 5, "Branches and rewrites"; designed 2026-12-04, redesigned as a wrapper 2026-12-07, the rewriters it reads built 2026-12-06, built 2026-12-08) | the prompt, the most decomposed queries worth searching |
| Generated entries | the resolving source (section 6), an entries schema, a generator protocol | what to generate, the prompts |
| Small-to-big | a `Take`'s `Window`: the chunks around each hit by position, in the partition of fields the hit shares (designed); a step arranging passages for display (later) | the fields (document, Điều, a recipe's step list), the window's size, set from evaluation |
| Following links | expand over a field of ids, with the kinds of link as data | extracting references from text; the kinds (amends, replaces) |
| Coarse to fine | a step on `Query` producing a scope from a coarse index (section 6, "Several indexes") | what the coarse entries are |
| Prune | dedupe near-identical text, MMR diversity, cut at a score gap or threshold. Deferred (2026-11-30): worth little until windows are measured; `mean_chunks_delivered_at(k)` against `k × (2·chunks_each_side + 1)` shows how often windows overlap. Leaning: `take(distinct=…)`, since it must run between `Take`'s gate and its cut and reads its window, first with one rule: skip a candidate whose chunk is inside a kept passage's window | the thresholds, set from evaluation |
| Time scope | nothing new: a filter on date fields, and the validity slot | effective dates, what "in force" means |
| LLM rerank | a reranker adapter over the LLM protocol | the model |
| Evaluation | question types, runs, judges (quote, LLM), scorecards and comparisons (section 13) | the question sets, under `data/`; the corpus; the LLM judge's model and prompts |

### Agents and workflows (the later agents package, section 10)

| Technique | Framework piece | The app supplies |
|---|---|---|
| LLM providers | the LLM protocol, in `salemdex_retrieval/llms/` with adapters behind extras, like the embedders: OpenAI-compatible HTTP for local servers (built), Anthropic for Claude (later); section 11 | the model per role, and which roles may use a remote one |
| The controller | loops over acyclic statements, budgets (rounds, time), re-checking the final output (section 8) | the budgets |
| Corrective retrieval (CRAG) | grade → rewrite → retry, or abstain | the grading prompt, thresholds |
| Checking claims | each claim tied to a passage handle; unsupported claims revised or abstained from | — |
| Routing | classify the question, pick a statement prepared at startup, so a misroute costs quality, never access. Before building one: tag the questions by type and measure the oracle gap per tag (each question's best statement against the best single statement); a small gap means no router | the categories and their statements |
| Conversation | condensing a follow-up question with the history | how many turns |
| Tools for an agent | tools over prepared statements, run with the user's filter: search, expand, get by field, a document's outline; handles (`p2`) instead of ids (section 11) | which tools, the field names |
| Browsing structure | an outline as a tree over a path field on chunks; opening a node | the levels (Chương, Điều) |
| Extraction at ingestion | an LLM step filling a declared schema from a document, checked by the schema | the schema (issuer, number, effective date) |
| Workflow patterns | prompt chaining, routing, parallel calls, orchestrator-workers, evaluator-optimizer, as small composable pieces | the workflows |
| Evaluating agents | supported claims, correct citations, abstention, rounds, latency | the labelled cases |

### The app only

- What a domain's documents look like: profiles such as `vn_regulation` (moving, section
  10), reference syntax, effective dates, what amending means.
- Language: diacritics restoration, glossaries, abbreviations, prompts.
- Domain workflows: compliance checks against regulations, the impact of an amendment,
  comparing regulations.
- Every threshold and budget, and every question set.

## 13. Evaluation

Being built (build step 5 in "Pick up here"); each part says what's built. Salemdex holds
the evaluation; the app supplies the questions and the corpus (`salemdex-product.md`,
sections 4 and 5).

**The problem.** The old evaluator (`document_processor.retrieval.evaluation`, deleted
2026-12-09) graded a hit at three levels: by document, by reference key (`"dieu:9"`), by
quote. The new index has neither of the first two as the old one knew them: `document_id` is a UUID assigned at
upload, and salemdex chunks carry no reference keys. A port would grade nothing. It would
also measure only the final list, while improving one lever at a time needs to know which
stage lost the answer. And a grade fused into the run leaves nothing for a judge added
later (an LLM's) to work on.

What it's for: compare statements on the developer's own questions (depths, rerank or
not, later hybrid). It was also to show the new engine scoring at least as well as the old
one before the old was deleted (the old/new gate); that gate was dropped on 2026-12-09.

### Kinds of evaluation

| Kind | Question it answers | Input | Measures | When |
|---|---|---|---|---|
| quote occurrences (facts) | is each gold quote whole inside some chunk, in its place? | questions, the corpus; no model | per quote: chunks in place, chunks elsewhere | now; first, since a quote no chunk holds makes that question's score meaningless |
| retrieval | did the key points reach the results, at what rank, at each stage? | questions, a prepared statement, a limit | hit@k, MRR, all-key-points rate@k, found by each source, rerank moves; per tag; misses | now |
| comparison | is statement B better than A, on which questions? | two runs scored on one assessment, a cut-off k | questions improved, worsened, unchanged at k, each with both ranks | built |
| abstention | can a score tell answerable from unanswerable? | a run | top scores of each | now; a threshold holds for one reranker only |
| cost | what does each stage cost? | the trace (planned, section 5) | duration and candidates read, per stage | with the trace |
| reasoning, agents | is the answer right, with the real context and with the gold passages? supported claims, citations? | answers, agent runs | a judge or labelled answers | with the answers and agents packages |

### The question set: types, not a file format

```text
Question   id, text, tags (sorted, no two alike), key_points: tuple[KeyPoint, ...]   all needed
           is_answerable: key_points isn't ()
KeyPoint   one thing a full answer says: quotes: tuple[Quote, ...]   any one will do; at least one
Quote      text, where: Filter                                       the chunks that may hold it
```

Built in `evaluation/questions.py`, tested in `tests/evaluation/test_questions.py`.

- **A question needs all its key points; a key point needs any one of its quotes.** A key
  point is one thing a full answer says (a rule, its exception); its quotes are the places
  stating it, alternatives to one another. TREC calls key points nuggets. The old flat list
  ("any answer counts") can't say "several places": 7 of the current set's 53 questions
  need two places each, and were graded found when only one was.
- **Grade by quote** (`salemdex-product.md`, section 5): a quote survives re-chunking and a
  new outline; an article label doesn't. So evaluation needs no reference keys.
- **`where` instead of a document id:** for this server, `KbChunks.document_id.eq(…)`.
  Salemdex then knows nothing of documents, and any schema works.
- **Types only.** A file format would need filters written as JSON, a design of its own;
  the app's loader builds the objects (mapping its file names to document ids). A format
  comes when a second app needs one.
- **No location.** A label such as "Article 1, clause 2: …" is cheap to write but goes
  stale, can't be checked, and often paraphrases the document, so it's restricted text. A
  miss is explained instead by the ids of the chunks its quotes occur in;
  the app can show those chunks' headings locally.
- **Not limited to one document:** each quote has its own `where`, so key points, and the
  quotes within one, may sit in different documents. Every document a question
  cites must be in the corpus.

### Runs and judgments, kept apart

The pattern from TREC: a **run** records what a system returned, **judgments** (TREC's
"qrels") record what is relevant, and a **metric** is a function of both.

```text
Run              statement, passages_by_question: question id → tuple[ReturnedPassage, ...]
                 (best first), evaluator_fingerprint              no grading, no text
ReturnedPassage  chunk_id, window_chunk_ids, trail   a passage the statement returned, by ids
                 (window_chunk_ids in window order, chunk_id among them once)
Judgment   question id, chunk id (a UUID), grade, key_points: tuple[int, ...], judge (a name)
           grade: "unrelated" | "related" | "answered"; only "answered" may name key points
Assessment one judge's judgments, by (question id, chunk id): judge, judged_depth,
           judgment_of(question id, chunk id) → Judgment | None (never judged),
           agreement_with(other) (later)
Judge      protocol: name, e.g. "quote"; judge(question, chunks) → one question's judgments
```

- **The grade is about one chunk:** "answered" when it supplies any key point. Whether
  every key point was found is the question's, across the top k (the all-key-points rate):
  a chunk holding only the rule still answered, and gets the credit.
- **`key_points` are positions in the question's `key_points`,** a tuple since one chunk
  may supply several (a rule and its exception in one passage). "Answered" with none named
  is allowed, for a judge that can't link (`LlmRelevanceJudge`).
- **No version and no text hash, for now:** judgments live in memory for one evaluation,
  where neither the judge nor the corpus changes. They come back with reusing judgments
  across evaluations ("Later").
- **Why apart:** a judge that is slow, costs something or isn't deterministic (an LLM)
  judges once, and its judgments serve every metric and comparison. An old run can be
  scored again by a new judge.
- **Judgments are keyed by question and chunk, not by run:** comparing two statements
  judges the union of their top k once (pooling). Pooling only saves work: it never
  changes a run's score ("Rules").
- **The run keeps every chunk it returned,** not only the one that matched: a judge added
  later has them all. It keeps each passage's window too, since a reader is given the
  window and a neighbour can hold the answer its ranked chunk lacks.
- **The matching passage's trail gives per-stage ranks:** which source found it at what
  rank (`Found`), then after fusion and after the rerank.
- **A run holds no text:** chunk ids and trails (ranks and scores) only, so it can be
  logged and diffed. Judges read chunk text by id from the corpus. Hence `ReturnedPassage`
  rather than the engine's `Passage`, which holds its chunks.
- **No questions in the run:** their tags and answerability come from the evaluator, which
  scores the run. A saved run will need them ("Later"); copied in now, they'd be a second
  place to disagree.
- **The fingerprint is a `uuid4` made once per evaluator,** enough to refuse another
  evaluator's run while everything is in memory. A hash of the questions and the corpus
  comes with saving runs.

`Run`, `ReturnedPassage` and `run_statement(prepared, *, questions, fingerprint, where)` are
built in `evaluation/runs.py`, tested in `tests/evaluation/test_runs.py`.

### Judges

| Judge | Asks | Grade | Names the key points | Unlabelled questions |
|---|---|---|---|---|
| `QuoteJudge` (built) | does the chunk match a quote's `where` and contain its text? | answered or unrelated | yes | no |
| `LlmQuoteJudge` (later) | does the passage state what the quote states? | answered or unrelated | yes | no |
| `LlmRelevanceJudge` (later) | does the passage help answer the question? | unrelated, related, answered | no | yes |

`QuoteJudge` is built in `evaluation/judges/quote.py`, `Judgment`, `Judge` and
`Assessment` in `evaluation/judges/protocol.py`, `QuoteMatcher` and `normalize_text` in
`evaluation/matching.py`; tested in `tests/evaluation/judges/` and
`tests/evaluation/test_matching.py`. A `QuoteMatcher` is a quote prepared once (its text
normalised, its `where` built into a matcher); a chunk's text is normalised once. The
quote occurrences use the same matchers, so they and the judge can't disagree about a
match. An unanswerable question has no key points, so every chunk is "unrelated" to it.

### Quote occurrences

```text
QuoteOccurrences     where one gold quote occurs among the corpus's chunks
  question_id, key_point, quote      the quote, by its question and positions (no text)
  chunk_ids_in_place                 chunks matching its `where` whose text holds it
  chunk_ids_elsewhere                chunks outside its `where` whose text holds it
  is_found                           chunk_ids_in_place isn't ()
```

`find_quote_occurrences(questions, *, chunks)` gives one per quote, in question order.
Built in `evaluation/occurrences.py`, tested in `tests/evaluation/test_occurrences.py`.

- **Per quote, not per chunk:** the judge's "this chunk supplies key point 0" can't say
  that the second alternative of key point 0 is a broken label; this can.
- **Two id tuples tell a wrong place from wrong text:** found only elsewhere, the `where`
  is wrong (likely the loader's document-id mapping); found nowhere, the text is wrong,
  split across chunks, or its document isn't in the corpus.
- **A question stays gradable while every key point has a quote found;** a quote not
  found is still listed, for fixing, even when an alternative is.
- **It trusts the evaluator:** question ids unique, each `where` checked against the
  index's schema. The text is checked before the place, so a wrong field raises only on a
  chunk holding the text.

- **The quote judge is cheap and exact,** and judges everything. `LlmQuoteJudge` finds the
  same fact worded differently or stated in another chunk; `LlmRelevanceJudge` needs no
  labels, which lets real users' questions in.
- **An LLM judge is checked against the quotes:** `by_llm.agreement_with(by_quote)` gives the
  agreement and the disagreements where both judged, saying whether to trust it where only
  it judges.
- **One `Assessment` holds one judge's grades:** grades from two judges aren't comparable;
  combining judges is a new judge with its own name.
- **An LLM judge's output that doesn't parse raises;** the pair stays unjudged, never a
  made-up 0.
- **The LLM judges use the LLM protocol in `salemdex_retrieval/llms/`** (section 11);
  prompts are the app's, in the domain's language.

### The toolkit: three classes

```python
evaluator = Evaluator.from_index(questions, index=index)  # checks, reads, finds once

evaluator.quotes_not_found  # QuoteOccurrences: labels or chunking to fix
evaluator.gradable_questions  # the ones every metric counts

dense = evaluator.run_statement(engine.prepare(dense_only))
reranked = evaluator.run_statement(engine.prepare(dense_then_rerank))

assessment = evaluator.judge_top_chunks(
    [dense, reranked], depth=10, judge=QuoteJudge()
)

scorecard = evaluator.score(reranked, assessment=assessment)
scorecard.hit_rate_at(5, graded_unit="window")  # any cut-off up to the judged depth, 10
scorecard.hit_rate_at(5, graded_unit="chunk")  # what the search itself ranked
scorecard.mean_chunks_delivered_at(5)  # the text the window hit rate was read on
scorecard.mean_reciprocal_rank_at(10, graded_unit="window")
scorecard.all_key_points_rate_at(10, graded_unit="window")  # every key point in the top 10
scorecard.found_by_source_rate("dense")  # retrieval reached it at all
scorecard.count_rerank_moves()  # up / down / unchanged
scorecard.top_scores_by_answerability()  # for abstention
scorecard.questions_missed_at(10, graded_unit="window")  # the rows to look into
scorecard.questions_left_out  # a quote not found: not counted by any metric
scorecard.for_tag("paraphrase").hit_rate_at(5, graded_unit="window")  # any metric, one kind

comparison = evaluator.compare(reranked, baseline=dense, assessment=assessment)
comparison.questions_improved_at(5, graded_unit="window")  # RankChanges: question, both ranks
comparison.questions_worsened_at(5, graded_unit="window")
comparison.questions_unchanged_at(5, graded_unit="window")  # missed by both included
comparison.for_tag("paraphrase").questions_worsened_at(5, graded_unit="chunk")
```

| Class | Holds | Offers |
|---|---|---|
| `Evaluator` | questions, the corpus (every chunk, by id, read once from the index), where each quote occurs, the fingerprint | `quotes_not_found`, `gradable_questions`, `run_statement`, `judge_top_chunks`, `score`, `compare` |
| `Scorecard` | one run's top passages joined with their window's judgments, question by question; the questions left out; the judged depth | `hit_rate_at`, `mean_reciprocal_rank_at`, `all_key_points_rate_at`, `mean_chunks_delivered_at`, `found_by_source_rate`, `count_rerank_moves`, `top_scores_by_answerability`, `questions_missed_at`, `questions_left_out`, `tags`, `for_tag` |
| `Comparison` | two runs' scorecards, from one assessment: the candidate and its baseline | `questions_improved_at`, `questions_worsened_at`, `questions_unchanged_at`, `for_tag` |
| `Run`, `Assessment` | plain data | saved, loaded, passed around |

- **Three classes, not one:** the evaluator holds what every step shares; a scorecard holds
  one run and its judgments, so its metrics take only their cut-off and the unit they
  grade. One class holding every metric would take a run and judgments on each call.
- **`for_tag` instead of a `tag=` on every metric:** it returns a scorecard over that subset,
  so every metric, those added later too, works per tag.
- **Quotes are found once, when the evaluator is built,** and the result stays visible:
  `quotes_not_found` lists the quotes no chunk in their place holds, and a scorecard reports
  the questions it left out. A wrong label never counts as a retrieval miss.
- **Built by `Evaluator.from_index`, frozen:** it checks the questions (not empty, ids
  unique, each `where` against the schema) before reading the index, then keeps its own
  copy of the questions and the corpus: every chunk, by id, read once. The corpus is a
  snapshot. The index itself isn't kept, and nothing checks that a statement searches the
  same one: the caller prepares both from one index.
- **Gradable questions** have a quote found for every key point; an unanswerable question
  has none to find, so it's gradable, for the abstention scores. Every question is run,
  gradable or not: what's left out is decided when scoring.
- **Each run records the evaluator's fingerprint**, a `uuid4` for now; `score` and
  `compare` refuse a run from another evaluator, so a comparison is always on the same
  corpus and questions.
- **The classes are thin:** the logic lives in the modules below and is tested there.

### The scorecard

```text
Scorecard        statement, questions: tuple[ScoredQuestion, ...],
                 questions_left_out: tuple[Question, ...], judged_depth
ScoredQuestion   question, passages: tuple[RankedPassage, ...]
                   (best first, at most judged_depth)
                 first_answered_rank(*, graded_unit), all_key_points_rank(*, graded_unit):
                   from 1, or None
                 first_answered_rank_within(k, *, graded_unit): the same, None below k
                 is_answered_within(k, *, graded_unit), has_all_key_points_within(…)
RankedPassage    returned: ReturnedPassage, window_judgments: tuple[Judgment, ...]
                   (one per window chunk, in window order)
                 judgment: the ranked chunk's, from among the window's
                 is_answered(*, graded_unit), key_points(*, graded_unit)
GradedUnit       Literal["window", "chunk"]
```

`evaluator.score(run, *, assessment)` joins the run, the assessment and the questions once,
so every metric reads one row per question. It refuses a run from another evaluator, and a
run whose top `judged_depth` passages don't have every window chunk judged: one that
wasn't passed to `judge_top_chunks`. Built in `evaluation/scorecard.py` (`hit_rate_at`,
`mean_reciprocal_rank_at`, `all_key_points_rate_at`, `questions_missed_at`,
`first_answered_ranks_within`, `mean_chunks_delivered_at`, `answerable_questions`,
`for_tag`, `tags`) and
`evaluation/evaluator.py` (`score`), tested in
`tests/evaluation/test_scorecard.py` and `tests/evaluation/test_evaluator.py`.

- **A join, but each unit kept whole:** a row holds its `Question`, and each passage its
  `ReturnedPassage` and its window's `Judgment`s, never copies of their fields. Copies would be a second
  place to disagree and would drop the checks those types make.
- **Rows only for gradable questions,** so no metric can forget the filter. The others are
  kept as `questions_left_out`, `Question`s rather than a count, so `for_tag` can filter
  them too. Unanswerable questions are rows: abstention reads them.
- **Rows hold only the top `judged_depth` passages, every window chunk judged,** so a
  judgment is never `None` on the card and no metric reads below the depth.
- **A metric checks its own subset:** a card of any questions, even none, can be built, and
  a rank metric with no answerable question to rank raises rather than returning 0. A card
  of unanswerable questions still serves abstention.
- **Each metric with a cut-off reads one predicate of the row** (`is_answered_within`,
  `has_all_key_points_within`), so the hit rate and the questions missed can't drift
  apart: the missed are exactly the questions the hit rate doesn't count.
- **The all-key-points rank compares sets, not counts:** the key points named so far must
  include every position, so a judgment naming a position the question lacks can't
  complete it. `judge_top_chunks` refuses such a judgment anyway; an assessment built
  some other way doesn't pass that check.
- **`questions_missed_at` returns the rows,** not ids: a miss is looked into through its
  passages, judgments and trails.
- **`for_tag` returns a card over the tag's rows and left-out questions,** with the same
  statement and depth, so every metric works per tag. A tag whose questions were all left
  out gives a card with no rows, which says its labels need fixing; a tag no question
  has is refused, to catch a typo. `tags` is worked out from the questions, never stored.
- **Planned for the stage metrics** (`found_by_source_rate`, `count_rerank_moves`): they need
  chunks the rerank left below the depth. Each run then pools the top `depth` of each of
  its own stages, so those chunks are judged because of the run itself, never because of
  the runs pooled with it. They are about ranking, so they take no `graded_unit` and read
  ranked chunks only: a neighbour was never ranked.

### Graded units (built 2026-11-30)

A window gives the reader the chunks around each ranked chunk, so the answer can sit in a
neighbour. Grading only the ranked chunk would count that as a miss, and a statement with
a window would lose to one without for exactly what the window is for. So the card reads
each rank one of two ways:

| `graded_unit` | Answered at rank r when | Asks |
|---|---|---|
| `"window"` | any chunk of passage r's window answers | does the text a reader is given hold the answer? |
| `"chunk"` | passage r's ranked chunk answers | did the search rank the chunk that holds it? |

- **The formulas don't change,** only what answers at a rank: every metric already read
  one predicate of the row. Key points are the union over the window's judgments, so a
  rule in the ranked chunk and its exception beside it complete a question together.
- **Credit goes to the passage's rank,** so `limit` and `k` still count passages. An answer
  two windows share counts at the first; MRR and the hit rate never count it twice.
- **Without a window the two agree,** since a passage's window is its chunk alone: runs
  and cards from before windows score the same. A test checks it for every metric and k.
- **One card, not two,** with the unit given to each metric, `Comparison`'s methods
  included, which read both cards by the same unit: a window-graded card is never compared
  with a chunk-graded one.
- **`graded_unit` is required everywhere,** rows, card and comparison alike, with no
  default: every number says how it was graded, and a metric that forgets to pass it on
  fails type checking instead of grading another unit.
- **Named for the mechanism, the unit graded at each rank.** Rejected: `judged_on` (it
  names judgments, which a newcomer doesn't know yet), `look_in`, `answer_in` and
  `found_in` (verbs, too vague; "answer" and `Found` also mean other things here),
  `include_window` (a boolean shuts out a third unit, such as what fits the answer step's
  budget), `granularity` and `unit` (read as sizes or units of measure), and `level` and
  `scope` (the outline levels; a search scope).
- **A row keeps the window's judgments only,** the ranked chunk's derived from them
  (`RankedPassage.judgment`), so the two units can't disagree about it. `RankedPassage`
  checks its judgments are of `returned.window_chunk_ids`, one each, in order.
- **Pooling judges every window,** each ranked chunk before its neighbours, each chunk once
  however many windows or runs hold it: up to `depth × (2n + 1)` judgments per question.
  `judged_depth` still counts passages.
- **Naming key points is checked on every window chunk,** whatever the unit: it's the
  judge's way, so a neighbour naming one can't hide a ranked chunk naming none.
- **More text can only raise a window-graded metric,** so it's read beside
  `mean_chunks_delivered_at(k)`: the distinct chunks the top `k` windows give a reader,
  each once, as in the stretches, averaged over every row, unanswerable questions included
  (they're given text too). It grades nothing, so it takes no unit. Counted in chunks, it
  compares runs that share a chunk size; comparing chunk sizes needs words, which `score`
  can record from the corpus as counts when that experiment runs.
- **An upper bound:** the answer step fills a token budget, so a window is the most a
  passage brings, not what it always brings.

### The comparison

```text
Comparison   candidate: Scorecard, baseline: Scorecard
             questions_improved_at(k, *, graded_unit), questions_worsened_at(…),
             questions_unchanged_at(…)
               → tuple[RankChange, ...], answerable questions only, in question order,
                 both cards graded by the one unit
             for_tag(tag) → Comparison
RankChange   question, baseline_rank, candidate_rank: from 1, or None (missed within k)
             is_improvement, is_regression
```

`evaluator.compare(candidate, *, baseline, assessment)` checks both runs are its own and
scores both on the one assessment. Built in `evaluation/comparison.py` and
`evaluation/evaluator.py` (`compare`), tested in `tests/evaluation/test_comparison.py` and
`tests/evaluation/test_evaluator.py`.

- **A question's outcome is its first answered rank within k,** the rank the scorecard's
  metrics read; past k it counts as missed, the worst rank. Any rank move and crossing a
  cut-off are then one rule: at the judged depth every move counts, at a small k (the
  passages an answer reads) only the moves that matter there. 3 → 2 is unchanged at
  `k=1`, improved at `k=3`.
- **The changes account for the scorecards' difference:** the questions improved and
  worsened at k are exactly those whose 1/rank changed, so they make up the difference in
  `mean_reciprocal_rank_at(k)`, and those that crossed k make up the difference in
  `hit_rate_at(k)`, graded by the same unit. A test checks the first at every k.
- **Lists of `RankChange`, not counts:** the comparison is for finding which questions to
  look into, and "3 → 1" says more than "improved". A count is `len(…)`.
- **Unchanged includes missed by both,** so the three lists hold every answerable question
  once.
- **Built on two scorecards, checked by `compare`:** the comparison reads ranks through
  `Scorecard.first_answered_ranks_within`, so the cut-off is checked as every metric checks
  it, and `for_tag` is each card's. `compare` scores both runs on one assessment, which
  gives them the same judge, judged depth and questions; built directly, nothing checks
  that, as with `Scorecard`. Ranks are paired by question id, never by position.
- **Direction at the call site:** `compare(reranked, baseline=dense, …)`: the run tried is
  positional, the one it's measured against is named.
- **Small sets are noisy:** with about 50 questions, one 2 → 1 flip is weak evidence. The
  lists say what to look into; paired tests come later ("Later").

### Rules

- **A chunk holds a quote** when it matches the quote's `where` and its `text`, never its
  `embedded_text` (which adds the headings path), contains the quote after NFC,
  case-folding and collapsing whitespace. Diacritics are kept.
- **Matching a filter in Python** is `filters.build_chunk_matcher` (built), used by the
  in-memory index and the quote judge, so a filter means the same in search and grading.
  Each quote's `where` is checked against the index's schema once, when the evaluator is
  built: a chunk doesn't know its schema, so the matcher can't check it.
- **A run asks for every candidate:** it runs with `limit=None`, so every candidate the
  statement found and the final gate kept comes back (section 5, "`limit=None`"; until
  2026-12-07 a limit counted from the statement, `max_candidates`). A metric takes its
  own cut-off, so no caller needs fewer, and a limit would hide a chunk a source found
  but the rerank left low. The engine runs with `AlwaysValid` on a
  fixed corpus, so no gate hides a chunk; `where` is `Everything()` unless the caller
  evaluates under one asker's access.
- **A question's rank** is the best rank of any passage supplying a key point (hit@k,
  MRR), by its window or its ranked chunk ("Graded units"); the all-key-points rate needs
  every key point in the top k. Hit rate counts "answered"
  as relevant; nDCG, once grades are graded, maps the three grades to gains.
- **Unanswerable questions** are left out of the rank metrics and appear only in the
  abstention scores.
- **A metric's cut-off is at most the assessment's `judged_depth`,** and pooling never
  changes a run's score. Within the depth, every window chunk of a judged run is judged whatever
  else was pooled; below it, a chunk may be judged only because another run ranked it
  higher, so a score read there would depend on which runs were judged together. To score
  deeper, judge deeper: the quote judge is cheap.
- **A metric that needs key point links** (the all-key-points rate) refuses a card with an
  answered chunk that names none (`LlmRelevanceJudge`'s), rather than counting it as
  supplying nothing. It checks the whole card, not the top k: naming key points is the
  judge's way, so the rate is readable at every k or at none. Unanswerable questions are
  skipped, since they have no key points to name.

### Layout

```text
evaluation/
  __init__.py       the public names
  questions.py      Question, KeyPoint, Quote, and their checks (built)
  evaluator.py      Evaluator: from_index, quotes_not_found, gradable_questions,
                    run_statement, judge_top_chunks, score, compare (built)
  runs.py           Run, ReturnedPassage, run_statement: running a prepared statement
                    (no grading) (built)
  judges/
    protocol.py     Judge, Judgment, Assessment (built); agreement
    quote.py        QuoteJudge (built)
    llm.py          the LLM judges (later, over the LLM protocol in llms/)
  matching.py       QuoteMatcher, normalize_text (built): what "a chunk holds a quote" means,
                    shared by the judge and the occurrences
  occurrences.py    QuoteOccurrences, find_quote_occurrences (built)
  scorecard.py      Scorecard, ScoredQuestion, RankedPassage, GradedUnit: the metrics over
                    one run and its judgments (built: hit_rate_at, mean_reciprocal_rank_at,
                    all_key_points_rate_at, questions_missed_at, mean_chunks_delivered_at,
                    for_tag, tags)
  comparison.py     Comparison, RankChange: two runs, question by question (built)
```

Dependencies point down: `runs` alone uses the engine (`PreparedStatement`, `Passage`);
`scorecard` and `comparison` read runs and judgments, so they're tested without an engine.
Nothing in `engine/` imports `evaluation/`. Tests mirror the layout under
`tests/evaluation/`, with invented questions and text only (`FakeDenseEmbedder`,
`FakeReranker`, `InMemoryIndex`): the real question set never appears in a test. The
scorecard and comparison tests build their rows by hand with `tests/evaluation/support.py`.

### Security

- Grading reads document text, locally only. Runs and judgments hold ids, ranks, scores
  and grades; a miss is shown by question id, key point position and chunk ids, never
  passage text.
- An LLM judge sends question and document text to a model: for the regulation documents
  it must be a local model (Ollama) unless approved otherwise. The framework takes any
  model; the app's wiring keeps it local.
- A judge's reasoning quotes text, so it never goes in a `Judgment`; if kept to debug
  disagreements, it goes to its own file under `data/`.

### Later

- What a run ran: each role's model identity (statements name roles, not models), a label,
  and the corpus and questions fingerprints in saved runs.
- Saving and loading runs and judgments (a format for `Statement` and trails, versioned).
- Reusing LLM judgments across evaluations (a cache, or known judgments passed back in), so
  each round judges only new pairs and the judge's noise doesn't enter comparisons; with
  it, how a reused judgment is known to be current: the judge's version (its prompt and
  model), and a hash of the chunk's text, since a re-chunked chunk can keep its id.
- Wording variants (`variant_of` on `Question`), per-question scope (`scope: Filter`),
  timing per question.
- Confidence: paired tests in `Comparison`, bootstrap intervals in `Scorecard`.
- People's judgments as a judge (`HumanJudge`, from a file); misses counted by stage
  (facts, retrieval, rerank).
- Text that must not appear (superseded versions, false premises), follow-up pairs,
  context-level and answer evaluation, a saved baseline to compare new runs with.
