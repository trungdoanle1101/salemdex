# Salemdex retrieval: plan

What's left to do, and nothing else. Delete an item when it's built: how to use it goes in
`wiki/salemdex-retrieval.md`, and why it's that way in `salemdex-retrieval-decisions.md`.

## Where things stand (2026-12-15)

The engine is built. The server runs on it with two statements: a ranked search, by
meaning and by article number, each reranked on its own and then merged; and a read of
the whole articles a question names. A first version of written answers sits on top: a
named article is quoted when the question asks for its whole content, and a local model
writes every other answer.

**Built, but the server doesn't use it yet:** hybrid search, rewrites, fan-out, windows, and
the evaluation toolkit.

## Next

### 1. Measure what we have

Everything below waits for this: without a score, there's no telling whether a change helps.

- [ ] **A baseline:** score today's search on the real question set (kept under `data/`,
  in the format `load_questions` reads). The app maps the file's document names to ids.
- [ ] **Knowing when to say nothing:** compare the top scores of questions that have an answer
  with those that don't.
- [ ] **Which step lost the answer:** metrics for what each scan found and what the rerank
  moved (`found_by_source_rate`, `count_rerank_moves`). These need chunks the rerank pushed
  below the cut, so each run must also judge the top of each of its own stages.

### 2. Try what's already built

Compare each with the baseline. Keep it only if it wins.

| Try | Before you can |
|---|---|
| Fewer or more candidates for the reranker | record how long each step takes. Pick the smallest depth where quality stops improving |
| Hybrid search | add a sparse vector to `KbChunks`, which means a new collection. Deferred until re-indexing is practical |
| Windows: `limit=3` with one chunk each side, against `limit=9` alone | nothing. A window that stops at the article needs a section field, so a new collection ([Reading a whole section](#reading-a-whole-section)) |
| Rewrites (HyDE, multi-query) | write the prompts in Vietnamese, and decide where they live |
| Fan-out | decide how to score it: `run_statement` only takes a plain prepared statement |
| A SPLADE model | run its real-model test on `naver/splade-v3`. A bge-m3 adapter only if this shows it wins |

### 3. Loose ends

- [ ] **Model check:** at startup, compare the configured model with the one recorded for the
  indexed versions. `serve` refuses a mismatch. *To decide: what the worker does.*
- [ ] **Import check in CI:** only the wiring may build an `Engine`, and the package never
  imports `document_processor`.
- [ ] **Too many searches at once:** limit them, and answer `503` when full.
- [ ] **Say which document an article is in:** the lookup reads "Điều 12" but not the document
  named beside it, so it finds Điều 12 of every document.
- [ ] **Update groups without re-embedding:** `update_fields(where, values)` on the index, for
  the server's `sync_attributes` job.

## Gaps

What a production system has and we don't, most important first.

1. **It never says "nothing relevant".** A search always returns its best, even when nothing
   answers the question. An answer built on that is the worst failure. It needs a score on a
   known scale, and a cut-off set from questions with no answer.
2. **No timings.** Record how long each step takes, as numbers only.
3. **A failing model fails the search.** Only rewrites carry on. Decide for the rest; see
   [When a reranker fails](#when-a-reranker-fails).
4. **`limit` counts passages, not words.** An LLM's context is limited by text.
5. **Nothing is cached.** Common questions are embedded and rewritten again every time.

## Designed, not built

Each design below is held to the same test of its calling side. Existing code keeps working
unchanged. New behaviour costs at most one argument or one result field, in words the
engine already uses. The default is the safe choice. An idea with no shape that passes stays
in the app.

### Reading a whole section

**Problem:** a window reads a fixed number of neighbours, but a named article is wanted
whole. The server works around it: the named-article read refuses a result reaching its
depth (`NAMED_ARTICLE_DEPTH`), and the answer sorts passages back into reading order.

```python
named_articles = (
    search(CHUNKS)
    .retrieve(scan(OUTLINE_REFERENCE, depth=10))      # any chunk of the article will do
    .take(window=Window(
        partition_by=(KbChunks.document_id, KbChunks.document_version, KbChunks.section),
        order_by=KbChunks.position,
        chunks_each_side="all",                       # new: the whole partition
    ))
)

for stretch in result.stretches:                       # one whole article each, in reading order
    ...
```

- **To remember:** one value, `"all"`.
- **The app supplies:** a field naming each chunk's section. Which outline level fills it is
  the app's choice, and needs a new collection.
- **What it removes:** the depth refusal and the sorting on this path. The lookup needs one
  match per article, not every match.
- **Risk:** a section can be long (an article of about 2,900 words), so it wants a word
  budget (gap 4).

### Keeping the question's exact terms

**Problem:** a split or a rewording that drops "TLS 1.3" or "Điều 9" searches for a
different question.

```python
split = LlmQueryRewriter(llm=chat, system_prompt=SPLIT, max_output_tokens=300, max_queries=4)
# unchanged: a reply losing a term the question names exactly is refused, and the search
# runs on the question as asked, as for any failed rewrite
result.decomposition_failure      # "lost_terms", beside "late", "refused", "error"

LlmQueryRewriter(..., keep_terms=None)        # opt out
LlmQueryRewriter(..., keep_terms=my_terms)    # or the app's own: question -> terms
```

- **To remember:** one failure code. The argument only to opt out or replace the check.
- **The built-in terms:** tokens with a digit (versions, article numbers) or several capitals
  (acronyms), which is close to language-neutral.
- **One rule for every rewriter:** each term appears in at least one of the texts written, so
  it covers splits, rewordings and HyDE alike.

### When a reranker fails

- **Keep the order it was given:** a `RerankError` in the `Reranker` protocol, raised by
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

### Generated entries

Searching questions or summaries an LLM wrote about each chunk, then returning the chunk.

An entry's text isn't the source's words, so it can't be a chunk's `text`. Entries get their
own schema with a field that points to chunk ids. A source stage searches the entries and
returns the chunks they lead to, recording "found through" in each candidate's history. They
become a separate source, not a special case inside the index.

This is a **resolving source**: it searches one index (the entries) and returns chunks of
another (its *target*, the chunks). It is registered under its target, holding the
entries index inside it, so a statement's `FROM` stays the chunks.

- **It resolves through the target index's `find`, with the run's filter.** What it returns is
  then checked on the chunks' own schema, whatever the entries hold. Validity runs on the
  resolved chunks as usual.
- **It keeps one entry per chunk, the best ranked.** Several entries can lead to one chunk, and
  RRF would otherwise count it several times in one list.
- **Its ranks are given after resolution,** counting only the chunks it returns. Why: a gap in
  the ranks would reveal that something hidden ranked above.

### Narrowing one search by another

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

### Searching several indexes at once

**A union across indexes: how federated search would come, if ever.** It would lift the
one-index rule of `union(…)`, keeping the word: rows of several statements side
by side, one idea. Fusing indexes that hold different things (regulations and an FAQ)
inside one `Retrieve` stays rejected: chunk ids would need `(index, id)` in fusion, validity and the trail; one `where` would have to fit
every schema; validity would mean something different per schema; passages would come with
different fields, and the window would read several indexes. As a union, each side is a
prepared statement, run with its own `where`, validity and window, untouched; only the union
is new: fusing the sides' ranked passages by `(side, chunk id)`, and passages naming their
side. One combinator, nothing built changes. Until a caller needs it, corpora go in one index
with a `collection` field, or run as separate statements the app shows separately.

### Where each multi-index pattern goes

Patterns that use several indexes, and where each belongs:

| Pattern | What it does | Where it goes |
|---|---|---|
| Multi-representation indexing (generated entries: questions, summaries, keywords) | Searches another representation of the same chunks, fused with the chunk sources | A resolving source in the same `Retrieve` (a join) |
| HyPE (questions generated per chunk, matched question to question) | The same, with questions | Several vectors on the chunk (`MultiDense`, max-sim; a plain source), or a resolving source over an entries index when the questions need fields of their own; never federated |
| Two embedding models side by side (a model migration) | Compares or fuses old and new vectors | Two vectors of one index, as now |
| Hierarchical, coarse-to-fine retrieval | Finds the top documents (summaries, titles), then searches chunks only within them | A scope step on `Query` before retrieve (a semi-join), producing a filter, not candidates |
| Small-to-big, parent document, neighbours | Fetches the chunks around each hit returned | A `Take`'s `Window` (the decisions, "Windows"), with validity on what it adds |
| Citation following | Follows a references field to the cited articles ("theo quy định tại Điều 5 …") | An `expand` variant over a field |
| Pseudo-relevance feedback, iterative retrieval | Reads the top hits and forms a better query | The controller, running two statements ([Loops](#loops)) |
| Federated search (corpora with different schemas) | Fuses rows of several indexes | A union across indexes (above), later if ever |

### Smaller pieces

Build each when something needs it.

| Piece | What it's for |
|---|---|
| A filter on a statement (`.where(…)`) | "in force only", added to each search's own filter |
| A limit on `merge` | when several deep lists leave too many to rerank |
| `expand` | following links to cited articles |
| Prune | dropping near-duplicates and weak passages. Leaning: `take(distinct=…)`, skipping a candidate already inside a kept passage's window. Worth little until windows are measured |
| The trace | ranks, counts and durations per step |
| `MultiDense` vectors | many rows per chunk, compared by max-sim. bge-m3's three outputs from one call stay an adapter's job |
| Optional fields | the first field that only some chunks have |
| Filtering by chunk id | re-checking earlier candidates |
| A limit on `find` | when a lookup reads too much |
| Writing in batches | a `put` too large to embed at once |
| Async `execute` | when many statements run in parallel |
| A fit check | warning that a chunk is too long for a model, when one with a small window is used |

## Later: answers and agents

A later package, above the engine. First the pieces, then the two designs they serve.

| Technique | Framework piece | The app supplies |
|---|---|---|
| LLM providers | the LLM protocol, in `salemdex_retrieval/llms/` with adapters behind extras, like the embedders: OpenAI-compatible HTTP for local servers (built), Anthropic for Claude (later) | the model per role, and which roles may use a remote one |
| The controller | loops over acyclic statements, budgets (rounds, time), re-checking the final output ([Loops](#loops)) | the budgets |
| Corrective retrieval (CRAG) | grade → rewrite → retry, or abstain | the grading prompt, thresholds |
| Checking claims | each claim tied to a passage handle; unsupported claims revised or abstained from. Its caller: [Answer routes](#answer-routes) | the judge, a local model |
| Routing | classify the question, pick a statement prepared at startup, so a misroute costs quality, never access. Before building one: tag the questions by type and measure the oracle gap per tag (each question's best statement against the best single statement); a small gap means no router. Its caller: [Answer routes](#answer-routes) | the categories and their statements |
| A time budget per answer | quoting the best passages when the writer runs out of time | the seconds |
| Conversation | condensing a follow-up question with the history | how many turns |
| Tools for an agent | tools over prepared statements, run with the user's filter: search, expand, get by field, a document's outline; handles (`p2`) instead of ids | which tools, the field names |
| Browsing structure | an outline as a tree over a path field on chunks; opening a node | the levels (Chương, Điều) |
| Extraction at ingestion | an LLM step filling a declared schema from a document, checked by the schema | the schema (issuer, number, effective date) |
| Workflow patterns | prompt chaining, routing, parallel calls, orchestrator-workers, evaluator-optimizer, as small composable pieces | the workflows |
| Evaluating agents | supported claims, correct citations, abstention, rounds, latency | the labelled cases |

### Answer routes

**Problem:** the server's answer is two hard-coded routes, a named article first, then the
ranked search. A third ("tóm tắt Điều 3", summarise Điều 3) would be another `if`, and how a
route answers (quote the source, or have the model write) is buried in the code.

```python
answerer = Answerer(
    routes=[
        Route(named_articles, name="article_summary", reply="write", when=asks_for_summary),
        Route(named_articles, name="article",         reply="quote"),
        Route(ranked,         name="search",          reply="write", limit=5),
    ],
    writer=AnswerWriter(
        llm=chat, system_prompt=SYSTEM_PROMPT, max_output_tokens=1024,
        check=CitedClaims(judge=local_judge),         # optional
    ),
    nothing_found="Tài liệu không có thông tin về nội dung này.",
    seconds=90,                                       # optional
)
answer = answerer.answer(question, where=access)
answer.route                 # "article": safe to log
answer.reply                 # "quote" or "write"; "quote" too when the writer ran out of time
answer.passages              # in the order the [n] citations number them
answer.unsupported_claims    # sentences their cited passage doesn't back; () when all do
```

- **One rule:** routes are tried in order, and the first whose statement finds anything
  answers. No classifier: a lookup decides by itself, since a question naming no article
  finds nothing.
- **To remember:** an ordered list, and `Route`'s four options: `name`, `reply`, `when`,
  `limit`. The check and the budget are one argument each.
- **Quoting** returns the source's text with citations and calls no model. A named article
  then reads the same whatever the question's wording, and the model can't misquote it.
- **An unsupported claim keeps the answer and marks it**, as `was_cut_off` does in the server.
  The check helps only with a judge measured on the labelled set first.
- **The budget covers only the writer** until the reranker can be stopped (gap 3).
- **The app supplies:** `asks_for_summary` (the Vietnamese verbs), the prompt and the
  wording of the "nothing found" answer.
- **Where to start:** prototype it in the server when a third route arrives. With two, its
  `if` is simpler.

### Showing a source behind its citation

**Problem:** a reader wants both the model's answer and the source's own words, without
the reply doubling in length. The server's chat surface returns plain Markdown, so a
source can only be listed by its title under the answer, or pasted into the reply.

**Where things stand:** the server quotes a named article, with no model call, when the
question asks for its whole content (a phrase list); otherwise the model writes. A
question holding one of the phrases but asking more ("liệt kê Điều 9 và cho biết …") is
quoted, and its second half goes unanswered. Two fixes were tried and set aside
(2026-12-15):

- **Write, then quote every time:** the model answers, and the whole article follows. No
  classifying, and complex questions are answered, but "Liệt kê toàn bộ Điều 8" came back
  at almost twice its length, the answer and the article saying the same twice.
- **Quote only when nothing else is asked:** remove the article references, content
  phrases, title words and filler words from the question, and quote when nothing is
  left. Strict and deterministic, but fiddly to get right in Vietnamese.

**The fix that needs an interface:** the model's answer, with each `[n]` opening its
passage's text. Open WebUI can likely show this through a **Function** (a pipe: Python
installed in Open WebUI) rather than the OpenAI-compatible connection. The pipe calls
`/answer` with the user's identity, prints the answer, and sends one citation event per
passage, holding its text; Open WebUI shows them as sources to open, and recent versions
link the inline `[n]` to them. Write, then quote then becomes the answer plus its
sources, with nothing doubled.

Before building it:

- Check the citation event format, and whether inline `[n]` link to the sources, in the
  Open WebUI version deployed. Neither has been tried.
- Decide how the pipe reaches the KB: it's code running inside Open WebUI, a second way in
  beside the front-end key, and it must still act for the asking user only.
- The passages' text then sits in Open WebUI's database with each chat, as the quoted
  answers already do.

### Loops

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

### Agents that recommend decisions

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

## Techniques to come

The framework gives the mechanism, the app the knowledge.

| Technique | The framework's part | The app's part |
|---|---|---|
| Expanding abbreviations | a rewriter without an LLM, taking a glossary | the terms (NLĐ → người lao động). Not planned: restoring diacritics |
| Generated entries | the source, a schema, a generator protocol | what to generate, the prompts |
| Following links | expand over a field of ids | finding references in text; the kinds (amends, replaces) |
| Coarse to fine | narrowing one search by another | what the coarse entries are |
| Time scope | nothing new: a filter on date fields | effective dates, what "in force" means |
| LLM rerank | a reranker over the LLM protocol | the model |

## Evaluation

After the baseline:

- LLM judges: `LlmQuoteJudge` finds a quote said in other words, and `LlmRelevanceJudge`
  needs no labels. Check either against the quote judge first. Local models only, for the
  restricted documents.
- What a run ran: each role's model identity (statements name roles, not models), a label,
  and the corpus and questions fingerprints in saved runs.
- Saving and loading runs and judgments (a format for `Statement` and trails, versioned).
- Reusing LLM judgments across evaluations (a cache, or known judgments passed back in), so
  each round judges only new pairs and the judge's noise doesn't enter comparisons; with
  it, how a reused judgment is known to be current: the judge's version (its prompt and
  model), and a hash of the chunk's text, since a re-chunked chunk can keep its id.
- Wording variants (`variant_of` on `Question`), per-question scope (`scope: Filter`),
  timing per question.
- Questions tagged by how an answer goes wrong, each expecting the answer to abstain:
  - *specificity:* asks about "TLS 1.3" where the source says only "encrypted";
  - *relation:* asks "is it mandatory?" where the source says only "is supported";
  - *completeness:* asks for every item where only fragments are found.

  Rule-based guards for these are word lists, so they stay in the app if ever built. Measure
  how often each happens first. Checking claims is the general answer.
- Confidence: paired tests in `Comparison`, bootstrap intervals in `Scorecard`.
- People's judgments as a judge (`HumanJudge`, from a file); misses counted by stage
  (facts, retrieval, rerank).
- Text that must not appear (superseded versions, false premises), follow-up pairs,
  context-level and answer evaluation, a saved baseline to compare new runs with.

## Open questions

- **Chunks too long for a model:** should any case fail, rather than be reported? Settle it
  when preparation is reworked.
- **The agent step API:**
  - How a statement starts from earlier candidates. A likely shape: the LLM sees short handles
    (`p2`), and the controller maps them back; an invented handle doesn't resolve. Earlier
    candidates pass the filter and the validity check again, since documents change between
    rounds.
  - What the controller, and so the LLM, sees after a tool call: passage text and handles, how
    much of the trail, how many passages per round (the context window limits this).
  - Everything the LLM writes is untrusted input. What keeps that safe: every run is given
    the user's filter, and a statement can name only what the app registered.
- **Remote models and restricted text:** local by default, one model setting per role. A role
  that reads document text refuses a remote model unless a separate setting allows it, so a
  typo can't send documents to a cloud service. *To decide:* whether questions alone may go
  to one. They hold no document text, but may hold personal details.
- **What identifies an LLM** in runs: an Ollama tag can move, so its digest; a cloud model's
  dated id. Results vary between versions, so runs should record the texts and the model.
- **Few-shot examples:** does a 4B model need them to write the JSON well?

### An Anthropic adapter

Waits on the remote-model question. Use the official SDK, with `max_retries=0`. What differs
from the OpenAI-compatible adapter (as of 2026-12-04; check again before building):

- **No temperature:** current Claude models refuse it, and the rewriters send 0.0 by default.
  Build them with `temperature=None`, and have the adapter raise if given one. Otherwise every
  rewrite fails quietly.
- **Thinking counts against `max_tokens`**, so a short limit can be used up before the reply
  starts. Use a model that can turn thinking off, or give the adapter its own allowance on top
  of `max_output_tokens`, sized from measured use. Low effort shrinks it.
- **The schema goes in `output_config.format`**, and the system prompt in `system`. The reply
  is a list of blocks: join the text ones.
- **`stop_reason`:** `end_turn` is finished and `max_tokens` is cut off. Anything else,
  `refusal` included, is an `LlmError`. Turn on refusal fallbacks.

## Housekeeping

Agreed, not done. One rename per commit:

- [ ] `document_processor` → `salemdex-ingest`, in `packages/ingest/`
- [ ] `kb_server` → `salemdex-server`
- [ ] `vn_regulation` moves to the app with the first rename. The framework keeps `plain`, the
  profile machinery and its numbering styles, and lets the app register its own. Its tests
  switch to a neutral profile.

A separate repository waits until the engine needs its own releases.
