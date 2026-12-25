# Salemdex retrieval: plan

What's left to do, and nothing else. Delete an item when it's built: how to use it goes in
`wiki/salemdex-retrieval.md`, and why it's that way in `salemdex-retrieval-decisions.md`.

## Where things stand (2026-12-15)

The engine is built. The server runs on it with two statements: a ranked search, by
meaning and by article number, each reranked on its own and then merged; and, for
answers, a read of the whole articles a question names, falling back to that ranked
search (`coalesce`). A first version of written answers sits on top: a
named article is quoted when the question asks for its whole content, and a local model
writes every other answer.

**Built, but the server doesn't use it yet:** hybrid search, rewrites, fan-out, windows, and
the evaluation toolkit.

## Next

### 1. Fall back from one search to another: `coalesce`

**Problem:** whole searches don't combine. The server reads a named article first and the
ranked search only if that gives nothing, in its own code, and `fan_out` can't wrap that
choice. Since 2026-12-17 every `execute` returns an `ExecutionResult`; this is the next
step, on the side of what goes in.

```python
named = search(CHUNKS).retrieve(scan(OUTLINE_REFERENCE, depth=50)).take()
ranked = union(...).merge(Rrf()).take(limit=5)

look_up = coalesce(named, ranked)
result = engine.prepare(look_up).execute(question, where=access)

result.passages                  # from the first statement that found anything
[*_, answered] = result.searches
answered.statement               # which statement it ran
```

Decided:

- **The name,** after SQL's `COALESCE`: left to right, stop at the first that has something,
  and don't run the rest. It replaces `first_of`.
- **It falls back only when a search finds nothing,** with no condition of the caller's, and
  no stage for a statement to turn down its own result. Then `searches` can list every
  search that ran, the empty ones too, and `passages` never holds results that were turned
  down. Why (2026-12-18): each piece stays simple and composes; a hard case is met by
  composing pieces and by building the statements, data and metadata so it doesn't arise,
  not by a piece growing a rule for it.
- **An article several documents hold isn't `coalesce`'s case.** Falling back to ranked
  search there isn't the right answer anyway; the read should be built so the case
  doesn't arise ([Say which document an article is in](#set-aside)).
- **The limit is the statement's: `take(limit=…)`, no longer `execute`'s.** Built
  2026-12-18: a lookup's `take()` keeps its whole set, so `coalesce` and `fan_out` need no
  limit rule (decisions, "A statement holds its limit").
- **`SearchResult.statement: Statement`** (built 2026-12-18), the statement the search ran,
  not a name the caller gives it: no new name to learn, it prints as its steps, and it
  compares by value (`answered.statement == named`, the replayed statement `prepare`
  runs being equal to the one built). The server needs it: it quotes a named article,
  never ranked passages. Under a `fan_out`, `query` says which part a search belongs to
  and `statement` which option, so a `path` field may never be needed.
- **`coalesce(first, second, /, *more)` returns `CoalescedStatement`** (built 2026-12-18):
  two or more plain `Statement`s, no two identical, on any indexes. A coalesce inside a
  coalesce is refused, since `coalesce(a, b, c)` finds the same.

- **`prepare` gives a `PreparedCoalescedStatement`** (built 2026-12-18), each statement
  prepared as any statement, so a wrong fallback stops startup. Its `execute` checks
  `where` and the query against every statement before any search, runs them in order,
  and stops at the first that finds a passage (after validity); the rest don't run, nor
  do their rewriters. `searches` lists every search that ran, so when none finds
  anything it holds one empty search per statement and `passages` is `()`: the same
  "nothing" a plain statement gives, not an error. A statement whose rewrites all failed
  has found nothing, and falls back. Each statement that runs waits for its own rewrites
  up to `rewrite_timeout_seconds`, so the wait is per statement, not per run.

- **The server answers with `coalesce`** (built 2026-12-18):
  `named_article_or_ranked = coalesce(named_articles, ranked)`, its ranked statement
  limited to `KB_ANSWER_PASSAGES`, and `answer` reads once. The depth refusal is gone,
  a warning in its place (Set aside, "A named-article read cut short"), and an article
  several documents hold is written from each, no longer answered by ranked search.

To settle, in this order:

- [x] **Nesting in `fan_out`** (built 2026-12-21): `fan_out(coalesce(named, ranked), …)`,
  so each part of a split question looks up the article it names, or else searches by
  meaning. Why now: one coalesce over the whole question stops at the article, and the
  rest of the question goes unanswered (backend design, section 11, "Known risk").
  - `searches` are grouped by part, one or more per part; `search.query` says which part,
    `search.statement` which option. `Decomposed.position` no longer indexes `searches`.
  - Each part waits for its own rewrites, after the decomposer's wait: the fan-out runs
    whatever it wraps through `_check_inputs` and `_run`, which every prepared kind has,
    without knowing how it runs. The cost, a wait no longer bounded by one timeout, is
    paid by nobody yet (decisions, "Each decomposed query waits for its own rewrites").
  - `coalesce(fan_out(…), …)` stays refused: it would fall back for every part at once.
- [ ] **Splitting questions in the server:**
  - [x] built 2026-12-21, untried on the real model: the answering model splits (a
    Vietnamese prompt over `LlmQueryRewriter`, `search/splitting.py`, at most 3 parts),
    answers read `fan_out(named_article_or_ranked)`, `SearchService` builds passages
    search by search, each article once, and `AnswerService` quotes only when every
    part was answered by named articles;
  - [x] the prompt says what happens to the parts (2026-12-21): each is searched alone,
    a part naming an article reads only it, one answer is written from all of them. Told
    only to "split", a model split a comparison by aspect, each part naming every thing
    compared, and kept "kiểu thiết kế này" in a part searched without what it refers to;
  - [ ] tried by hand on the local model: whether it leaves single questions whole,
    whether a part keeps an article number only when it asks about it, whether it splits
    a comparison one part per thing compared, whether it replaces a reference ("nó",
    "điều này") with what it refers to, and how long the split takes (`the question
    split into N parts in S s` in the log);
  - [ ] measured against the cheaper fix, always ranking alongside the named read, not only
    against today: a question naming an article and asking more fails today because
    `coalesce` stops, not because it has two parts. Splitting earns its place on
    questions whose parts need different searches (comparisons, two topics).

Then `route`, which picks one statement from the question before any search runs. Once these
work, revisit the finders in [Composing an answer](#composing-an-answer): `first_of` and
`each_part` there do the same jobs.

### 2. Measure what we have

Every item after this one waits for it: without a score, there's no telling whether a change helps.

- [ ] **A baseline:** score today's search on the real question set (kept under `data/`,
  in the format `load_questions` reads). The app maps the file's document names to ids.
- [ ] **Knowing when to say nothing:** compare the top scores of questions that have an answer
  with those that don't.
- [ ] **Which step lost the answer:** metrics for what each scan found and what the rerank
  moved (`found_by_source_rate`, `count_rerank_moves`). These need chunks the rerank pushed
  below the cut, so each run must also judge the top of each of its own stages.

### 3. Try what's already built

Compare each with the baseline. Keep it only if it wins.

| Try | Before you can |
|---|---|
| Fewer or more candidates for the reranker | keep each search's `stage_timings` in an evaluation run, which drops them today. Pick the smallest depth where quality stops improving |
| Hybrid search | add a sparse vector to `KbChunks`, which means a new collection. Deferred until re-indexing is practical |
| Windows: `limit=3` with one chunk each side, against `limit=9` alone | nothing. A window that stops at the article needs a section field, so a new collection ([Reading a whole section](#reading-a-whole-section)) |
| Rewrites (HyDE, multi-query) | write the prompts in Vietnamese, and decide where they live |
| Fan-out | decide how to score it: `run_statement` only takes a plain prepared statement |
| A SPLADE model | run its real-model test on `naver/splade-v3`. A bge-m3 adapter only if this shows it wins |

### 4. Loose ends

- [ ] **Model check:** at startup, compare the configured model with the one recorded for the
  indexed versions. `serve` refuses a mismatch. *To decide: what the worker does.*
- [ ] **Import check in CI:** only the wiring may build an `Engine`, and the package never
  imports `document_processor`.
- [ ] **Too many searches at once:** limit them, and answer `503` when full.
- [ ] **Update groups without re-embedding:** `update_fields(where, values)` on the index, for
  the server's `sync_attributes` job.

## Gaps

What a production system has and we don't, most important first.

1. **It never says "nothing relevant".** A search always returns its best, even when nothing
   answers the question. An answer built on that is the worst failure. It needs a score on a
   known scale, and a cut-off set from questions with no answer.
2. **Some times aren't recorded yet.**
   - The server logs how long the answering model took, but not a search's
     `stage_timings`.
   - The rewriters aren't timed: `rewrite_seconds` on the result, by name. Wait until
     rewrites are tried.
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

**Problem:** the named-article read takes every chunk of an article, up to its depth, but
in chunk-id order, with nothing marking where one document's article ends and another's
begins; the answer sorts passages back into reading order and checks for one document.

**The data, built 2026-12-21:** `KbChunks.reading_unit`, the unit a reader gets whole:
`"dieu:9"` inside an article, else `"chunk:<position>"` (collection `kb_chunks_v3`).

**Built 2026-12-21, with what the engine had:** the named read takes a window
partitioned by it (`chunks_each_side=1`: the lookup read every chunk already), and
each article comes back as one passage, so an answer cites it once.
A chunk missing in the middle shows as two passages, never joined over.

- **The depth stays.** The lookup cuts by chunk id, not per article: at depth 10, a
  question naming Điều 15 (12 chunks) and Điều 16 may read only Điều 15, and a window
  can't expand what wasn't found. A smaller depth with a whole-unit window doesn't work.

**Later: `chunks_each_side="all"`, for ranked hits.** A ranked hit in khoản 3 of Điều 9
would bring all of Điều 9: something a lookup can't do. A quality change, so it waits
for [Measure what we have](#2-measure-what-we-have), and needs a word budget (gap 4): an
article can run to about 2,900 words.

### Keeping the question's exact terms

**Problem:** a split or a rewording that drops "TLS 1.3" or "Điều 9" searches for a
different question.

```python
split = LlmQueryRewriter(llm=chat, system_prompt=SPLIT, max_output_tokens=300, max_queries=4)
# unchanged: a reply losing a term the question names exactly is refused, and the search
# runs on the question as asked, as for any failed rewrite
result.failed_decompositions      # {"split": "lost_terms"}, beside "late", "refused", "error"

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

### Follow-up search

**Problem:** a passage can depend on another that the question gives no hint of. Asked
whether staff on probation may work from home, search finds Điều 9 (invented): "tối đa 2
ngày mỗi tuần, trừ các đối tượng quy định tại Điều 5". Điều 5 excludes them, but it ranks
low, and the answer comes out as yes. `fan_out` can't help: it splits the question before
anything is read, and nothing in the question names Điều 5.

**The idea (2026-12-24, agreed as worth doing, not designed):**

1. Search as today.
2. A model reads the question and the passages, and returns the questions still open,
   through `generate_structured`: `Missing(questions=["Điều 5 quy định gì?"])`, or none.
3. Run the same prepared statement on each, with the same `where`.
4. Answer from both sets of passages.

- **One extra round at most, and passages already found are dropped.** In the probe under
  [Composing an answer](#composing-an-answer), the model wrote the right follow-up in 5 of 6
  cases, but asked for more in 5 of 6 already answered.
- **If the step fails or finds nothing,** the answer is written from the first round.
- **The cost:** one more model call per answer, and a second search when it asks for one.
- **Above the engine:** it reads a result, then searches again, so it isn't a stage of a
  statement ([Loops](#loops)). It is the `follow_up` finder of Composing an answer.
- **Chosen over links stored at indexing** (a chunk's field naming the articles it cites).
  Citations are prose ("Điều này", "khoản 2 Điều trên"), so an app can't fill that field
  reliably, and a wrong link stays in the index. Here a wrong follow-up costs one answer a
  few useless passages.

To settle: what the caller writes, how many follow-up questions to allow, and how the
result shows which round found a passage.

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
| The trace | ranks and counts per step, beside the times in `stage_timings` |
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
| LLM providers | the `Llm` base class, in `salemdex_retrieval/llms/` with adapters behind extras, like the embedders: OpenAI-compatible HTTP for local servers (built), Anthropic for Claude (later) | the model per role, and which roles may use a remote one |
| The controller | loops over acyclic statements, budgets (rounds, time), re-checking the final output ([Loops](#loops)). Its first form: `follow_up` in [Composing an answer](#composing-an-answer) | the budgets |
| Corrective retrieval (CRAG) | grade → rewrite → retry, or abstain | the grading prompt, thresholds |
| Checking claims | in code first: every statement cited, its numbers found in the evidence, one rewrite, then the passages instead. Later a judge: each claim tied to a passage handle, unsupported ones marked. Its caller: [Composing an answer](#composing-an-answer) | the patterns for its references ("Điều 9"), the judge, a local model |
| Routing | classify the question, pick a statement prepared at startup, so a misroute costs quality, never access. Before building one: tag the questions by type and measure the oracle gap per tag (each question's best statement against the best single statement); a small gap means no router. Its caller: [Composing an answer](#composing-an-answer) | the categories and their statements |
| A time budget per answer | quoting the best passages when the writer runs out of time | the seconds |
| Conversation | condensing a follow-up question with the history. Built in the server first (`standalone_question`, 2026-12-22) | how many turns |
| Tools for an agent | tools over prepared statements, run with the user's filter: search, expand, get by field, a document's outline; handles (`p2`) instead of ids | which tools, the field names |
| Browsing structure | an outline as a tree over a path field on chunks; opening a node | the levels (Chương, Điều) |
| Extraction at ingestion | an LLM step filling a declared schema from a document, checked by the schema | the schema (issuer, number, effective date) |
| Workflow patterns | prompt chaining, routing, parallel calls, orchestrator-workers, evaluator-optimizer, as small composable pieces | the workflows |
| Evaluating agents | supported claims, correct citations, abstention, rounds, latency | the labelled cases |

### Composing an answer

**The method as a diagram** (English and Vietnamese):
[From a question to an answer people can check](https://claude.ai/artifact/2tu63XWEwXqmjGzrgieMqX).
It follows one invented question through the five steps, plan, find, combine, check and
write, with how each might be done and what works today. It shows the method; this section
is how the framework would support it.

**Problem:** the server's answer is two hard-coded routes, a named article first, then the
ranked search. A question asking several things, or one needing a first answer before its
second search, would each be another branch in the code. A single class with a switch per
technique would only move the problem: an app wanting another step, or another order, would
wait for the framework to add an argument.

**The app declares what happens, the framework runs it.** Two small interfaces, and
everything else is an implementation of one of them:

```python
class Finder(Protocol):      # question -> evidence
    def find(self, question: str, *, where: Filter) -> Evidence: ...

class Reply(Protocol):       # question + evidence -> answer
    def reply(self, question: str, evidence: Evidence) -> Answer: ...
```

Wrapping a finder gives a finder, so they nest as statements do:

| Finder | What it does |
|---|---|
| `one_search(ranked, limit=5)` | runs one prepared statement |
| `first_of(a, b)` | the first that finds anything |
| `each_part(finder, split_by=…)` | splits the question with a `QueryRewriter`, then runs the finder on the question as asked and on each part. A failed split runs the question alone |
| `follow_up(finder, gap_found_by=…, max_rounds=1)` | finds, asks a model what's missing, finds that. Stops at the limit, or when nothing new turns up |
| the app's own | anything else: an article read that refuses a partial article, an agent |

```python
write = Write(
    llm=chat, system_prompt=SYSTEM_PROMPT, max_output_tokens=1024,
    checks=[not_cut_off, every_statement_cited, numbers_in_evidence, articles_in_evidence],
    or_else=Quote(intro=NO_SAFE_ANSWER),   # articles_in_evidence, NO_SAFE_ANSWER: the app's
)
look_up = first_of(whole_article, one_search(ranked, limit=5))   # whole_article: the app's

answerer = Answerer(
    routes=[
        Route(
            each_part(look_up, split_by=split),
            name="parts", reply=write, when=asks_several_things,
        ),
        Route(whole_article, name="article", reply=Quote(), when=asks_for_whole_article),
        Route(follow_up(look_up, gap_found_by=gaps), name="search", reply=write),
    ],
    nothing_found="Tài liệu không có thông tin về nội dung này.",
)
answer = answerer.answer(question, where=access)
answer.route                 # "parts": safe to log
answer.passages              # in the order the [n] citations number them

# the least an app writes
Answerer(routes=[Route(one_search(ranked, limit=5), name="search", reply=write)], nothing_found=…)
```

- **One rule:** routes are tried in order, and the first whose `when` holds and whose finder
  finds anything answers. So "never quote a question asking several things" is only the
  order of the routes.
- **Where to look is chosen per search, how to reply once per question.** A route holding
  a bare statement tied the two together, which fails once a question is split: one part
  reads an article, another needs the ranked search.
- **The question as asked is always searched, and is the one answered.** Parts and
  follow-ups only add evidence. A comparison needs its sides read together, and a part can
  lose its context in the split.
- **Not `fan_out`:** it runs one statement for every part, and parts need different ones.
  It stays the tool when every part runs the same statement.
- **An agent is a finder** whose tools are finders, so it's one more route beside the fast
  ones. `Answerer` is optional too: an app can call `find` and `reply` in its own loop.
- **A finder is evaluated alone,** with no model writing answers.
- **Replies:** `Quote` returns the source's text with citations and calls no model, so it
  reads the same whatever the wording and can't be misquoted. `Write` drops a citation
  naming no passage, as the server does today. It may take `checks` on what the model wrote
  ([Guardrails](#guardrails-on-a-written-answer)), and a time limit, past which it quotes.
- **The app supplies:** the prompts, the `when` functions (Vietnamese phrases), the article
  lookup, the check on its article references, the wording of "nothing found" and of "no
  safe answer".

**What the framework guarantees:** its own finders pass `where` to every search, those a
model wrote included; `follow_up` always has a limit; an answer cites only passages in its
evidence. **What it can't:** an app's own finder could ignore `where`, so each needs its own
access tests.

**What a small probe showed** (2026-12-16, `qwen3:4b-instruct`, 36 invented questions, no
real documents). The questions and the text rule have one author, so expect worse on real
questions, and repeat it on the real question set:

- **Splitting works, knowing when not to doesn't.** 12 of 13 questions asking several things
  were split into the right number of parts, but 4 of 11 asking one were split too, mostly
  at a "và" inside one topic ("sao lưu và phục hồi"). A rule on the text blocked 3 of
  those 4: hence `when`. Worked examples in the prompt didn't help.
- **A dependency shows only after reading.** From the question alone the model spotted 0 of
  4. Given the first passage, it wrote the right follow-up in 5 of 6 cases.
- **The model can't tell when to stop.** It asked for more in 5 of 6 cases already answered,
  each time naming an article it had just read: hence "nothing new turns up" ends the loop.

**To settle first:**

- [ ] **A whole article against a size limit.** The evidence must fit the model's context.
  Ranked passages can be dropped from the bottom, but a trimmed article passes for a
  complete one, so evidence must say which of its passages stand or fall together.
- [ ] **Where a passage's document title comes from.** `Write` shows it to the model, and
  it's in the app's database, not on the chunk.
- [ ] **Checking validity once more before answering.** A document can be deleted between
  two searches ([Loops](#loops)).
- [ ] **The trail:** evidence should record which finder, and which search, found each
  passage, or nested finders can't be followed.
- [ ] **"Nothing new" after a ranked search,** which always returns something. It stops a
  repeated article read, not a pointless ranked search.
- [ ] **Telling a decline from a forgotten citation.** "The documents don't say" rightly
  cites nothing, and `every_statement_cited` must let it pass. The text alone doesn't tell
  the two apart reliably; the prompt could ask for a fixed wording when declining.
- [ ] **What counts as the same number.** Citation and list numbers aren't claims;
  "ba mươi" and "30", or "1.000" and "1000", are the same; a total the model added up is in
  no passage; a number repeated from the question may not be in one either. Each false alarm
  can cost a right answer, so count those as well as the wrong answers caught.

**Where to start:** in the server, as plain functions of these two shapes, without `Route`
or `Answerer`. If splitting, following up and the article read all fit
`find(question, where=…)`, the interfaces are right. Build in this order, each kept only if
it beats the one before on the question set: the evidence with its size limit, the split,
the follow-up.

#### Guardrails on a written answer

**When to build:** once a written answer is seen getting a fact wrong. None has been yet.

**Problem:** a model can cite a real passage and still write "30 ngày" where it says 20. The
reader sees a source and trusts the number. Only replies a model wrote need checking: a
quote and a fixed reply hold nothing it made up.

A check is a function of the answer and its evidence, returning the problems it found, none
when the answer passes. `Write` runs them all:

```text
write → passes                    → the answer
      → fails → write once more, told what was wrong
                  → passes        → the answer
                  → fails again   → or_else: the passages found, after a line saying no answer was written
```

| Check | What it catches | Where |
|---|---|---|
| a citation naming no passage | an invented source number | `Write`, which removes it (the server today) |
| `not_cut_off` | a missing ending, often where the exceptions are | framework |
| `every_statement_cited` | a claim with no source | framework |
| `numbers_in_evidence` | a number no passage holds | framework |
| `articles_in_evidence` | a reference to an article no passage holds | the app: its reference pattern |
| a judge, later | a real citation that doesn't back its claim | framework, with the app's model |

- **The code checks reject, the judge only marks.** A number missing from the evidence is a
  fact code can establish, so the answer isn't shown. A judge is a model and can be wrong
  itself, so it keeps the answer and marks the claims it doubts, and it's used only once
  measured on the labelled set.
- **The rewrite is told what failed.** Asked the same way, a cut-off answer hits the same
  limit again, so it's asked for a shorter one. That's why the checks belong to `Write` and
  not to a wrapper around any reply: `reply(question, evidence)` has no place for what
  failed, and only a written reply needs checking.
- **One rewrite, never a loop.** It already doubles the time an answer can take.
- **Cut-off answers change:** today the server keeps one, with a note. Here it gets one
  rewrite, then the passages.
- **What code can't see:** a right number under the wrong condition, or a rule turned
  around. That's the judge's part.
- **Log the check's name only,** never the problem it describes, which can quote a document.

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
| LLM rerank | a reranker over `Llm` | the model |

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

## Set aside

Known gaps, not scheduled.

- [ ] **Say which document an article is in:** the lookup reads "Điều 12" but not the document
  named beside it, so it finds Điều 12 of every document. Since the server moved to
  `coalesce`, the answer is written from each document's article, their titles on the
  source lines; before, it fell back to ranked search, which barely reads numbers. That
  holds while there are few regulations: with many, the articles outgrow the model's
  prompt. The read should then know which document is meant, from the statement, the
  data or the metadata (a document code the lookup also matches, so an unclear name
  finds nothing and `coalesce` falls back). People shorten titles, so an unclear name
  must still never guess a document. Trigger: a second regulation, or the depth warning
  in the logs. The knowledge base holds one today (2026-12-18).
- [ ] **A named-article read cut short at its depth:** the lookup stops at
  `NAMED_ARTICLE_DEPTH` chunks, chosen by chunk id, not position, so a read reaching it
  may hold part of an article. The server refused one by counting passages, until
  2026-12-18: never seen, and an article would need over 20,000 words, so it now logs a
  warning instead. If the warning shows up, the fix is in the engine: a lookup scan that
  gives nothing when its read reaches its depth, counted before validity (which drops
  old versions' chunks while a document is re-indexed, and leftovers until `gc`), so
  `coalesce` falls back on its own. `prepare` would refuse it on vector scans, which
  always fill their depth. Trigger: the warning.
