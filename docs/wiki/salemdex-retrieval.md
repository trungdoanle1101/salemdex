# Using salemdex-retrieval

`salemdex-retrieval` stores pieces of text (**chunks**) in an index and finds the ones that
answer a question. Every search is filtered, so nobody sees a chunk they shouldn't, and
checked again before anything is returned.

This page is about using what's built. Run the examples in order: later ones use names from
earlier ones.

**On this page**

- [Install](#install)
- [Quick start](#quick-start)
- [The words used here](#the-words-used-here)
- [1. Declare a schema](#1-declare-a-schema)
- [2. Open an index](#2-open-an-index)
- [3. Write chunks](#3-write-chunks)
- [4. Select chunks with filters](#4-select-chunks-with-filters)
- [5. Build a statement](#5-build-a-statement)
- [6. Prepare it and run it](#6-prepare-it-and-run-it)
- [7. Read the result](#7-read-the-result)
- [Recipes](#recipes): rerank, hybrid, lookup, windows, rewrites, fan-out
- [Keep answers safe](#keep-answers-safe): access and validity
- [Models](#models): Hugging Face, BM25, LLMs, your own
- [Measure quality](#measure-quality)
- [Test your app](#test-your-app)
- [When something goes wrong](#when-something-goes-wrong)
- [Where to import from](#where-to-import-from)

## Install

The core has no dependencies. Add an extra for each thing you need:

| Extra | What it adds |
|---|---|
| `salemdex-retrieval[qdrant]` | `QdrantIndex`, an index that lasts and is shared between processes |
| `salemdex-retrieval[huggingface]` | embedders and rerankers that run on your machine |
| `salemdex-retrieval[openai-compatible]` | LLMs served by Ollama, vLLM, llama.cpp or LM Studio |

In this repository, `uv sync --all-packages` installs everything. It needs Python 3.12 or
later.

## Quick start

A complete search, with no model to download. The examples below build on it.

```python
import uuid

from salemdex_retrieval import (
    Chunk,
    Dense,
    Engine,
    Everything,
    Many,
    One,
    Schema,
    scan,
    search,
)
from salemdex_retrieval.embedders.fake import FakeDenseEmbedder
from salemdex_retrieval.engine import AlwaysValid
from salemdex_retrieval.index import InMemoryIndex


# 1. What every chunk holds
class RecipeChunks(Schema):
    recipe_id = One(uuid.UUID, indexed=True)
    position = One(int)
    groups = Many(str, indexed=True)  # who may read it
    dense = Dense(size=256, distance="cosine")


# 2. Where chunks are stored, and the model that embeds them
index = InMemoryIndex(
    schema=RecipeChunks,
    embedders={RecipeChunks.dense: FakeDenseEmbedder(size=256)},
)

# 3. Store some chunks
bread, soup = uuid.uuid4(), uuid.uuid4()


def make_chunk(recipe_id: uuid.UUID, position: int, text: str, groups: list[str]) -> Chunk:
    return Chunk(
        id=uuid.uuid5(recipe_id, str(position)),
        text=text,
        field_values=[
            RecipeChunks.recipe_id.value(recipe_id),
            RecipeChunks.position.value(position),
            RecipeChunks.groups.value(groups),
        ],
    )


index.put(
    [
        make_chunk(bread, 0, "Mix flour, water, salt and yeast.", ["everyone"]),
        make_chunk(bread, 1, "Let the dough rest for two hours.", ["everyone"]),
        make_chunk(bread, 2, "Bake the bread at 230 degrees.", ["everyone"]),
        make_chunk(soup, 0, "Secret soup: simmer the bones all night.", ["chefs"]),
    ]
)

# 4. Say how to search, once
engine = Engine(validity=AlwaysValid(), indexes={"recipes": index})
prepared = engine.prepare(
    search("recipes").retrieve(scan("dense", depth=20)).take(limit=3)
)

# 5. Search, as often as you like
result = prepared.execute(
    "how long should the dough rest",
    where=RecipeChunks.groups.any_of(["everyone"]),
)
for passage in result.passages:
    print(round(passage.score, 2), passage.text)
```

The best passage is "Let the dough rest for two hours." The soup recipe never appears,
because the filter leaves it out.

`FakeDenseEmbedder` only matches shared words. Swap in a real model from
[Models](#models) and nothing else changes.

## The words used here

| Word | Means |
|---|---|
| **chunk** | a piece of source text, with an id and field values |
| **schema** | what every chunk in an index holds: its fields and vectors |
| **index** | where chunks are stored |
| **scan** | one way of finding chunks in an index: by a vector, or by a lookup |
| **statement** | how to search, written as steps; it holds no question |
| **engine** | what holds your indexes and models, and checks statements |
| **prepared statement** | a checked statement, ready to run for any question |
| **passage** | a chunk a search returns, with how it was ranked |

If you know SQLAlchemy, it works the same way: a schema is like a table, a statement like
`select()`, and you prepare it once and run it many times.

## 1. Declare a schema

List the fields every chunk has, and the vectors it's searched by.

```python
from datetime import datetime


class ArticleChunks(Schema):
    article_id = One(uuid.UUID, indexed=True)  # exactly one value
    position = One(int)
    published_at = One(datetime)
    tags = Many(str, indexed=True)  # any number of values, even none
    dense = Dense(size=1024, distance="cosine")
```

- **Types:** `str`, `int`, `float`, `bool`, `UUID` and `datetime` (with a timezone).
- **`indexed=True`:** set it on every field you filter by. Qdrant needs it to stay fast and
  accurate.
- **Every field is required.** A chunk with no tags says so: `tags.value([])`.
- **`size` must match your model:** 1024 for bge-m3, for example.

To share fields between schemas, put them in a base schema and inherit from it.

## 2. Open an index

| | Use it for |
|---|---|
| `InMemoryIndex` | tests and experiments; gone when the program stops |
| `QdrantIndex` | everything else |

Both take one embedder for each vector in the schema. The index embeds your chunks and your
questions itself, so both always use the same model.

```python
from qdrant_client import QdrantClient

from salemdex_retrieval.index.qdrant import QdrantIndex

client = QdrantClient(":memory:")  # or QdrantClient(url="http://localhost:6333")
qdrant_index = QdrantIndex.open(
    schema=RecipeChunks,
    client=client,
    collection="recipes",
    embedders={RecipeChunks.dense: FakeDenseEmbedder(size=256)},
)
```

Opening creates the collection if it's missing, tries each embedder once, and checks what's
stored against the schema. If anything doesn't fit, it refuses to open.

> **Changing the schema or the model means a new collection.** Use a new collection name and
> index everything again. If you add a field or a vector, opening fails and tells you so. If
> you switch to another model of the same size, **nothing warns you**, and results quietly
> get worse.

## 3. Write chunks

```python
chunk = Chunk(
    id=uuid.uuid5(bread, "3"),
    text="Cool the loaf on a rack.",  # what people see; never changed
    embedded_text="Bread > Finishing\n\nCool the loaf on a rack.",  # what the model reads
    field_values=[
        RecipeChunks.recipe_id.value(bread),
        RecipeChunks.position.value(3),
        RecipeChunks.groups.value(["everyone"]),
    ],
)

index.put([chunk])  # add, or overwrite the chunk with the same id
index.replace(where=RecipeChunks.recipe_id.eq(soup), with_=[])  # swap one set for another
index.delete(where=RecipeChunks.recipe_id.eq(soup))  # remove
stored = index.find(where=RecipeChunks.recipe_id.eq(bread))  # read, without ranking
```

- **Build ids from what identifies the chunk,** such as document, version and position. A
  retry then overwrites the same chunks instead of adding copies.
- **`embedded_text` is optional.** Use it to add context, such as headings. The embedder and
  the reranker read it; people never see it.
- **A write is checked first:** if one chunk is wrong, none are stored.
- **`replace` isn't instant in Qdrant.** A reader may briefly see old and new chunks
  together, but never neither.

> `index.find` and `index.search` apply only the filter you pass them. **Never use them to
> answer a person:** run a prepared statement.

## 4. Select chunks with filters

The same filters work for searching, replacing and deleting.

| Filter | Matches chunks where |
|---|---|
| `RecipeChunks.position.eq(2)` | a `One` field equals the value |
| `RecipeChunks.position.in_([1, 2])` | a `One` field is any of the values |
| `RecipeChunks.groups.any_of(["chefs"])` | a `Many` field holds at least one of the values |
| `and_(a, b)`, `or_(a, b)`, `not_(a)` | filters combined |
| `Everything()` | always |

```python
from salemdex_retrieval import and_, not_, or_

where = and_(
    or_(
        RecipeChunks.groups.any_of(["everyone"]),
        RecipeChunks.recipe_id.eq(soup),
    ),
    not_(RecipeChunks.position.eq(0)),
)
```

- **Don't use `==`.** `RecipeChunks.position == 2` is just `False`, not a filter. You'll get
  a `TypeError`.
- **No values match nothing:** `in_([])` and `any_of([])` find no chunks. So
  `not_(….any_of([]))` finds **every** chunk: be careful with `not_` in an access filter.
- **`delete(where=Everything())` empties the index.**

There are no ranges (`<`, `>`) yet.

## 5. Build a statement

A statement is a chain of steps. Your editor offers only the steps allowed next.

| Step | What it does | What comes next |
|---|---|---|
| `search("recipes")` | names the index | retrieve, or a rewrite |
| `.with_single_query(rewritten_by="…")` | searches with a rewritten question | retrieve |
| `.with_multi_query(rewritten_by="…")` | searches with several rewordings | retrieve, then merge |
| `.retrieve(scan("dense", depth=50))` | finds up to 50 candidates | rerank or take |
| `.retrieve(scan(…), scan(…))` | finds candidates several ways | merge |
| `.merge(Rrf())` | joins several lists into one | rerank or take |
| `.rerank("cross_encoder")` | reorders every candidate with a slower, better model | rerank or take |
| `.take(limit=5)` | ends the statement, keeping the best 5 | – |

Three functions combine them: `union(a, b)` puts two chains' lists side by side,
`fan_out(statement, …)` runs a whole statement once per part of a question, and
`coalesce(a, b)` runs whole statements in order until one finds something
([Fall back to another search](#fall-back-to-another-search)).

**Choosing `depth`:** it's how many candidates each scan finds. A reranker reads every one,
so more depth finds more but takes longer.

**Choosing `limit`:** it cuts a ranking, so give one to a statement that ranks.
`.take()` with no limit returns every candidate, bounded by the scans' depths: what you
want from a statement that only looks chunks up, since a lookup's matches come in no
useful order and cutting them keeps any few.

## 6. Prepare it and run it

Build one engine when the app starts, and close it when the app stops.

```python
statement = search("recipes").retrieve(scan("dense", depth=20)).take(limit=5)

with Engine(validity=AlwaysValid(), indexes={"recipes": index}) as engine:
    prepared = engine.prepare(statement)  # once; a wrong statement fails here
    result = prepared.execute("how hot is the oven", where=Everything())
```

`execute` needs two things every time:

| Argument | What it is |
|---|---|
| the question | any text that isn't empty |
| `where` | which chunks may be found; `Everything()` if there's nothing to filter |

`where` has no default, so a search can't go unfiltered by accident.

## 7. Read the result

```python
for passage in result.passages:  # best first
    passage.text  # the source's own words, ready to read
    passage.chunks[0][RecipeChunks.recipe_id]  # a field's value, for citing
    passage.score  # higher is better
    passage.retrieved_chunks[0].trail  # how its best chunk was found and ranked
```

- **A passage is one chunk, unless you use a [window](#read-around-each-passage).** Then it
  can hold several in a row: `chunks` is all of them in reading order, and
  `retrieved_chunks` is those the search retrieved, best first.
- **Compare scores only within one search.** A 0.8 for one question says nothing about a 0.8
  for another.
- **The trail answers "why is this here?"** It lists each step's rank and score. It holds no
  text, so it's safe to log.

`result.passages` is all most callers need. The details are on the search that ran,
`result.searches[0]`:

| On the search | What it holds |
|---|---|
| `query` | the question it searched for; **don't log it** |
| `statement` | the statement it ran, equal to the one you built: tells which statement gave these passages |
| `passages` | the passages this search found, best first |
| `rewrites` | the texts each rewriter wrote; **don't log them**, they may quote the question |
| `failed_rewrites` | which rewriters failed, and why |
| `stage_timings` | how long each step took, in the order they ran |

To see where a search spends its time:

```python
for timing in result.searches[0].stage_timings:
    print(timing.branch, type(timing.stage).__name__, f"{timing.seconds:.3f} s")
```

- **`branch` says which part of a `union` a step ran in:** `(0,)` is its first branch, `(1,)`
  its second, and `()` is outside any union. A union inside a union adds a number: `(0, 1)`.
- **A union has no time of its own.** Its branches' steps are listed instead, so the times add
  up without counting anything twice.
- **Time spent waiting for rewriters isn't included.**
- **Timings are safe to log:** they hold no question and no text.

## Recipes

Start with the first one. Add another only when you can see it helps
([Measure quality](#measure-quality)).

| Problem | Try |
|---|---|
| The right passage is found, but not near the top | [Rerank](#rerank) |
| Exact words or rare terms are missed | [Hybrid search](#hybrid-search) |
| People ask for something by its number or code | [Look up by reference](#look-up-by-reference) |
| A passage is right, but too short to understand | [Read around each passage](#read-around-each-passage) |
| People's words differ from the documents' | [Rewrite the question](#rewrite-the-question) |
| One question asks several things | [Split the question](#split-the-question) |

### Rerank

Find many candidates quickly, then reorder them with a better model.

```python
from salemdex_retrieval.rerankers.fake import FakeReranker

engine = Engine(
    validity=AlwaysValid(),
    indexes={"recipes": index},
    rerankers={"cross_encoder": FakeReranker()},  # HuggingFaceReranker(…) for real
)
statement = (
    search("recipes")
    .retrieve(scan("dense", depth=50))
    .rerank("cross_encoder")
    .take(limit=3)
)
result = engine.prepare(statement).execute("baking bread", where=Everything())
```

Name a reranker by its job (`"cross_encoder"`), not its model. You can then change the model
without touching any statement.

### Hybrid search

Search by meaning and by exact words, then merge the two lists.

```python
from salemdex_retrieval import Rrf, Sparse
from salemdex_retrieval.embedders import BM25Embedder


class HybridChunks(Schema):
    recipe_id = One(uuid.UUID, indexed=True)
    dense = Dense(size=256, distance="cosine")
    terms = Sparse(modifier="idf")  # "idf" for BM25, "none" for a learned model


hybrid_index = InMemoryIndex(
    schema=HybridChunks,
    embedders={
        HybridChunks.dense: FakeDenseEmbedder(size=256),
        HybridChunks.terms: BM25Embedder(),
    },
)
engine = Engine(validity=AlwaysValid(), indexes={"recipes": hybrid_index})
statement = (
    search("recipes")
    .retrieve(scan("dense", depth=50), scan("terms", depth=50))
    .merge(Rrf())
    .take()
)
prepared = engine.prepare(statement)
```

Each vector gives a scan with the same name. `Rrf` merges by rank, because the two kinds of
score can't be compared.

> **Nothing checks `modifier`.** The wrong one still runs and ranks worse.

### Look up by reference

When a question names something exactly ("step 2"), fetch it by a filter. Write a function
that turns the question into a filter, or `None` when it names nothing.

```python
import re

from salemdex_retrieval.filters import Filter


def find_step(question: str) -> Filter | None:
    match = re.search(r"\bstep (\d+)\b", question, re.IGNORECASE)
    return RecipeChunks.position.eq(int(match[1])) if match else None


lookup_index = InMemoryIndex(
    schema=RecipeChunks,
    embedders={RecipeChunks.dense: FakeDenseEmbedder(size=256)},
    lookups={"step": find_step},
)
engine = Engine(validity=AlwaysValid(), indexes={"recipes": lookup_index})
statement = (
    search("recipes")
    .retrieve(scan("dense", depth=50), scan("step", depth=10))
    .merge(Rrf())
    .take()
)
prepared = engine.prepare(statement)
```

- The lookup's filter is added to the search's own, so it can't show anything hidden.
- Matches come in no useful order, and any past `depth` are dropped without warning. Follow
  a lookup with a rerank, and keep its filter narrow.

### Fall back to another search

A question naming a step should get that step, and nothing ranked around it. Any other
question should get a ranked search. `coalesce` runs statements in order and stops at
the first that finds something, as SQL's `COALESCE` does.

```python
from salemdex_retrieval import coalesce

lookup_index.put(
    [
        make_chunk(bread, 0, "Mix flour, water, salt and yeast.", ["everyone"]),
        make_chunk(bread, 1, "Let the dough rest for two hours.", ["everyone"]),
        make_chunk(bread, 2, "Bake the bread at 230 degrees.", ["everyone"]),
    ]
)
by_step = search("recipes").retrieve(scan("step", depth=10)).take()
ranked = search("recipes").retrieve(scan("dense", depth=20)).take(limit=3)
prepared = engine.prepare(coalesce(by_step, ranked))

for question in ["what is step 2", "how long should the dough rest"]:
    result = prepared.execute(question, where=Everything())
    answered = result.searches[-1]
    print(answered.statement == by_step, [p.text for p in result.passages])
```

The first question is answered by `by_step` alone. The second names no step, so `by_step`
finds nothing and `ranked` runs.

- **It falls back only when a search finds nothing,** counted after validity, so a hit
  validity drops doesn't count. There's no other condition to set. If a statement can find
  something you don't want, change the statement, not the fallback.
- **`result.searches` lists every search that ran,** the empty ones first. The last one
  found the passages, and `answered.statement == by_step` tells which statement it was.
  When none finds anything, there's one empty search per statement and `result.passages`
  is empty, just like a single statement that found nothing.
- **The statements after the one that finds something don't run,** and neither do their
  rewriters, so a fallback with an LLM rewrite costs nothing until it's needed.
- **Every statement is checked when prepared, and `where` on every run,** before any
  search. A wrong fallback fails at startup, not on the day it first runs.
- **The statements may search different indexes,** since nothing is merged. `where` must
  then fit every index's schema.
- **It takes two or more plain statements,** no two the same. A `fan_out` or another
  `coalesce` inside it is refused: `coalesce(a, coalesce(b, c))` would find what
  `coalesce(a, b, c)` finds. A coalesce can go inside a `fan_out` instead, to fall back
  for each part of a question on its own ([Split the question](#split-the-question)).
- **Each statement keeps its own limit.** A lookup's `take()` returns every match; a
  ranked search's `take(limit=3)` its best 3.

### Read around each passage

Small chunks are easy to rank but hard to read alone. A window returns the chunks on either
side too.

```python
from salemdex_retrieval import Window

statement = (
    search("recipes")
    .retrieve(scan("dense", depth=20))
    .take(
        limit=2,
        window=Window(
            partition_by=(RecipeChunks.recipe_id,),  # never cross into another recipe
            order_by=RecipeChunks.position,  # numbered 0, 1, 2, … within each recipe
            chunks_each_side=1,
        )
    )
)
engine = Engine(validity=AlwaysValid(), indexes={"recipes": index})
result = engine.prepare(statement).execute("resting dough", where=Everything())

for passage in result.passages:
    print(passage.text)
```

- **Nothing is repeated.** Windows that overlap or touch become one passage, in reading
  order.
- **`limit` counts the chunks retrieved,** not their neighbours. So you get more text than
  `limit` chunks, and sometimes fewer passages than `limit`.
- **Which chunks were retrieved?** Those in `passage.retrieved_chunks`, each with its own
  `score` and `trail`. The others are neighbours.
- If you store several versions of a document, add the version to `partition_by`.

### Rewrite the question

People don't always use the documents' words. An LLM can write a better text to search with.
Keep a branch on the original question, so a bad or failed rewrite does less harm.

```python
from salemdex_retrieval import union
from salemdex_retrieval.llms.fake import FakeLlm
from salemdex_retrieval.rewriters import LlmQueryRewriter

hyde = LlmQueryRewriter(
    llm=FakeLlm(['{"queries": ["Let the dough rest for two hours."]}']),
    system_prompt='Write a passage that answers the question. Reply as {"queries": ["…"]}.',
    max_output_tokens=300,
    max_queries=1,
)

recipes = search("recipes")
as_asked = recipes.retrieve(scan("dense", depth=50))
rewritten = recipes.with_single_query(rewritten_by="hyde").retrieve(scan("dense", depth=50))
statement = union(as_asked, rewritten).merge(Rrf()).take(limit=3)

with Engine(
    validity=AlwaysValid(),
    indexes={"recipes": index},
    query_rewriters={"hyde": hyde},
) as engine:
    result = engine.prepare(statement).execute("when can I bake it", where=Everything())
print(result.searches[0].rewrites["hyde"])
```

| To | Use |
|---|---|
| search with one better text | `.with_single_query(rewritten_by="hyde")` |
| search with several rewordings, merged | `.with_multi_query(rewritten_by="rewordings")` |
| rank against a clearer question | `.rerank("cross_encoder", query_rewritten_by="clarify")` |

A reranker reads the original question unless you name a rewrite.

**When a rewrite fails,** the search goes on without it and says why in
`result.searches[0].failed_rewrites`:

| Code | Why | Fix |
|---|---|---|
| `"late"` | the model was too slow | a faster model, or a longer `rewrite_timeout_seconds` |
| `"refused"` | too many rewrites at once | raise `max_concurrent_rewrites` |
| `"error"` | the model's reply couldn't be used | check the prompt and `max_output_tokens` |

Log these codes. Otherwise a broken model only shows up as slightly worse answers.

### Split the question

"How do I bake bread and how long do I simmer soup?" is two questions. `fan_out` runs the
whole statement for each. The result has one search per part.

```python
from salemdex_retrieval import fan_out

split = LlmQueryRewriter(
    llm=FakeLlm(['{"queries": ["how to bake bread", "how long to simmer soup"]}']),
    system_prompt='Split this into separate questions. Reply as {"queries": ["…"]}.',
    max_output_tokens=300,
    max_queries=4,
)
each = search("recipes").retrieve(scan("dense", depth=20)).take(limit=2)

with Engine(
    validity=AlwaysValid(),
    indexes={"recipes": index},
    query_rewriters={"split": split},
) as engine:
    result = engine.prepare(fan_out(each, query_decomposed_by="split")).execute(
        "how do I bake bread and how long do I simmer soup", where=Everything()
    )
for part in result.searches:
    print(part.query, len(part.passages))
```

- **The statement's limit applies to each part.**
- **`result.passages` puts the parts together.** A passage is left out when another one holds
  all its chunks. Passages that only partly overlap are both kept, so a chunk can appear
  twice. It isn't one ranking: scores from different parts can't be compared, so don't sort
  it by score.
- **If the split fails,** the search runs once on the original question, and
  `result.failed_decompositions` says why, with the same codes as a failed rewrite:
  `{"split": "late"}`. Log it: otherwise it looks like a question that didn't need splitting.
- **Each part waits for its own rewrites,** after the split's wait, so a statement with
  rewrites can wait up to `rewrite_timeout_seconds` once for the split and once per part.

**Fall back for each part.** Wrap a `coalesce` to give each part its own fallback: a part
naming a step looks it up, the others get a ranked search. With `by_step` and `ranked`
from [Fall back to another search](#fall-back-to-another-search):

```python
split_steps = LlmQueryRewriter(
    llm=FakeLlm(['{"queries": ["what is step 2", "how long should the dough rest"]}']),
    system_prompt='Split this into separate questions. Reply as {"queries": ["…"]}.',
    max_output_tokens=300,
    max_queries=4,
)
with Engine(
    validity=AlwaysValid(),
    indexes={"recipes": lookup_index},
    query_rewriters={"split": split_steps},
) as engine:
    each_part = fan_out(coalesce(by_step, ranked), query_decomposed_by="split")
    result = engine.prepare(each_part).execute(
        "what is step 2, and how long should the dough rest", where=Everything()
    )
for found in result.searches:
    print(found.query, found.statement == by_step, len(found.passages))
# what is step 2 True 1
# how long should the dough rest True 0
# how long should the dough rest False 3
```

A part runs one search when its first statement finds something, and more when it falls
back, so `result.searches` holds each part's searches together, in the split's order.
`search.query` says which part a search ran for. `coalesce(fan_out(…), …)` is refused: it
would fall back for every part at once.

## Keep answers safe

Two checks run on every search. No statement can skip them.

**Access: who may see this?** Pass it as `where`. It runs inside the index, so hidden chunks
never take a place in the results.

```python
def readable_by(groups: list[str]) -> Filter:
    return RecipeChunks.groups.any_of(groups)


result = prepared.execute("soup", where=readable_by(["everyone"]))
```

> **The engine can't tell whether your filter is right.** Build it in one place, and test it
> for each kind of user.

**Validity: should anyone see this now?** Use it for facts kept outside the index, such as
"this document was deleted". You give the engine a class that returns the ids to keep.

```python
from collections.abc import Sequence

from salemdex_retrieval import Chunk


class NotDeleted:
    """A validity check hiding chunks of deleted recipes."""

    def __init__(self, deleted: set[uuid.UUID]) -> None:
        self._deleted = deleted

    def valid_ids(self, chunks: Sequence[Chunk]) -> set[uuid.UUID]:
        return {
            chunk.id for chunk in chunks if chunk[RecipeChunks.recipe_id] not in self._deleted
        }


engine = Engine(validity=NotDeleted({soup}), indexes={"recipes": index})
```

It gets all the chunks in one call, so a single database query is enough. If it raises, the
search fails instead of showing something it shouldn't. With nothing to check, pass
`AlwaysValid()`.

**Give the rest of your app prepared statements, not the engine or the index.** A prepared
statement can only run one checked search, always with a filter.

## Models

### Hugging Face

```python
from salemdex_retrieval.embedders.huggingface import HuggingFaceDenseEmbedder
from salemdex_retrieval.rerankers.huggingface import HuggingFaceReranker

embedder = HuggingFaceDenseEmbedder(
    "BAAI/bge-m3",
    revision="…",  # a commit, so the model can't change under you
    device="auto",
    batch_size=16,
)
reranker = HuggingFaceReranker(
    "BAAI/bge-reranker-v2-m3", device="auto", batch_size=16, max_length=1024
)
```

- **`device="auto"`** uses a GPU if there is one, and the CPU if the model doesn't fit.
  `"cuda"` fails instead. Either way, a GPU that runs out of memory later, during a search,
  still raises an error: lower `batch_size`.
- **Text past `max_length` is cut without warning.**
- **Set `HF_HUB_OFFLINE=1` in production** so a missing model fails at startup instead of
  downloading.

For learned sparse models such as SPLADE, use `HuggingFaceSparseEmbedder` from the same
module, with `Sparse(modifier="none")`.

### BM25

`BM25Embedder()` needs no model. Pair it with `Sparse(modifier="idf")`. To tune it, measure
your own chunks:

```python
from salemdex_retrieval.embedders import measure_average_length

texts = [chunk.embedded_text for chunk in index.find(where=Everything())]
bm25 = BM25Embedder(average_length=measure_average_length(texts))
```

It splits text on spaces and punctuation, so it doesn't suit languages written without
spaces. Pass your own `tokenize` for those.

### LLMs

```python
from salemdex_retrieval.llms import LlmMessage
from salemdex_retrieval.llms.openai_compatible import OpenAICompatibleLlm

llm = OpenAICompatibleLlm(
    model="qwen3:4b-instruct",
    base_url="http://localhost:11434/v1",
    timeout_seconds=110.0,  # a little under the engine's rewrite_timeout_seconds (120)
)
```

```python
response = llm.generate(
    [LlmMessage(role="user", text="Say hello.")],
    system_prompt="Answer briefly.",
    max_output_tokens=100,
)
print(response.text, response.reached_output_limit, response.seconds)
```

To get data instead of text, say what you want as a dataclass:

```python
from dataclasses import dataclass


@dataclass(frozen=True, kw_only=True)
class Verdict:
    offensive: bool


response = llm.generate_structured(
    [LlmMessage(role="user", text="Have a nice day.")],
    output_type=Verdict,
    system_prompt='Say whether the text is offensive: {"offensive": true} or false.',
    max_output_tokens=50,
)
print(response.value.offensive, response.seconds)
```

Fields can be `str`, `int`, `bool`, a `Literal` of strings, another such dataclass, or a
`list[X]` or `tuple[X, ...]` of any of these. A reply that is cut off or doesn't fit raises
`LlmOutputError`, a kind of `LlmError`. Always show the JSON form in the prompt: Ollama, for
one, holds the model to your fields without telling it what they are.

Close the engine before the LLM: `llm.close()` comes last.

> **An LLM sees whatever you send it.** Keep it local if your documents are restricted.

### Your own

Any class with the right methods works, with nothing to inherit from. Only an LLM is
different: it inherits from `Llm`, which adds `generate` and `generate_structured`.

| To add | Write | Return |
|---|---|---|
| a dense embedder | `embed_queries(texts)` and `embed_passages(texts)` | a list of numbers per text |
| a sparse embedder | the same two methods | an id-to-weight mapping per text |
| a reranker | `score(query, texts)` | a number per text, higher is better |
| a rewriter | `rewrite(query)`, and a `max_queries` attribute | a list of texts, the best first |
| an LLM | `class MyLlm(Llm)` with `_generate(messages, …, output_schema)` | an `LlmResponse` |

```python
class ShoutingRewriter:
    max_queries = 1

    def rewrite(self, query: str) -> list[str]:
        return [query.upper()]
```

A rewriter that fails should raise `RewriteError`, and an LLM `LlmError`. The search then
goes on without it. Any other error stops the search.

## Measure quality

Write questions with known answers in a file, run two statements on them, and compare.
Each answer is a **quote** copied from the source.

### Write the questions

One question per line, in a JSON Lines file:

```jsonl
{"id": "q1", "question": "how long should the dough rest", "document": "bread", "key_points": ["rest for two hours"], "tags": ["timing"]}
{"id": "q2", "question": "how warm should the oven be", "document": "bread", "key_points": ["220°C", ["a hot oven", "very hot"]]}
{"id": "q3", "question": "how do I make sushi", "key_points": [], "note": "no recipe covers it"}
```

| Key | |
|---|---|
| `id`, `question` | required |
| `key_points` | required: everything the answer needs. Each is a quote, or a list of quotes any one of which will do. `[]` when the documents can't answer it |
| `document` | the document the quotes come from, by the name you give it below; required when there are key points |
| `tags` | optional: kinds of question, for per-tag scores |
| `note` | optional: for people; never read |

Any other key is an error, so a misspelt one can't slip by. Errors name the file and the
line. A quote must be the document's own words, as a chunk's text holds them.

### Run and score

```python
from salemdex_retrieval.evaluation.evaluator import Evaluator
from salemdex_retrieval.evaluation.files import load_questions
from salemdex_retrieval.evaluation.judges.quote import QuoteJudge

questions = load_questions(
    "data/questions.jsonl",
    documents={"bread": RecipeChunks.recipe_id.eq(bread)},  # each name → its chunks
)

engine = Engine(
    validity=AlwaysValid(),
    indexes={"recipes": index},
    rerankers={"cross_encoder": FakeReranker()},
)
dense = engine.prepare(search("recipes").retrieve(scan("dense", depth=20)).take())
reranked = engine.prepare(
    search("recipes").retrieve(scan("dense", depth=20)).rerank("cross_encoder").take()
)

evaluator = Evaluator.from_index(questions, index=index)
print(evaluator.quotes_not_found)  # fix these first: the quote is wrong, or got split

dense_run = evaluator.run_statement(dense)
reranked_run = evaluator.run_statement(reranked)
assessment = evaluator.judge_top_chunks(
    [dense_run, reranked_run], depth=10, judge=QuoteJudge()
)

card = evaluator.score(reranked_run, assessment=assessment)
print(card.hit_rate_at(5, graded_unit="chunk"))

comparison = evaluator.compare(reranked_run, baseline=dense_run, assessment=assessment)
print(comparison.questions_worsened_at(5, graded_unit="chunk"))
```

A run measures the statement as it is: a statement with `take(limit=5)` returns 5, and
scores at k above 5 count only those. Run statements with no limit, as here, to score at any
k; the scans' depths still bound them. `Take` only cuts, so the first 5 of an uncut run are
the 5 that `take(limit=5)` returns.

The `documents` names are yours: a file name, a title, anything people know a document by.
Map them to ids when you load, so the file survives a document being uploaded again. To
build questions in code instead, e.g. in tests, use `Question`, `KeyPoint` and `Quote`
from `evaluation.questions`.

| Ask | Use |
|---|---|
| How often is some evidence in the top 5? | `hit_rate_at(5, …)` |
| How near the top is it? | `mean_reciprocal_rank_at(5, …)` |
| Did we find *everything* the answer needs? | `complete_rate_at(5, …)` |
| Which questions found no evidence? | `questions_missed_at(5, …)` |
| How did one kind of question do? | `card.for_tag("timing")` |
| How much text does a reader get? | `mean_chunks_delivered_at(5)` |

- **Key points** are everything a full answer says: it needs all of them. **Quotes** are
  different places that say the same key point: any one will do.
- **Evidence, hits and complete:** a chunk is *evidence* when it holds a quote of some key
  point. A question is a *hit* when its top k hold evidence for at least one key point, and
  *complete* when they hold evidence for every one. A hit can be partial: it may find the
  rule but miss its exception. Read `complete_rate_at` when questions have several key
  points.
- **`graded_unit`** is `"chunk"` to grade the chunk that was ranked, or `"window"` to include
  the chunks around it.
- **No key points means no answer exists.** These questions don't count in the scores.
- **Small sets are noisy.** With 50 questions, one changing place means little.
- **Use `AlwaysValid()`** when measuring, so nothing is hidden.

## Test your app

The fakes are fast, need no downloads and always give the same result.

| Instead of | Use |
|---|---|
| a Qdrant server | `InMemoryIndex`, or `QdrantClient(":memory:")` |
| an embedder | `embedders.fake.FakeDenseEmbedder(size=256)` |
| a sparse embedder | `BM25Embedder()` |
| a reranker | `rerankers.fake.FakeReranker()` |
| an LLM | `llms.fake.FakeLlm(["first reply", "second reply"])` |

Run the same statement in tests as in production, so you test the one that matters.

## When something goes wrong

| Error | Usually means |
|---|---|
| `SchemaError` | the schema is declared wrongly |
| `SchemaMismatchError` | a chunk, filter or stored collection doesn't fit the schema |
| `StatementError` | steps are out of order, or name something the engine doesn't have |
| `ModelLoadError` | the model isn't there, isn't a model, or doesn't fit on the GPU |

All are in `salemdex_retrieval.errors`.

| What you see | Try |
|---|---|
| "vectors missing" when opening an index | give `embedders` one entry per vector |
| the collection won't open after a schema change | use a new collection name and index again |
| "does not match vector size" | make `Dense(size=…)` match the model |
| `TypeError` from a filter | use `.eq(…)`, not `==` |
| the index has no scan with that name | a scan is named after its vector or lookup |
| results got worse, with no error | check `failed_rewrites`, then whether the model changed |
| a search returns nothing | check the filter, then validity, then whether a rewrite failed |

**What it doesn't do yet:** say that nothing relevant was found (you always get the best it
has), time rewriters, or carry on when an embedder or reranker fails.

## Where to import from

| From | Import |
|---|---|
| `salemdex_retrieval` | `Schema`, `One`, `Many`, `Dense`, `Sparse`, `Chunk`, `Engine`, `search`, `scan`, `union`, `fan_out`, `coalesce`, `Rrf`, `Window`, `and_`, `or_`, `not_`, `Everything` |
| `.engine` | `AlwaysValid`, `Validity`, `Statement`, `PreparedStatement`, `ExecutionResult`, `SearchResult`, `Passage` |
| `.index` | `InMemoryIndex`, `Index` |
| `.index.qdrant` | `QdrantIndex` |
| `.embedders` | `BM25Embedder`, `DenseEmbedder`, `SparseEmbedder` |
| `.embedders.huggingface` | `HuggingFaceDenseEmbedder`, `HuggingFaceSparseEmbedder` |
| `.rerankers`, `.rerankers.huggingface` | `Reranker`, `HuggingFaceReranker` |
| `.rewriters` | `QueryRewriter`, `LlmQueryRewriter` |
| `.llms`, `.llms.openai_compatible` | `Llm`, `LlmMessage`, `OpenAICompatibleLlm` |
| `.filters`, `.errors` | `Filter`, `FilterParser`; every error |
| `.evaluation.…` | see [Measure quality](#measure-quality) |
