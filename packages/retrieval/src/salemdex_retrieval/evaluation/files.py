"""Question sets read from JSON Lines files, so people write questions as text, not code.

One question per line; blank lines are skipped:

    {"id": "q-01", "question": "Can staff work from home?", "document": "handbook",
     "key_points": ["staff may work from home"], "tags": ["lookup"]}
    {"id": "q-02", "question": "…", "document": "handbook",
     "key_points": ["the rule", ["its exception", "or the guide's wording of it"]]}
    {"id": "q-03", "question": "Who chairs the board?", "key_points": [],
     "note": "the handbook names the role, never the person"}

- `id`, `question`, `key_points`: required.
- `key_points`: every key point the answer needs, all of them. Each is a quote, or a list
  of quotes that are alternatives, any one of which will do. Empty when the documents
  can't answer the question.
- `document`: the name of the document the quotes come from, required when there are key
  points. The caller maps each name to the chunks it stands for, so a file names
  documents as people know them and survives the documents being uploaded again.
- `tags`: optional, a list of names.
- `note`: optional, for people reading the file; never read.

Any other key is refused, so a misspelt key fails instead of being dropped. Every error
names the file and the line.
"""

import json
from collections.abc import Iterator, Mapping
from pathlib import Path

from salemdex_retrieval.checks import to_stripped_str
from salemdex_retrieval.evaluation.questions import KeyPoint, Question, Quote
from salemdex_retrieval.filters import Filter, check_is_filter

_REQUIRED_KEYS = frozenset({"id", "question", "key_points"})
_OPTIONAL_KEYS = frozenset({"document", "tags", "note"})


def load_questions(
    path: str | Path, *, documents: Mapping[str, Filter]
) -> list[Question]:
    """Return the questions of a JSON Lines file, in file order.

    The questions are checked as they're read: each line's keys, the shape of its key
    points, its document's name, and the checks `Question`, `KeyPoint` and `Quote` make.
    The first error stops the load. Whether each quote is in the corpus is checked
    later, by the evaluator, which reads the chunks.

    Args:
        path: The file, UTF-8, with or without a byte order mark.
        documents: Each document name the file may use, mapped to the chunks it stands
            for, e.g. `{"handbook": Chunks.document_id.eq(handbook_id)}`; the `where` of
            every quote from that document.

    Returns:
        The questions, ids unique.

    Raises:
        OSError: The file can't be read.
        TypeError: A value of `documents` isn't a filter.
        ValueError: A line isn't a JSON object of the format above, names a document
            `documents` doesn't have, or reuses an id; the message names the line.

    Example:
        questions = load_questions(
            "data/questions.jsonl",
            documents={"handbook": Chunks.document_id.eq(handbook_id)},
        )
        evaluator = Evaluator.from_index(questions, index=index)
    """
    for name, where in documents.items():
        check_is_filter(where, owner=f"documents[{name!r}]")

    path = Path(path)
    questions: list[Question] = []
    first_line_of_id: dict[str, int] = {}
    for line_number, line in _numbered_lines(path):
        try:
            question = _parse_question(line, documents=documents)
        except (TypeError, ValueError) as error:
            raise ValueError(f"{path}, line {line_number}: {error}") from error

        first_line = first_line_of_id.setdefault(question.id, line_number)
        if first_line != line_number:
            raise ValueError(
                f"{path}, line {line_number}: the id {question.id!r} is already used "
                f"on line {first_line}"
            )
        questions.append(question)

    return questions


def _numbered_lines(path: Path) -> Iterator[tuple[int, str]]:
    """Yield each line of the file that holds text, with its number from 1."""
    # utf-8-sig drops the byte order mark some editors write, and reads plain UTF-8 too
    with path.open(encoding="utf-8-sig") as file:
        for line_number, line in enumerate(file, start=1):
            if line.strip():
                yield line_number, line


def _parse_question(line: str, *, documents: Mapping[str, Filter]) -> Question:
    """Return the question one line of the file holds.

    Raises:
        TypeError: A value has the wrong type, e.g. a number for the question's text.
        ValueError: The line isn't a JSON object of the format, or names an unknown
            document.
    """
    row = _parse_object(line)
    _check_keys(row)
    return Question(
        id=to_stripped_str(row["id"], name="id"),
        # Named as the file names it: `Question` calls it text
        text=to_stripped_str(row["question"], name="question"),
        tags=tuple(_parse_strings(row.get("tags", []), name="tags")),
        key_points=_parse_key_points(
            row["key_points"], document=row.get("document"), documents=documents
        ),
    )


def _parse_object(line: str) -> dict[str, object]:
    """Return the JSON object `line` holds.

    Raises:
        ValueError: The line isn't valid JSON.
        TypeError: It holds something other than an object.
    """
    try:
        value = json.loads(line)
    except json.JSONDecodeError as error:
        # The decoder's own message counts this line as line 1; the column is enough
        raise ValueError(
            f"not valid JSON: {error.msg} at column {error.colno}"
        ) from error
    if not isinstance(value, dict):
        raise TypeError(f"expected a JSON object, got {type(value).__name__}")
    return value


def _check_keys(row: Mapping[str, object]) -> None:
    """Check the row has every required key and no unknown one.

    Raises:
        ValueError: A required key is missing, or a key isn't one of the format's.
    """
    # Both in one message: a misspelt key is usually missing under its right name too
    problems: list[str] = []
    missing = _REQUIRED_KEYS - row.keys()
    if missing:
        problems.append(f"missing {', '.join(sorted(missing))}")
    unknown = row.keys() - _REQUIRED_KEYS - _OPTIONAL_KEYS
    if unknown:
        allowed = ", ".join(sorted(_REQUIRED_KEYS | _OPTIONAL_KEYS))
        problems.append(
            f"unknown key {', '.join(sorted(unknown))}; the keys are {allowed}"
        )

    if problems:
        raise ValueError("; ".join(problems))


def _parse_key_points(
    value: object, *, document: object, documents: Mapping[str, Filter]
) -> tuple[KeyPoint, ...]:
    """Return the key points, each quote placed in `document`'s chunks.

    Raises:
        TypeError: `key_points` isn't a list, or `document` isn't a `str`.
        ValueError: A key point isn't a quote or a list of quotes, there are key points
            but no document, or the document isn't in `documents`.
    """
    quotes_per_key_point = [
        _parse_quotes(item, position=position)
        for position, item in enumerate(_parse_list(value, name="key_points"))
    ]
    # A name is checked even with no key points, so a typo never waits for its first
    # quote to show
    where = None if document is None else _document_filter(document, documents)
    if not quotes_per_key_point:
        return ()
    if where is None:
        raise ValueError("document is missing: it's needed where there are key points")

    return tuple(
        KeyPoint(quotes=tuple(Quote(text=text, where=where) for text in quotes))
        for quotes in quotes_per_key_point
    )


def _parse_quotes(item: object, *, position: int) -> list[str]:
    """Return one key point's quotes: a quote alone, or a list of alternatives.

    Raises:
        TypeError: An alternative isn't a `str`.
        ValueError: The item is neither a quote nor a non-empty list.
    """
    match item:
        case str(quote):
            return [quote]
        case [_, *_]:
            return _parse_strings(item, name=f"key_points[{position}]")
        case _:
            raise ValueError(
                f"key point {position} is {item!r}; expected a quote, or a list of "
                "quotes any one of which will do"
            )


def _document_filter(document: object, documents: Mapping[str, Filter]) -> Filter:
    """Return the filter `documents` maps the document's name to.

    Raises:
        TypeError: The name isn't a `str`.
        ValueError: The name isn't in `documents`.
    """
    name = to_stripped_str(document, name="document")
    where = documents.get(name)
    if where is None:
        known = ", ".join(repr(known_name) for known_name in sorted(documents))
        raise ValueError(f"unknown document {name!r}; the documents are {known}")
    return where


def _parse_strings(value: object, *, name: str) -> list[str]:
    """Return `value`, checked to be a JSON list of texts, each stripped.

    Raises:
        TypeError: `value` isn't a list, or an item isn't a `str`.
        ValueError: An item is empty or only whitespace.
    """
    return [
        to_stripped_str(item, name=f"{name}[{position}]")
        for position, item in enumerate(_parse_list(value, name=name))
    ]


def _parse_list(value: object, *, name: str) -> list[object]:
    """Return `value`, checked to be a JSON list.

    Raises:
        TypeError: `value` isn't a list.
    """
    if not isinstance(value, list):
        raise TypeError(f"{name} is {value!r}; expected a list")
    return value
