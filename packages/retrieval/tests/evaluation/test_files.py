import json
from pathlib import Path
from typing import Any

import pytest

from salemdex_retrieval.evaluation.files import load_questions
from salemdex_retrieval.evaluation.questions import KeyPoint, Question, Quote
from salemdex_retrieval.schema import One, Schema

# Invented text only: the real question sets are restricted and never appear in tests


class Notes(Schema):
    document = One(str, indexed=True)


IN_HANDBOOK = Notes.document.eq("handbook")
IN_GUIDE = Notes.document.eq("guide")
DOCUMENTS = {"handbook": IN_HANDBOOK, "guide": IN_GUIDE}


def row(**fields: Any) -> dict[str, Any]:
    """Return a valid line's object, with `fields` replacing or adding keys."""
    return {
        "id": "q-01",
        "question": "Can staff work from home?",
        "document": "handbook",
        "key_points": ["staff may work from home"],
    } | fields


def write_lines(folder: Path, *lines: dict[str, Any] | str) -> Path:
    """Return a file holding one line per item: objects as JSON, strings as they are."""
    path = folder / "questions.jsonl"
    path.write_text(
        "\n".join(
            line if isinstance(line, str) else json.dumps(line, ensure_ascii=False)
            for line in lines
        )
        + "\n",
        encoding="utf-8",
    )
    return path


def load_one(folder: Path, line: dict[str, Any] | str) -> Question:
    [question] = load_questions(write_lines(folder, line), documents=DOCUMENTS)
    return question


def load_error(folder: Path, *lines: dict[str, Any] | str) -> str:
    """Return the message of the error loading `lines` raises."""
    with pytest.raises(ValueError) as error:
        load_questions(write_lines(folder, *lines), documents=DOCUMENTS)
    return str(error.value)


# What a line becomes


def test_a_line_becomes_a_question_with_its_id_text_tags_and_key_points(
    tmp_path: Path,
) -> None:
    question = load_one(tmp_path, row(tags=["lookup"]))

    assert question == Question(
        id="q-01",
        text="Can staff work from home?",
        tags=("lookup",),
        key_points=(
            KeyPoint(
                quotes=(Quote(text="staff may work from home", where=IN_HANDBOOK),)
            ),
        ),
    )


def test_a_list_key_point_holds_alternative_quotes_and_a_string_one_quote(
    tmp_path: Path,
) -> None:
    question = load_one(
        tmp_path,
        row(key_points=["the rule", ["the exception", "the exception, reworded"]]),
    )

    assert [
        [quote.text for quote in point.quotes] for point in question.key_points
    ] == [
        ["the rule"],
        ["the exception", "the exception, reworded"],
    ]


def test_every_quote_sits_in_the_chunks_its_document_maps_to(tmp_path: Path) -> None:
    question = load_one(tmp_path, row(document="guide", key_points=["a", ["b", "c"]]))

    assert {quote.where for point in question.key_points for quote in point.quotes} == {
        IN_GUIDE
    }


def test_a_question_with_no_key_points_is_unanswerable_and_needs_no_document(
    tmp_path: Path,
) -> None:
    unanswerable = {"id": "q-01", "question": "Who chairs the board?", "key_points": []}

    question = load_one(tmp_path, unanswerable)

    assert not question.is_answerable


def test_tags_are_optional(tmp_path: Path) -> None:
    assert load_one(tmp_path, row()).tags == ()


def test_a_note_is_allowed_and_never_read(tmp_path: Path) -> None:
    noted = load_one(tmp_path, row(note="Điều 6 names what to log, not for how long"))

    assert noted == load_one(tmp_path, row())


def test_questions_keep_the_files_order_and_blank_lines_are_skipped(
    tmp_path: Path,
) -> None:
    path = write_lines(tmp_path, row(id="q-02"), "", "   ", row(id="q-01"))

    questions = load_questions(path, documents=DOCUMENTS)

    assert [question.id for question in questions] == ["q-02", "q-01"]


def test_an_empty_file_gives_no_questions(tmp_path: Path) -> None:
    path = tmp_path / "questions.jsonl"
    path.write_text("", encoding="utf-8")

    assert load_questions(path, documents=DOCUMENTS) == []


def test_a_byte_order_mark_is_read_past(tmp_path: Path) -> None:
    path = tmp_path / "questions.jsonl"
    path.write_text(json.dumps(row()) + "\n", encoding="utf-8-sig")

    [question] = load_questions(path, documents=DOCUMENTS)

    assert question.id == "q-01"


def test_the_path_may_be_a_string(tmp_path: Path) -> None:
    path = write_lines(tmp_path, row())

    assert len(load_questions(str(path), documents=DOCUMENTS)) == 1


# Errors name the file and the line


def test_a_line_that_isnt_json_is_refused_naming_its_line(tmp_path: Path) -> None:
    message = load_error(tmp_path, row(id="q-01"), '{"id": "q-02",')

    assert "questions.jsonl, line 2: not valid JSON" in message


@pytest.mark.parametrize("line", ['["q-01"]', '"q-01"', "3"])
def test_a_line_that_isnt_a_json_object_is_refused(tmp_path: Path, line: str) -> None:
    assert "line 1: expected a JSON object" in load_error(tmp_path, line)


@pytest.mark.parametrize("key", ["id", "question", "key_points"])
def test_a_line_missing_a_required_key_is_refused_naming_it(
    tmp_path: Path, key: str
) -> None:
    line = row()
    del line[key]

    assert f"line 1: missing {key}" in load_error(tmp_path, line)


def test_a_misspelt_key_is_refused_listing_the_keys_there_are(tmp_path: Path) -> None:
    message = load_error(tmp_path, row(tag=["lookup"]))

    assert "line 1: unknown key tag" in message
    assert "document, id, key_points, note, question, tags" in message


def test_a_misspelt_required_key_is_reported_as_missing_and_unknown_at_once(
    tmp_path: Path,
) -> None:
    line = row()
    line["key_point"] = line.pop("key_points")

    message = load_error(tmp_path, line)

    assert "line 1: missing key_points; unknown key key_point" in message


def test_an_unknown_document_is_refused_listing_the_documents_there_are(
    tmp_path: Path,
) -> None:
    message = load_error(tmp_path, row(document="handbok"))

    assert "line 1: unknown document 'handbok'" in message
    assert "'guide', 'handbook'" in message


def test_an_unknown_document_is_refused_even_without_key_points(
    tmp_path: Path,
) -> None:
    message = load_error(tmp_path, row(document="handbok", key_points=[]))

    assert "unknown document 'handbok'" in message


def test_key_points_without_a_document_are_refused(tmp_path: Path) -> None:
    line = row()
    del line["document"]

    assert "line 1: document is missing" in load_error(tmp_path, line)


def test_key_points_given_as_one_string_are_refused_not_split_into_letters(
    tmp_path: Path,
) -> None:
    message = load_error(tmp_path, row(key_points="staff may work from home"))

    assert (
        "line 1: key_points is 'staff may work from home'; expected a list" in message
    )


@pytest.mark.parametrize("item", [[], 3, {"quote": "staff may work from home"}])
def test_a_key_point_that_isnt_a_quote_or_a_list_of_quotes_is_refused(
    tmp_path: Path, item: object
) -> None:
    message = load_error(tmp_path, row(key_points=["the rule", item]))

    assert "line 1: key point 1 is" in message


def test_an_alternative_that_isnt_text_is_refused_naming_its_place(
    tmp_path: Path,
) -> None:
    message = load_error(tmp_path, row(key_points=[["the rule", 3]]))

    assert "line 1: key_points[0][1] is 3; expected a str" in message


@pytest.mark.parametrize("key", ["id", "question"])
def test_a_number_for_a_text_is_refused_naming_its_key(
    tmp_path: Path, key: str
) -> None:
    assert f"line 1: {key} is 7; expected a str" in load_error(
        tmp_path, row(**{key: 7})
    )


def test_a_tag_that_isnt_text_is_refused_naming_its_place(tmp_path: Path) -> None:
    assert "line 1: tags[1] is 7" in load_error(tmp_path, row(tags=["lookup", 7]))


def test_the_questions_own_checks_are_reported_with_their_line(tmp_path: Path) -> None:
    message = load_error(tmp_path, row(id="q-01"), row(id="q-02", tags=["a", "a"]))

    assert "line 2: duplicate tag 'a'" in message


def test_an_id_used_twice_is_refused_naming_both_lines(tmp_path: Path) -> None:
    message = load_error(tmp_path, row(id="q-01"), row(id="q-02"), row(id=" q-01 "))

    assert "line 3: the id 'q-01' is already used on line 1" in message


def test_a_document_mapped_to_something_other_than_a_filter_is_refused(
    tmp_path: Path,
) -> None:
    path = write_lines(tmp_path, row())

    with pytest.raises(TypeError, match=r"documents\['handbook'\]"):
        load_questions(path, documents={"handbook": "handbook"})  # type: ignore[dict-item]
