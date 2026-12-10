import unicodedata

import pytest

from document_processor.logical.profiles.vn_regulation import VN_REGULATION
from kb_server.domain.chunks import KbChunks
from kb_server.search.references import ARTICLE_LEVEL, find_outline_reference


def articles(*numbers: str) -> object:
    return KbChunks.outline_numbers.any_of(f"dieu:{n}" for n in numbers)


@pytest.mark.parametrize(
    "query",
    [
        "Điều 15 quy định gì?",
        "điều 15 quy định gì?",
        "ĐIỀU 15 QUY ĐỊNH GÌ?",
        "Nội dung của Điều 15.",
        "theo Điều15 thì sao",
        "Điều 015 nói gì",
    ],
)
def test_a_question_naming_an_article_matches_that_article(query: str) -> None:
    assert find_outline_reference(query) == articles("15")


def test_a_question_with_decomposed_diacritics_matches_like_a_composed_one() -> None:
    query = unicodedata.normalize("NFD", "Điều 15 quy định gì?")

    assert find_outline_reference(query) == articles("15")


def test_a_question_naming_several_articles_matches_any_of_them() -> None:
    assert find_outline_reference("So sánh Điều 15 và Điều 16, rồi Điều 15") == (
        articles("15", "16")
    )


@pytest.mark.parametrize(
    "query",
    [
        "Nghỉ phép năm được bao nhiêu ngày?",
        "Điều kiện để được nghỉ phép là gì?",
        "Các điều khoản về lương",
        "Khoản 2 nói gì?",
        "Năm 2015 có gì thay đổi?",
        "",
    ],
)
def test_a_question_naming_no_article_gives_none(query: str) -> None:
    assert find_outline_reference(query) is None


def test_a_khoan_named_with_its_article_matches_the_whole_article() -> None:
    assert find_outline_reference("khoản 2 Điều 15") == articles("15")


def test_a_number_glued_to_a_word_before_dieu_isnt_read_as_an_article() -> None:
    assert find_outline_reference("xđiều 15") is None


def test_the_article_level_is_a_level_of_the_vn_regulation_profile() -> None:
    assert VN_REGULATION.levels is not None
    assert ARTICLE_LEVEL in {level.name for level in VN_REGULATION.levels}
