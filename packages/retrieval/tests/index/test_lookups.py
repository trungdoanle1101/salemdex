"""`checked_lookups`: the names a backend accepts for its lookups.

That each backend calls it, keeps a copy and refuses a vector's name is in
`test_contract.py`.
"""

import pytest

from salemdex_retrieval.filters import Filter
from salemdex_retrieval.index.protocol import checked_lookups
from salemdex_retrieval.schema import One, Schema
from salemdex_retrieval.vectors import Dense


class Rules(Schema):
    article = One(int)
    dense = Dense(size=2, distance="cosine")


def nothing(query: str) -> Filter | None:
    return None


def test_the_lookups_come_back_under_their_names() -> None:
    assert dict(checked_lookups({"reference": nothing}, schema=Rules)) == {
        "reference": nothing
    }


def test_the_lookups_come_back_read_only() -> None:
    lookups = checked_lookups({"reference": nothing}, schema=Rules)

    with pytest.raises(TypeError):
        lookups["other"] = nothing  # type: ignore[index]


@pytest.mark.parametrize("name", ["", "   "])
def test_a_name_without_text_is_refused(name: str) -> None:
    with pytest.raises(ValueError, match="lookup's name"):
        checked_lookups({name: nothing}, schema=Rules)


@pytest.mark.parametrize("name", [" reference", "reference\n"])
def test_a_name_with_whitespace_at_either_end_is_refused(name: str) -> None:
    with pytest.raises(ValueError, match="must be stripped"):
        checked_lookups({name: nothing}, schema=Rules)


def test_a_name_that_isnt_a_str_is_refused() -> None:
    with pytest.raises(TypeError, match="lookup's name"):
        checked_lookups({1: nothing}, schema=Rules)  # type: ignore[dict-item]


def test_a_vectors_name_is_refused_naming_the_schema() -> None:
    with pytest.raises(
        ValueError, match="'dense' is already a vector name in schema Rules"
    ):
        checked_lookups({"dense": nothing}, schema=Rules)
