"""Reading the outline references a question names ("Điều 15"), for the lookup scan.

A dense vector barely encodes a number: to the embedder, "Điều 15" and "Điều 51" ask
the same thing, so a question naming an article often misses it. The lookup scan
finds the chunks an article holds by `KbChunks.outline_numbers` instead, and the
dense scan carries the questions that name none.
"""

import re
import unicodedata

from kb_server.domain.chunks import KbChunks
from salemdex_retrieval.filters import Filter

# The `vn_regulation` level an article is; outline_numbers holds "<level>:<number>"
ARTICLE_LEVEL = "dieu"

# "Điều" followed by digits: "điều kiện" has no number after it, so it never matches
_ARTICLE = re.compile(r"(?<!\w)điều\s*([0-9]+)(?![0-9])", re.IGNORECASE)


def find_outline_reference(query: str) -> Filter | None:
    """Return a filter matching the chunks of the articles the query names, or None.

    Only articles are read. A chunk's `outline_numbers` holds its path, and an article
    is always on it, because the chunker never groups two articles in one chunk. A
    khoản isn't: a chunk holding khoản 1 to 3 together sits under the article
    alone, so a filter on khoản 2 would miss the chunk that holds it.

    Args:
        query: The question as asked.

    Returns:
        A filter matching chunks under any article the query names ("Điều 15 và
        Điều 16" matches both), or None when it names none.

    Example:
        >>> find_outline_reference("Điều 15 quy định gì?")
        ... # KbChunks.outline_numbers.any_of(["dieu:15"])
    """
    # The same text can arrive with its diacritics composed or decomposed
    normalized = unicodedata.normalize("NFC", query)
    numbers = {str(int(match)) for match in _ARTICLE.findall(normalized)}
    if not numbers:
        return None
    return KbChunks.outline_numbers.any_of(
        f"{ARTICLE_LEVEL}:{number}" for number in sorted(numbers)
    )
