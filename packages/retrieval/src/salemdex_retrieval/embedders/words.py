"""Splitting text into words."""

import re
import unicodedata


def split_words(text: str) -> list[str]:
    """Return the words of a text, in lower case.

    A word is a run of letters, digits or underscores. Accents are kept, so "lao" and
    "lão" are two words. In Vietnamese, each syllable is a word. It doesn't suit
    languages written without spaces, such as Chinese or Thai.

    Args:
        text: The text to split.

    Returns:
        The words in order, with repeats. Empty if there are none.

    Example:
        split_words("Điều 12: Nghỉ phép") == ["điều", "12", "nghỉ", "phép"]
    """
    # NFC first: a Vietnamese letter such as "ạ" can be one character or a letter
    # plus a combining mark, and both must hash alike
    return re.findall(r"\w+", unicodedata.normalize("NFC", text).casefold())
