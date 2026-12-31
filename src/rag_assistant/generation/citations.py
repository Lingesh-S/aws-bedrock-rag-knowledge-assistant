"""Checks that a quote given by the model really appears in the sources."""

import re

# Numbers keep their separators, so "$10" does not match inside "$10,000".
WORD = re.compile(r"\d+(?:[.,]\d+)*|[^\W\d_]+")
# PDF text glues footnote numbers to the word or year before them: "cards,23" or "2025.11".
FOOTNOTE = re.compile(
    r"(?<=[a-z])([.,;:)\"'”’]*)\d{1,3}(?=\s|$)|(?<=\b(?:19|20)\d\d)\.\d{1,3}(?=\s|$)"
)
MIN_WORDS = 3


def find_quote(quote: str, texts: list[str], preferred: int) -> int | None:
    """Index of the text that contains the quote, trying the preferred one first.

    Letter case, spacing, punctuation and footnote numbers may differ. Words and numbers may not.
    """
    wanted = _words(quote)
    if wanted.count(" ") < MIN_WORDS + 1:
        return None
    without_footnotes = _words(_drop_footnotes(quote))
    for i in sorted(range(len(texts)), key=lambda i: i != preferred):
        if wanted in _words(texts[i]) or without_footnotes in _words(_drop_footnotes(texts[i])):
            return i
    return None


def _drop_footnotes(text: str) -> str:
    return FOOTNOTE.sub(r"\1", text)


def _words(text: str) -> str:
    """Words joined by single spaces, with a space at each end so only whole words match."""
    return f" {' '.join(WORD.findall(text.lower()))} "
