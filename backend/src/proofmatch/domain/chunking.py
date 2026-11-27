"""Split a document into chunks that point back at exact text.

A document is a sequence of paragraphs separated by blank lines. A paragraph that looks like a
heading starts a new section; the paragraphs after it are grouped into chunks of at most
``max_chars`` characters. Every chunk records where its text sits in the document, so a quote
taken from a chunk can be checked against the document it came from.
"""

import re
from dataclasses import dataclass
from typing import Final

__all__ = ["Chunk", "chunk_document"]

#: A heading is a one-line paragraph at most this long.
_MAX_HEADING_CHARS: Final = 80
#: A line ending like this is a sentence or a label, not a heading.
_NOT_HEADING_ENDINGS: Final = (
    ".",
    "!",
    "?",
    ":",
    '"',
    "'",
    "\N{RIGHT DOUBLE QUOTATION MARK}",
    "\N{RIGHT SINGLE QUOTATION MARK}",
)
#: One paragraph: a first line, then any further lines that are not blank.
_PARAGRAPH: Final = re.compile(r"\S[^\n]*(?:\n[ \t\r]*\S[^\n]*)*")


@dataclass(frozen=True, slots=True)
class Chunk:
    """A passage of a document.

    ``content`` is exactly ``body[char_start:char_end]``. The ``heading`` of the section the
    passage sits in is not part of ``content``; it is empty before the first heading.
    """

    ordinal: int
    heading: str
    content: str
    char_start: int
    char_end: int


def _paragraphs(body: str) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    for match in _PARAGRAPH.finditer(body):
        start = match.start()
        spans.append((start, start + len(match.group().rstrip())))
    return spans


def _looks_like_heading(text: str) -> bool:
    return (
        len(text) <= _MAX_HEADING_CHARS
        and "\n" not in text
        and not text.endswith(_NOT_HEADING_ENDINGS)
    )


def chunk_document(body: str, *, max_chars: int = 700) -> list[Chunk]:
    """Split ``body`` by heading, then by paragraph.

    A chunk holds consecutive paragraphs of one section while they fit in ``max_chars``, counted
    from the first character of the first paragraph to the last of the last. A paragraph longer
    than that is a chunk of its own and is never cut. A heading line with nothing after it, or
    right after another heading, is ordinary text. Every chunk of a section carries its heading.
    Offsets are indices into ``body`` as a Python string.
    """
    if max_chars < 1:
        raise ValueError("max_chars must be at least 1")
    paragraphs = _paragraphs(body)
    chunks: list[Chunk] = []
    heading = ""
    group: tuple[int, int] | None = None
    heading_is_fresh = False

    def flush() -> None:
        nonlocal group
        if group is not None:
            start, end = group
            chunks.append(Chunk(len(chunks), heading, body[start:end], start, end))
            group = None

    for index, (start, end) in enumerate(paragraphs):
        text = body[start:end]
        has_next = index + 1 < len(paragraphs)
        if has_next and not heading_is_fresh and _looks_like_heading(text):
            flush()
            heading = text
            heading_is_fresh = True
            continue
        heading_is_fresh = False
        if end - start > max_chars:
            flush()
            group = (start, end)
            flush()
        elif group is not None and end - group[0] <= max_chars:
            group = (group[0], end)
        else:
            flush()
            group = (start, end)
    flush()
    return chunks
