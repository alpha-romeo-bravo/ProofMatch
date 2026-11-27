"""Splitting a document into chunks that point back at exact text."""

import itertools

import pytest

from proofmatch.domain.chunking import Chunk, chunk_document
from proofmatch.seed.generator import generate_catalog

_DOCUMENTS = [
    (product.rules.product_key, document.kind, document.body)
    for product in generate_catalog().products
    for document in product.documents
]


def _assert_exact(body: str, chunks: list[Chunk]) -> None:
    for chunk in chunks:
        assert body[chunk.char_start : chunk.char_end] == chunk.content


@pytest.mark.parametrize(("key", "kind", "body"), _DOCUMENTS)
def test_offsets_round_trip_for_every_seeded_document(key: str, kind: str, body: str) -> None:
    chunks = chunk_document(body)
    assert chunks, f"{key} {kind} produced no chunks"
    _assert_exact(body, chunks)


def test_seeded_documents_are_covered_in_order_without_overlap() -> None:
    for _key, _kind, body in _DOCUMENTS:
        chunks = chunk_document(body)
        assert [c.ordinal for c in chunks] == list(range(len(chunks)))
        assert chunks[0].char_start == 0
        assert chunks[-1].char_end == len(body)
        for before, after in itertools.pairwise(chunks):
            assert before.char_end <= after.char_start
            # Only blank lines may sit between two chunks.
            assert body[before.char_end : after.char_start].strip() == ""


def test_empty_and_blank_bodies_give_no_chunks() -> None:
    assert chunk_document("") == []
    assert chunk_document("\n\n  \n") == []


def test_short_body_is_one_chunk_without_heading() -> None:
    body = "A single paragraph about fees."
    assert chunk_document(body) == [Chunk(0, "", body, 0, len(body))]


def test_a_heading_line_starts_a_chunk() -> None:
    body = "Fees\n\nThere is a fee.\n\nPrepayment\n\nThere is no penalty."
    chunks = chunk_document(body)
    assert [(c.heading, c.content) for c in chunks] == [
        ("Fees", "There is a fee."),
        ("Prepayment", "There is no penalty."),
    ]
    _assert_exact(body, chunks)


def test_text_before_the_first_heading_has_an_empty_heading() -> None:
    body = "Intro text here.\n\nFees\n\nThere is a fee."
    chunks = chunk_document(body)
    assert [c.heading for c in chunks] == ["", "Fees"]
    assert chunks[0].content == "Intro text here."


def test_paragraphs_are_joined_up_to_the_limit() -> None:
    body = "First paragraph.\n\nSecond paragraph.\n\nThird paragraph."
    chunks = chunk_document(body, max_chars=40)
    assert [c.content for c in chunks] == [
        "First paragraph.\n\nSecond paragraph.",
        "Third paragraph.",
    ]
    _assert_exact(body, chunks)


def test_no_chunk_exceeds_the_limit_unless_one_paragraph_does() -> None:
    for limit in (120, 300, 700):
        for _key, _kind, body in _DOCUMENTS:
            for chunk in chunk_document(body, max_chars=limit):
                paragraphs = chunk.content.split("\n\n")
                assert len(chunk.content) <= limit or len(paragraphs) == 1


def test_a_long_paragraph_is_its_own_chunk() -> None:
    long = "word " * 40
    long = long.strip() + "."
    body = f"Short one.\n\n{long}\n\nShort two."
    chunks = chunk_document(body, max_chars=50)
    assert [c.content for c in chunks] == ["Short one.", long, "Short two."]
    _assert_exact(body, chunks)


def test_a_section_heading_is_kept_on_each_of_its_chunks() -> None:
    body = "Fees\n\nOne fee.\n\nTwo fees.\n\nThree fees."
    chunks = chunk_document(body, max_chars=12)
    assert [c.heading for c in chunks] == ["Fees", "Fees", "Fees"]
    assert [c.content for c in chunks] == ["One fee.", "Two fees.", "Three fees."]


@pytest.mark.parametrize(
    "line",
    [
        "This line ends with a period.",
        "Is this a question?",
        "What an offer!",
        "Terms and conditions:",
        "x" * 81,
        'From the brochure: "Rates from 0.99% a year."',
        "Two\nlines",
    ],
)
def test_these_lines_are_not_headings(line: str) -> None:
    body = f"{line}\n\nFollowing text."
    chunks = chunk_document(body, max_chars=700)
    assert [c.heading for c in chunks] == [""]
    assert chunks[0].content == body


def test_a_heading_without_text_after_it_stays_content() -> None:
    body = "Some text.\n\nLast line without period"
    chunks = chunk_document(body, max_chars=15)
    assert [(c.heading, c.content) for c in chunks] == [
        ("", "Some text."),
        ("", "Last line without period"),
    ]


def test_a_heading_right_after_a_heading_is_content() -> None:
    body = "Fees\n\nLate fees\n\nA late fee applies."
    chunks = chunk_document(body)
    assert [(c.heading, c.content) for c in chunks] == [
        ("Fees", "Late fees\n\nA late fee applies.")
    ]
    _assert_exact(body, chunks)


def test_offsets_count_code_points_and_handle_crlf_and_extra_blank_lines() -> None:
    body = "  Intro é中.\r\n\r\n\r\n\nFees\n   \nCost \U0001f600 here.  \n\n\n"
    chunks = chunk_document(body, max_chars=20)
    _assert_exact(body, chunks)
    assert all(c.content == c.content.strip() for c in chunks)
    assert [c.heading for c in chunks] == ["", "Fees"]
