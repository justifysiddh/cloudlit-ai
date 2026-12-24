import pytest

from src.text_chunker import chunk_text


def test_short_page_returns_one_chunk():
    pages = [{"page_number": 1, "text": "A short research paragraph."}]
    chunks = chunk_text(pages, chunk_size=100, overlap=10)
    assert len(chunks) == 1
    assert chunks[0]["text"] == "A short research paragraph."
    assert chunks[0]["page_number"] == 1
    assert chunks[0]["chunk_id"] == 0


def test_long_page_creates_overlapping_chunks():
    text = "one two three four five six seven eight nine ten"
    chunks = chunk_text([{"page_number": 2, "text": text}], chunk_size=20, overlap=5)
    assert len(chunks) > 1
    assert all(len(chunk["text"]) <= 20 for chunk in chunks)
    assert all(chunk["page_number"] == 2 for chunk in chunks)
    assert chunks[1]["start_char"] < chunks[0]["end_char"]


def test_chunks_do_not_mix_pages():
    pages = [
        {"page_number": 1, "text": "First page content."},
        {"page_number": 2, "text": "Second page content."},
    ]
    chunks = chunk_text(pages, chunk_size=100, overlap=10)
    assert [chunk["page_number"] for chunk in chunks] == [1, 2]


def test_empty_pages_are_skipped():
    pages = [
        {"page_number": 1, "text": "   "},
        {"page_number": 2, "text": "Useful content."},
    ]
    chunks = chunk_text(pages)
    assert len(chunks) == 1
    assert chunks[0]["page_number"] == 2


@pytest.mark.parametrize(
    ("chunk_size", "overlap"),
    [(0, 0), (-1, 0), (10, 10), (10, 11), (10, -1)],
)
def test_invalid_chunk_configuration_raises(chunk_size, overlap):
    with pytest.raises(ValueError):
        chunk_text(
            [{"page_number": 1, "text": "Some text"}],
            chunk_size=chunk_size,
            overlap=overlap,
        )


def test_missing_page_fields_raise():
    with pytest.raises(ValueError):
        chunk_text([{"text": "Missing page number"}])
