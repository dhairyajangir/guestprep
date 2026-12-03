from guestprep.chunk import chunk_sections, split_text
from guestprep.model import Section


def test_split_keeps_every_character_without_spaces():
    parts = split_text("x" * 2500, 1000)
    assert "".join(parts) == "x" * 2500
    assert [len(part) for part in parts] == [1000, 1000, 500]


def test_split_prefers_a_space_and_does_not_drop_it():
    text = "hello world"
    assert "".join(split_text(text, 8)) == text


def test_chunks_cover_the_book_exactly_and_stay_under_the_limit():
    sections = [
        Section("1", "a" * 1000, "page"),
        Section("2", "b" * 5000, "page"),
        Section("3", "   \n", "page"),
        Section("4", "c" * 100, "page"),
    ]
    chunks = chunk_sections(sections, max_chars=800)
    assert chunks
    assert all(sum(len(piece) for _ref, piece in chunk.parts) <= 800 for chunk in chunks)
    flat = "".join(piece for chunk in chunks for _ref, piece in chunk.parts)
    assert flat == "a" * 1000 + "b" * 5000 + "c" * 100
    assert all(chunk.refs for chunk in chunks)


def test_a_short_book_is_not_truncated_to_the_first_chunk():
    sections = [Section(str(i), f"page {i} " + ("word " * 30), "page") for i in range(1, 11)]
    chunks = chunk_sections(sections, max_chars=200)
    covered = "".join(piece for chunk in chunks for _ref, piece in chunk.parts)
    expected = "".join(section.text.strip() for section in sections)
    assert covered == expected
    assert len(chunks) > 1
