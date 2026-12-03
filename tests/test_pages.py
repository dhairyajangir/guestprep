import pymupdf
from ebooklib import epub

from guestprep.chunk import chunk_sections, text_by_ref
from guestprep.extract import extract_epub, extract_pdf
from guestprep.model import Section
from guestprep.pipeline import build_brief
from guestprep.verify import number_appears


def test_chunk_refs_follow_the_page_the_text_came_from():
    sections = [
        Section("12", "Alpha enrolled 1,240 adults in the trial.", "page"),
        Section("13", "Beta cannot generalize beyond these clinics.", "page"),
    ]
    chunks = chunk_sections(sections, max_chars=40)
    recovered = text_by_ref(chunks)
    assert recovered["12"] == sections[0].text
    assert recovered["13"] == sections[1].text
    for chunk in chunks:
        for ref, piece in chunk.parts:
            assert ref in chunk.refs
            if "1,240" in piece:
                assert ref == "12"
            if "generalize" in piece:
                assert ref == "13"
    assert number_appears(recovered["12"], "1,240")
    assert not number_appears(recovered["13"], "1,240")


def test_pdf_pages_map_back_to_the_file_page(tmp_path):
    path = tmp_path / "book.pdf"
    doc = pymupdf.open()
    for sentence in (
        "Alpha enrolled 1,240 adults.",
        "We cannot generalize beyond these clinics.",
    ):
        page = doc.new_page()
        page.insert_text((72, 72), sentence)
    doc.save(path)
    doc.close()

    sections, _title, kind = extract_pdf(path)
    assert kind == "PDF"
    assert [section.ref for section in sections] == ["1", "2"]
    assert "1,240" in sections[0].text
    assert "1,240" not in sections[1].text

    chunks = chunk_sections(sections, max_chars=10_000)
    recovered = text_by_ref(chunks)
    assert "1,240" in recovered["1"]
    assert number_appears(recovered["1"], "1,240")
    assert not number_appears(recovered["2"], "1,240")


def test_epub_chapters_keep_their_section_ref(tmp_path):
    path = tmp_path / "book.epub"
    book = epub.EpubBook()
    book.set_identifier("guestprep-test")
    book.set_title("Sample Book")
    book.set_language("en")
    methods = epub.EpubHtml(title="Methods", file_name="methods.xhtml", lang="en")
    methods.content = (
        "<html><body><h1>Methods</h1>"
        "<p>The sample was 1,240 adults in clinics.</p></body></html>"
    )
    limits = epub.EpubHtml(title="Limits", file_name="limits.xhtml", lang="en")
    limits.content = (
        "<html><body><h1>Limits</h1>"
        "<p>We cannot generalize beyond these clinics at all.</p></body></html>"
    )
    book.add_item(methods)
    book.add_item(limits)
    book.toc = (methods, limits)
    book.add_item(epub.EpubNcx())
    book.add_item(epub.EpubNav())
    book.spine = ["nav", methods, limits]
    epub.write_epub(str(path), book)

    sections, title, kind = extract_epub(path)
    assert kind == "EPUB"
    assert title == "Sample Book"
    by_ref = {section.ref: section.text for section in sections}
    assert "1,240" in by_ref["Methods"]
    assert "generalize" in by_ref["Limits"]
    assert "1,240" not in by_ref["Limits"]


def test_stub_brief_cites_the_pdf_page_that_holds_the_number(tmp_path, monkeypatch):
    monkeypatch.setenv("GUESTPREP_STUB", "1")
    path = tmp_path / "study.pdf"
    doc = pymupdf.open()
    pages = [
        "The central result of this long opening chapter is that the program changed incomes for the families in the study.",
        "The trial enrolled 1,240 adults across six cities in the national sample.",
        "The mean length of follow-up was 38.6 weeks for the births recorded in this sample.",
        "The biased class mean was 29.1 students after the survey counted every enrolled person.",
        "We cannot generalize beyond these clinics, and that limit sits in the middle of the report.",
    ]
    for sentence in pages:
        page = doc.new_page()
        page.insert_textbox(pymupdf.Rect(72, 72, 540, 720), sentence)
    doc.save(path)
    doc.close()

    brief = build_brief(path)
    assert brief.stub
    assert brief.chunk_count >= 1
    assert any(item.value == "1,240" and item.cite == "p. 2" and item.ok for item in brief.numbers)
    assert all(item.cite != "p. 3" or item.value != "1,240" for item in brief.numbers)
    assert any("generalize" in item.text for item in brief.limits)
