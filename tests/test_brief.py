import asyncio

import pymupdf
import pytest

from guestprep.errors import GuestPrepError, IncompleteBrief
from guestprep.model import Section
from guestprep.pipeline import _assemble, build_brief
from guestprep.verify import number_appears, span_on_page
from guestprep.web import _read_capped

PAGE = (
    "The thesis of this book is that data combined with practical methods "
    "can answer questions and guide decisions under uncertainty."
)
LIMIT = "We cannot generalize beyond these clinics in the national sample at all."
BODY = PAGE + " The trial enrolled 1,240 adults. The mean was 38.6 weeks. The share was 29.1 percent."


def _questions():
    return [{"text": f"Question {n} for a listener?", "ref": "4"} for n in range(5)]


def _numbers():
    return [
        {"value": "1,240", "point": "adults enrolled", "ref": "4"},
        {"value": "38.6", "point": "weeks of follow-up", "ref": "4"},
        {"value": "29.1", "point": "percent still enrolled", "ref": "4"},
    ]


def _sections():
    return [
        Section("4", BODY, "page"),
        Section("9", LIMIT, "page"),
    ]


def _draft(claim: str, ref: str = "4") -> dict:
    return {
        "title": "Study",
        "main_claim": {"text": claim, "refs": [ref]},
        "numbers": _numbers(),
        "limits": [{"text": LIMIT, "ref": "9"}],
        "questions": _questions(),
    }


def test_paraphrased_claim_cited_to_a_real_page_is_rejected():
    assert span_on_page(PAGE, PAGE)
    paraphrase = "Exploratory statistics mostly helps curious people make rough guesses about ordinary life."
    assert not span_on_page(PAGE, paraphrase)
    with pytest.raises(IncompleteBrief, match="main claim"):
        _assemble(
            _draft(paraphrase),
            _sections(),
            source_name="study.pdf",
            doc_title="Study",
            kind="PDF",
            unit_count=2,
            chunk_count=1,
            stub=True,
        )


def test_sourced_claim_limit_and_numbers_render():
    brief = _assemble(
        _draft(PAGE),
        _sections(),
        source_name="study.pdf",
        doc_title="Study",
        kind="PDF",
        unit_count=2,
        chunk_count=1,
        stub=True,
    )
    assert brief.claim_cites == ["p. 4"]
    assert len(brief.numbers) == 3
    assert brief.limits[0].cite == "p. 9"
    assert len(brief.questions) == 5
    assert number_appears(BODY, "1,240")


def _on_page(claim: str) -> dict:
    draft = _draft(claim, ref="1")
    for item in draft["numbers"]:
        item["ref"] = "1"
    draft["limits"] = [{"text": LIMIT, "ref": "1"}]
    return draft


def test_short_brief_is_retried_once_and_names_the_gap(tmp_path, monkeypatch):
    path = tmp_path / "study.pdf"
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_textbox(pymupdf.Rect(72, 72, 540, 720), BODY + "\n" + LIMIT)
    doc.save(path)
    doc.close()
    monkeypatch.setenv("GUESTPREP_STUB", "1")
    calls: list[str | None] = []

    def fake(notes, source_name, feedback=None, **kwargs):
        calls.append(feedback)
        if len(calls) == 1:
            return _on_page(
                "Exploratory statistics mostly helps curious people make rough guesses about ordinary life."
            )
        return _on_page(PAGE)

    monkeypatch.setattr("guestprep.pipeline.reduce_notes", fake)
    brief = build_brief(path)
    assert len(calls) == 2
    assert calls[0] is None
    assert "main claim" in (calls[1] or "")
    assert brief.claim_cites == ["p. 1"]


def test_second_short_brief_fails_instead_of_rendering(tmp_path, monkeypatch):
    path = tmp_path / "study.pdf"
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_textbox(pymupdf.Rect(72, 72, 540, 720), BODY)
    doc.save(path)
    doc.close()
    monkeypatch.setenv("GUESTPREP_STUB", "1")

    def fake(notes, source_name, feedback=None, **kwargs):
        return _draft("Exploratory statistics mostly helps curious people make rough guesses about ordinary life.", ref="1")

    monkeypatch.setattr("guestprep.pipeline.reduce_notes", fake)
    with pytest.raises(GuestPrepError, match="still incomplete"):
        build_brief(path)


class _Chunked:
    def __init__(self, data: bytes):
        self._data = data
        self._at = 0
        self.sizes: list[int] = []

    async def read(self, size: int = -1) -> bytes:
        self.sizes.append(size)
        if size is None or size < 0:
            raise AssertionError("read was called without a size")
        part = self._data[self._at : self._at + size]
        self._at += len(part)
        return part


def test_upload_limit_is_enforced_while_reading():
    upload = _Chunked(b"x" * 50)
    with pytest.raises(GuestPrepError, match="80 MB"):
        asyncio.run(_read_capped(upload, 30, chunk=16))
    assert upload.sizes == [16, 16]
    assert upload._at == 32
    assert upload._at < len(upload._data)

    whole = _Chunked(b"pdf-bytes")
    assert asyncio.run(_read_capped(whole, 80, chunk=4)) == b"pdf-bytes"
