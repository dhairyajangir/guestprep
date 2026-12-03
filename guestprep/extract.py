"""Pull text per PDF page or per EPUB chapter. Nothing is summarized here."""

from pathlib import Path

import pymupdf
from bs4 import BeautifulSoup
from ebooklib import ITEM_DOCUMENT, epub

from guestprep.errors import GuestPrepError, NoTextError
from guestprep.model import Section


def extract_document(path: Path) -> tuple[list[Section], str | None, str]:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return extract_pdf(path)
    if suffix == ".epub":
        return extract_epub(path)
    raise GuestPrepError("Upload a PDF or an EPUB.")


def extract_pdf(path: Path) -> tuple[list[Section], str | None, str]:
    try:
        doc = pymupdf.open(path)
    except Exception as exc:
        raise GuestPrepError("This PDF could not be opened.") from exc
    if doc.needs_pass:
        raise GuestPrepError("This PDF is password-protected.")
    sections: list[Section] = []
    for index, page in enumerate(doc, start=1):
        text = page.get_text("text") or ""
        sections.append(Section(ref=str(index), kind="page", text=text))
    title = ""
    meta = doc.metadata or {}
    if meta.get("title"):
        title = str(meta["title"]).strip()
    doc.close()
    _require_text(sections)
    return sections, title or None, "PDF"


def extract_epub(path: Path) -> tuple[list[Section], str | None, str]:
    try:
        book = epub.read_epub(str(path), options={"ignore_ncx": True})
    except Exception as exc:
        raise GuestPrepError("This EPUB could not be opened.") from exc
    title = ""
    raw_title = book.get_metadata("DC", "title")
    if raw_title:
        title = str(raw_title[0][0]).strip()
    seen: dict[str, int] = {}
    sections: list[Section] = []
    for item in book.get_items_of_type(ITEM_DOCUMENT):
        soup = BeautifulSoup(item.get_content() or b"", "html.parser")
        for tag in soup(["script", "style"]):
            tag.decompose()
        heading = soup.find(["h1", "h2", "h3"])
        if heading:
            ref = " ".join(heading.get_text(" ", strip=True).split())
        else:
            ref = ""
        ref = ref[:140] or _item_name(item)
        ref = _unique_ref(ref, seen)
        text = soup.get_text("\n", strip=True)
        sections.append(Section(ref=ref, kind="section", text=text))
    _require_text(sections)
    return sections, title or None, "EPUB"


def _item_name(item) -> str:
    name = ""
    getter = getattr(item, "get_name", None)
    if callable(getter):
        name = str(getter() or "")
    return name or "section"


def _unique_ref(ref: str, seen: dict[str, int]) -> str:
    seen[ref] = seen.get(ref, 0) + 1
    count = seen[ref]
    if count == 1:
        return ref
    return f"{ref} ({count})"


def _require_text(sections: list[Section]) -> None:
    if not any(section.text.strip() for section in sections):
        raise NoTextError(
            "No extractable text. GuestPrep reads text in the file, not scanned pages."
        )
