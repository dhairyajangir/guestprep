"""Extract, chunk, map, reduce, then drop any number that is not on its page."""

import re
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from guestprep.chunk import chunk_sections, text_by_ref
from guestprep.extract import extract_document
from guestprep.llm import map_all, reduce_notes
from guestprep.model import Brief, Note, NumberItem, Section
from guestprep.settings import use_stub
from guestprep.verify import number_appears

_IST = ZoneInfo("Asia/Kolkata")


def build_brief(path: str | Path, source_name: str | None = None) -> Brief:
    path = Path(path)
    name = source_name or path.name
    sections, doc_title, kind = extract_document(path)
    if not doc_title:
        doc_title = _infer_title(sections)
    unit_count = len(sections)
    usable = []
    for section in sections:
        text = section.text.strip()
        if text:
            usable.append(Section(ref=section.ref, kind=section.kind, text=text))
    chunks = chunk_sections(usable)
    recovered = text_by_ref(chunks)
    original = {section.ref: section.text for section in usable}
    if recovered != original:
        raise RuntimeError("Chunking dropped or changed text. Refusing to continue.")
    notes = map_all(chunks)
    for note, chunk in zip(notes, chunks):
        note["index"] = chunk.index
        note["refs"] = chunk.refs
    draft = reduce_notes(notes, name)
    return _assemble(
        draft,
        usable,
        source_name=name,
        doc_title=doc_title,
        kind=kind,
        unit_count=unit_count,
        chunk_count=len(chunks),
        stub=use_stub(),
    )


def _assemble(
    draft: dict,
    sections: list[Section],
    *,
    source_name: str,
    doc_title: str | None,
    kind: str,
    unit_count: int,
    chunk_count: int,
    stub: bool,
) -> Brief:
    by_ref = {section.ref: section.text for section in sections}
    known = set(by_ref)
    draft_title = _clean(draft.get("title"))
    filename_title = _stem(source_name)
    if draft_title and draft_title.lower() != filename_title.lower():
        title = draft_title
    else:
        title = _clean(doc_title) or filename_title
    claim_text, claim_refs = _parse_claim(draft)
    claim_cites = _cites(claim_refs, known, kind)
    if not claim_cites:
        found = _find_ref(claim_text, sections)
        if found:
            claim_cites = [_label(found, kind)]

    numbers, flagged = _check_numbers(draft.get("numbers") or [], by_ref, kind)
    limits = _notes(draft.get("limits") or [], known, sections, kind, limit=4)
    questions = _questions(draft.get("questions") or [], known, sections, kind, claim_cites)

    characters = sum(len(section.text) for section in sections)
    unit_label = "PDF pages" if kind == "PDF" else "sections"
    return Brief(
        title=title,
        source_name=source_name,
        source_kind=kind,
        stub=stub,
        unit_count=unit_count,
        unit_label=unit_label,
        text_units=len(sections),
        chunk_count=chunk_count,
        characters=characters,
        main_claim=_clip(claim_text, 500) or "No main claim was extracted.",
        claim_cites=claim_cites,
        numbers=numbers[:5],
        flagged=flagged[:5],
        limits=limits,
        questions=questions[:5],
        generated=datetime.now(_IST).strftime("%d %b %Y, %H:%M IST"),
    )


def _check_numbers(items, by_ref: dict[str, str], kind: str) -> tuple[list[NumberItem], list[NumberItem]]:
    known = set(by_ref)
    kept: list[NumberItem] = []
    flagged: list[NumberItem] = []
    seen: set[tuple[str, str]] = set()
    for item in items:
        if not isinstance(item, dict):
            continue
        value = _clean(item.get("value") or item.get("figure") or item.get("number"))
        point = _clean(item.get("point") or item.get("text"))
        if not value:
            continue
        raw_ref = item.get("ref") or ""
        ref = _resolve_ref(raw_ref, known)
        key = (value, ref or str(raw_ref))
        if key in seen:
            continue
        seen.add(key)
        cite = _label(ref, kind) if ref else _clean(raw_ref) or "no page"
        if ref is None:
            flagged.append(
                NumberItem(value, _clip(point, 160), str(raw_ref), cite, False, "citation does not match a page")
            )
            continue
        if number_appears(by_ref[ref], value):
            kept.append(NumberItem(value, _lead(_clip(point, 220)), ref, cite, True, ""))
        else:
            flagged.append(
                NumberItem(value, _clip(point, 160), ref, cite, False, "not on the cited page")
            )
    return kept, flagged


def _notes(items, known: set[str], sections: list[Section], kind: str, limit: int) -> list[Note]:
    notes: list[Note] = []
    for item in items:
        text, ref = _text_and_ref(item)
        text = _lead(_clip(text, 240))
        if not text:
            continue
        resolved = _resolve_ref(ref, known) or _find_ref(text, sections)
        cite = _label(resolved, kind) if resolved else ""
        notes.append(Note(text=text, cite=cite))
        if len(notes) >= limit:
            break
    return notes


def _questions(items, known, sections, kind, claim_cites: list[str]) -> list[Note]:
    notes: list[Note] = []
    fallback = claim_cites[0] if claim_cites else ""
    for item in items:
        text, ref = _text_and_ref(item)
        text = _clip(text, 200)
        if not text:
            continue
        resolved = _resolve_ref(ref, known) or _find_ref(text, sections)
        cite = _label(resolved, kind) if resolved else fallback
        notes.append(Note(text=text, cite=cite))
    return notes


def _parse_claim(draft: dict) -> tuple[str, list]:
    claim = draft.get("main_claim")
    if isinstance(claim, str):
        refs = draft.get("refs") or []
        return claim, refs if isinstance(refs, list) else [refs]
    if isinstance(claim, dict):
        refs = claim.get("refs") or claim.get("ref") or []
        if isinstance(refs, str):
            refs = [refs]
        return str(claim.get("text") or ""), list(refs)
    return "", []


def _text_and_ref(item) -> tuple[str, str]:
    if isinstance(item, str):
        return item, ""
    if isinstance(item, dict):
        text = item.get("text") or item.get("point") or item.get("question") or ""
        ref = item.get("ref") or ""
        if isinstance(ref, list):
            ref = ref[0] if ref else ""
        return str(text), str(ref)
    return "", ""


def _resolve_ref(ref, known: set[str]) -> str | None:
    text = " ".join(str(ref or "").split())
    if not text:
        return None
    if text in known:
        return text
    lowered = {key.lower(): key for key in known}
    if text.lower() in lowered:
        return lowered[text.lower()]
    if known and all(key.isdigit() for key in known):
        for number in re.findall(r"\d+", text):
            if number in known:
                return number
    return None


def _find_ref(text: str, sections: list[Section]) -> str | None:
    snippet = " ".join(text.split())
    if len(snippet) < 24:
        return None
    needle = snippet[:48]
    for section in sections:
        if needle in " ".join(section.text.split()):
            return section.ref
    return None


def _cites(refs, known: set[str], kind: str) -> list[str]:
    labels: list[str] = []
    for ref in refs:
        resolved = _resolve_ref(ref, known)
        if not resolved:
            continue
        label = _label(resolved, kind)
        if label not in labels:
            labels.append(label)
    return labels


def _label(ref: str, kind: str) -> str:
    if kind == "PDF":
        return f"p. {ref}"
    return ref


def _lead(text: str) -> str:
    text = text.lstrip("… ")
    if text[:1].islower():
        return text[0].upper() + text[1:]
    return text


def _clean(value) -> str:
    if value is None:
        return ""
    return " ".join(str(value).split())


def _clip(text: str, limit: int) -> str:
    text = _clean(text)
    if len(text) <= limit:
        return text
    cut = text[:limit].rsplit(" ", 1)[0]
    return (cut or text[:limit]).rstrip(".,;:") + "…"


def _infer_title(sections: list[Section]) -> str | None:
    skip = {"preface", "contents", "copyright", "chapter", "index"}
    for section in sections[:6]:
        for line in section.text.splitlines():
            line = " ".join(line.split())
            words = line.split()
            if not (6 <= len(line) <= 70 and 1 <= len(words) <= 8):
                continue
            if any(char.isdigit() for char in line) or line.endswith("."):
                continue
            if line.lower().strip(":") in skip:
                continue
            return line
    return None


def _stem(name: str) -> str:
    base = Path(name).stem.replace("_", " ").replace("-", " ").strip()
    return base or "Untitled"
