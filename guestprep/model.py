"""Shared records. A section is one PDF page or one EPUB chapter."""

from dataclasses import dataclass, field


@dataclass
class Section:
    ref: str
    text: str
    kind: str  # "page" or "section"


@dataclass
class Chunk:
    index: int
    refs: list[str]
    parts: list[tuple[str, str]]

    @property
    def marked(self) -> str:
        blocks = [f"[ref:{ref}]\n{text}" for ref, text in self.parts]
        return "\n\n".join(blocks)


@dataclass
class NumberItem:
    value: str
    point: str
    ref: str
    cite: str
    ok: bool
    reason: str = ""


@dataclass
class Note:
    text: str
    cite: str


@dataclass
class Brief:
    title: str
    source_name: str
    source_kind: str
    stub: bool
    unit_count: int
    unit_label: str
    text_units: int
    chunk_count: int
    characters: int
    main_claim: str
    claim_cites: list[str]
    numbers: list[NumberItem]
    flagged: list[NumberItem]
    limits: list[Note]
    questions: list[Note]
    generated: str
    extra: dict = field(default_factory=dict)
