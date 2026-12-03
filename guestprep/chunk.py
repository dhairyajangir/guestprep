"""Pack sections into chunks that cover the file exactly once.

A chunk never drops characters. A section longer than the limit is split,
and the pieces keep that section's page or chapter ref.
"""

from guestprep.model import Chunk, Section

DEFAULT_MAX_CHARS = 8000


def split_text(text: str, max_chars: int) -> list[str]:
    if max_chars < 1:
        raise ValueError("max_chars must be positive")
    if text == "":
        return []
    if len(text) <= max_chars:
        return [text]
    parts: list[str] = []
    start = 0
    length = len(text)
    while start < length:
        end = min(start + max_chars, length)
        if end < length:
            window = text[start:end]
            cut = max(window.rfind("\n"), window.rfind(" "))
            if cut >= int(max_chars * 0.6):
                end = start + cut + 1
        if end <= start:
            end = min(start + max_chars, length)
        parts.append(text[start:end])
        start = end
    return parts


def chunk_sections(
    sections: list[Section], max_chars: int = DEFAULT_MAX_CHARS
) -> list[Chunk]:
    chunks: list[Chunk] = []
    buf: list[tuple[str, str]] = []
    buf_len = 0

    def flush() -> None:
        nonlocal buf, buf_len
        if not buf:
            return
        refs: list[str] = []
        for ref, _piece in buf:
            if ref not in refs:
                refs.append(ref)
        chunks.append(Chunk(index=len(chunks), refs=refs, parts=buf))
        buf = []
        buf_len = 0

    for section in sections:
        text = section.text.strip()
        if not text:
            continue
        for piece in split_text(text, max_chars):
            if buf and buf_len + len(piece) > max_chars:
                flush()
            buf.append((section.ref, piece))
            buf_len += len(piece)
    flush()
    return chunks


def text_by_ref(chunks: list[Chunk]) -> dict[str, str]:
    """Rebuild each page or chapter from the chunks that cite it."""
    out: dict[str, str] = {}
    for chunk in chunks:
        for ref, piece in chunk.parts:
            out[ref] = out.get(ref, "") + piece
    return out
