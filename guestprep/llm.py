"""Map each chunk to notes, then reduce the notes to a brief.

Both steps speak JSON. With GUESTPREP_STUB=1 the same shapes are filled
from the text itself, so the rest of the pipeline can run without a key.
"""

import json
import re

from guestprep.errors import GuestPrepError
from guestprep.model import Chunk
from guestprep.settings import model_name, require_model, use_stub
from guestprep.verify import literal_numbers

MAP_SYSTEM = """You extract notes from one chunk of a book or paper for a podcast host.
The chunk is marked with [ref:...] lines. Those markers are the only citations you may use.
Return a JSON object with this shape:
{
  "claims": [{"text": "one sentence the authors assert", "ref": "copied marker"}],
  "numbers": [{"value": "the figure exactly as printed", "point": "what it measures, under 20 words", "ref": "copied marker"}],
  "limits": [{"text": "a limitation, caveat, or scope restriction the authors themselves admit", "ref": "copied marker"}]
}
Rules:
- Copy numbers exactly as printed. Do not compute, round, convert, or invent a figure.
- A limit counts only when the authors admit it, including one buried in the middle of a chapter.
- If the chunk has nothing useful, return empty lists.
- Every ref must be copied from a [ref:] marker in this chunk.
"""

REDUCE_SYSTEM = """You write a one-page podcast briefing from notes taken across a whole book or paper.
Use only these notes. Do not add facts or figures that are not in the notes.
Return a JSON object:
{
  "title": "short work title",
  "main_claim": {"text": "two or three short sentences", "refs": ["12"]},
  "numbers": [{"value": "figure copied exactly from the notes", "point": "what it shows, under 20 words", "ref": "12"}],
  "limits": [{"text": "one sentence the authors admit", "ref": "88"}],
  "questions": [{"text": "one question a smart non-expert would ask", "ref": "12"}]
}
Rules:
- 3 to 5 numbers, copied exactly from the notes.
- 3 or 4 limits. Prefer limits from the middle of the work, not only the opening and the ending.
- Exactly 5 questions. Each question should be askable out loud.
- Keep every field short enough to fit on one printed page.
"""

# Used only by the stub. The model is asked for admitted limits directly.
_STUB_LIMITS = (
    "limitation",
    "caveat",
    "may not",
    "might not",
    "we cannot",
    "we can't",
    "we do not",
    "we don't",
    "does not generalize",
    "small sample",
    "selection bias",
    "confirmation bias",
    "not statistically",
    "underestimate",
    "overestimate",
    "remains unclear",
    "does not imply",
    "predictive power",
    "acknowledge uncertainty",
)


def map_all(chunks: list[Chunk]) -> list[dict]:
    require_model()
    if not chunks:
        return []
    if use_stub():
        return [stub_map(chunk) for chunk in chunks]
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=4) as pool:
        return list(pool.map(map_chunk, chunks))


def map_chunk(chunk: Chunk) -> dict:
    require_model()
    if use_stub():
        return stub_map(chunk)
    data = _json_call(MAP_SYSTEM, chunk.marked)
    data["refs"] = chunk.refs
    data["index"] = chunk.index
    return data


def reduce_notes(notes: list[dict], source_name: str) -> dict:
    require_model()
    if use_stub():
        return stub_reduce(notes, source_name)
    payload = json.dumps(_compact(notes), ensure_ascii=False)
    user = f"Source file: {source_name}\n\nNotes:\n{payload}"
    return _json_call(REDUCE_SYSTEM, user)


def stub_map(chunk: Chunk) -> dict:
    claims: list[dict] = []
    limits: list[dict] = []
    number_rows: list[dict] = []
    best_claim = ""
    best_ref = chunk.refs[0] if chunk.refs else ""
    thesis = ""
    thesis_ref = best_ref
    for ref, text in chunk.parts:
        for sentence in _sentences(_without_code(text)):
            if not _is_prose(sentence) or _is_codey(sentence):
                continue
            low = sentence.lower()
            if any(cue in low for cue in _STUB_LIMITS) and len(limits) < 2:
                limits.append({"text": _detach_header(sentence), "ref": ref})
            figure = _best_figure(sentence)
            if figure and _prose_score(figure, sentence) >= 2:
                number_rows.append(
                    {
                        "value": figure,
                        "point": _around(sentence, figure),
                        "ref": ref,
                        "_score": _prose_score(figure, sentence),
                    }
                )
            if "http" in low or "•" in sentence or len(sentence) > 320:
                continue
            if any(phrase in low for phrase in ("this book is", "this book takes")) and not thesis:
                thesis = _detach_header(sentence)
                thesis_ref = ref
            if len(sentence) > len(best_claim):
                best_claim = _detach_header(sentence)
                best_ref = ref
    if thesis:
        claims.append({"text": thesis, "ref": thesis_ref})
    if best_claim and best_claim != thesis:
        claims.append({"text": best_claim, "ref": best_ref})
    number_rows.sort(key=lambda row: row["_score"], reverse=True)
    numbers = []
    for row in number_rows:
        row.pop("_score")
        if row not in numbers:
            numbers.append(row)
        if len(numbers) == 3:
            break
    return {
        "index": chunk.index,
        "refs": chunk.refs,
        "claims": claims,
        "numbers": numbers,
        "limits": limits,
    }


def stub_reduce(notes: list[dict], source_name: str) -> dict:
    claims = _flatten(notes, "claims")
    numbers = _flatten(notes, "numbers")
    limits = _flatten(notes, "limits")
    claim = _pick_claim(claims, notes)
    chosen_numbers = _pick_numbers(numbers)
    chosen_limits = _pick_spread(limits, len(notes), 4)
    title = PathName.stem(source_name)
    return {
        "title": title,
        "main_claim": {
            "text": claim["text"] if claim else "",
            "refs": [claim["ref"]] if claim else [],
        },
        "numbers": chosen_numbers,
        "limits": chosen_limits,
        "questions": _questions(claim, chosen_numbers, chosen_limits),
    }


class PathName:
    @staticmethod
    def stem(name: str) -> str:
        base = name.rsplit("/", 1)[-1].rsplit("\\", 1)[-1]
        if "." in base:
            base = base.rsplit(".", 1)[0]
        return base.replace("_", " ").replace("-", " ").strip() or "Untitled"


def _json_call(system: str, user: str) -> dict:
    from openai import OpenAI

    client = OpenAI()
    last_error: Exception | None = None
    for _ in range(2):
        try:
            response = client.chat.completions.create(
                model=model_name(),
                temperature=0,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            )
            raw = response.choices[0].message.content or ""
            return _parse_json(raw)
        except GuestPrepError:
            raise
        except json.JSONDecodeError as exc:
            last_error = exc
        except Exception as exc:
            raise GuestPrepError(
                f"The model request failed ({exc.__class__.__name__})."
            ) from exc
    raise GuestPrepError("The model returned something that was not JSON.") from last_error


def _parse_json(raw: str) -> dict:
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.DOTALL)
    data = json.loads(text)
    if not isinstance(data, dict):
        raise GuestPrepError("The model returned something that was not JSON.")
    if "main_claim" not in data and "claims" not in data:
        for value in data.values():
            if isinstance(value, dict) and (
                "main_claim" in value or "claims" in value
            ):
                return value
    return data


def _compact(notes: list[dict]) -> list[dict]:
    compact = []
    for note in notes:
        compact.append(
            {
                "refs": note.get("refs") or [],
                "claims": [_clip_item(item) for item in note.get("claims") or []],
                "numbers": [_clip_item(item, value=True) for item in note.get("numbers") or []],
                "limits": [_clip_item(item) for item in note.get("limits") or []],
            }
        )
    return compact


def _clip_item(item, value: bool = False) -> dict:
    if not isinstance(item, dict):
        return {"text": _clip(str(item), 360)}
    out = {}
    for key, raw in item.items():
        text = str(raw)
        limit = 80 if key == "value" or (value and key == "value") else 360
        if key in {"text", "point", "value"}:
            out[key] = _clip(text, limit)
        else:
            out[key] = text
    return out


def _without_code(text: str) -> str:
    kept = []
    for line in text.splitlines():
        raw = line.strip()
        if not raw or raw.startswith((">>>", "...", "def ", "class ", "import ", "return ", "for ", "if ", "else:", "elif ")):
            continue
        kept.append(raw)
    return " ".join(kept)


def _detach_header(sentence: str) -> str:
    """Drop a running header glued to the front of a sentence, such as 'Preface This book'."""
    for marker in (" The thesis ", " This book ", " The book ", " To demonstrate "):
        index = sentence.find(marker)
        if 0 < index <= 60:
            return sentence[index + 1 :]
    return sentence


def _sentences(text: str) -> list[str]:
    flat = " ".join(text.replace("•", ". ").split())
    parts = re.split(r"(?<=[.!?])\s+", flat)
    return [part.strip() for part in parts if len(part.strip()) > 40]


def _best_figure(sentence: str) -> str | None:
    figures = literal_numbers(sentence)
    if not figures:
        return None
    return max(figures, key=_score)


def _is_codey(sentence: str) -> bool:
    """REPL transcripts glue a number to the next sentence: '0.4 The bracket'."""
    return bool(re.search(r"\d\.\d+\s+[A-Z]", sentence))


def _is_prose(sentence: str) -> bool:
    if any(token in sentence for token in (">>>", "import ", "def ", "return ", "lambda ")):
        return False
    if sentence.count("=") >= 1 and "(" in sentence:
        return False
    if ". ." in sentence or "..." in sentence:
        return False
    if len(sentence.split()) < 8:
        return False
    if len(literal_numbers(sentence)) > 5:
        return False
    return sum(char.isalpha() for char in sentence) >= 30


def _prose_score(value: str, sentence: str) -> int:
    score = _score(value)
    low = sentence.lower()
    if any(
        word in low
        for word in (
            "mean",
            "percent",
            "week",
            "difference",
            "higher",
            "lower",
            "babies",
            "women",
            "respondent",
            "correlation",
            "probability",
            "hours",
            "minutes",
        )
    ):
        score += 2
    if "=" in sentence or "*" in sentence or _is_codey(sentence):
        score -= 4
    if re.search(r"\.\d{5,}", value):
        score -= 5
    if re.fullmatch(r"\d{1,2}\.\d{1,2}", value) and not any(
        word in low for word in ("mean", "percent", "week", "difference")
    ):
        score -= 3
    return score


def _around(sentence: str, figure: str) -> str:
    index = sentence.find(figure)
    if index < 0:
        return _clip(sentence, 170)
    start = max(0, index - 90)
    prefix = sentence[start:index]
    cut = max(prefix.rfind(", "), prefix.rfind("; "), prefix.rfind(": "))
    if cut >= 0:
        start = start + cut + 2
    end = min(len(sentence), index + len(figure) + 120)
    snippet = sentence[start:end].strip()
    if end < len(sentence):
        snippet = snippet.rsplit(" ", 1)[0].rstrip(".,;:") + "…"
    return _clip(snippet, 170)


def _score(value: str) -> int:
    score = 0
    if "%" in value or "percent" in value.lower():
        score += 5
    if "." in value:
        score += 2
    digits = re.sub(r"\D", "", value)
    if len(digits) >= 3:
        score += 2
    if len(digits) <= 1:
        score -= 4
    if re.fullmatch(r"(19|20)\d{2}", digits):
        score -= 4
    return score


def _flatten(notes: list[dict], key: str) -> list[dict]:
    rows = []
    total = max(len(notes), 1)
    for note in notes:
        index = int(note.get("index") or 0)
        for item in note.get(key) or []:
            if isinstance(item, str):
                item = {"text": item}
            if not isinstance(item, dict):
                continue
            row = dict(item)
            row["_index"] = index
            row["_third"] = 0 if index < total / 3 else 1 if index < 2 * total / 3 else 2
            rows.append(row)
    return rows


def _pick_claim(claims: list[dict], notes: list[dict]) -> dict | None:
    if not claims:
        return None
    early = [row for row in claims if row["_third"] == 0] or claims

    def rank(row: dict) -> int:
        text = str(row.get("text") or "").lower()
        bonus = 0
        if any(phrase in text for phrase in ("this book is", "this book takes", "we will use")):
            bonus = 500
        elif any(phrase in text for phrase in ("this book", "we will", "the goal")):
            bonus = 120
        if "http" in text or "•" in text or len(text) > 320 or text.count(",") >= 4:
            bonus -= 300
        return bonus + min(len(text), 220)

    early.sort(key=rank, reverse=True)
    return early[0]


def _pick_numbers(numbers: list[dict]) -> list[dict]:
    ranked = sorted(
        numbers,
        key=lambda row: _prose_score(str(row.get("value") or ""), str(row.get("point") or "")),
        reverse=True,
    )
    chosen = []
    seen: set[str] = set()
    used_refs: set[str] = set()
    for row in ranked:
        value = str(row.get("value") or "")
        if _score(value) <= 0 or value in seen:
            continue
        ref = str(row.get("ref") or "")
        if ref in used_refs and len(chosen) < 5 and len(ranked) > 5:
            continue
        seen.add(value)
        used_refs.add(ref)
        chosen.append(
            {"value": value, "point": str(row.get("point") or ""), "ref": ref}
        )
        if len(chosen) == 5:
            break
    if len(chosen) < 3:
        for row in ranked:
            value = str(row.get("value") or "")
            if value in seen or _score(value) <= 0:
                continue
            seen.add(value)
            chosen.append(
                {
                    "value": value,
                    "point": str(row.get("point") or ""),
                    "ref": str(row.get("ref") or ""),
                }
            )
            if len(chosen) == 5:
                break
    return chosen


def _limit_rank(text: str) -> int:
    low = text.lower()
    if any(
        phrase in low
        for phrase in (
            "may not",
            "might not",
            "selection bias",
            "confirmation bias",
            "does not generalize",
            "predictive power",
            "we cannot",
            "we do not",
        )
    ):
        return 2
    if "limitation" in low or "small sample" in low:
        return 1
    return 0


def _pick_spread(rows: list[dict], _total: int, limit: int) -> list[dict]:
    chosen = []
    for third in (1, 2, 0):
        pool = [row for row in rows if row["_third"] == third and row not in chosen]
        pool.sort(key=lambda row: _limit_rank(str(row.get("text") or "")), reverse=True)
        if pool:
            chosen.append(pool[0])
    used = {str(row.get("ref") or "") for row in chosen}
    deferred = []
    ranked = sorted(rows, key=lambda row: _limit_rank(str(row.get("text") or "")), reverse=True)
    for row in ranked:
        if row in chosen:
            continue
        ref = str(row.get("ref") or "")
        if ref in used:
            deferred.append(row)
            continue
        chosen.append(row)
        used.add(ref)
        if len(chosen) >= limit:
            break
    for row in deferred:
        if len(chosen) >= limit:
            break
        if row not in chosen:
            chosen.append(row)
    return [
        {"text": str(row.get("text") or ""), "ref": str(row.get("ref") or "")}
        for row in chosen[:limit]
    ]


def _questions(claim: dict | None, numbers: list[dict], limits: list[dict]) -> list[dict]:
    claim_text = _clip(str(claim.get("text") or ""), 140) if claim else "the main claim"
    claim_ref = str(claim.get("ref") or "") if claim else ""
    figure = str(numbers[0]["value"]) if numbers else ""
    figure_ref = str(numbers[0].get("ref") or claim_ref) if numbers else claim_ref
    limit_text = _clip(str(limits[0].get("text") or ""), 140) if limits else ""
    if limit_text and limit_text[-1] not in ".?!":
        limit_text += "."
    limit_ref = str(limits[0].get("ref") or claim_ref) if limits else claim_ref
    rows = [
        (f"What evidence would make you drop this: {claim_text}", claim_ref),
        (
            f"The figure {figure} is doing a lot of work. What was counted, and what was left out?"
            if figure
            else "Which figure should a listener remember, and what was left out of it?",
            figure_ref,
        ),
        ("Who is in the evidence, and who is missing?", claim_ref),
        (
            f"The authors admit this: {limit_text} Does the main claim survive it?"
            if limit_text
            else "What do the authors say they could not show?",
            limit_ref,
        ),
        ("What should a listener not repeat as a fact after this interview?", claim_ref),
    ]
    return [{"text": text, "ref": ref} for text, ref in rows]


def _clip(text: str, limit: int) -> str:
    text = " ".join(str(text).split())
    if len(text) <= limit:
        return text
    cut = text[:limit].rsplit(" ", 1)[0]
    return (cut or text[:limit]).rstrip(".,;:") + "…"
