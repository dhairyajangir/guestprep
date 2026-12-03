import pytest

from guestprep.errors import GuestPrepError
from guestprep.llm import _dump_len, batch_notes, cap_note, reduce_notes


def _note(index: int, claims: int = 1) -> dict:
    return {
        "index": index,
        "refs": [f"p{index}"],
        "claims": [{"text": f"claim {index} " + ("word " * 80), "ref": f"p{index}"} for _ in range(claims)],
        "numbers": [{"value": "120", "point": "a counted group", "ref": f"p{index}"}],
        "limits": [{"text": f"limit {index} stays inside the sample", "ref": f"p{index}"}],
    }


def _brief(ref: str) -> dict:
    return {
        "title": "Batch",
        "main_claim": {"text": "A short sourced claim.", "refs": [ref]},
        "numbers": [{"value": "120", "point": "count", "ref": ref} for _ in range(3)],
        "limits": [{"text": "A short limit.", "ref": ref}],
        "questions": [{"text": f"Question {n}?", "ref": ref} for n in range(5)],
    }


def test_cap_keeps_the_chunk_and_limits_its_items():
    capped = cap_note(_note(3, claims=9))
    assert capped["refs"] == ["p3"]
    assert capped["index"] == 3
    assert len(capped["claims"]) == 4
    assert capped["numbers"] and capped["limits"]


def test_large_notes_are_batched_and_every_batch_is_included():
    notes = [_note(i, claims=4) for i in range(4)]
    one = max(_dump_len([cap_note(note)]) for note in notes)
    assert _dump_len([cap_note(notes[0]), cap_note(notes[1])]) > one
    seen: list[list[list[str]]] = []

    def call(payload, source_name):
        seen.append([list(note.get("refs") or []) for note in payload])
        ref = payload[0]["refs"][0]
        return _brief(ref)

    reduce_notes(notes, "book.pdf", call=call, max_chars=one)

    batch_calls, final = seen[:-1], seen[-1]
    assert len(batch_calls) > 1
    covered = [ref for call_refs in batch_calls for refs in call_refs for ref in refs]
    assert set(covered) == {f"p{i}" for i in range(4)}
    assert len(final) == len(batch_calls)
    assert {refs[0] for refs in final} == {f"p{i}" for i in range(4)}


def test_one_oversized_chunk_is_not_dropped():
    notes = [cap_note({"index": 0, "refs": ["r" * 500], "claims": [], "numbers": [], "limits": []})]
    with pytest.raises(GuestPrepError, match="Refusing to drop that chunk"):
        batch_notes(notes, max_chars=100)


def test_final_reduce_fails_instead_of_dropping_a_batch():
    notes = [_note(i) for i in range(2)]
    one = max(_dump_len([cap_note(note)]) for note in notes)
    calls = []

    def call(payload, source_name):
        calls.append(payload)
        brief = _brief("p0")
        brief["main_claim"]["refs"] = ["r" * 4000]
        return brief

    with pytest.raises(GuestPrepError, match="Refusing to drop a batch"):
        reduce_notes(notes, "book.pdf", call=call, max_chars=one)
    assert len(calls) == 2
