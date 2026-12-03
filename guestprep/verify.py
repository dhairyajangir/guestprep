"""Check that a quoted figure's digits actually occur on the cited page.

Commas and spaces used as thousands separators are ignored, and trailing
zeros after a decimal are ignored. A shorter number must not match inside
a longer one: 12 does not pass on a page that only says 120.
"""

import re

_NUM = re.compile(
    r"(?<![\d.])[-+]?(?:\d{1,3}(?:[,\u00a0\u202f ]\d{3})+|\d+)(?:\.\d+)?(?:[eE][-+]?\d+)?(?!\d)"
)


def normalize_digits(text: str) -> str:
    text = text.replace("\u00ad", "").replace("\u2212", "-")
    return text.translate(str.maketrans("０１２３４５６７８９", "0123456789"))


def canon(raw: str) -> str:
    raw = raw.strip().replace("\u2212", "-")
    negative = raw.startswith("-")
    raw = raw.lstrip("+-")
    exponent = ""
    match = re.search(r"[eE]([-+]?\d+)$", raw)
    if match:
        exponent = "e" + str(int(match.group(1)))
        raw = raw[: match.start()]
    if "." in raw:
        whole, frac = raw.split(".", 1)
        whole = re.sub(r"\D", "", whole)
        frac = re.sub(r"\D", "", frac).rstrip("0")
        body = whole + (("." + frac) if frac else "")
    else:
        body = re.sub(r"\D", "", raw)
    if not body:
        return ""
    return ("-" if negative else "") + body + exponent


def numeric_tokens(quoted: str) -> list[str]:
    tokens: list[str] = []
    for match in _NUM.finditer(normalize_digits(quoted)):
        token = canon(match.group(0))
        if token:
            tokens.append(token)
    return tokens


def numbers_in_text(page_text: str) -> set[str]:
    found: set[str] = set()
    for match in _NUM.finditer(normalize_digits(page_text)):
        token = canon(match.group(0))
        if token:
            found.add(token)
    return found


def number_appears(page_text: str, quoted: str) -> bool:
    """True only when every number in the quote is a whole number on the page."""
    tokens = numeric_tokens(quoted)
    if not tokens:
        return False
    present = numbers_in_text(page_text)
    return all(token in present for token in tokens)


def literal_numbers(sentence: str) -> list[str]:
    return [match.group(0) for match in _NUM.finditer(normalize_digits(sentence))]
