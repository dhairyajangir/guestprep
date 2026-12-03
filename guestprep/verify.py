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


# A 1- or 2-digit token that only shows up in one of these labels is not a figure.
_LABEL_NUM = re.compile(
    r"(?i)\b(chapters?|ch|sections?|secs?|figures?|figs?|tables?|tabs?|pages?|pp?|appendix|parts?|volumes?|vols?|equations?|eq)\.?\s*([-+]?\d{1,2})\b"
)

_WORD = re.compile(r"[a-z0-9]+(?:'[a-z]+)?", re.IGNORECASE)
_STOP = frozenset(
    "a an the of to and or in on for with that this is are was were be by as at from it we they their its".split()
)


def _strip_label_numbers(text: str) -> str:
    return _LABEL_NUM.sub(lambda match: match.group(1) + " ", text)


def _short_integer(token: str) -> bool:
    return bool(re.fullmatch(r"-?\d{1,2}", token))


def number_appears(page_text: str, quoted: str) -> bool:
    """True only when every number in the quote is a whole number on the page.

    A 1- or 2-digit number does not count when its only occurrences are
    page, chapter, figure, table, section, or equation labels.
    """
    tokens = numeric_tokens(quoted)
    if not tokens:
        return False
    plain = numbers_in_text(page_text)
    unlabeled = numbers_in_text(_strip_label_numbers(page_text))
    for token in tokens:
        present = unlabeled if _short_integer(token) else plain
        if token not in present:
            return False
    return True


def _words(text: str) -> list[str]:
    return [word.lower() for word in _WORD.findall(normalize_digits(text))]


def span_on_page(page_text: str, quoted: str, min_words: int = 5) -> bool:
    """True when a distinctive run of the quote appears verbatim on the page.

    A paraphrase does not pass: five consecutive words from the quote have to
    be on the page, and at least two of them are not stopwords.
    """
    page = " ".join(_words(page_text))
    words = _words(quoted)
    if len(words) < min_words:
        return False
    for start in range(len(words) - min_words + 1):
        window = words[start : start + min_words]
        if sum(1 for word in window if word not in _STOP and len(word) > 2) < 2:
            continue
        if " ".join(window) in page:
            return True
    return False


def literal_numbers(sentence: str) -> list[str]:
    return [match.group(0) for match in _NUM.finditer(normalize_digits(sentence))]
