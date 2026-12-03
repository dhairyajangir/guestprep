# GuestPrep

A podcast host uploads a guest’s book or paper (PDF or EPUB) and gets one printable page:

1. Main claim
2. 3–5 key numbers behind it
3. Limits the authors admit, including ones buried in the middle
4. 5 questions a smart non-expert would ask

Every claim and number cites the PDF page or the EPUB section it came from. A quoted number is kept only when those digits appear on the cited page, and a 1- or 2-digit number does not count when it is only a page, chapter, or figure label. A main claim or limit is kept only when a phrase from it appears on the cited page. Figures that fail the check are flagged and left off the list. The page is not rendered when the brief is missing a sourced claim, 3 verified numbers, a sourced limit, or 5 questions.

Pasting a long book into a chatbot truncates it. GuestPrep reads the whole file: text is taken per page or per chapter, then packed into chunks that cover every character once. A map step pulls candidate claims, numbers, and limits from each chunk as JSON. A reduce step writes the brief as JSON. The page renders that JSON. There are no accounts, no database, and no deploy step.

## Run

Python 3.12.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env
```

Put your key in `.env`:

```bash
OPENAI_API_KEY=sk-...
```

The app reads `OPENAI_API_KEY` through the official OpenAI SDK. Optional: `OPENAI_MODEL` (default `gpt-4.1-mini`). Do not commit `.env`.

```bash
uvicorn guestprep.web:app --host 127.0.0.1 --port 4317
```

Open http://127.0.0.1:4317, choose a PDF or EPUB, and print the brief from the browser.

The same brief from the command line:

```bash
python -m guestprep book.pdf -o brief.html
```

PDF cites are the file’s page numbers (page 1 is the first page of the file), not the printed folio. EPUB cites are the chapter or section heading.

## Without a key

`GUESTPREP_STUB=1` runs extraction, chunking, and the number check without calling a model. The brief is labeled as a stub. A real key is required for a model-written brief.

```bash
GUESTPREP_STUB=1 python -m guestprep book.pdf -o brief.html
```

## Tests

```bash
pytest
```

Tests cover chunking (nothing dropped), page and chapter mapping, the number check, batched reduce, and sourced claims.

## Example

`examples/brief.html` is a brief rendered from Allen B. Downey’s *Think Stats*, 2nd edition (the PDF linked in `examples/SOURCE.md`). See that note for what was checked, and for whether a live model call was used.
