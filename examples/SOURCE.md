# Example brief

`brief.html` is a GuestPrep page for Allen B. Downey, *Think Stats: Exploratory Data Analysis in Python*, 2nd edition (version 2.2.1).

- PDF: https://greenteapress.com/thinkstats2/thinkstats2.pdf
- License: Creative Commons Attribution-NonCommercial-ShareAlike 4.0 (stated on page 4 of the file)
- File size: 2.0 MB
- PDF pages: 264 (263 with extractable text)
- Characters extracted: 361,971
- Chunks: 50, max 8,000 characters, covering that text exactly once

The PDF was not committed. The HTML was rendered by:

```bash
GUESTPREP_STUB=1 python -m guestprep thinkstats2.pdf -o examples/brief.html
```

No `OPENAI_API_KEY` was available, so this run did not call a model. Extraction, chunking, and the number check are real. The sentences were chosen by the stub, and the page says so. A run with a real key is still needed for a model-written brief.

Each kept figure was checked against the text of the cited PDF page:

| Figure | Page | On that page |
| --- | --- | --- |
| 38.6 | 47 | mean pregnancy length is 38.6 weeks |
| 29.1 | 57 | mean of the biased distribution is 29.1 |
| 32.7 | 80 | mean time between births is 32.7 minutes |
| 0.53 | 127 | median estimate yields RMSE 0.53 |
| 0.014 | 129 | the mean error was 0.014 |

Zero figures were flagged. The same check rejects a figure cited on a different page (0.014 is not on page 47).
