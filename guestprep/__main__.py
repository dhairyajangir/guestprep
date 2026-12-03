"""python -m guestprep book.pdf -o brief.html"""

import argparse
import sys
from pathlib import Path

from guestprep.errors import GuestPrepError
from guestprep.pipeline import build_brief
from guestprep.render import render_html


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="guestprep",
        description="Make a one-page GuestPrep brief from a PDF or EPUB.",
    )
    parser.add_argument("path", help="PDF or EPUB to read")
    parser.add_argument("-o", "--output", help="Write HTML here. Default: stdout.")
    args = parser.parse_args(argv)
    try:
        brief = build_brief(args.path)
    except GuestPrepError as exc:
        print(exc, file=sys.stderr)
        return 1
    html = render_html(brief)
    if args.output:
        Path(args.output).write_text(html, encoding="utf-8")
    else:
        sys.stdout.write(html)
    print(
        f"units={brief.unit_count} chunks={brief.chunk_count} chars={brief.characters} "
        f"numbers={len(brief.numbers)} flagged={len(brief.flagged)} stub={str(brief.stub).lower()}",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
