"""One upload form. The brief is rendered HTML, not a second app."""

import tempfile
from pathlib import Path

from fastapi import FastAPI, File, UploadFile
from fastapi.responses import HTMLResponse

from guestprep.errors import GuestPrepError
from guestprep.pipeline import build_brief
from guestprep.render import render_html, render_index
from guestprep.settings import load_env, mode

load_env()

app = FastAPI(title="GuestPrep")
_MAX_BYTES = 80 * 1024 * 1024


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    return HTMLResponse(render_index(error=None, mode=mode()))


@app.post("/brief", response_class=HTMLResponse)
async def make_brief(upload: UploadFile = File(...)) -> HTMLResponse:
    name = Path(upload.filename or "upload").name
    suffix = Path(name).suffix.lower()
    if suffix not in {".pdf", ".epub"}:
        return _error("Upload a PDF or an EPUB.")
    try:
        data = await _read_capped(upload, _MAX_BYTES)
        if not data:
            return _error("That file is empty.")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / f"upload{suffix}"
            path.write_bytes(data)
            brief = build_brief(path, source_name=name)
    except GuestPrepError as exc:
        return _error(str(exc))
    except Exception as exc:
        return _error(f"Could not read that file ({exc.__class__.__name__}).")
    return HTMLResponse(render_html(brief))


async def _read_capped(upload: UploadFile, limit: int, chunk: int = 1024 * 1024) -> bytes:
    """Read the upload in chunks and stop once it passes `limit`."""
    parts: list[bytes] = []
    total = 0
    while True:
        block = await upload.read(chunk)
        if not block:
            break
        total += len(block)
        if total > limit:
            raise GuestPrepError("That file is over 80 MB.")
        parts.append(block)
    return b"".join(parts)


def _error(message: str) -> HTMLResponse:
    return HTMLResponse(render_index(error=message, mode=mode()), status_code=400)
