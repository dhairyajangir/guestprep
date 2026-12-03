"""Render the brief with the same template the browser prints."""

from pathlib import Path

from jinja2 import Environment, FileSystemLoader, select_autoescape

from guestprep.model import Brief

_ROOT = Path(__file__).resolve().parent
_ENV = Environment(
    loader=FileSystemLoader(_ROOT / "templates"),
    autoescape=select_autoescape(["html"]),
)
_CSS = (_ROOT / "static" / "brief.css").read_text(encoding="utf-8")


def render_html(brief: Brief) -> str:
    return _ENV.get_template("brief.html").render(brief=brief, css=_CSS)


def render_index(*, error: str | None, mode: str) -> str:
    return _ENV.get_template("index.html").render(error=error, mode=mode, css=_CSS)
