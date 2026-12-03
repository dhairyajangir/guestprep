"""Environment. The API key is read from the process environment or a local .env."""

import os
from pathlib import Path

from guestprep.errors import MissingKeyError

_LOADED = False


def load_env() -> None:
    global _LOADED
    if _LOADED:
        return
    _LOADED = True
    path = Path.cwd() / ".env"
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            os.environ.setdefault(key, value)


def use_stub() -> bool:
    load_env()
    return os.environ.get("GUESTPREP_STUB", "").strip().lower() in {"1", "true", "yes"}


def model_name() -> str:
    load_env()
    return os.environ.get("OPENAI_MODEL", "").strip() or "gpt-4.1-mini"


def mode() -> str:
    if use_stub():
        return "stub"
    if os.environ.get("OPENAI_API_KEY", "").strip():
        return "model"
    return "needs-key"


def require_model() -> None:
    if use_stub():
        return
    if not os.environ.get("OPENAI_API_KEY", "").strip():
        raise MissingKeyError(
            "Set OPENAI_API_KEY in the environment or in a .env file. "
            "See .env.example. GuestPrep does not ship a key."
        )
