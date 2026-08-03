"""
Per-day session history persistence.

Each calendar day gets its own JSON file under ``SESSIONS_DIR`` so old
days can be inspected or cleared without rewriting a giant log. The
interpreter uses ``load_recent`` to resolve pronouns ("close it") and
the dispatcher uses ``save_exchange`` after every handled command.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, date
from typing import Iterable

from config import SESSIONS_DIR, HISTORY_LOOKBACK


def _today_filename(d: date | None = None) -> str:
    d = d or date.today()
    return os.path.join(SESSIONS_DIR, f"{d.isoformat()}.json")


def _load_day(d: date) -> dict:
    path = _today_filename(d)
    if not os.path.exists(path):
        return {"date": d.isoformat(), "exchanges": []}
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        # Corrupt file — start fresh rather than crash.
        return {"date": d.isoformat(), "exchanges": []}


def _save_day(d: date, payload: dict) -> None:
    path = _today_filename(d)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def save_exchange(user_text: str, assistant_text: str,
                  ts: datetime | None = None) -> None:
    """Append one user/assistant exchange to today's session file."""
    ts = ts or datetime.now()
    payload = _load_day(ts.date())
    payload["exchanges"].append({
        "ts": ts.isoformat(timespec="seconds"),
        "user": user_text,
        "assistant": assistant_text,
    })
    _save_day(ts.date(), payload)


def load_recent(n: int = HISTORY_LOOKBACK) -> list[dict]:
    """Return the most recent ``n`` exchanges across all session files,
    in chronological order (oldest first).

    Reads only the most recent files first so we don't walk every day
    in SESSIONS_DIR for callers that just want the tail.
    """
    if n <= 0:
        return []

    if not os.path.isdir(SESSIONS_DIR):
        return []

    # Newest days first. Filenames are YYYY-MM-DD.json so lexical sort
    # matches chronological sort.
    day_files = sorted(
        (f for f in os.listdir(SESSIONS_DIR) if f.endswith(".json")),
        reverse=True,
    )

    collected: list[dict] = []
    for filename in day_files:
        path = os.path.join(SESSIONS_DIR, filename)
        try:
            with open(path, "r", encoding="utf-8") as f:
                payload = json.load(f)
        except (json.JSONDecodeError, OSError):
            continue
        # Insert oldest-first within the file, then prepend.
        collected = payload.get("exchanges", []) + collected
        if len(collected) >= n:
            break

    return collected[-n:]


def list_session_dates() -> list[str]:
    """Return the ISO dates of every session file on disk, newest first."""
    if not os.path.isdir(SESSIONS_DIR):
        return []
    return sorted(
        (f[:-5] for f in os.listdir(SESSIONS_DIR) if f.endswith(".json")),
        reverse=True,
    )


def clear_today() -> None:
    """Wipe today's session file. Useful for tests."""
    path = _today_filename()
    if os.path.exists(path):
        os.remove(path)


__all__ = [
    "save_exchange",
    "load_recent",
    "list_session_dates",
    "clear_today",
]